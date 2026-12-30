"""Shared fast listwise reranker gallery packing and feature extraction helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BACKBONES: tuple[str, ...] = ("pe_bigg", "pe_l", "sig400")


def verify_zero_overlap(work_root: Path | str) -> None:
    """Verify zero ``source_group_id`` overlap between ``train_clean`` and eval splits."""
    root = Path(work_root)
    sgs: dict[str, set[str]] = {}
    for sp in ("train_clean", "tune", "valid_confirm", "test", "fresh_test"):
        mp = root / "splits" / f"{sp}_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        sgs[sp] = {str(x) for x in m.get("activitynet", {}).get("source_groups", [])}
    for sp in ("tune", "valid_confirm", "test", "fresh_test"):
        ov = sgs["train_clean"] & sgs[sp]
        if ov:
            raise AssertionError(
                f"Leakage detected between train_clean and {sp}: {len(ov)} overlapping groups"
            )


def build_packed_gallery(
    store: Mapping[str, Any],
    query_bank: Mapping[str, np.ndarray] | None = None,
    *,
    backbones: Sequence[str] = BACKBONES,
    k_hub: int = 20,
    dis_tau: float = 0.05,
) -> dict[str, Any]:
    """Pack frame embeddings, video mean embeddings, and query-independent hubness radii."""
    from videntra.ranking.fast_reranker import compute_gallery_hubness_radii
    from videntra.ranking.vedje_reranker import l2_normalize_np

    eff_bbs = tuple(backbones)
    fd_map = store["frame_data"]
    vids: list[str] = []
    starts: list[int] = []
    lengths: list[int] = []
    chunks: dict[str, list[np.ndarray]] = {b: [] for b in eff_bbs}
    vid_mean_chunks: dict[str, list[np.ndarray]] = {b: [] for b in eff_bbs}
    pts_list: list[np.ndarray] = []
    durs: list[float] = []
    cur = 0
    seen: set[str] = set()

    for vkey, fd in fd_map.items():
        vid = vkey[6:] if vkey.startswith("full::") else vkey
        if vid in seen:
            continue
        pts = fd.get("pts_sec")
        if pts is None or len(pts) == 0:
            continue
        seen.add(vid)
        vids.append(vid)
        starts.append(cur)
        m_f = len(pts)
        lengths.append(m_f)
        pts_arr = np.asarray(pts, dtype=np.float64)
        pts_list.append(pts_arr)
        durs.append(max(1.0, float(fd.get("duration", 0.0)), float(pts_arr[-1])))
        for b in eff_bbs:
            arr = l2_normalize_np(np.asarray(fd[b], dtype=np.float32))
            chunks[b].append(arr)
            vid_mean_chunks[b].append(l2_normalize_np(arr.mean(axis=0)))
        cur += m_f

    packed: dict[str, Any] = {
        "vids": vids,
        "vid_to_idx": {v: i for i, v in enumerate(vids)},
        "reduce_starts": np.asarray(starts, dtype=np.int64),
        "lengths": np.asarray(lengths, dtype=np.int64),
        "pts_list": pts_list,
        "durs": durs,
        "frames": {b: np.ascontiguousarray(np.vstack(chunks[b])) for b in eff_bbs},
        "vid_means": {b: np.ascontiguousarray(np.vstack(vid_mean_chunks[b])) for b in eff_bbs},
        "vid_concat": l2_normalize_np(
            np.concatenate([np.vstack(vid_mean_chunks[b]) for b in eff_bbs], axis=1)
        ),
        "hub_radii": {},
    }
    if query_bank is not None:
        for b in eff_bbs:
            bk_key = f"{b}_clauses" if f"{b}_clauses" in query_bank else b
            if bk_key in query_bank:
                packed["hub_radii"][b] = compute_gallery_hubness_radii(
                    packed["frames"][b],
                    query_bank[bk_key],
                    k_hub=k_hub,
                    tau=dis_tau,
                )
    return packed


def extract_pool_candidate_features(
    *,
    cand_vids: Sequence[str],
    base_scores: Sequence[float],
    clause_embs: Mapping[str, np.ndarray],
    rels: Sequence[str],
    packed: Mapping[str, Any],
    store: Mapping[str, Any],
    grounder: Any | None,
    cids: Sequence[str],
    etxts: Sequence[str],
    narration_scores: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Compute full ``LISTWISE_FEATURE_NAMES`` matrix ``(len(cand_vids), D)`` for a shortlist."""
    from videntra.ranking.fast_reranker import (
        LISTWISE_FEATURE_NAMES,
        ListwiseFeatureExtractor,
        apply_csls_and_dis_scores,
        compute_local_k_reciprocal_scores,
        compute_monotonic_temporal_dp_score,
        compute_sinkhorn_partial_ot_score,
    )
    from videntra.ranking.vedje_reranker import l2_normalize_np

    n_c = len(cand_vids)
    if n_c == 0:
        return np.zeros((0, len(LISTWISE_FEATURE_NAMES)), dtype=np.float32)

    fd_map = store["frame_data"]
    vid_to_idx = packed["vid_to_idx"]
    hub_radii = packed.get("hub_radii", {})
    eff_bbs = [b for b in BACKBONES if b in clause_embs]

    vpg_res_by_vid: dict[str, tuple[float, float, dict[str, float]]] = {}
    if grounder is not None:
        g_items: list[dict[str, Any]] = []
        g_vids: list[str] = []
        for vid in cand_vids:
            fd = fd_map.get(f"full::{vid}") or fd_map.get(vid)
            if fd is None:
                continue
            ts_np = np.asarray(fd["pts_sec"], dtype=np.float64)
            dur_v = max(1.0, float(fd.get("duration", 0.0)), float(ts_np[-1]))
            g_items.append({
                "timestamps_sec": ts_np,
                "duration_sec": dur_v,
                "frame_embeddings_by_backbone": {b: fd[b] for b in eff_bbs if b in fd},
                "frame_ordinals": fd["ordinals"].tolist() if "ordinals" in fd else list(range(len(ts_np))),
            })
            g_vids.append(str(vid))
        if g_items:
            extras: list[dict[str, float]] = []
            outs = grounder.localize_batch_with_signals(
                g_items,
                clause_embs,
                clause_ids=cids,
                clause_texts=etxts,
                relations_to_prev=rels,
                extra_signals_out=extras,
            )
            for vid, (_res, vm, sa), ex in zip(g_vids, outs, extras):
                vpg_res_by_vid[vid] = (float(vm), float(sa), dict(ex))

    c_concat = l2_normalize_np(np.concatenate([l2_normalize_np(clause_embs[b]) for b in eff_bbs], axis=1))
    q_global_vec = l2_normalize_np(c_concat.mean(axis=0))
    v_pool_embs: list[np.ndarray] = []
    raw_rows: list[dict[str, float]] = []

    for idx, vid in enumerate(cand_vids):
        v_idx = vid_to_idx.get(vid)
        fd = fd_map.get(f"full::{vid}") or fd_map.get(vid)
        if v_idx is None or fd is None:
            v_pool_embs.append(np.zeros((c_concat.shape[1],), dtype=np.float32))
            raw_rows.append({"base_3bb_raw": float(base_scores[idx])})
            continue

        st_row = int(packed["reduce_starts"][v_idx])
        m_len = int(packed["lengths"][v_idx])
        pts = packed["pts_list"][v_idx]

        sim_sum = np.zeros((len(cids), m_len), dtype=np.float32)
        csls_sum = np.zeros((len(cids), m_len), dtype=np.float32)
        dis_sum = np.zeros((len(cids), m_len), dtype=np.float32)
        bb_raw_vid: dict[str, float] = {}
        used_b = 0
        used_hub = 0

        for b in eff_bbs:
            f_slice = packed["frames"][b][st_row: st_row + m_len]
            q_b = l2_normalize_np(clause_embs[b])
            s_b = (q_b @ f_slice.T).astype(np.float32)
            b_cl_max = np.max(s_b, axis=1)
            bb_raw_vid[b] = float(0.70 * np.mean(b_cl_max) + 0.30 * np.min(b_cl_max))
            sim_sum += s_b
            used_b += 1
            if b in hub_radii:
                hr = {k: v[st_row: st_row + m_len] for k, v in hub_radii[b].items()}
                csls_sum += apply_csls_and_dis_scores(s_b, hr, csls_alpha=0.5, mode="csls")
                dis_sum += apply_csls_and_dis_scores(s_b, hr, dis_tau=0.05, mode="dis")
                used_hub += 1

        sim_km = sim_sum / float(max(1, used_b))
        csls_km = (csls_sum / float(used_hub)) if used_hub > 0 else sim_km
        dis_km = (dis_sum / float(used_hub)) if used_hub > 0 else sim_km

        v_conc = packed["vid_concat"][v_idx]
        v_pool_embs.append(v_conc)

        csls_max = np.max(csls_km, axis=1)
        dis_max = np.max(dis_km, axis=1)
        global_para_cos = float(np.dot(v_conc, q_global_vec))
        xp_vals: list[float] = []
        sp2_vals: list[float] = []
        for ki in range(sim_km.shape[0]):
            row_s = sim_km[ki].astype(np.float64)
            lg = (row_s - float(np.max(row_s))) / 0.07
            w = np.exp(lg)
            w /= max(1e-12, float(np.sum(w)))
            xp_vals.append(float(np.dot(w, row_s)))
            if row_s.size == 1:
                sp2_vals.append(float(row_s[0]))
            else:
                ord_s = np.argsort(-row_s, kind="mergesort")
                i1 = int(ord_s[0])
                t1 = float(pts[i1])
                s2 = float(row_s[int(ord_s[1])])
                for i2_r in ord_s[1:]:
                    i2 = int(i2_r)
                    if abs(float(pts[i2]) - t1) >= 1.5:
                        s2 = float(row_s[i2])
                        break
                sp2_vals.append(0.5 * (float(row_s[i1]) + s2))
        px = {
            "global_para_cos": global_para_cos,
            "xpool_mean": float(np.mean(xp_vals)) if xp_vals else 0.0,
            "xpool_min": float(np.min(xp_vals)) if xp_vals else 0.0,
            "spaced_top2_mean": float(np.mean(sp2_vals)) if sp2_vals else 0.0,
        }
        dp_fwd, order_margin = compute_monotonic_temporal_dp_score(csls_km, pts, rels)
        ot_sc = compute_sinkhorn_partial_ot_score(csls_km, reg=0.08, dustbin_val=0.12, n_iters=10)

        vm, sa, ex = vpg_res_by_vid.get(vid, (0.0, 0.0, {}))
        raw_rows.append({
            "base_3bb_raw": float(base_scores[idx]),
            "_pe_bigg_raw": bb_raw_vid.get("pe_bigg", bb_raw_vid.get(eff_bbs[0], 0.0)),
            "_pe_l_raw": bb_raw_vid.get("pe_l", bb_raw_vid.get(eff_bbs[0], 0.0)),
            "_sig400_raw": bb_raw_vid.get("sig400", bb_raw_vid.get(eff_bbs[-1], 0.0)),
            "csls_mean": float(np.mean(csls_max)),
            "csls_min": float(np.min(csls_max)),
            "dis_mean": float(np.mean(dis_max)),
            "global_para_cos": px["global_para_cos"],
            "xpool_mean": px["xpool_mean"],
            "xpool_min": px["xpool_min"],
            "spaced_top2_mean": px["spaced_top2_mean"],
            "dp_forward_mean": dp_fwd,
            "order_margin": order_margin,
            "sinkhorn_ot_score": ot_sc,
            "vpg_match_score": vm,
            "vpg_span_align": sa,
            "abrr_sharpness": float(ex.get("abrr_sharpness", 0.0)),
            "seed_consensus_mean": float(ex.get("seed_consensus_mean", 1.0)),
            "seed_consensus_min": float(ex.get("seed_consensus_min", 1.0)),
            "clause_min_match": float(ex.get("clause_min_match", 0.0)),
            "clause_std_match": float(ex.get("clause_std_match", 0.0)),
            "offline_narration_bm25": float(narration_scores.get(vid, 0.0)) if narration_scores else 0.0,
        })

    for b_key, z_key in (("_pe_bigg_raw", "pe_bigg_z"), ("_pe_l_raw", "pe_l_z"), ("_sig400_raw", "sig400_z")):
        vals = np.array([r.get(b_key, 0.0) for r in raw_rows], dtype=np.float64)
        mu, sd = float(np.mean(vals)), max(1e-5, float(np.std(vals)))
        for r, v in zip(raw_rows, vals.tolist()):
            r[z_key] = (v - mu) / sd
    for r in raw_rows:
        r["weighted_3bb_z"] = (
            1.4 * r.get("pe_bigg_z", 0.0) + 1.1 * r.get("pe_l_z", 0.0) + 0.75 * r.get("sig400_z", 0.0)
        ) / 3.25

    v_mat = np.stack(v_pool_embs, axis=0)
    krec = compute_local_k_reciprocal_scores(base_scores, v_mat, k1=6, k2=3, alpha=0.30)
    for row, kr in zip(raw_rows, krec.tolist()):
        row["k_reciprocal_score"] = float(kr)

    return ListwiseFeatureExtractor.build_pool_matrix(raw_rows)
