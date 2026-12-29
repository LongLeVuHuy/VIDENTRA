"""Train VLM-free listwise rerankers (LightGBMLambdaRank + CrossVideoSetReranker) strictly on train_clean.

Zero Leakage:
- Uses ONLY `train_clean` manifest & features (`2,400` videos) + `query_bank_train_clean.npz`.
- Verifies `0` source_group_id overlap with `tune`, `valid_confirm`, `test`, `fresh_test`.
- Uses internal 80/20 `source_group_id`-disjoint split for early stopping.
- Applies False-Negative Masking for near-duplicate training captions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.ranking.fast_reranker import (
    CrossVideoSetReranker,
    LISTWISE_FEATURE_NAMES,
    LightGBMLambdaRankReranker,
    ListwiseFeatureExtractor,
    apply_csls_and_dis_scores,
    compute_gallery_hubness_radii,
    compute_local_k_reciprocal_scores,
    compute_monotonic_temporal_dp_score,
    compute_paragraph_and_xpool_scores,
    compute_sinkhorn_partial_ot_score,
)
from videntra.ranking.vedje_reranker import l2_normalize_np

BACKBONES: tuple[str, ...] = ("pe_bigg", "pe_l", "sig400")


def verify_zero_overlap(work_root: Path) -> None:
    sgs: dict[str, set[str]] = {}
    for sp in ("train_clean", "tune", "valid_confirm", "test", "fresh_test"):
        mp = work_root / "splits" / f"{sp}_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        sgs[sp] = {str(x) for x in m.get("activitynet", {}).get("source_groups", [])}
    for sp in ("tune", "valid_confirm", "test", "fresh_test"):
        ov = sgs["train_clean"] & sgs[sp]
        if ov:
            raise AssertionError(f"Leakage detected between train_clean and {sp}: {len(ov)} overlapping groups")


def build_packed_gallery(
    store: Mapping[str, Any],
    query_bank: Mapping[str, np.ndarray] | None = None,
    *,
    backbones: Sequence[str] = BACKBONES,
    k_hub: int = 20,
    dis_tau: float = 0.05,
) -> dict[str, Any]:
    """Pack frame embeddings, video mean embeddings, and query-independent hubness radii."""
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
    grounder: JointVPGTransformerGrounder | None,
    cids: Sequence[str],
    etxts: Sequence[str],
    narration_scores: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Compute full `LISTWISE_FEATURE_NAMES` matrix `(len(cand_vids), D)` for a candidate shortlist."""
    n_c = len(cand_vids)
    if n_c == 0:
        return np.zeros((0, len(LISTWISE_FEATURE_NAMES)), dtype=np.float32)

    fd_map = store["frame_data"]
    vid_to_idx = packed["vid_to_idx"]
    hub_radii = packed.get("hub_radii", {})
    eff_bbs = [b for b in BACKBONES if b in clause_embs]

    # Run VPG grounder batch if provided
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

    # Concatenate normalized clause vectors for global/xpool/concat checks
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
        # Fast X-Pool & Spaced Top-2 directly from sim_km (zero 3456d concatenation overhead)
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

    # Per-backbone Z-scores and weighted 3-BB (1.4 * pe_bigg + 1.1 * pe_l + 0.75 * sig400)
    for b_key, z_key in (("_pe_bigg_raw", "pe_bigg_z"), ("_pe_l_raw", "pe_l_z"), ("_sig400_raw", "sig400_z")):
        vals = np.array([r.get(b_key, 0.0) for r in raw_rows], dtype=np.float64)
        mu, sd = float(np.mean(vals)), max(1e-5, float(np.std(vals)))
        for r, v in zip(raw_rows, vals.tolist()):
            r[z_key] = (v - mu) / sd
    for r in raw_rows:
        r["weighted_3bb_z"] = (
            1.4 * r.get("pe_bigg_z", 0.0) + 1.1 * r.get("pe_l_z", 0.0) + 0.75 * r.get("sig400_z", 0.0)
        ) / 3.25

    # Local k-reciprocal score over candidate pool
    v_mat = np.stack(v_pool_embs, axis=0)
    krec = compute_local_k_reciprocal_scores(base_scores, v_mat, k1=6, k2=3, alpha=0.30)
    for row, kr in zip(raw_rows, krec.tolist()):
        row["k_reciprocal_score"] = float(kr)

    return ListwiseFeatureExtractor.build_pool_matrix(raw_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VLM-free listwise rerankers strictly on train_clean")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--grounder-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/vpg_sota_v4/rl"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/fast_rerankers"))
    parser.add_argument("--top-k-pool", type=int, default=24)
    parser.add_argument("--max-queries", type=int, default=2400)
    parser.add_argument("--fn-cos-thresh", type=float, default=0.88)
    parser.add_argument("--backbones", type=str, default="pe_bigg,pe_l,sig400")
    parser.add_argument("--out-model-name", type=str, default="lgbm_lambdarank.txt")
    parser.add_argument("--pools-name", type=str, default="train_clean_pools.npz")
    parser.add_argument("--skip-set-reranker", action="store_true", default=False)
    parser.add_argument("--rebuild-pools", action="store_true", default=False)
    args = parser.parse_args()

    active_bbs = tuple(b.strip() for b in str(args.backbones).split(",") if b.strip())
    if not active_bbs or any(b not in BACKBONES for b in active_bbs):
        raise ValueError(f"Invalid --backbones: {args.backbones}")

    verify_zero_overlap(args.work_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pools_npz = args.out_dir / str(args.pools_name)

    if pools_npz.is_file() and not args.rebuild_pools:
        print(f"[TrainFastReranker] Reusing cached train_clean pools: {pools_npz}", flush=True)
        d_p = np.load(str(pools_npz), allow_pickle=True)
        features_list = list(d_p["features_list"])
        labels_list = list(d_p["labels_list"])
        source_groups = [str(x) for x in d_p["source_groups"].tolist()]
    else:
        print(f"[TrainFastReranker] Loading train_clean store + query bank (backbones={active_bbs})...", flush=True)
        store = _load_split_feature_store(args.work_root, "train_clean")
        print("[TrainFastReranker] Store loaded, building packed gallery + hubness radii...", flush=True)
        qb_npz = np.load(str(args.work_root / "query_bank_train_clean.npz"), allow_pickle=False)
        qb = {k: qb_npz[k] for k in qb_npz.files}
        packed = build_packed_gallery(store, qb, backbones=active_bbs, k_hub=20, dis_tau=0.05)
        print(f"[TrainFastReranker] Packed gallery ready: {len(packed['vids'])} videos.", flush=True)

        manifest = json.loads((args.work_root / "splits" / "train_clean_manifest.json").read_text(encoding="utf-8"))
        records = list(manifest["activitynet"]["records"])[: int(args.max_queries)]
        tmap = store["text_str_to_idx"]
        tvecs = store["text_vecs"]
        vids_gallery = packed["vids"]
        vid_to_idx = packed["vid_to_idx"]
        reduce_starts = packed["reduce_starts"]

        # Map each video_id to its normalized full-query text embedding for false-negative masking
        vid_q_vecs: dict[str, np.ndarray] = {}
        for r in records:
            qt = str(r["query_text"]).strip()
            if qt in tmap:
                ti = int(tmap[qt])
                qv = l2_normalize_np(
                    np.concatenate([l2_normalize_np(tvecs[b][ti]) for b in active_bbs], axis=0)
                )
                vid_q_vecs[str(r["video_id"])] = qv

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        grounder = JointVPGTransformerGrounder.from_dirs(
            [args.grounder_dir], device=device, apply_order_projection=True
        )
        # Keep FP16 gallery tensors on CUDA for fast Stage-1 shortlist (~2ms vs 500ms CPU)
        frames_gpu: dict[str, torch.Tensor] | None = None
        reduce_starts_gpu: torch.Tensor | None = None
        if device.type == "cuda":
            frames_gpu = {
                b: torch.from_numpy(packed["frames"][b]).to(device=device, dtype=torch.float16)
                for b in active_bbs
            }
            reduce_starts_gpu = torch.from_numpy(reduce_starts).to(device=device)

        features_list = []
        labels_list = []
        source_groups = []
        fn_masked_total = 0
        t0 = time.perf_counter()

        for qi, rec in enumerate(records, start=1):
            gt_vid = str(rec["video_id"])
            sg = str(rec.get("source_group_id") or gt_vid)
            evs = list(rec["events"])
            cids = [str(ev["clause_id"]) for ev in evs]
            etxts = [str(ev["text"]).strip() for ev in evs]
            rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
            if any(t not in tmap for t in etxts) or gt_vid not in vid_to_idx:
                continue

            t_idxs = [int(tmap[t]) for t in etxts]
            cl_embs = {b: l2_normalize_np(tvecs[b][t_idxs]) for b in active_bbs}

            # Vectorized Stage-1 similarity over all train_clean frames
            n_rows = int(packed["frames"][active_bbs[0]].shape[0])
            if frames_gpu is not None and reduce_starts_gpu is not None:
                s_sum_t = torch.zeros((n_rows, len(etxts)), device=device, dtype=torch.float16)
                for b in active_bbs:
                    qb_t = torch.from_numpy(cl_embs[b]).to(device=device, dtype=torch.float16)
                    s_sum_t += frames_gpu[b] @ qb_t.T
                s_mean_np = (s_sum_t.float() / float(len(active_bbs))).cpu().numpy()
                vid_cl_max = np.maximum.reduceat(s_mean_np, reduce_starts, axis=0)
            else:
                s_sum = np.zeros((n_rows, len(etxts)), dtype=np.float32)
                for b in active_bbs:
                    s_sum += packed["frames"][b] @ cl_embs[b].T
                s_mean = s_sum / float(len(active_bbs))
                vid_cl_max = np.maximum.reduceat(s_mean, reduce_starts, axis=0)
            s1_scores = 0.70 * vid_cl_max.mean(axis=1) + 0.30 * vid_cl_max.min(axis=1)

            top_idx = np.argsort(-s1_scores, kind="mergesort")[: int(args.top_k_pool)]
            cand_vids = [vids_gallery[int(i)] for i in top_idx]
            cand_scores = [float(s1_scores[int(i)]) for i in top_idx]
            if gt_vid not in cand_vids:
                cand_vids[-1] = gt_vid
                cand_scores[-1] = float(s1_scores[vid_to_idx[gt_vid]])

            # False-negative masking: drop high-similarity non-GT captions from negative set
            qt = str(rec["query_text"]).strip()
            q_full = vid_q_vecs.get(gt_vid)
            filtered_vids: list[str] = []
            filtered_scores: list[float] = []
            for v, sc in zip(cand_vids, cand_scores):
                if v != gt_vid and q_full is not None and v in vid_q_vecs:
                    if float(np.dot(q_full, vid_q_vecs[v])) >= float(args.fn_cos_thresh):
                        fn_masked_total += 1
                        continue
                filtered_vids.append(v)
                filtered_scores.append(sc)

            if len(filtered_vids) < 2:
                continue
            x_pool = extract_pool_candidate_features(
                cand_vids=filtered_vids,
                base_scores=filtered_scores,
                clause_embs=cl_embs,
                rels=rels,
                packed=packed,
                store=store,
                grounder=grounder,
                cids=cids,
                etxts=etxts,
            )
            y_pool = np.array([1.0 if v == gt_vid else 0.0 for v in filtered_vids], dtype=np.float32)
            features_list.append(x_pool)
            labels_list.append(y_pool)
            source_groups.append(sg)

            if qi % 100 == 0 or qi == 10 or qi == len(records):
                print(
                    f"  [pools {qi}/{len(records)}] kept={len(features_list)} fn_masked={fn_masked_total} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        del grounder, frames_gpu, reduce_starts_gpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        np.savez_compressed(
            pools_npz,
            features_list=np.array(features_list, dtype=object),
            labels_list=np.array(labels_list, dtype=object),
            source_groups=np.asarray(source_groups),
        )
        print(f"[TrainFastReranker] Saved pools: {pools_npz} (n={len(features_list)})", flush=True)

    # Train LightGBM LambdaRank (CPU)
    lgbm = LightGBMLambdaRankReranker()
    lgbm_info = lgbm.fit(features_list, labels_list, source_groups=source_groups, val_fraction=0.20, seed=42)
    lgbm_path = args.out_dir / str(args.out_model_name)
    lgbm.save(lgbm_path)
    print(f"[TrainFastReranker] LightGBM saved to {lgbm_path}: {lgbm_info}", flush=True)

    if args.skip_set_reranker:
        receipt_1bb = {
            "train_split": "train_clean",
            "backbones": list(active_bbs),
            "num_pools": len(features_list),
            "feature_names": list(LISTWISE_FEATURE_NAMES),
            "lgbm_info": lgbm_info,
            "lgbm_sha256": hashlib.sha256(lgbm_path.read_bytes()).hexdigest(),
            "zero_overlap_verified": True,
        }
        r_name = f"train_receipt_{'_'.join(active_bbs)}.json"
        (args.out_dir / r_name).write_text(json.dumps(receipt_1bb, indent=2), encoding="utf-8")
        return

    # Train Cross-Video Set Transformer (GPU/CPU)
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    set_reranker = CrossVideoSetReranker(in_dim=len(LISTWISE_FEATURE_NAMES), d_model=64, n_heads=4, n_layers=2)
    set_info = set_reranker.fit_pools(
        features_list,
        labels_list,
        source_groups=source_groups,
        val_fraction=0.20,
        epochs=35,
        lr=2e-3,
        seed=42,
        device=dev_str,
    )
    set_path = args.out_dir / "cross_video_set_reranker.pt"
    set_reranker.save(set_path)
    print(f"[TrainFastReranker] SetTransformer saved to {set_path}: {set_info}", flush=True)

    receipt = {
        "train_split": "train_clean",
        "num_pools": len(features_list),
        "feature_names": list(LISTWISE_FEATURE_NAMES),
        "lgbm_info": lgbm_info,
        "lgbm_sha256": hashlib.sha256(lgbm_path.read_bytes()).hexdigest(),
        "set_info": set_info,
        "set_sha256": hashlib.sha256(set_path.read_bytes()).hexdigest(),
        "zero_overlap_verified": True,
    }
    (args.out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
