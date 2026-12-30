"""Shared ActivityNet Stage-1 calibration, split, and blinded feature helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.query.rules import decompose_query_event_chain
from videntra.storage.feature_store import load_split_feature_store

DEFAULT_UPGRADE_SEED = 20261125
DEFAULT_WEIGHTS: dict[str, float] = {"pe_bigg": 1.40, "pe_l": 1.10, "sig400": 0.75}


def load_locked_stage1_hparams(work_root: Path | str) -> dict[str, Any]:
    """Load locked Stage-1 hyperparameters from champion receipt or tune selection."""
    root = Path(work_root)
    lock_p = root / "champion_lock_receipt.json"
    if lock_p.is_file():
        return dict(json.loads(lock_p.read_text(encoding="utf-8"))["hparams"])
    sel_p = root / "tune" / "tune_selected_config.json"
    return dict(json.loads(sel_p.read_text(encoding="utf-8"))["hparams"])


def split_train_clean_internal(
    manifest: Mapping[str, Any],
    *,
    val_count: int = 300,
    seed: int = DEFAULT_UPGRADE_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically split ``train_clean`` into ``train_sub`` and ``internal_val`` with zero overlap."""
    recs = [
        dict(r)
        for r in manifest["activitynet"]["records"]
        if r.get("task_kind") == "captions" and r.get("annotation_source") != "val_2"
    ]
    recs.sort(
        key=lambda r: (
            hashlib.sha256(f"{int(seed)}:internal_val:{r['source_group_id']}".encode("utf-8")).hexdigest(),
            str(r["video_id"]),
        )
    )
    n_val = max(1, min(int(val_count), len(recs) - 1))
    val_recs = recs[:n_val]
    tr_recs = recs[n_val:]
    val_gids = {str(r["source_group_id"]) for r in val_recs}
    tr_gids = {str(r["source_group_id"]) for r in tr_recs}
    if val_gids & tr_gids:
        raise AssertionError(f"Internal train/val leakage: {len(val_gids & tr_gids)} shared groups")

    def _pack(sp_name: str, sub_recs: list[dict[str, Any]]) -> dict[str, Any]:
        vids = sorted(str(r["video_id"]) for r in sub_recs)
        return {
            "split": sp_name,
            "seed": int(seed),
            "activitynet": {"source_groups": vids, "gallery_video_ids": vids, "records": sub_recs},
            "youcook2": {"source_groups": [], "gallery_video_ids": [], "records": []},
        }

    return _pack("train_sub", tr_recs), _pack("internal_val", val_recs)


def collect_blinded_split_items(
    manifest: Mapping[str, Any],
    *,
    limit_anet_vids: int | None = None,
    limit_yc2_vids: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct STRICTLY blinded video extract items + blinded text items (ZERO GT labels)."""
    video_items_map: dict[str, dict[str, Any]] = {}
    texts_map: dict[str, str] = {}

    anet_recs = manifest["activitynet"]["records"]
    yc2_recs = manifest["youcook2"]["records"]

    rel_by_vid: dict[str, str] = {}
    for r in anet_recs + yc2_recs:
        rel_by_vid[str(r["video_id"])] = str(r["media_rel_path"])

    allowed_anet = set(
        manifest["activitynet"]["gallery_video_ids"][:limit_anet_vids]
        if limit_anet_vids
        else manifest["activitynet"]["gallery_video_ids"]
    )
    allowed_yc2 = set(
        manifest["youcook2"]["gallery_video_ids"][:limit_yc2_vids]
        if limit_yc2_vids
        else manifest["youcook2"]["gallery_video_ids"]
    )

    for vid in sorted(allowed_anet | allowed_yc2):
        if vid in rel_by_vid:
            item_id = f"full::{vid}"
            video_items_map[item_id] = {
                "item_id": item_id,
                "video_id": vid,
                "rel_path": rel_by_vid[vid],
                "clip_start_sec": None,
                "clip_end_sec": None,
            }

    for r in anet_recs + yc2_recs:
        if r["task_kind"] != "videocomp":
            continue
        vid = str(r["video_id"])
        if vid not in allowed_anet and vid not in allowed_yc2:
            continue
        st = float(r.get("clip_start_sec", 0.0))
        et = float(r.get("clip_end_sec", 0.0))
        o_et = float(r.get("orig_end_sec", 0.0))
        is_trimmed = st > 0.05 or (o_et > 0.0 and et > st and et + 0.05 < o_et)
        if is_trimmed:
            item_id = f"clip::{r['pair_id']}"
            video_items_map[item_id] = {
                "item_id": item_id,
                "video_id": vid,
                "rel_path": r["media_rel_path"],
                "clip_start_sec": st,
                "clip_end_sec": et,
            }

        for txt_field in ("positive_text", "negative_text"):
            raw_t = str(r[txt_field]).strip()
            texts_map.setdefault(raw_t, raw_t)
            for ec in decompose_query_event_chain(raw_t):
                texts_map.setdefault(ec.text, ec.text)

    for r in anet_recs:
        if r["task_kind"] != "captions" or str(r["video_id"]) not in allowed_anet:
            continue
        qt = str(r["query_text"]).strip()
        texts_map.setdefault(qt, qt)
        for ev in r["events"]:
            ev_t = str(ev["text"]).strip()
            texts_map.setdefault(ev_t, ev_t)
        for ec in decompose_query_event_chain(qt):
            texts_map.setdefault(ec.text, ec.text)

    video_items = [video_items_map[k] for k in sorted(video_items_map)]
    text_items = [
        {"text_id": f"t_{idx:06d}", "text": txt}
        for idx, txt in enumerate(sorted(texts_map.keys()))
    ]
    return video_items, text_items


def save_text_vocab(text_items: Sequence[Mapping[str, Any]], path: Path | str) -> None:
    """Persist blinded text vocabulary JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(list(text_items), ensure_ascii=False), encoding="utf-8")


def build_or_load_tune_query_bank(
    work_root: Path | str,
    *,
    max_bank_texts: int = 1200,
) -> dict[str, np.ndarray]:
    """Build inductive Query-Bank strictly from ``Tune`` split features."""
    root = Path(work_root)
    bank_path = root / "tune" / "tune_query_bank.npz"
    if bank_path.is_file():
        d = np.load(bank_path, allow_pickle=False)
        out = {b: d[b].astype(np.float32) for b in ("pe_bigg", "pe_l", "sig400") if b in d}
        d.close()
        return out

    manifest = json.loads((root / "splits" / "tune_manifest.json").read_text(encoding="utf-8"))
    store = load_split_feature_store(root, "tune")
    tmap = store["text_str_to_idx"]
    tvecs = store["text_vecs"]
    idxs: list[int] = []
    seen_txt: set[str] = set()
    for r in manifest["activitynet"]["records"]:
        if r["task_kind"] != "captions":
            continue
        qt = str(r.get("query_text") or "").strip()
        if qt and qt in tmap and qt not in seen_txt:
            seen_txt.add(qt)
            idxs.append(tmap[qt])
        for ev in r.get("events", []):
            et = str(ev.get("text") or "").strip()
            if et and et in tmap and et not in seen_txt:
                seen_txt.add(et)
                idxs.append(tmap[et])
        if len(idxs) >= max_bank_texts:
            break

    idxs = idxs[:max_bank_texts]
    out: dict[str, np.ndarray] = {}
    for b in ("pe_bigg", "pe_l", "sig400"):
        mat = tvecs[b][idxs].astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.maximum(norms, 1e-12)
        out[b] = mat
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bank_path, **out)
    return out


def build_captions_stage1_ctx(
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
    query_bank: Mapping[str, np.ndarray] | None,
    weights: Mapping[str, float],
    dense_topk: int,
) -> dict[str, Any]:
    """Precompute Stage-1 ActivityNet Captions gallery tensors & batched SGEMM matrices."""
    fdata = store["frame_data"]
    tmap = store["text_str_to_idx"]
    tvecs = store["text_vecs"]
    w = dict(weights)
    w_sum = sum(w.values())

    anet_gallery = [str(v) for v in manifest["activitynet"]["gallery_video_ids"] if f"full::{v}" in fdata]
    indexed_anet = set(anet_gallery)
    vid_to_idx: dict[str, int] = {vid: i for i, vid in enumerate(anet_gallery)}

    g_mean: dict[str, np.ndarray] = {}
    g_frames_flat: dict[str, np.ndarray] = {}
    g_vid_slices: list[tuple[int, int]] = []
    hub_mean: dict[str, np.ndarray] = {}
    for b in ("pe_bigg", "pe_l", "sig400"):
        mats = []
        f_blocks = []
        off = 0
        for vid in anet_gallery:
            f_b = fdata[f"full::{vid}"][b]
            m = np.mean(f_b, axis=0)
            m /= max(1e-12, float(np.linalg.norm(m)))
            mats.append(m)
            if b == "pe_bigg":
                g_vid_slices.append((off, off + len(f_b)))
                off += len(f_b)
            f_blocks.append(f_b)
        g_mean[b] = np.vstack(mats).astype(np.float32) if mats else np.zeros((0, 1), dtype=np.float32)
        g_frames_flat[b] = np.vstack(f_blocks).astype(np.float32) if f_blocks else np.zeros((0, 1), dtype=np.float32)
        if query_bank and b in query_bank and len(g_mean[b]) > 0 and len(query_bank[b]) > 0:
            qb_sims = g_mean[b] @ query_bank[b].T
            hub_mean[b] = np.mean(qb_sims, axis=1).astype(np.float32)
        else:
            hub_mean[b] = np.zeros(len(anet_gallery), dtype=np.float32)

    rel_by_vid: dict[str, str] = {}
    for r in manifest["activitynet"]["records"] + manifest["youcook2"]["records"]:
        rel_by_vid[str(r["video_id"])] = str(r["media_rel_path"])

    cap_queries: list[dict[str, Any]] = []
    seen_q_vids: set[str] = set()
    for r in manifest["activitynet"]["records"]:
        if r["task_kind"] != "captions":
            continue
        vid = str(r["video_id"])
        if r.get("annotation_source") == "val_2":
            continue
        if vid in seen_q_vids:
            continue
        seen_q_vids.add(vid)
        cap_queries.append(r)

    cap_text_list: list[str] = []
    cap_text_seen: dict[str, int] = {}
    for q in cap_queries:
        for txt_s in [str(q["query_text"]).strip()] + [str(ev["text"]).strip() for ev in q["events"]]:
            if txt_s in tmap and txt_s not in cap_text_seen:
                cap_text_seen[txt_s] = len(cap_text_list)
                cap_text_list.append(txt_s)

    cap_tidxs = [tmap[t] for t in cap_text_list]
    g_sim_by_b: dict[str, np.ndarray] = {}
    f_sim_fused = (
        np.zeros((len(g_frames_flat["pe_bigg"]), len(cap_tidxs)), dtype=np.float32)
        if (cap_tidxs and len(g_frames_flat["pe_bigg"]) > 0)
        else np.zeros((0, 0), dtype=np.float32)
    )
    f_sim_by_b: dict[str, np.ndarray] = {}
    if cap_tidxs and len(anet_gallery) > 0:
        for b in ("pe_bigg", "pe_l", "sig400"):
            t_mat_b = tvecs[b][cap_tidxs]
            g_sim_by_b[b] = g_mean[b] @ t_mat_b.T
            f_b_sim = g_frames_flat[b] @ t_mat_b.T
            f_sim_by_b[b] = f_b_sim
            f_sim_fused += (w[b] / w_sum) * f_b_sim

    dense_topk_z_by_b: dict[str, np.ndarray] = {}
    clause_topk_z = np.zeros((len(anet_gallery), len(cap_tidxs)), dtype=np.float32)
    if cap_tidxs and len(anet_gallery) > 0:
        kk_e = min(4, 48)
        raw_cl = np.empty((len(anet_gallery), len(cap_tidxs)), dtype=np.float32)
        for vi, (st_i, en_i) in enumerate(g_vid_slices):
            seg = f_sim_fused[st_i:en_i]
            kk = min(kk_e, len(seg))
            raw_cl[vi] = np.mean(np.partition(seg, -kk, axis=0)[-kk:], axis=0)
        mu_c = np.mean(raw_cl, axis=0, keepdims=True)
        sd_c = np.maximum(1e-6, np.std(raw_cl, axis=0, keepdims=True))
        clause_topk_z = (raw_cl - mu_c) / sd_c

        for b in ("pe_bigg", "pe_l", "sig400"):
            fb = f_sim_by_b[b]
            raw_d = np.empty((len(anet_gallery), len(cap_tidxs)), dtype=np.float32)
            for vi, (st_i, en_i) in enumerate(g_vid_slices):
                seg = fb[st_i:en_i]
                kk = min(dense_topk, len(seg))
                raw_d[vi] = np.mean(np.partition(seg, -kk, axis=0)[-kk:], axis=0)
            mu_d = np.mean(raw_d, axis=0, keepdims=True)
            sd_d = np.maximum(1e-6, np.std(raw_d, axis=0, keepdims=True))
            dense_topk_z_by_b[b] = (raw_d - mu_d) / sd_d

    return {
        "anet_gallery": anet_gallery,
        "indexed_anet": indexed_anet,
        "vid_to_idx": vid_to_idx,
        "g_frames_flat": g_frames_flat,
        "g_vid_slices": g_vid_slices,
        "hub_mean": hub_mean,
        "rel_by_vid": rel_by_vid,
        "cap_queries": cap_queries,
        "cap_text_seen": cap_text_seen,
        "g_sim_by_b": g_sim_by_b,
        "f_sim_fused": f_sim_fused,
        "dense_topk_z_by_b": dense_topk_z_by_b,
        "clause_topk_z": clause_topk_z,
    }


def compute_stage1_calibrated_rankings(
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
    query_bank: Mapping[str, np.ndarray] | None,
    hparams: Mapping[str, Any],
    *,
    top_k_cand: int = 20,
) -> dict[str, Any]:
    """Compute strictly blinded Stage-1 calibrated scores & top-K rankings (NO GT accessed)."""
    w = dict(hparams.get("weights") or DEFAULT_WEIGHTS)
    dense_topk = max(1, int(hparams.get("dense_topk", 6)))
    qb_alpha = float(hparams.get("qb_alpha", 0.0))
    dense_pool_alpha = float(hparams.get("dense_pool_alpha", 0.0))
    clause_ret_alpha = float(hparams.get("clause_ret_alpha", 0.45))

    ctx = build_captions_stage1_ctx(manifest, store, query_bank, w, dense_topk)
    anet_gallery = list(ctx["anet_gallery"])
    hub_mean = ctx["hub_mean"]
    cap_queries = list(ctx["cap_queries"])
    cap_text_seen = ctx["cap_text_seen"]
    g_sim_by_b = ctx["g_sim_by_b"]
    dense_topk_z_by_b = ctx["dense_topk_z_by_b"]
    clause_topk_z = ctx["clause_topk_z"]
    tmap = store["text_str_to_idx"]

    ranked_by_qid: dict[str, list[tuple[str, float]]] = {}
    for q in cap_queries:
        qid = str(q["query_id"])
        qt = str(q["query_text"]).strip()
        if qt not in tmap or qt not in cap_text_seen:
            continue
        qt_loc = cap_text_seen[qt]
        cal_scores = np.zeros(len(anet_gallery), dtype=np.float32)
        for b in ("pe_bigg", "pe_l", "sig400"):
            s_b = g_sim_by_b[b][:, qt_loc]
            s_qb = s_b - qb_alpha * hub_mean[b]
            z_qb = (s_qb - float(np.mean(s_qb))) / max(1e-6, float(np.std(s_qb)))
            if dense_pool_alpha > 0.0:
                z_mix = (1.0 - dense_pool_alpha) * z_qb + dense_pool_alpha * dense_topk_z_by_b[b][:, qt_loc]
            else:
                z_mix = z_qb
            cal_scores += w[b] * z_mix

        ev_z_list = []
        for ev in q["events"]:
            et = str(ev["text"]).strip()
            if et in tmap and et in cap_text_seen:
                ev_z_list.append(clause_topk_z[:, cap_text_seen[et]])
        if ev_z_list and clause_ret_alpha != 0.0:
            cal_scores = cal_scores + clause_ret_alpha * np.mean(np.stack(ev_z_list, axis=0), axis=0)

        ord_idx = np.argsort(-cal_scores, kind="mergesort")[:top_k_cand]
        ranked_by_qid[qid] = [(anet_gallery[int(i)], float(cal_scores[int(i)])) for i in ord_idx]

    return {"ctx": ctx, "ranked_by_qid": ranked_by_qid}
