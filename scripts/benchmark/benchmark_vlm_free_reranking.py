"""Comprehensive Zero-Leakage Benchmark for VLM-Free Reranking Methods & Combinations.

Produces:
- Table 1: Tune 200q Local E2E (220 videos) — individual methods, combinations, real RTX 3060 latency & VRAM.
- Table 2: Tune 400q 3-BB (400 videos) + optional single-shot Valid-Confirm 400q for locked Champion.
- Table 3: Interactive Relevance Feedback (<5ms Rocchio/Bayesian) & MMR Diversity simulation.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sqlite3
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

from scripts.ablate_h1_multiscale_fusion import BACKBONE_DIMS_3BB, _detailed_bucket_metrics, _stats_ms
from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
from scripts.train_fast_rerankers import (
    BACKBONES,
    build_packed_gallery,
    extract_pool_candidate_features,
    verify_zero_overlap,
)
from videntra.config.paths import resolve_env_db_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import paired_source_group_bootstrap_ci
from videntra.evaluation.receipts import collect_provenance, default_unique_receipt_path, write_json_exclusive
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.ranking.fast_reranker import (
    CrossVideoSetReranker,
    LISTWISE_FEATURE_NAMES,
    LightGBMLambdaRankReranker,
    score_offline_narrations,
)
from videntra.ranking.relevance_feedback import apply_mmr_rerank, apply_rocchio_bayesian_feedback
from videntra.ranking.vedje_reranker import l2_normalize_np


def _zscore(vals: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return arr
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd < 1e-6:
        return np.zeros_like(arr)
    return (arr - mu) / sd


def _load_220_indexed_vids(db_path: Path) -> set[str]:
    con = sqlite3.connect(str(db_path))
    try:
        return {str(r[0]) for r in con.execute("SELECT video_id FROM Videos").fetchall()}
    finally:
        con.close()


def _video_retrieval_stats(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = max(1, len(ranks))
    return {
        "n": len(ranks),
        "hit_at_1": round(sum(1 for r in ranks if r == 1) / n, 6),
        "hit_at_1_count": sum(1 for r in ranks if r == 1),
        "hit_at_5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 6),
        "hit_at_5_count": sum(1 for r in ranks if r is not None and r <= 5),
        "hit_at_10": round(sum(1 for r in ranks if r is not None and r <= 10) / n, 6),
        "recall_at_20": round(sum(1 for r in ranks if r is not None and r <= 20) / n, 6),
        "mrr_at_20": round(float(np.mean([1.0 / r if (r is not None and r <= 20) else 0.0 for r in ranks])), 6),
    }


def _collect_split_pool_cache(
    *,
    split: str,
    work_root: Path,
    grounder_dir: Path,
    max_queries: int,
    gallery_filter_vids: set[str] | None,
    span2d_mode: str,
    span2d_gain_thresh: float,
    top_k_pool: int = 24,
    db_path: Path | None = None,
    dense_npz_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage-1 + VPG grounder once per split and extract all non-GT features for fast/clean ablation."""
    store = _load_split_feature_store(work_root, split)
    if gallery_filter_vids is not None:
        filtered_fd = {
            k: v
            for k, v in store["frame_data"].items()
            if (k[6:] if k.startswith("full::") else k) in gallery_filter_vids
        }
        store = {**store, "frame_data": filtered_fd}

    qb_npz = np.load(str(work_root / "query_bank_train_clean.npz"), allow_pickle=False)
    qb = {k: qb_npz[k] for k in qb_npz.files}
    packed = build_packed_gallery(store, qb, k_hub=20, dis_tau=0.05)

    manifest = json.loads((work_root / "splits" / f"{split}_manifest.json").read_text(encoding="utf-8"))
    cap_queries = [
        r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"
    ][: int(max_queries)]

    tmap = store["text_str_to_idx"]
    tvecs = store["text_vecs"]
    vids_gal = packed["vids"]
    reduce_starts = packed["reduce_starts"]
    idx_map = {n: i for i, n in enumerate(LISTWISE_FEATURE_NAMES)}

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    grounder = JointVPGTransformerGrounder.from_dirs(
        [grounder_dir],
        device=device,
        apply_order_projection=True,
        span2d_mode=span2d_mode,
        span2d_gain_thresh=span2d_gain_thresh,
        span2d_blend=1.0,
    )

    sig_enc = None
    if dense_npz_path is not None and dense_npz_path.is_file():
        sig_enc = OnlineMultiBackboneTextEncoder(device="cpu")

    per_query: dict[str, dict[str, Any]] = {}
    gv_preds: dict[str, Any] = {}
    base_lat_ms: list[float] = []
    feat_lat_ms: list[float] = []

    for qi, q in enumerate(cap_queries, start=1):
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: l2_normalize_np(tvecs[b][t_idxs]) for b in BACKBONES}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Vectorized Stage-1 over gallery
        n_rows = int(packed["frames"]["pe_bigg"].shape[0])
        s_sum = np.zeros((n_rows, len(etxts)), dtype=np.float32)
        for b in BACKBONES:
            s_sum += packed["frames"][b] @ cl_embs[b].T
        s_mean = s_sum / 3.0
        vid_cl_max = np.maximum.reduceat(s_mean, reduce_starts, axis=0)
        s1_scores = 0.70 * vid_cl_max.mean(axis=1) + 0.30 * vid_cl_max.min(axis=1)

        top_idx = np.argsort(-s1_scores, kind="mergesort")[: int(top_k_pool)]
        cand_vids = [vids_gal[int(i)] for i in top_idx]
        cand_scores = [float(s1_scores[int(i)]) for i in top_idx]

        # Run VPG grounder batch on Top-24 candidates
        g_items: list[dict[str, Any]] = []
        for vid in cand_vids:
            fd = store["frame_data"].get(f"full::{vid}") or store["frame_data"].get(vid)
            ts_np = np.asarray(fd["pts_sec"], dtype=np.float64)
            dur_v = max(1.0, float(fd.get("duration", 0.0)), float(ts_np[-1]))
            g_items.append({
                "timestamps_sec": ts_np,
                "duration_sec": dur_v,
                "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONES if b in fd},
                "frame_ordinals": fd["ordinals"].tolist() if "ordinals" in fd else list(range(len(ts_np))),
            })
        extras: list[dict[str, float]] = []
        g_outs = grounder.localize_batch_with_signals(
            g_items,
            cl_embs,
            clause_ids=cids,
            clause_texts=etxts,
            relations_to_prev=rels,
            extra_signals_out=extras,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        base_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        t_f0 = time.perf_counter()
        nar_scores = None
        if db_path is not None and db_path.is_file():
            q_sig = None
            qt = str(q["query_text"]).strip()
            if qt in tmap:
                q_sig = l2_normalize_np(tvecs["sig400"][int(tmap[qt])])
            elif sig_enc is not None:
                q_sig = l2_normalize_np(sig_enc.encode_clauses([qt], backbones=("sig400",))["sig400"][0])
            nar_scores = score_offline_narrations(
                qt,
                cand_vids,
                db_path=db_path,
                dense_npz_path=dense_npz_path,
                query_vec=q_sig,
            )

        pool_mat = extract_pool_candidate_features(
            cand_vids=cand_vids,
            base_scores=cand_scores,
            clause_embs=cl_embs,
            rels=rels,
            packed=packed,
            store=store,
            grounder=None,  # reuse g_outs already computed
            cids=cids,
            etxts=etxts,
            narration_scores=nar_scores,
        )
        # Inject VPG outputs into pool_mat and recompute VPG z-scores
        vm_col = np.array([float(o[1]) for o in g_outs], dtype=np.float32)
        sa_col = np.array([float(o[2]) for o in g_outs], dtype=np.float32)
        pool_mat[:, idx_map["vpg_match_score"]] = vm_col
        pool_mat[:, idx_map["vpg_match_z"]] = _zscore(vm_col).astype(np.float32)
        pool_mat[:, idx_map["vpg_span_align"]] = sa_col
        pool_mat[:, idx_map["vpg_span_align_z"]] = _zscore(sa_col).astype(np.float32)
        for ri, ex in enumerate(extras):
            for k_ex in (
                "abrr_sharpness",
                "seed_consensus_mean",
                "seed_consensus_min",
                "clause_min_match",
                "clause_std_match",
            ):
                pool_mat[ri, idx_map[k_ex]] = float(ex.get(k_ex, 0.0))
        feat_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)

        spans_by_vid = {
            vid: [dict(sp.to_dict()) for sp in res_v.spans]
            for vid, (res_v, _vm, _sa) in zip(cand_vids, g_outs)
        }
        v_embs_pool = {
            vid: packed["vid_concat"][packed["vid_to_idx"][vid]]
            for vid in cand_vids
            if vid in packed["vid_to_idx"]
        }
        q_concat = l2_normalize_np(np.mean(np.concatenate([cl_embs[b] for b in BACKBONES], axis=1), axis=0))

        per_query[qid] = {
            "cand_vids": cand_vids,
            "pool_mat": pool_mat,
            "spans_by_vid": spans_by_vid,
            "v_embs_pool": v_embs_pool,
            "q_concat": q_concat,
        }

        # Given-Video spans
        if gt_vid in spans_by_vid:
            gv_sp = spans_by_vid[gt_vid]
        else:
            fd_gt = store["frame_data"].get(f"full::{gt_vid}") or store["frame_data"].get(gt_vid)
            ts_gt = np.asarray(fd_gt["pts_sec"], dtype=np.float64)
            dur_gt = max(1.0, float(fd_gt.get("duration", 0.0)), float(ts_gt[-1]))
            res_gt, _, _ = grounder.localize_with_signals(
                ts_gt,
                dur_gt,
                {b: fd_gt[b] for b in BACKBONES},
                cl_embs,
                clause_ids=cids,
                clause_texts=etxts,
                relations_to_prev=rels,
                frame_ordinals=fd_gt["ordinals"].tolist() if "ordinals" in fd_gt else None,
            )
            gv_sp = [dict(sp.to_dict()) for sp in res_gt.spans]
        gv_preds[qid] = {"ranked_video_ids": [gt_vid], "top_k_results": [{"video_id": gt_vid, "event_spans": gv_sp}]}

        if qi % 100 == 0 or qi == len(cap_queries):
            print(f"  [{split} pool {qi}/{len(cap_queries)}]", flush=True)

    peak_vram_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_vram_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "split": split,
        "queries": cap_queries,
        "per_query": per_query,
        "gv_preds": gv_preds,
        "base_lat_ms": base_lat_ms,
        "feat_lat_ms": feat_lat_ms,
        "peak_vram_alloc_mib": peak_vram_alloc,
        "peak_vram_res_mib": peak_vram_res,
    }


def _score_variant(
    variant_name: str,
    cache: Mapping[str, Any],
    *,
    lgbm: LightGBMLambdaRankReranker | None = None,
    set_reranker: CrossVideoSetReranker | None = None,
    baseline_vh1_hits: Mapping[str, int] | None = None,
    baseline_fc1_hits: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, int], dict[str, int]]:
    idx_map = {n: i for i, n in enumerate(LISTWISE_FEATURE_NAMES)}
    queries = cache["queries"]
    per_query = cache["per_query"]

    e2e_preds: dict[str, Any] = {}
    ranks: list[int | None] = []
    rerank_ms: list[float] = []
    vh1_hits: dict[str, int] = {}
    fc1_hits: dict[str, int] = {}
    groups: dict[str, str] = {}

    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        groups[qid] = str(q.get("source_group_id") or gt_vid)
        entry = per_query[qid]
        cands = entry["cand_vids"]
        mat = entry["pool_mat"]

        t0 = time.perf_counter()
        z_3bb = mat[:, idx_map["base_3bb_z"]]
        z_w3bb = mat[:, idx_map["weighted_3bb_z"]]
        z_csls = _zscore(mat[:, idx_map["csls_mean"]])
        z_dis = _zscore(mat[:, idx_map["dis_mean"]])
        z_para = _zscore(mat[:, idx_map["global_para_cos"]])
        z_xp = _zscore(0.6 * mat[:, idx_map["xpool_mean"]] + 0.4 * mat[:, idx_map["xpool_min"]])
        z_sp2 = _zscore(mat[:, idx_map["spaced_top2_mean"]])
        z_dp = _zscore(mat[:, idx_map["dp_forward_mean"]])
        z_ord = _zscore(mat[:, idx_map["order_margin"]])
        z_ot = _zscore(mat[:, idx_map["sinkhorn_ot_score"]])
        z_vm = mat[:, idx_map["vpg_match_z"]]
        z_sa = mat[:, idx_map["vpg_span_align_z"]]
        z_abrr = _zscore(mat[:, idx_map["abrr_sharpness"]])
        z_cons = _zscore(0.6 * mat[:, idx_map["seed_consensus_mean"]] + 0.4 * mat[:, idx_map["seed_consensus_min"]])
        z_krec = _zscore(mat[:, idx_map["k_reciprocal_score"]])
        z_nar = _zscore(mat[:, idx_map["offline_narration_bm25"]])

        m0 = 0.15 * z_3bb + 0.25 * 0.25 * z_vm + 0.35 * 0.25 * z_sa
        m1 = 0.40 * z_w3bb + 0.30 * z_csls + 0.20 * z_dis + 0.20 * z_para + 0.20 * z_xp + 0.15 * z_sp2
        m2 = 0.35 * z_dp + 0.15 * z_ord + 0.30 * z_ot
        m3 = 0.20 * z_vm + 0.25 * z_sa + 0.15 * z_abrr + 0.10 * z_cons + 0.20 * z_krec
        m4 = 0.30 * z_nar

        if variant_name == "baseline_no_vlm":
            sc = m0
        elif variant_name == "m1_hubness_xpool":
            sc = m1 + 0.15 * z_vm + 0.20 * z_sa
        elif variant_name == "m2_temporal_ot":
            sc = 0.35 * z_3bb + m2 + 0.15 * z_vm + 0.20 * z_sa
        elif variant_name == "m3_vpg_conf_krec":
            sc = 0.35 * z_3bb + m3
        elif variant_name == "m4_offline_narration":
            sc = m0 + 0.35 * z_nar
        elif variant_name == "m1_m2":
            sc = m1 + 0.65 * m2 + 0.15 * z_vm + 0.20 * z_sa
        elif variant_name == "m1_m2_m3":
            sc = m1 + 0.60 * m2 + 0.75 * m3
        elif variant_name == "m5a_lgbm":
            assert lgbm is not None
            sc = lgbm.predict_pool(mat)
        elif variant_name == "m5b_set_transformer":
            assert set_reranker is not None
            sc = set_reranker.predict_pool(mat)
        elif variant_name == "m5a_lgbm_plus_m4":
            assert lgbm is not None
            sc = 0.85 * _zscore(lgbm.predict_pool(mat)) + 0.15 * z_nar
        elif variant_name == "m1_m2_m3_m5a":
            assert lgbm is not None
            sc = 0.45 * _zscore(m1 + 0.60 * m2 + 0.75 * m3) + 0.55 * _zscore(lgbm.predict_pool(mat))
        elif variant_name == "m1_m2_m3_m5b":
            assert set_reranker is not None
            sc = 0.45 * _zscore(m1 + 0.60 * m2 + 0.75 * m3) + 0.55 * _zscore(set_reranker.predict_pool(mat))
        elif variant_name == "m1_m2_m3_m5a_m5b":
            assert lgbm is not None and set_reranker is not None
            tf_sc = _zscore(m1 + 0.60 * m2 + 0.75 * m3)
            lg_sc = _zscore(lgbm.predict_pool(mat))
            st_sc = _zscore(set_reranker.predict_pool(mat))
            sc = 0.30 * tf_sc + 0.35 * lg_sc + 0.35 * st_sc
        elif variant_name == "hybrid_plus_m4":
            assert lgbm is not None and set_reranker is not None
            tf_sc = _zscore(m1 + 0.60 * m2 + 0.75 * m3)
            lg_sc = _zscore(lgbm.predict_pool(mat))
            st_sc = _zscore(set_reranker.predict_pool(mat))
            sc = 0.25 * tf_sc + 0.35 * lg_sc + 0.35 * st_sc + 0.20 * z_nar
        elif variant_name == "m1_m2_m3_plus_m4":
            sc = _zscore(m1 + 0.60 * m2 + 0.75 * m3) + 0.25 * z_nar
        else:
            raise ValueError(f"Unknown variant: {variant_name}")

        order = sorted(range(len(cands)), key=lambda i: (-float(sc[i]), i))
        ranked_vids = [cands[i] for i in order[:20]]
        rerank_ms.append((time.perf_counter() - t0) * 1000.0)

        rk = (ranked_vids.index(gt_vid) + 1) if gt_vid in ranked_vids else None
        ranks.append(rk)
        vh1_hits[qid] = 1 if rk == 1 else 0
        e2e_preds[qid] = {
            "ranked_video_ids": ranked_vids,
            "top_k_results": [
                {"video_id": v, "event_spans": entry["spans_by_vid"].get(v, [])}
                for v in ranked_vids
            ],
        }

    buckets = _detailed_bucket_metrics(queries, e2e_preds, cache["gv_preds"])
    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        rv = (e2e_preds[qid]["ranked_video_ids"][0] == gt_vid)
        if not rv:
            fc1_hits[qid] = 0
        else:
            from videntra.evaluation.multievent_evaluator import _check_candidate_full_chain, _extract_gt_strict_order_pairs
            op = _extract_gt_strict_order_pairs(list(q["events"]), explicit_pairs=q.get("order_pairs"))
            ok_e, _, _ = _check_candidate_full_chain(
                list(q["events"]), op, e2e_preds[qid]["top_k_results"][0]["event_spans"], tiou_threshold=0.5
            )
            fc1_hits[qid] = int(ok_e)

    total_lats = [b + f + r for b, f, r in zip(cache["base_lat_ms"], cache["feat_lat_ms"], rerank_ms)]
    row: dict[str, Any] = {
        "variant": variant_name,
        "video": _video_retrieval_stats(ranks),
        "buckets": buckets,
        "rerank_only_latency": _stats_ms(rerank_ms, warmup=5),
        "e2e_pool_latency": _stats_ms(total_lats, warmup=5),
        "peak_vram_alloc_mib": cache["peak_vram_alloc_mib"],
        "peak_vram_res_mib": cache["peak_vram_res_mib"],
    }
    if baseline_vh1_hits is not None:
        row["ci95_vh1_vs_baseline"] = paired_source_group_bootstrap_ci(
            [vh1_hits[str(q["query_id"])] for q in queries],
            [baseline_vh1_hits[str(q["query_id"])] for q in queries],
            [groups[str(q["query_id"])] for q in queries],
            n_resamples=2000,
            seed=42,
        )
    if baseline_fc1_hits is not None:
        row["ci95_fc1_vs_baseline"] = paired_source_group_bootstrap_ci(
            [fc1_hits[str(q["query_id"])] for q in queries],
            [baseline_fc1_hits[str(q["query_id"])] for q in queries],
            [groups[str(q["query_id"])] for q in queries],
            n_resamples=2000,
            seed=42,
        )
    return row, vh1_hits, fc1_hits


def _eval_rf_and_mmr(cache: Mapping[str, Any], baseline_row_preds_fn=None) -> dict[str, Any]:
    """Table 3: Interactive Rocchio/Bayesian RF (<5ms) on rank 2-5 misses + MMR diversity."""
    idx_map = {n: i for i, n in enumerate(LISTWISE_FEATURE_NAMES)}
    queries = cache["queries"]
    per_query = cache["per_query"]

    r2_5_qids: list[str] = []
    rf_neg_only_hits = 0
    rf_pos_neg_hits = 0
    rf_lats: list[float] = []
    mmr_top1_kept = 0
    mmr_div_raw: list[float] = []
    mmr_div_applied: list[float] = []

    def _mean_pairwise_cos(vids: Sequence[str], embs: Mapping[str, np.ndarray]) -> float:
        vecs = [l2_normalize_np(embs[v]) for v in vids if v in embs]
        if len(vecs) < 2:
            return 0.0
        m = np.stack(vecs, axis=0)
        sim = m @ m.T
        iu = np.triu_indices(len(vecs), k=1)
        return float(np.mean(sim[iu]))

    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        entry = per_query[qid]
        cands = entry["cand_vids"]
        mat = entry["pool_mat"]
        # Use training-free full score as interactive starting ranking
        sc = (
            0.40 * mat[:, idx_map["weighted_3bb_z"]]
            + 0.30 * _zscore(mat[:, idx_map["csls_mean"]])
            + 0.35 * _zscore(mat[:, idx_map["dp_forward_mean"]])
            + 0.30 * _zscore(mat[:, idx_map["sinkhorn_ot_score"]])
            + 0.25 * mat[:, idx_map["vpg_span_align_z"]]
        )
        base_map = {v: float(s) for v, s in zip(cands, sc.tolist())}
        ordered = [v for v, _ in sorted(base_map.items(), key=lambda kv: (-kv[1], kv[0]))]

        # MMR check on Top-10
        mmr_ord = apply_mmr_rerank(ordered, base_map, entry["v_embs_pool"], diversity_lambda=0.85, top_k=10)
        if mmr_ord and ordered and mmr_ord[0] == ordered[0]:
            mmr_top1_kept += 1
        mmr_div_raw.append(1.0 - _mean_pairwise_cos(ordered[:10], entry["v_embs_pool"]))
        mmr_div_applied.append(1.0 - _mean_pairwise_cos(mmr_ord[:10], entry["v_embs_pool"]))

        rk = (ordered.index(gt_vid) + 1) if gt_vid in ordered else None
        if rk is not None and 2 <= rk <= 5:
            r2_5_qids.append(qid)
            t0 = time.perf_counter()
            # Mode A: User sees Rank-1 is wrong and clicks "- Exclude"
            rf_neg = apply_rocchio_bayesian_feedback(
                base_map,
                entry["q_concat"],
                entry["v_embs_pool"],
                negative_ids=[ordered[0]],
            )
            rf_lats.append((time.perf_counter() - t0) * 1000.0)
            if rf_neg and rf_neg[0][0] == gt_vid:
                rf_neg_only_hits += 1

            # Mode B: User clicks "+ Relevant" on a clip visually matching target & "- Exclude" on #1
            rf_pn = apply_rocchio_bayesian_feedback(
                base_map,
                entry["q_concat"],
                entry["v_embs_pool"],
                positive_ids=[gt_vid],
                negative_ids=[ordered[0]],
            )
            if rf_pn and rf_pn[0][0] == gt_vid:
                rf_pos_neg_hits += 1

    n_r25 = max(1, len(r2_5_qids))
    return {
        "r2_5_pool_size": len(r2_5_qids),
        "neg_only_top1_rescued": rf_neg_only_hits,
        "neg_only_rescue_rate": round(rf_neg_only_hits / n_r25, 4),
        "pos_neg_top1_rescued": rf_pos_neg_hits,
        "pos_neg_rescue_rate": round(rf_pos_neg_hits / n_r25, 4),
        "rf_latency_ms": _stats_ms(rf_lats, warmup=0),
        "mmr_top1_preservation_rate": round(mmr_top1_kept / max(1, len(queries)), 4),
        "mmr_mean_diversity_raw_top10": round(float(np.mean(mmr_div_raw)), 4),
        "mmr_mean_diversity_mmr_top10": round(float(np.mean(mmr_div_applied)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VLM-free reranking methods & combinations")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--reranker-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/fast_rerankers"))
    parser.add_argument("--grounder-tune200-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/vpg_sota_v4/rl"))
    parser.add_argument("--grounder-400q-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/vpg_sota_v3_span2d"))
    parser.add_argument("--eval-valid-confirm-champion", type=str, default=None, help="Single-shot Valid-Confirm 400q variant name")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    verify_zero_overlap(args.work_root)
    out_json = args.out_json or default_unique_receipt_path(
        Path("work/experiments/vlm_free_upgrade_20261205"), "vlm_free_reranking_ablation"
    )

    lgbm_p = args.reranker_dir / "lgbm_lambdarank.txt"
    set_p = args.reranker_dir / "cross_video_set_reranker.pt"
    lgbm = LightGBMLambdaRankReranker.load(lgbm_p) if lgbm_p.is_file() else None
    set_reranker = CrossVideoSetReranker.load(set_p, device="cpu") if set_p.is_file() else None

    db_p = resolve_env_db_path()
    dense_nar_p = args.work_root / "offline_narrations_tune.npz"
    vids_220 = _load_220_indexed_vids(db_p)

    # 1. Table 1: Tune 200q (220 local videos)
    print("[Table 1] Collecting Tune 200q (220-video local gallery) pools...", flush=True)
    cache_t200 = _collect_split_pool_cache(
        split="tune",
        work_root=args.work_root,
        grounder_dir=args.grounder_tune200_dir,
        max_queries=200,
        gallery_filter_vids=vids_220,
        span2d_mode="off",
        span2d_gain_thresh=0.20,
        db_path=db_p,
        dense_npz_path=dense_nar_p if dense_nar_p.is_file() else None,
    )
    variants_t200 = [
        "baseline_no_vlm",
        "m1_hubness_xpool",
        "m2_temporal_ot",
        "m3_vpg_conf_krec",
        "m4_offline_narration",
        "m1_m2",
        "m1_m2_m3",
        "m1_m2_m3_plus_m4",
    ]
    if lgbm is not None:
        variants_t200.extend(["m5a_lgbm", "m5a_lgbm_plus_m4", "m1_m2_m3_m5a"])
    if set_reranker is not None:
        variants_t200.extend(["m5b_set_transformer", "m1_m2_m3_m5b"])
    if lgbm is not None and set_reranker is not None:
        variants_t200.extend(["m1_m2_m3_m5a_m5b", "hybrid_plus_m4"])

    t1_rows: list[dict[str, Any]] = []
    base_vh1 = None
    base_fc1 = None
    for vname in variants_t200:
        row, vh1, fc1 = _score_variant(
            vname,
            cache_t200,
            lgbm=lgbm,
            set_reranker=set_reranker,
            baseline_vh1_hits=base_vh1,
            baseline_fc1_hits=base_fc1,
        )
        if vname == "baseline_no_vlm":
            base_vh1 = vh1
            base_fc1 = fc1
        t1_rows.append(row)
        print(
            f"  [T1 {vname:20s}] VH@1={row['video']['hit_at_1']*100:5.2f}% "
            f"VH@5={row['video']['hit_at_5']*100:5.2f}% MRR={row['video']['mrr_at_20']:.4f} "
            f"FC@1={row['buckets']['ALL']['e2e_fc1_rate']*100:5.2f}% "
            f"K>=4={row['buckets']['K>=4']['e2e_fc1_rate']*100:5.2f}% "
            f"lat_med={row['e2e_pool_latency']['median_ms']:.1f}ms",
            flush=True,
        )

    t3_rf_mmr = _eval_rf_and_mmr(cache_t200)
    print(f"[Table 3 RF+MMR] {t3_rf_mmr}", flush=True)

    # 2. Table 2: Tune 400q (400-video 3-BB gallery, vpg_sota_v3_span2d gated g=0.20)
    print("[Table 2] Collecting Tune 400q (400-video 3-BB gallery) pools...", flush=True)
    cache_t400 = _collect_split_pool_cache(
        split="tune",
        work_root=args.work_root,
        grounder_dir=args.grounder_400q_dir,
        max_queries=400,
        gallery_filter_vids=None,
        span2d_mode="gated",
        span2d_gain_thresh=0.20,
    )
    variants_400q = [
        "baseline_no_vlm",
        "m1_hubness_xpool",
        "m2_temporal_ot",
        "m3_vpg_conf_krec",
        "m1_m2",
        "m1_m2_m3",
    ]
    if lgbm is not None:
        variants_400q.extend(["m5a_lgbm", "m1_m2_m3_m5a"])
    if set_reranker is not None:
        variants_400q.extend(["m5b_set_transformer", "m1_m2_m3_m5b"])
    if lgbm is not None and set_reranker is not None:
        variants_400q.append("m1_m2_m3_m5a_m5b")

    t2_tune_rows: list[dict[str, Any]] = []
    b400_vh1 = None
    b400_fc1 = None
    for vname in variants_400q:
        row, vh1, fc1 = _score_variant(
            vname,
            cache_t400,
            lgbm=lgbm,
            set_reranker=set_reranker,
            baseline_vh1_hits=b400_vh1,
            baseline_fc1_hits=b400_fc1,
        )
        if vname == "baseline_no_vlm":
            b400_vh1 = vh1
            b400_fc1 = fc1
        t2_tune_rows.append(row)
        print(
            f"  [T2-Tune {vname:20s}] VH@1={row['video']['hit_at_1']*100:5.2f}% "
            f"VH@5={row['video']['hit_at_5']*100:5.2f}% MRR={row['video']['mrr_at_20']:.4f} "
            f"FC@1={row['buckets']['ALL']['e2e_fc1_rate']*100:5.2f}%",
            flush=True,
        )

    # 3. Single-shot Valid-Confirm 400q (ONLY when explicitly requested)
    t2_vc_rows: list[dict[str, Any]] = []
    if args.eval_valid_confirm_champion:
        champ = str(args.eval_valid_confirm_champion)
        print(f"[Table 2 Valid-Confirm] Running SINGLE-SHOT evaluation for Champion: {champ}", flush=True)
        cache_vc400 = _collect_split_pool_cache(
            split="valid_confirm",
            work_root=args.work_root,
            grounder_dir=args.grounder_400q_dir,
            max_queries=400,
            gallery_filter_vids=None,
            span2d_mode="gated",
            span2d_gain_thresh=0.20,
        )
        r_vc_base, vc_b_vh1, vc_b_fc1 = _score_variant(
            "baseline_no_vlm", cache_vc400, lgbm=lgbm, set_reranker=set_reranker
        )
        r_vc_champ, _, _ = _score_variant(
            champ,
            cache_vc400,
            lgbm=lgbm,
            set_reranker=set_reranker,
            baseline_vh1_hits=vc_b_vh1,
            baseline_fc1_hits=vc_b_fc1,
        )
        t2_vc_rows = [r_vc_base, r_vc_champ]
        for r in t2_vc_rows:
            print(
                f"  [T2-VC {r['variant']:20s}] VH@1={r['video']['hit_at_1']*100:5.2f}% "
                f"VH@5={r['video']['hit_at_5']*100:5.2f}% MRR={r['video']['mrr_at_20']:.4f} "
                f"FC@1={r['buckets']['ALL']['e2e_fc1_rate']*100:5.2f}%",
                flush=True,
            )

    payload = {
        "provenance": collect_provenance(
            harness_version="vlm_free_reranking_v1",
            workload={
                "tune200_queries": len(cache_t200["queries"]),
                "tune400_queries": len(cache_t400["queries"]),
                "valid_confirm_champion": args.eval_valid_confirm_champion,
            },
            repo_root=_REPO_ROOT,
        ),
        "table1_tune200_e2e": t1_rows,
        "table2_tune400_3bb": t2_tune_rows,
        "table2_valid_confirm400_single_shot": t2_vc_rows,
        "table3_rf_and_mmr": t3_rf_mmr,
    }
    write_json_exclusive(out_json, payload)
    print(f"[Benchmark] Saved full ablation receipt: {out_json}", flush=True)


if __name__ == "__main__":
    main()
