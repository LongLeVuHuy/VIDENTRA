"""Phase II: Single-Component Fixed-Ranking Ablations on ActivityNet Tune (200q, Zero-Leakage)."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.benchmark_local_unified import _free_cuda, _latency_summary, _load_tune_queries, _sync_cuda
from scripts.run_activitynet_grounder_upgrade import _load_dense128_frame_data
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.evaluation.multievent_evaluator import (
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.localization.span_grounder import (
    JointMultiEventGrounder,
    extract_multievent_frame_features,
    extract_multievent_span_features,
)
from videntra.indexing.augmented_vector import build_query_864d_vector
from videntra.query.llm import is_redundant_visual_clause
from videntra.query.rules import decompose_query_clauses, decompose_query_event_chain
from videntra.retrieval.alignment import _solve_pairwise_soft_dp, _voronoi_frame_edges, localize_soft_overlap_segment_dp
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _norm_clause_text(s: str) -> str:
    out = re.sub(r"[\s.?!,;]+$", "", str(s).strip()).lower()
    return re.sub(r"^(?:next|then|afterwards|afterward|finally)[,:\s]+", "", out).strip()


def _extract_1bb_vid_inputs(
    pipe: UnifiedMultimodalSearchPipeline,
    vid: str,
    clause_vecs_768: np.ndarray,
    clause_vecs_864: np.ndarray,
    grid_m: int,
) -> tuple[list[float], list[int], np.ndarray, np.ndarray | None, float] | None:
    kf_list = pipe.video_keyframes.get(vid, [])
    fids = pipe._video_kf_fids_arr.get(vid)
    pts_full = pipe.video_kf_pts.get(vid) or [float(kf["pts_time"]) for kf in kf_list]
    if fids is None or len(pts_full) < 8 or len(fids) != len(pts_full):
        return None
    if pipe.all_embeddings is None or int(fids.max()) >= len(pipe.all_embeddings):
        return None
    m_v = len(pts_full)
    if m_v > int(grid_m):
        pick = np.unique(np.linspace(0, m_v - 1, int(grid_m), dtype=int))
    else:
        pick = np.arange(m_v, dtype=int)
    fids_sub = fids[pick]
    embs = np.asarray(pipe.all_embeddings[fids_sub], dtype=np.float32)
    s768 = (clause_vecs_768 @ embs.T).astype(np.float32)
    if pipe.augmented_embeddings is not None and len(pipe.augmented_embeddings) == len(pipe.all_embeddings):
        aug_embs = np.asarray(pipe.augmented_embeddings[fids_sub], dtype=np.float32)
        s864 = (clause_vecs_864 @ aug_embs.T).astype(np.float32)
        curves = (0.70 * s768 + 0.30 * s864).astype(np.float32)
    else:
        curves = s768
    ts_sub = [float(pts_full[i]) for i in pick]
    ords_sub = [int(kf_list[i].get("source_frame_index", i)) for i in pick]
    dur = float(pipe.video_durations.get(vid, ts_sub[-1] + 1.0))
    return ts_sub, ords_sub, curves, embs, dur


def _refine_spans_local_dense(
    grounder: JointMultiEventGrounder,
    pipe: UnifiedMultimodalSearchPipeline,
    vid: str,
    clause_vecs_768: np.ndarray,
    clause_vecs_864: np.ndarray,
    cids: Sequence[str],
    etxts: Sequence[str],
    coarse_spans: Sequence[Mapping[str, Any]],
    dp_cfg: Mapping[str, Any],
    *,
    window_radius: int = 3,
) -> list[dict[str, Any]]:
    """Step 3.3: Local endpoint refinement over neighbor dense SQLite PTS around predicted coarse spans."""
    dense_in = _extract_1bb_vid_inputs(pipe, vid, clause_vecs_768, clause_vecs_864, grid_m=128)
    if dense_in is None:
        return list(coarse_spans)
    ts_d, ords_d, curves_d, embs_d, dur_d = dense_in
    m_d = len(ts_d)
    if m_d <= 8 or len(coarse_spans) != len(cids):
        return list(coarse_spans)

    emit_d, pb_d, z_d = grounder.predict_emissions(
        ts_d,
        dur_d,
        {"sig400": curves_d},
        frame_embeddings_by_backbone={"sig400": embs_d},
        w_net_iou=float(dp_cfg["w_net_iou"]),
        w_net_logp=float(dp_cfg["w_net_logp"]),
        w_lgb_iou=float(dp_cfg["w_lgb_iou"]),
        w_lgb_logp=float(dp_cfg["w_lgb_logp"]),
        w_pair_net=float(dp_cfg["w_pair_net"]),
        direct_high_res=False,
    )
    ts_np = np.asarray(ts_d, dtype=np.float64)
    # Build masked emission matrix preserving ONLY original closest indices & +-window_radius dense neighbors
    k_ev = len(cids)
    masked_emit = np.full((k_ev, m_d, m_d), -np.inf, dtype=np.float64)
    for k, sp in enumerate(coarse_spans):
        a0 = int(np.argmin(np.abs(ts_np - float(sp["start_sec"]))))
        b0 = int(np.argmin(np.abs(ts_np - float(sp["end_sec"]))))
        b0 = max(a0, b0)
        masked_emit[k, a0, b0] = emit_d[k, a0, b0]
        a_lo, a_hi = max(0, a0 - window_radius), min(m_d - 1, a0 + window_radius)
        b_lo, b_hi = max(0, b0 - window_radius), min(m_d - 1, b0 + window_radius)
        for aa in range(a_lo, a_hi + 1):
            for bb in range(max(aa, b_lo), b_hi + 1):
                masked_emit[k, aa, bb] = emit_d[k, aa, bb]

    res = localize_soft_overlap_segment_dp(
        ts_d,
        masked_emit,
        clause_ids=cids,
        clause_texts=etxts,
        frame_ordinals=ords_d,
        v_dur_sec=dur_d,
        pair_transition_bonus=pb_d,
        w_gap=float(dp_cfg["w_gap"]),
        w_ov=float(dp_cfg["w_ov"]),
        w_edge=float(dp_cfg["w_edge"]),
        max_ov_ratio=float(dp_cfg["max_ov_ratio"]),
        enforce_end_order=bool(dp_cfg["enforce_end_order"]),
        k_scale_overlap=bool(dp_cfg["k_scale_overlap"]),
        phi_curves=z_d,
        compute_reverse=False,
    )
    if res is None:
        return list(coarse_spans)
    return [
        {"clause_id": sp.clause_id, "start_sec": sp.start_sec, "end_sec": sp.end_sec, "status": sp.status}
        for sp in res.spans
    ]


def _run_ablation_config(
    name: str,
    grounder_dir: Path,
    pipe: UnifiedMultimodalSearchPipeline,
    an_queries: Sequence[dict[str, Any]],
    clause_vecs_768_by_qid: Mapping[str, np.ndarray],
    clause_vecs_864_by_qid: Mapping[str, np.ndarray],
    clauses_by_qid: Mapping[str, tuple[list[str], list[str]]],
    ranked_top20_by_qid: Mapping[str, list[str]],
    indexed_vids: set[str],
    dp_cfg: Mapping[str, Any],
    *,
    grid_m: int = 48,
    direct_high_res: bool = False,
    local_boundary_refine: bool = False,
    mb_store: Mapping[str, Any] | None = None,
    dense_fdata: Mapping[str, dict[str, Any]] | None = None,
    baseline_hits: Sequence[int] | None = None,
    baseline_abcd: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[int]]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    grounder = JointMultiEventGrounder.from_dir(grounder_dir, device=dev)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    preds_by_qid: dict[str, Any] = {}
    gv_preds_by_qid: dict[str, Any] = {}
    lats_ms: list[float] = []
    tel_counts: dict[str, int] = {}
    clause_hit_stats = {"exact": 0, "norm": 0, "miss": 0}
    avail_frames_top1: list[int] = []
    input_frames_top1: list[int] = []

    for q in an_queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        ranked = list(ranked_top20_by_qid.get(qid) or [])
        cids, etxts = clauses_by_qid[qid]
        c_vecs_768 = clause_vecs_768_by_qid[qid]
        c_vecs_864 = clause_vecs_864_by_qid[qid]
        # Only need to localize Top-5 (for Hit@1 & Hit@5) + gt_vid (for Given-Video)
        eval_vids = list(dict.fromkeys([*ranked[:5], gt_vid]))

        _sync_cuda()
        t0 = time.perf_counter()
        spans_by_vid: dict[str, list[dict[str, Any]]] = {}
        for idx_v, vid in enumerate(eval_vids):
            res_v = None
            used_mb = False
            tel_tag = "local_1bb"
            avail_m = len(pipe.video_keyframes.get(vid, []))
            used_m = 0
            if mb_store is not None:
                fkey = f"full::{vid}"
                fd_mb = (dense_fdata.get(fkey) if dense_fdata else None) or mb_store["frame_data"].get(fkey)
                if fd_mb is None:
                    tel_tag = "missing_video_shard"
                else:
                    avail_m = int(len(fd_mb["pts_sec"]))
                    t_idxs = []
                    miss = False
                    for et in etxts:
                        ti = mb_store["tmap"].get(et)
                        if ti is not None:
                            if idx_v == 0:
                                clause_hit_stats["exact"] += 1
                        else:
                            ti = mb_store["norm_tmap"].get(_norm_clause_text(et))
                            if ti is not None and idx_v == 0:
                                clause_hit_stats["norm"] += 1
                        if ti is None:
                            if idx_v == 0:
                                clause_hit_stats["miss"] += 1
                            miss = True
                            break
                        t_idxs.append(int(ti))
                    if miss:
                        tel_tag = "missing_clause_text"
                    else:
                        ts_m = fd_mb["pts_sec"].astype(np.float64)
                        used_m = int(len(ts_m))
                        ords_m = fd_mb["ordinals"].tolist()
                        dur_m = max(float(fd_mb.get("duration", 0.0)), float(ts_m[-1]))
                        curves_m, embs_m = {}, {}
                        for b in ("pe_bigg", "pe_l", "sig400"):
                            t_mat = mb_store["tvecs"][b][t_idxs]
                            curves_m[b] = (t_mat @ fd_mb[b].T).astype(np.float32)
                            embs_m[b] = fd_mb[b]
                        res_v = grounder.localize(
                            ts_m, dur_m, curves_m,
                            clause_ids=cids, clause_texts=etxts, frame_ordinals=ords_m,
                            frame_embeddings_by_backbone=embs_m,
                            direct_high_res=direct_high_res,
                            **dp_cfg,
                        )
                        used_mb = True
                        tel_tag = "multibackbone_3bb_ok_128" if (dense_fdata and fkey in dense_fdata) else "multibackbone_3bb_ok_48"

            if not used_mb:
                loc_in = _extract_1bb_vid_inputs(pipe, vid, c_vecs_768, c_vecs_864, grid_m=grid_m)
                if loc_in is not None:
                    ts_l, ords_l, curves_l, embs_l, dur_l = loc_in
                    used_m = int(len(ts_l))
                    res_v = grounder.localize(
                        ts_l, dur_l, {"sig400": curves_l},
                        clause_ids=cids, clause_texts=etxts, frame_ordinals=ords_l,
                        frame_embeddings_by_backbone={"sig400": embs_l} if embs_l is not None else None,
                        direct_high_res=direct_high_res,
                        **dp_cfg,
                    )
                else:
                    tel_tag = "insufficient_frames"

            if idx_v == 0:
                tel_counts[tel_tag] = tel_counts.get(tel_tag, 0) + 1
                avail_frames_top1.append(int(avail_m))
                input_frames_top1.append(int(used_m))

            sp_list = (
                [{"clause_id": s.clause_id, "start_sec": s.start_sec, "end_sec": s.end_sec, "status": s.status} for s in res_v.spans]
                if res_v is not None
                else []
            )
            if local_boundary_refine and sp_list and not used_mb and (idx_v == 0 or vid == gt_vid):
                sp_list = _refine_spans_local_dense(grounder, pipe, vid, c_vecs_768, c_vecs_864, cids, etxts, sp_list, dp_cfg)
            spans_by_vid[vid] = sp_list
        _sync_cuda()
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

        preds_by_qid[qid] = {
            "top_k_results": [{"video_id": v, "event_spans": spans_by_vid.get(v, [])} for v in ranked[:20]],
            "ranked_video_ids": ranked[:20],
        }
        gv_preds_by_qid[qid] = {
            "top_k_results": [{"video_id": gt_vid, "event_spans": spans_by_vid.get(gt_vid, [])}],
            "ranked_video_ids": [gt_vid],
        }

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    del grounder
    _free_cuda()

    ev_res = evaluate_activitynet_full_chain(
        an_queries, preds_by_qid, indexed_video_ids=indexed_vids, given_video_predictions_by_qid=gv_preds_by_qid, tiou_threshold=0.5
    )
    hits = list(ev_res.pop("per_query_hits", []))
    out_row: dict[str, Any] = {
        "name": name,
        "grounder_dir": str(grounder_dir),
        "grid_m": int(grid_m),
        "direct_high_res": bool(direct_high_res),
        "local_boundary_refine": bool(local_boundary_refine),
        "metrics": ev_res,
        "latency": _latency_summary(lats_ms),
        "resources": {"peak_vram_allocated_mb": peak_alloc, "peak_vram_reserved_mb": peak_res},
        "top1_telemetry": tel_counts,
        "clause_hit_stats": clause_hit_stats,
        "grid_stats": {
            "top1_avail_frames": {
                "min": int(min(avail_frames_top1)) if avail_frames_top1 else 0,
                "median": float(np.median(avail_frames_top1)) if avail_frames_top1 else 0.0,
                "max": int(max(avail_frames_top1)) if avail_frames_top1 else 0,
            },
            "top1_input_frames": {
                "min": int(min(input_frames_top1)) if input_frames_top1 else 0,
                "median": float(np.median(input_frames_top1)) if input_frames_top1 else 0.0,
                "max": int(max(input_frames_top1)) if input_frames_top1 else 0,
            },
        },
    }
    if baseline_hits is not None:
        gids = [str(q["source_group_id"]) for q in an_queries]
        out_row["ci95_vs_baseline"] = paired_source_group_bootstrap_ci(hits, baseline_hits, gids, seed=20261128)
        if baseline_abcd is not None:
            rescued_buckets: dict[str, int] = {}
            lost_buckets: dict[str, int] = {}
            for q, h_new, h_old in zip(an_queries, hits, baseline_hits):
                b = baseline_abcd.get(str(q["query_id"]), "right_or_wrong_vid")
                if int(h_new) > int(h_old):
                    rescued_buckets[b] = rescued_buckets.get(b, 0) + 1
                elif int(h_new) < int(h_old):
                    lost_buckets[b] = lost_buckets.get(b, 0) + 1
            out_row["rescued_by_abcd_bucket"] = rescued_buckets
            out_row["lost_by_abcd_bucket"] = lost_buckets
    print(
        f"[Ablation: {name}] FC={ev_res['full_chain_hit_at_1_count']}/200 ({ev_res['full_chain_hit_at_1']*100:.2f}%) | "
        f"K=3={ev_res['by_chain_length']['3']['full_chain_hit_at_1']*100:.2f}% | "
        f"K>=4={ev_res['by_chain_length']['>=4']['full_chain_hit_at_1']*100:.2f}% | "
        f"GV={ev_res['given_video_full_chain_hit_at_1']*100:.2f}% | med={out_row['latency']['median_ms']:.1f}ms | vram={peak_res}MiB",
        flush=True,
    )
    return out_row, hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-component Tune ablations (fixed ranking)")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--abcd-dir", type=Path, default=Path("work/experiments/full_chain_v3_abcd_20261128"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/full_chain_v4_ablations_20261128"))
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    abcd_doc = json.loads((args.abcd_dir / "abcd_report.json").read_text(encoding="utf-8"))
    baseline_abcd = {str(r["query_id"]): str(r["bucket"]) for r in abcd_doc.get("per_query_class", [])}
    preds_blob = json.loads((args.abcd_dir / "preds_and_traces_v3.json").read_text(encoding="utf-8"))
    ranked_top20_by_qid = {str(qid): list(row.get("ranked_video_ids") or []) for qid, row in preds_blob["preds"].items()}

    with UnifiedMultimodalSearchPipeline(
        db_path=db_path, faiss_path=faiss_path, device="auto", use_disk_cache=False,
        rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=False,
    ) as pipe:
        indexed_vids = set(pipe.video_durations.keys())
        an_queries, _ = _load_tune_queries(args.split_manifest, indexed_vids=indexed_vids)
        pipe._ensure_text_encoder()

        # Precompute 768d + 864d clause vectors strictly matching UnifiedMultimodalSearchPipeline
        clauses_by_qid: dict[str, tuple[list[str], list[str]]] = {}
        clause_vecs_768_by_qid: dict[str, np.ndarray] = {}
        clause_vecs_864_by_qid: dict[str, np.ndarray] = {}
        for q in an_queries:
            qid = str(q["query_id"])
            qt = str(q["query_text"])
            evs_raw = decompose_query_event_chain(qt)
            filtered = [ec for ec in evs_raw if not is_redundant_visual_clause(ec.text, qt)][:24]
            if len(filtered) >= 2:
                cids = [str(ec.clause_id) for ec in filtered]
                etxts = [str(ec.text) for ec in filtered]
            else:
                rule_subs = [c for c in decompose_query_clauses(qt) if not is_redundant_visual_clause(c, qt)][:24]
                cids = [f"e{i}" for i in range(len(rule_subs))]
                etxts = list(rule_subs)
            clauses_by_qid[qid] = (cids, etxts)
            if etxts:
                vecs_768 = np.asarray(pipe.encode_texts(etxts), dtype=np.float32)
                vecs_864 = np.vstack([
                    build_query_864d_vector(sv, sc, pipe.coco_idf_map).reshape(1, -1)
                    for sv, sc in zip(vecs_768, etxts)
                ]).astype(np.float32)
            else:
                vecs_768 = np.zeros((0, 768), dtype=np.float32)
                vecs_864 = np.zeros((0, 864), dtype=np.float32)
            clause_vecs_768_by_qid[qid] = vecs_768
            clause_vecs_864_by_qid[qid] = vecs_864

        dp_cfg = {
            **UnifiedMultimodalSearchPipeline._GROUNDER_V2_LOCKED_CFG,
            "k_scale_overlap": True,
        }

        results: list[dict[str, Any]] = []
        # 1. Baseline parity (Grounder v3, local 1-bb M=48)
        r_base, base_hits = _run_ablation_config(
            "Baseline: Grounder v3 (local 1-bb M=48)",
            args.work_root / "grounder_v3",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False,
        )
        results.append(r_base)

        # 2. Step 2.3: 1-bb Matched Training (w_rank=0.0)
        r_1bb, _ = _run_ablation_config(
            "Step 2.3: Grounder v4-1bb (local 1-bb M=48, w_rank=0.0)",
            args.work_root / "grounder_v4_1bb",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_1bb)

        # 3. Step 4b: 1-bb Matched + Chain Ranking Loss (w_rank=0.15, margin=0.12)
        r_1bb_rk, _ = _run_ablation_config(
            "Step 4b: Grounder v4-1bb + ChainRank (local 1-bb M=48, w_rank=0.15)",
            args.work_root / "grounder_v4_1bb_rank",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_1bb_rk)

        # 4. Step 4b: 3-bb + Chain Ranking Loss on local 1-bb
        r_3bb_rk, _ = _run_ablation_config(
            "Step 4b: Grounder v4-3bb + ChainRank (local 1-bb M=48, w_rank=0.15)",
            args.work_root / "grounder_v4_3bb_rank",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_3bb_rk)

        # Pick best single-backbone checkpoint on local M=48 for controlled Step 3.2 (grid & head) + Step 3.3 (refinement)
        local_m48_pool = [r_base, r_1bb, r_1bb_rk, r_3bb_rk]
        best_local_row = max(
            local_m48_pool,
            key=lambda x: (
                x["metrics"]["full_chain_hit_at_1"],
                x["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"],
                x["metrics"]["per_event_tiou_05_rate"],
            ),
        )
        best_local_dir = Path(best_local_row["grounder_dir"])
        best_local_name = best_local_dir.name

        # 5. Step 3.2: M=128 Interpolated vs Direct High-Res on best local checkpoint
        r_m128_interp, _ = _run_ablation_config(
            f"Step 3.2: {best_local_name} (local 1-bb M=128 Interpolated)",
            best_local_dir,
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=128, direct_high_res=False, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_m128_interp)

        r_m128_direct, _ = _run_ablation_config(
            f"Step 3.2: {best_local_name} (local 1-bb M=128 Direct High-Res)",
            best_local_dir,
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=128, direct_high_res=True, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_m128_direct)

        # 6. Step 3.3: Local Boundary Refinement on dense SQLite PTS
        r_ref, _ = _run_ablation_config(
            f"Step 3.3: {best_local_name} (local 1-bb M=48 + Dense Boundary Refine)",
            best_local_dir,
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False, local_boundary_refine=True, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_ref)

        # 7. Step 2.1/2.2: 3-Backbone Serving Hook on Tune (M=48 and M=128 Direct High-Res)
        store_tune = _load_split_feature_store(args.work_root, "tune")
        tmap_raw = store_tune["text_str_to_idx"]
        norm_tmap: dict[str, int] = {}
        for k_s, v_i in tmap_raw.items():
            norm_tmap.setdefault(_norm_clause_text(k_s), int(v_i))
        mb_store = {
            "frame_data": store_tune["frame_data"],
            "tmap": tmap_raw,
            "norm_tmap": norm_tmap,
            "tvecs": store_tune["text_vecs"],
        }
        dense_128 = _load_dense128_frame_data(args.work_root, "tune", 128)

        r_3bb_v3, _ = _run_ablation_config(
            "Step 2.1: Grounder v3 (3-bb Tune Hook M=48)",
            args.work_root / "grounder_v3",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False, mb_store=mb_store, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_3bb_v3)

        r_3bb_v3_128d, _ = _run_ablation_config(
            "Step 2.1+3.2: Grounder v3 (3-bb dense128 Direct High-Res)",
            args.work_root / "grounder_v3",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=128, direct_high_res=True, mb_store=mb_store, dense_fdata=dense_128, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_3bb_v3_128d)

        r_3bb_v4rk, _ = _run_ablation_config(
            "Step 2.1+4b: Grounder v4-3bb + ChainRank (3-bb Tune Hook M=48)",
            args.work_root / "grounder_v4_3bb_rank",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=48, direct_high_res=False, mb_store=mb_store, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_3bb_v4rk)

        r_3bb_128d, _ = _run_ablation_config(
            "Step 2.1+3.2+4b: Grounder v4-3bb + ChainRank (3-bb dense128 Direct High-Res)",
            args.work_root / "grounder_v4_3bb_rank",
            pipe, an_queries, clause_vecs_768_by_qid, clause_vecs_864_by_qid, clauses_by_qid, ranked_top20_by_qid, indexed_vids, dp_cfg,
            grid_m=128, direct_high_res=True, mb_store=mb_store, dense_fdata=dense_128, baseline_hits=base_hits, baseline_abcd=baseline_abcd,
        )
        results.append(r_3bb_128d)

    report = {
        "best_local_m48_ckpt": str(best_local_dir),
        "ablations": results,
    }
    (args.out_dir / "ablation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ABLATIONS COMPLETE]", args.out_dir / "ablation_report.json", flush=True)


if __name__ == "__main__":
    main()
