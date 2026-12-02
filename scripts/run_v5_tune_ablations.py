"""Plan §5 & §6: Controlled Tune Ablations (0-VRAM DP/LGBM Upgrades, Grounder v5, 3-bb Hook & Solo Stage-2 VLM Top-5 Rerank)."""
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
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.evaluation.multievent_evaluator import (
    compute_tiou,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.indexing.augmented_vector import build_query_864d_vector
from videntra.localization.span_grounder import JointMultiEventGrounder
from videntra.query.llm import is_redundant_visual_clause
from videntra.query.rules import decompose_query_clauses, decompose_query_event_chain
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _norm_clause_text(s: str) -> str:
    out = re.sub(r"[\s.?!,;]+$", "", str(s).strip()).lower()
    return re.sub(r"^(?:next|then|afterwards|afterward|finally)[,:\s]+", "", out).strip()


def _extract_1bb_inputs(
    pipe: UnifiedMultimodalSearchPipeline,
    vid: str,
    clause_vecs_768: np.ndarray,
    clause_vecs_864: np.ndarray,
    grid_m: int,
    *,
    pts_uniform_sampling: bool = False,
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
        if pts_uniform_sampling:
            ts_np = np.asarray(pts_full, dtype=np.float64)
            targets = np.linspace(ts_np[0], ts_np[-1], int(grid_m), dtype=np.float64)
            pick = np.unique(np.argmin(np.abs(ts_np[:, None] - targets[None, :]), axis=0))
        else:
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


def _run_ablation(
    name: str,
    grounder_dir: Path,
    pipe: UnifiedMultimodalSearchPipeline,
    an_queries: Sequence[dict[str, Any]],
    cvecs768: Mapping[str, np.ndarray],
    cvecs864: Mapping[str, np.ndarray],
    clauses_meta: Mapping[str, tuple[list[str], list[str], list[str]]],
    ranked_top20_by_qid: Mapping[str, list[str]],
    indexed_vids: set[str],
    base_dp_cfg: Mapping[str, Any],
    *,
    grid_m: int = 128,
    direct_high_res: bool = False,
    pts_uniform_sampling: bool = False,
    use_pts_space: bool = False,
    local_max_ov_ratio: float | None = None,
    w_edge_override: float | None = None,
    w_gap_override: float | None = None,
    max_ov_ratio_override: float | None = None,
    k_scale_overlap_override: bool | None = None,
    dp_cfg_overrides: Mapping[str, Any] | None = None,
    w_frame_bound: float = 0.0,
    w_frame_in: float = 0.0,
    lgb_coarse_to_fine_radius: int = 0,
    mb_store: Mapping[str, Any] | None = None,
    baseline_hits: Sequence[int] | None = None,
    baseline_diag: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[int], dict[str, dict[str, list[dict[str, Any]]]]]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    grounder = JointMultiEventGrounder.from_dir(grounder_dir, device=dev)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    dp_cfg = dict(base_dp_cfg)
    if dp_cfg_overrides:
        dp_cfg.update(dict(dp_cfg_overrides))
    if w_edge_override is not None:
        dp_cfg["w_edge"] = float(w_edge_override)
    if w_gap_override is not None:
        dp_cfg["w_gap"] = float(w_gap_override)
    if max_ov_ratio_override is not None:
        dp_cfg["max_ov_ratio"] = float(max_ov_ratio_override)
    if k_scale_overlap_override is not None:
        dp_cfg["k_scale_overlap"] = bool(k_scale_overlap_override)

    preds_by_qid: dict[str, Any] = {}
    gv_preds_by_qid: dict[str, Any] = {}
    spans_cache_by_qid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    lats_ms: list[float] = []
    tel_counts: dict[str, int] = {}

    for q in an_queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        ranked = list(ranked_top20_by_qid.get(qid) or [])
        cids, etxts, crels = clauses_meta[qid]
        cv768, cv864 = cvecs768[qid], cvecs864[qid]
        eval_vids = list(dict.fromkeys([*ranked[:5], gt_vid]))

        _sync_cuda()
        t0 = time.perf_counter()
        spans_by_vid: dict[str, list[dict[str, Any]]] = {}
        for idx_v, vid in enumerate(eval_vids):
            res_v = None
            used_mb = False
            tel_tag = "local_1bb"
            if mb_store is not None:
                fkey = f"full::{vid}"
                fd_mb = mb_store["frame_data"].get(fkey)
                if fd_mb is None:
                    tel_tag = "missing_video_shard"
                else:
                    t_idxs = []
                    miss = False
                    for et in etxts:
                        ti = mb_store["tmap"].get(et)
                        if ti is None:
                            ti = mb_store["norm_tmap"].get(_norm_clause_text(et))
                        if ti is None:
                            miss = True
                            break
                        t_idxs.append(int(ti))
                    if miss:
                        tel_tag = "missing_clause_text"
                    else:
                        ts_m = fd_mb["pts_sec"].astype(np.float64)
                        ords_m = fd_mb["ordinals"].tolist()
                        dur_m = max(float(fd_mb.get("duration", 0.0)), float(ts_m[-1]))
                        curves_m, embs_m = {}, {}
                        for b in ("pe_bigg", "pe_l", "sig400"):
                            curves_m[b] = (mb_store["tvecs"][b][t_idxs] @ fd_mb[b].T).astype(np.float32)
                            embs_m[b] = fd_mb[b]
                        res_v = grounder.localize(
                            ts_m, dur_m, curves_m,
                            clause_ids=cids, clause_texts=etxts, relations_to_prev=crels,
                            clause_embeddings=mb_store["tvecs"]["sig400"][t_idxs],
                            frame_ordinals=ords_m, frame_embeddings_by_backbone=embs_m,
                            use_pts_space=use_pts_space, local_max_ov_ratio=local_max_ov_ratio,
                            w_frame_bound=w_frame_bound, w_frame_in=w_frame_in,
                            lgb_coarse_to_fine_radius=lgb_coarse_to_fine_radius,
                            direct_high_res=direct_high_res, **dp_cfg,
                        )
                        used_mb = True
                        tel_tag = "multibackbone_3bb_ok"

            if not used_mb:
                loc_in = _extract_1bb_inputs(pipe, vid, cv768, cv864, grid_m, pts_uniform_sampling=pts_uniform_sampling)
                if loc_in is not None:
                    ts_l, ords_l, curves_l, embs_l, dur_l = loc_in
                    res_v = grounder.localize(
                        ts_l, dur_l, {"sig400": curves_l},
                        clause_ids=cids, clause_texts=etxts, relations_to_prev=crels,
                        clause_embeddings=cv768, frame_ordinals=ords_l,
                        frame_embeddings_by_backbone={"sig400": embs_l} if embs_l is not None else None,
                        use_pts_space=use_pts_space, local_max_ov_ratio=local_max_ov_ratio,
                        w_frame_bound=w_frame_bound, w_frame_in=w_frame_in,
                        lgb_coarse_to_fine_radius=lgb_coarse_to_fine_radius,
                        direct_high_res=direct_high_res, **dp_cfg,
                    )
                else:
                    tel_tag = "insufficient_frames"
            if idx_v == 0:
                tel_counts[tel_tag] = tel_counts.get(tel_tag, 0) + 1
            spans_by_vid[vid] = (
                [{"clause_id": s.clause_id, "start_sec": s.start_sec, "end_sec": s.end_sec, "status": s.status} for s in res_v.spans]
                if res_v is not None
                else []
            )
        _sync_cuda()
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        spans_cache_by_qid[qid] = spans_by_vid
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
    dur_ratios: list[float] = []
    for q in an_queries:
        qid = str(q["query_id"])
        ranked = list(ranked_top20_by_qid.get(qid) or [])
        if not ranked or str(ranked[0]) != str(q["video_id"]):
            continue
        sp_list = (spans_cache_by_qid.get(qid) or {}).get(str(ranked[0])) or []
        gt_evs = list(q.get("events") or [])
        for ev, sp in zip(gt_evs, sp_list):
            ps, pe = float(sp["start_sec"]), float(sp["end_sec"])
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            if compute_tiou(ps, pe, gs, ge) < 0.5:
                dur_ratios.append(max(0.0, pe - ps) / max(0.05, ge - gs))

    row: dict[str, Any] = {
        "name": name,
        "grounder_dir": str(grounder_dir),
        "dp_overrides": {
            "use_pts_space": use_pts_space,
            "local_max_ov_ratio": local_max_ov_ratio,
            "w_edge": dp_cfg.get("w_edge"),
            "w_gap": dp_cfg.get("w_gap"),
            "max_ov_ratio": dp_cfg.get("max_ov_ratio"),
            "k_scale_overlap": dp_cfg.get("k_scale_overlap"),
            "w_frame_bound": w_frame_bound,
            "w_frame_in": w_frame_in,
            "lgb_coarse_to_fine_radius": lgb_coarse_to_fine_radius,
            "pts_uniform_sampling": pts_uniform_sampling,
            "direct_high_res": direct_high_res,
        },
        "metrics": ev_res,
        "failed_dur_ratio_median": round(float(np.median(dur_ratios)), 4) if dur_ratios else None,
        "latency": _latency_summary(lats_ms),
        "resources": {"peak_vram_allocated_mb": peak_alloc, "peak_vram_reserved_mb": peak_res},
        "top1_telemetry": tel_counts,
    }
    if baseline_hits is not None:
        gids = [str(q["source_group_id"]) for q in an_queries]
        row["ci95_vs_baseline"] = paired_source_group_bootstrap_ci(hits, baseline_hits, gids, seed=20261128)
        if baseline_diag is not None:
            rescued_b, lost_b = {}, {}
            for q, hn, ho in zip(an_queries, hits, baseline_hits):
                b = baseline_diag.get(str(q["query_id"]), "right_or_wrong_vid")
                if int(hn) > int(ho):
                    rescued_b[b] = rescued_b.get(b, 0) + 1
                elif int(hn) < int(ho):
                    lost_b[b] = lost_b.get(b, 0) + 1
            row["rescued_by_bucket"] = rescued_b
            row["lost_by_bucket"] = lost_b
    print(
        f"[{name}] FC={ev_res['full_chain_hit_at_1_count']}/200 ({ev_res['full_chain_hit_at_1']*100:.2f}%) | "
        f"K=3={ev_res['by_chain_length']['3']['full_chain_hit_at_1']*100:.2f}% | "
        f"K>=4={ev_res['by_chain_length']['>=4']['full_chain_hit_at_1']*100:.2f}% | "
        f"GV={ev_res['given_video_full_chain_hit_at_1']*100:.2f}% | med={row['latency']['median_ms']:.1f}ms | vram={peak_res}MiB",
        flush=True,
    )
    return row, hits, spans_cache_by_qid


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Tune ablations: 0-VRAM upgrades, Grounder v5 & Solo VLM Top-5")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--diag-dir", type=Path, default=Path("work/experiments/grounder_v4_diag_20261128"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/grounder_v5_ablations_20261128"))
    parser.add_argument("--vlm-cache-path", type=Path, default=Path("data/cache/vlm_3b_nf4_tune_cache.jsonl"))
    parser.add_argument("--vlm-n", type=int, default=200)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    diag_doc = json.loads((args.diag_dir / "diag_v4_report.json").read_text(encoding="utf-8"))
    baseline_diag = {str(r["query_id"]): str(r["bucket"]) for r in diag_doc.get("per_query", [])}
    preds_blob = json.loads((args.diag_dir / "preds_v4_baseline.json").read_text(encoding="utf-8"))
    ranked_top20_by_qid = {str(qid): list(row.get("ranked_video_ids") or []) for qid, row in preds_blob["preds"].items()}

    vid_paths_all: dict[str, Path] = {}
    keyframes_all: dict[str, list[dict[str, Any]]] = {}

    with UnifiedMultimodalSearchPipeline(
        db_path=db_path, faiss_path=faiss_path, device="auto", use_disk_cache=False,
        rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=False,
    ) as pipe:
        indexed_vids = set(pipe.video_durations.keys())
        an_queries, _ = _load_tune_queries(args.split_manifest, indexed_vids=indexed_vids)
        if pipe.db_conn is not None:
            for rv, rfp in pipe.db_conn.execute("SELECT video_id, file_path FROM Videos;").fetchall():
                if rfp:
                    vid_paths_all[str(rv)] = Path(str(rfp))
        for vs, kfs in pipe.video_keyframes.items():
            ke = []
            for kf in kfs:
                kp = pipe.keyframe_map.get(int(kf["faiss_id"]), {}).get("keyframe_path") or ""
                if kp:
                    ke.append({"pts_time": kf.get("pts_time"), "source_frame_index": kf.get("source_frame_index"), "keyframe_path": kp})
            if ke:
                keyframes_all[str(vs)] = ke

        pipe._ensure_text_encoder()
        clauses_meta: dict[str, tuple[list[str], list[str], list[str]]] = {}
        cvecs768: dict[str, np.ndarray] = {}
        cvecs864: dict[str, np.ndarray] = {}
        for q in an_queries:
            qid = str(q["query_id"])
            qt = str(q["query_text"])
            evs_raw = decompose_query_event_chain(qt)
            filtered = [ec for ec in evs_raw if not is_redundant_visual_clause(ec.text, qt)][:24]
            if len(filtered) >= 2:
                cids = [str(ec.clause_id) for ec in filtered]
                etxts = [str(ec.text) for ec in filtered]
                crels = ["start" if i == 0 else str(ec.relation_to_prev) for i, ec in enumerate(filtered)]
            else:
                rsubs = [c for c in decompose_query_clauses(qt) if not is_redundant_visual_clause(c, qt)][:24]
                cids = [f"e{i}" for i in range(len(rsubs))]
                etxts = list(rsubs)
                crels = ["start" if i == 0 else "before" for i in range(len(rsubs))]
            clauses_meta[qid] = (cids, etxts, crels)
            v7 = np.asarray(pipe.encode_texts(etxts), dtype=np.float32) if etxts else np.zeros((0, 768), dtype=np.float32)
            v8 = (
                np.vstack([build_query_864d_vector(sv, sc, pipe.coco_idf_map).reshape(1, -1) for sv, sc in zip(v7, etxts)]).astype(np.float32)
                if etxts
                else np.zeros((0, 864), dtype=np.float32)
            )
            cvecs768[qid] = v7
            cvecs864[qid] = v8

        dp_cfg = {**UnifiedMultimodalSearchPipeline._GROUNDER_V2_LOCKED_CFG, "k_scale_overlap": True}
        v4_dir = args.work_root / "grounder_v4_3bb_rank"
        v5_3bb_dir = args.work_root / "grounder_v5_3bb"
        v5_1bb_dir = args.work_root / "grounder_v5_1bb"

        results: list[dict[str, Any]] = []
        r0, base_hits, base_spans = _run_ablation(
            "Baseline: Grounder v4-3bb ChainRank (M=128)", v4_dir, pipe, an_queries, cvecs768, cvecs864,
            clauses_meta, ranked_top20_by_qid, indexed_vids, dp_cfg, grid_m=128,
        )
        results.append(r0)

        # Single-component and combined 0-VRAM upgrades on v4
        configs = [
            ("v4 + PTS-Space DP + relations_to_prev + local_ov_cap=0.55", v4_dir, {"use_pts_space": True, "local_max_ov_ratio": 0.55}),
            ("v4 + Zero Edge Penalty (w_edge=0.0)", v4_dir, {"w_edge_override": 0.0}),
            ("v4 + Frame Heads (w_bound=0.10, w_in=0.10)", v4_dir, {"w_frame_bound": 0.10, "w_frame_in": 0.10}),
            ("v4 + 2-Stage Coarse-to-Fine Exact LGBM (radius=4)", v4_dir, {"lgb_coarse_to_fine_radius": 4}),
            ("v4 + PTS-Uniform Sampling (M=128)", v4_dir, {"pts_uniform_sampling": True}),
            ("v4 + Relaxed Gap & Overlap (PTS-DP, w_gap=0.35, w_edge=0.0, max_ov=0.50, k_scale=False, local_ov=0.55)", v4_dir, {
                "use_pts_space": True, "local_max_ov_ratio": 0.55,
                "w_gap_override": 0.35, "w_edge_override": 0.0,
                "max_ov_ratio_override": 0.50, "k_scale_overlap_override": False,
            }),
            ("v4 + Low Gap (PTS-DP, w_gap=0.20, w_edge=0.0, max_ov=0.50, k_scale=False, local_ov=0.55)", v4_dir, {
                "use_pts_space": True, "local_max_ov_ratio": 0.55,
                "w_gap_override": 0.20, "w_edge_override": 0.0,
                "max_ov_ratio_override": 0.50, "k_scale_overlap_override": False,
            }),
            ("v4 + Combined 0-VRAM (PTS-DP, w_gap=0.35, w_edge=0.0, max_ov=0.50, k_scale=False, local_ov=0.55, FrameHeads=0.08/0.08, ExactLGBM=4)", v4_dir, {
                "use_pts_space": True, "local_max_ov_ratio": 0.55,
                "w_gap_override": 0.35, "w_edge_override": 0.0,
                "max_ov_ratio_override": 0.50, "k_scale_overlap_override": False,
                "w_frame_bound": 0.08, "w_frame_in": 0.08, "lgb_coarse_to_fine_radius": 4,
            }),
        ]

        best_row = r0
        best_spans = base_spans
        for cname, cdir, kw in configs:
            row, _, sp = _run_ablation(
                cname, cdir, pipe, an_queries, cvecs768, cvecs864, clauses_meta,
                ranked_top20_by_qid, indexed_vids, dp_cfg, grid_m=128,
                baseline_hits=base_hits, baseline_diag=baseline_diag, **kw,
            )
            results.append(row)
            if (
                row["metrics"]["full_chain_hit_at_1"],
                row["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"],
                row["metrics"]["per_event_tiou_05_rate"],
            ) > (
                best_row["metrics"]["full_chain_hit_at_1"],
                best_row["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"],
                best_row["metrics"]["per_event_tiou_05_rate"],
            ):
                best_row, best_spans = row, sp

        # Grounder v5 checkpoints (32d + ListNet + OverLen + MultiRes)
        v5_combo_kw = {
            "use_pts_space": True, "local_max_ov_ratio": 0.55,
            "w_gap_override": 0.35, "w_edge_override": 0.0,
            "max_ov_ratio_override": 0.50, "k_scale_overlap_override": False,
            "w_frame_bound": 0.08, "w_frame_in": 0.08, "lgb_coarse_to_fine_radius": 4,
        }
        v5_runs = [
            ("Grounder v5-3bb (M=128 Interp + Relaxed PTS-DP + FrameHeads + ExactLGBM)", v5_3bb_dir, False, v5_combo_kw),
            ("Grounder v5-3bb (M=128 Interp + LowGap=0.20 + NoFrameHeads + ExactLGBM)", v5_3bb_dir, False, {
                **v5_combo_kw, "w_gap_override": 0.20, "w_frame_bound": 0.0, "w_frame_in": 0.0,
            }),
            ("Grounder v5-3bb (M=128 Direct High-Res + Relaxed PTS-DP + FrameHeads + ExactLGBM)", v5_3bb_dir, True, v5_combo_kw),
            ("Grounder v5-1bb (M=128 Interp + Relaxed PTS-DP + FrameHeads + ExactLGBM)", v5_1bb_dir, False, v5_combo_kw),
        ]
        for label, cdir, hr, kw_run in v5_runs:
            if (cdir / "train_receipt.json").is_file():
                row, _, sp = _run_ablation(
                    label, cdir, pipe, an_queries, cvecs768, cvecs864, clauses_meta,
                    ranked_top20_by_qid, indexed_vids, dp_cfg, grid_m=128,
                    direct_high_res=hr, baseline_hits=base_hits, baseline_diag=baseline_diag, **kw_run,
                )
                results.append(row)
                if (
                    row["metrics"]["full_chain_hit_at_1"],
                    row["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"],
                    row["metrics"]["per_event_tiou_05_rate"],
                ) > (
                    best_row["metrics"]["full_chain_hit_at_1"],
                    best_row["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"],
                    best_row["metrics"]["per_event_tiou_05_rate"],
                ):
                    best_row, best_spans = row, sp

        # Check 3-bb Tune Hook on Grounder v5-3bb vs Grounder v3 Champion (47/200)
        if (v5_3bb_dir / "train_receipt.json").is_file():
            store_tune = _load_split_feature_store(args.work_root, "tune")
            tmap_raw = store_tune["text_str_to_idx"]
            norm_tmap = {}
            for ks, vi in tmap_raw.items():
                norm_tmap.setdefault(_norm_clause_text(ks), int(vi))
            mb_store = {"frame_data": store_tune["frame_data"], "tmap": tmap_raw, "norm_tmap": norm_tmap, "tvecs": store_tune["text_vecs"]}
            row_3bb, _, _ = _run_ablation(
                "3-bb Tune Hook (M=48): Grounder v5-3bb + PTS-DP + ExactLGBM",
                v5_3bb_dir, pipe, an_queries, cvecs768, cvecs864, clauses_meta,
                ranked_top20_by_qid, indexed_vids, dp_cfg, grid_m=48, mb_store=mb_store,
                baseline_hits=base_hits, baseline_diag=baseline_diag, **v5_combo_kw,
            )
            results.append(row_3bb)

    # Free ALL SigLIP2 + Grounder GPU memory before SOLO Stage-2 VLM Top-5 Rerank phase
    _free_cuda()

    # Phase C: Sequential Solo Stage-2 VLM Top-5 Rerank on best Grounder candidate (RTX 3060 6GB NF4)
    vlm_report: dict[str, Any] = {"skipped": True}
    if int(args.vlm_n) > 0:
        from videntra.ranking.vlm_reranker import Qwen25VLReranker, VLMFusionConfig

        n_vlm = min(int(args.vlm_n), len(an_queries))
        sub_q = an_queries[:n_vlm]
        print(f"[Phase C Solo VLM] Qwen2.5-VL-3B NF4 Top-5 Rerank on {n_vlm}q over [{best_row['name']}]...", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        vlm = Qwen25VLReranker(
            enabled=True, quant="nf4_4bit",
            device="cuda" if torch.cuda.is_available() else "cpu",
            batch_size=1, score_cache_path=args.vlm_cache_path,
            fusion_config=VLMFusionConfig(margin_gate=1e9, w_vlm=0.35, top_k_rerank=5),
        )
        pre_preds, post_preds = {}, {}
        pre_vhit, post_vhit = 0, 0
        applied_count = 0
        vlm_lats = []
        for idx_q, q in enumerate(sub_q):
            qid = str(q["query_id"])
            gt_vid = str(q["video_id"])
            ranked = list(ranked_top20_by_qid.get(qid) or [])
            sp_map = best_spans[qid]
            # Normalized scores avoid hitting margin_gate=1.2 while preserving exact Stage-1 tie order
            ord_scores = [(v, max(0.0, 1.0 - 0.05 * i)) for i, v in enumerate(ranked[:20])]
            top5 = ranked[:5]
            focus_map = {
                v: [(float(sp["start_sec"]), float(sp["end_sec"])) for sp in (sp_map.get(v) or [])]
                for v in top5
                if sp_map.get(v)
            }
            _sync_cuda()
            t0 = time.perf_counter()
            post_ord, v_info = vlm.rerank_video_scores(
                str(q["query_text"]),
                ord_scores,
                {v: vid_paths_all[v] for v in top5 if v in vid_paths_all},
                query_id=qid,
                focus_intervals_by_id=focus_map or None,
                keyframes_by_id={v: keyframes_all[v] for v in top5 if v in keyframes_all} or None,
            )
            _sync_cuda()
            vlm_lats.append((time.perf_counter() - t0) * 1000.0)
            if v_info.get("applied"):
                applied_count += 1
            if ranked and ranked[0] == gt_vid:
                pre_vhit += 1
            if post_ord and post_ord[0] == gt_vid:
                post_vhit += 1
            pre_preds[qid] = {"top_k_results": [{"video_id": v, "event_spans": sp_map.get(v, [])} for v in ranked[:20]], "ranked_video_ids": ranked[:20]}
            post_preds[qid] = {"top_k_results": [{"video_id": v, "event_spans": sp_map.get(v, [])} for v in post_ord[:20]], "ranked_video_ids": post_ord[:20]}
            if (idx_q + 1) % 25 == 0 or (idx_q + 1) == n_vlm:
                print(f"  [VLM {idx_q+1}/{n_vlm}] Video Hit@1 {pre_vhit}/{idx_q+1} -> {post_vhit}/{idx_q+1} | avg_lat={np.mean(vlm_lats):.1f}ms", flush=True)

        vlm_peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
        vlm_peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
        vlm.unload()
        _free_cuda()

        fc_pre = evaluate_activitynet_full_chain(sub_q, pre_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_post = evaluate_activitynet_full_chain(sub_q, post_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        h_pre = list(fc_pre.pop("per_query_hits", []))
        h_post = list(fc_post.pop("per_query_hits", []))
        gids_s = [str(q["source_group_id"]) for q in sub_q]
        vlm_report = {
            "skipped": False,
            "n_queries": n_vlm,
            "applied_count": applied_count,
            "grounder_name": best_row["name"],
            "pre_video_hit_at_1": round(pre_vhit / max(1, n_vlm), 4),
            "post_video_hit_at_1": round(post_vhit / max(1, n_vlm), 4),
            "pre_full_chain": fc_pre,
            "post_full_chain": fc_post,
            "ci95_post_vs_pre": paired_source_group_bootstrap_ci(h_post, h_pre, gids_s, seed=20261128),
            "latency": _latency_summary(vlm_lats),
            "resources": {"peak_vram_allocated_mb": vlm_peak_alloc, "peak_vram_reserved_mb": vlm_peak_res},
        }
        print(
            f"[VLM Solo N={n_vlm}] Vid {pre_vhit}/{n_vlm}->{post_vhit}/{n_vlm} | "
            f"FC {fc_pre['full_chain_hit_at_1_count']}/{n_vlm}->{fc_post['full_chain_hit_at_1_count']}/{n_vlm} "
            f"({fc_post['full_chain_hit_at_1']*100:.2f}%) | vram={vlm_peak_res}MiB",
            flush=True,
        )

    out_path = args.out_dir / "ablation_v5_report.json"
    out_path.write_text(
        json.dumps({"best_grounder": best_row["name"], "ablations": results, "vlm_rerank": vlm_report}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[V5 ABLATIONS DONE]", out_path, flush=True)


if __name__ == "__main__":
    main()
