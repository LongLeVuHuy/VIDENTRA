"""Focused Tune (200q) Sweep: clean v5, P05 emission weighting, isolated C2 relaxation & v4+v5 ensemble."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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
from scripts.run_v5_tune_ablations import _extract_1bb_inputs, _norm_clause_text, _run_ablation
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
from videntra.retrieval.alignment import localize_soft_overlap_segment_dp
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _run_ensemble_ablation(
    name: str,
    dir_a: Path,
    dir_b: Path,
    weight_a: float,
    pipe: UnifiedMultimodalSearchPipeline,
    an_queries: Sequence[dict[str, Any]],
    cvecs768: Mapping[str, np.ndarray],
    cvecs864: Mapping[str, np.ndarray],
    clauses_meta: Mapping[str, tuple[list[str], list[str], list[str]]],
    ranked_top20_by_qid: Mapping[str, list[str]],
    indexed_vids: set[str],
    dp_cfg: Mapping[str, Any],
    *,
    grid_m: int = 128,
    pts_uniform_sampling: bool = True,
    baseline_hits: Sequence[int] | None = None,
    baseline_diag: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ga = JointMultiEventGrounder.from_dir(dir_a, device=dev)
    gb = JointMultiEventGrounder.from_dir(dir_b, device=dev)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    wb = 1.0 - float(weight_a)
    emit_kw = {
        "w_net_iou": float(dp_cfg["w_net_iou"]),
        "w_net_logp": float(dp_cfg["w_net_logp"]),
        "w_lgb_iou": float(dp_cfg["w_lgb_iou"]),
        "w_lgb_logp": float(dp_cfg["w_lgb_logp"]),
        "w_pair_net": float(dp_cfg["w_pair_net"]),
    }
    solve_kw = {
        "w_gap": float(dp_cfg["w_gap"]),
        "w_ov": float(dp_cfg["w_ov"]),
        "w_edge": float(dp_cfg["w_edge"]),
        "max_ov_ratio": float(dp_cfg["max_ov_ratio"]),
        "enforce_end_order": bool(dp_cfg.get("enforce_end_order", True)),
        "k_scale_overlap": bool(dp_cfg.get("k_scale_overlap", True)),
    }

    preds_by_qid: dict[str, Any] = {}
    gv_preds_by_qid: dict[str, Any] = {}
    spans_cache_by_qid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    lats_ms: list[float] = []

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
        for vid in eval_vids:
            loc_in = _extract_1bb_inputs(pipe, vid, cv768, cv864, grid_m, pts_uniform_sampling=pts_uniform_sampling)
            if loc_in is None:
                spans_by_vid[vid] = []
                continue
            ts_l, ords_l, curves_l, embs_l, dur_l = loc_in
            e_a, pb_a, z_a = ga.predict_emissions(
                ts_l, dur_l, {"sig400": curves_l},
                frame_embeddings_by_backbone={"sig400": embs_l} if embs_l is not None else None,
                clause_embeddings=cv768, clause_texts=etxts, relations_to_prev=crels,
                **emit_kw,
            )
            e_b, pb_b, _ = gb.predict_emissions(
                ts_l, dur_l, {"sig400": curves_l},
                frame_embeddings_by_backbone={"sig400": embs_l} if embs_l is not None else None,
                clause_embeddings=cv768, clause_texts=etxts, relations_to_prev=crels,
                **emit_kw,
            )
            emit_ens = float(weight_a) * e_a + wb * e_b
            if pb_a is not None and pb_b is not None:
                pb_ens = float(weight_a) * pb_a + wb * pb_b
            elif pb_a is not None:
                pb_ens = float(weight_a) * pb_a
            else:
                pb_ens = (wb * pb_b) if pb_b is not None else None
            res_v = localize_soft_overlap_segment_dp(
                ts_l, emit_ens,
                clause_ids=cids, clause_texts=etxts, relations_to_prev=crels,
                frame_ordinals=ords_l, v_dur_sec=dur_l,
                pair_transition_bonus=pb_ens, phi_curves=z_a,
                **solve_kw,
            )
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
    del ga, gb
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
        for ev, sp in zip(q.get("events") or [], sp_list):
            ps, pe = float(sp["start_sec"]), float(sp["end_sec"])
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            if compute_tiou(ps, pe, gs, ge) < 0.5:
                dur_ratios.append(max(0.0, pe - ps) / max(0.05, ge - gs))

    row: dict[str, Any] = {
        "name": name,
        "grounder_dir": f"{dir_a} * {weight_a:.2f} + {dir_b} * {wb:.2f}",
        "dp_overrides": {**dp_cfg, "pts_uniform_sampling": pts_uniform_sampling},
        "metrics": ev_res,
        "failed_dur_ratio_median": round(float(np.median(dur_ratios)), 4) if dur_ratios else None,
        "latency": _latency_summary(lats_ms),
        "resources": {"peak_vram_allocated_mb": peak_alloc, "peak_vram_reserved_mb": peak_res},
        "top1_telemetry": {"local_1bb_ensemble": len(an_queries)},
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
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Focused Tune (200q) Sweep")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--diag-dir", type=Path, default=Path("work/experiments/grounder_v4_diag_20261128"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/grounder_v5_ablations_20261128"))
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    diag_doc = json.loads((args.diag_dir / "diag_v4_report.json").read_text(encoding="utf-8"))
    baseline_diag = {str(r["query_id"]): str(r["bucket"]) for r in diag_doc.get("per_query", [])}
    preds_blob = json.loads((args.diag_dir / "preds_v4_baseline.json").read_text(encoding="utf-8"))
    ranked_top20_by_qid = {str(qid): list(row.get("ranked_video_ids") or []) for qid, row in preds_blob["preds"].items()}

    with UnifiedMultimodalSearchPipeline(
        db_path=db_path, faiss_path=faiss_path, device="auto", use_disk_cache=False,
        rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=False,
    ) as pipe:
        indexed_vids = set(pipe.video_durations.keys())
        an_queries, _ = _load_tune_queries(args.split_manifest, indexed_vids=indexed_vids)
        base_ev = evaluate_activitynet_full_chain(
            an_queries, preds_blob["preds"], indexed_video_ids=indexed_vids,
            given_video_predictions_by_qid=preds_blob.get("gv"), tiou_threshold=0.5,
        )
        base_hits = list(base_ev.pop("per_query_hits", []))
        print(
            f"[Frozen Baseline] FC={base_ev['full_chain_hit_at_1_count']}/200 ({base_ev['full_chain_hit_at_1']*100:.2f}%) | "
            f"K=3={base_ev['by_chain_length']['3']['full_chain_hit_at_1']*100:.2f}% | "
            f"K>=4={base_ev['by_chain_length']['>=4']['full_chain_hit_at_1']*100:.2f}%",
            flush=True,
        )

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

        p05_balanced = {"w_net_iou": 0.35, "w_net_logp": 0.20, "w_lgb_iou": 0.45, "w_lgb_logp": 0.20}
        p05_strong = {"w_net_iou": 0.25, "w_net_logp": 0.30, "w_lgb_iou": 0.35, "w_lgb_logp": 0.30}
        net_heavy = {"w_net_iou": 0.55, "w_net_logp": 0.20, "w_lgb_iou": 0.35, "w_lgb_logp": 0.10}

        results: list[dict[str, Any]] = []
        single_runs: list[tuple[str, Path, dict[str, Any]]] = [
            ("v5-3bb + Locked DP + PTS-Uniform (M=128, Interp)", v5_3bb_dir, {"pts_uniform_sampling": True, "direct_high_res": False}),
            ("v5-3bb + Locked DP + PTS-Uniform (M=128, Direct High-Res)", v5_3bb_dir, {"pts_uniform_sampling": True, "direct_high_res": True}),
            ("v5-1bb + Locked DP + PTS-Uniform (M=128, Interp)", v5_1bb_dir, {"pts_uniform_sampling": True, "direct_high_res": False}),
            ("v4 + PTS-Uniform (M=128) + Balanced P05", v4_dir, {"pts_uniform_sampling": True, "dp_cfg_overrides": p05_balanced}),
            ("v4 + PTS-Uniform (M=128) + Strong P05", v4_dir, {"pts_uniform_sampling": True, "dp_cfg_overrides": p05_strong}),
            ("v4 + PTS-Uniform (M=128) + Net-Heavy", v4_dir, {"pts_uniform_sampling": True, "dp_cfg_overrides": net_heavy}),
            ("v4 + PTS-Uniform (M=128) + Isolated C2 Relaxation", v4_dir, {
                "pts_uniform_sampling": True, "k_scale_overlap_override": False, "max_ov_ratio_override": 0.45,
            }),
            ("v4 + PTS-Uniform (M=128) + C2 Relax + Higher w_ov=1.2 + Balanced P05", v4_dir, {
                "pts_uniform_sampling": True,
                "k_scale_overlap_override": False,
                "max_ov_ratio_override": 0.45,
                "dp_cfg_overrides": {**p05_balanced, "w_ov": 1.2},
            }),
        ]

        for label, cdir, kw in single_runs:
            row, _, _ = _run_ablation(
                label, cdir, pipe, an_queries, cvecs768, cvecs864, clauses_meta,
                ranked_top20_by_qid, indexed_vids, dp_cfg, grid_m=128,
                baseline_hits=base_hits, baseline_diag=baseline_diag, **kw,
            )
            results.append(row)

        # #4: Fair 3-bb Tune Hook (M=48) check on clean Grounder v5-3bb vs Grounder v3 (47/200)
        store_tune = _load_split_feature_store(args.work_root, "tune")
        tmap_raw = store_tune["text_str_to_idx"]
        norm_tmap: dict[str, int] = {}
        for ks, vi in tmap_raw.items():
            norm_tmap.setdefault(_norm_clause_text(ks), int(vi))
        mb_store = {"frame_data": store_tune["frame_data"], "tmap": tmap_raw, "norm_tmap": norm_tmap, "tvecs": store_tune["text_vecs"]}
        row_3bb, _, _ = _run_ablation(
            "3-bb Tune Hook (M=48): v5-3bb + Locked DP",
            v5_3bb_dir, pipe, an_queries, cvecs768, cvecs864, clauses_meta,
            ranked_top20_by_qid, indexed_vids, dp_cfg, grid_m=48, mb_store=mb_store,
            baseline_hits=base_hits, baseline_diag=baseline_diag,
        )
        results.insert(3, row_3bb)
        del store_tune, mb_store

        # #10 & #11: Ensembles (0.6 * v4 + 0.4 * v5-3bb)
        results.append(
            _run_ensemble_ablation(
                "Ensemble (0.6*v4 + 0.4*v5-3bb) + PTS-Uniform (M=128) + Locked DP",
                v4_dir, v5_3bb_dir, 0.6, pipe, an_queries, cvecs768, cvecs864,
                clauses_meta, ranked_top20_by_qid, indexed_vids, dp_cfg,
                grid_m=128, pts_uniform_sampling=True,
                baseline_hits=base_hits, baseline_diag=baseline_diag,
            )
        )
        results.append(
            _run_ensemble_ablation(
                "Ensemble (0.6*v4 + 0.4*v5-3bb) + PTS-Uniform (M=128) + Balanced P05",
                v4_dir, v5_3bb_dir, 0.6, pipe, an_queries, cvecs768, cvecs864,
                clauses_meta, ranked_top20_by_qid, indexed_vids, {**dp_cfg, **p05_balanced},
                grid_m=128, pts_uniform_sampling=True,
                baseline_hits=base_hits, baseline_diag=baseline_diag,
            )
        )

    _free_cuda()
    out_path = args.out_dir / "focused_sweep_report.json"
    out_path.write_text(
        json.dumps({"baseline": base_ev, "sweep": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[FOCUSED SWEEP DONE]", out_path, flush=True)


if __name__ == "__main__":
    main()
