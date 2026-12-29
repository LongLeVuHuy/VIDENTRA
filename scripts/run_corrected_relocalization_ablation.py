"""Phase 2 Controlled Re-Ablation on Tune 200q (Protocol A Fixed-Retrieval & Protocol B End-to-End).

Zero Leakage & Provenance:
- Evaluates strictly on Tune 200q (seed=20261213, gallery=220, rules-only, text CPU, VPG CUDA, C2F Top-5).
- Never touches Valid-Confirm, Test, or fresh_test.
- Never overwrites historical experiments (writes exclusively to `work/experiments/phase2_reablation_20261214/`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import lightgbm as lgb
import numpy as np
import psutil
import torch

from videntra.evaluation.moment_selection import select_representative_moments_by_video
from scripts.run_phase9_ablations import _hardware_info, _load_tune200_workload
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import (
    compute_tiou,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.evaluation.provenance import (
    aggregate_k_ge_4,
    atomic_write_json,
    can_resume_run,
    compute_run_fingerprint,
    evaluate_promotion_guardrails,
    hash_predictions,
    mark_run_completed,
)
from videntra.localization.selective_relocalization import (
    CandidateSpanQualityScorer,
    EventUncertaintyEstimator,
    _tiou_1d,
    candidate_feature_schema_sha256,
    compute_frame_change_points,
    extract_candidate_span_features,
    extract_event_uncertainty_features,
    generate_event_span_candidates,
    selective_relocalize_chain,
    uncertainty_feature_schema_sha256,
)
from videntra.localization.vpg_transformer import enforce_monotonic_start_order
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
MANIFEST = ROOT / "splits/tune_manifest.json"
IDS_FILE = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")
GROUNDER_DIR = ROOT / "vpg_sota_v4/rl"
LEGACY_MODELS_DIR = Path("work/experiments/phase4_models_20261213")
PHASE2_MODELS_DIR = Path("work/experiments/phase2_models_20261214")
OUT_ROOT = Path("work/experiments/phase2_reablation_20261214")
REPORT_JSON = Path("benchmark/corrected_relocalization_ablation.json")
REPORT_MD = Path("benchmark/corrected_relocalization_ablation.md")
SEED = 20261213


def _load_calibrator(model_dir: Path) -> dict[str, Any]:
    summary = json.loads((model_dir / "training_summary.json").read_text(encoding="utf-8"))
    unc = summary["uncertainty"]
    return {
        "platt_a": float(unc["platt_a"]),
        "platt_b": float(unc["platt_b"]),
        "score_space": str(unc.get("score_space", "raw_margin")),
    }


def _legacy_dp(
    candidates_per_event: Sequence[Sequence[tuple[float, float]]],
    qualities_per_event: Sequence[Sequence[float]],
    *,
    relations_to_prev: Sequence[str] | None,
    uncertainties: np.ndarray,
    duration_sec: float,
    delta_accept: float,
    anchor_weight: float,
    order_tol_sec: float = 0.5,
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Reproduce legacy P0-05 DP (treated `after` identically to `before`) ONLY for controlled isolation."""
    k_ev = len(candidates_per_event)
    dur = max(1e-3, float(duration_sec))
    rels = [
        str(relations_to_prev[i]) if (relations_to_prev and i < len(relations_to_prev)) else ("start" if i == 0 else "before")
        for i in range(k_ev)
    ]
    unary = []
    for k in range(k_ev):
        u_arr = np.asarray(qualities_per_event[k], dtype=np.float64).copy()
        u_k = float(np.clip(uncertainties[k], 0.0, 1.0))
        if u_arr.size > 0:
            u_arr[0] += float(anchor_weight) * (1.0 - u_k) + float(delta_accept)
        unary.append(u_arr)

    dp = [unary[0].copy()]
    back = [np.zeros((len(candidates_per_event[0]),), dtype=np.int64)]
    for k in range(1, k_ev):
        c_prev_n = len(candidates_per_event[k - 1])
        c_curr_n = len(candidates_per_event[k])
        dp_k = np.full((c_curr_n,), -1e9, dtype=np.float64)
        bp_k = np.zeros((c_curr_n,), dtype=np.int64)
        rel = rels[k]
        for j in range(c_curr_n):
            sj, ej = candidates_per_event[k][j]
            best_sc, best_i = -1e9, 0
            for i in range(c_prev_n):
                si, ei = candidates_per_event[k - 1][i]
                trans = 0.0
                if rel in ("before", "after"):
                    if si > sj + order_tol_sec or ei > ej + order_tol_sec:
                        viol = (max(0.0, si - sj) + max(0.0, ei - ej)) / dur
                        trans -= 2.5 + 3.0 * viol
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.75:
                        trans -= 1.2 * (ov_iou - 0.75)
                    elif ei > sj:
                        min_d = max(1e-3, min(ei - si, ej - sj))
                        ov_frac = (min(ei, ej) - max(si, sj)) / min_d
                        if ov_frac > 0.45:
                            trans -= 0.25 * (ov_frac - 0.45)
                elif rel == "simultaneous":
                    if max(0.0, min(ei, ej) - max(si, sj)) > 0.0:
                        trans += 0.15
                else:
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.85:
                        trans -= 0.6 * (ov_iou - 0.85)
                tot = float(dp[k - 1][i]) + trans + float(unary[k][j])
                if tot > best_sc:
                    best_sc, best_i = tot, i
            dp_k[j], bp_k[j] = best_sc, best_i
        dp.append(dp_k)
        back.append(bp_k)

    idxs = [0] * k_ev
    idxs[-1] = int(np.argmax(dp[-1]))
    for k in range(k_ev - 1, 0, -1):
        idxs[k - 1] = int(back[k][idxs[k]])
    chosen = [candidates_per_event[k][idxs[k]] for k in range(k_ev)]
    n_reloc = sum(1 for c_idx in idxs if c_idx != 0)
    return chosen, {"applied": n_reloc > 0, "n_relocated": int(n_reloc)}


def _controlled_relocalize_chain(
    inp: Mapping[str, Any],
    *,
    u_booster: lgb.Booster | None,
    u_cal: Mapping[str, Any],
    c_scorer: CandidateSpanQualityScorer,
    double_sigmoid: bool,
    legacy_budget: bool,
    legacy_dp: bool,
    use_chain_dp: bool = True,
    mode: str = "full_selective",
    max_events_to_refine: int = 2,
    uncertainty_thresh: float = 0.35,
    delta_accept: float = 0.05,
    anchor_weight: float = 0.20,
    u_est_override: EventUncertaintyEstimator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run controlled selective relocalization isolating individual bug fixes on frozen R0 inputs."""
    base_spans = np.asarray(inp["base_spans"], dtype=np.float64).copy()
    k_ev = int(base_spans.shape[0])
    ts = np.asarray(inp["timestamps_sec"], dtype=np.float64)
    dense_curve = np.asarray(inp["dense_curve"], dtype=np.float64)
    dur = max(1e-3, float(inp["duration_sec"]))
    rels = list(inp["relations_to_prev"])
    f_rep = inp.get("frame_embeddings")
    ps_mat = inp.get("p_start_global")
    pe_mat = inp.get("p_end_global")
    seed_spans = inp.get("seed_spans")
    bb_curves = inp.get("bb_curves")

    if not double_sigmoid and not legacy_budget and not legacy_dp and u_est_override is not None:
        return selective_relocalize_chain(
            base_spans=base_spans,
            dense_curve=dense_curve,
            frame_embeddings=f_rep,
            timestamps_sec=ts,
            duration_sec=dur,
            relations_to_prev=rels,
            seed_spans=seed_spans,
            p_start_global=ps_mat,
            p_end_global=pe_mat,
            backbone_curves=bb_curves,
            uncertainty_estimator=u_est_override,
            candidate_scorer=c_scorer,
            mode=mode,
            max_events_to_refine=max_events_to_refine,
            uncertainty_thresh=uncertainty_thresh,
            delta_accept=delta_accept,
            anchor_weight=anchor_weight,
            use_chain_dp=use_chain_dp,
            return_candidates=True,
        )

    m = min(ts.size, dense_curve.shape[1]) if dense_curve.ndim == 2 else 0
    if k_ev == 0 or m < 4:
        return base_spans, {"applied": False, "n_relocated": 0, "selected_indices": [], "boundary_clipped_count": 0}

    u_feats = extract_event_uncertainty_features(
        base_spans=base_spans,
        dense_curve=dense_curve[:, :m],
        timestamps_sec=ts[:m],
        duration_sec=dur,
        relations_to_prev=rels,
        seed_spans=seed_spans,
        p_start_global=ps_mat[:, :m] if ps_mat is not None else None,
        p_end_global=pe_mat[:, :m] if pe_mat is not None else None,
        backbone_curves=bb_curves,
    )
    if u_booster is not None:
        raw = np.asarray(u_booster.predict(u_feats, raw_score=not double_sigmoid), dtype=np.float64)
        a, b = float(u_cal["platt_a"]), float(u_cal["platt_b"])
        unc = 1.0 / (1.0 + np.exp(-np.clip(a * raw + b, -20.0, 20.0)))
    elif u_est_override is not None:
        unc = u_est_override.score(u_feats)
    else:
        unc = EventUncertaintyEstimator(mode="standardized_z").score(u_feats)

    if legacy_budget:
        if max_events_to_refine >= k_ev:
            selected_indices = set(range(k_ev))
        else:
            ranked_ev = np.argsort(-unc, kind="mergesort")
            selected_indices = {
                int(ei) for ei in ranked_ev[: max(1, int(max_events_to_refine))]
                if float(unc[int(ei)]) >= float(uncertainty_thresh)
            }
    else:
        from videntra.localization.selective_relocalization import select_events_to_refine
        selected_indices = set(
            select_events_to_refine(unc, max_events_to_refine=max_events_to_refine, uncertainty_thresh=uncertainty_thresh)
        )

    if not selected_indices:
        return np.round(base_spans, 4), {
            "applied": False,
            "n_relocated": 0,
            "selected_indices": [],
            "boundary_clipped_count": 0,
        }

    jumps = compute_frame_change_points(f_rep[:m] if f_rep is not None else None, m)
    cands_all: list[list[tuple[float, float]]] = []
    quals_all: list[list[float]] = []
    for k in range(k_ev):
        s0 = max(0.0, float(base_spans[k, 0]))
        e0 = min(dur, max(s0 + 0.5, float(base_spans[k, 1])))
        ps_r = ps_mat[k, :m] if (ps_mat is not None and k < len(ps_mat)) else None
        pe_r = pe_mat[k, :m] if (pe_mat is not None and k < len(pe_mat)) else None
        if k in selected_indices:
            cands_k = generate_event_span_candidates(
                event_idx=k,
                base_spans=base_spans,
                dense_curve=dense_curve[k, :m],
                frame_embeddings=f_rep,
                timestamps_sec=ts[:m],
                duration_sec=dur,
                p_start_row=ps_r,
                p_end_row=pe_r,
                mode=mode,
            )
        else:
            cands_k = [(round(s0, 4), round(e0, 4))]
        f_mat = np.stack([
            extract_candidate_span_features(
                cand_span=c_span,
                base_span=(s0, e0),
                event_idx=k,
                k_events=k_ev,
                event_uncertainty=float(unc[k]),
                dense_curve=dense_curve[k, :m],
                jumps=jumps,
                timestamps_sec=ts[:m],
                duration_sec=dur,
                p_start_row=ps_r,
                p_end_row=pe_r,
                is_original=(ci == 0),
            )
            for ci, c_span in enumerate(cands_k)
        ], axis=0)
        cands_all.append(cands_k)
        quals_all.append(c_scorer.score_batch(f_mat).tolist())

    if use_chain_dp:
        dp_fn = _legacy_dp if legacy_dp else None
        if dp_fn is not None:
            chosen, dp_meta = dp_fn(
                cands_all, quals_all, relations_to_prev=rels, uncertainties=unc,
                duration_sec=dur, delta_accept=delta_accept, anchor_weight=anchor_weight,
            )
        else:
            from videntra.localization.selective_relocalization import decode_multicandidate_chain_dp
            chosen, dp_meta = decode_multicandidate_chain_dp(
                cands_all, quals_all, relations_to_prev=rels, uncertainties=unc,
                duration_sec=dur, delta_accept=delta_accept, anchor_weight=anchor_weight,
            )
        out = np.asarray(chosen, dtype=np.float64)
        n_reloc = int(dp_meta["n_relocated"])
        if n_reloc == 0:
            out = base_spans.copy()
    else:
        out = base_spans.copy()
        n_reloc = 0
        for k in selected_indices:
            q0 = quals_all[k][0]
            best_idx = int(np.argmax(quals_all[k]))
            if best_idx > 0 and quals_all[k][best_idx] >= q0 + float(delta_accept):
                out[k, 0], out[k, 1] = cands_all[k][best_idx]
                n_reloc += 1
        if n_reloc > 0 and mode not in ("duration_only", "center_reloc"):
            out = enforce_monotonic_start_order(out, dur, relations_to_prev=rels)

    return np.round(out, 4), {
        "applied": n_reloc > 0,
        "n_relocated": n_reloc,
        "selected_indices": sorted(selected_indices),
        "cands_all": cands_all,
        "boundary_clipped_count": 0,
    }


def _score_and_decompose(
    preds: dict[str, Any],
    queries: list[dict[str, Any]],
    gallery: set[str],
    telemetry: dict[str, Any],
    peak_mib: dict[str, float],
    peak_ram_mib: float,
    receipt: dict[str, Any],
    *,
    base_preds: dict[str, Any] | None = None,
    reloc_meta_by_q: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scores = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids=gallery)
    per_query_hits = list(scores["per_query_hits"])
    per_strict_hits = list(scores["per_query_strict_hits"])
    assert sum(per_strict_hits) == int(scores["full_chain_hit_at_1_strict_order_count"])
    per_video_hits = [int(preds[q["query_id"]]["top_k_results"][0]["video_id"] == q["video_id"]) for q in queries]

    ms_list = [float(telemetry[q["query_id"]]["ms"]) for q in queries]
    p50, p95, p99 = np.percentile(ms_list, [50, 95, 99]).round(2).tolist() if ms_list else [0.0, 0.0, 0.0]

    # Failure decomposition on Top-1 GT-matched videos (post-inference read-only analysis)
    sel_total = 0
    sel_wrong_already_ok = 0
    miss_total = 0
    miss_selected = 0
    miss_sel_reachable = 0
    miss_sel_fixed = 0
    ok_total = 0
    ok_corrupted = 0
    boundary_clipped = 0

    for q in queries:
        qid = q["query_id"]
        gt_vid = q["video_id"]
        res_top1 = preds[qid]["top_k_results"][0]
        if res_top1["video_id"] != gt_vid:
            continue
        sp_map = {s["clause_id"]: s for s in res_top1["event_spans"] if s.get("status") != "missing"}
        base_map = (
            {s["clause_id"]: s for s in base_preds[qid]["top_k_results"][0]["event_spans"] if s.get("status") != "missing"}
            if base_preds is not None
            else sp_map
        )
        rm = (reloc_meta_by_q or {}).get(qid, {})
        sel_set = set(rm.get("selected_indices") or ())
        cands_all = rm.get("cands_all") or []
        boundary_clipped += int(rm.get("boundary_clipped_count", 0))

        for k, ev in enumerate(q["events"]):
            cid = ev["clause_id"]
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            b_sp = base_map.get(cid)
            n_sp = sp_map.get(cid)
            b_tiou = compute_tiou(float(b_sp["start_sec"]), float(b_sp["end_sec"]), gs, ge) if b_sp else 0.0
            n_tiou = compute_tiou(float(n_sp["start_sec"]), float(n_sp["end_sec"]), gs, ge) if n_sp else 0.0
            is_sel = k in sel_set
            if is_sel:
                sel_total += 1
                if b_tiou >= 0.5:
                    sel_wrong_already_ok += 1
            if b_tiou < 0.5:
                miss_total += 1
                if is_sel:
                    miss_selected += 1
                    if k < len(cands_all) and cands_all[k]:
                        if max(compute_tiou(cs, ce, gs, ge) for cs, ce in cands_all[k]) >= 0.5:
                            miss_sel_reachable += 1
                    if n_tiou >= 0.5:
                        miss_sel_fixed += 1
            else:
                ok_total += 1
                if n_tiou < 0.5:
                    ok_corrupted += 1

    return {
        "metrics": {
            "video_hit_at_1": float(scores["retrieval"]["r_at_1"]),
            "video_hit_at_5": float(scores["retrieval"]["r_at_5"]),
            "video_recall_at_20": float(scores["video_recall_at_20"]),
            "full_chain_hit_at_1": float(scores["full_chain_hit_at_1"]),
            "full_chain_hit_at_1_strict_order": float(scores["full_chain_hit_at_1_strict_order"]),
            "full_chain_hit_at_5": float(scores["full_chain_hit_at_5"]),
            "given_video_full_chain_hit_at_1": float(scores["given_video_full_chain_hit_at_1"]),
            "per_event_tiou_05_rate": float(scores["per_event_tiou_05_rate"]),
            "e2e_mean_tiou": float(scores["e2e_mean_tiou"]),
            "by_exact_chain_length": scores["by_exact_chain_length"],
            "temporal_relations": scores["temporal_relations"],
        },
        "failure_decomposition": {
            "selected_events_total": sel_total,
            "wrong_event_selection_rate": round(sel_wrong_already_ok / max(1, sel_total), 4) if sel_total else 0.0,
            "missed_events_top1_correct": miss_total,
            "miss_selected_recall": round(miss_selected / max(1, miss_total), 4) if miss_total else 0.0,
            "selected_miss_candidate_oracle_reach": round(miss_sel_reachable / max(1, miss_selected), 4) if miss_selected else 0.0,
            "selected_miss_fixed_count": miss_sel_fixed,
            "correct_events_top1_correct": ok_total,
            "correct_event_corrupted_count": ok_corrupted,
            "correct_event_corruption_rate": round(ok_corrupted / max(1, ok_total), 4) if ok_total else 0.0,
            "boundary_clipped_count": boundary_clipped,
        },
        "latency_ms": {"p50": p50, "p95": p95, "p99": p99},
        "peak_vram_mib": peak_mib,
        "peak_ram_rss_mib": peak_ram_mib,
        "per_video_hits": per_video_hits,
        "per_chain_hits": per_query_hits,
        "per_strict_hits": per_strict_hits,
        "prediction_sha256": hash_predictions(preds),
        "receipt": receipt,
    }


def _compare_vs_base(evals: dict[str, dict[str, Any]], base_id: str, queries: list[dict[str, Any]]) -> dict[str, Any]:
    groups = [q["source_group_id"] for q in queries]
    base = evals[base_id]
    bv, bc, bs = base["per_video_hits"], base["per_chain_hits"], base["per_strict_hits"]
    seen_hashes = {base["prediction_sha256"]: base_id}
    out: dict[str, Any] = {}
    for cid, sc in evals.items():
        if cid == base_id:
            continue
        ci_fc = paired_source_group_bootstrap_ci(sc["per_chain_hits"], bc, groups, n_resamples=10000, seed=SEED)
        ci_st = paired_source_group_bootstrap_ci(sc["per_strict_hits"], bs, groups, n_resamples=10000, seed=SEED)
        ci_vh = paired_source_group_bootstrap_ci(sc["per_video_hits"], bv, groups, n_resamples=10000, seed=SEED)
        rescued = sum(1 for b, c in zip(bc, sc["per_chain_hits"]) if b == 0 and c == 1)
        harmed = sum(1 for b, c in zip(bc, sc["per_chain_hits"]) if b == 1 and c == 0)
        m, m0 = sc["metrics"], base["metrics"]
        promo = evaluate_promotion_guardrails(
            n_total=len(queries),
            cand_video_hits=sum(sc["per_video_hits"]),
            base_video_hits=sum(bv),
            cand_chain_hits=sum(sc["per_chain_hits"]),
            base_chain_hits=sum(bc),
            cand_by_exact_len=m["by_exact_chain_length"],
            base_by_exact_len=m0["by_exact_chain_length"],
            peak_vram_allocated_mib=float(sc["peak_vram_mib"]["allocated"]),
            ci95_full_chain_low=float(ci_fc["ci95_low"]),
        )
        ph = sc["prediction_sha256"]
        dup = seen_hashes.get(ph)
        if ph not in seen_hashes:
            seen_hashes[ph] = cid
        out[cid] = {
            "delta_fc1": round(m["full_chain_hit_at_1"] - m0["full_chain_hit_at_1"], 6),
            "delta_strict_fc1": round(m["full_chain_hit_at_1_strict_order"] - m0["full_chain_hit_at_1_strict_order"], 6),
            "delta_vh1": round(m["video_hit_at_1"] - m0["video_hit_at_1"], 6),
            "ci95_full_chain": ci_fc,
            "ci95_strict_full_chain": ci_st,
            "ci95_video": ci_vh,
            "rescued_queries": rescued,
            "harmed_queries": harmed,
            "net_rescued": rescued - harmed,
            "duplicate_predictions_of": dup,
            "promotion_checks": promo,
        }
    return out


def _run_e2e_config(
    cfg_id: str,
    *,
    method_name: str,
    hypothesis: str,
    independent_var: str,
    reloc_cfg: dict[str, Any] | None,
    online_only: bool,
    queries: list[dict[str, Any]],
    texts: dict[str, str],
    encoder: OnlineMultiBackboneTextEncoder,
    out_dir: Path,
    capture_inputs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]] | None]:
    fp_info = compute_run_fingerprint(
        {
            "protocol": "B_end_to_end",
            "config_id": cfg_id,
            "seed": SEED,
            "online_only": online_only,
            "grounder_dir": GROUNDER_DIR.as_posix(),
            "reloc_cfg": reloc_cfg,
            "uncertainty_schema": uncertainty_feature_schema_sha256(),
            "candidate_schema": candidate_feature_schema_sha256(),
            "query_ids": [q["query_id"] for q in queries],
        },
        {
            "manifest": MANIFEST,
            "ids_file": IDS_FILE,
            "u_model": (reloc_cfg or {}).get("uncertainty_model_path"),
            "c_model": (reloc_cfg or {}).get("candidate_model_path"),
            **{f"ckpt_{p.name}": p for p in sorted(GROUNDER_DIR.glob("*.pt"))},
        },
    )
    expected_qids = [str(q["query_id"]) for q in queries]
    if (not capture_inputs) and can_resume_run(out_dir, fp_info["fingerprint_sha256"], expected_query_ids=expected_qids):
        print(f"[{cfg_id}] Resuming verified fingerprint at {out_dir}", flush=True)
        return (
            json.loads((out_dir / "eval.json").read_text(encoding="utf-8")),
            json.loads((out_dir / "preds.json").read_text(encoding="utf-8"))["preds"],
            None,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    completed_marker = out_dir / "completed.json"
    if completed_marker.exists():
        completed_marker.unlink()
    atomic_write_json(out_dir / "fingerprint.json", fp_info)

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    proc = psutil.Process(os.getpid())
    peak_ram = proc.memory_info().rss / (2**20)
    preds: dict[str, Any] = {}
    telemetry: dict[str, Any] = {}
    captured: dict[str, dict[str, Any]] | None = {} if capture_inputs else None

    with UnifiedMultimodalSearchPipeline(
        db_path=resolve_env_db_path(),
        faiss_path=resolve_env_faiss_path(),
        device="cuda",
        text_encoder_device="cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_grid_m=128,
        grounder_v2_dir=GROUNDER_DIR,
        span2d_mode="off",
        multibackbone_features_dir=ROOT / "features/tune",
        multibackbone_dense128_dir=ROOT / "features/tune_dense128",
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=5,
        grounder_vpg_alpha=0.25,
        grounder_vpg_rerank_weight=0.35,
        online_mb_text_encoder=encoder,
        disable_mb_text_store_lookup=online_only,
        fast_reranker_mode="lgbm_lambdarank",
        selective_reloc_config=reloc_cfg,
        capture_vpg_signals=bool(capture_inputs),
    ) as pipe:
        if capture_inputs:
            pipe._capture_reloc_inputs = True
        gallery = set(pipe.video_durations)
        for text in list(texts.values())[:5]:
            pipe.search_with_metadata(snapshot_id="phase2", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        for i, (qid, text) in enumerate(texts.items(), 1):
            t0 = perf_counter()
            resp = pipe.search_with_metadata(snapshot_id="phase2", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000.0
            peak_ram = max(peak_ram, proc.memory_info().rss / (2**20))
            ranked = [str(m.video_id) for m in (resp["ranked_videos"] or resp["moments"])]
            reps, _ = select_representative_moments_by_video(resp["moments"])
            preds[qid] = {
                "ranked_video_ids": ranked,
                "top_k_results": [
                    {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                    for v in ranked
                ],
            }
            telemetry[qid] = {"ms": round(ms, 3)}
            if captured is not None:
                captured[qid] = dict(getattr(pipe, "_last_captured_reloc_inputs", {}) or {})
            if i == 1 or i % 50 == 0:
                print(f"[{cfg_id}] {i}/200 ms={ms:.1f}", flush=True)

        peak_mib = {
            "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
            "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
        } if torch.cuda.is_available() else {"allocated": 0.0, "reserved": 0.0}

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    receipt = {
        "config_id": cfg_id,
        "method_name": method_name,
        "hypothesis": hypothesis,
        "independent_variable": independent_var,
        "seed": SEED,
        "fingerprint_sha256": fp_info["fingerprint_sha256"],
        "hardware": _hardware_info(),
        **fp_info["components"]["git"],
    }
    atomic_write_json(out_dir / "preds.json", {"preds": preds, "gallery": sorted(gallery), "telemetry": telemetry}, indent=None)
    ev = _score_and_decompose(preds, queries, gallery, telemetry, peak_mib, round(peak_ram, 2), receipt)
    atomic_write_json(out_dir / "eval.json", ev)
    mark_run_completed(out_dir, fp_info["fingerprint_sha256"], n_queries=len(preds), preds_sha256=hash_predictions(preds))
    return ev, preds, captured


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Controlled Re-Ablation (Protocol A & B).")
    parser.add_argument("--skip-protocol-b", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    proto_a_root = OUT_ROOT / "protocol_a_fixed_retrieval"
    proto_b_root = OUT_ROOT / "protocol_b_end_to_end"
    queries, texts = _load_tune200_workload()

    leg_cal = _load_calibrator(LEGACY_MODELS_DIR)
    p2_cal = _load_calibrator(PHASE2_MODELS_DIR)
    leg_u_bst = lgb.Booster(model_file=str(LEGACY_MODELS_DIR / "uncertainty_lgbm.txt"))
    p2_u_bst = lgb.Booster(model_file=str(PHASE2_MODELS_DIR / "uncertainty_lgbm.txt"))
    leg_c_scorer = CandidateSpanQualityScorer(mode="learned_lgbm", booster_path=LEGACY_MODELS_DIR / "candidate_tiou_lgbm.txt")
    p2_c_scorer = CandidateSpanQualityScorer(mode="learned_lgbm", booster_path=PHASE2_MODELS_DIR / "candidate_tiou_lgbm.txt")
    tf_c_scorer = CandidateSpanQualityScorer(mode="training_free")
    p2_u_est = EventUncertaintyEstimator(mode="learned_lgbm_calibrated", booster_path=PHASE2_MODELS_DIR / "uncertainty_lgbm.txt", calibrator=p2_cal)

    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    try:
        # Step 1: Run R0_e2e once and capture frozen retrieval + initial grounding signals for Protocol A
        r0_eval, r0_preds, captured_inputs = _run_e2e_config(
            "R0_e2e",
            method_name="Chuỗi VPG 3-Backbone Chuẩn (Baseline Đông Cứng)",
            hypothesis="Frozen production baseline on verified codebase.",
            independent_var="None (frozen baseline)",
            reloc_cfg=None,
            online_only=False,
            queries=queries,
            texts=texts,
            encoder=encoder,
            out_dir=proto_b_root / "R0_e2e",
            capture_inputs=True,
        )
        assert captured_inputs is not None

        # Protocol A — Fixed Retrieval (all run strictly over frozen R0 ranked videos & initial spans)
        proto_a_specs = [
            ("R0", "Chuỗi VPG 3-Backbone Chuẩn (Baseline Cố định Retrieval)", "Frozen baseline.", "None", None),
            ("R1", "Tái định vị cũ (Tái lập lỗi double-sigmoid + budget + feature + DP)", "Reproduces Phase 9 buggy selective stack on fixed retrieval.", "double_sigmoid=True, legacy_budget=True, legacy_models, legacy_dp=True", dict(u_booster=leg_u_bst, u_cal=leg_cal, c_scorer=leg_c_scorer, double_sigmoid=True, legacy_budget=True, legacy_dp=True)),
            ("R2", "Sửa hiệu chuẩn Platt logit thô (giữ model/budget/DP cũ)", "Isolates P0-02 raw-margin Platt fix.", "double_sigmoid=False (raw_score=True) on legacy models/budget/DP", dict(u_booster=leg_u_bst, u_cal=leg_cal, c_scorer=leg_c_scorer, double_sigmoid=False, legacy_budget=True, legacy_dp=True)),
            ("R3", "Sửa hiệu chuẩn Platt + Sửa ngân sách & ngưỡng chọn sự kiện", "Isolates P0-04 budget/threshold fix on top of P0-02.", "double_sigmoid=False, legacy_budget=False on legacy models/DP", dict(u_booster=leg_u_bst, u_cal=leg_cal, c_scorer=leg_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=True)),
            ("R4", "Sửa Platt + Ngân sách + Huấn luyện OOF 2 tầng (chưa sửa DP)", "Isolates P0-03 OOF model retraining on top of P0-02/04.", "phase2 OOF models, legacy_dp=True", dict(u_booster=p2_u_bst, u_cal=p2_cal, c_scorer=p2_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=True)),
            ("R5", "Sửa hướng DP quan hệ thời gian (trên cấu hình cũ)", "Isolates P0-05 directional DP fix vs R1.", "legacy_dp=False on R1 stack", dict(u_booster=leg_u_bst, u_cal=leg_cal, c_scorer=leg_c_scorer, double_sigmoid=True, legacy_budget=True, legacy_dp=False)),
            ("R6", "Tái định vị chọn lọc đầy đủ đã sửa lỗi + DP đa ứng viên", "Full corrected pipeline (Platt + Budget + OOF Scorer + Directional DP).", "All P0-02..P0-05 fixes + phase2 OOF models", dict(u_booster=p2_u_bst, u_cal=p2_cal, c_scorer=p2_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=False, u_est_override=p2_u_est)),
            ("R7", "Chấm điểm ứng viên OOF đã sửa lỗi (Không dùng DP)", "Isolates learned scorer contribution without DP.", "use_chain_dp=False", dict(u_booster=p2_u_bst, u_cal=p2_cal, c_scorer=p2_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=False, use_chain_dp=False, u_est_override=p2_u_est)),
            ("R8", "DP đa ứng viên đã sửa lỗi (Không dùng scorer học, Training-free)", "Isolates directional DP with training-free scorer.", "scorer_mode='training_free', use_chain_dp=True", dict(u_booster=p2_u_bst, u_cal=p2_cal, c_scorer=tf_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=False, u_est_override=p2_u_est)),
            ("D_only", "Co giãn độ dài quanh tâm cố định (Bất biến tâm)", "Tests pure duration scaling invariance under fixed retrieval.", "mode='duration_only', use_chain_dp=False, thresh=0.0, budget=4", dict(u_booster=p2_u_bst, u_cal=p2_cal, c_scorer=p2_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=False, use_chain_dp=False, mode="duration_only", max_events_to_refine=4, uncertainty_thresh=0.0, delta_accept=0.03, u_est_override=p2_u_est)),
            ("C_only", "Tái định vị tâm giữ nguyên độ dài (Bất biến độ dài)", "Tests pure center re-localization invariance under fixed retrieval.", "mode='center_reloc', use_chain_dp=False", dict(u_booster=p2_u_bst, u_cal=p2_cal, c_scorer=p2_c_scorer, double_sigmoid=False, legacy_budget=False, legacy_dp=False, use_chain_dp=False, mode="center_reloc", max_events_to_refine=2, uncertainty_thresh=0.35, delta_accept=0.04, u_est_override=p2_u_est)),
        ]

        r0_gallery = set(json.loads((proto_b_root / "R0_e2e/preds.json").read_text(encoding="utf-8"))["gallery"])
        proto_a_evals: dict[str, dict[str, Any]] = {}
        for cid, m_name, hyp, ind_var, kw in proto_a_specs:
            c_dir = proto_a_root / cid
            c_dir.mkdir(parents=True, exist_ok=True)
            if kw is None:
                # R0 fixed retrieval baseline
                ev_r0 = _score_and_decompose(
                    r0_preds, queries, r0_gallery,
                    {q["query_id"]: {"ms": 0.0} for q in queries},
                    r0_eval["peak_vram_mib"], r0_eval["peak_ram_rss_mib"],
                    {**r0_eval["receipt"], "config_id": "R0", "method_name": m_name, "protocol": "A_fixed_retrieval"},
                    base_preds=r0_preds,
                )
                (c_dir / "preds.json").write_text(json.dumps({"preds": r0_preds}, ensure_ascii=False), encoding="utf-8")
                (c_dir / "eval.json").write_text(json.dumps(ev_r0, indent=2, ensure_ascii=False), encoding="utf-8")
                proto_a_evals[cid] = ev_r0
                continue

            preds_a: dict[str, Any] = {}
            tel_a: dict[str, Any] = {}
            reloc_meta_q: dict[str, dict[str, Any]] = {}
            for q in queries:
                qid = q["query_id"]
                base_q = r0_preds[qid]
                cap_q = captured_inputs.get(qid, {})
                new_topk = []
                t0 = perf_counter()
                for rank_i, item in enumerate(base_q["top_k_results"]):
                    vid = item["video_id"]
                    spans_old = list(item["event_spans"])
                    if rank_i < 5 and vid in cap_q and spans_old:
                        inp = cap_q[vid]
                        new_sp, meta = _controlled_relocalize_chain(inp, **kw)
                        if rank_i == 0:
                            reloc_meta_q[qid] = meta
                        if cid == "D_only":
                            old_arr = np.asarray(inp["base_spans"], dtype=np.float64)
                            assert np.max(np.abs(0.5 * (new_sp[:, 0] + new_sp[:, 1]) - 0.5 * (old_arr[:, 0] + old_arr[:, 1]))) <= 1e-3
                        if cid == "C_only":
                            old_arr = np.asarray(inp["base_spans"], dtype=np.float64)
                            if int(meta.get("boundary_clipped_count", 0)) == 0:
                                assert np.max(np.abs((new_sp[:, 1] - new_sp[:, 0]) - (old_arr[:, 1] - old_arr[:, 0]))) <= 1e-3
                        updated_spans = []
                        for idx_s, sp_d in enumerate(spans_old):
                            d_copy = dict(sp_d)
                            if idx_s < len(new_sp):
                                d_copy["start_sec"] = round(float(new_sp[idx_s, 0]), 4)
                                d_copy["end_sec"] = round(float(new_sp[idx_s, 1]), 4)
                            updated_spans.append(d_copy)
                        new_topk.append({"video_id": vid, "event_spans": updated_spans})
                    else:
                        new_topk.append(item)
                tel_a[qid] = {"ms": round((perf_counter() - t0) * 1000.0, 3)}
                preds_a[qid] = {"ranked_video_ids": list(base_q["ranked_video_ids"]), "top_k_results": new_topk}

            ev_a = _score_and_decompose(
                preds_a, queries, r0_gallery, tel_a,
                r0_eval["peak_vram_mib"], r0_eval["peak_ram_rss_mib"],
                {"config_id": cid, "method_name": m_name, "hypothesis": hyp, "independent_variable": ind_var, "protocol": "A_fixed_retrieval", "seed": SEED},
                base_preds=r0_preds,
                reloc_meta_by_q=reloc_meta_q,
            )
            assert ev_a["per_video_hits"] == proto_a_evals["R0"]["per_video_hits"], f"Protocol A {cid} altered video ranking!"
            (c_dir / "preds.json").write_text(json.dumps({"preds": preds_a}, ensure_ascii=False), encoding="utf-8")
            (c_dir / "eval.json").write_text(json.dumps(ev_a, indent=2, ensure_ascii=False), encoding="utf-8")
            proto_a_evals[cid] = ev_a
            print(f"[ProtoA {cid}] FC@1={ev_a['metrics']['full_chain_hit_at_1']*100:.2f}% Strict={ev_a['metrics']['full_chain_hit_at_1_strict_order']*100:.2f}% PE={ev_a['metrics']['per_event_tiou_05_rate']*100:.2f}%", flush=True)

        comps_a = _compare_vs_base(proto_a_evals, "R0", queries)

        # Protocol B — End-to-End
        proto_b_evals: dict[str, dict[str, Any]] = {"R0_e2e": r0_eval}
        if not args.skip_protocol_b:
            p2_base_cfg = {
                "enabled": True,
                "top_n_videos": 5,
                "uncertainty_mode": "learned_lgbm_calibrated",
                "uncertainty_model_path": str(PHASE2_MODELS_DIR / "uncertainty_lgbm.txt"),
                "uncertainty_calibrator": p2_cal,
                "candidate_model_path": str(PHASE2_MODELS_DIR / "candidate_tiou_lgbm.txt"),
                "max_events_to_refine": 2,
                "uncertainty_thresh": 0.35,
                "delta_accept": 0.05,
                "anchor_weight": 0.20,
            }
            proto_b_specs = [
                ("R6_e2e", "Tái định vị chọn lọc đầy đủ đã sửa lỗi + DP (E2E)", "End-to-end corrected selective relocalization with DP.", "Full corrected P0-02..05 + phase2 OOF models", {**p2_base_cfg, "scorer_mode": "learned_lgbm", "use_chain_dp": True}, False),
                ("R7_e2e", "Tái định vị chọn lọc OOF không DP (E2E)", "End-to-end learned scorer without DP.", "use_chain_dp=False", {**p2_base_cfg, "scorer_mode": "learned_lgbm", "use_chain_dp": False}, False),
                ("R8_e2e", "DP đa ứng viên đã sửa lỗi không scorer học (E2E)", "End-to-end directional DP with training-free scorer.", "scorer_mode='training_free', use_chain_dp=True", {**p2_base_cfg, "scorer_mode": "training_free", "use_chain_dp": True}, False),
                ("R9_e2e", "Tái định vị đầy đủ đã sửa lỗi trên mã hóa trực tuyến (Online E2E)", "End-to-end corrected method on forced online SigLIP2 embeddings.", "disable_mb_text_store_lookup=True", {**p2_base_cfg, "scorer_mode": "learned_lgbm", "use_chain_dp": True}, True),
            ]
            for cid, m_name, hyp, ind_var, rcfg, onl in proto_b_specs:
                ev_b, _, _ = _run_e2e_config(
                    cid, method_name=m_name, hypothesis=hyp, independent_var=ind_var,
                    reloc_cfg=rcfg, online_only=onl, queries=queries, texts=texts,
                    encoder=encoder, out_dir=proto_b_root / cid,
                )
                proto_b_evals[cid] = ev_b
                print(f"[ProtoB {cid}] VH@1={ev_b['metrics']['video_hit_at_1']*100:.2f}% FC@1={ev_b['metrics']['full_chain_hit_at_1']*100:.2f}% Strict={ev_b['metrics']['full_chain_hit_at_1_strict_order']*100:.2f}% P50={ev_b['latency_ms']['p50']:.1f}ms", flush=True)

        comps_b = _compare_vs_base(proto_b_evals, "R0_e2e", queries)
    finally:
        encoder.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "seed": SEED,
        "workload": "Tune 200q (869 events, gallery=220)",
        "protocol_a_fixed_retrieval": {"results": proto_a_evals, "comparisons_vs_R0": comps_a},
        "protocol_b_end_to_end": {"results": proto_b_evals, "comparisons_vs_R0_e2e": comps_b},
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Báo cáo Thực nghiệm Tái Định Vị Chọn Lọc Sau Khi Sửa Toàn Bộ Lỗi P0 (Phase 2)\n",
        f"- **Seed:** `{SEED}` · **Bootstrap:** `10,000` lần theo `source_group_id` · **Workload:** `Tune 200q` (`869` sự kiện, `220` video)",
        "- **Zero Leakage:** Các mô hình mới huấn luyện hoàn toàn trên `train_clean` với OOF 2 tầng (`work/experiments/phase2_models_20261214/`). `Valid-Confirm`, `Test`, `fresh_test` giữ nguyên niêm phong.\n",
        "## Giao thức A — Cố định Truy hồi (Fixed Retrieval)\n",
        "| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | E2E mIoU | K>=4 FC@1 | K>=6 FC@1 | ΔFC@1 vs R0 (CI95) | Cứu / Phá |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for cid, ev in proto_a_evals.items():
        m = ev["metrics"]
        k4r = aggregate_k_ge_4(m["by_exact_chain_length"])["full_chain_hit_at_1"] * 100.0
        k6r = m["by_exact_chain_length"].get(">=6", {}).get("full_chain_hit_at_1", 0.0) * 100.0
        if cid == "R0":
            dstr, rh = "Baseline", "—"
        else:
            c = comps_a[cid]
            ci = c["ci95_full_chain"]
            dstr = f"{c['delta_fc1']*100:+.2f}pp [{ci['ci95_low']*100:+.2f}, {ci['ci95_high']*100:+.2f}]"
            if c.get("duplicate_predictions_of"):
                dstr += f" (trùng {c['duplicate_predictions_of']})"
            rh = f"+{c['rescued_queries']} / -{c['harmed_queries']}"
        md.append(
            f"| {ev['receipt']['method_name']} | {m['video_hit_at_1']*100:.2f}% | "
            f"{m['full_chain_hit_at_1']*100:.2f}% | {m['full_chain_hit_at_1_strict_order']*100:.2f}% | "
            f"{m['per_event_tiou_05_rate']*100:.2f}% | {m['e2e_mean_tiou']*100:.2f}% | "
            f"{k4r:.2f}% | {k6r:.2f}% | {dstr} | {rh} |"
        )

    md.extend([
        "\n## Giao thức B — Toàn chuỗi End-to-End (Cho phép cập nhật tín hiệu xếp hạng)\n",
        "| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | K>=6 FC@1 | ΔFC@1 vs R0_e2e (CI95) | Cứu / Phá | P50 (ms) | VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for cid, ev in proto_b_evals.items():
        m = ev["metrics"]
        k6r = m["by_exact_chain_length"].get(">=6", {}).get("full_chain_hit_at_1", 0.0) * 100.0
        if cid == "R0_e2e":
            dstr, rh = "Baseline", "—"
        else:
            c = comps_b[cid]
            ci = c["ci95_full_chain"]
            dstr = f"{c['delta_fc1']*100:+.2f}pp [{ci['ci95_low']*100:+.2f}, {ci['ci95_high']*100:+.2f}]"
            rh = f"+{c['rescued_queries']} / -{c['harmed_queries']}"
        md.append(
            f"| {ev['receipt']['method_name']} | {m['video_hit_at_1']*100:.2f}% | "
            f"{m['full_chain_hit_at_1']*100:.2f}% | {m['full_chain_hit_at_1_strict_order']*100:.2f}% | "
            f"{m['per_event_tiou_05_rate']*100:.2f}% | {k6r:.2f}% | {dstr} | {rh} | "
            f"{ev['latency_ms']['p50']:.1f} | {ev['peak_vram_mib']['allocated']:.1f} |"
        )

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved {REPORT_JSON} and {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
