"""Shared evaluation decomposition and paired bootstrap comparison for relocalization."""
from __future__ import annotations

from typing import Any

import numpy as np


def score_and_decompose_predictions(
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
    """Score full-chain predictions and decompose selective relocalization outcomes."""
    from videntra.evaluation.multievent_evaluator import (
        compute_tiou,
        evaluate_activitynet_full_chain,
    )
    from videntra.evaluation.provenance import hash_predictions

    scores = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids=gallery)
    per_query_hits = list(scores["per_query_hits"])
    per_strict_hits = list(scores["per_query_strict_hits"])
    assert sum(per_strict_hits) == int(scores["full_chain_hit_at_1_strict_order_count"])
    per_video_hits = [int(preds[q["query_id"]]["top_k_results"][0]["video_id"] == q["video_id"]) for q in queries]

    ms_list = [float(telemetry[q["query_id"]]["ms"]) for q in queries]
    p50, p95, p99 = np.percentile(ms_list, [50, 95, 99]).round(2).tolist() if ms_list else [0.0, 0.0, 0.0]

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


def compare_metrics_vs_base(
    evals: dict[str, dict[str, Any]],
    base_id: str,
    queries: list[dict[str, Any]],
    *,
    seed: int = 20261213,
    n_resamples: int = 10000,
) -> dict[str, Any]:
    """Compare candidate evaluation dicts against a baseline using paired bootstrap CI."""
    from videntra.evaluation.multievent_evaluator import paired_source_group_bootstrap_ci
    from videntra.evaluation.provenance import evaluate_promotion_guardrails

    groups = [q["source_group_id"] for q in queries]
    base = evals[base_id]
    bv, bc, bs = base["per_video_hits"], base["per_chain_hits"], base["per_strict_hits"]
    seen_hashes = {base["prediction_sha256"]: base_id}
    out: dict[str, Any] = {}
    for cid, sc in evals.items():
        if cid == base_id:
            continue
        ci_fc = paired_source_group_bootstrap_ci(
            sc["per_chain_hits"], bc, groups, n_resamples=n_resamples, seed=seed
        )
        ci_st = paired_source_group_bootstrap_ci(
            sc["per_strict_hits"], bs, groups, n_resamples=n_resamples, seed=seed
        )
        ci_vh = paired_source_group_bootstrap_ci(
            sc["per_video_hits"], bv, groups, n_resamples=n_resamples, seed=seed
        )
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
