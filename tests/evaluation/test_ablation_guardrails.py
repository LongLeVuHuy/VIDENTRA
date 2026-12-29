"""Tests for P0-06 (strict consistency), P0-07 (promotion guardrails), and P0-08 (provenance/fingerprints)."""
from __future__ import annotations

import json
from pathlib import Path

from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain
from videntra.evaluation.provenance import (
    aggregate_k_ge_4,
    atomic_write_json,
    can_resume_run,
    compute_run_fingerprint,
    evaluate_promotion_guardrails,
    hash_predictions,
    mark_run_completed,
)


def test_p0_07_promotion_guardrails_integer_hits_and_k_ge_4_aggregation() -> None:
    base_exact = {
        "3": {"queries": 86, "full_chain_hit_at_1": 42 / 86},
        "4": {"queries": 57, "full_chain_hit_at_1": 11 / 57},
        "5": {"queries": 23, "full_chain_hit_at_1": 5 / 23},
        ">=6": {"queries": 33, "full_chain_hit_at_1": 0 / 33},
    }
    cand_exact = {
        "3": {"queries": 86, "full_chain_hit_at_1": 40 / 86},
        "4": {"queries": 57, "full_chain_hit_at_1": 11 / 57},
        "5": {"queries": 23, "full_chain_hit_at_1": 5 / 23},
        ">=6": {"queries": 33, "full_chain_hit_at_1": 1 / 33},
    }
    agg_base = aggregate_k_ge_4(base_exact)
    agg_cand = aggregate_k_ge_4(cand_exact)
    assert agg_base["queries"] == 113 and agg_base["hits"] == 16
    assert agg_cand["queries"] == 113 and agg_cand["hits"] == 17

    # 57 vs 58 on 200 queries is exactly -0.005 (-1 hit): float subtraction gives -0.0050000000000000044!
    # Integer hit check MUST pass -1 hit and reject -2 hits.
    ok_border = evaluate_promotion_guardrails(
        n_total=200,
        cand_video_hits=183,
        base_video_hits=183,
        cand_chain_hits=57,
        base_chain_hits=58,
        cand_by_exact_len=cand_exact,
        base_by_exact_len=base_exact,
        peak_vram_allocated_mib=528.5,
        ci95_full_chain_low=-0.03,
    )
    assert ok_border["full_chain_guardrail_ok"] is True
    assert ok_border["k4_ge_4_queries"] == 113
    assert ok_border["k4_guardrail_ok"] is True

    fail_drop2 = evaluate_promotion_guardrails(
        n_total=200,
        cand_video_hits=183,
        base_video_hits=183,
        cand_chain_hits=56,
        base_chain_hits=58,
        cand_by_exact_len=cand_exact,
        base_by_exact_len=base_exact,
        peak_vram_allocated_mib=528.5,
        ci95_full_chain_low=-0.03,
    )
    assert fail_drop2["full_chain_guardrail_ok"] is False

    # Check K>=4 failure when K=5 or K>=6 drops severely while K=4 stays constant
    bad_k5_exact = {
        "3": {"queries": 86, "full_chain_hit_at_1": 42 / 86},
        "4": {"queries": 57, "full_chain_hit_at_1": 11 / 57},
        "5": {"queries": 23, "full_chain_hit_at_1": 0 / 23},
        ">=6": {"queries": 33, "full_chain_hit_at_1": 0 / 33},
    }
    fail_k4_agg = evaluate_promotion_guardrails(
        n_total=200,
        cand_video_hits=183,
        base_video_hits=183,
        cand_chain_hits=58,
        base_chain_hits=58,
        cand_by_exact_len=bad_k5_exact,
        base_by_exact_len=base_exact,
        peak_vram_allocated_mib=528.5,
        ci95_full_chain_low=0.0,
    )
    assert fail_k4_agg["k4_guardrail_ok"] is False


def test_p0_08_run_fingerprint_prevents_stale_resume_and_detects_duplicates(tmp_path: Path) -> None:
    f1 = tmp_path / "model.txt"
    f1.write_text("v1", encoding="utf-8")
    fp1 = compute_run_fingerprint({"seed": 20261213, "budget": 2}, {"model": f1})
    run_dir = tmp_path / "runA"
    run_dir.mkdir()
    (run_dir / "preds.json").write_text("{}", encoding="utf-8")
    (run_dir / "eval.json").write_text("{}", encoding="utf-8")
    # Missing fingerprint.json -> must NOT resume
    assert can_resume_run(run_dir, fp1["fingerprint_sha256"]) is False

    # Empty {} preds/eval without completion marker must NOT resume even with matching fingerprint
    (run_dir / "fingerprint.json").write_text(json.dumps(fp1), encoding="utf-8")
    assert can_resume_run(run_dir, fp1["fingerprint_sha256"]) is False

    valid_preds = {
        "q1": {"ranked_video_ids": ["v1"], "top_k_results": [{"video_id": "v1", "event_spans": [{"clause_id": "e0", "start_sec": 1.0, "end_sec": 4.0}]}]}
    }
    atomic_write_json(run_dir / "preds.json", {"preds": valid_preds, "gallery": ["v1"]})
    atomic_write_json(
        run_dir / "eval.json",
        {"metrics": {"full_chain_hit_at_1": 1.0}, "receipt": {"fingerprint_sha256": fp1["fingerprint_sha256"]}},
    )
    mark_run_completed(run_dir, fp1["fingerprint_sha256"], n_queries=1, preds_sha256=hash_predictions(valid_preds))
    assert can_resume_run(run_dir, fp1["fingerprint_sha256"]) is True

    # Modifying config or model invalidates resume
    f1.write_text("v2", encoding="utf-8")
    fp2 = compute_run_fingerprint({"seed": 20261213, "budget": 2}, {"model": f1})
    assert fp2["fingerprint_sha256"] != fp1["fingerprint_sha256"]
    assert can_resume_run(run_dir, fp2["fingerprint_sha256"]) is False

    # Duplicate predictions share canonical hash
    p_a = {"q1": {"ranked_video_ids": ["v1"], "top_k_results": [{"video_id": "v1", "event_spans": [{"clause_id": "e0", "start_sec": 1.0, "end_sec": 4.0}]}]}}
    p_b = {"q1": {"ranked_video_ids": ["v1"], "top_k_results": [{"video_id": "v1", "event_spans": [{"clause_id": "e0", "start_sec": 1.0, "end_sec": 4.00001}]}]}}
    assert hash_predictions(p_a) == hash_predictions(p_b)


def test_p0_06_official_strict_hits_sum_consistency() -> None:
    queries = [
        {"query_id": "q1", "video_id": "v1", "events": [{"clause_id": "e0", "start_sec": 0.0, "end_sec": 5.0}, {"clause_id": "e1", "start_sec": 6.0, "end_sec": 10.0}]},
        {"query_id": "q2", "video_id": "v2", "events": [{"clause_id": "e0", "start_sec": 10.0, "end_sec": 15.0, "relation_to_prev": "start"}, {"clause_id": "e1", "start_sec": 2.0, "end_sec": 6.0, "relation_to_prev": "after"}]},
    ]
    preds = {
        "q1": {"top_k_results": [{"video_id": "v1", "event_spans": [{"clause_id": "e0", "start_sec": 0.0, "end_sec": 5.0}, {"clause_id": "e1", "start_sec": 6.0, "end_sec": 10.0}]}]},
        "q2": {"top_k_results": [{"video_id": "v2", "event_spans": [{"clause_id": "e0", "start_sec": 10.0, "end_sec": 15.0}, {"clause_id": "e1", "start_sec": 2.0, "end_sec": 6.0}]}]},
    }
    res = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids={"v1", "v2"})
    assert sum(res["per_query_strict_hits"]) == res["full_chain_hit_at_1_strict_order_count"] == 2
