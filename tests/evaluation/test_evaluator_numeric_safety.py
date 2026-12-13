"""TDD tests for Phase 1.2 evaluator numeric safety and missing-evidence handling."""
from __future__ import annotations

import pytest

from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain


def _ev(idx: int, start: float | None = None, end: float | None = None) -> dict:
    s = 10.0 * idx if start is None else start
    e = s + 10.0 if end is None else end
    return {"clause_id": f"e{idx}", "start_sec": s, "end_sec": e}


def _eval(gt_events, pred_spans):
    q = {"query_id": "q0", "video_id": "v0", "events": gt_events}
    c = {"video_id": "v0", "event_spans": pred_spans}
    return evaluate_activitynet_full_chain([q], {"q0": [c]})


@pytest.mark.parametrize(
    "bad_span",
    [
        {"clause_id": "e0", "start_sec": "invalid", "end_sec": 10.0},
        {"clause_id": "e0", "start_sec": None, "end_sec": 10.0},
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": None},
        {"clause_id": "e0", "start_sec": float("nan"), "end_sec": 10.0},
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": float("inf")},
        {"clause_id": "e0", "start_sec": float("-inf"), "end_sec": 10.0},
        {"clause_id": "e0", "start_sec": 8.0, "end_sec": 2.0},
        {"clause_id": "e0", "start_sec": 5.0, "end_sec": 5.0},
    ],
)
def test_malformed_or_nonfinite_intervals_never_crash_and_count_as_miss(bad_span):
    gt = [_ev(0), _ev(1)]
    res = _eval(gt, [bad_span, _ev(1)])
    assert res["total_queries"] == 1
    assert res["full_chain_hit_at_1"] == 0.0
    assert res["diagnostics"]["invalid_interval_spans"] >= 1
    assert res["e2e_per_event_recall"] == pytest.approx(0.5)


def test_malformed_span_in_concurrent_pair_never_crashes_and_not_supported():
    gt = [_ev(0, 0.0, 10.0), _ev(1, 5.0, 15.0)]
    res = _eval(gt, [{"clause_id": "e0", "start_sec": "bad", "end_sec": 10.0}, _ev(1, 5.0, 15.0)])
    assert res["full_chain_hit_at_1"] == 0.0
    assert res["temporal_relations"]["concurrent_overlap_consistency"] == 0.0
    assert res["temporal_relations"]["total_concurrent_pairs"] == 1


def test_missing_status_with_overlapping_coords_cannot_support_concurrency():
    gt = [_ev(0, 0.0, 10.0), _ev(1, 5.0, 15.0)]
    res = _eval(gt, [_ev(0, 0.0, 10.0), dict(_ev(1, 5.0, 15.0), status="missing")])
    assert res["full_chain_hit_at_1"] == 0.0
    assert res["temporal_relations"]["concurrent_overlap_consistency"] == 0.0
    assert res["temporal_relations"]["total_concurrent_pairs"] == 1


def test_valid_predictions_unchanged_and_denominator_fixed():
    gt = [_ev(0, 0.0, 10.0), _ev(1, 12.0, 22.0)]
    q_ok = {"query_id": "q_ok", "video_id": "v0", "events": gt}
    q_bad = {"query_id": "q_bad", "video_id": "v0", "events": gt}
    preds = {
        "q_ok": [{"video_id": "v0", "event_spans": [_ev(0, 0.0, 10.0), _ev(1, 12.0, 22.0)]}],
        "q_bad": [{"video_id": "v0", "event_spans": [{"clause_id": "e0", "start_sec": "bad", "end_sec": 10.0}, _ev(1, 12.0, 22.0)]}],
    }
    res = evaluate_activitynet_full_chain([q_ok, q_bad], preds)
    assert res["total_queries"] == 2
    assert res["full_chain_hit_at_1"] == pytest.approx(0.5)
    assert res["per_event_tiou_05_rate"] == pytest.approx(0.75)
