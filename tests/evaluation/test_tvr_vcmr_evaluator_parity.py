"""TDD parity & boundary regression tests for TVR VCMR evaluator (`tvr_vcmr_evaluator.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pytest

from videntra.evaluation.tvr_vcmr_evaluator import (
    evaluate_tvr_svmr,
    evaluate_tvr_vcmr,
    load_tvr_predictions_by_desc_id,
    per_video_temporal_nms,
    serialize_tvr_predictions,
    upstream_eval_available,
)


def _assert_per_query_matches_metrics(res: dict) -> None:
    n_q = res["total_queries"]
    for key, hits in res["per_query_hits"].items():
        assert len(hits) == n_q
        assert all(h in (0, 1) for h in hits)
        expected = round((float(np.mean(hits)) * 100.0), 2)
        assert res["metrics"][key] == expected, f"{key}: hits mean {expected} != metrics {res['metrics'][key]}"


def test_exact_review_float32_boundary_fixture() -> None:
    """Reproduces docs/audit/antigravity_review_20261221.md item 3: 0.6/1.6 vs 0.6/1.3."""
    gt = [
        {"desc_id": i, "vid_name": "demo", "ts": [0.6, 1.6], "type": t, "desc": "text"}
        for i, t in enumerate(["v", "t", "vt"])
    ]
    pred = {i: [("demo", 0.6, 1.3, 1.0)] for i in range(3)}

    assert upstream_eval_available() is True
    r_up = evaluate_tvr_vcmr(gt, pred, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, pred, use_upstream_if_available=False)

    assert r_up["used_upstream"] is True
    assert r_up["metrics"]["0.7-r1"] == 0.0
    assert r_up["per_query_hits"]["0.7-r1"] == [0, 0, 0]
    assert r_int["used_upstream"] is False
    assert r_int["metrics"] == r_up["metrics"]
    assert r_int["metrics_by_type"] == r_up["metrics_by_type"]
    assert r_int["per_query_hits"] == r_up["per_query_hits"]
    _assert_per_query_matches_metrics(r_up)
    _assert_per_query_matches_metrics(r_int)


def test_bidirectional_float32_vs_float64_flips_match_upstream() -> None:
    """Real TVR Dev boundary spans where float32 flips BOTH 1->0 and 0->1 vs float64."""
    gt = [
        {"desc_id": 52367, "vid_name": "house", "ts": [63.44, 66.8], "type": "v", "desc": "q1"},
        {"desc_id": 15461, "vid_name": "castle", "ts": [21.61, 24.76], "type": "t", "desc": "q2"},
        {"desc_id": 19940, "vid_name": "bbt", "ts": [36.5, 39.17], "type": "vt", "desc": "q3"},
        {"desc_id": 31054, "vid_name": "friends", "ts": [53.25, 58.1], "type": "v", "desc": "q4"},
    ]
    preds = {
        52367: [("house", 63.797, 66.149, 1.0)],  # f64=0.7000000000 (True), f32=0.69999945 (False)
        15461: [("castle", 20.69, 25.19, 1.0)],   # f64=0.7000000000 (True), f32=0.69999993 (False)
        19940: [("bbt", 36.877, 38.746, 1.0)],    # f64=0.6999999999999995 (False), f32=0.70000029 (True)
        31054: [("friends", 54.221, 57.616, 1.0)],  # f64=0.70000000 (True), f32=0.70000029 (True)
    }

    r_up = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=False)

    assert r_up["used_upstream"] is True
    assert r_up["per_query_hits"]["0.7-r1"] == [0, 0, 1, 1]
    assert r_up["metrics"]["0.7-r1"] == 50.0
    assert r_int["metrics"] == r_up["metrics"]
    assert r_int["metrics_by_type"] == r_up["metrics_by_type"]
    assert r_int["per_query_hits"] == r_up["per_query_hits"]
    _assert_per_query_matches_metrics(r_up)


def test_exact_inclusive_threshold_comparison() -> None:
    """Upstream uses inclusive `iou >= iou_thd` with Python float threshold (NumPy 2.x PEP 50 weak scalar)."""
    gt = [
        {"desc_id": 1, "vid_name": "v0", "ts": [0.0, 10.0], "type": "v", "desc": "half"},
        {"desc_id": 2, "vid_name": "v1", "ts": [0.0, 10.0], "type": "t", "desc": "exact_below"},
        {"desc_id": 3, "vid_name": "v2", "ts": [0.0, 10.0], "type": "vt", "desc": "exact_07_f32"},
        {"desc_id": 4, "vid_name": "v3", "ts": [0.0, 10.0], "type": "v", "desc": "below_07_f32"},
    ]
    preds = {
        1: [("v0", 0.0, 5.0, 1.0)],      # IoU == 0.5 exact in float32 -> True
        2: [("v1", 0.0, 4.9999, 1.0)],   # IoU < 0.5 -> False
        3: [("v2", 0.0, 7.0, 1.0)],      # float32(7)/float32(10) == float32(0.7) -> True under `>= 0.7` in NumPy 2.x
        4: [("v3", 0.0, 6.9999, 1.0)],   # IoU < float32(0.7) -> False
    }

    r_up = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=False)

    assert r_up["per_query_hits"]["0.5-r1"] == [1, 0, 1, 1]
    assert r_up["per_query_hits"]["0.7-r1"] == [0, 0, 1, 0]
    assert r_int["per_query_hits"] == r_up["per_query_hits"]
    assert r_int["metrics"] == r_up["metrics"]
    _assert_per_query_matches_metrics(r_up)


def test_multi_gt_didemo_style_parity() -> None:
    """Multi-span GT (len(ts) >= 4, least_n_overlap = 2) matches upstream TVRetrieval."""
    gt = [
        {
            "desc_id": 1,
            "vid_name": "v0",
            "ts": [[0.0, 10.0], [1.0, 10.0], [20.0, 30.0], [40.0, 50.0]],
            "type": "v",
            "desc": "two overlaps",
        },
        {
            "desc_id": 2,
            "vid_name": "v1",
            "ts": [[0.0, 10.0], [20.0, 30.0], [40.0, 50.0], [60.0, 70.0]],
            "type": "t",
            "desc": "one overlap only",
        },
        {
            "desc_id": 3,
            "vid_name": "v2",
            "ts": [[0.0, 10.0], [0.0, 10.0], [20.0, 30.0], [40.0, 50.0]],
            "type": "vt",
            "desc": "exact dup gt",
        },
    ]
    preds = {
        1: [("v0", 0.0, 10.0, 1.0)],   # overlaps 2 of 4 at IoU >= 0.7 -> hit
        2: [("v1", 0.0, 10.0, 1.0)],   # overlaps only 1 of 4 -> miss
        3: [("v2", 0.0, 10.0, 1.0)],   # overlaps 2 of 4 -> hit
    }
    r_up = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=False)
    assert r_up["per_query_hits"]["0.7-r1"] == [1, 0, 1]
    assert r_int["per_query_hits"] == r_up["per_query_hits"]
    assert r_int["metrics"] == r_up["metrics"]
    assert r_int["metrics_by_type"] == r_up["metrics_by_type"]


def test_empty_query_type_groups_no_nan_and_no_warnings() -> None:
    """Only `v` queries present (`t` and `vt` empty): zero warnings, zero NaNs, upstream parity."""
    gt = [
        {"desc_id": 1, "vid_name": "v0", "ts": [1.0, 5.0], "type": "v", "desc": "only v"},
        {"desc_id": 2, "vid_name": "v1", "ts": [2.0, 6.0], "type": "v", "desc": "only v 2"},
    ]
    preds = {
        1: [("v0", 1.0, 5.0, 0.9)],
        2: [("v9", 0.0, 1.0, 0.8)],
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_up = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
        r_int = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=False)

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert r_up["used_upstream"] is True
    assert r_up["metrics"] == r_int["metrics"]
    assert r_up["metrics_by_type"] == r_int["metrics_by_type"]
    for k, val in r_up["metrics_by_type"].items():
        if k == "desc_type_ratio":
            continue
        assert isinstance(val, float)
        assert not np.isnan(val)
    assert r_up["metrics_by_type"]["v-0.5-r1"] == 50.0
    assert r_up["metrics_by_type"]["t-0.5-r1"] == 0.0
    assert r_up["metrics_by_type"]["vt-0.5-r1"] == 0.0
    assert r_up["metrics_by_type"]["desc_type_ratio"] == "v 100.0 t 0.0 vt 0.0"

    # Mixed / missing type key disables desc_type breakdown cleanly
    gt_no_type = [
        {"desc_id": 1, "vid_name": "v0", "ts": [1.0, 5.0], "desc": "no type"},
        {"desc_id": 2, "vid_name": "v1", "ts": [2.0, 6.0], "type": "v", "desc": "has type"},
    ]
    r_nt_up = evaluate_tvr_vcmr(gt_no_type, preds, use_upstream_if_available=True)
    r_nt_int = evaluate_tvr_vcmr(gt_no_type, preds, use_upstream_if_available=False)
    assert r_nt_up["metrics_by_type"] == {}
    assert r_nt_int["metrics_by_type"] == {}
    assert r_nt_up["metrics"] == r_nt_int["metrics"]


def test_missing_queries_and_empty_prediction_lists() -> None:
    """Missing desc_ids count as 0 hits in denominator; empty lists don't crash or false-hit at IoU=0.0."""
    gt = [
        {"desc_id": 1, "vid_name": "v0", "ts": [0.0, 10.0], "type": "v", "desc": "hit"},
        {"desc_id": 2, "vid_name": "v1", "ts": [0.0, 10.0], "type": "t", "desc": "empty"},
        {"desc_id": 3, "vid_name": "v2", "ts": [0.0, 10.0], "type": "vt", "desc": "missing"},
    ]
    preds_missing = {
        1: [("v0", 0.0, 10.0, 1.0)],
        2: [],
    }
    r_miss = evaluate_tvr_vcmr(gt, preds_missing, use_upstream_if_available=True)
    assert r_miss["used_upstream"] is False
    assert r_miss["missing_queries"] == 1
    assert r_miss["per_query_hits"]["0.5-r1"] == [1, 0, 0]
    assert r_miss["metrics"]["0.5-r1"] == round((1.0 / 3.0) * 100.0, 2)
    _assert_per_query_matches_metrics(r_miss)

    # All present, one empty list -> upstream safe & matches internal
    preds_empty = {
        1: [("v0", 0.0, 10.0, 1.0)],
        2: [],
        3: [("v9", 0.0, 5.0, 0.5)],
    }
    r_up = evaluate_tvr_vcmr(gt, preds_empty, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, preds_empty, use_upstream_if_available=False)
    assert r_up["used_upstream"] is True
    assert r_up["missing_queries"] == 0
    assert r_up["metrics"] == r_int["metrics"]
    assert r_up["per_query_hits"] == r_int["per_query_hits"]

    # Even with iou_thd == 0.0, empty prediction list must NOT false-hit via dummy row
    r_zero = evaluate_tvr_vcmr(gt, preds_empty, iou_thds=(0.0, 0.5), use_upstream_if_available=True)
    assert r_zero["per_query_hits"]["0.0-r1"][1] == 0
    assert r_zero["per_query_hits"]["0.0-r100"][1] == 0


def test_tie_handling_and_input_order_preservation() -> None:
    """NMS breaks ties deterministically; evaluator respects caller rank order (ignores score)."""
    tied_a = [
        ("vid_b", 0.0, 10.0, 0.5),
        ("vid_a", 2.0, 8.0, 0.5),
        ("vid_a", 1.0, 9.0, 0.5),
        ("vid_a", 1.0, 10.0, 0.5),
    ]
    tied_b = list(reversed(tied_a))
    kept_a = per_video_temporal_nms(tied_a, nms_thresh=0.7, max_after_nms=10)
    kept_b = per_video_temporal_nms(tied_b, nms_thresh=0.7, max_after_nms=10)
    assert kept_a == kept_b
    # Deterministic order: ("vid_a", 1.0, 9.0) beats ("vid_a", 1.0, 10.0) and ("vid_a", 2.0, 8.0) via start/end asc
    assert kept_a[0] == ("vid_a", 1.0, 9.0, 0.5)
    assert kept_a[1] == ("vid_b", 0.0, 10.0, 0.5)
    assert len(kept_a) == 2

    # Evaluator does NOT re-sort by score (matches upstream TVRetrieval docstring: score entry ignored)
    gt = [
        {"desc_id": 1, "vid_name": "v0", "ts": [0.0, 5.0], "type": "v", "desc": "q1"},
        {"desc_id": 2, "vid_name": "v1", "ts": [0.0, 5.0], "type": "t", "desc": "q2"},
        {"desc_id": 3, "vid_name": "v2", "ts": [0.0, 5.0], "type": "vt", "desc": "q3"},
    ]
    preds = {
        1: [("wrong", 0.0, 5.0, 0.1), ("v0", 0.0, 5.0, 9.9)],  # rank 2 despite higher score
        2: [("v1", 0.0, 5.0, 0.1), ("wrong", 0.0, 5.0, 9.9)],  # rank 1 despite lower score
        3: [("v2", 0.0, 5.0, 1.0)],
    }
    r_up = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=False)
    assert r_up["per_query_hits"]["0.5-r1"] == [0, 1, 1]
    assert r_up["per_query_hits"]["0.5-r5"] == [1, 1, 1]
    assert r_up["metrics"] == r_int["metrics"]
    assert r_up["per_query_hits"] == r_int["per_query_hits"]


def test_nms_boundaries_and_topk_truncation() -> None:
    """NMS keeps IoU == 0.7 (suppresses strict > 0.7), respects caps, and evaluator truncates to max_pred_per_query."""
    # Exact IoU == 0.7 (0..7 vs 0..10) -> MUST be kept (not strictly > 0.7)
    raw = [
        ("v0", 0.0, 10.0, 1.0),
        ("v0", 0.0, 7.0, 0.9),     # IoU in f32 == 0.699999988 <= 0.7 -> kept
        ("v0", 0.0, 7.1, 0.85),    # IoU == 0.71 > 0.7 -> suppressed
        ("v0", 20.0, 30.0, 0.8),   # distinct moment in same video -> kept
        ("v0", 40.0, 50.0, 0.75),  # distinct moment -> truncated by max_per_video=3
    ]
    kept = per_video_temporal_nms(raw, nms_thresh=0.7, max_before_nms=5, max_per_video=3, max_after_nms=2)
    assert len(kept) == 2
    assert kept == [("v0", 0.0, 10.0, 1.0), ("v0", 0.0, 7.0, 0.9)]

    # max_pred_per_query=5 truncates before evaluating recall_topks=(1, 5, 10, 100)
    gt = [
        {"desc_id": 1, "vid_name": "v0", "ts": [0.0, 5.0], "type": "v", "desc": "r5"},
        {"desc_id": 2, "vid_name": "v1", "ts": [0.0, 5.0], "type": "t", "desc": "r6"},
        {"desc_id": 3, "vid_name": "v2", "ts": [0.0, 5.0], "type": "vt", "desc": "r100"},
    ]
    preds = {
        1: [("x", 0.0, 1.0, 1.0)] * 4 + [("v0", 0.0, 5.0, 0.5)],
        2: [("x", 0.0, 1.0, 1.0)] * 5 + [("v1", 0.0, 5.0, 0.5)],
        3: [("x", 0.0, 1.0, 1.0)] * 99 + [("v2", 0.0, 5.0, 0.5)],
    }
    r_up = evaluate_tvr_vcmr(gt, preds, max_pred_per_query=5, use_upstream_if_available=True)
    r_int = evaluate_tvr_vcmr(gt, preds, max_pred_per_query=5, use_upstream_if_available=False)
    assert r_up["per_query_hits"]["0.5-r5"] == [1, 0, 0]
    assert r_up["per_query_hits"]["0.5-r10"] == [1, 0, 0]
    assert r_up["per_query_hits"]["0.5-r100"] == [1, 0, 0]
    assert r_up["metrics"] == r_int["metrics"]
    assert r_up["per_query_hits"] == r_int["per_query_hits"]


def test_save_and_replay_round_trip_invariance(tmp_path: Path) -> None:
    """Serialize -> JSON write -> read -> replay yields exact metrics, metrics_by_type, and per_query_hits."""
    gt = [
        {"desc_id": 52367, "vid_name": "house", "ts": [63.44, 66.8], "type": "v", "desc": "q1"},
        {"desc_id": 15461, "vid_name": "castle", "ts": [21.61, 24.76], "type": "t", "desc": "q2"},
        {"desc_id": 19940, "vid_name": "bbt", "ts": [36.5, 39.17], "type": "vt", "desc": "q3"},
        {"desc_id": 77777, "vid_name": "house", "ts": [63.44, 66.8], "type": "v", "desc": "sub_ms"},
    ]
    video2idx = {"house": 0, "castle": 1, "bbt": 2}
    # Include sub-millisecond coordinate that naive round(..., 3) WOULD flip!
    # Unrounded (63.7966, 66.1486) vs [63.44, 66.8]: iou32 = 0.7000000 (True in f32 if >=0.7)
    # vs rounded (63.797, 66.149): iou32 = 0.69999945 (False!)
    preds = {
        52367: [("house", 63.797, 66.149, -5.797554321)],
        15461: [("castle", 20.69, 25.19, -11.559981234)],
        19940: [("bbt", 36.877, 38.746, -13.634429876)],
        77777: [("house", 63.7966, 66.149, -1.23456789)],
    }

    r_mem = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
    doc = serialize_tvr_predictions(gt, preds, video2idx, max_pred_per_query=100)
    out_file = tmp_path / "preds_top100.json"
    out_file.write_text(json.dumps(doc), encoding="utf-8")

    loaded_doc = json.loads(out_file.read_text(encoding="utf-8"))
    preds_replay = load_tvr_predictions_by_desc_id(loaded_doc)
    r_replay = evaluate_tvr_vcmr(gt, preds_replay, use_upstream_if_available=True)
    r_replay_int = evaluate_tvr_vcmr(gt, preds_replay, use_upstream_if_available=False)

    assert r_replay["metrics"] == r_mem["metrics"]
    assert r_replay["metrics_by_type"] == r_mem["metrics_by_type"]
    assert r_replay["per_query_hits"] == r_mem["per_query_hits"]
    assert r_replay_int["metrics"] == r_mem["metrics"]
    assert r_replay_int["per_query_hits"] == r_mem["per_query_hits"]

    # Prove naive 3-decimal rounding alters query 77777!
    preds_rounded3 = {
        did: [(v, round(st, 3), round(ed, 3), round(sc, 5)) for v, st, ed, sc in plist]
        for did, plist in preds.items()
    }
    r_rounded3 = evaluate_tvr_vcmr(gt, preds_rounded3, use_upstream_if_available=True)
    assert r_rounded3["per_query_hits"]["0.7-r1"][3] != r_mem["per_query_hits"]["0.7-r1"][3]


def test_evaluate_tvr_svmr_parity_and_boundaries() -> None:
    """SVMR helper matches pinned upstream TVRetrieval SVMR rules (filters to GT video before [:k])."""
    gt = [
        {"desc_id": 1, "vid_name": "v0", "ts": [0.6, 1.6], "type": "v", "desc": "f32_miss"},
        {"desc_id": 2, "vid_name": "v1", "ts": [36.5, 39.17], "type": "t", "desc": "f32_hit"},
        {"desc_id": 3, "vid_name": "v2", "ts": [0.0, 10.0], "type": "vt", "desc": "skip_wrong_vid"},
        {"desc_id": 4, "vid_name": "v3", "ts": [0.0, 10.0], "type": "v", "desc": "empty_preds"},
    ]
    video2idx = {"v0": 0, "v1": 1, "v2": 2, "v3": 3, "other": 4}
    submission = {
        "video2idx": video2idx,
        "SVMR": [
            # q1: f64=0.7 (True), f32=0.69999993 (False) -> MUST miss @0.7
            {"desc_id": 1, "desc": "f32_miss", "predictions": [[0, 0.6, 1.3, 1.0]]},
            # q2: f64=0.6999999999999995 (False), f32=0.70000029 (True) -> MUST hit @0.7
            {"desc_id": 2, "desc": "f32_hit", "predictions": [[1, 36.877, 38.746, 1.0]]},
            # q3: 2 wrong-video spans precede GT video span -> SVMR filters to GT video so GT span counts as R@1!
            {
                "desc_id": 3,
                "desc": "skip_wrong_vid",
                "predictions": [
                    [4, 0.0, 10.0, 9.0],
                    [4, 0.0, 10.0, 8.0],
                    [2, 0.0, 10.0, 7.0],
                ],
            },
            # q4: empty prediction list -> 0 hit, no crash
            {"desc_id": 4, "desc": "empty_preds", "predictions": []},
        ],
    }

    r_up = evaluate_tvr_svmr(submission, gt, iou_thds=(0.5, 0.7), use_upstream_if_available=True)
    r_int = evaluate_tvr_svmr(submission, gt, iou_thds=(0.5, 0.7), use_upstream_if_available=False)

    assert set(r_up.keys()) == {"SVMR", "SVMR_by_type"}
    assert r_up == r_int
    assert r_up["SVMR"]["0.5-r1"] == 75.0
    assert r_up["SVMR"]["0.7-r1"] == 50.0
    assert r_up["SVMR_by_type"]["v-0.7-r1"] == 0.0
    assert r_up["SVMR_by_type"]["t-0.7-r1"] == 100.0
    assert r_up["SVMR_by_type"]["vt-0.7-r1"] == 100.0
    assert all(isinstance(v, float) for v in r_up["SVMR"].values())

    # Empty type groups -> zero warnings, zero NaNs
    gt_only_v = [dict(gt[0], desc_id=10, type="v"), dict(gt[2], desc_id=11, type="v")]
    sub_only_v = {
        "video2idx": video2idx,
        "SVMR": [
            {"desc_id": 10, "desc": "a", "predictions": [[0, 0.6, 1.3, 1.0]]},
            {"desc_id": 11, "desc": "b", "predictions": [[2, 0.0, 10.0, 1.0]]},
        ],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rv_up = evaluate_tvr_svmr(sub_only_v, gt_only_v, use_upstream_if_available=True)
        rv_int = evaluate_tvr_svmr(sub_only_v, gt_only_v, use_upstream_if_available=False)
    assert len(caught) == 0
    assert rv_up == rv_int
    assert rv_up["SVMR_by_type"]["t-0.5-r1"] == 0.0
    assert rv_up["SVMR_by_type"]["vt-0.5-r1"] == 0.0
