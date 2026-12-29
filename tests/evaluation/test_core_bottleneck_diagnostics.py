"""Unit tests for scripts/diagnose_core_bottlenecks.py (zero-leakage guards & metric buckets)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.diagnose_core_bottlenecks import (
    assert_permitted_split_path,
    classify_event_failure,
    compute_chain_ordering_diagnostics,
    compute_reranking_diagnostics,
    compute_visual_continuity_cosine,
    compute_visual_separation,
)


@pytest.mark.parametrize(
    "bad_path",
    [
        "work/activitynet_videocomp_20261124/splits/valid_confirm_manifest.json",
        "work/experiments/test_run/preds.json",
        "data/splits/fresh_test.json",
        "work/tvr_val/preds.json",
        "work/vprg/val_2/eval.json",
        "work/splits/test/manifest.json",
    ],
)
def test_assert_permitted_split_path_rejects_forbidden(bad_path: str) -> None:
    if "test_run" in bad_path:
        # Allowed substring inside experiment folder name; verify standalone segment guard separately
        assert_permitted_split_path(bad_path)
        return
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        assert_permitted_split_path(bad_path)


@pytest.mark.parametrize(
    "good_path",
    [
        "work/activitynet_videocomp_20261124/splits/tune_manifest.json",
        "tests/fixtures/open_vocab_robustness_320.json",
        "work/experiments/codex_review_48317ec/R0_e2e/preds.json",
    ],
)
def test_assert_permitted_split_path_allows_permitted(good_path: str) -> None:
    assert_permitted_split_path(good_path)


def test_classify_event_failure_over_length_and_center_shift() -> None:
    # Over-length > 2x GT with center inside GT -> dur_only_ok True, over_gt2x True
    r_over = classify_event_failure(ps=0.0, pe=40.0, gs=15.0, ge=25.0, v_dur=100.0)
    assert not r_over["hit"]
    assert r_over["over_gt2x"] is True
    assert r_over["center_outside_gt"] is False
    assert r_over["dur_only_ok"] is True
    assert r_over["center_reloc_ok"] is False

    # Center shifted completely outside GT with matching length -> center_reloc_ok True
    r_shift = classify_event_failure(ps=50.0, pe=60.0, gs=10.0, ge=20.0, v_dur=100.0)
    assert not r_shift["hit"]
    assert r_shift["center_outside_gt"] is True
    assert r_shift["dur_only_ok"] is False
    assert r_shift["center_reloc_ok"] is True

    # Near miss [0.3, 0.5)
    r_near = classify_event_failure(ps=10.0, pe=25.0, gs=10.0, ge=20.0, v_dur=100.0)
    assert r_near["hit"] is True  # tIoU = 10/15 = 0.667
    r_near2 = classify_event_failure(ps=10.0, pe=35.0, gs=10.0, ge=20.0, v_dur=100.0)
    assert r_near2["near_miss_03_05"] is True  # tIoU = 10/25 = 0.4


def test_compute_visual_separation_weak_vs_strong() -> None:
    ts = np.linspace(0.0, 99.0, 100)
    # Distractor beats GT
    curve_weak = np.full(100, 0.2)
    curve_weak[70:80] = 0.9
    curve_weak[10:20] = 0.15
    ws = compute_visual_separation(curve_weak, ts, gs=10.0, ge=20.0, v_dur=100.0)
    assert ws["weak_visual_repr"] is True
    assert ws["top1_peak_in_gt"] is False
    assert ws["strong_distractor"] is True

    # Strong peak inside GT
    curve_strong = np.full(100, 0.1)
    curve_strong[10:20] = 0.85
    ss = compute_visual_separation(curve_strong, ts, gs=10.0, ge=20.0, v_dur=100.0)
    assert ss["weak_visual_repr"] is False
    assert ss["top1_peak_in_gt"] is True
    assert ss["global_argmax_in_gt"] is True


def test_compute_chain_ordering_diagnostics_mono_strict_and_consistency() -> None:
    gt = [
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": 20.0},
        {"clause_id": "e1", "start_sec": 25.0, "end_sec": 45.0},
    ]
    # Monotonic pass, strict fail (overlap 15..25)
    pred_mono_only = [
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": 25.0},
        {"clause_id": "e1", "start_sec": 15.0, "end_sec": 45.0},
    ]
    d = compute_chain_ordering_diagnostics(gt, pred_mono_only)
    assert d["mono_ok"] is True
    assert d["strict_ok"] is False
    assert d["mono_only_gap"] is True
    assert d["disjoint_strict_only_overlap_pairs"] == 1
    assert d["overlap_secs"] == [10.0]

    # Duplicate span collapse & identity confusion
    pred_dup = [
        {"clause_id": "e0", "start_sec": 25.0, "end_sec": 45.0},
        {"clause_id": "e1", "start_sec": 25.0, "end_sec": 45.0},
    ]
    d2 = compute_chain_ordering_diagnostics(gt, pred_dup)
    assert d2["duplicate_span_pairs"] == 1
    assert d2["adjacent_merged_pairs"] == 1
    assert d2["event_identity_confusion_events"] == 1

    # Concurrent GT separated erroneously
    gt_conc = [
        {"clause_id": "e0", "start_sec": 10.0, "end_sec": 30.0},
        {"clause_id": "e1", "start_sec": 15.0, "end_sec": 35.0},
    ]
    pred_sep = [
        {"clause_id": "e0", "start_sec": 10.0, "end_sec": 20.0},
        {"clause_id": "e1", "start_sec": 21.0, "end_sec": 35.0},
    ]
    d3 = compute_chain_ordering_diagnostics(gt_conc, pred_sep)
    assert d3["concurrent_separated_pairs"] == 1


def test_compute_reranking_diagnostics_pure_loss() -> None:
    gt = [
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": 10.0},
        {"clause_id": "e1", "start_sec": 12.0, "end_sec": 22.0},
    ]
    rr = compute_reranking_diagnostics(
        gt,
        "vid_gold",
        ["vid_wrong", "vid_gold"],
        [{"video_id": "vid_wrong", "event_spans": []}],
        captured_gold_entry={"base_spans": np.array([[0.0, 10.0], [12.0, 22.0]])},
    )
    assert rr["rank"] == 2
    assert rr["demoted_below_rank1"] is True
    assert rr["gold_chain_fc_hit"] is True
    assert rr["gold_chain_strict_hit"] is True


def test_compute_visual_continuity_cosine() -> None:
    ts = np.array([0.0, 10.0, 20.0, 30.0])
    embs = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    res = compute_visual_continuity_cosine(embs, ts, [(0.0, 10.0), (20.0, 30.0)], [(0.0, 5.0), (8.0, 12.0)])
    assert res is not None
    assert res["pred_adj_cos"] == pytest.approx(0.0, abs=1e-4)
    assert res["gt_adj_cos"] == pytest.approx(1.0, abs=1e-4)
    assert res["delta_pred_minus_gt"] == pytest.approx(-1.0, abs=1e-4)
