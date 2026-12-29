"""TDD regression tests for strict GT isolation in TVR VCMR post-processing."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from videntra.benchmarks.tvr.postprocess_vcmr import (
    compute_calibrated_span_scores,
    rerank_from_raw_cache,
)
from videntra.evaluation.tvr_vcmr_evaluator import evaluate_tvr_vcmr


def _make_entry(
    m_idx: int,
    vid_idx: int,
    st: float,
    ed: float,
    log_p_sn: float,
    log_iou: float,
    vr_score: float,
    vm_score: float,
) -> list[int | float]:
    return [m_idx, vid_idx, st, ed, log_p_sn, log_iou, vr_score, vm_score]


def test_rerank_from_raw_cache_signature_forbids_ground_truth_params() -> None:
    sig = inspect.signature(rerank_from_raw_cache)
    param_names = list(sig.parameters.keys())
    forbidden_tokens = ("ground_truth", "gt", "label", "timestamp", "eval", "target", "gold")
    for name in param_names:
        low = name.lower()
        assert low != "ts", f"Forbidden timestamp parameter in rerank_from_raw_cache: {name}"
        for tok in forbidden_tokens:
            assert tok not in low, f"Forbidden GT/eval parameter `{name}` (matched `{tok}`)"


def test_postprocess_module_has_no_evaluation_imports() -> None:
    mod_path = Path(__file__).resolve().parents[2] / "src/videntra/benchmarks/tvr/postprocess_vcmr.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert "evaluation" not in name
            assert "evaluate_tvr_vcmr" not in name
            assert "lab." not in name


def test_rerank_accepts_anonymous_query_ids_without_gt() -> None:
    idx2vid = {0: "vid_a", 1: "vid_b"}
    raw_cache = {
        "anon_q_a": [
            _make_entry(0, 0, 1.0, 4.0, -0.5, -0.1, 2.0, 0.8),
            _make_entry(1, 1, 5.0, 9.0, -0.2, -0.2, 3.0, 0.4),
        ],
        101: [
            _make_entry(0, 1, 2.0, 6.0, -0.4, -0.3, 1.5, 0.5),
        ],
    }

    preds = rerank_from_raw_cache(
        raw_cache,
        ["anon_q_a", 101],
        idx2vid,
        k_cand=50,
        alpha_vr=1.0,
        gamma_vm=0.35,
        beta_iou=0.5,
        tau_vr=1.0,
        tau_vm=1.0,
    )

    assert isinstance(preds, dict)
    assert set(preds.keys()) == {"anon_q_a", 101}
    expected_scores = compute_calibrated_span_scores(
        np.array([-0.5, -0.2]),
        np.array([-0.1, -0.2]),
        np.array([2.0, 3.0]),
        np.array([0.8, 0.4]),
        alpha_vr=1.0,
        gamma_vm=0.35,
        beta_iou=0.5,
        tau_vr=1.0,
        tau_vm=1.0,
    )
    assert preds["anon_q_a"][0][0] == "vid_b"
    assert preds["anon_q_a"][0][3] == pytest.approx(float(expected_scores[1]))
    assert preds["anon_q_a"][1][0] == "vid_a"
    assert preds["anon_q_a"][1][3] == pytest.approx(float(expected_scores[0]))
    assert len(preds[101]) == 1
    assert preds[101][0][0] == "vid_b"


def test_rerank_supports_str_and_int_cache_key_interop() -> None:
    idx2vid = {0: "vid_a"}
    raw_cache_str = {"7": [_make_entry(0, 0, 0.0, 3.0, -0.1, -0.1, 1.0, 0.2)]}
    raw_cache_int = {7: [_make_entry(0, 0, 0.0, 3.0, -0.1, -0.1, 1.0, 0.2)]}

    p_from_str = rerank_from_raw_cache(raw_cache_str, [7], idx2vid)
    p_from_int = rerank_from_raw_cache(raw_cache_int, ["7"], idx2vid)

    assert 7 in p_from_str
    assert "7" in p_from_int
    assert p_from_str[7] == p_from_int["7"]


@pytest.mark.parametrize(
    "bad_query_ids",
    [
        [{"desc_id": 1, "vid_name": "vid_a", "ts": [0.0, 1.0]}],
        [True],
        [False],
        [1.5],
        [None],
    ],
)
def test_rerank_rejects_non_anonymous_or_row_dict_query_ids(bad_query_ids) -> None:
    with pytest.raises(TypeError):
        rerank_from_raw_cache({}, bad_query_ids, {})


def test_label_shuffling_invariance() -> None:
    idx2vid = {0: "v0", 1: "v1", 2: "v2"}
    raw_cache = {
        1: [
            _make_entry(0, 0, 1.0, 4.0, -0.1, -0.1, 3.0, 1.0),
            _make_entry(1, 1, 2.0, 5.0, -0.9, -0.5, 1.0, 0.0),
        ],
        2: [
            _make_entry(0, 1, 5.0, 9.0, -0.2, -0.1, 2.5, 0.8),
            _make_entry(1, 2, 1.0, 3.0, -0.8, -0.6, 0.5, -0.2),
        ],
        3: [
            _make_entry(0, 2, 10.0, 14.0, -0.15, -0.2, 2.8, 0.9),
            _make_entry(1, 0, 0.0, 2.0, -1.1, -0.7, 0.2, -0.5),
        ],
    }

    gt_orig = [
        {"desc_id": 1, "vid_name": "v0", "ts": [1.0, 4.0], "type": "v", "desc": "q1"},
        {"desc_id": 2, "vid_name": "v1", "ts": [5.0, 9.0], "type": "t", "desc": "q2"},
        {"desc_id": 3, "vid_name": "v2", "ts": [10.0, 14.0], "type": "vt", "desc": "q3"},
    ]
    # Deranged / shuffled labels across the exact same anonymous desc_ids.
    gt_shuffled = [
        {"desc_id": 1, "vid_name": "v2", "ts": [10.0, 14.0], "type": "vt", "desc": "q3"},
        {"desc_id": 2, "vid_name": "v0", "ts": [1.0, 4.0], "type": "v", "desc": "q1"},
        {"desc_id": 3, "vid_name": "v1", "ts": [5.0, 9.0], "type": "t", "desc": "q2"},
    ]

    def _run_offline_pipeline(gt_rows):
        anon_ids = [r["desc_id"] for r in gt_rows]
        preds = rerank_from_raw_cache(raw_cache, anon_ids, idx2vid, lam_rrf=0.2)
        eval_res = evaluate_tvr_vcmr(gt_rows, preds, use_upstream_if_available=True)
        return preds, eval_res

    preds_orig, eval_orig = _run_offline_pipeline(gt_orig)
    preds_shuf, eval_shuf = _run_offline_pipeline(gt_shuffled)
    preds_reordered = rerank_from_raw_cache(raw_cache, [3, 1, 2], idx2vid, lam_rrf=0.2)

    # Runtime predictions must be exact-equal and byte-identical after sorting by key.
    assert preds_orig == preds_shuf == preds_reordered
    assert json.dumps(preds_orig, sort_keys=True) == json.dumps(preds_shuf, sort_keys=True)
    assert json.dumps(preds_orig, sort_keys=True) == json.dumps(preds_reordered, sort_keys=True)

    # Offline evaluation scores MUST reflect the shuffled labels.
    assert eval_orig["metrics"]["0.7-r1"] == pytest.approx(100.0)
    assert eval_shuf["metrics"]["0.7-r1"] == pytest.approx(0.0)


def test_edge_cases_empty_cache_missing_query_and_k_cand_filter() -> None:
    idx2vid = {0: "v0", 1: "v1"}
    assert rerank_from_raw_cache({}, ["q1", 2], idx2vid) == {"q1": [], 2: []}
    assert rerank_from_raw_cache({}, [], idx2vid) == {}

    raw_cache = {
        "present": [_make_entry(0, 0, 1.0, 3.0, -0.1, -0.1, 1.0, 0.5)],
        "beyond_k": [_make_entry(5, 1, 2.0, 4.0, -0.1, -0.1, 1.0, 0.5)],
    }
    preds = rerank_from_raw_cache(raw_cache, ["present", "missing", "beyond_k"], idx2vid, k_cand=3)
    assert len(preds["present"]) == 1
    assert preds["missing"] == []
    assert preds["beyond_k"] == []


def test_override_vr_by_did_supports_int_and_str_keys() -> None:
    idx2vid = {0: "v0", 1: "v1"}
    raw_cache = {
        101: [
            _make_entry(0, 0, 0.0, 2.0, -0.5, -0.2, 5.0, 0.0),
            _make_entry(1, 1, 0.0, 2.0, -0.5, -0.2, 1.0, 0.0),
        ]
    }
    p_str = rerank_from_raw_cache(raw_cache, [101], idx2vid, override_vr_by_did={"101": {"v1": 10.0}})
    p_int = rerank_from_raw_cache(raw_cache, [101], idx2vid, override_vr_by_did={101: {"v1": 10.0}})

    assert p_str == p_int
    assert p_str[101][0][0] == "v1"


def test_tie_breaking_determinism() -> None:
    idx2vid = {0: "v_alpha", 1: "v_beta"}
    e_a = _make_entry(0, 0, 2.0, 5.0, -0.5, -0.2, 1.0, 0.5)
    e_b = _make_entry(1, 1, 2.0, 5.0, -0.5, -0.2, 1.0, 0.5)

    p1 = rerank_from_raw_cache({"q": [e_a, e_b]}, ["q"], idx2vid, lam_rrf=0.5)
    p2 = rerank_from_raw_cache({"q": [e_b, e_a]}, ["q"], idx2vid, lam_rrf=0.5)

    assert p1 == p2
    assert p1["q"][0][0] == "v_alpha"
    assert p1["q"][1][0] == "v_beta"


def test_run_tvr_r2_h2_postprocess_offline_wiring_and_label_shuffling_invariance() -> None:
    from scripts.run_tvr_r2_h2_postprocess import run_offline_raw_cache_rerank_and_eval

    idx2vid = {0: "v0", 1: "v1", 2: "v2"}
    raw_cache = {
        1: [
            _make_entry(0, 0, 1.0, 4.0, -0.1, -0.1, 3.0, 1.0),
            _make_entry(1, 1, 2.0, 5.0, -0.9, -0.5, 1.0, 0.0),
        ],
        2: [
            _make_entry(0, 1, 5.0, 9.0, -0.2, -0.1, 2.5, 0.8),
            _make_entry(1, 2, 1.0, 3.0, -0.8, -0.6, 0.5, -0.2),
        ],
        3: [
            _make_entry(0, 2, 10.0, 14.0, -0.15, -0.2, 2.8, 0.9),
            _make_entry(1, 0, 0.0, 2.0, -1.1, -0.7, 0.2, -0.5),
        ],
    }
    gt_orig = [
        {"desc_id": 1, "vid_name": "v0", "ts": [1.0, 4.0], "type": "v", "desc": "q1"},
        {"desc_id": 2, "vid_name": "v1", "ts": [5.0, 9.0], "type": "t", "desc": "q2"},
        {"desc_id": 3, "vid_name": "v2", "ts": [10.0, 14.0], "type": "vt", "desc": "q3"},
    ]
    gt_shuffled = [
        {"desc_id": 1, "vid_name": "v2", "ts": [10.0, 14.0], "type": "vt", "desc": "q3"},
        {"desc_id": 2, "vid_name": "v0", "ts": [1.0, 4.0], "type": "v", "desc": "q1"},
        {"desc_id": 3, "vid_name": "v1", "ts": [5.0, 9.0], "type": "t", "desc": "q2"},
    ]

    eval_orig, preds_orig = run_offline_raw_cache_rerank_and_eval(
        raw_cache, gt_orig, idx2vid, k_cand=50, lam_rrf=0.2
    )
    eval_shuf, preds_shuf = run_offline_raw_cache_rerank_and_eval(
        raw_cache, gt_shuffled, idx2vid, k_cand=50, lam_rrf=0.2
    )

    assert preds_orig == preds_shuf
    assert json.dumps(preds_orig, sort_keys=True) == json.dumps(preds_shuf, sort_keys=True)
    assert eval_orig["metrics"]["0.7-r1"] == pytest.approx(100.0)
    assert eval_shuf["metrics"]["0.7-r1"] == pytest.approx(0.0)
