"""TDD tests for scripts/diagnose_entity_state_errors.py."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.diagnose_entity_state_errors import (
    classify_entity_consistency_proxy,
    classify_state_transition_proxy,
    compute_occlusion_reappearance_proxy,
    compute_pre_post_visual_delta,
)


def test_classify_entity_consistency_proxy_pronoun_and_multi_actor() -> None:
    clauses = [
        "A man picks up a bottle from a table.",
        "He hands the bottle to another woman.",
        "She drinks from the bottle.",
    ]
    res = classify_entity_consistency_proxy(" ".join(clauses), clauses)
    assert res["later_clause_pronouns"] >= 2
    assert res["has_multi_actor"] is True
    assert "bottle" in res["shared_objects"]
    assert res["actor_swap_risk_proxy"] is True
    assert res["has_entity_continuity_cue"] is True


def test_classify_state_transition_proxy_contrastive_pairs() -> None:
    clauses = [
        "A woman opens the fridge and takes out a bottle.",
        "She pours water into a cup and closes the fridge.",
        "Then she drinks from the cup.",
    ]
    res = classify_state_transition_proxy(" ".join(clauses), clauses)
    assert res["has_any_state_cue"] is True
    assert res["is_cross_event_state_proxy"] is True
    assert "open<->close" in res["contrastive_pairs"]
    assert "fill/pour<->empty/drink" in res["contrastive_pairs"]


def test_compute_pre_post_visual_delta_orthogonal_transition() -> None:
    ts = np.linspace(0.0, 99.0, 100)
    embs = np.zeros((100, 2), dtype=np.float32)
    embs[:40, 0] = 1.0  # Pre state
    embs[40:60, :] = 0.7071  # During event
    embs[60:, 1] = 1.0  # Post state (orthogonal!)
    d = compute_pre_post_visual_delta(embs, ts, start_sec=40.0, end_sec=60.0, duration_sec=100.0)
    assert d is not None
    assert d["cos_pre_post"] == pytest.approx(0.0, abs=1e-4)
    assert d["delta_l2_cos"] == pytest.approx(1.0, abs=1e-4)


def test_compute_occlusion_reappearance_proxy_dip_and_return() -> None:
    ts = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    embs = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 0.0],
    ], dtype=np.float32)
    gt = [
        {"start_sec": 0.0, "end_sec": 10.0},
        {"start_sec": 20.0, "end_sec": 30.0},
        {"start_sec": 40.0, "end_sec": 50.0},
    ]
    res = compute_occlusion_reappearance_proxy(embs, ts, gt)
    assert res["eligible"] is True
    assert res["has_dip_return"] is True
    assert res["max_reappear_gain"] == pytest.approx(1.0, abs=1e-4)
