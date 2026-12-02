"""Unit tests (TDD) for Grounder v4 full-grid feasibility & A/B2/C1/C2/B1/D failure classification."""
from __future__ import annotations

import numpy as np

from scripts.diagnose_v4_full_chain import check_full_grid_feasibility, classify_v4_failure


def _brute_force_best_valid(
    emit: np.ndarray,
    good_mask: np.ndarray,
    strict_pairs: list[tuple[int, int]],
    ts: list[float],
    dur: float,
    *,
    w_gap: float = 1.0,
    w_ov: float = 0.8,
    w_edge: float = 0.25,
    max_ov_ratio: float = 0.35,
    enforce_end_order: bool = True,
    k_scale_overlap: bool = True,
    enforce_solver_constraints: bool = True,
) -> tuple[bool, float | None, list[tuple[int, int]] | None]:
    import itertools
    from videntra.retrieval.alignment import _voronoi_frame_edges

    k_ev, m_v, _ = emit.shape
    le, re = _voronoi_frame_edges(ts, dur)
    eff_max_ov = max_ov_ratio
    eff_w_ov = w_ov
    eff_w_gap = w_gap
    if k_scale_overlap and k_ev >= 4:
        eff_max_ov = min(eff_max_ov, max(0.08, 1.5 / float(k_ev)))
        eff_w_ov *= 1.0 + 0.15 * float(k_ev - 3)
        eff_w_gap /= 1.0 + 0.08 * float(k_ev - 3)
    max_ov_frames = max(0, int(round(eff_max_ov * float(m_v))))

    cands = [
        [(a, b) for a in range(m_v) for b in range(a, m_v) if bool(good_mask[k, a, b]) and np.isfinite(emit[k, a, b])]
        for k in range(k_ev)
    ]
    best_sc = -np.inf
    best_path = None
    found = False
    for combo in itertools.product(*cands):
        ok_eval = all(le[combo[ia][0]] <= le[combo[ib][0]] + 1e-6 and re[combo[ia][1]] <= re[combo[ib][1]] + 1e-6 for ia, ib in strict_pairs)
        if not ok_eval:
            continue
        if not enforce_solver_constraints:
            return True, None, list(combo)
        ok_sol = True
        total = 0.0
        for k, (a, b) in enumerate(combo):
            sc = float(emit[k, a, b])
            if k == 0 and k_ev >= 2:
                sc -= w_edge * (float(a) / float(m_v))
            if k == k_ev - 1 and k_ev >= 2:
                sc -= w_edge * (float(m_v - 1 - b) / float(m_v))
            total += sc
            if k > 0:
                ap, bp = combo[k - 1]
                if a < ap or (enforce_end_order and b < bp):
                    ok_sol = False
                    break
                ov_fr = max(0, bp - a + 1)
                if (eff_max_ov <= 0.0 and bp >= a) or ov_fr > max_ov_frames:
                    ok_sol = False
                    break
                total += -eff_w_gap * (max(0, a - bp - 1) / float(m_v)) - eff_w_ov * (float(ov_fr) / float(m_v))
        if ok_sol and (not found or total > best_sc):
            found = True
            best_sc = total
            best_path = list(combo)
    return found, (float(best_sc) if found else None), best_path


def test_full_grid_feasibility_matches_bruteforce_k4_with_ties_and_nonuniform_pts() -> None:
    rng = np.random.default_rng(123)
    ts = [0.5, 1.2, 4.0, 7.8, 12.5, 19.0]  # non-uniform PTS
    dur = 22.0
    k_ev, m_v = 4, len(ts)
    emit = np.triu(np.round(rng.uniform(-1.0, 2.0, size=(k_ev, m_v, m_v)), 2))
    emit = np.where(np.triu(np.ones((k_ev, m_v, m_v), dtype=bool)), emit, -np.inf)
    # Create exact tie
    emit[1, 1, 2] = emit[1, 1, 3]
    good = np.zeros((k_ev, m_v, m_v), dtype=bool)
    good[0, 0, 1] = True
    good[1, 1, 2] = True
    good[1, 1, 3] = True
    good[2, 2, 4] = True
    good[3, 4, 5] = True

    strict_pairs = [(0, 1), (1, 2), (2, 3)]
    dp_cfg = {"w_gap": 1.0, "w_ov": 0.8, "w_edge": 0.25, "max_ov_ratio": 0.35, "enforce_end_order": True, "k_scale_overlap": True}
    bf_ok, bf_sc, _ = _brute_force_best_valid(emit, good, strict_pairs, ts, dur, **dp_cfg)
    dp_ok, dp_sc, dp_path = check_full_grid_feasibility(
        emit, good, strict_pairs, ts, dur, dp_cfg, pair_bonus=None, enforce_solver_constraints=True
    )
    assert dp_ok == bf_ok is True
    assert dp_sc is not None and bf_sc is not None and abs(dp_sc - bf_sc) < 1e-6
    assert dp_path is not None and len(dp_path) == k_ev


def test_classify_v4_failure_covers_all_buckets_and_secondary_flags() -> None:
    ts = [1.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    dur = 24.0
    m_v = len(ts)
    dp_cfg = {"w_gap": 1.0, "w_ov": 0.8, "w_edge": 0.25, "max_ov_ratio": 0.35, "enforce_end_order": True, "k_scale_overlap": True}

    # Bucket A: missing / mismatched spans
    res_a = classify_v4_failure(
        has_trace=False, n_pred_spans=0, k_ev=3, emit=None, gt_events=[], strict_pairs=[],
        clause_ids=["e0", "e1", "e2"], ts=ts, dur=dur, dp_cfg=dp_cfg, top5_spans_by_k=[], dp_spans_idx=[],
        serving_bounds=[], serving_total_score=None, pair_bonus=None,
    )
    assert res_a["bucket"] == "A"

    # Non-trivial 3-event GT matching Voronoi grid cleanly: [0..6], [6..14], [14..24]
    gt_events = [
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": 6.0},
        {"clause_id": "e1", "start_sec": 6.0, "end_sec": 14.0},
        {"clause_id": "e2", "start_sec": 14.0, "end_sec": 24.0},
    ]
    emit = np.full((3, m_v, m_v), -5.0, dtype=np.float64)
    emit[0, 0, 1] = 2.0
    emit[1, 2, 3] = 2.0
    emit[2, 4, 5] = 2.0
    emit = np.where(np.triu(np.ones((3, m_v, m_v), dtype=bool)), emit, -np.inf)

    # Bucket B2: impossible GT short event not representable on M=6 grid ([6.1, 6.4])
    gt_b2 = [gt_events[0], {"clause_id": "e1", "start_sec": 6.1, "end_sec": 6.4}, gt_events[2]]
    res_b2 = classify_v4_failure(
        has_trace=True, n_pred_spans=3, k_ev=3, emit=emit, gt_events=gt_b2, strict_pairs=[(0, 1), (1, 2)],
        clause_ids=["e0", "e1", "e2"], ts=ts, dur=dur, dp_cfg=dp_cfg,
        top5_spans_by_k=[[(0, 1)], [(2, 3)], [(4, 5)]], dp_spans_idx=[(0, 0), (2, 3), (4, 5)],
        serving_bounds=[(0.0, 2.5), (6.0, 14.0), (14.0, 24.0)], serving_total_score=1.0, pair_bonus=None,
    )
    assert res_b2["bucket"] == "B2"
    assert res_b2["flags"]["short_event"] is True

    # Bucket B1: full grid has feasible path, yet top5 U {dp} misses (2,3) for clause 1
    res_b1 = classify_v4_failure(
        has_trace=True, n_pred_spans=3, k_ev=3, emit=emit, gt_events=gt_events, strict_pairs=[(0, 1), (1, 2)],
        clause_ids=["e0", "e1", "e2"], ts=ts, dur=dur, dp_cfg=dp_cfg,
        top5_spans_by_k=[[(0, 1)], [(0, 5)], [(4, 5)]], dp_spans_idx=[(0, 1), (0, 5), (4, 5)],
        serving_bounds=[(0.0, 6.0), (0.0, 24.0), (14.0, 24.0)], serving_total_score=2.0, pair_bonus=None,
    )
    assert res_b1["bucket"] == "B1"
    assert res_b1["full_grid_feasible"] is True
    assert res_b1["flags"]["too_long"] is True

    # Bucket D: top5 U {dp} contains feasible winning path, yet serving picked wrong span (0,5)
    res_d = classify_v4_failure(
        has_trace=True, n_pred_spans=3, k_ev=3, emit=emit, gt_events=gt_events, strict_pairs=[(0, 1), (1, 2)],
        clause_ids=["e0", "e1", "e2"], ts=ts, dur=dur, dp_cfg=dp_cfg,
        top5_spans_by_k=[[(0, 1)], [(0, 5), (2, 3)], [(4, 5)]], dp_spans_idx=[(0, 1), (0, 5), (4, 5)],
        serving_bounds=[(0.0, 6.0), (0.0, 24.0), (14.0, 24.0)], serving_total_score=5.5, pair_bonus=None,
    )
    assert res_d["bucket"] == "D"
    assert res_d["top5_feasible"] is True

    # Bucket C2: evaluator allows overlap (e0=[0,24], e1=[2.5,18], e2=[14,24]), solver max_ov_ratio=0.0 blocks it
    gt_c2 = [
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": 24.0},
        {"clause_id": "e1", "start_sec": 2.5, "end_sec": 18.0},
        {"clause_id": "e2", "start_sec": 14.0, "end_sec": 24.0},
    ]
    res_c2 = classify_v4_failure(
        has_trace=True, n_pred_spans=3, k_ev=3, emit=emit, gt_events=gt_c2, strict_pairs=[(0, 1), (1, 2)],
        clause_ids=["e0", "e1", "e2"], ts=ts, dur=dur, dp_cfg={**dp_cfg, "max_ov_ratio": 0.0},
        top5_spans_by_k=[[(0, 3)], [(1, 4)], [(4, 5)]], dp_spans_idx=[(0, 0), (1, 1), (4, 5)],
        serving_bounds=[(0.0, 2.5), (2.5, 6.0), (14.0, 24.0)], serving_total_score=1.0, pair_bonus=None,
    )
    assert res_c2["bucket"] == "C2"
