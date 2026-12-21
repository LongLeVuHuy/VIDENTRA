"""TDD tests for Calibrated-AFG (`videntra.localization.calibrated_afg`, ALGO-3 / H-CORE-2)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from videntra.localization.calibrated_afg import (
    AFGWeights,
    SparseVideoGraph,
    build_sparse_video_graph,
    compute_pairwise_potentials,
    compute_unary_potentials,
    fit_afg_structured_margin_weights,
    solve_afg_bruteforce,
    solve_afg_dp,
    solve_afg_trws,
    solve_calibrated_afg,
)
from videntra.query.relation_graph import RelationEdge, build_query_relation_graph


def _make_synthetic_case(k: int = 3, c: int = 3, seed: int = 42, cyclic: bool = False):
    rng = np.random.default_rng(seed)
    dur = 60.0
    m = 60
    ts = np.linspace(0.0, dur, m)
    d = 16
    frame_embs = rng.normal(size=(m, d)).astype(np.float64)
    frame_embs /= np.maximum(1e-8, np.linalg.norm(frame_embs, axis=-1, keepdims=True))
    clause_embs = rng.normal(size=(k, d)).astype(np.float64)
    clause_embs /= np.maximum(1e-8, np.linalg.norm(clause_embs, axis=-1, keepdims=True))

    cands = []
    p_hit = []
    for i in range(k):
        base_s = (i / max(1, k)) * dur
        row_c = []
        row_p = []
        for j in range(c):
            s = float(np.clip(base_s + rng.uniform(-8.0, 8.0), 0.0, dur - 5.0))
            e = float(np.clip(s + rng.uniform(4.0, 14.0), s + 2.0, dur))
            row_c.append((s, e))
            row_p.append(float(rng.uniform(0.15, 0.90)))
        cands.append(row_c)
        p_hit.append(np.asarray(row_p, dtype=np.float64))

    uncertainties = rng.uniform(0.1, 0.6, size=(k,)).astype(np.float64)
    edges = [
        RelationEdge(src=i, dst=i + 1, family="temporal_allen", rel="before", explicit=True, confidence=1.0)
        for i in range(k - 1)
    ]
    if cyclic and k >= 3:
        edges.append(RelationEdge(src=0, dst=k - 1, family="temporal_allen", rel="before", explicit=True, confidence=0.8))
        edges.append(RelationEdge(src=0, dst=k - 1, family="coreference", rel="same_entity", explicit=False, confidence=0.7))

    gv = build_sparse_video_graph(
        video_id="vid_syn",
        duration_sec=dur,
        timestamps_sec=ts,
        frame_embeddings=frame_embs,
        candidates_per_event=cands,
        candidate_hit_probs=p_hit,
        event_uncertainties=uncertainties,
        clause_embeddings=clause_embs,
    )
    return gv, edges


def test_exact_dp_matches_bruteforce_on_chain_graphs() -> None:
    w = AFGWeights(w_allen=0.8, w_anti=0.5, w_ent=0.4, w_rep=0.9, w_coact_relax=0.6)
    for seed in range(5):
        for k in (2, 3, 4):
            gv, edges = _make_synthetic_case(k=k, c=3, seed=100 * k + seed, cyclic=False)
            unary = compute_unary_potentials(gv)
            pair_mats = compute_pairwise_potentials(gv, edges, w)
            bf_idx, bf_score = solve_afg_bruteforce(unary, pair_mats)
            dp_idx, dp_score = solve_afg_dp(unary, pair_mats, k)
            assert math.isclose(dp_score, bf_score, rel_tol=1e-7, abs_tol=1e-7), (
                f"DP {dp_score} != BF {bf_score} (seed={seed}, k={k})"
            )
            assert len(dp_idx) == k
            assert bf_idx == dp_idx or math.isclose(dp_score, bf_score, abs_tol=1e-7)


def test_trws_matches_or_approaches_bruteforce_on_cyclic_graphs() -> None:
    w = AFGWeights(w_allen=0.8, w_anti=0.5, w_ent=0.4, w_rep=0.9, w_coact_relax=0.6)
    gv, edges = _make_synthetic_case(k=4, c=3, seed=77, cyclic=True)
    unary = compute_unary_potentials(gv)
    pair_mats = compute_pairwise_potentials(gv, edges, w)
    bf_idx, bf_score = solve_afg_bruteforce(unary, pair_mats)
    trw_idx, trw_score, meta = solve_afg_trws(unary, pair_mats, n_nodes=4, max_iters=20)
    assert len(trw_idx) == 4
    assert meta["dual_bound_monotone"] is True
    # TRW-S should achieve optimal or near-optimal energy on small cyclic graph
    assert trw_score >= bf_score - 0.5, f"TRW-S score {trw_score} too far below BF {bf_score}"


def test_unknown_edges_reduce_strictly_to_unary_argmax() -> None:
    w = AFGWeights(w_allen=1.0, w_anti=1.0, w_ent=1.0, w_rep=1.0, w_coact_relax=0.5)
    gv, _ = _make_synthetic_case(k=3, c=4, seed=12, cyclic=False)
    unknown_edges = [
        RelationEdge(src=0, dst=1, family="temporal_allen", rel="unknown", explicit=False, confidence=0.0),
        RelationEdge(src=1, dst=2, family="temporal_allen", rel="unknown", explicit=False, confidence=0.0),
    ]
    unary = compute_unary_potentials(gv)
    pair_mats = compute_pairwise_potentials(gv, unknown_edges, w)
    assert len(pair_mats) == 0
    chosen_idx, _, _ = solve_calibrated_afg(gv, unknown_edges, w)
    expected_idx = [int(np.argmax(u)) for u in unary]
    assert chosen_idx == expected_idx


def test_ce1_reversed_narrative_respects_chronological_edges() -> None:
    # Event 0 ("eat", later in story) vs Event 1 ("wash", earlier) with explicit edge 1 -> before -> 0
    # After Gq-Lite, chronological order has wash before eat.
    gq = build_query_relation_graph("She eats dinner after washing her hands.")
    assert len(gq.events) == 2
    assert "wash" in gq.events[0].text.lower()
    assert "eat" in gq.events[1].text.lower()

    ts = np.linspace(0.0, 40.0, 40)
    embs = np.eye(40, 16)
    cands = [[(2.0, 10.0), (25.0, 35.0)], [(2.0, 10.0), (25.0, 35.0)]]
    # Equal unary hit probs so only temporal edge decides order
    p_hit = [np.array([0.65, 0.65]), np.array([0.65, 0.65])]
    gv = build_sparse_video_graph(
        video_id="v_ce1",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=p_hit,
        event_uncertainties=np.array([0.2, 0.2]),
        clause_embeddings=np.zeros((2, 16)),
    )
    chosen, _, _ = solve_calibrated_afg(gv, gq.edges, AFGWeights(w_allen=1.0, w_anti=0.0, w_ent=0.0, w_rep=0.0))
    assert chosen == [0, 1]


def test_ce2_concurrent_events_not_forced_apart() -> None:
    ts = np.linspace(0.0, 40.0, 40)
    embs = np.ones((40, 8)) / math.sqrt(8.0)
    cands = [[(10.0, 22.0), (2.0, 8.0)], [(10.0, 22.0), (30.0, 38.0)]]
    p_hit = [np.array([0.70, 0.60]), np.array([0.70, 0.60])]
    edges = [
        RelationEdge(src=0, dst=1, family="temporal_allen", rel="concurrent_or_overlap", explicit=True, confidence=1.0),
    ]
    gv = build_sparse_video_graph(
        video_id="v_ce2",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=p_hit,
        event_uncertainties=np.array([0.2, 0.2]),
        clause_embeddings=np.ones((2, 8)) / math.sqrt(8.0),
    )
    chosen, _, _ = solve_calibrated_afg(gv, edges, AFGWeights(w_allen=1.0, w_anti=0.0, w_ent=0.0, w_rep=0.0))
    assert chosen == [0, 0]


def test_ce3_repeated_actions_non_collapse_and_antidiag_autodisable() -> None:
    ts = np.linspace(0.0, 60.0, 60)
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(60, 8))
    embs /= np.linalg.norm(embs, axis=-1, keepdims=True)
    # Identical clause embeddings (cos == 1.0 > 0.75) => anti-diag MUST auto-disable
    c_vec = embs[15].copy()
    c_embs = np.stack([c_vec, c_vec], axis=0)
    cands = [[(10.0, 18.0), (40.0, 48.0)], [(10.0, 18.0), (40.0, 48.0)]]
    p_hit = [np.array([0.75, 0.70]), np.array([0.75, 0.70])]
    edges = [
        RelationEdge(src=0, dst=1, family="temporal_allen", rel="before", explicit=True, confidence=1.0),
        RelationEdge(src=1, dst=0, family="repeated", rel="repeat_of", explicit=True, confidence=1.0),
    ]
    gv = build_sparse_video_graph(
        video_id="v_ce3",
        duration_sec=60.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=p_hit,
        event_uncertainties=np.array([0.2, 0.2]),
        clause_embeddings=c_embs,
    )
    w = AFGWeights(w_allen=0.8, w_anti=2.0, w_ent=0.0, w_rep=2.0)
    pair_mats = compute_pairwise_potentials(gv, edges, w, return_components=True)
    assert np.allclose(pair_mats[(0, 1)]["anti"], 0.0)
    chosen, _, _ = solve_calibrated_afg(gv, edges, w)
    # Must pick distinct non-overlapping spans [0, 1], never collapse to [0, 0]
    assert chosen == [0, 1]


def test_bayes_log_odds_dustbin_behavior() -> None:
    # Confident event (u=0.05) should strongly reject dustbin; very uncertain (u=0.92) prefers dustbin over weak cand
    ts = np.linspace(0.0, 30.0, 30)
    embs = np.ones((30, 4)) * 0.5
    gv = build_sparse_video_graph(
        video_id="v_dust",
        duration_sec=30.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=[[(2.0, 8.0)], [(12.0, 18.0)]],
        candidate_hit_probs=[np.array([0.55]), np.array([0.30])],
        event_uncertainties=np.array([0.05, 0.92]),
        clause_embeddings=np.ones((2, 4)) * 0.5,
    )
    unary = compute_unary_potentials(gv)
    # Last index is dustbin
    assert unary[0][0] > unary[0][-1]
    assert unary[1][-1] > unary[1][0]


def test_zero_double_counting_anti_diagonal_orthogonality() -> None:
    # Scaling diagonal sims s(t_i, h_{u_i}) alone MUST NOT change psi_anti(i, j; u_i, u_j)
    ts = np.linspace(0.0, 40.0, 40)
    d = 8
    embs = np.zeros((40, d))
    embs[:10, 0] = 1.0  # span A
    embs[20:30, 1] = 1.0  # span B
    embs[10:20, 2] = 1.0  # neutral
    embs[30:, 2] = 1.0
    t0 = np.zeros(d); t0[0] = 1.0
    t1 = np.zeros(d); t1[1] = 1.0
    c_embs = np.stack([t0, t1], axis=0)
    cands = [[(0.0, 9.0), (20.0, 29.0)], [(0.0, 9.0), (20.0, 29.0)]]
    edges = [RelationEdge(src=0, dst=1, family="temporal_allen", rel="before", explicit=True, confidence=1.0)]
    gv = build_sparse_video_graph(
        video_id="v_orth",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.5, 0.5]), np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.2, 0.2]),
        clause_embeddings=c_embs,
    )
    w = AFGWeights(w_allen=0.0, w_anti=1.0, w_ent=0.0, w_rep=0.0)
    comps = compute_pairwise_potentials(gv, edges, w, return_components=True)
    anti = comps[(0, 1)]["anti"]
    # Assigning (0=span B, 1=span A) triggers strong cross-match penalty vs (0=span A, 1=span B)
    assert anti[0, 1] > anti[1, 0]
    # Dustbin rows/cols MUST be exactly 0.0
    assert np.all(anti[-1, :] == 0.0)
    assert np.all(anti[:, -1] == 0.0)


def test_ce5_entity_continuity_zero_when_unobserved_or_unknown() -> None:
    gv, edges = _make_synthetic_case(k=2, c=2, seed=3, cyclic=False)
    # Remove same_entity edge => ent component must be zero
    w = AFGWeights(w_allen=0.0, w_anti=0.0, w_ent=1.0, w_rep=0.0)
    comps = compute_pairwise_potentials(gv, edges, w, return_components=True)
    assert np.allclose(comps[(0, 1)]["ent"], 0.0)

    # With same_entity edge + high uncertainty (u=1.0) => observability gate r_i*r_j = 0
    gv_unc = build_sparse_video_graph(
        video_id="v_unc",
        duration_sec=gv.duration_sec,
        timestamps_sec=np.linspace(0.0, gv.duration_sec, 10),
        frame_embeddings=np.ones((10, gv.clause_embeddings.shape[1])),
        candidates_per_event=gv.candidates_per_event,
        candidate_hit_probs=gv.candidate_hit_probs,
        event_uncertainties=np.array([1.0, 1.0]),
        clause_embeddings=gv.clause_embeddings,
    )
    edges_ent = edges + [RelationEdge(src=0, dst=1, family="coreference", rel="same_entity", explicit=False, confidence=0.8)]
    comps_unc = compute_pairwise_potentials(gv_unc, edges_ent, w, return_components=True)
    assert np.allclose(comps_unc[(0, 1)]["ent"], 0.0)


def test_structured_margin_weight_fitting_runs_and_stays_nonnegative() -> None:
    samples = []
    for s in range(12):
        gv, edges = _make_synthetic_case(k=3, c=3, seed=200 + s, cyclic=False)
        gt_spans = [(0.0, 16.0), (18.0, 34.0), (36.0, 52.0)]
        samples.append((gv, edges, gt_spans))
    w_fit, info = fit_afg_structured_margin_weights(samples, n_epochs=6, lr=0.05)
    assert w_fit.w_allen >= 0.0
    assert w_fit.w_anti >= 0.0
    assert w_fit.w_ent >= 0.0
    assert w_fit.w_rep >= 0.0
    assert w_fit.w_coact_relax >= 0.0
    assert info["n_samples"] == 12
