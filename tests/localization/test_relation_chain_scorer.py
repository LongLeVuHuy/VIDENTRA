"""Unit & functional tests for QueryGraph directed relation chain span selection."""
from __future__ import annotations

import numpy as np
import pytest


def test_relation_chain_scorer_off_matches_champion_bit_for_bit() -> None:
    from videntra.localization.relation_chain_scorer import CandidateSpan, select_relation_consistent_spans

    cands = [
        [CandidateSpan(10.0, 20.0, 0.55, is_base=True), CandidateSpan(5.0, 12.0, 0.90)],
        [CandidateSpan(22.0, 34.0, 0.60, is_base=True), CandidateSpan(14.0, 22.0, 0.85)],
    ]
    edges = [{"src_idx": 0, "dst_idx": 1, "operator": "before"}]
    spans_off, meta = select_relation_consistent_spans(cands, edges, duration_sec=60.0, lambda_rel=0.0)
    assert np.array_equal(spans_off, np.array([[10.0, 20.0], [22.0, 34.0]]))
    assert meta["selected_candidate_indices"] == [0, 0]
    assert meta["lambda_rel"] == 0.0


def test_relation_chain_scorer_simultaneous_prefers_overlapping_over_disjoint() -> None:
    from videntra.localization.relation_chain_scorer import CandidateSpan, select_relation_consistent_spans

    # Event 0 base [10, 22]; Event 1 has a slightly higher-unary disjoint peak [40, 50]
    # and a strong overlapping simultaneous span [12, 24] (even with s0 > s1 variant [8, 20]).
    cands = [
        [CandidateSpan(10.0, 22.0, 0.80, is_base=True)],
        [CandidateSpan(40.0, 50.0, 0.82, is_base=True), CandidateSpan(8.0, 21.0, 0.78)],
    ]
    edges = [{"src_idx": 0, "dst_idx": 1, "operator": "simultaneous"}]
    spans_on, meta = select_relation_consistent_spans(
        cands,
        edges,
        duration_sec=60.0,
        lambda_rel=0.25,
        relations_to_prev=["start", "simultaneous"],
    )
    assert meta["selected_candidate_indices"] == [0, 1]
    assert np.allclose(spans_on[1], [8.0, 21.0], atol=1e-5)


def test_relation_chain_scorer_after_keeps_reversed_chronology() -> None:
    from videntra.localization.relation_chain_scorer import CandidateSpan, select_relation_consistent_spans

    # Surface order [e0, e1] with e0 AFTER e1 (meaning e1 happened before e0: s0 > s1)
    cands = [
        [CandidateSpan(35.0, 48.0, 0.80, is_base=True)],
        [CandidateSpan(49.0, 56.0, 0.78, is_base=True), CandidateSpan(12.0, 24.0, 0.76)],
    ]
    edges = [{"src_idx": 0, "dst_idx": 1, "operator": "after"}]
    spans_on, meta = select_relation_consistent_spans(
        cands,
        edges,
        duration_sec=60.0,
        lambda_rel=0.25,
        relations_to_prev=["start", "after"],
    )
    assert meta["selected_candidate_indices"] == [0, 1]
    assert spans_on[0, 0] > spans_on[1, 0]


def test_relation_chain_scorer_skips_unknown_and_low_evidence_edges_and_supports_nonadjacent() -> None:
    from videntra.localization.relation_chain_scorer import CandidateSpan, select_relation_consistent_spans

    cands = [
        [CandidateSpan(25.0, 35.0, 0.80, is_base=True)],
        [CandidateSpan(5.0, 15.0, 0.82, is_base=True)],
        [CandidateSpan(10.0, 20.0, 0.79, is_base=True), CandidateSpan(38.0, 48.0, 0.76)],
    ]
    # Edge (0->1) is 'unknown' -> skipped; edge (1->2) has low evidence on event 1 -> skipped;
    # Non-adjacent edge (0->2, 'before') has high evidence on both -> forces event 2 to pick [38, 48] after [25, 35].
    edges = [
        {"src_idx": 0, "dst_idx": 1, "operator": "unknown"},
        {"src_idx": 1, "dst_idx": 2, "operator": "after"},
        {"src_idx": 0, "dst_idx": 2, "operator": "before"},
    ]
    spans_on, meta = select_relation_consistent_spans(
        cands,
        edges,
        duration_sec=60.0,
        lambda_rel=0.25,
        evidence_per_event=[0.85, 0.05, 0.80],
        min_evidence=0.15,
        relations_to_prev=["start", "unknown", "unknown"],
    )
    assert meta["active_edges_count"] == 1
    assert meta["skipped_edges_count"] == 2
    assert meta["selected_candidate_indices"] == [0, 0, 1]
    assert np.allclose(spans_on[2], [38.0, 48.0], atol=1e-5)
