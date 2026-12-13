"""TDD tests for Phase 6: Evidence Reliability & No-Answer Detection."""
from __future__ import annotations

import pytest


def test_evidence_reliability_distinguishes_supported_partial_unknown_contradicted():
    from videntra.ranking.evidence_reliability import EvidenceState, assess_search_evidence

    # 1. Strong retrieval + full event coverage + strong margin -> supported
    res_sup = assess_search_evidence(
        top_scores=[0.85, 0.52, 0.45, 0.41],
        raw_visual_scores=[0.36, 0.21, 0.19, 0.17],
        event_scores=[0.92, 0.88, 0.85],
        event_uncertainties=[0.12, 0.15, 0.18],
        expected_literal=None,
        lexical_hit_top1=False,
        relation_status="unknown",
    )
    assert res_sup["evidence_status"] == EvidenceState.SUPPORTED.value
    assert res_sup["candidate_retrieved"] is True
    assert res_sup["insufficient_evidence"] is False
    assert res_sup["evidence_verified"] is True

    # 2. Missing exact quoted OCR literal & weak raw visual match -> unknown (never auto-contradicted!)
    res_unk = assess_search_evidence(
        top_scores=[0.62, 0.60, 0.59, 0.58],
        raw_visual_scores=[0.11, 0.105, 0.102, 0.099],
        event_scores=[0.42],
        event_uncertainties=[0.75],
        expected_literal="ZXQVIDENTRA82641",
        lexical_hit_top1=False,
        relation_status="unknown",
    )
    assert res_unk["evidence_status"] == EvidenceState.UNKNOWN.value
    assert res_unk["insufficient_evidence"] is True
    assert res_unk["evidence_verified"] is False
    assert res_unk["calibrated_confidence"] is None  # explicitly None when uncalibrated!

    # 3. Relation verifier explicit contradiction -> contradicted
    res_con = assess_search_evidence(
        top_scores=[0.78, 0.55],
        raw_visual_scores=[0.30, 0.22],
        event_scores=[0.80, 0.78],
        event_uncertainties=[0.20, 0.22],
        relation_status="contradicted",
    )
    assert res_con["evidence_status"] == EvidenceState.CONTRADICTED.value
    assert res_con["insufficient_evidence"] is True

    # 4. Retrieved candidate with good top visual score but mixed/partial event support -> partial
    res_part = assess_search_evidence(
        top_scores=[0.75, 0.61, 0.55],
        raw_visual_scores=[0.28, 0.22, 0.20],
        event_scores=[0.88, 0.38, 0.81],
        event_uncertainties=[0.15, 0.78, 0.20],
        relation_status="partial",
    )
    assert res_part["evidence_status"] == EvidenceState.PARTIAL.value
    assert res_part["candidate_retrieved"] is True
    assert res_part["insufficient_evidence"] is False


def test_no_candidates_returns_unknown_and_not_retrieved():
    from videntra.ranking.evidence_reliability import EvidenceState, assess_search_evidence

    res_empty = assess_search_evidence(
        top_scores=[],
        raw_visual_scores=[],
        event_scores=[],
        event_uncertainties=[],
    )
    assert res_empty["request_processed"] is True
    assert res_empty["candidate_retrieved"] is False
    assert res_empty["evidence_verified"] is False
    assert res_empty["evidence_status"] == EvidenceState.UNKNOWN.value
    assert res_empty["insufficient_evidence"] is True
