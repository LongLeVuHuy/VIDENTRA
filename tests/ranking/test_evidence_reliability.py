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


def test_p0_01_rejects_high_ranking_score_without_visual_or_literal_evidence():
    from videntra.ranking.evidence_reliability import (
        EvidenceState,
        assess_search_evidence,
        extract_required_literals,
    )

    # 1. Impossible / OOD query: high LambdaRank score + margin, but very weak raw visual similarity
    res_ood = assess_search_evidence(
        top_scores=[0.9762, 0.8079, 0.7200, 0.6500],
        raw_visual_scores=[0.0745, 0.0369, 0.0350, 0.0310],
        event_scores=[0.80],
        relation_status="unknown",
    )
    assert res_ood["evidence_status"] == EvidenceState.UNKNOWN.value
    assert res_ood["evidence_verified"] is False
    assert res_ood["insufficient_evidence"] is True
    assert res_ood["calibrated_confidence"] is None

    # 2. Missing required literal: even with raw_visual_top1 >= 0.22 and strong ranking score -> MUST be unknown
    req_lits, mod = extract_required_literals('The exact text "KLMNONEXIST99412" flashes across a wall.')
    assert req_lits == ["KLMNONEXIST99412"]
    assert mod == "ocr"
    res_lit_miss = assess_search_evidence(
        top_scores=[1.112, 0.798, 0.710, 0.650],
        raw_visual_scores=[0.26, 0.14, 0.12, 0.10],
        event_scores=[0.85],
        required_literals=req_lits,
        literal_verification={
            "verified_all": False,
            "matched_in_video": False,
            "matched_in_scope": False,
            "missing_literals": ["KLMNONEXIST99412"],
        },
        lexical_hit_top1=False,
        relation_status="unknown",
    )
    assert res_lit_miss["evidence_status"] == EvidenceState.UNKNOWN.value
    assert res_lit_miss["evidence_verified"] is False
    assert res_lit_miss["insufficient_evidence"] is True

    # 3. Empty event_scores must NOT fabricate event_coverage_ratio=1.0 from top1 ranking score
    res_no_ev = assess_search_evidence(
        top_scores=[1.25, 0.80, 0.70],
        raw_visual_scores=[0.32, 0.20, 0.18],
        event_scores=[],
        relation_status="unknown",
    )
    assert res_no_ev["signals"]["event_coverage_ratio"] == 0.0
    assert res_no_ev["evidence_verified"] is False

    # 4. Speaker mismatch -> contradicted
    res_spk = assess_search_evidence(
        top_scores=[0.90, 0.60],
        raw_visual_scores=[0.30, 0.18],
        event_scores=[0.85],
        speaker_mismatch=True,
        relation_status="unknown",
    )
    assert res_spk["evidence_status"] == EvidenceState.CONTRADICTED.value
    assert res_spk["evidence_verified"] is False
    assert res_spk["insufficient_evidence"] is True
