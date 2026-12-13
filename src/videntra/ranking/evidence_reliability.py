"""No-Answer Detection & Evidence Reliability assessment (greenfield, zero legacy EVOI/Ledger).

Separates execution status (`request_processed`, `candidate_retrieved`) from
verifiable evidence state (`supported`, `partial`, `unknown`, `contradicted`).
Missing evidence maps to `unknown`, never `contradicted`.
"""
from __future__ import annotations

from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np


class EvidenceState(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNKNOWN = "unknown"
    CONTRADICTED = "contradicted"


def assess_search_evidence(
    *,
    top_scores: Sequence[float],
    raw_visual_scores: Sequence[float] | None = None,
    event_scores: Sequence[float] | None = None,
    event_uncertainties: Sequence[float] | None = None,
    expected_literal: str | None = None,
    lexical_hit_top1: bool = False,
    relation_status: str = "unknown",
    calibrator: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Classify retrieval + grounding evidence into `{supported, partial, unknown, contradicted}`."""
    scores = [float(s) for s in top_scores if math.isfinite(float(s))]
    raw_vis = [float(s) for s in (raw_visual_scores or ()) if math.isfinite(float(s))]
    ev_sc = [float(s) for s in (event_scores or ()) if math.isfinite(float(s))]
    ev_unc = [float(u) for u in (event_uncertainties or ()) if math.isfinite(float(u))]

    if not scores:
        return {
            "request_processed": True,
            "candidate_retrieved": False,
            "evidence_verified": False,
            "evidence_status": EvidenceState.UNKNOWN.value,
            "insufficient_evidence": True,
            "calibrated_confidence": None,
            "signals": {
                "top1_score": 0.0,
                "top1_top2_margin": 0.0,
                "pool_z_top1": 0.0,
                "raw_visual_top1": 0.0,
                "event_coverage_ratio": 0.0,
                "mean_event_uncertainty": 1.0,
            },
        }

    top1 = scores[0]
    top2 = scores[1] if len(scores) >= 2 else top1
    margin = max(0.0, top1 - top2)
    pool_mu = float(np.mean(scores))
    pool_sd = max(1e-5, float(np.std(scores)))
    pool_z = (top1 - pool_mu) / pool_sd if len(scores) >= 2 else 0.0

    raw_top1 = raw_vis[0] if raw_vis else 0.0
    raw_margin = max(0.0, raw_vis[0] - raw_vis[1]) if len(raw_vis) >= 2 else 0.0
    raw_mu = float(np.mean(raw_vis)) if raw_vis else 0.0
    raw_sd = max(1e-5, float(np.std(raw_vis))) if len(raw_vis) >= 2 else 1.0
    raw_z = (raw_top1 - raw_mu) / raw_sd if len(raw_vis) >= 2 else 0.0

    # Event coverage ratio: fraction of events with strong match score & bounded uncertainty
    if ev_sc:
        if ev_unc and len(ev_unc) == len(ev_sc):
            strong_cnt = sum(1 for sc, un in zip(ev_sc, ev_unc) if sc >= 0.55 and un <= 0.65)
        else:
            strong_cnt = sum(1 for sc in ev_sc if sc >= 0.55)
        ev_cov = float(strong_cnt) / float(len(ev_sc))
    else:
        ev_cov = 1.0 if top1 >= 0.55 else 0.0
    mean_unc = float(np.mean(ev_unc)) if ev_unc else 0.5

    rel_norm = str(relation_status or "unknown").strip().lower()
    if rel_norm == "contradicted":
        status = EvidenceState.CONTRADICTED
        insufficient = True
        verified = False
    elif expected_literal and not lexical_hit_top1 and (raw_vis and raw_top1 < 0.22):
        # Missing exact literal evidence + weak visual evidence -> unknown (never auto-contradicted)
        status = EvidenceState.UNKNOWN
        insufficient = True
        verified = False
    else:
        # Calibrator (if provided from clean train) drives probability; otherwise conservative rule check
        weak_visual = bool(raw_vis and raw_top1 < 0.16 and raw_margin < 0.02)
        if calibrator is not None and "intercept" in calibrator:
            lin = (
                float(calibrator.get("intercept", 0.0))
                + float(calibrator.get("w_raw_top1", 0.0)) * raw_top1
                + float(calibrator.get("w_raw_z", 0.0)) * raw_z
                + float(calibrator.get("w_margin", 0.0)) * raw_margin
                + float(calibrator.get("w_ev_cov", 0.0)) * ev_cov
                + float(calibrator.get("w_unc", 0.0)) * mean_unc
            )
            cal_prob = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lin)))))
        else:
            cal_prob = None

        if weak_visual or (ev_cov < 0.35 and margin < 0.05) or (cal_prob is not None and cal_prob < float(calibrator.get("unknown_thresh", 0.35))):
            status = EvidenceState.UNKNOWN
            insufficient = True
            verified = False
        elif ev_cov >= 0.75 and (margin >= 0.08 or pool_z >= 1.0) and rel_norm in ("supported", "unknown"):
            status = EvidenceState.SUPPORTED
            insufficient = False
            verified = True
        else:
            status = EvidenceState.PARTIAL
            insufficient = False
            verified = bool(ev_cov >= 0.5 and rel_norm == "supported")

    cal_conf: float | None = None
    if calibrator is not None and "intercept" in calibrator:
        lin = (
            float(calibrator.get("intercept", 0.0))
            + float(calibrator.get("w_raw_top1", 0.0)) * raw_top1
            + float(calibrator.get("w_raw_z", 0.0)) * raw_z
            + float(calibrator.get("w_margin", 0.0)) * raw_margin
            + float(calibrator.get("w_ev_cov", 0.0)) * ev_cov
            + float(calibrator.get("w_unc", 0.0)) * mean_unc
        )
        cal_conf = round(float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lin))))), 4)

    return {
        "request_processed": True,
        "candidate_retrieved": True,
        "evidence_verified": verified,
        "evidence_status": status.value,
        "insufficient_evidence": insufficient,
        "calibrated_confidence": cal_conf,
        "signals": {
            "top1_score": round(top1, 4),
            "top1_top2_margin": round(margin, 4),
            "pool_z_top1": round(pool_z, 4),
            "raw_visual_top1": round(raw_top1, 4),
            "raw_visual_margin": round(raw_margin, 4),
            "raw_visual_z": round(raw_z, 4),
            "event_coverage_ratio": round(ev_cov, 4),
            "mean_event_uncertainty": round(mean_unc, 4),
            "lexical_hit_top1": 1.0 if lexical_hit_top1 else 0.0,
        },
    }
