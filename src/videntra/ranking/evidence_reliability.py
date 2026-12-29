"""No-Answer Detection & Evidence Reliability assessment (greenfield, zero legacy EVOI/Ledger).

Separates execution status (`request_processed`, `candidate_retrieved`),
ranking score, exact evidence verification, and calibrated confidence.
Missing evidence maps to `unknown`, never `contradicted`.
"""
from __future__ import annotations

from enum import Enum
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.evidence.normalize import normalize_text


class EvidenceState(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNKNOWN = "unknown"
    CONTRADICTED = "contradicted"


_QUOTED_LITERAL_RE = re.compile(
    r'"([^"\r\n]{1,})"'
    r"|“([^”\r\n]{1,})”"
    r"|„([^“”\r\n]{1,})“"
    r"|«([^»\r\n]{1,})»"
    r"|(?<!\w)'([^'\r\n]{1,})'(?!\w)"
)

_OCR_HINT_RE = re.compile(
    r"\b(?:exact\s+text|text|sign|written|reads|reading|displayed|flashes|screen|board|banner|label|caption|subtitle|chữ|dòng\s+chữ|biển|bảng|màn\s+hình|hiển\s+thị)\b",
    re.IGNORECASE,
)
_ASR_HINT_RE = re.compile(
    r"\b(?:says|said|spoken|speaking|speaks|mentions|mentioned|dialogue|voice|narrator|speaker|nói|lời\s+thoại|phát\s+biểu|người\s+nói)\b",
    re.IGNORECASE,
)


_CLAUSE_SEP_RE = re.compile(r"(?:[,.;!?]|\b(?:and|then|while|or|rồi|và|sau\s+đó|trong\s+khi)\b)", re.IGNORECASE)
DEFAULT_EVIDENCE_CALIBRATOR_PATH = Path("work/experiments/phase8_evidence_20261214/evidence_calibrator.json")


def _infer_modality_from_context(ctx: str) -> str:
    unquoted = _QUOTED_LITERAL_RE.sub(" ", ctx)
    has_ocr = bool(_OCR_HINT_RE.search(unquoted))
    has_asr = bool(_ASR_HINT_RE.search(unquoted))
    if has_ocr and not has_asr:
        return "ocr"
    if has_asr and not has_ocr:
        return "asr"
    return "ocr_or_asr"


def extract_required_literal_specs(
    original_query: str,
    query_graph: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Extract required quoted literals with per-literal modality (`ocr`, `asr`, or `ocr_or_asr`)."""
    raw_q = str(original_query or "")
    specs_by_key: dict[str, dict[str, str]] = {}
    ordered_keys: list[str] = []

    def _add_spec(val: str | None, mod: str) -> None:
        cleaned = normalize_text(val)
        if len(cleaned) < 1:
            return
        key = cleaned.casefold()
        if key not in specs_by_key:
            specs_by_key[key] = {"literal": cleaned, "modality": mod}
            ordered_keys.append(key)
        elif specs_by_key[key]["modality"] == "ocr_or_asr" and mod in ("ocr", "asr"):
            specs_by_key[key]["modality"] = mod

    matches = list(_QUOTED_LITERAL_RE.finditer(raw_q))
    prev_end = 0
    for idx_m, m in enumerate(matches):
        lit_val = next((g for g in m.groups() if g is not None), None)
        if lit_val is None:
            continue
        # Restrict local cue window to the current clause between neighboring quotes/conjunctions
        pre_slice = raw_q[prev_end : m.start()]
        parts = _CLAUSE_SEP_RE.split(pre_slice)
        local_pre = parts[-1] if parts else pre_slice
        next_start = matches[idx_m + 1].start() if idx_m + 1 < len(matches) else len(raw_q)
        post_slice = raw_q[m.end() : next_start]
        post_parts = _CLAUSE_SEP_RE.split(post_slice)
        local_post = post_parts[0] if post_parts else post_slice
        mod_local = _infer_modality_from_context(f"{local_pre} {local_post}")
        if mod_local == "ocr_or_asr":
            mod_local = _infer_modality_from_context(pre_slice)
        _add_spec(lit_val, mod_local)
        prev_end = m.end()

    if isinstance(query_graph, Mapping):
        for pred in query_graph.get("predicates") or ():
            if not isinstance(pred, Mapping):
                continue
            ptype = str(pred.get("type", "")).lower()
            pop = str(pred.get("operator", "")).lower()
            args = pred.get("arguments") or {}
            if not isinstance(args, Mapping):
                continue
            if ptype in ("ocr", "asr", "literal", "text") or "literal" in pop or "quote" in pop:
                pred_mod = "ocr" if ptype == "ocr" else ("asr" if ptype == "asr" else "ocr_or_asr")
                for k in ("literal", "text", "phrase", "quote", "value"):
                    if isinstance(args.get(k), str):
                        _add_spec(args[k], pred_mod)

    return [specs_by_key[k] for k in ordered_keys]


def extract_required_literals(
    original_query: str,
    query_graph: Mapping[str, Any] | None = None,
) -> tuple[list[str], str]:
    """Extract required quoted OCR/ASR literals and infer overall required modality (`ocr`, `asr`, `ocr_or_asr`)."""
    specs = extract_required_literal_specs(original_query, query_graph)
    literals = [s["literal"] for s in specs]
    mods = {s["modality"] for s in specs}
    if mods == {"ocr"}:
        modality = "ocr"
    elif mods == {"asr"}:
        modality = "asr"
    elif not specs:
        modality = _infer_modality_from_context(str(original_query or ""))
    else:
        modality = "ocr_or_asr"
    return literals, modality


def compute_evidence_ood_features(
    raw_visual_scores: Sequence[float] | None,
    *,
    mean_event_uncertainty: float = 0.5,
    temp_energy: float = 0.05,
) -> dict[str, float]:
    """Compute canonical OOD + uncertainty features shared by offline Phase-8 evaluation and API serving."""
    raw_vis = [float(s) for s in (raw_visual_scores or ()) if math.isfinite(float(s))]
    raw_top1 = raw_vis[0] if raw_vis else 0.0
    raw_top2 = raw_vis[1] if len(raw_vis) >= 2 else raw_top1
    raw_margin = max(0.0, raw_top1 - raw_top2)
    raw_mu = float(np.mean(raw_vis)) if raw_vis else 0.0
    raw_sd = max(1e-6, float(np.std(raw_vis))) if len(raw_vis) >= 2 else 1.0
    raw_z = (raw_top1 - raw_mu) / raw_sd if len(raw_vis) >= 2 else 0.0
    top5 = np.asarray(raw_vis[:5], dtype=np.float64)
    if top5.size:
        t_e = max(1e-4, float(temp_energy))
        m_e = float(np.max(top5))
        energy = float(t_e * (m_e / t_e + np.log(np.sum(np.exp(np.clip((top5 - m_e) / t_e, -30.0, 0.0))))))
    else:
        energy = 0.0
    m_unc = float(mean_event_uncertainty) if math.isfinite(float(mean_event_uncertainty)) else 0.5
    return {
        "raw_top1": float(raw_top1),
        "raw_z": float(raw_z),
        "margin": float(raw_margin),
        "energy": float(energy),
        "neg_mean_unc": float(-m_unc),
        "mean_unc": float(m_unc),
    }


def score_evidence_calibrator(
    calibrator: Mapping[str, Any] | None,
    features: Mapping[str, float],
) -> float | None:
    """Evaluate a Phase-8 standardized Platt or legacy logistic reliability calibrator deterministically."""
    if not isinstance(calibrator, Mapping):
        return None
    if calibrator.get("schema") == "phase8_standardized_platt" or (
        "weights" in calibrator and "mean" in calibrator and "std" in calibrator and "intercept" in calibrator
    ):
        f_names = list(calibrator.get("feature_names") or ("raw_top1", "raw_z", "margin", "energy", "neg_mean_unc"))
        means = [float(x) for x in calibrator["mean"]]
        stds = [max(1e-6, float(x)) for x in calibrator["std"]]
        weights = [float(x) for x in calibrator["weights"]]
        if not (len(f_names) == len(means) == len(stds) == len(weights)):
            raise ValueError("Calibrator feature_names/mean/std/weights length mismatch")
        lin = float(calibrator.get("intercept", 0.0))
        for fn, mu, sd, w in zip(f_names, means, stds, weights):
            lin += w * ((float(features.get(fn, 0.0)) - mu) / sd)
        return round(float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lin))))), 4)
    if "intercept" in calibrator:
        lin = (
            float(calibrator.get("intercept", 0.0))
            + float(calibrator.get("w_raw_top1", 0.0)) * float(features.get("raw_top1", 0.0))
            + float(calibrator.get("w_raw_z", 0.0)) * float(features.get("raw_z", 0.0))
            + float(calibrator.get("w_margin", 0.0)) * float(features.get("margin", 0.0))
            + float(calibrator.get("w_ev_cov", 0.0)) * float(features.get("ev_cov", 0.0))
            + float(calibrator.get("w_unc", 0.0)) * float(features.get("mean_unc", 0.5))
        )
        return round(float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lin))))), 4)
    return None


def load_evidence_calibrator(path: Path | str | None = None) -> dict[str, Any] | None:
    """Load Phase-8 evidence reliability calibrator JSON from explicit path, env var, or default artifact."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    env_p = os.environ.get("VIDENTRA_EVIDENCE_CALIBRATOR_PATH")
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(DEFAULT_EVIDENCE_CALIBRATOR_PATH)
    for cand in candidates:
        if cand.is_file():
            try:
                obj = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and ("intercept" in obj):
                    return obj
            except Exception:
                continue
    return None


def assess_search_evidence(
    *,
    top_scores: Sequence[float],
    raw_visual_scores: Sequence[float] | None = None,
    event_scores: Sequence[float] | None = None,
    event_uncertainties: Sequence[float] | None = None,
    expected_literal: str | None = None,
    required_literals: Sequence[str] | None = None,
    literal_verification: Mapping[str, Any] | None = None,
    lexical_hit_top1: bool = False,
    relation_status: str = "unknown",
    speaker_mismatch: bool = False,
    calibrator: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify retrieval + grounding evidence into `{supported, partial, unknown, contradicted}`."""
    scores = [float(s) for s in top_scores if math.isfinite(float(s))]
    raw_vis = [float(s) for s in (raw_visual_scores or ()) if math.isfinite(float(s))]
    ev_sc = [float(s) for s in (event_scores or ()) if math.isfinite(float(s))]
    ev_unc = [float(u) for u in (event_uncertainties or ()) if math.isfinite(float(u))]

    req_lits: list[str] = []
    for item in ([expected_literal] if expected_literal else []) + list(required_literals or ()):
        s_item = normalize_text(str(item or ""))
        if len(s_item) >= 1 and s_item not in req_lits:
            req_lits.append(s_item)

    cal_info = {
        "name": str(calibrator.get("name", "legacy_logistic")) if isinstance(calibrator, Mapping) else "uncalibrated_heuristic",
        "version": str(calibrator.get("version", "1.0")) if isinstance(calibrator, Mapping) else "none",
        "schema": (
            str(calibrator.get("schema", "legacy_unstandardized"))
            if isinstance(calibrator, Mapping)
            else "none"
        ),
        "active": bool(isinstance(calibrator, Mapping) and "intercept" in calibrator),
    }

    if not scores:
        return {
            "request_processed": True,
            "candidate_retrieved": False,
            "evidence_verified": False,
            "evidence_status": EvidenceState.UNKNOWN.value,
            "insufficient_evidence": True,
            "calibrated_confidence": None,
            "calibrator_info": cal_info,
            "literal_verification": dict(literal_verification) if literal_verification is not None else None,
            "signals": {
                "top1_score": 0.0,
                "top1_top2_margin": 0.0,
                "pool_z_top1": 0.0,
                "raw_visual_top1": 0.0,
                "raw_visual_margin": 0.0,
                "raw_visual_z": 0.0,
                "raw_energy": 0.0,
                "event_coverage_ratio": 0.0,
                "event_scores_available": False,
                "mean_event_uncertainty": 1.0,
                "lexical_hit_top1": 0.0,
                "required_literals_count": float(len(req_lits)),
            },
        }

    top1 = scores[0]
    top2 = scores[1] if len(scores) >= 2 else top1
    margin = max(0.0, top1 - top2)
    pool_mu = float(np.mean(scores))
    pool_sd = max(1e-5, float(np.std(scores)))
    pool_z = (top1 - pool_mu) / pool_sd if len(scores) >= 2 else 0.0

    # Never fabricate event coverage from ranking score when per-event scores are absent.
    if ev_sc:
        if ev_unc and len(ev_unc) == len(ev_sc):
            strong_cnt = sum(1 for sc, un in zip(ev_sc, ev_unc) if sc >= 0.55 and un <= 0.65)
        else:
            strong_cnt = sum(1 for sc in ev_sc if sc >= 0.55)
        ev_cov = float(strong_cnt) / float(len(ev_sc))
    else:
        ev_cov = 0.0
    mean_unc = float(np.mean(ev_unc)) if ev_unc else 0.5

    ood_feats = compute_evidence_ood_features(raw_vis, mean_event_uncertainty=mean_unc)
    raw_top1 = ood_feats["raw_top1"]
    raw_margin = ood_feats["margin"]
    raw_z = ood_feats["raw_z"]
    raw_energy = ood_feats["energy"]

    if req_lits:
        if literal_verification is not None:
            lit_ok = bool(literal_verification.get("verified_all")) and bool(
                literal_verification.get("matched_in_scope")
            )
        else:
            lit_ok = bool(lexical_hit_top1)
    else:
        lit_ok = True

    rel_norm = str(relation_status or "unknown").strip().lower()
    weak_visual = bool(raw_vis and (raw_top1 < 0.16 or (raw_top1 < 0.22 and raw_margin < 0.02)))

    cal_conf: float | None = score_evidence_calibrator(
        calibrator,
        {**ood_feats, "ev_cov": ev_cov},
    )

    if rel_norm == "contradicted" or speaker_mismatch:
        status = EvidenceState.CONTRADICTED
        insufficient = True
        verified = False
    elif req_lits and not lit_ok:
        # Missing required exact literal in video/scope -> unknown (never infer supported from ranking score).
        status = EvidenceState.UNKNOWN
        insufficient = True
        verified = False
    elif req_lits and lit_ok:
        # Exact literal matched in video & temporal scope; still respect calibrated threshold if provided.
        if cal_conf is not None and cal_conf < float(calibrator.get("unknown_thresh", 0.35)):
            status = EvidenceState.PARTIAL
            insufficient = False
            verified = False
        else:
            status = EvidenceState.SUPPORTED
            insufficient = False
            verified = True
    elif weak_visual or (not ev_sc) or (ev_cov < 0.35 and margin < 0.05) or (
        cal_conf is not None and cal_conf < float(calibrator.get("unknown_thresh", 0.35))
    ):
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

    return {
        "request_processed": True,
        "candidate_retrieved": True,
        "evidence_verified": verified,
        "evidence_status": status.value,
        "insufficient_evidence": insufficient,
        "calibrated_confidence": cal_conf,
        "calibrator_info": cal_info,
        "literal_verification": dict(literal_verification) if literal_verification is not None else None,
        "signals": {
            "top1_score": round(top1, 4),
            "top1_top2_margin": round(margin, 4),
            "pool_z_top1": round(pool_z, 4),
            "raw_visual_top1": round(raw_top1, 4),
            "raw_visual_margin": round(raw_margin, 4),
            "raw_visual_z": round(raw_z, 4),
            "raw_energy": round(raw_energy, 6),
            "raw_visual_z": round(raw_z, 4),
            "event_coverage_ratio": round(ev_cov, 4),
            "event_scores_available": bool(ev_sc),
            "mean_event_uncertainty": round(mean_unc, 4),
            "lexical_hit_top1": 1.0 if (bool(req_lits) and lit_ok) else 0.0,
            "required_literals_count": float(len(req_lits)),
        },
    }
