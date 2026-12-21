"""Comprehensive Failure-Driven Core Bottleneck Diagnostic for VIDENTRA (CPU-only, Zero-Leakage).

Strictly evaluates ONLY permitted splits:
- Tune 200q ActivityNet Captions (`tune_manifest.json` + frozen `R0_e2e` / `V5_plus_G_e2e` preds
  + verified `audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt`).
- `tests/fixtures/open_vocab_robustness_320.json` for pure VI/EN query parsing contract (no GT leakage).
- Read-only summaries from `audit_verify_20261214/multilingual_v2/multilingual_robustness.json`
  and `audit_verify_20261214/api_reliability_v2/evidence_reliability.json`.

NEVER opens, reads labels from, or evaluates on `valid_confirm`, `test`, `fresh_test`, `tvr_val`, or `val_2`.
NEVER feeds gold video IDs or timestamps into retrieval, candidate generation, sampling, or inference.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from typing import Any, Mapping, Sequence

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np

from videntra.evaluation.multievent_evaluator import (
    _exact_length_bucket,
    _extract_gt_concurrent_pairs,
    _extract_gt_strict_order_pairs,
    _inspect_candidate_spans,
    _normalize_query_prediction,
    compute_tiou,
)
from videntra.evaluation.provenance import atomic_write_json
from videntra.query.rules import decompose_query_event_chain, extract_object_requirements

# --- Permitted Zero-Leakage Default Paths ---
TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
R0_PREDS_PATH = Path("work/experiments/codex_review_48317ec/R0_e2e/preds.json")
V5G_PREDS_PATH = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json")
AUDIT_RECAPTURE_PATH = Path("work/experiments/audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt")
OV320_PATH = Path("tests/fixtures/open_vocab_robustness_320.json")
MULTILINGUAL_V2_PATH = Path("work/experiments/audit_verify_20261214/multilingual_v2/multilingual_robustness.json")
EVIDENCE_V2_PATH = Path("work/experiments/audit_verify_20261214/api_reliability_v2/evidence_reliability.json")
CORPUS_DB_PATH = Path("data/processed/catalog/corpus_metadata.db")
DEFAULT_OUT_DIR = Path("work/experiments/core_bottleneck_20261221")
DEFAULT_SEED = 20261213

FORBIDDEN_SPLIT_TOKENS = (
    "valid_confirm",
    "valid-confirm",
    "fresh_test",
    "tvr_val",
    "val_2",
    "test_manifest",
    "/test/",
    "\\test\\",
)

_PRONOUN_RE = re.compile(
    r"\b(he|she|they|him|her|them|his|hers|their|theirs|it|its|himself|herself|themselves|"
    r"someone|somebody|another|others?|same|one|this|that|these|those)\b",
    re.IGNORECASE,
)
_MULTI_ACTOR_RE = re.compile(
    r"\b(another|other|others|two|three|four|couple|pair|both|group|team|crowd|people|men|women|children|kids|boys|girls|friends|each other|together)\b",
    re.IGNORECASE,
)
_TEMPORAL_BEFORE_AFTER_RE = re.compile(
    r"\b(before|after|prior to|earlier|previously|afterwards?|followed by|then|next|subsequently)\b",
    re.IGNORECASE,
)
_TEMPORAL_SIMUL_RE = re.compile(
    r"\b(while|whilst|meanwhile|at the same time|simultaneously|during|as\s+(?:a|an|the|he|she|they))\b",
    re.IGNORECASE,
)
_REVERSED_ORDER_RE = re.compile(
    r"(\bafter\b|\bbefore\b.*?,|\bprior to\b|\bearlier\b|\bpreviously\b)",
    re.IGNORECASE,
)
_OCR_CUE_RE = re.compile(
    r"(\"[^\"]{2,}\"|'[^']{2,}'|\b(sign|screen|label|text|title|logo|banner|poster|board|caption|written|reads?|words?|number|score)\b)",
    re.IGNORECASE,
)
_ASR_CUE_RE = re.compile(
    r"\b(says?|said|speaking|speaks?|talking|talks?|explaining|explains?|discussing|narrat\w*|commentary|interview|tells?|telling|shouts?|sings?|singing|asks?|answers?)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "by", "for", "with", "from", "and", "or", "as", "it", "he", "she", "they",
    "his", "her", "their", "this", "that", "then", "into", "onto", "up", "down", "out", "over",
    "man", "woman", "person", "people", "girl", "boy", "while", "after", "before", "there",
})
_ACTION_WORD_RE = re.compile(r"\b([a-z]{3,}(?:ing|ed|s))\b", re.IGNORECASE)
_PERSON_TERMS = re.compile(
    r"\b(person|man|woman|boy|girl|guy|lady|people|child|kid|baby|player|chef|speaker|someone|"
    r"children|men|women|couple|group|crowd|athlete|dancer|singer|rider|driver|worker|student)\b",
    re.IGNORECASE,
)
_VI_STOP_REL_RE = re.compile(r"\b(trước khi|sau khi|trong khi|cùng lúc|sau đó|rồi|vừa .* vừa)\b", re.IGNORECASE)


def assert_permitted_split_path(path: str | Path) -> None:
    """Fail-closed guard preventing any accidental access to sealed/forbidden splits."""
    norm = str(path).replace("/", "\\").lower()
    for tok in FORBIDDEN_SPLIT_TOKENS:
        tok_n = tok.replace("/", "\\").lower()
        if tok_n in norm:
            raise ValueError(f"Zero-leakage violation: forbidden split token '{tok}' in path '{path}'")
    # Catch standalone 'test' split directories/files without flagging 'tests/fixtures'
    parts = [p for p in norm.split("\\") if p]
    for p in parts:
        if p in ("test", "test.json", "test_preds.json", "val2", "val2.json", "fresh_test.json"):
            raise ValueError(f"Zero-leakage violation: forbidden split segment '{p}' in path '{path}'")


def _git_provenance() -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
            return out.decode("utf-8", errors="replace").strip()
        except Exception:
            return "unknown"

    sha = _run(["git", "rev-parse", "HEAD"])
    diff_bytes = b""
    try:
        diff_bytes = subprocess.check_output(["git", "diff", "HEAD"], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    return {
        "git_sha": sha,
        "git_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _extract_entities_for_text(text: str) -> set[str]:
    ents: set[str] = set()
    for req in extract_object_requirements(str(text or "")):
        cls = str(req.get("class_name") or "").strip().lower()
        if cls:
            ents.add(cls)
    if _PERSON_TERMS.search(str(text or "")):
        ents.add("person")
    return ents


def _detect_repeated_action_query(clauses: Sequence[str]) -> bool:
    """Detect whether >=2 clauses share high lexical/action overlap (repeated action cue)."""
    if len(clauses) < 2:
        return False
    tok_sets = [_content_tokens(c) for c in clauses]
    for i in range(len(tok_sets)):
        for j in range(i + 1, len(tok_sets)):
            a, b = tok_sets[i], tok_sets[j]
            if not a or not b:
                continue
            jacc = len(a & b) / max(1, len(a | b))
            if jacc >= 0.45 and len(a & b) >= 2:
                return True
    return False


def _extract_query_linguistic_profile(query_text: str, gt_events: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    text = str(query_text or "")
    clauses = decompose_query_event_chain(text)
    clause_texts = [c.text for c in clauses]
    rels = [str(c.relation_to_prev or "unknown").lower() for c in clauses]
    tokens = re.findall(r"\S+", text)
    n_tok = len(tokens)
    has_pronoun_any = bool(_PRONOUN_RE.search(text))
    later_clause_pronouns = sum(1 for ct in clause_texts[1:] if _PRONOUN_RE.search(ct))
    has_multi_actor = bool(_MULTI_ACTOR_RE.search(text))
    has_before_after = bool(_TEMPORAL_BEFORE_AFTER_RE.search(text))
    has_simul = bool(_TEMPORAL_SIMUL_RE.search(text))
    has_reversed_cue = bool(_REVERSED_ORDER_RE.search(text))
    has_repeated = _detect_repeated_action_query(clause_texts)
    has_ocr_cue = bool(_OCR_CUE_RE.search(text))
    has_asr_cue = bool(_ASR_CUE_RE.search(text))
    ents_all = _extract_entities_for_text(text)
    ents_per_clause = [_extract_entities_for_text(ct) for ct in clause_texts]

    # Cross-event entity drift: pronoun appears in clause k>0 while previously seen non-person entity vanishes
    entity_drift_pairs = 0
    for k in range(1, len(clause_texts)):
        if _PRONOUN_RE.search(clause_texts[k]) and ents_per_clause[k - 1]:
            if len(ents_per_clause[k] & ents_per_clause[k - 1]) == 0:
                entity_drift_pairs += 1

    # Relation complexity bucket
    if has_repeated:
        rel_complexity = "repeated"
    elif has_simul:
        rel_complexity = "while_simultaneous"
    elif has_before_after:
        rel_complexity = "before_after"
    else:
        rel_complexity = "sequential_implicit"

    k_gt = len(gt_events) if gt_events is not None else len(clauses)
    k_pred = len(clauses)
    k_mismatch = k_pred != k_gt

    # Check relation direction/type errors against GT actual intervals (evaluator-only)
    rel_errors = 0
    rel_simul_miss = 0
    rel_dir_error = 0
    gt_conc_count = 0
    if gt_events is not None and len(gt_events) >= 2:
        for i in range(len(gt_events)):
            for j in range(i + 1, len(gt_events)):
                if min(float(gt_events[i]["end_sec"]), float(gt_events[j]["end_sec"])) - max(
                    float(gt_events[i]["start_sec"]), float(gt_events[j]["start_sec"])
                ) > 1e-6:
                    gt_conc_count += 1
        n_check = min(len(clauses), len(gt_events))
        for k in range(1, n_check):
            gs_p, ge_p = float(gt_events[k - 1]["start_sec"]), float(gt_events[k - 1]["end_sec"])
            gs_c, ge_c = float(gt_events[k]["start_sec"]), float(gt_events[k]["end_sec"])
            gt_overlap = (min(ge_p, ge_c) - max(gs_p, gs_c)) > 1e-6
            gt_reversed = (gs_c + 1e-6 < gs_p) and (ge_c + 1e-6 < ge_p)
            pr = rels[k]
            if gt_overlap and pr not in ("simultaneous", "while", "during"):
                rel_simul_miss += 1
                rel_errors += 1
            elif gt_reversed and pr != "after":
                rel_dir_error += 1
                rel_errors += 1
            elif (not gt_overlap) and (not gt_reversed) and pr == "after":
                rel_dir_error += 1
                rel_errors += 1

    if n_tok < 30:
        tok_bucket = "<30"
    elif n_tok < 50:
        tok_bucket = "30-49"
    elif n_tok < 70:
        tok_bucket = "50-69"
    else:
        tok_bucket = ">=70"

    n_ent = len(ents_all)
    if n_ent <= 1:
        ent_bucket = "0-1"
    elif n_ent == 2:
        ent_bucket = "2"
    elif n_ent == 3:
        ent_bucket = "3"
    else:
        ent_bucket = ">=4"

    return {
        "n_tokens": n_tok,
        "tok_bucket": tok_bucket,
        "k_gt": k_gt,
        "k_pred_decomp": k_pred,
        "k_mismatch_decomp": k_mismatch,
        "k_over_split": k_pred > k_gt,
        "k_under_split": k_pred < k_gt,
        "parsed_relations": rels,
        "rel_errors": rel_errors,
        "rel_simul_miss": rel_simul_miss,
        "rel_dir_error": rel_dir_error,
        "gt_concurrent_pairs": gt_conc_count,
        "has_pronoun_any": has_pronoun_any,
        "later_clause_pronouns": later_clause_pronouns,
        "has_multi_actor": has_multi_actor,
        "entity_drift_pairs": entity_drift_pairs,
        "entity_count": n_ent,
        "entity_bucket": ent_bucket,
        "has_before_after": has_before_after,
        "has_simul_cue": has_simul,
        "has_reversed_cue": has_reversed_cue,
        "has_repeated_action": has_repeated,
        "rel_complexity": rel_complexity,
        "has_ocr_cue": has_ocr_cue,
        "has_asr_cue": has_asr_cue,
    }


def _duration_only_ceiling_ok(pred_center: float, gs: float, ge: float, v_dur: float) -> bool:
    """Return True iff some symmetric interval `[c - h, c + h]` around fixed `pred_center` hits tIoU>=0.5."""
    if not (gs <= pred_center <= ge):
        return False
    gt_len = max(1e-6, ge - gs)
    for h in np.linspace(0.25, max(gt_len, v_dur), 400):
        ps = max(0.0, pred_center - h)
        pe = min(v_dur, pred_center + h)
        if compute_tiou(ps, pe, gs, ge) >= 0.5:
            return True
    return False


def _center_reloc_ceiling_ok(pred_len: float, gs: float, ge: float, v_dur: float) -> bool:
    """Return True iff shifting `[c - L/2, c + L/2]` with fixed `pred_len` achieves tIoU>=0.5."""
    if pred_len <= 1e-6:
        return False
    half = 0.5 * pred_len
    gt_c = 0.5 * (gs + ge)
    ps = max(0.0, min(v_dur - pred_len, gt_c - half))
    pe = min(v_dur, ps + pred_len)
    return compute_tiou(ps, pe, gs, ge) >= 0.5


def classify_event_failure(
    ps: float,
    pe: float,
    gs: float,
    ge: float,
    v_dur: float,
    *,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Classify boundary and localization geometry for a single `(pred, gt)` span pair."""
    p_len = max(1e-6, float(pe) - float(ps))
    g_len = max(1e-6, float(ge) - float(gs))
    p_ctr = 0.5 * (float(ps) + float(pe))
    ratio = p_len / g_len
    tiou = compute_tiou(ps, pe, gs, ge)
    hit = tiou >= tiou_threshold
    center_outside = not (gs <= p_ctr <= ge)
    ds = abs(float(ps) - float(gs))
    de = abs(float(pe) - float(ge))
    start_disp = ds > 0.25 * g_len
    end_disp = de > 0.25 * g_len
    return {
        "tiou": round(float(tiou), 4),
        "hit": bool(hit),
        "near_miss_03_05": bool((0.3 <= tiou) and (tiou < tiou_threshold)),
        "region_miss_lt03": bool(tiou < 0.3),
        "dur_ratio": round(float(ratio), 4),
        "over_gt2x": bool((not hit) and ratio > 2.0),
        "over_125_2x": bool((not hit) and 1.25 < ratio <= 2.0),
        "under_lt05x": bool((not hit) and ratio < 0.5),
        "under_05_08x": bool((not hit) and 0.5 <= ratio < 0.8),
        "center_outside_gt": bool((not hit) and center_outside),
        "start_displaced": bool((not hit) and start_disp),
        "end_displaced": bool((not hit) and end_disp),
        "boundary_displaced": bool((not hit) and (start_disp or end_disp)),
        "dur_only_ok": bool(hit or _duration_only_ceiling_ok(p_ctr, gs, ge, v_dur)),
        "center_reloc_ok": bool(hit or _center_reloc_ceiling_ok(p_len, gs, ge, v_dur)),
        "gt_dur_sec": round(float(g_len), 3),
        "pred_dur_sec": round(float(p_len), 3),
        "rel_gt_dur": round(float(g_len / max(1e-3, v_dur)), 4),
    }


def _find_top_separated_peaks(curve: np.ndarray, ts: np.ndarray, *, min_sep_sec: float, max_peaks: int = 5) -> list[int]:
    if curve.size == 0:
        return []
    order = np.argsort(-curve)
    chosen: list[int] = []
    for idx in order:
        i = int(idx)
        if all(abs(float(ts[i]) - float(ts[c])) >= min_sep_sec for c in chosen):
            chosen.append(i)
            if len(chosen) >= max_peaks:
                break
    return chosen


def compute_visual_separation(
    curve: np.ndarray,
    ts: np.ndarray,
    gs: float,
    ge: float,
    v_dur: float,
) -> dict[str, Any]:
    """Measure semantic visual curve discriminability on GT span vs distractors + GT-free ambiguity."""
    c = np.asarray(curve, dtype=np.float64)
    t = np.asarray(ts, dtype=np.float64)
    m = c.size
    if m == 0 or t.size != m:
        return {"valid": False}
    in_mask = (t >= gs - 1e-6) & (t <= ge + 1e-6)
    if not np.any(in_mask):
        # Snap nearest frame inside GT
        nearest = int(np.argmin(np.abs(t - 0.5 * (gs + ge))))
        in_mask[nearest] = True
    out_mask = ~in_mask

    in_vals = c[in_mask]
    out_vals = c[out_mask] if np.any(out_mask) else in_vals
    mu_all = float(np.mean(c))
    sd_all = max(1e-6, float(np.std(c)))
    mean_in = float(np.mean(in_vals))
    max_in = float(np.max(in_vals))
    mean_out = float(np.mean(out_vals))
    max_out = float(np.max(out_vals))
    snr_z = (mean_in - mean_out) / sd_all
    max_margin = max_in - max_out
    med_all = float(np.median(c))
    frac_above_med = float(np.mean(in_vals >= med_all))

    # GT-free visual ambiguity: peak1 - peak2 margin on separated peaks
    min_sep = max(2.0, 0.05 * max(1.0, v_dur))
    peaks = _find_top_separated_peaks(c, t, min_sep_sec=min_sep, max_peaks=5)
    p1 = float(c[peaks[0]]) if len(peaks) >= 1 else max_in
    p2 = float(c[peaks[1]]) if len(peaks) >= 2 else float(np.min(c))
    peak_gap_z = (p1 - p2) / sd_all

    # Check whether top-1 / top-5 peak lands inside GT
    top1_in_gt = bool(peaks and (gs - 1e-6 <= float(t[peaks[0]]) <= ge + 1e-6))
    top5_in_gt = bool(any(gs - 1e-6 <= float(t[p]) <= ge + 1e-6 for p in peaks))
    top1_idx = int(np.argmax(c))
    global_argmax_in_gt = bool(gs - 1e-6 <= float(t[top1_idx]) <= ge + 1e-6)

    # Weak visual representation: distractor beats GT peak AND mean SNR is low
    weak_repr = bool((max_margin < 0.0) and (snr_z < 0.25))
    strong_distractor = bool(max_margin < -0.02)

    return {
        "valid": True,
        "mean_in": round(mean_in, 5),
        "max_in": round(max_in, 5),
        "mean_out": round(mean_out, 5),
        "max_out": round(max_out, 5),
        "mu_all": round(mu_all, 5),
        "snr_z": round(snr_z, 4),
        "max_margin": round(max_margin, 5),
        "frac_above_med": round(frac_above_med, 4),
        "peak_gap_z": round(peak_gap_z, 4),
        "top1_peak_in_gt": top1_in_gt,
        "top5_peak_in_gt": top5_in_gt,
        "global_argmax_in_gt": global_argmax_in_gt,
        "weak_visual_repr": weak_repr,
        "strong_distractor": strong_distractor,
    }


def compute_chain_ordering_diagnostics(
    gt_events: Sequence[Mapping[str, Any]],
    pred_spans: Sequence[Mapping[str, Any]],
    *,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Decompose monotonic vs strict ordering, overlap violations, reversed order, and concurrent pairs."""
    order_pairs = _extract_gt_strict_order_pairs(gt_events)
    conc_pairs = _extract_gt_concurrent_pairs(gt_events)
    info = _inspect_candidate_spans(
        gt_events,
        order_pairs,
        pred_spans,
        tiou_threshold=tiou_threshold,
        concurrent_pairs=conc_pairs,
    )
    iv_by_cid: dict[str, tuple[float, float]] = {}
    for sp in pred_spans:
        cid = str(sp.get("clause_id") or "")
        if not cid or cid in iv_by_cid:
            continue
        try:
            s, e = float(sp["start_sec"]), float(sp["end_sec"])
            if math.isfinite(s) and math.isfinite(e) and e > s:
                iv_by_cid[cid] = (s, e)
        except Exception:
            continue

    disjoint_mono_fail = 0
    disjoint_strict_only_overlap = 0
    disjoint_reversed = 0
    overlap_secs: list[float] = []
    overlap_fracs: list[float] = []
    for a, b in order_pairs:
        if a not in iv_by_cid or b not in iv_by_cid:
            continue
        sa, ea = iv_by_cid[a]
        sb, eb = iv_by_cid[b]
        mono_ok = (sa <= sb + 1e-6) and (ea <= eb + 1e-6)
        strict_ok = mono_ok and (ea <= sb + 1e-6)
        if not mono_ok:
            disjoint_mono_fail += 1
            if sb + 1e-6 < sa and eb + 1e-6 < ea:
                disjoint_reversed += 1
        elif not strict_ok:
            disjoint_strict_only_overlap += 1
            ov = max(0.0, ea - sb)
            overlap_secs.append(ov)
            overlap_fracs.append(ov / max(1e-6, min(ea - sa, eb - sb)))

    conc_separated = 0
    for a, b in conc_pairs:
        if a not in iv_by_cid or b not in iv_by_cid:
            continue
        sa, ea = iv_by_cid[a]
        sb, eb = iv_by_cid[b]
        if min(ea, eb) - max(sa, sb) <= 1e-6:
            conc_separated += 1

    # Adjacent event merging (pred pair tIoU > 0.5 while GT pair tIoU < 0.2)
    adj_merged = 0
    for k in range(len(gt_events) - 1):
        ca, cb = str(gt_events[k]["clause_id"]), str(gt_events[k + 1]["clause_id"])
        if ca not in iv_by_cid or cb not in iv_by_cid:
            continue
        gt_pair_iou = compute_tiou(
            float(gt_events[k]["start_sec"]), float(gt_events[k]["end_sec"]),
            float(gt_events[k + 1]["start_sec"]), float(gt_events[k + 1]["end_sec"]),
        )
        pr_pair_iou = compute_tiou(iv_by_cid[ca][0], iv_by_cid[ca][1], iv_by_cid[cb][0], iv_by_cid[cb][1])
        if pr_pair_iou > 0.5 and gt_pair_iou < 0.2:
            adj_merged += 1

    # Duplicate span collapse across ANY two events (pred tIoU > 0.8)
    dup_span_pairs = 0
    cids = [str(ev["clause_id"]) for ev in gt_events if str(ev["clause_id"]) in iv_by_cid]
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            si, ei = iv_by_cid[cids[i]]
            sj, ej = iv_by_cid[cids[j]]
            if compute_tiou(si, ei, sj, ej) > 0.8:
                dup_span_pairs += 1

    # Event identity confusion: missed event k achieves tIoU >= 0.5 with some GT j != k
    identity_confusion = 0
    for k, ev_k in enumerate(gt_events):
        ck = str(ev_k["clause_id"])
        if ck not in iv_by_cid:
            continue
        ps, pe = iv_by_cid[ck]
        if compute_tiou(ps, pe, float(ev_k["start_sec"]), float(ev_k["end_sec"])) >= tiou_threshold:
            continue
        for j, ev_j in enumerate(gt_events):
            if j == k:
                continue
            if compute_tiou(ps, pe, float(ev_j["start_sec"]), float(ev_j["end_sec"])) >= tiou_threshold:
                identity_confusion += 1
                break

    # Check if GT itself has any non-monotonic/reversed order pair (index i < j but gs_j < gs_i)
    gt_non_mono_idx_pairs = 0
    for i in range(len(gt_events)):
        for j in range(i + 1, len(gt_events)):
            if float(gt_events[j]["start_sec"]) + 1e-6 < float(gt_events[i]["start_sec"]):
                gt_non_mono_idx_pairs += 1

    return {
        "n_strict_order_pairs": len(order_pairs),
        "n_concurrent_pairs": len(conc_pairs),
        "mono_ok": bool(info["monotonic_ok"]),
        "strict_ok": bool(info["strict_ok"]),
        "all_ev_hit": bool(int(info["matched_thresh"]) >= len(gt_events)),
        "mono_only_gap": bool(info["monotonic_ok"] and not info["strict_ok"]),
        "disjoint_mono_fail_pairs": disjoint_mono_fail,
        "disjoint_strict_only_overlap_pairs": disjoint_strict_only_overlap,
        "disjoint_reversed_pairs": disjoint_reversed,
        "overlap_secs": overlap_secs,
        "overlap_fracs": overlap_fracs,
        "concurrent_separated_pairs": conc_separated,
        "adjacent_merged_pairs": adj_merged,
        "duplicate_span_pairs": dup_span_pairs,
        "event_identity_confusion_events": identity_confusion,
        "gt_non_mono_idx_pairs": gt_non_mono_idx_pairs,
    }


def compute_reranking_diagnostics(
    gt_events: Sequence[Mapping[str, Any]],
    gt_video_id: str,
    ranked_video_ids: Sequence[str],
    top_k_results: Sequence[Mapping[str, Any]],
    *,
    captured_gold_entry: Mapping[str, Any] | None = None,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Check whether gold video is in top-K shortlist and whether its captured chain already wins."""
    order_pairs = _extract_gt_strict_order_pairs(gt_events)
    conc_pairs = _extract_gt_concurrent_pairs(gt_events)
    rank = (list(ranked_video_ids).index(gt_video_id) + 1) if gt_video_id in ranked_video_ids else None
    if rank is None:
        return {"rank": None, "in_top5": False, "in_top20": False, "gold_chain_fc_hit": False, "gold_chain_strict_hit": False}

    # First check predicted event_spans attached to the gold video inside top_k_results (if present)
    gold_spans = None
    for res in top_k_results:
        if str(res.get("video_id") or "") == gt_video_id:
            gold_spans = res.get("event_spans")
            break
    # Fall back to base_spans from captured gold entry when available
    if (not gold_spans) and captured_gold_entry is not None and captured_gold_entry.get("base_spans") is not None:
        bs = np.asarray(captured_gold_entry["base_spans"], dtype=np.float64)
        gold_spans = [
            {"clause_id": str(gt_events[k]["clause_id"]), "start_sec": float(bs[k, 0]), "end_sec": float(bs[k, 1]), "status": "supported"}
            for k in range(min(bs.shape[0], len(gt_events)))
        ]

    gold_fc = False
    gold_strict = False
    gold_mean_tiou = 0.0
    if gold_spans:
        info = _inspect_candidate_spans(
            gt_events, order_pairs, gold_spans, tiou_threshold=tiou_threshold, concurrent_pairs=conc_pairs
        )
        gold_fc = bool(info["monotonic_ok"])
        gold_strict = bool(info["strict_ok"])
        gold_mean_tiou = float(np.mean(info["tious"])) if info["tious"] else 0.0

    return {
        "rank": int(rank),
        "in_top5": bool(rank <= 5),
        "in_top20": bool(rank <= 20),
        "demoted_below_rank1": bool(rank > 1 and rank <= 20),
        "gold_chain_fc_hit": gold_fc,
        "gold_chain_strict_hit": gold_strict,
        "gold_chain_mean_tiou": round(gold_mean_tiou, 4),
    }


def compute_visual_continuity_cosine(
    frame_embeddings: np.ndarray,
    timestamps_sec: np.ndarray,
    spans_a: Sequence[tuple[float, float]],
    spans_b: Sequence[tuple[float, float]],
) -> dict[str, float] | None:
    """Compare mean adjacent-span embedding cosine similarity between pred spans and GT spans."""
    if frame_embeddings is None or len(spans_a) < 2 or len(spans_b) < 2:
        return None
    fe = np.asarray(frame_embeddings, dtype=np.float32)
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if fe.ndim != 2 or fe.shape[0] != ts.size or fe.shape[0] < 2:
        return None
    norms = np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
    fe_n = fe / norms

    def _adj_mean_cos(spans: Sequence[tuple[float, float]]) -> float | None:
        vecs = []
        for s, e in spans:
            mask = (ts >= s - 1e-6) & (ts <= e + 1e-6)
            if not np.any(mask):
                idx = int(np.argmin(np.abs(ts - 0.5 * (s + e))))
                v = fe_n[idx]
            else:
                v = np.mean(fe_n[mask], axis=0)
            v = v / max(1e-6, float(np.linalg.norm(v)))
            vecs.append(v)
        if len(vecs) < 2:
            return None
        return float(np.mean([float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(vecs) - 1)]))

    ca = _adj_mean_cos(spans_a)
    cb = _adj_mean_cos(spans_b)
    if ca is None or cb is None:
        return None
    return {"pred_adj_cos": round(ca, 4), "gt_adj_cos": round(cb, 4), "delta_pred_minus_gt": round(ca - cb, 4)}


def _load_ocr_asr_stats(db_path: Path, video_ids: Sequence[str], queries_by_vid: Mapping[str, list[str]]) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {
        v: {"has_ocr": False, "has_asr": False, "ocr_rows": 0, "asr_rows": 0, "ocr_token_overlap": 0.0, "asr_token_overlap": 0.0}
        for v in video_ids
    }
    if not db_path.is_file():
        return {"db_available": False, "per_video": out}
    conn = sqlite3.connect(str(db_path))
    try:
        vset = set(video_ids)
        ocr_texts: dict[str, list[str]] = defaultdict(list)
        asr_texts: dict[str, list[str]] = defaultdict(list)
        for vid, txt in conn.execute("SELECT video_id, normalized_text FROM OCRObservations").fetchall():
            sv = str(vid)
            if sv in vset:
                out[sv]["has_ocr"] = True
                out[sv]["ocr_rows"] += 1
                if txt:
                    ocr_texts[sv].append(str(txt))
        for vid, txt in conn.execute("SELECT video_id, normalized_text FROM ASRSegments").fetchall():
            sv = str(vid)
            if sv in vset:
                out[sv]["has_asr"] = True
                out[sv]["asr_rows"] += 1
                if txt:
                    asr_texts[sv].append(str(txt))
        for v in video_ids:
            q_toks = set()
            for qt in queries_by_vid.get(v, []):
                q_toks |= _content_tokens(qt)
            if q_toks:
                if ocr_texts.get(v):
                    o_toks = _content_tokens(" ".join(ocr_texts[v]))
                    out[v]["ocr_token_overlap"] = round(len(q_toks & o_toks) / max(1, len(q_toks)), 4)
                if asr_texts.get(v):
                    a_toks = _content_tokens(" ".join(asr_texts[v]))
                    out[v]["asr_token_overlap"] = round(len(q_toks & a_toks) / max(1, len(q_toks)), 4)
    except Exception as exc:
        return {"db_available": False, "error": str(exc), "per_video": out}
    finally:
        conn.close()
    return {"db_available": True, "per_video": out}


def _evaluate_ov320_parsing_only(ov_path: Path) -> dict[str, Any]:
    """Pure query-parsing / decomposition check on open_vocab_robustness_320.json (NO GT retrieval labels)."""
    assert_permitted_split_path(ov_path)
    data = json.loads(ov_path.read_text(encoding="utf-8"))
    queries = list(data.get("queries") or [])
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "k_ok": 0, "k_under": 0, "k_over": 0})
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "k_ok": 0, "k_under": 0, "k_over": 0})
    by_split: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "k_ok": 0, "k_under": 0, "k_over": 0})
    failures_sample: list[dict[str, Any]] = []
    meta_groups: dict[str, set[int]] = defaultdict(set)

    for q in queries:
        lang = str(q.get("lang") or "unk")
        cat = str(q.get("category") or "unk")
        sp = str(q.get("split") or "unk")
        text = str(q.get("query") or "")
        k_min = int(q.get("expected_k_min", 1))
        k_max = int(q.get("expected_k_max", k_min))
        clauses = decompose_query_event_chain(text)
        kp = len(clauses)
        ok = k_min <= kp <= k_max
        for bucket in (by_lang[lang], by_cat[cat], by_split[sp]):
            bucket["n"] += 1
            if ok:
                bucket["k_ok"] += 1
            elif kp < k_min:
                bucket["k_under"] += 1
            else:
                bucket["k_over"] += 1
        mg = q.get("metamorphic_group_id")
        if mg:
            meta_groups[str(mg)].add(kp)
        if not ok and len(failures_sample) < 25:
            failures_sample.append({
                "id": q.get("id"),
                "lang": lang,
                "category": cat,
                "split": sp,
                "expected_k": [k_min, k_max],
                "parsed_k": kp,
                "relations": [c.relation_to_prev for c in clauses],
                "query": text,
            })

    def _fmt(d: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
        out = {}
        for k, v in sorted(d.items()):
            n = max(1, v["n"])
            out[k] = {**v, "k_acc": round(v["k_ok"] / n, 4)}
        return out

    mg_tot = len(meta_groups)
    mg_ok = sum(1 for s in meta_groups.values() if len(s) == 1)
    return {
        "fixture_path": str(ov_path),
        "n_queries": len(queries),
        "by_lang": _fmt(by_lang),
        "by_split": _fmt(by_split),
        "by_category": _fmt(by_cat),
        "metamorphic_groups_total": mg_tot,
        "metamorphic_k_consistent": mg_ok,
        "metamorphic_k_consistency_rate": round(mg_ok / max(1, mg_tot), 4),
        "sample_failures_direct_rules": failures_sample,
        "note": "Direct rule parser without ViT5/Opus-MT translation; compare with multilingual_v2 results below.",
    }


def _summarize_model_arm(
    arm_name: str,
    records: Sequence[Mapping[str, Any]],
    preds: Mapping[str, Any],
    gallery: set[str],
    captured: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
    ocr_asr_map: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    n_q = len(records)
    r1_hits = r5_hits = r10_hits = r20_hits = 0
    fc_mono_hits = fc_strict_hits = 0
    total_events_all = 0
    total_events_vh1 = 0
    ev_hit_vh1 = 0
    ev_hit_e2e = 0
    all_tious_e2e: list[float] = []

    # Mutually exclusive query buckets
    q_buckets: Counter[str] = Counter()
    # Event failure flags on VH@1 queries
    ev_flags: Counter[str] = Counter()
    # Chain ordering diagnostics on VH@1 queries
    ord_agg: Counter[str] = Counter()
    mono_only_ov_secs: list[float] = []
    mono_only_ov_fracs: list[float] = []
    # Query parsing & entity diagnostics
    q_ling_agg: Counter[str] = Counter()
    # Reranking diagnostics
    rerank_agg: Counter[str] = Counter()
    rerank_gold_ranks: list[int] = []
    # Visual representation diagnostics (on gold-captured queries!)
    vis_agg: Counter[str] = Counter()
    bb_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "margins": [], "snr_z": [], "top1_in_gt": 0, "top5_in_gt": 0, "weak": 0})
    continuity_deltas: list[float] = []
    continuity_missed_deltas: list[float] = []
    # Weak-k oracle counts (over 200q)
    weak1_hits = weak2_hits = dur_only_q_hits = center_reloc_q_hits = 0
    # Temporal resolution limits
    res_48_lt2dt = res_128_lt2dt = 0
    # Repeated action & duplicate span cases
    dup_span_queries = 0
    adj_merge_queries = 0
    # Case examples by failure mode
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_ex(cat: str, item: dict[str, Any], limit: int = 4) -> None:
        if len(examples[cat]) < limit:
            examples[cat].append(item)

    # Stratification accumulators
    strata: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"n": 0, "vh1": 0, "fc_mono": 0, "fc_strict": 0, "ev_tot": 0, "ev_hit": 0, "k_sum": 0})
    )
    ev_strata: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"n": 0, "hit": 0, "over_gt2x": 0, "center_out": 0, "weak_vis": 0})
    )

    per_query_rows: list[dict[str, Any]] = []
    peak_gap_z_by_qid: dict[str, float] = {}

    for rec in records:
        qid = str(rec["query_id"])
        gv = str(rec["video_id"])
        gt_events = list(rec.get("events") or [])
        k_gt = len(gt_events)
        dur = max(1e-3, float(rec.get("duration_sec") or 1.0))
        q_text = str(rec.get("query_text") or "")
        ling = _extract_query_linguistic_profile(q_text, gt_events)

        total_events_all += k_gt
        if ling["k_mismatch_decomp"]:
            q_ling_agg["k_mismatch_decomp"] += 1
            _add_ex("event_decomposition_mismatch", {
                "query_id": qid, "k_gt": k_gt, "k_pred": ling["k_pred_decomp"], "query": q_text[:180],
            })
        if ling["k_over_split"]:
            q_ling_agg["k_over_split"] += 1
        if ling["k_under_split"]:
            q_ling_agg["k_under_split"] += 1
        if ling["rel_errors"] > 0:
            q_ling_agg["queries_with_rel_error"] += 1
        q_ling_agg["rel_simul_miss_pairs"] += int(ling["rel_simul_miss"])
        q_ling_agg["rel_dir_error_pairs"] += int(ling["rel_dir_error"])
        if ling["has_pronoun_any"]:
            q_ling_agg["has_pronoun_any"] += 1
        if ling["later_clause_pronouns"] > 0:
            q_ling_agg["has_later_clause_pronoun"] += 1
        if ling["has_multi_actor"]:
            q_ling_agg["has_multi_actor"] += 1
        if ling["entity_drift_pairs"] > 0:
            q_ling_agg["queries_with_entity_drift"] += 1
        if ling["has_repeated_action"]:
            q_ling_agg["has_repeated_action_cue"] += 1
        if ling["has_reversed_cue"]:
            q_ling_agg["has_reversed_order_cue"] += 1
        if ling["has_ocr_cue"]:
            q_ling_agg["has_ocr_cue"] += 1
        if ling["has_asr_cue"]:
            q_ling_agg["has_asr_cue"] += 1

        raw_pred = preds.get(qid, {})
        cands, top_vids = _normalize_query_prediction(raw_pred)
        rk = (top_vids.index(gv) + 1) if (gv in gallery and gv in top_vids) else None
        if rk is not None:
            if rk <= 1:
                r1_hits += 1
            if rk <= 5:
                r5_hits += 1
            if rk <= 10:
                r10_hits += 1
            if rk <= 20:
                r20_hits += 1

        gold_cap = captured.get(qid, {}).get(gv) if captured else None
        rr = compute_reranking_diagnostics(
            gt_events, gv, top_vids, cands, captured_gold_entry=gold_cap
        )
        if rr["demoted_below_rank1"]:
            rerank_agg["demoted_in_top20"] += 1
            rerank_gold_ranks.append(int(rr["rank"]))
            if rr["in_top5"]:
                rerank_agg["demoted_in_top5"] += 1
            if rr["gold_chain_fc_hit"]:
                rerank_agg["demoted_but_gold_chain_fc_hit"] += 1
                _add_ex("reranking_pure_loss", {
                    "query_id": qid, "gold_rank": rr["rank"], "top1_pred_vid": cands[0].get("video_id") if cands else "",
                    "gold_vid": gv, "gold_chain_mean_tiou": rr["gold_chain_mean_tiou"],
                })
            else:
                rerank_agg["demoted_and_gold_chain_also_miss"] += 1
                _add_ex("retrieval_miss_chain_also_miss", {
                    "query_id": qid, "gold_rank": rr["rank"], "top1_pred_vid": cands[0].get("video_id") if cands else "",
                    "gold_vid": gv, "gold_chain_mean_tiou": rr["gold_chain_mean_tiou"],
                })
            if rr["gold_chain_strict_hit"]:
                rerank_agg["demoted_but_gold_chain_strict_hit"] += 1

        # Temporal resolution check (PTS 48f vs 128f approximation on video duration)
        dt48 = dur / 47.0
        dt128 = dur / 127.0
        for ev in gt_events:
            ed = float(ev["end_sec"]) - float(ev["start_sec"])
            if ed < 2.0 * dt48:
                res_48_lt2dt += 1
            if ed < 2.0 * dt128:
                res_128_lt2dt += 1

        # Visual curve analysis on captured gold video (even when rank > 1!)
        ev_vis_info: list[dict[str, Any]] = []
        q_peak_gaps: list[float] = []
        if gold_cap is not None and gold_cap.get("dense_curve") is not None and gold_cap.get("timestamps_sec") is not None:
            ts = np.asarray(gold_cap["timestamps_sec"], dtype=np.float64)
            dc = np.asarray(gold_cap["dense_curve"], dtype=np.float64)
            v_dur_c = max(1e-3, float(gold_cap.get("duration_sec") or dur))
            bb_curves = gold_cap.get("bb_curves") or {}
            vis_agg["gold_captured_queries"] += 1
            for k in range(min(k_gt, dc.shape[0])):
                gs, ge = float(gt_events[k]["start_sec"]), float(gt_events[k]["end_sec"])
                vs = compute_visual_separation(dc[k], ts, gs, ge, v_dur_c)
                ev_vis_info.append(vs)
                if vs.get("valid"):
                    q_peak_gaps.append(float(vs["peak_gap_z"]))
                    vis_agg["events_scored"] += 1
                    if vs["weak_visual_repr"]:
                        vis_agg["weak_visual_repr"] += 1
                    if vs["strong_distractor"]:
                        vis_agg["strong_distractor"] += 1
                    if vs["top1_peak_in_gt"]:
                        vis_agg["top1_peak_in_gt"] += 1
                    if vs["top5_peak_in_gt"]:
                        vis_agg["top5_peak_in_gt"] += 1
                    if vs["global_argmax_in_gt"]:
                        vis_agg["global_argmax_in_gt"] += 1
                # Per-backbone separation
                for bb_name, bb_arr in bb_curves.items():
                    if bb_arr is not None and np.asarray(bb_arr).shape[0] > k:
                        bvs = compute_visual_separation(np.asarray(bb_arr)[k], ts, gs, ge, v_dur_c)
                        if bvs.get("valid"):
                            st = bb_stats[bb_name]
                            st["n"] += 1
                            st["margins"].append(float(bvs["max_margin"]))
                            st["snr_z"].append(float(bvs["snr_z"]))
                            if bvs["top1_peak_in_gt"]:
                                st["top1_in_gt"] += 1
                            if bvs["top5_peak_in_gt"]:
                                st["top5_in_gt"] += 1
                            if bvs["weak_visual_repr"]:
                                st["weak"] += 1
            # Save GT-free visual ambiguity signal (mean peak_gap_z)
            if q_peak_gaps:
                peak_gap_z_by_qid[qid] = float(np.mean(q_peak_gaps))
            else:
                peak_gap_z_by_qid[qid] = 0.0
        else:
            vis_agg["gold_not_captured_queries"] += 1

        # Top-1 video outcome & span-level analysis
        vh1 = bool(rk == 1 and cands and str(cands[0].get("video_id") or "") == gv)
        fc_mono = False
        fc_strict = False
        q_ev_hits = 0

        if not vh1:
            all_tious_e2e.extend([0.0] * k_gt)
            if rk is None or rk > 20:
                q_buckets["video_at_20_miss"] += 1
            else:
                q_buckets["video_at_1_miss_in_top20"] += 1
            if ling["has_pronoun_any"] or ling["has_multi_actor"]:
                pass
        else:
            pred_spans = list(cands[0].get("event_spans") or [])
            span_by_cid = {str(sp.get("clause_id") or ""): sp for sp in pred_spans if sp.get("clause_id")}
            ord_d = compute_chain_ordering_diagnostics(gt_events, pred_spans)
            ord_agg["vh1_queries"] += 1
            ord_agg["strict_order_pairs_total"] += ord_d["n_strict_order_pairs"]
            ord_agg["concurrent_pairs_total"] += ord_d["n_concurrent_pairs"]
            ord_agg["disjoint_mono_fail_pairs"] += ord_d["disjoint_mono_fail_pairs"]
            ord_agg["disjoint_strict_only_overlap_pairs"] += ord_d["disjoint_strict_only_overlap_pairs"]
            ord_agg["disjoint_reversed_pairs"] += ord_d["disjoint_reversed_pairs"]
            ord_agg["concurrent_separated_pairs"] += ord_d["concurrent_separated_pairs"]
            ord_agg["adjacent_merged_pairs"] += ord_d["adjacent_merged_pairs"]
            ord_agg["duplicate_span_pairs"] += ord_d["duplicate_span_pairs"]
            ord_agg["event_identity_confusion_events"] += ord_d["event_identity_confusion_events"]
            ord_agg["gt_non_mono_idx_pairs"] += ord_d["gt_non_mono_idx_pairs"]
            if ord_d["duplicate_span_pairs"] > 0:
                dup_span_queries += 1
                _add_ex("duplicate_span_collapse", {
                    "query_id": qid, "k_gt": k_gt, "dup_pairs": ord_d["duplicate_span_pairs"],
                    "has_repeated_cue": ling["has_repeated_action"],
                })
            if ord_d["adjacent_merged_pairs"] > 0:
                adj_merge_queries += 1
            if ord_d["concurrent_separated_pairs"] > 0:
                _add_ex("simultaneous_separated", {
                    "query_id": qid, "k_gt": k_gt, "separated_pairs": ord_d["concurrent_separated_pairs"],
                    "total_conc": ord_d["n_concurrent_pairs"],
                })

            fc_mono = bool(ord_d["mono_ok"])
            fc_strict = bool(ord_d["strict_ok"])
            if fc_mono:
                fc_mono_hits += 1
            if fc_strict:
                fc_strict_hits += 1

            # Visual continuity comparison on VH@1
            if gold_cap is not None and gold_cap.get("frame_embeddings") is not None and len(pred_spans) >= 2:
                ps_pairs = [(float(sp["start_sec"]), float(sp["end_sec"])) for sp in pred_spans if "start_sec" in sp and "end_sec" in sp]
                gt_pairs = [(float(ev["start_sec"]), float(ev["end_sec"])) for ev in gt_events]
                if len(ps_pairs) >= 2 and len(gt_pairs) >= 2:
                    cont = compute_visual_continuity_cosine(
                        gold_cap["frame_embeddings"], gold_cap["timestamps_sec"], ps_pairs, gt_pairs
                    )
                    if cont is not None:
                        continuity_deltas.append(cont["delta_pred_minus_gt"])
                        if not fc_mono:
                            continuity_missed_deltas.append(cont["delta_pred_minus_gt"])

            ev_misses = 0
            ev_tious_q: list[float] = []
            ev_dur_only_all = True
            ev_center_reloc_all = True
            for k, ev in enumerate(gt_events):
                total_events_vh1 += 1
                cid = str(ev["clause_id"])
                gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
                g_len = ge - gs
                sp = span_by_cid.get(cid)
                vs = ev_vis_info[k] if k < len(ev_vis_info) else {"valid": False}

                if sp is None or str(sp.get("status", "supported")).lower() == "missing":
                    ev_misses += 1
                    ev_flags["missing_event"] += 1
                    ev_tious_q.append(0.0)
                    all_tious_e2e.append(0.0)
                    ev_dur_only_all = False
                    ev_center_reloc_all = False
                    continue

                ps, pe = float(sp["start_sec"]), float(sp["end_sec"])
                ef = classify_event_failure(ps, pe, gs, ge, dur)
                ev_tious_q.append(ef["tiou"])
                all_tious_e2e.append(ef["tiou"])
                if not ef["dur_only_ok"]:
                    ev_dur_only_all = False
                if not ef["center_reloc_ok"]:
                    ev_center_reloc_all = False

                if ef["hit"]:
                    ev_hit_vh1 += 1
                    ev_hit_e2e += 1
                    q_ev_hits += 1
                else:
                    ev_misses += 1
                    for flag in (
                        "near_miss_03_05", "region_miss_lt03", "over_gt2x", "over_125_2x",
                        "under_lt05x", "under_05_08x", "center_outside_gt",
                        "start_displaced", "end_displaced", "boundary_displaced",
                    ):
                        if ef[flag]:
                            ev_flags[flag] += 1
                    if g_len < 5.0:
                        ev_flags["short_lt5s_miss"] += 1
                    if (g_len / dur) < 0.10:
                        ev_flags["rel_lt10pct_miss"] += 1
                    if vs.get("valid"):
                        if vs["weak_visual_repr"]:
                            ev_flags["missed_ev_weak_visual_repr"] += 1
                            _add_ex("weak_visual_representation", {
                                "query_id": qid, "clause_id": cid, "tiou": ef["tiou"],
                                "snr_z": vs["snr_z"], "max_margin": vs["max_margin"],
                                "gt_span": [round(gs, 2), round(ge, 2)], "pred_span": [round(ps, 2), round(pe, 2)],
                            })
                        elif vs["top5_peak_in_gt"]:
                            ev_flags["missed_ev_has_top5_visual_peak"] += 1
                        if vs["strong_distractor"]:
                            ev_flags["missed_ev_strong_distractor"] += 1

                # Event-level stratifications
                ed_b = "<5s" if g_len < 5.0 else ("5-15s" if g_len < 15.0 else ("15-30s" if g_len < 30.0 else ">=30s"))
                rd = g_len / dur
                rd_b = "<0.10" if rd < 0.10 else ("0.10-0.25" if rd < 0.25 else ("0.25-0.45" if rd < 0.45 else ">=0.45"))
                pos_b = "first" if k == 0 else ("last" if k == k_gt - 1 else "middle")
                for axis, bkey in (("event_duration", ed_b), ("rel_event_duration", rd_b), ("event_position", pos_b)):
                    eb = ev_strata[axis][bkey]
                    eb["n"] += 1
                    if ef["hit"]:
                        eb["hit"] += 1
                    if ef["over_gt2x"]:
                        eb["over_gt2x"] += 1
                    if ef["center_outside_gt"]:
                        eb["center_out"] += 1
                    if vs.get("valid") and vs["weak_visual_repr"]:
                        eb["weak_vis"] += 1

            # Mutually exclusive query bucket + oracle headroom
            min_tiou_q = min(ev_tious_q) if ev_tious_q else 0.0
            if ev_misses == 0:
                if fc_strict:
                    q_buckets["strict_fc_hit"] += 1
                elif fc_mono:
                    q_buckets["fc_hit_mono_only"] += 1
                    mono_only_ov_secs.extend(ord_d["overlap_secs"])
                    mono_only_ov_fracs.extend(ord_d["overlap_fracs"])
                    _add_ex("mono_vs_strict_overlap", {
                        "query_id": qid, "k_gt": k_gt,
                        "overlap_pairs": ord_d["disjoint_strict_only_overlap_pairs"],
                        "max_overlap_sec": round(max(ord_d["overlap_secs"], default=0.0), 2),
                    })
                else:
                    q_buckets["all_ev_ok_mono_order_fail"] += 1
                    _add_ex("mono_order_fail", {
                        "query_id": qid, "k_gt": k_gt,
                        "mono_fail_pairs": ord_d["disjoint_mono_fail_pairs"],
                        "reversed_pairs": ord_d["disjoint_reversed_pairs"],
                    })
            elif ev_misses == 1:
                if min_tiou_q >= 0.3:
                    q_buckets["correct_vid_1ev_near_miss"] += 1
                    _add_ex("one_event_near_miss", {
                        "query_id": qid, "k_gt": k_gt, "min_tiou": round(min_tiou_q, 4),
                    })
                else:
                    q_buckets["correct_vid_1ev_region_miss"] += 1
                    _add_ex("one_event_region_miss", {
                        "query_id": qid, "k_gt": k_gt, "min_tiou": round(min_tiou_q, 4),
                    })
            else:
                q_buckets["correct_vid_ge2ev_miss"] += 1
                _add_ex("ge2_events_miss", {
                    "query_id": qid, "k_gt": k_gt, "n_missed": ev_misses, "mean_tiou": round(float(np.mean(ev_tious_q)), 4),
                })

            if ev_misses <= 1 and (fc_mono or (ord_d["disjoint_mono_fail_pairs"] == 0)):
                weak1_hits += 1
            if ev_misses <= 2 and (fc_mono or (ord_d["disjoint_mono_fail_pairs"] == 0)):
                weak2_hits += 1
            if ev_dur_only_all and ord_d["disjoint_mono_fail_pairs"] == 0:
                dur_only_q_hits += 1
            if ev_center_reloc_all and ord_d["disjoint_mono_fail_pairs"] == 0:
                center_reloc_q_hits += 1

        # Query-level stratifications
        oa = ocr_asr_map.get(gv, {"has_ocr": False, "has_asr": False, "ocr_token_overlap": 0.0})
        ocr_b = (
            "ocr_and_asr" if (oa["has_ocr"] and oa["has_asr"])
            else ("ocr_only" if oa["has_ocr"] else ("asr_only" if oa["has_asr"] else "neither"))
        )
        ocr_cue_b = (
            "ocr_and_asr_cue" if (ling["has_ocr_cue"] and ling["has_asr_cue"])
            else ("ocr_cue" if ling["has_ocr_cue"] else ("asr_cue" if ling["has_asr_cue"] else "visual_only"))
        )
        conc_b = "has_concurrent_gt" if ling["gt_concurrent_pairs"] > 0 else "strictly_disjoint_gt"
        pron_b = "has_later_pronoun" if ling["later_clause_pronouns"] > 0 else "no_later_pronoun"
        k_b = _exact_length_bucket(k_gt)

        for axis, bkey in (
            ("exact_k", k_b),
            ("query_length_tokens", ling["tok_bucket"]),
            ("entity_count", ling["entity_bucket"]),
            ("temporal_relation_complexity", ling["rel_complexity"]),
            ("gt_concurrency", conc_b),
            ("pronoun_coref", pron_b),
            ("ocr_asr_db_presence", ocr_b),
            ("ocr_asr_query_cue", ocr_cue_b),
            ("language", "en"),
        ):
            sb = strata[axis][bkey]
            sb["n"] += 1
            sb["vh1"] += int(vh1)
            sb["fc_mono"] += int(fc_mono)
            sb["fc_strict"] += int(fc_strict)
            sb["ev_tot"] += k_gt
            sb["ev_hit"] += q_ev_hits
            sb["k_sum"] += k_gt

        per_query_rows.append({
            "query_id": qid,
            "vh1": vh1,
            "fc_mono": fc_mono,
            "fc_strict": fc_strict,
            "ev_tot": k_gt,
            "ev_hit": q_ev_hits,
        })

    # Second pass: Visual ambiguity tertiles (computed from GT-free peak_gap_z!)
    if peak_gap_z_by_qid:
        vals = sorted(peak_gap_z_by_qid.values())
        t1 = float(np.quantile(vals, 1.0 / 3.0))
        t2 = float(np.quantile(vals, 2.0 / 3.0))
        for pq in per_query_rows:
            qid = pq["query_id"]
            if qid not in peak_gap_z_by_qid:
                bkey = "uncaptured"
            else:
                z = peak_gap_z_by_qid[qid]
                bkey = "high_ambiguity_low_gap" if z <= t1 else ("medium_ambiguity" if z <= t2 else "low_ambiguity_high_gap")
            sb = strata["visual_ambiguity"][bkey]
            sb["n"] += 1
            sb["vh1"] += int(pq["vh1"])
            sb["fc_mono"] += int(pq["fc_mono"])
            sb["fc_strict"] += int(pq["fc_strict"])
            sb["ev_tot"] += pq["ev_tot"]
            sb["ev_hit"] += pq["ev_hit"]
            sb["k_sum"] += pq["ev_tot"]

    # Format stratifications
    fmt_strata: dict[str, dict[str, Any]] = {}
    for axis, buckets in strata.items():
        fmt_strata[axis] = {}
        for bk, v in sorted(buckets.items()):
            n = max(1, v["n"])
            ev_t = max(1, v["ev_tot"])
            fmt_strata[axis][bk] = {
                "n": v["n"],
                "vh1": v["vh1"],
                "vh1_rate": round(v["vh1"] / n, 4),
                "fc_mono": v["fc_mono"],
                "fc_mono_rate": round(v["fc_mono"] / n, 4),
                "fc_strict": v["fc_strict"],
                "fc_strict_rate": round(v["fc_strict"] / n, 4),
                "pe05_e2e_rate": round(v["ev_hit"] / ev_t, 4),
                "mean_k": round(v["k_sum"] / n, 2),
            }

    fmt_ev_strata: dict[str, dict[str, Any]] = {}
    for axis, buckets in ev_strata.items():
        fmt_ev_strata[axis] = {}
        for bk, v in sorted(buckets.items()):
            n = max(1, v["n"])
            fmt_ev_strata[axis][bk] = {
                **v,
                "hit_rate": round(v["hit"] / n, 4),
                "over_gt2x_rate": round(v["over_gt2x"] / n, 4),
                "center_out_rate": round(v["center_out"] / n, 4),
                "weak_vis_rate": round(v["weak_vis"] / n, 4),
            }

    bb_summary: dict[str, Any] = {}
    for bn, st in sorted(bb_stats.items()):
        n = max(1, st["n"])
        bb_summary[bn] = {
            "events": st["n"],
            "mean_max_margin": round(float(np.mean(st["margins"])), 5),
            "mean_snr_z": round(float(np.mean(st["snr_z"])), 4),
            "top1_peak_in_gt_rate": round(st["top1_in_gt"] / n, 4),
            "top5_peak_in_gt_rate": round(st["top5_in_gt"] / n, 4),
            "weak_repr_rate": round(st["weak"] / n, 4),
        }

    # Sanity assertion on mutually exclusive query buckets
    assert sum(q_buckets.values()) == n_q, f"Bucket sum {sum(q_buckets.values())} != {n_q}"

    total_mono_failures = n_q - fc_mono_hits
    total_strict_failures = n_q - fc_strict_hits
    n_vh1 = r1_hits
    n_missed_ev_vh1 = total_events_vh1 - ev_hit_vh1

    # Conditional rates
    cond_fc_mono = fc_mono_hits / max(1, n_vh1)
    cond_fc_strict = fc_strict_hits / max(1, n_vh1)

    # Headroom upper bounds (percentage points on N=200)
    headroom = {
        "fc_mono_current": round(fc_mono_hits / max(1, n_q), 4),
        "fc_strict_current": round(fc_strict_hits / max(1, n_q), 4),
        "retrieval_upper_bound_fc_mono_pp": round(100.0 * (n_q - n_vh1) / max(1, n_q), 2),
        "retrieval_realistic_cond_fc_mono_pp": round(100.0 * ((n_q - n_vh1) * cond_fc_mono) / max(1, n_q), 2),
        "retrieval_pure_rerank_fc_mono_pp": round(100.0 * rerank_agg["demoted_but_gold_chain_fc_hit"] / max(1, n_q), 2),
        "retrieval_pure_rerank_strict_pp": round(100.0 * rerank_agg["demoted_but_gold_chain_strict_hit"] / max(1, n_q), 2),
        "ordering_mono_to_strict_gap_pp": round(100.0 * q_buckets["fc_hit_mono_only"] / max(1, n_q), 2),
        "ordering_all_ev_ok_mono_fail_pp": round(100.0 * q_buckets["all_ev_ok_mono_order_fail"] / max(1, n_q), 2),
        "weak1_oracle_gain_fc_mono_pp": round(100.0 * (weak1_hits - fc_mono_hits) / max(1, n_q), 2),
        "weak2_oracle_gain_fc_mono_pp": round(100.0 * (weak2_hits - fc_mono_hits) / max(1, n_q), 2),
        "dur_only_oracle_gain_fc_mono_pp": round(100.0 * (dur_only_q_hits - fc_mono_hits) / max(1, n_q), 2),
        "center_reloc_fixed_dur_oracle_gain_fc_mono_pp": round(100.0 * (center_reloc_q_hits - fc_mono_hits) / max(1, n_q), 2),
        "joint_center_and_dur_oracle_gain_fc_mono_pp": round(100.0 * (n_vh1 - fc_mono_hits) / max(1, n_q), 2),
        "decomp_k_mismatch_upper_pp": round(100.0 * q_ling_agg["k_mismatch_decomp"] / max(1, n_q), 2),
    }

    return {
        "arm_name": arm_name,
        "n_queries": n_q,
        "n_events": total_events_all,
        "retrieval": {
            "r_at_1": round(r1_hits / max(1, n_q), 4),
            "r_at_5": round(r5_hits / max(1, n_q), 4),
            "r_at_10": round(r10_hits / max(1, n_q), 4),
            "r_at_20": round(r20_hits / max(1, n_q), 4),
            "vh1_hits": r1_hits,
            "vh1_miss": n_q - r1_hits,
            "outside_top20": n_q - r20_hits,
            "conditional_fc_mono_given_vh1": round(cond_fc_mono, 4),
            "conditional_fc_strict_given_vh1": round(cond_fc_strict, 4),
        },
        "overall_metrics": {
            "fc_mono_hits": fc_mono_hits,
            "fc_mono_rate": round(fc_mono_hits / max(1, n_q), 4),
            "fc_strict_hits": fc_strict_hits,
            "fc_strict_rate": round(fc_strict_hits / max(1, n_q), 4),
            "total_mono_failures": total_mono_failures,
            "total_strict_failures": total_strict_failures,
            "pe05_e2e_rate": round(ev_hit_e2e / max(1, total_events_all), 4),
            "pe05_vh1_rate": round(ev_hit_vh1 / max(1, total_events_vh1), 4),
            "e2e_mean_tiou": round(float(np.mean(all_tious_e2e)) if all_tious_e2e else 0.0, 4),
        },
        "mutually_exclusive_buckets": dict(q_buckets),
        "headroom_pp": headroom,
        "query_parsing_and_entities": dict(q_ling_agg),
        "reranking": {
            **dict(rerank_agg),
            "demoted_gold_ranks": sorted(rerank_gold_ranks),
        },
        "event_boundary_failures_vh1": {
            "events_vh1_total": total_events_vh1,
            "events_vh1_missed": n_missed_ev_vh1,
            **dict(ev_flags),
        },
        "temporal_ordering_and_consistency": {
            **dict(ord_agg),
            "duplicate_span_queries": dup_span_queries,
            "adjacent_merge_queries": adj_merge_queries,
            "mono_only_overlap_sec_median": round(float(np.median(mono_only_ov_secs)) if mono_only_ov_secs else 0.0, 3),
            "mono_only_overlap_sec_p90": round(float(np.quantile(mono_only_ov_secs, 0.9)) if mono_only_ov_secs else 0.0, 3),
            "mono_only_overlap_frac_median": round(float(np.median(mono_only_ov_fracs)) if mono_only_ov_fracs else 0.0, 3),
            "continuity_cos_delta_all_mean": round(float(np.mean(continuity_deltas)) if continuity_deltas else 0.0, 4),
            "continuity_cos_delta_missed_mean": round(float(np.mean(continuity_missed_deltas)) if continuity_missed_deltas else 0.0, 4),
        },
        "temporal_resolution_limits": {
            "gt_dur_lt_2dt_48f": res_48_lt2dt,
            "gt_dur_lt_2dt_128f": res_128_lt2dt,
        },
        "visual_representation": {
            **dict(vis_agg),
            "per_backbone": bb_summary,
        },
        "oracle_ceilings_queries": {
            "weak1_oracle_hits": weak1_hits,
            "weak2_oracle_hits": weak2_hits,
            "dur_only_oracle_hits": dur_only_q_hits,
            "center_reloc_oracle_hits": center_reloc_q_hits,
        },
        "stratification_queries": fmt_strata,
        "stratification_events_vh1": fmt_ev_strata,
        "case_examples": dict(examples),
    }


def _summarize_multilingual_v2(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"available": True, "source": str(path)}
    for split_key in ("dev_split_128q", "independent_split_192q"):
        if split_key not in data:
            continue
        sp = data[split_key]
        out[split_key] = {}
        for pipe_key in ("pipeline_a_flat", "pipeline_be_struct"):
            if pipe_key not in sp:
                continue
            pv = sp[pipe_key]
            out[split_key][pipe_key] = {
                k: pv.get(k)
                for k in (
                    "n_queries", "lang_detect_acc", "event_count_acc", "k_ok", "k_tot",
                    "metamorphic_groups_total", "metamorphic_k_consistent_groups",
                    "metamorphic_k_consistency", "relation_acc", "simultaneous_rel_acc",
                    "before_after_order_ok", "before_after_order_tot", "before_after_order_acc",
                    "literal_acc", "negation_acc",
                )
            }
            out[split_key][pipe_key]["sample_failures"] = [
                {
                    "id": s.get("id"),
                    "expected_k": s.get("expected_k"),
                    "parsed_k": s.get("parsed_k"),
                    "relations": s.get("relations"),
                    "original": s.get("original"),
                    "translated": s.get("translated"),
                }
                for s in (pv.get("sample_outputs") or [])
                if s.get("expected_k") and not (s["expected_k"][0] <= s.get("parsed_k", -1) <= s["expected_k"][1])
            ][:8]
    return out


def _summarize_evidence_v2(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    methods = data.get("stage2_oof_visual_ood_methods") or {}
    return {
        "available": True,
        "source": str(path),
        "dataset": data.get("dataset"),
        "stage1_literal_gate": data.get("stage1_literal_gate"),
        "surface_baselines_ov320_confound": data.get("surface_baselines_ov320"),
        "stage2_methods": {
            k: {
                "auroc": v.get("auroc"),
                "auprc": v.get("auprc"),
                "brier": v.get("brier"),
                "ece": v.get("ece"),
                "nll": v.get("nll"),
                "false_abstention_at_050": (v.get("at_thresh_050") or {}).get("answerable_false_abstention"),
            }
            for k, v in methods.items()
        },
    }


def _build_ranked_bottleneck_table(r0: Mapping[str, Any], v5g: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Build ranked bottleneck summary sorted by recoverable FC@1 / Strict FC@1 headroom on R0_e2e."""
    n_q = max(1, int(r0["n_queries"]))
    n_fail = max(1, int(r0["overall_metrics"]["total_mono_failures"]))
    n_strict_fail = max(1, int(r0["overall_metrics"]["total_strict_failures"]))
    b = r0["mutually_exclusive_buckets"]
    ev = r0["event_boundary_failures_vh1"]
    hr = r0["headroom_pp"]
    rr = r0["reranking"]
    ql = r0["query_parsing_and_entities"]
    vis = r0["visual_representation"]
    ord_c = r0["temporal_ordering_and_consistency"]
    ex = r0["case_examples"]

    def _ids(key: str) -> list[str]:
        return [str(x.get("query_id")) for x in (ex.get(key) or [])[:3] if x.get("query_id")]

    rows = [
        {
            "rank": 1,
            "failure_mode": "Center displacement & multi-event localization (>=2 ev miss / wrong region)",
            "share_of_fc_failures_pct": round(100.0 * (b.get("correct_vid_ge2ev_miss", 0) + b.get("correct_vid_1ev_region_miss", 0)) / n_fail, 1),
            "count": f"{b.get('correct_vid_ge2ev_miss', 0)} (>=2ev) + {b.get('correct_vid_1ev_region_miss', 0)} (1ev<0.3) = {b.get('correct_vid_ge2ev_miss', 0) + b.get('correct_vid_1ev_region_miss', 0)}/{n_q}q; {ev.get('center_outside_gt', 0)}/{ev.get('events_vh1_missed', 0)} ev center_out",
            "recoverable_fc1_headroom_pp": f"+{hr['joint_center_and_dur_oracle_gain_fc_mono_pp']:.2f}pp (joint center+dur oracle) / +{hr['center_reloc_fixed_dur_oracle_gain_fc_mono_pp']:.2f}pp (fixed-dur center shift only) / +{hr['weak2_oracle_gain_fc_mono_pp']:.2f}pp (weak-2 oracle)",
            "recoverable_strict_headroom_pp": "Up to +60–83pp ceiling (co-moves with localization)",
            "primary_root_cause": "VPG 3-seed bị temporal position bias (middle=50% vs first=76%) và dịch tâm sang vùng lân cận dù top-5 peak visual có mặt trong GT.",
            "best_track": "Track C / Track D",
            "example_qids": _ids("ge2_events_miss") or _ids("one_event_region_miss"),
        },
        {
            "rank": 2,
            "failure_mode": "Over-length / boundary displacement (1-ev near miss [0.3, 0.5) & >2x GT)",
            "share_of_fc_failures_pct": round(100.0 * b.get("correct_vid_1ev_near_miss", 0) / n_fail, 1),
            "count": f"{b.get('correct_vid_1ev_near_miss', 0)}/{n_q}q (1ev near miss); {ev.get('over_gt2x', 0)}/{ev.get('events_vh1_missed', 0)} ev >2x GT; {ev.get('boundary_displaced', 0)} ev boundary disp",
            "recoverable_fc1_headroom_pp": f"+{round(100.0 * b.get('correct_vid_1ev_near_miss', 0) / n_q, 2):.2f}pp (direct 1ev) / +{hr['dur_only_oracle_gain_fc_mono_pp']:.2f}pp (dur-only oracle)",
            "recoverable_strict_headroom_pp": f"+{round(100.0 * b.get('correct_vid_1ev_near_miss', 0) / n_q, 2):.2f}pp (and reduces overlap!)",
            "primary_root_cause": "Biên dự đoán hedge quá rộng cho sự kiện ngắn (<5s / <10% dur); duration-only chỉ sửa được 1 phần do tâm đã lệch.",
            "best_track": "Track C / Track D",
            "example_qids": _ids("one_event_near_miss"),
        },
        {
            "rank": 3,
            "failure_mode": "Temporal ordering — Strict non-overlap gap (Mono Hit -> Strict Fail)",
            "share_of_fc_failures_pct": round(100.0 * b.get("fc_hit_mono_only", 0) / n_strict_fail, 1),
            "share_denominator": "strict_failures",
            "count": f"{b.get('fc_hit_mono_only', 0)}/{n_q}q (Mono PASS, Strict FAIL); {ord_c.get('disjoint_strict_only_overlap_pairs', 0)} overlap pairs; median ov={ord_c.get('mono_only_overlap_sec_median', 0)}s",
            "recoverable_fc1_headroom_pp": "+0.00pp (đã hit FC@1 Mono)",
            "recoverable_strict_headroom_pp": f"+{hr['ordering_mono_to_strict_gap_pp']:.2f}pp (R0) / +{v5g['headroom_pp']['ordering_mono_to_strict_gap_pp']:.2f}pp (V5+G)" if v5g else f"+{hr['ordering_mono_to_strict_gap_pp']:.2f}pp",
            "primary_root_cause": "Span chồng lấn nhẹ giữa các sự kiện disjoint kế cận (đã giảm 42->34q nhờ V5 Strict Focal + Sinkhorn OT, còn 17.0pp gap).",
            "best_track": "Track C",
            "example_qids": _ids("mono_vs_strict_overlap"),
        },
        {
            "rank": 4,
            "failure_mode": "Visual representation weakness & distractor dominance (weak curve SNR)",
            "share_of_fc_failures_pct": round(100.0 * ev.get("missed_ev_weak_visual_repr", 0) / max(1, ev.get("events_vh1_missed", 1)), 1),
            "share_denominator": "missed_events_vh1",
            "count": f"{ev.get('missed_ev_weak_visual_repr', 0)}/{ev.get('events_vh1_missed', 0)} missed ev weak SNR (<0.25 & max_in<max_out); {ev.get('missed_ev_strong_distractor', 0)} strong distractor",
            "recoverable_fc1_headroom_pp": "Unblocks non-retrievable spans (prerequisite for C/B)",
            "recoverable_strict_headroom_pp": "Unblocks strict localization on visually ambiguous events",
            "primary_root_cause": "Backbone fusion (PE-bigG + PE-L + SigLIP2) cho điểm cao hơn ở đoạn distractor lặp cảnh/nền so với GT thực.",
            "best_track": "Track D",
            "example_qids": _ids("weak_visual_representation"),
        },
        {
            "rank": 5,
            "failure_mode": "Candidate retrieval & reranking demotion (R@1 miss, gold in Top-20)",
            "share_of_fc_failures_pct": round(100.0 * r0["retrieval"]["vh1_miss"] / n_fail, 1),
            "count": f"{r0['retrieval']['vh1_miss']}/{n_q}q (R@1={r0['retrieval']['r_at_1']*100:.1f}%, R@5={r0['retrieval']['r_at_5']*100:.1f}%, R@20={r0['retrieval']['r_at_20']*100:.1f}%); pure rerank win={rr.get('demoted_but_gold_chain_fc_hit', 0)}q",
            "recoverable_fc1_headroom_pp": f"+{hr['retrieval_pure_rerank_fc_mono_pp']:.2f}pp (pure rerank) / +{hr['retrieval_realistic_cond_fc_mono_pp']:.2f}pp (cond R@1=100%) / +{hr['retrieval_upper_bound_fc_mono_pp']:.2f}pp (oracle)",
            "recoverable_strict_headroom_pp": f"+{hr['retrieval_pure_rerank_strict_pp']:.2f}pp (pure rerank)",
            "primary_root_cause": "Video đúng nằm Top-2..20 nhưng xếp sau video distractor; tuy nhiên nhiều ca ngay cả chuỗi của video vàng cũng trượt grounding.",
            "best_track": "Track D / Track B",
            "example_qids": _ids("reranking_pure_loss") or _ids("retrieval_miss_chain_also_miss"),
        },
        {
            "rank": 6,
            "failure_mode": "Cross-event consistency (identity confusion, adjacent merging, dup spans, concurrent split)",
            "share_of_fc_failures_pct": round(100.0 * (ord_c.get("adjacent_merge_queries", 0) + ord_c.get("duplicate_span_queries", 0)) / n_fail, 1),
            "count": f"{ord_c.get('event_identity_confusion_events', 0)} ev id-confusion; {ord_c.get('adjacent_merged_pairs', 0)} adj-merge pairs; {ord_c.get('concurrent_separated_pairs', 0)}/{ord_c.get('concurrent_pairs_total', 0)} conc separated; {ord_c.get('duplicate_span_pairs', 0)} dup pairs",
            "recoverable_fc1_headroom_pp": "Nested inside multi-event misses (especially K>=4, K>=6)",
            "recoverable_strict_headroom_pp": "Reduces false overlap / merges on adjacent events",
            "primary_root_cause": "Thiếu mô hình hóa liên sự kiện (entity/state continuity) và hard negatives hoán đổi sự kiện/đối tượng.",
            "best_track": "Track B / Track C",
            "example_qids": _ids("simultaneous_separated") or _ids("duplicate_span_collapse"),
        },
        {
            "rank": 7,
            "failure_mode": "Entity & coreference resolution (pronouns / multi-actor drift)",
            "share_of_fc_failures_pct": round(100.0 * ql.get("has_later_clause_pronoun", 0) / n_q, 1),
            "share_denominator": "all_200q_exposure",
            "count": f"{ql.get('has_later_clause_pronoun', 0)}/{n_q}q có đại từ ở mệnh đề k>0; {ql.get('has_multi_actor', 0)}/{n_q}q multi-actor; {ql.get('queries_with_entity_drift', 0)}/{n_q}q entity drift",
            "recoverable_fc1_headroom_pp": "Gián tiếp qua giải nghĩa mệnh đề k>0 trước encoder/VPG",
            "recoverable_strict_headroom_pp": "Giảm identity confusion ở video nhiều người",
            "primary_root_cause": "Mỗi mệnh đề được mã hóa độc lập sau split, mất tham chiếu đại từ (he/she/they/it) sang chủ thể ở e0.",
            "best_track": "Track A / Track B",
            "example_qids": [],
        },
        {
            "rank": 8,
            "failure_mode": "Query parsing, decomposition & VI translation loss",
            "share_of_fc_failures_pct": round(100.0 * ql.get("k_mismatch_decomp", 0) / n_fail, 1),
            "count": f"Tune 200q (EN): k_mismatch={ql.get('k_mismatch_decomp', 0)}/{n_q} ({100.0*ql.get('k_mismatch_decomp',0)/n_q:.1f}%), rel_simul_miss={ql.get('rel_simul_miss_pairs', 0)} pairs. OV320 VI flat-trans: 84.4% (dev) / 83.9% (ind) -> BE-struct: 99.2% / 99.0%",
            "recoverable_fc1_headroom_pp": f"+{hr['decomp_k_mismatch_upper_pp']:.2f}pp trên Tune EN; lớn trên VI/single-sentence tự nhiên",
            "recoverable_strict_headroom_pp": "Quan trọng cho câu đảo ngược (after/before) & đồng thời (while)",
            "primary_root_cause": "Tune 200q là annotation-style (. ) nên rule đạt 99.5% K-match; lỗi nằm ở quan hệ ngầm (simultaneous/reversed) và dịch phẳng tiếng Việt.",
            "best_track": "Track A",
            "example_qids": _ids("event_decomposition_mismatch"),
        },
        {
            "rank": 9,
            "failure_mode": "Evidence insufficiency / OCR / ASR / Temporal resolution limit (<2Δt)",
            "share_of_fc_failures_pct": round(100.0 * r0["temporal_resolution_limits"]["gt_dur_lt_2dt_128f"] / max(1, r0["n_events"]), 1),
            "share_denominator": "all_869_events",
            "count": f"res<2dt: {r0['temporal_resolution_limits']['gt_dur_lt_2dt_48f']} (48f) -> {r0['temporal_resolution_limits']['gt_dur_lt_2dt_128f']} (128f)/{r0['n_events']} ev; Phase 8 surface confound: period_auroc=1.0",
            "recoverable_fc1_headroom_pp": "Nhỏ trên Tune 200q (captions visual-heavy, ASR only 20/220 videos)",
            "recoverable_strict_headroom_pp": "Cải thiện sự kiện cực ngắn <3s qua dense adaptive sampling",
            "primary_root_cause": "Mật độ frame 128f đã giảm 2.8x thiếu độ phân giải; corpus ActivityNet ít ASR; Phase 8 chưa kiểm chứng sạch confound độ dài.",
            "best_track": "Track D",
            "example_qids": [],
        },
    ]
    return rows


def run_diagnostics(
    *,
    tune_manifest: Path = TUNE_MANIFEST,
    r0_preds: Path = R0_PREDS_PATH,
    v5g_preds: Path = V5G_PREDS_PATH,
    capture_pt: Path = AUDIT_RECAPTURE_PATH,
    ov320_path: Path = OV320_PATH,
    multilingual_v2_path: Path = MULTILINGUAL_V2_PATH,
    evidence_v2_path: Path = EVIDENCE_V2_PATH,
    corpus_db: Path = CORPUS_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    for p in (tune_manifest, r0_preds, v5g_preds, capture_pt, ov320_path):
        assert_permitted_split_path(p)

    manifest = json.loads(tune_manifest.read_text(encoding="utf-8"))
    caps = [r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
    by_qid = {str(r["query_id"]): r for r in caps}

    r0_data = json.loads(r0_preds.read_text(encoding="utf-8"))
    r0_qids = sorted(r0_data["preds"].keys())
    r0_gallery = {str(v) for v in r0_data["gallery"]}
    tune_records = [by_qid[q] for q in r0_qids]

    v5g_data = json.loads(v5g_preds.read_text(encoding="utf-8")) if v5g_preds.is_file() else None
    v5g_gallery = {str(v) for v in v5g_data["gallery"]} if v5g_data else set()

    # Load capture signals (CPU-only)
    captured = None
    if capture_pt.is_file():
        import torch
        payload = torch.load(str(capture_pt), map_location="cpu", weights_only=False)
        captured = payload.get("captured") or {}

    # OCR/ASR DB stats for Tune 200q videos
    queries_by_vid: dict[str, list[str]] = defaultdict(list)
    for r in tune_records:
        queries_by_vid[str(r["video_id"])].append(str(r.get("query_text") or ""))
    ocr_asr_info = _load_ocr_asr_stats(corpus_db, sorted(r0_gallery), queries_by_vid)
    ocr_asr_map = ocr_asr_info["per_video"]

    r0_summary = _summarize_model_arm("R0_e2e_vpg_v4_rl", tune_records, r0_data["preds"], r0_gallery, captured, ocr_asr_map)
    v5g_summary = (
        _summarize_model_arm("V5_plus_G_e2e_sinkhorn_ot", tune_records, v5g_data["preds"], v5g_gallery, captured, ocr_asr_map)
        if v5g_data is not None else None
    )

    ov320_summary = _evaluate_ov320_parsing_only(ov320_path)
    multilingual_summary = _summarize_multilingual_v2(multilingual_v2_path)
    evidence_summary = _summarize_evidence_v2(evidence_v2_path)
    ranked_table = _build_ranked_bottleneck_table(r0_summary, v5g_summary)

    # DB summary across the 200 Tune gold videos
    gold_vids = {str(r["video_id"]) for r in tune_records}
    db_tune_summary = {
        "db_available": ocr_asr_info["db_available"],
        "tune_gold_videos": len(gold_vids),
        "gold_videos_with_ocr": sum(1 for v in gold_vids if ocr_asr_map.get(v, {}).get("has_ocr")),
        "gold_videos_with_asr": sum(1 for v in gold_vids if ocr_asr_map.get(v, {}).get("has_asr")),
        "gallery_videos": len(r0_gallery),
        "gallery_videos_with_ocr": sum(1 for v in r0_gallery if ocr_asr_map.get(v, {}).get("has_ocr")),
        "gallery_videos_with_asr": sum(1 for v in r0_gallery if ocr_asr_map.get(v, {}).get("has_asr")),
    }

    report: dict[str, Any] = {
        "provenance": {
            **_git_provenance(),
            "seed": DEFAULT_SEED,
            "device": "cpu_only",
            "split": "Tune 200q ActivityNet Captions (+ open_vocab_robustness_320.json parsing only)",
            "zero_leakage_note": "Valid-Confirm, Test, fresh_test, tvr_val, val_2 NOT accessed.",
            "artifacts": {
                "tune_manifest": str(tune_manifest),
                "r0_preds": str(r0_preds),
                "r0_preds_sha256": _file_sha256(r0_preds),
                "v5g_preds": str(v5g_preds) if v5g_preds.is_file() else None,
                "v5g_preds_sha256": _file_sha256(v5g_preds) if v5g_preds.is_file() else None,
                "capture_pt": str(capture_pt) if capture_pt.is_file() else None,
                "ov320": str(ov320_path),
            },
        },
        "ranked_bottleneck_table": ranked_table,
        "arms": {
            "R0_e2e": r0_summary,
            **({"V5_plus_G_e2e": v5g_summary} if v5g_summary is not None else {}),
        },
        "ocr_asr_db_summary": db_tune_summary,
        "ov320_direct_parsing": ov320_summary,
        "multilingual_v2_translation": multilingual_summary,
        "evidence_reliability_v2": evidence_summary,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "core_bottleneck_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="VIDENTRA Core Bottleneck Diagnostic (CPU-only, Zero-Leakage)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    report = run_diagnostics(out_dir=args.out_dir)
    r0 = report["arms"]["R0_e2e"]
    v5g = report["arms"].get("V5_plus_G_e2e")
    print(f"Wrote {args.out_dir / 'core_bottleneck_report.json'}")
    print(f"R0_e2e: VH@1={r0['retrieval']['r_at_1']*100:.2f}% FC@1={r0['overall_metrics']['fc_mono_rate']*100:.2f}% Strict={r0['overall_metrics']['fc_strict_rate']*100:.2f}% PE@0.5={r0['overall_metrics']['pe05_e2e_rate']*100:.2f}%")
    if v5g:
        print(f"V5+G:   VH@1={v5g['retrieval']['r_at_1']*100:.2f}% FC@1={v5g['overall_metrics']['fc_mono_rate']*100:.2f}% Strict={v5g['overall_metrics']['fc_strict_rate']*100:.2f}% PE@0.5={v5g['overall_metrics']['pe05_e2e_rate']*100:.2f}%")
    print(f"OV320 direct rules: {report['ov320_direct_parsing']['by_lang']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
