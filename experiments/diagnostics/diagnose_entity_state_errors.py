"""User Addendum Step 1: Entity Consistency, Object State Transition & Evidence Coverage Audit.

CPU-only, strictly Zero-Leakage (`Tune 200q` ONLY — NEVER touches `valid_confirm`, `test`,
`fresh_test`, `tvr_val`, or `val_2`).

SCIENTIFIC INTEGRITY:
- ActivityNet Captions / Tune 200q does NOT contain human ground-truth entity track IDs
  or object-state labels.
- Ground-truth outcome metrics (`FC@1`, `Strict FC@1`, `PE@0.5`, `id_confusion`, `adj_merge`,
  `dup_span`, `concurrent_separated`) come ONLY from the official evaluator on frozen outputs.
- Entity continuity, actor-swap risk, occlusion/re-appearance, and Pre->Post state-change
  signals are strictly tagged as **PROXY DIAGNOSTICS** and NEVER conflated with GT labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from typing import Any, Mapping, Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np

from videntra.evaluation.chain_diagnostics import (
    assert_permitted_split_path,
    compute_chain_ordering_diagnostics,
)
from videntra.evaluation.multievent_evaluator import (
    _normalize_query_prediction,
    compute_tiou,
    evaluate_activitynet_full_chain,
)
from videntra.evaluation.provenance import atomic_write_json
from videntra.query.relation_graph import build_query_relation_graph
from videntra.query.rules import extract_object_requirements

TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
R0_PREDS_PATH = Path("work/experiments/codex_review_48317ec/R0_e2e/preds.json")
V5G_PREDS_PATH = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json")
AUDIT_RECAPTURE_PATH = Path("work/experiments/audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt")
CORPUS_DB_PATH = Path("data/processed/catalog/corpus_metadata.db")
DEFAULT_OUT_DIR = Path("work/experiments/entity_state_audit_20261221")
DEFAULT_SEED = 20261213

_PRONOUN_RE = re.compile(
    r"\b(he|she|they|him|her|them|his|hers|their|theirs|it|its|himself|herself|themselves)\b",
    re.IGNORECASE,
)
_MULTI_ACTOR_RE = re.compile(
    r"\b(another|other|others|two|three|four|couple|pair|both|group|team|crowd|people|men|women|"
    r"children|kids|boys|girls|friends|each other|together|second|opponent|partner)\b",
    re.IGNORECASE,
)
_OCCLUSION_CUE_RE = re.compile(
    r"\b(disappear\w*|reappear\w*|returns?|comes? back|walks? away|leaves?|exits?|enters?|hides?|"
    r"behind|inside|out of sight|off[- ]screen|back into|again|away from)\b",
    re.IGNORECASE,
)

# Lexical state-transition verb families (proxy detector — NOT human state labels!)
STATE_TRANSITION_PATTERNS: dict[str, re.Pattern[str]] = {
    "open_close": re.compile(r"\b(open\w*|clos\w*|shut\w*|unfasten\w*|lid|cap|uncap\w*|zip\w*|unzip\w*)\b", re.I),
    "pick_put": re.compile(r"\b(pick\w*\s+up|put\w*\s+down|set\w*\s+down|grab\w*|lift\w*|drop\w*|plac\w*|hold\w*)\b", re.I),
    "pour_fill_drink": re.compile(r"\b(pour\w*|fill\w*|empty\w*|drink\w*|spill\w*|sip\w*|refill\w*)\b", re.I),
    "cut_transform": re.compile(r"\b(cut\w*|chop\w*|slic\w*|peel\w*|dice\w*|shred\w*|break\w*|crush\w*|tear\w*|ripp?\w*)\b", re.I),
    "cook_heat": re.compile(r"\b(cook\w*|bak\w*|fry\w*|boil\w*|grill\w*|roast\w*|mix\w*|stir\w*|blend\w*|melt\w*)\b", re.I),
    "wear_remove": re.compile(r"\b(put\w*\s+on|take\w*\s+off|remov\w*|wear\w*|dress\w*|undress\w*)\b", re.I),
    "posture_move": re.compile(r"\b(sit\w*\s+down|stand\w*\s+up|lie\w*\s+down|get\w*\s+up|kneel\w*|fall\w*|rise\w*|jump\w*)\b", re.I),
    "enter_exit": re.compile(r"\b(enter\w*|exit\w*|arriv\w*|leav\w*|get\w*\s+in|get\w*\s+out|step\w*\s+in|step\w*\s+out)\b", re.I),
    "clean_wash_dry": re.compile(r"\b(wash\w*|clean\w*|wip\w*|dry\w*|dries|rinse\w*|scrub\w*|sweep\w*|vacuum\w*|mop\w*)\b", re.I),
    "attach_build": re.compile(r"\b(attach\w*|detach\w*|tie\w*|untie\w*|fold\w*|unfold\w*|pack\w*|unpack\w*|build\w*|assemble\w*|wrap\w*|unwrap\w*|cover\w*|uncover\w*)\b", re.I),
    "toggle_power": re.compile(r"\b(turn\w*\s+on|turn\w*\s+off|switch\w*\s+on|switch\w*\s+off|light\w*|extinguish\w*|start\w*|stop\w*)\b", re.I),
    "transfer_give": re.compile(r"\b(giv\w*|hand\w*|pass\w*|tak\w*|receiv\w*|throw\w*|catch\w*|caught|deliver\w*)\b", re.I),
}
_CONTRASTIVE_STATE_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (re.compile(r"\bopen\w*\b", re.I), re.compile(r"\bclos\w*|shut\w*\b", re.I), "open<->close"),
    (re.compile(r"\bpick\w*\s+up|grab\w*|lift\w*\b", re.I), re.compile(r"\bput\w*\s+down|set\w*\s+down|drop\w*\b", re.I), "pick<->put"),
    (re.compile(r"\bfill\w*|pour\w*\b", re.I), re.compile(r"\bempty\w*|drink\w*\b", re.I), "fill/pour<->empty/drink"),
    (re.compile(r"\bsit\w*\b", re.I), re.compile(r"\bstand\w*\b", re.I), "sit<->stand"),
    (re.compile(r"\benter\w*|get\w*\s+in\b", re.I), re.compile(r"\bexit\w*|leav\w*|get\w*\s+out\b", re.I), "enter<->exit"),
    (re.compile(r"\bwash\w*|rinse\w*|wet\w*\b", re.I), re.compile(r"\bdry\w*|dries|wip\w*\b", re.I), "wash<->dry"),
    (re.compile(r"\bput\w*\s+on\b", re.I), re.compile(r"\btake\w*\s+off|remov\w*\b", re.I), "put_on<->take_off"),
    (re.compile(r"\bturn\w*\s+on|start\w*\b", re.I), re.compile(r"\bturn\w*\s+off|stop\w*\b", re.I), "on<->off"),
)


def classify_entity_consistency_proxy(query_text: str, clause_texts: Sequence[str]) -> dict[str, Any]:
    """Classify multi-event entity consistency cues using Gq-Lite + lexical rules (PROXY ONLY)."""
    gq = build_query_relation_graph(query_text)
    same_entity_edges = [e for e in gq.edges if e.family == "coreference" and e.rel == "same_entity"]
    ambig_coref_edges = [e for e in gq.edges if "ambiguous_coref" in (e.uncertainty_flags or ())]
    repeat_edges = [e for e in gq.edges if e.family == "repeated" or e.rel == "repeat_of"]
    later_pronouns = sum(1 for c in clause_texts[1:] if _PRONOUN_RE.search(c))
    has_multi_actor = bool(_MULTI_ACTOR_RE.search(query_text))
    has_occlusion_cue = bool(_OCCLUSION_CUE_RE.search(query_text))

    # Shared COCO object classes across >=2 distinct clauses
    obj_clause_hits: Counter[str] = Counter()
    for c in clause_texts:
        cls_seen = {
            str(r.get("class_name") or "").lower()
            for r in extract_object_requirements(c)
            if str(r.get("class_name") or "").lower() not in ("", "person")
        }
        for cls in cls_seen:
            obj_clause_hits[cls] += 1
    shared_objects = sorted(k for k, v in obj_clause_hits.items() if v >= 2)

    # Actor-swap confusion risk proxy: multi-actor AND >=2 events AND (pronoun or repeat or shared object)
    actor_swap_risk = bool(has_multi_actor and len(clause_texts) >= 2 and (later_pronouns > 0 or bool(repeat_edges) or bool(same_entity_edges)))
    has_entity_continuity_cue = bool(same_entity_edges or later_pronouns > 0 or shared_objects or repeat_edges)

    return {
        "n_gq_entities": len(gq.entities),
        "n_same_entity_edges": len(same_entity_edges),
        "n_ambig_coref_edges": len(ambig_coref_edges),
        "n_repeat_edges": len(repeat_edges),
        "later_clause_pronouns": later_pronouns,
        "has_multi_actor": has_multi_actor,
        "has_occlusion_cue": has_occlusion_cue,
        "shared_objects": shared_objects,
        "has_shared_object": bool(shared_objects),
        "actor_swap_risk_proxy": actor_swap_risk,
        "has_entity_continuity_cue": has_entity_continuity_cue,
    }


def classify_state_transition_proxy(query_text: str, clause_texts: Sequence[str]) -> dict[str, Any]:
    """Detect explicit lexical state-transition predicates/contrastive pairs (PROXY ONLY)."""
    matched_families: list[str] = []
    for fam, pat in STATE_TRANSITION_PATTERNS.items():
        if pat.search(query_text):
            matched_families.append(fam)
    clauses_with_state = sum(
        1 for c in clause_texts if any(pat.search(c) for pat in STATE_TRANSITION_PATTERNS.values())
    )
    contrastive_pairs: list[str] = []
    for p_a, p_b, label in _CONTRASTIVE_STATE_PAIRS:
        if p_a.search(query_text) and p_b.search(query_text):
            contrastive_pairs.append(label)

    # Cross-event state chain proxy: >=2 clauses carry state-change verbs OR explicit contrastive pair
    is_cross_event_state = bool(clauses_with_state >= 2 or contrastive_pairs)
    return {
        "matched_families": matched_families,
        "has_any_state_cue": bool(matched_families),
        "clauses_with_state_cue": clauses_with_state,
        "contrastive_pairs": contrastive_pairs,
        "is_cross_event_state_proxy": is_cross_event_state,
    }


def compute_pre_post_visual_delta(
    frame_embeddings: np.ndarray,
    timestamps_sec: np.ndarray,
    start_sec: float,
    end_sec: float,
    duration_sec: float,
) -> dict[str, float] | None:
    """Measure intra-event Pre->Post visual state delta (`1 - cos(v_pre, v_post)`), PROXY ONLY."""
    fe = np.asarray(frame_embeddings, dtype=np.float32)
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if fe.ndim != 2 or fe.shape[0] != ts.size or fe.shape[0] < 3:
        return None
    dur = max(1e-3, float(duration_sec))
    span_len = max(1e-3, float(end_sec) - float(start_sec))
    ctx = float(np.clip(0.25 * span_len, 0.02 * dur, 0.12 * dur))
    pre_mask = (ts >= start_sec - ctx) & (ts < start_sec)
    post_mask = (ts > end_sec) & (ts <= end_sec + ctx)
    if not np.any(pre_mask) or not np.any(post_mask):
        return None
    v_pre = np.mean(fe[pre_mask], axis=0)
    v_post = np.mean(fe[post_mask], axis=0)
    n_pre = float(np.linalg.norm(v_pre))
    n_post = float(np.linalg.norm(v_post))
    if n_pre < 1e-6 or n_post < 1e-6:
        return None
    cos_pp = float(np.dot(v_pre / n_pre, v_post / n_post))
    return {"cos_pre_post": round(cos_pp, 4), "delta_l2_cos": round(1.0 - cos_pp, 4)}


def compute_occlusion_reappearance_proxy(
    frame_embeddings: np.ndarray,
    timestamps_sec: np.ndarray,
    gt_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Detect visual dip-and-return across non-adjacent events (PROXY ONLY, not track GT)."""
    fe = np.asarray(frame_embeddings, dtype=np.float32)
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if fe.ndim != 2 or fe.shape[0] != ts.size or len(gt_events) < 3:
        return {"eligible": False, "has_dip_return": False, "max_reappear_gain": 0.0}

    norms = np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
    fe_n = fe / norms
    vecs: list[np.ndarray] = []
    for ev in gt_events:
        s, e = float(ev["start_sec"]), float(ev["end_sec"])
        m = (ts >= s - 1e-6) & (ts <= e + 1e-6)
        v = np.mean(fe_n[m], axis=0) if np.any(m) else fe_n[int(np.argmin(np.abs(ts - 0.5 * (s + e))))]
        v = v / max(1e-6, float(np.linalg.norm(v)))
        vecs.append(v)

    max_gain = -1.0
    dip_return = False
    for i in range(len(vecs) - 2):
        for j in range(i + 2, len(vecs)):
            c_ij = float(np.dot(vecs[i], vecs[j]))
            c_mid = min(float(np.dot(vecs[i], vecs[m])) for m in range(i + 1, j))
            gain = c_ij - c_mid
            if gain > max_gain:
                max_gain = gain
            if gain >= 0.08 and c_ij >= 0.65:
                dip_return = True
    return {"eligible": True, "has_dip_return": bool(dip_return), "max_reappear_gain": round(float(max_gain), 4)}


def _inspect_db_evidence_coverage(
    db_path: Path,
    gallery_vids: set[str],
    gold_vids: set[str],
) -> dict[str, Any]:
    if not db_path.is_file():
        return {"db_available": False}
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        cov: dict[str, Any] = {"db_available": True, "gallery_n": len(gallery_vids), "gold_n": len(gold_vids), "tables": {}}
        for tbl in ("Videos", "Keyframes", "KeyframeMap", "FrameObjects", "OCRObservations", "ASRSegments", "OfflineVideoNarrations"):
            if tbl not in tables:
                cov["tables"][tbl] = {"present": False}
                continue
            row_cnt = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            vids = {str(r[0]) for r in conn.execute(f"SELECT DISTINCT video_id FROM {tbl}").fetchall()}
            g_hit = len(vids & gallery_vids)
            gold_hit = len(vids & gold_vids)
            cov["tables"][tbl] = {
                "present": True,
                "total_rows": row_cnt,
                "gallery_videos": g_hit,
                "gallery_pct": round(100.0 * g_hit / max(1, len(gallery_vids)), 2),
                "gold_videos": gold_hit,
                "gold_pct": round(100.0 * gold_hit / max(1, len(gold_vids)), 2),
            }

        # Exact VFR PTS & shot sampling_reason breakdown on Keyframes
        kf_stats = {
            "rows_with_pts_and_tb": 0,
            "rows_with_phash": 0,
            "sampling_reasons": {},
            "gold_vids_with_full_pts": 0,
            "gold_vids_with_shot_boundary_reason": 0,
        }
        if "Keyframes" in tables:
            kf_stats["rows_with_pts_and_tb"] = int(
                conn.execute("SELECT COUNT(*) FROM Keyframes WHERE pts IS NOT NULL AND time_base IS NOT NULL").fetchone()[0]
            )
            kf_stats["rows_with_phash"] = int(
                conn.execute("SELECT COUNT(*) FROM Keyframes WHERE phash IS NOT NULL AND length(phash) > 0").fetchone()[0]
            )
            reasons = Counter()
            shot_vids: set[str] = set()
            pts_vids: set[str] = set()
            for vid, pts, tb, sr in conn.execute("SELECT video_id, pts, time_base, sampling_reason FROM Keyframes").fetchall():
                sv = str(vid)
                s_reason = str(sr or "none")
                reasons[s_reason] += 1
                if pts is not None and tb is not None:
                    pts_vids.add(sv)
                if any(k in s_reason.lower() for k in ("scene", "shot", "cut", "change", "boundary")):
                    shot_vids.add(sv)
            kf_stats["sampling_reasons"] = dict(reasons.most_common(10))
            kf_stats["gold_vids_with_full_pts"] = len(pts_vids & gold_vids)
            kf_stats["gold_vids_with_shot_boundary_reason"] = len(shot_vids & gold_vids)
        cov["keyframes_detail"] = kf_stats

        # Multi-person YOLO detection prevalence on gold videos (PROXY ONLY)
        if "FrameObjects" in tables:
            person_vids = 0
            multi_person_vids = 0
            max_persons_by_vid: dict[str, int] = defaultdict(int)
            per_kf_person: Counter[tuple[str, str]] = Counter()
            for vid, kfid, cls_name, conf in conn.execute(
                "SELECT video_id, keyframe_id, class_name, confidence FROM FrameObjects WHERE lower(class_name) = 'person'"
            ).fetchall():
                if conf is not None and float(conf) < 0.35:
                    continue
                sv = str(vid)
                if sv in gold_vids:
                    per_kf_person[(sv, str(kfid))] += 1
            for (sv, _), cnt in per_kf_person.items():
                if cnt > max_persons_by_vid[sv]:
                    max_persons_by_vid[sv] = cnt
            for sv in gold_vids:
                mp = max_persons_by_vid.get(sv, 0)
                if mp >= 1:
                    person_vids += 1
                if mp >= 2:
                    multi_person_vids += 1
            cov["frame_objects_person_proxy"] = {
                "gold_videos_with_person_conf35": person_vids,
                "gold_videos_with_multi_person_conf35": multi_person_vids,
                "multi_person_pct": round(100.0 * multi_person_vids / max(1, len(gold_vids)), 2),
                "note": "YOLO detections >=0.35 confidence; NOT tracked identities or GT actor counts.",
            }
        return cov
    finally:
        conn.close()


def _summarize_bucket_outcomes(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for val in (True, False):
        sub = [r for r in rows if bool(r[key]) is val]
        n = len(sub)
        if n == 0:
            out["yes" if val else "no"] = {"n": 0}
            continue
        fc = sum(int(r["fc_mono"]) for r in sub)
        st = sum(int(r["fc_strict"]) for r in sub)
        vh = sum(int(r["vh1"]) for r in sub)
        ev_t = sum(int(r["ev_tot"]) for r in sub)
        ev_h = sum(int(r["ev_hit"]) for r in sub)
        idc = sum(int(r["id_conf"]) for r in sub)
        adj = sum(int(r["adj_merge"]) for r in sub)
        dup = sum(int(r["dup_span"]) for r in sub)
        csep = sum(int(r["conc_sep"]) for r in sub)
        ctot = sum(int(r["conc_tot"]) for r in sub)
        out["yes" if val else "no"] = {
            "n": n,
            "pct_of_200q": round(100.0 * n / max(1, len(rows)), 1),
            "vh1_rate": round(vh / n, 4),
            "fc_mono_hits": fc,
            "fc_mono_rate": round(fc / n, 4),
            "fc_strict_hits": st,
            "fc_strict_rate": round(st / n, 4),
            "pe05_e2e_rate": round(ev_h / max(1, ev_t), 4),
            "id_conf_events": idc,
            "adj_merge_pairs": adj,
            "dup_span_pairs": dup,
            "conc_sep_pairs": csep,
            "conc_tot_pairs": ctot,
            "mean_k": round(float(np.mean([r["k_gt"] for r in sub])), 2),
        }
    return out


def _evaluate_arm(
    arm_name: str,
    records: Sequence[Mapping[str, Any]],
    preds: Mapping[str, Any],
    gallery: set[str],
    captured: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
) -> dict[str, Any]:
    official = evaluate_activitynet_full_chain(
        list(records), dict(preds), indexed_video_ids=gallery
    )

    rows: list[dict[str, Any]] = []
    state_hit_deltas: list[float] = []
    state_miss_deltas: list[float] = []
    nonstate_hit_deltas: list[float] = []
    nonstate_miss_deltas: list[float] = []
    fam_counts: Counter[str] = Counter()
    fam_fc_fail: Counter[str] = Counter()
    contrastive_counts: Counter[str] = Counter()
    dip_return_n = 0
    dip_return_eligible = 0
    dip_return_fc_hits = 0

    for rec in records:
        qid = str(rec["query_id"])
        gv = str(rec["video_id"])
        gt_events = list(rec.get("events") or [])
        q_text = str(rec.get("query_text") or "")
        clause_texts = [str(ev.get("text") or "") for ev in gt_events]
        dur = max(1e-3, float(rec.get("duration_sec") or 1.0))

        ent_p = classify_entity_consistency_proxy(q_text, clause_texts)
        st_p = classify_state_transition_proxy(q_text, clause_texts)

        cands, top_vids = _normalize_query_prediction(preds.get(qid, {}))
        vh1 = bool(top_vids and top_vids[0] == gv and cands and str(cands[0].get("video_id") or "") == gv)
        fc_mono = False
        fc_strict = False
        ev_hit = 0
        id_conf = adj_merge = dup_span = conc_sep = conc_tot = 0

        if vh1:
            pred_spans = list(cands[0].get("event_spans") or [])
            ord_d = compute_chain_ordering_diagnostics(gt_events, pred_spans)
            fc_mono = bool(ord_d["mono_ok"])
            fc_strict = bool(ord_d["strict_ok"])
            id_conf = int(ord_d["event_identity_confusion_events"])
            adj_merge = int(ord_d["adjacent_merged_pairs"])
            dup_span = int(ord_d["duplicate_span_pairs"])
            conc_sep = int(ord_d["concurrent_separated_pairs"])
            conc_tot = int(ord_d["n_concurrent_pairs"])
            sp_map = {str(s.get("clause_id") or ""): s for s in pred_spans if s.get("clause_id")}
            for ev in gt_events:
                sp = sp_map.get(str(ev["clause_id"]))
                if sp is not None and "start_sec" in sp and "end_sec" in sp:
                    if compute_tiou(float(sp["start_sec"]), float(sp["end_sec"]), float(ev["start_sec"]), float(ev["end_sec"])) >= 0.5:
                        ev_hit += 1

        # Proxy visual diagnostics on captured gold video
        gold_cap = captured.get(qid, {}).get(gv) if captured else None
        has_dip_return = False
        if gold_cap is not None and gold_cap.get("frame_embeddings") is not None and gold_cap.get("timestamps_sec") is not None:
            occ = compute_occlusion_reappearance_proxy(gold_cap["frame_embeddings"], gold_cap["timestamps_sec"], gt_events)
            if occ["eligible"]:
                dip_return_eligible += 1
                if occ["has_dip_return"]:
                    dip_return_n += 1
                    has_dip_return = True
                    if fc_mono:
                        dip_return_fc_hits += 1
            if vh1:
                sp_map = {str(s.get("clause_id") or ""): s for s in list(cands[0].get("event_spans") or []) if s.get("clause_id")}
                for k, ev in enumerate(gt_events):
                    sp = sp_map.get(str(ev["clause_id"]))
                    if sp is None or "start_sec" not in sp or "end_sec" not in sp:
                        continue
                    pp = compute_pre_post_visual_delta(
                        gold_cap["frame_embeddings"], gold_cap["timestamps_sec"],
                        float(ev["start_sec"]), float(ev["end_sec"]), dur,
                    )
                    if pp is None:
                        continue
                    ev_is_hit = compute_tiou(float(sp["start_sec"]), float(sp["end_sec"]), float(ev["start_sec"]), float(ev["end_sec"])) >= 0.5
                    ev_has_state = any(pat.search(clause_texts[k]) for pat in STATE_TRANSITION_PATTERNS.values())
                    if ev_has_state:
                        (state_hit_deltas if ev_is_hit else state_miss_deltas).append(pp["delta_l2_cos"])
                    else:
                        (nonstate_hit_deltas if ev_is_hit else nonstate_miss_deltas).append(pp["delta_l2_cos"])

        for fam in st_p["matched_families"]:
            fam_counts[fam] += 1
            if not fc_mono:
                fam_fc_fail[fam] += 1
        for cp in st_p["contrastive_pairs"]:
            contrastive_counts[cp] += 1

        rows.append({
            "query_id": qid,
            "k_gt": len(gt_events),
            "vh1": vh1,
            "fc_mono": fc_mono,
            "fc_strict": fc_strict,
            "ev_tot": len(gt_events),
            "ev_hit": ev_hit,
            "id_conf": id_conf,
            "adj_merge": adj_merge,
            "dup_span": dup_span,
            "conc_sep": conc_sep,
            "conc_tot": conc_tot,
            "has_entity_continuity_cue": ent_p["has_entity_continuity_cue"],
            "has_same_entity_edge": ent_p["n_same_entity_edges"] > 0,
            "has_ambig_coref": ent_p["n_ambig_coref_edges"] > 0,
            "has_multi_actor": ent_p["has_multi_actor"],
            "actor_swap_risk_proxy": ent_p["actor_swap_risk_proxy"],
            "has_shared_object": ent_p["has_shared_object"],
            "has_occlusion_cue": ent_p["has_occlusion_cue"],
            "has_repeat_edge": ent_p["n_repeat_edges"] > 0,
            "has_dip_return_proxy": has_dip_return,
            "has_any_state_cue": st_p["has_any_state_cue"],
            "is_cross_event_state_proxy": st_p["is_cross_event_state_proxy"],
            "has_contrastive_state_pair": bool(st_p["contrastive_pairs"]),
        })

    return {
        "arm_name": arm_name,
        "official_gt_metrics": {
            "vh1_rate": round(float((official.get("retrieval") or {}).get("r_at_1", 0.0)), 4),
            "fc_mono_rate": round(float(official.get("full_chain_hit_at_1", 0.0)), 4),
            "fc_strict_rate": round(float(official.get("full_chain_hit_at_1_strict_order", 0.0)), 4),
            "pe05_e2e_rate": round(float(official.get("per_event_tiou_05_rate", 0.0)), 4),
            "e2e_mean_tiou": round(float(official.get("e2e_mean_tiou", 0.0)), 4),
        },
        "entity_consistency_slices_proxy": {
            k: _summarize_bucket_outcomes(rows, k)
            for k in (
                "has_entity_continuity_cue",
                "has_same_entity_edge",
                "has_ambig_coref",
                "has_multi_actor",
                "actor_swap_risk_proxy",
                "has_shared_object",
                "has_occlusion_cue",
                "has_repeat_edge",
                "has_dip_return_proxy",
            )
        },
        "state_transition_slices_proxy": {
            k: _summarize_bucket_outcomes(rows, k)
            for k in (
                "has_any_state_cue",
                "is_cross_event_state_proxy",
                "has_contrastive_state_pair",
            )
        },
        "state_family_counts_proxy": {
            fam: {
                "n_queries": cnt,
                "fc_fail": fam_fc_fail[fam],
                "fc_fail_rate": round(fam_fc_fail[fam] / max(1, cnt), 4),
            }
            for fam, cnt in fam_counts.most_common()
        },
        "contrastive_state_pairs_proxy": dict(contrastive_counts.most_common()),
        "occlusion_reappearance_visual_proxy": {
            "eligible_queries_k_ge_3": dip_return_eligible,
            "dip_return_queries": dip_return_n,
            "dip_return_pct": round(100.0 * dip_return_n / max(1, dip_return_eligible), 2),
            "dip_return_fc_mono_hits": dip_return_fc_hits,
            "dip_return_fc_mono_rate": round(dip_return_fc_hits / max(1, dip_return_n), 4),
        },
        "pre_post_visual_delta_proxy": {
            "state_ev_hit_n": len(state_hit_deltas),
            "state_ev_hit_mean_delta": round(float(np.mean(state_hit_deltas)) if state_hit_deltas else 0.0, 4),
            "state_ev_miss_n": len(state_miss_deltas),
            "state_ev_miss_mean_delta": round(float(np.mean(state_miss_deltas)) if state_miss_deltas else 0.0, 4),
            "nonstate_ev_hit_n": len(nonstate_hit_deltas),
            "nonstate_ev_hit_mean_delta": round(float(np.mean(nonstate_hit_deltas)) if nonstate_hit_deltas else 0.0, 4),
            "nonstate_ev_miss_n": len(nonstate_miss_deltas),
            "nonstate_ev_miss_mean_delta": round(float(np.mean(nonstate_miss_deltas)) if nonstate_miss_deltas else 0.0, 4),
        },
    }


def _git_info() -> tuple[str, str]:
    def _run(args: list[str]) -> bytes:
        try:
            return subprocess.check_output(args, cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
        except Exception:
            return b""

    head = _run(["git", "rev-parse", "HEAD"]).decode("utf-8", errors="replace").strip() or "unknown"
    diff_sha = hashlib.sha256(_run(["git", "diff", "HEAD"])).hexdigest()
    return head, diff_sha


def run_audit(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    for p in (TUNE_MANIFEST, R0_PREDS_PATH, V5G_PREDS_PATH, AUDIT_RECAPTURE_PATH):
        assert_permitted_split_path(p)

    manifest = json.loads(TUNE_MANIFEST.read_text(encoding="utf-8"))
    caps = [r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
    by_qid = {str(r["query_id"]): r for r in caps}
    r0_data = json.loads(R0_PREDS_PATH.read_text(encoding="utf-8"))
    v5g_data = json.loads(V5G_PREDS_PATH.read_text(encoding="utf-8"))
    qids = sorted(r0_data["preds"].keys())
    records = [by_qid[q] for q in qids]
    gallery = {str(v) for v in r0_data["gallery"]}
    gold_vids = {str(r["video_id"]) for r in records}

    import torch
    cap_payload = torch.load(str(AUDIT_RECAPTURE_PATH), map_location="cpu", weights_only=False)
    captured = cap_payload.get("captured") or {}

    # Capture evidence coverage on Tune 200q
    cap_gold_hit = 0
    cap_vpg_complete = 0
    cap_exact_pts_mono = 0
    cap_bb_cov: Counter[str] = Counter()
    for r in records:
        qid, gv = str(r["query_id"]), str(r["video_id"])
        ent = captured.get(qid, {}).get(gv)
        if ent is None:
            continue
        cap_gold_hit += 1
        if all(ent.get(k) is not None for k in ("base_spans", "seed_spans", "p_start_global", "p_end_global", "inside_probs")):
            cap_vpg_complete += 1
        ts = ent.get("timestamps_sec")
        if ts is not None:
            arr = np.asarray(ts, dtype=np.float64)
            if arr.size >= 2 and np.all(np.diff(arr) >= 0.0):
                cap_exact_pts_mono += 1
        for bb_name in (ent.get("bb_curves") or {}):
            cap_bb_cov[str(bb_name)] += 1

    capture_cov = {
        "gold_videos_captured": cap_gold_hit,
        "gold_pct": round(100.0 * cap_gold_hit / max(1, len(records)), 2),
        "vpg_full_signals": cap_vpg_complete,
        "vpg_full_signals_pct": round(100.0 * cap_vpg_complete / max(1, len(records)), 2),
        "pts_monotonic_verified": cap_exact_pts_mono,
        "pts_monotonic_pct": round(100.0 * cap_exact_pts_mono / max(1, len(records)), 2),
        "backbone_curves": {k: {"n": v, "pct": round(100.0 * v / max(1, len(records)), 2)} for k, v in sorted(cap_bb_cov.items())},
    }

    db_cov = _inspect_db_evidence_coverage(CORPUS_DB_PATH, gallery, gold_vids)
    r0_res = _evaluate_arm("R0_e2e_vpg_v4_rl", records, r0_data["preds"], gallery, captured)
    v5g_res = _evaluate_arm("V5_plus_G_e2e_sinkhorn_ot", records, v5g_data["preds"], {str(v) for v in v5g_data["gallery"]}, captured)

    head, diff_sha = _git_info()
    report = {
        "provenance": {
            "git_head": head,
            "git_diff_sha256": diff_sha,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": DEFAULT_SEED,
            "device": "cpu_only",
            "split": "Tune 200q ActivityNet Captions (N=200q, 869 events, 220 gallery videos)",
            "zero_leakage_note": "Valid-Confirm, Test, fresh_test, tvr_val, val_2 NOT accessed.",
            "scientific_limitation": (
                "ActivityNet Captions / Tune 200q does NOT provide human ground-truth entity track IDs "
                "or object-state transition annotations. All entity/state slices and Pre->Post deltas "
                "are strictly PROXY DIAGNOSTICS separated from official GT FC@1 / Strict FC@1 / PE@0.5."
            ),
        },
        "evidence_coverage": {
            "capture_128f": capture_cov,
            "corpus_db": db_cov,
        },
        "arms": {
            "R0_e2e": r0_res,
            "V5_plus_G_e2e": v5g_res,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "audit.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    rep = run_audit(out_dir=args.out_dir)
    print(f"Wrote {args.out_dir / 'audit.json'}")
    for arm_k in ("R0_e2e", "V5_plus_G_e2e"):
        a = rep["arms"][arm_k]
        print(arm_k, "GT:", a["official_gt_metrics"])
        print("  entity_cont:", {k: v.get("fc_mono_rate") for k, v in a["entity_consistency_slices_proxy"]["has_entity_continuity_cue"].items()})
        print("  actor_swap:", {k: (v.get("n"), v.get("fc_mono_rate"), v.get("id_conf_events")) for k, v in a["entity_consistency_slices_proxy"]["actor_swap_risk_proxy"].items()})
        print("  cross_state:", {k: (v.get("n"), v.get("fc_mono_rate")) for k, v in a["state_transition_slices_proxy"]["is_cross_event_state_proxy"].items()})
        print("  pre_post:", a["pre_post_visual_delta_proxy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
