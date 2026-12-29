"""Lexical evidence lookup and schema-safe SQLite interval evidence collection."""
from __future__ import annotations

import math
import re
import sqlite3
from typing import Any, Mapping, Sequence

from videntra.evidence.normalize import contains_text_phrase
from videntra.indexing.text_store import ALL_STOPWORDS, GENERIC_VISUAL_WORDS
from videntra.query.rules import COCO_SYNONYM_MAP
from videntra.query.schemas import ModalityRoutingPlan
from videntra.ranking.calibration import calibrate_asr_confidence
from videntra.retrieval.diagnostics_support import table_columns
from videntra.retrieval.query_understanding import build_routed_fts5_queries

__all__ = [
    "collect_moment_evidence",
    "query_lexical_candidates_for_lean",
    "verify_literal_evidence",
]

_LEX_TOK_RE = re.compile(r"[a-z0-9à-ỹ]{2,}")


def query_lexical_candidates_for_lean(
    pipeline: Any,
    query: str,
    routing_plan: ModalityRoutingPlan | None,
    filters: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Query OCR/ASR FTS5 (and E5 when explicit intent exists) for Lean VPG Cascade."""
    if pipeline.db_conn is None and pipeline.e5_text_index is None:
        return {}, {"ocr_hits": 0, "asr_hits": 0, "e5_hits": 0}

    fts_query, quoted_phrases, high_spec_tokens, low_spec_tokens, proper_nouns_lower = (
        pipeline.prepare_fts5_query_and_tokens(query)
    )
    if routing_plan is not None and routing_plan.routing_mode == "llm_compact":
        fts_ocr_query, fts_asr_query = build_routed_fts5_queries(fts_query, routing_plan)
    else:
        fts_ocr_query, fts_asr_query = fts_query, fts_query

    lex_query_tokens = (high_spec_tokens | low_spec_tokens) - ALL_STOPWORDS
    high_clean = {
        t for t in (high_spec_tokens | proper_nouns_lower)
        if t not in ALL_STOPWORDS and t not in GENERIC_VISUAL_WORDS and len(t) >= 3
    }
    quoted_low = [qp.strip().lower() for qp in quoted_phrases if len(qp.strip()) >= 3]

    agg: dict[str, dict[str, Any]] = {}
    ocr_hits = 0
    asr_hits = 0
    e5_hits = 0

    def _ensure_entry(vid_s: str) -> dict[str, Any]:
        ent = agg.get(vid_s)
        if ent is None:
            ent = {
                "ocr_q": 0.0,
                "asr_q": 0.0,
                "e5_q": 0.0,
                "matched_high": set(),
                "matched_all": set(),
                "has_quoted": False,
            }
            agg[vid_s] = ent
        return ent

    if fts_query and pipeline.db_conn is not None:
        try:
            cur = pipeline.db_conn.cursor()
            if fts_ocr_query:
                try:
                    cur.execute(
                        "SELECT video_id, timestamp_ms, rank, normalized_text FROM fts_ocr WHERE fts_ocr MATCH ? ORDER BY rank LIMIT 30;",
                        (fts_ocr_query,),
                    )
                    for vid, ts_ms, _rank, norm_text in cur.fetchall():
                        vid_s = str(vid)
                        if filters and not pipeline._video_passes_filters(vid_s, filters):
                            continue
                        txt = str(norm_text or "")
                        lex_q, _ = pipeline._compute_lexical_quality(
                            "ocr", vid_s, int(ts_ms or 0), txt, lex_query_tokens
                        )
                        toks = set(_LEX_TOK_RE.findall(txt.lower()))
                        ent = _ensure_entry(vid_s)
                        ent["ocr_q"] = max(ent["ocr_q"], float(lex_q))
                        ent["matched_high"].update(toks & high_clean)
                        ent["matched_all"].update(toks & lex_query_tokens)
                        if quoted_low and any(contains_text_phrase(txt, qp) for qp in quoted_low):
                            ent["has_quoted"] = True
                        ocr_hits += 1
                except sqlite3.Error:
                    pass

            if fts_asr_query:
                try:
                    cur.execute(
                        "SELECT video_id, start_ms, end_ms, rank, normalized_text FROM fts_asr WHERE fts_asr MATCH ? ORDER BY rank LIMIT 30;",
                        (fts_asr_query,),
                    )
                    for vid, st_ms, et_ms, _rank, norm_text in cur.fetchall():
                        vid_s = str(vid)
                        if filters and not pipeline._video_passes_filters(vid_s, filters):
                            continue
                        txt = str(norm_text or "")
                        lex_q, _ = pipeline._compute_lexical_quality(
                            "asr", vid_s, (int(st_ms or 0), int(et_ms or 0)), txt, lex_query_tokens
                        )
                        toks = set(_LEX_TOK_RE.findall(txt.lower()))
                        ent = _ensure_entry(vid_s)
                        ent["asr_q"] = max(ent["asr_q"], float(lex_q))
                        ent["matched_high"].update(toks & high_clean)
                        ent["matched_all"].update(toks & lex_query_tokens)
                        if quoted_low and any(contains_text_phrase(txt, qp) for qp in quoted_low):
                            ent["has_quoted"] = True
                        asr_hits += 1
                except sqlite3.Error:
                    pass
        except sqlite3.Error:
            pass

    has_lex_intent = (
        bool(quoted_phrases)
        or (
            routing_plan is not None
            and (
                routing_plan.has_explicit_ocr_intent
                or routing_plan.has_explicit_asr_intent
                or bool(routing_plan.ocr_phrases)
                or bool(routing_plan.asr_phrases)
            )
        )
    )
    if pipeline.e5_text_index is not None and has_lex_intent and (ocr_hits + asr_hits) < 3:
        q_e5 = pipeline.encode_e5_query(query)
        if q_e5 is not None:
            for hit in pipeline._search_e5_text_index(q_e5, top_k=15):
                sc = float(hit.get("score", 0.0))
                if sc < 0.855:
                    continue
                vid_s = str(hit.get("video_id", ""))
                if not vid_s or (filters and not pipeline._video_passes_filters(vid_s, filters)):
                    continue
                ent = _ensure_entry(vid_s)
                ent["e5_q"] = max(ent["e5_q"], float((sc - 0.80) * 6.0))
                e5_hits += 1

    out: dict[str, dict[str, Any]] = {}
    for vid_s, ent in agg.items():
        m_high = ent["matched_high"]
        idfs = [pipeline._token_lexical_idf(t) for t in m_high]
        max_idf = max(idfs, default=0.0)
        has_proper = any(t in proper_nouns_lower for t in m_high)
        both_modal = (ent["ocr_q"] > 0.0) and (ent["asr_q"] > 0.0)
        specificity_ok = bool(
            ent["has_quoted"]
            or ent["e5_q"] > 0.0
            or len(m_high) >= 2
            or both_modal
            or (len(m_high) == 1 and (has_proper or max_idf >= 1.50))
        )
        tok_bonus = min(0.6, 0.25 * max(0, len(m_high) - 1))
        single_tok_scale = 1.0 if (len(m_high) >= 2 or both_modal or ent["has_quoted"] or has_proper) else 0.20
        ocr_sc = float(ent["ocr_q"] * (1.0 + tok_bonus) * single_tok_scale) if ent["ocr_q"] > 0.0 else 0.0
        asr_sc = (
            float(max(ent["asr_q"], ent["e5_q"]) * (1.0 + tok_bonus) * single_tok_scale)
            if max(ent["asr_q"], ent["e5_q"]) > 0.0
            else 0.0
        )
        out[vid_s] = {
            "ocr_score": ocr_sc,
            "asr_score": asr_sc,
            "lex_combined": ocr_sc + asr_sc,
            "matched_token_count": len(m_high),
            "specificity_ok": specificity_ok,
        }
    return out, {"ocr_hits": ocr_hits, "asr_hits": asr_hits, "e5_hits": e5_hits}


def collect_moment_evidence(
    db_conn: sqlite3.Connection | None,
    video_id: str,
    start_ms: float,
    end_ms: float,
) -> list[dict[str, Any]]:
    """Collect schema-safe interval-contained OCR, calibrated ASR, and 2D FrameObjects evidence."""
    if db_conn is None:
        return []
    evidence: list[dict[str, Any]] = []
    try:
        cursor = db_conn.cursor()
        ocr_cols = table_columns(cursor, "OCRObservations")
        if ocr_cols:
            select_cols = ["observation_id", "raw_text", "model_id", "timestamp_ms"]
            has_ocr_kf = "keyframe_id" in ocr_cols
            has_ocr_conf = "confidence" in ocr_cols
            has_ocr_bbox = {"bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(ocr_cols)
            if has_ocr_kf:
                select_cols.append("keyframe_id")
            if has_ocr_conf:
                select_cols.append("confidence")
            if has_ocr_bbox:
                select_cols.extend(["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
            sql = (
                f"SELECT {', '.join(select_cols)} FROM OCRObservations "
                "WHERE video_id=? AND timestamp_ms>=? AND timestamp_ms<?"
            )
            for row in cursor.execute(sql, (video_id, start_ms, end_ms)):
                idx = 4
                rec: dict[str, Any] = {
                    "kind": "ocr_observation",
                    "evidence_id": row[0],
                    "text": row[1],
                    "model_id": row[2],
                    "timestamp_seconds": float(row[3]) / 1000.0,
                    "timestamp_ms": float(row[3]),
                }
                if has_ocr_kf:
                    rec["keyframe_id"] = row[idx]
                    idx += 1
                if has_ocr_conf:
                    rec["confidence"] = float(row[idx]) if row[idx] is not None else 0.90
                    idx += 1
                if has_ocr_bbox:
                    bx1, by1, bx2, by2 = row[idx : idx + 4]
                    if None not in (bx1, by1, bx2, by2):
                        rec["bbox"] = (float(bx1), float(by1), float(bx2), float(by2))
                evidence.append(rec)

        asr_cols = table_columns(cursor, "ASRSegments")
        if asr_cols:
            has_asr_conf = "confidence" in asr_cols
            asr_sql = (
                "SELECT segment_id, raw_text, model_id, start_ms, end_ms"
                + (", confidence" if has_asr_conf else "")
                + " FROM ASRSegments WHERE video_id=? AND start_ms>=? AND end_ms<=? AND end_ms>start_ms"
            )
            for row in cursor.execute(asr_sql, (video_id, start_ms, end_ms)):
                raw_conf = row[5] if has_asr_conf else None
                rec = {
                    "kind": "asr_segment",
                    "evidence_id": row[0],
                    "text": row[1],
                    "model_id": row[2],
                    "start_seconds": float(row[3]) / 1000.0,
                    "end_seconds": float(row[4]) / 1000.0,
                    "confidence": calibrate_asr_confidence(raw_conf),
                }
                if raw_conf is not None:
                    rec["raw_confidence"] = float(raw_conf)
                evidence.append(rec)

        fo_cols = table_columns(cursor, "FrameObjects")
        if fo_cols:
            fo_select = ["detection_id", "class_name", "timestamp_ms"]
            has_fo_kf = "keyframe_id" in fo_cols
            has_fo_conf = "confidence" in fo_cols
            has_fo_model = "model_id" in fo_cols
            has_fo_bbox = {"bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(fo_cols)
            if has_fo_kf:
                fo_select.append("keyframe_id")
            if has_fo_conf:
                fo_select.append("confidence")
            if has_fo_model:
                fo_select.append("model_id")
            if has_fo_bbox:
                fo_select.extend(["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
            fo_sql = (
                f"SELECT {', '.join(fo_select)} FROM FrameObjects "
                "WHERE video_id=? AND timestamp_ms>=? AND timestamp_ms<?"
            )
            for row in cursor.execute(fo_sql, (video_id, start_ms, end_ms)):
                idx = 3
                cls_name = str(row[1] or "")
                rec = {
                    "kind": "visual_detection",
                    "evidence_id": row[0],
                    "class_name": cls_name,
                    "label": cls_name,
                    "canonical_class": COCO_SYNONYM_MAP.get(cls_name.lower(), cls_name.lower()),
                    "timestamp_ms": float(row[2]),
                    "timestamp_seconds": float(row[2]) / 1000.0,
                }
                if has_fo_kf:
                    rec["keyframe_id"] = row[idx]
                    idx += 1
                if has_fo_conf:
                    rec["confidence"] = float(row[idx]) if row[idx] is not None else 0.85
                    idx += 1
                if has_fo_model:
                    rec["model_id"] = row[idx]
                    idx += 1
                if has_fo_bbox:
                    bx1, by1, bx2, by2 = row[idx : idx + 4]
                    if None not in (bx1, by1, bx2, by2):
                        rec["bbox"] = (float(bx1), float(by1), float(bx2), float(by2))
                evidence.append(rec)
    except sqlite3.Error as exc:
        raise RuntimeError("Relation evidence lookup failed") from exc
    return evidence


def verify_literal_evidence(
    db_conn: sqlite3.Connection | None,
    video_id: str,
    required_literals: list[str] | tuple[str, ...],
    *,
    start_ms: float | None = None,
    end_ms: float | None = None,
    modality: str = "ocr_or_asr",
    literal_specs: Sequence[Mapping[str, Any]] | None = None,
    scope_tolerance_ms: float = 1500.0,
    moment_evidence: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    expected_speaker: str | None = None,
) -> dict[str, Any]:
    """Verify exact normalized literal phrases on `video_id`, per-literal `modality`, and temporal scope."""
    lits = [str(x).strip() for x in required_literals if str(x).strip()]
    mod = str(modality or "ocr_or_asr").strip().lower()
    if mod not in ("ocr", "asr", "ocr_or_asr"):
        mod = "ocr_or_asr"
    spec_pairs: list[tuple[str, str]] = []
    if literal_specs:
        for sp in literal_specs:
            lit_s = str(sp.get("literal") or "").strip()
            if not lit_s:
                continue
            m_s = str(sp.get("modality") or mod).strip().lower()
            if m_s not in ("ocr", "asr", "ocr_or_asr"):
                m_s = mod
            spec_pairs.append((lit_s, m_s))
    else:
        spec_pairs = [(lit, mod) for lit in lits]
    if not lits and spec_pairs:
        lits = [lit for lit, _ in spec_pairs]
    if not spec_pairs or not video_id:
        return {
            "required_literals": lits,
            "modality": mod,
            "verified_all": False,
            "matched_in_video": False,
            "matched_in_scope": False,
            "speaker_mismatch": False,
            "speaker_missing": False,
            "missing_literals": lits,
            "matched_records": [],
        }

    need_ocr = any(m in ("ocr", "ocr_or_asr") for _, m in spec_pairs)
    need_asr = any(m in ("asr", "ocr_or_asr") for _, m in spec_pairs)

    def _finite_float_or_none(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        return fval if math.isfinite(fval) else None

    records: list[dict[str, Any]] = []
    if db_conn is not None:
        try:
            cur = db_conn.cursor()
            if need_ocr:
                ocr_cols = table_columns(cur, "OCRObservations")
                if ocr_cols:
                    sel = ["observation_id", "raw_text", "timestamp_ms"]
                    has_norm = "normalized_text" in ocr_cols
                    if has_norm:
                        sel.append("normalized_text")
                    sql = f"SELECT {', '.join(sel)} FROM OCRObservations WHERE video_id=?"
                    for row in cur.execute(sql, (str(video_id),)):
                        ts_val = _finite_float_or_none(row[2])
                        records.append({
                            "kind": "ocr_observation",
                            "evidence_id": row[0],
                            "raw_text": str(row[1] or ""),
                            "normalized_text": str(row[3] or "") if has_norm else "",
                            "start_ms": ts_val,
                            "end_ms": ts_val,
                        })
            if need_asr:
                asr_cols = table_columns(cur, "ASRSegments")
                if asr_cols:
                    sel = ["segment_id", "raw_text", "start_ms", "end_ms"]
                    has_norm = "normalized_text" in asr_cols
                    has_spk = "speaker" in asr_cols
                    if has_norm:
                        sel.append("normalized_text")
                    if has_spk:
                        sel.append("speaker")
                    sql = f"SELECT {', '.join(sel)} FROM ASRSegments WHERE video_id=?"
                    for row in cur.execute(sql, (str(video_id),)):
                        s_val = _finite_float_or_none(row[2])
                        e_val = _finite_float_or_none(row[3])
                        if e_val is None and s_val is not None:
                            e_val = s_val
                        idx_next = 4
                        norm_val = ""
                        if has_norm:
                            norm_val = str(row[idx_next] or "")
                            idx_next += 1
                        spk_val = str(row[idx_next] or "") if has_spk else ""
                        records.append({
                            "kind": "asr_segment",
                            "evidence_id": row[0],
                            "raw_text": str(row[1] or ""),
                            "normalized_text": norm_val,
                            "speaker": spk_val,
                            "start_ms": s_val,
                            "end_ms": e_val,
                        })
        except sqlite3.Error:
            pass

    for item in moment_evidence or ():
        if not isinstance(item, dict):
            continue
        item_vid = item.get("video_id")
        if item_vid is not None and str(item_vid).strip() and str(item_vid).strip() != str(video_id):
            continue
        k_str = str(item.get("kind", "")).lower()
        if k_str == "ocr_observation" and need_ocr:
            ts_val = _finite_float_or_none(item.get("timestamp_ms"))
            if ts_val is None:
                ts_sec = _finite_float_or_none(item.get("timestamp_seconds"))
                ts_val = ts_sec * 1000.0 if ts_sec is not None else None
            records.append({
                "kind": "ocr_observation",
                "evidence_id": item.get("evidence_id"),
                "raw_text": str(item.get("text") or item.get("raw_text") or ""),
                "normalized_text": str(item.get("normalized_text") or ""),
                "start_ms": ts_val,
                "end_ms": ts_val,
            })
        elif k_str == "asr_segment" and need_asr:
            s_val = _finite_float_or_none(item.get("start_ms"))
            if s_val is None:
                s_sec = _finite_float_or_none(item.get("start_seconds"))
                s_val = s_sec * 1000.0 if s_sec is not None else None
            e_val = _finite_float_or_none(item.get("end_ms"))
            if e_val is None:
                e_sec = _finite_float_or_none(item.get("end_seconds"))
                e_val = e_sec * 1000.0 if e_sec is not None else s_val
            records.append({
                "kind": "asr_segment",
                "evidence_id": item.get("evidence_id"),
                "raw_text": str(item.get("text") or item.get("raw_text") or ""),
                "normalized_text": str(item.get("normalized_text") or ""),
                "speaker": str(item.get("speaker") or ""),
                "start_ms": s_val,
                "end_ms": e_val,
            })

    has_scope = (start_ms is not None) and (end_ms is not None) and (float(end_ms) >= float(start_ms))
    lo_ms = (float(start_ms) - float(scope_tolerance_ms)) if has_scope else None
    hi_ms = (float(end_ms) + float(scope_tolerance_ms)) if has_scope else None

    missing: list[str] = []
    matched_records: list[dict[str, Any]] = []
    all_in_video = True
    all_in_scope = True

    exp_spk = str(expected_speaker or "").strip().casefold()
    speaker_mismatch = False
    speaker_missing = False
    for lit, lit_mod in spec_pairs:
        lit_video_hits: list[dict[str, Any]] = []
        lit_scope_hits: list[dict[str, Any]] = []
        for rec in records:
            if lit_mod == "ocr" and rec["kind"] != "ocr_observation":
                continue
            if lit_mod == "asr" and rec["kind"] != "asr_segment":
                continue
            if contains_text_phrase(rec["raw_text"], lit) or (
                rec["normalized_text"] and contains_text_phrase(rec["normalized_text"], lit)
            ):
                lit_video_hits.append(rec)
                r_s = rec.get("start_ms")
                r_e = rec.get("end_ms")
                if not has_scope:
                    lit_scope_hits.append(rec)
                elif (
                    r_s is not None
                    and r_e is not None
                    and math.isfinite(float(r_s))
                    and math.isfinite(float(r_e))
                    and float(r_e) >= float(lo_ms)
                    and float(r_s) <= float(hi_ms)
                ):
                    lit_scope_hits.append(rec)
        if not lit_video_hits:
            all_in_video = False
            all_in_scope = False
            missing.append(lit)
        elif not lit_scope_hits:
            all_in_scope = False
            missing.append(lit)
        else:
            if exp_spk:
                spk_matched = [r for r in lit_scope_hits if str(r.get("speaker", "")).strip().casefold() == exp_spk]
                spk_known = [r for r in lit_scope_hits if str(r.get("speaker", "")).strip()]
                if not spk_matched:
                    if spk_known:
                        speaker_mismatch = True
                    else:
                        speaker_missing = True
                    missing.append(lit)
                    continue
                best_rec = spk_matched[0]
            else:
                best_rec = lit_scope_hits[0]
            matched_records.append({
                "literal": lit,
                "modality": lit_mod,
                "kind": best_rec["kind"],
                "evidence_id": best_rec.get("evidence_id"),
                "start_ms": best_rec["start_ms"],
                "end_ms": best_rec["end_ms"],
                "speaker": best_rec.get("speaker"),
            })

    return {
        "required_literals": lits,
        "modality": mod,
        "literal_specs": [{"literal": lit, "modality": m} for lit, m in spec_pairs],
        "verified_all": bool(
            all_in_video and all_in_scope and not missing and not speaker_mismatch and not speaker_missing
        ),
        "matched_in_video": bool(all_in_video),
        "matched_in_scope": bool(all_in_scope),
        "speaker_mismatch": bool(speaker_mismatch),
        "speaker_missing": bool(speaker_missing),
        "missing_literals": missing,
        "matched_records": matched_records,
    }
