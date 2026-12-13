"""Lexical evidence lookup and schema-safe SQLite interval evidence collection."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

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
