"""Stage 3 lexical FTS5 (OCR/ASR), dense E5 recall, and provenance-separated caption search."""
from __future__ import annotations

from collections import defaultdict
import sqlite3
import time
from typing import Any, Sequence

import numpy as np

from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.query_understanding import build_routed_fts5_queries

from .context import LexicalRetrievalStageOutput

_LEXICAL_INTENT_CUES = (
    "explaining", "whiteboard", "blackboard", "on board",
    "subtitle", "subtitles", "caption", "captions",
    "written", "reads", "slide", "slides", "title", "logo",
)


def run_lexical_stage(
    pipeline: Any,
    *,
    query: str,
    ablation_config: str,
    filters: dict[str, Any] | None,
    routing_plan: ModalityRoutingPlan | None,
    fts_query: str,
    quoted_phrases: Sequence[str],
    high_spec_tokens: set[str],
    low_spec_tokens: set[str],
    visual_candidates: list[dict[str, Any]],
    primary_q_864: np.ndarray,
    primary_q_768: np.ndarray,
    video_curve_cache: dict[str, tuple[list[float], np.ndarray]],
) -> LexicalRetrievalStageOutput:
    """Execute Stage 3 FTS5 OCR/ASR, optional E5 dense recall, and VLM caption recall."""
    ocr_candidates: list[dict[str, Any]] = []
    asr_candidates: list[dict[str, Any]] = []
    if routing_plan is not None and routing_plan.routing_mode == "llm_compact":
        fts_ocr_query, fts_asr_query = build_routed_fts5_queries(fts_query, routing_plan)
    else:
        fts_ocr_query, fts_asr_query = fts_query, fts_query

    lex_query_tokens = high_spec_tokens | low_spec_tokens
    if fts_query and pipeline.db_conn is not None and ablation_config not in ("A0", "A1", "A2"):
        try:
            cursor = pipeline.db_conn.cursor()
            if fts_ocr_query:
                cursor.execute(
                    "SELECT video_id, timestamp_ms, rank, normalized_text FROM fts_ocr WHERE fts_ocr MATCH ? ORDER BY rank LIMIT 40;",
                    (fts_ocr_query,),
                )
                for vid, ts_ms, rank, norm_text in cursor.fetchall():
                    vid_s = str(vid)
                    if filters and not pipeline._video_passes_filters(vid_s, filters):
                        continue
                    lex_q, idf_mean = pipeline._compute_lexical_quality(
                        "ocr", vid_s, int(ts_ms), str(norm_text or ""), lex_query_tokens
                    )
                    ocr_candidates.append({
                        "video_id": vid_s,
                        "timestamp_sec": ts_ms / 1000.0,
                        "score": -float(rank),
                        "branch": "ocr",
                        "matched_text": norm_text or "",
                        "lex_quality": lex_q,
                        "matched_idf_mean": idf_mean,
                    })

            if fts_asr_query:
                cursor.execute(
                    "SELECT video_id, start_ms, end_ms, rank, normalized_text FROM fts_asr WHERE fts_asr MATCH ? ORDER BY rank LIMIT 40;",
                    (fts_asr_query,),
                )
                for vid, st_ms, et_ms, rank, norm_text in cursor.fetchall():
                    vid_s = str(vid)
                    if filters and not pipeline._video_passes_filters(vid_s, filters):
                        continue
                    lex_q, idf_mean = pipeline._compute_lexical_quality(
                        "asr", vid_s, (int(st_ms), int(et_ms)), str(norm_text or ""), lex_query_tokens
                    )
                    asr_candidates.append({
                        "video_id": vid_s,
                        "start_sec": st_ms / 1000.0,
                        "end_sec": et_ms / 1000.0,
                        "timestamp_sec": (st_ms + et_ms) / 2000.0,
                        "score": -float(rank),
                        "branch": "asr",
                        "matched_text": norm_text or "",
                        "lex_quality": lex_q,
                        "matched_idf_mean": idf_mean,
                    })
        except sqlite3.Error as exc:
            raise RuntimeError("Lexical retrieval failed") from exc

    t_e5_encode_ms = 0.0
    q_e5_384: np.ndarray | None = None
    sparse_lexical_yield = (len(ocr_candidates) + len(asr_candidates)) < 5
    q_lower_e5 = f" {query.lower()} "
    has_lexical_modality_intent = (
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
        or any(f" {cue} " in q_lower_e5 for cue in _LEXICAL_INTENT_CUES)
    )
    need_e5_text = (
        pipeline.e5_text_index is not None
        and ablation_config not in ("A0", "A1", "A2")
        and sparse_lexical_yield
        and has_lexical_modality_intent
    )
    cap_dense_enabled, _ = pipeline._is_vlm_caption_dense_enabled(ablation_config)
    cap_lex_enabled, _ = pipeline._is_vlm_caption_lexical_enabled(ablation_config)
    need_e5_caption = cap_dense_enabled and (pipeline.e5_caption_index is not None)
    if need_e5_text or need_e5_caption:
        t_e5_start = time.perf_counter()
        q_e5_384 = pipeline.encode_e5_query(query)
        t_e5_encode_ms = (time.perf_counter() - t_e5_start) * 1000.0
    if need_e5_text and q_e5_384 is not None:
        existing_ocr = {(c["video_id"], round(float(c["timestamp_sec"]), 1)) for c in ocr_candidates}
        existing_asr = {(c["video_id"], round(float(c["timestamp_sec"]), 1)) for c in asr_candidates}
        for hit in pipeline._search_e5_text_index(q_e5_384, top_k=25):
            sc = float(hit.get("score", 0.0))
            if sc < 0.855:
                continue
            src_type = str(hit.get("source_type", "")).lower()
            vid = str(hit.get("video_id", ""))
            if not vid or (filters and not pipeline._video_passes_filters(vid, filters)):
                continue
            st_sec = float(hit.get("start_ms", 0.0)) / 1000.0
            et_sec = float(hit.get("end_ms", hit.get("start_ms", 0.0))) / 1000.0
            ts_sec = (st_sec + et_sec) / 2.0 if et_sec > st_sec else st_sec
            raw_text = str(hit.get("raw_text", ""))
            dense_sc = max(0.1, (sc - 0.80) * 10.0)
            if src_type == "ocr":
                key = (vid, round(ts_sec, 1))
                if key not in existing_ocr:
                    existing_ocr.add(key)
                    ocr_candidates.append({
                        "video_id": vid,
                        "timestamp_sec": ts_sec,
                        "score": dense_sc,
                        "branch": "ocr",
                        "matched_text": raw_text,
                        "is_dense_e5": True,
                    })
            elif src_type == "asr":
                key = (vid, round(ts_sec, 1))
                if key not in existing_asr:
                    existing_asr.add(key)
                    asr_candidates.append({
                        "video_id": vid,
                        "start_sec": st_sec,
                        "end_sec": et_sec,
                        "timestamp_sec": ts_sec,
                        "score": dense_sc,
                        "branch": "asr",
                        "matched_text": raw_text,
                        "is_dense_e5": True,
                    })

    visual_frame_depth = len(visual_candidates)
    visual_candidate_ids: list[str] = list(
        dict.fromkeys(
            c["video_id"]
            for c in sorted(visual_candidates, key=lambda x: (-float(x["score"]), str(x["video_id"])))
        )
    )
    visual_distinct_videos = len(visual_candidate_ids)
    pre_fusion_vis_map: dict[str, float] = {}
    for vc in visual_candidates:
        v_vid = vc["video_id"]
        v_sc = float(vc["score"])
        if v_vid not in pre_fusion_vis_map or v_sc > pre_fusion_vis_map[v_vid]:
            pre_fusion_vis_map[v_vid] = v_sc

    caption_ordered_vids: list[str] = []
    caption_only_candidates: list[dict[str, Any]] = []
    per_video_cap_sources: dict[str, set[str]] = defaultdict(set)
    cap_only_by_fid: dict[int, dict[str, Any]] = {}
    cap_only_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    vlm_caption_lexical_hits = 0
    vlm_caption_dense_hits = 0
    if cap_lex_enabled or cap_dense_enabled:
        vlm_caption_hits: list[dict[str, Any]] = []
        if cap_lex_enabled and pipeline.has_vlm_caption_fts and fts_query and pipeline.db_conn is not None:
            try:
                cursor = pipeline.db_conn.cursor()
                cursor.execute(
                    "SELECT video_id, faiss_id, timestamp_ms, rank, normalized_text "
                    "FROM fts_vlm_caption WHERE fts_vlm_caption MATCH ? ORDER BY rank LIMIT 30;",
                    (fts_query,),
                )
                for rank_idx, (vid, fid, ts_ms, _bm25_rank, norm_text) in enumerate(cursor.fetchall(), 1):
                    vid_s = str(vid)
                    if not vid_s or (filters and not pipeline._video_passes_filters(vid_s, filters)):
                        continue
                    vlm_caption_lexical_hits += 1
                    vlm_caption_hits.append({
                        "video_id": vid_s,
                        "faiss_id": int(fid) if fid is not None else None,
                        "timestamp_sec": float(ts_ms) / 1000.0,
                        "rrf_vis_caption": 1.0 / (60 + rank_idx),
                        "matched_text": norm_text or "",
                        "cap_source": "caption_lexical",
                    })
            except sqlite3.Error:
                pass

        if cap_dense_enabled and q_e5_384 is not None and pipeline.e5_caption_index is not None:
            for rank_idx, hit in enumerate(pipeline._search_e5_caption_index(q_e5_384, top_k=30), 1):
                vid = str(hit.get("video_id", ""))
                if not vid or (filters and not pipeline._video_passes_filters(vid, filters)):
                    continue
                vlm_caption_dense_hits += 1
                vlm_caption_hits.append({
                    "video_id": vid,
                    "faiss_id": int(hit["faiss_id"]) if hit.get("faiss_id") is not None else None,
                    "timestamp_sec": float(hit.get("timestamp_ms", 0.0)) / 1000.0,
                    "rrf_vis_caption": 1.0 / (60 + rank_idx),
                    "matched_text": str(hit.get("caption_text", "")),
                    "cap_source": "caption_dense",
                })

        if vlm_caption_hits:
            caption_ordered_vids = list(dict.fromkeys(h["video_id"] for h in vlm_caption_hits))
            vis_by_fid: dict[int, dict[str, Any]] = {}
            vis_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for vc in visual_candidates:
                if vc.get("faiss_id") is not None:
                    vis_by_fid[int(vc["faiss_id"])] = vc
                vis_by_vid[vc["video_id"]].append(vc)
            cap_only_src_counts: dict[tuple[str, str], int] = defaultdict(int)
            for hit in vlm_caption_hits:
                vid = hit["video_id"]
                fid = hit["faiss_id"]
                ts_sec = float(hit["timestamp_sec"])
                rrf_cap = float(hit["rrf_vis_caption"])
                cap_source = str(hit.get("cap_source", "caption"))
                per_video_cap_sources[vid].add(cap_source)
                matched_vc = vis_by_fid.get(fid) if fid is not None else None
                if matched_vc is None:
                    for vc in vis_by_vid.get(vid, ()):
                        if abs(float(vc["timestamp_sec"]) - ts_sec) <= 2.0:
                            matched_vc = vc
                            break
                if matched_vc is not None:
                    matched_vc["rrf_vis_caption"] = max(float(matched_vc.get("rrf_vis_caption", 0.0)), rrf_cap)
                    matched_vc.setdefault("branch_provenance", {"visual"}).add(cap_source)
                else:
                    matched_cap = cap_only_by_fid.get(fid) if fid is not None else None
                    if matched_cap is None:
                        for cc in cap_only_by_vid.get(vid, ()):
                            if abs(float(cc["timestamp_sec"]) - ts_sec) <= 2.0:
                                matched_cap = cc
                                break
                    if matched_cap is not None:
                        matched_cap["rrf_vis_caption"] = max(float(matched_cap.get("rrf_vis_caption", 0.0)), rrf_cap)
                        matched_cap.setdefault("branch_provenance", {"caption"}).add(cap_source)
                        continue
                    if cap_only_src_counts[(vid, cap_source)] >= 2:
                        continue
                    cap_only_src_counts[(vid, cap_source)] += 1
                    v_sim = pipeline.lookup_true_visual_sim(
                        vid,
                        ts_sec,
                        primary_q_864=primary_q_864,
                        primary_q_768=primary_q_768,
                        curve_cache=video_curve_cache,
                    )
                    new_cap_seed: dict[str, Any] = {
                        "video_id": vid,
                        "timestamp_sec": ts_sec,
                        "score": float(v_sim),
                        "branch": "caption",
                        "branch_provenance": {cap_source},
                        "faiss_id": fid,
                        "obj_boost": 0.0,
                        "rrf_vis_caption": rrf_cap,
                    }
                    caption_only_candidates.append(new_cap_seed)
                    if fid is not None:
                        cap_only_by_fid[fid] = new_cap_seed
                    cap_only_by_vid[vid].append(new_cap_seed)

    t_fts5_end = time.perf_counter()
    return LexicalRetrievalStageOutput(
        ocr_candidates=ocr_candidates,
        asr_candidates=asr_candidates,
        caption_ordered_vids=caption_ordered_vids,
        caption_only_candidates=caption_only_candidates,
        per_video_cap_sources=per_video_cap_sources,
        visual_frame_depth=visual_frame_depth,
        visual_candidate_ids=visual_candidate_ids,
        visual_distinct_videos=visual_distinct_videos,
        pre_fusion_vis_map=pre_fusion_vis_map,
        vlm_caption_lexical_hits=vlm_caption_lexical_hits,
        vlm_caption_dense_hits=vlm_caption_dense_hits,
        vlm_caption_dense_source="e5_caption_index" if vlm_caption_dense_hits else "none",
        t_e5_encode_ms=t_e5_encode_ms,
        t_fts5_end=t_fts5_end,
        cap_only_by_fid=cap_only_by_fid,
        cap_only_by_vid=cap_only_by_vid,
    )
