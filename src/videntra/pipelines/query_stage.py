"""Stage 1 query understanding, fast-mode exit, and post-search relation reranking."""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from videntra.query.rules import (
    COCO_SYNONYM_MAP,
    extract_object_requirements,
    normalize_object_requirements,
)
from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.visual import RankedMoment

from .context import FastSearchOutput, QueryAnalysisResult

_SUPPLEMENTAL_OBJECT_MAPPINGS: tuple[tuple[list[str], str], ...] = (
    (["cycle", "cycling", "cyclist", "bicycles", "riding a bike"], "bicycle"),
    (["driving", "drive", "steering", "driver"], "car"),
    (["horseback", "riding a horse"], "horse"),
    (["skiing", "skier"], "skis"),
    (["surfing", "surfer"], "surfboard"),
    (["skateboarding", "skater"], "skateboard"),
    (["tennis"], "tennis racket"),
    (["baseball"], "baseball bat"),
    (["cutting", "chopping", "slicing"], "knife"),
    (["reading"], "book"),
    (["talking on phone", "texting"], "cell phone"),
    (["computer", "desktop"], "laptop"),
    (["cat", "cats", "kitten"], "cat"),
    (["dog", "dogs", "puppy"], "dog"),
    (["cup", "cups"], "cup"),
    (["tie", "necktie"], "tie"),
)


def analyze_query_stage(
    *,
    query_decomposer: Any,
    extract_event_chain_fn: Callable[..., tuple[list[Any], list[dict[str, Any]], str]],
    prepare_fts5_fn: Callable[[str], tuple[str, list[str], set[str], set[str], set[str]]],
    original_query: str,
    query: str,
    mode: str,
    ablation_config: str,
) -> QueryAnalysisResult:
    """Decompose query into event chain, object requirements, and FTS5 lexical tokens."""
    routing_plan: ModalityRoutingPlan | None = (
        query_decomposer.decompose(query, mode=mode)
        if ablation_config not in ("A0", "A1")
        else None
    )
    active_event_chain, temporal_edges, event_chain_source = extract_event_chain_fn(
        query,
        routing_plan,
        ablation_config=ablation_config,
    )
    obj_reqs = extract_object_requirements(query) if ablation_config != "A0" else []
    if not obj_reqs and routing_plan is not None and routing_plan.object_requirements:
        obj_reqs = normalize_object_requirements(routing_plan.object_requirements)
    q_low = query.lower()

    if obj_reqs:
        if any(w in q_low for w in ["watch ", "watches", "watching"]):
            obj_reqs = [o for o in obj_reqs if o["class_name"] != "clock"]
    else:
        obj_reqs = []

    if ablation_config != "A0":
        existing_classes = {o["class_name"] for o in obj_reqs}
        for keywords, target_cls in _SUPPLEMENTAL_OBJECT_MAPPINGS:
            if target_cls not in existing_classes:
                if any(re.search(rf"\b{kw}\b", q_low) for kw in keywords):
                    obj_reqs.append({
                        "class_name": target_cls,
                        "canonical_class": COCO_SYNONYM_MAP.get(target_cls, target_cls),
                        "cardinality": 1,
                        "count": 1,
                        "mention": keywords[0],
                    })
                    existing_classes.add(target_cls)
        for req in obj_reqs:
            if "canonical_class" not in req:
                rc = str(req.get("class_name", "")).lower()
                req["canonical_class"] = COCO_SYNONYM_MAP.get(rc, rc)

    fts_query, quoted_phrases, high_spec_tokens, low_spec_tokens, proper_nouns_lower = (
        prepare_fts5_fn(original_query)
    )
    p1 = query
    p2 = f"a video frame showing {query}"
    sub_clauses = [ec.text for ec in active_event_chain]
    sub_clause_ids = [ec.clause_id for ec in active_event_chain]
    sub_clause_rels = [ec.relation_to_prev for ec in active_event_chain]
    t_parse_end = time.perf_counter()

    return QueryAnalysisResult(
        routing_plan=routing_plan,
        active_event_chain=active_event_chain,
        temporal_edges=temporal_edges,
        event_chain_source=event_chain_source,
        obj_reqs=obj_reqs,
        fts_query=fts_query,
        quoted_phrases=quoted_phrases,
        high_spec_tokens=high_spec_tokens,
        low_spec_tokens=low_spec_tokens,
        proper_nouns_lower=proper_nouns_lower,
        p1=p1,
        p2=p2,
        sub_clauses=sub_clauses,
        sub_clause_ids=sub_clause_ids,
        sub_clause_rels=sub_clause_rels,
        t_parse_end=t_parse_end,
    )


def execute_fast_search(
    *,
    aug_index: Any,
    keyframe_map: Mapping[int, Mapping[str, Any]],
    video_durations: Mapping[str, float],
    search_depth: int,
    video_passes_filters_fn: Callable[[str, dict[str, Any] | None], bool],
    original_query: str,
    primary_q_864_mat: np.ndarray,
    top_k: int,
    ranking_mode: str,
    filters: dict[str, Any] | None,
    t_start: float,
    t_parse_end: float,
    t_encode_end: float,
) -> FastSearchOutput:
    """Execute visual-only fast mode search and return explicit moments/evidence/timings."""
    eff_depth = min(search_depth, aug_index.ntotal)
    scores, fids = aug_index.search(primary_q_864_mat, eff_depth)
    fast_results: list[RankedMoment] = []
    seen_fast_vids: set[str] = set()
    for fid, sc in zip(fids[0], scores[0]):
        if fid not in keyframe_map:
            continue
        info = keyframe_map[fid]
        vid = info["video_id"]
        if not video_passes_filters_fn(vid, filters):
            continue
        if ranking_mode == "diverse_video" and vid in seen_fast_vids:
            continue
        seen_fast_vids.add(vid)
        t_sec = info["pts_time"]
        v_dur = video_durations.get(vid, t_sec + 4.0)
        fast_results.append(RankedMoment(
            moment_id=f"{vid}_{round(t_sec, 1)}",
            video_id=vid,
            moment_start_seconds=max(0.0, round(t_sec - 2.0, 2)),
            moment_end_seconds=min(v_dur, round(t_sec + 2.0, 2)),
            start_original_frame_index=info.get("source_frame_index", 0),
            end_original_frame_index=info.get("source_frame_index", 0),
            representative_original_frame_index=info.get("source_frame_index", 0),
            representative_timestamp_seconds=round(t_sec, 2),
            ranking_score=round(float(sc), 5),
            match_status="visual",
        ))
        if len(fast_results) >= max(20, int(top_k)):
            break
    t_fast_end = time.perf_counter()
    fast_pool = fast_results[:20]
    evidence_pool = {
        "original_query": original_query,
        "evidence_pool_scores": [round(float(m.ranking_score), 5) for m in fast_pool],
        "evidence_pool_raw_visual_scores": [round(float(m.ranking_score), 5) for m in fast_pool],
        "evidence_pool_video_ids": [str(m.video_id) for m in fast_pool],
    }
    timings = {
        "t_parse_ms": (t_parse_end - t_start) * 1000.0,
        "t_encode_ms": (t_encode_end - t_parse_end) * 1000.0,
        "t_faiss_ms": (t_fast_end - t_encode_end) * 1000.0,
        "t_fts5_ms": 0.0,
        "t_fusion_ms": 0.0,
        "t_boundary_ms": 0.0,
        "t_non_neural_ms": (t_fast_end - t_encode_end) * 1000.0,
        "t_total_ms": (t_fast_end - t_start) * 1000.0,
    }
    return FastSearchOutput(
        moments=fast_results[:top_k],
        evidence_pool=evidence_pool,
        timings=timings,
    )


def apply_relation_rerank(
    moments: Sequence[RankedMoment],
    relation_assessments: Sequence[dict[str, Any]],
) -> tuple[list[RankedMoment], list[dict[str, Any]]]:
    """Adjust candidate moment scores using relation verification outcomes."""
    scored_pairs: list[tuple[float, RankedMoment, dict[str, Any]]] = []
    for m, assess in zip(moments, relation_assessments):
        base_score = float(m.ranking_score)
        status = assess["status"]
        struct_score = float(assess.get("structural_score", 0.0))
        if status == "contradicted":
            adj = max(0.0001, base_score * 0.15)
        elif status == "unknown":
            adj = base_score
        else:
            adj = base_score + 0.08 * struct_score
        updated_m = RankedMoment(
            moment_id=m.moment_id,
            video_id=m.video_id,
            moment_start_seconds=m.moment_start_seconds,
            moment_end_seconds=m.moment_end_seconds,
            start_original_frame_index=m.start_original_frame_index,
            end_original_frame_index=m.end_original_frame_index,
            representative_original_frame_index=m.representative_original_frame_index,
            representative_timestamp_seconds=m.representative_timestamp_seconds,
            ranking_score=round(adj, 5),
            score_type="relation_aware_ranking" if status != "unknown" else m.score_type,
            match_status=status if status != "unknown" else m.match_status,
            evidence_frame_indices=m.evidence_frame_indices,
            unresolved_predicates=tuple(assess.get("unresolved_predicates", ())),
            structural_score=round(struct_score, 4),
        )
        scored_pairs.append((adj, updated_m, assess))
    scored_pairs.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in scored_pairs], [pair[2] for pair in scored_pairs]
