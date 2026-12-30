"""Stage 6 boundary refinement (DP/Soft-NMS/VLM), diagnostics/timings, and Stage 7 diversity."""
from __future__ import annotations

from collections import defaultdict
import time
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.fusion.candidate_fusion import CandidateClusteringOutput, FusionStageOutput
from videntra.localization.refine import (
    expand_boundary_contrast,
    localize_moments_multimodal_dp,
    propose_soft_nms_secondary_windows,
)
from videntra.retrieval.result_assembly import (
    resolve_moment_frame_indices as _resolve_moment_frame_indices,
)
from videntra.retrieval.visual import RankedMoment

from .context import (
    FinalizeMomentsOutput,
    FinalizeStageConfig,
    FinalizeStageDeps,
    LexicalRetrievalStageOutput,
    QueryAnalysisResult,
    VisualRetrievalStageOutput,
)
from .rerank_stage import Stage6CandidatesOutput, Stage6RerankOutput


def _trace_moment_rows(
    moments_seq: Sequence[RankedMoment],
    vid_best_cluster: Mapping[str, Mapping[str, Any]],
    pre_fusion_vis_map: Mapping[str, float],
    clustering: CandidateClusteringOutput,
    fusion: FusionStageOutput,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank_i, mom in enumerate(moments_seq[:20], 1):
        vid_i = str(mom.video_id)
        branches_i = (
            sorted({b.strip() for b in str(mom.match_status).split("+") if b.strip()})
            if mom.match_status
            else ["visual"]
        )
        rows.append({
            "rank": rank_i,
            "video_id": vid_i,
            "score": round(float(mom.ranking_score), 6),
            "branches": branches_i,
            "visual_score": round(
                float(vid_best_cluster.get(vid_i, {}).get("visual_sim", pre_fusion_vis_map.get(vid_i, 0.0))),
                6,
            ),
            "ocr_rank": clustering.per_video_ocr_rank.get(vid_i),
            "asr_rank": clustering.per_video_asr_rank.get(vid_i),
            "caption_rank": clustering.per_video_caption_rank.get(vid_i),
            "exact_span_match": bool(fusion.per_video_exact_span.get(vid_i, False)),
            "evidence_status": fusion.per_video_evidence_status.get(vid_i, "unknown"),
        })
    return rows


def _dedup_lex_trace(
    cands: Sequence[Mapping[str, Any]],
    branch_tag: str,
    clustering: CandidateClusteringOutput,
    fusion: FusionStageOutput,
) -> list[dict[str, Any]]:
    seen_v: set[str] = set()
    out: list[dict[str, Any]] = []
    for c_item in cands:
        vid_i = str(c_item["video_id"])
        if vid_i in seen_v:
            continue
        seen_v.add(vid_i)
        out.append({
            "rank": len(out) + 1,
            "video_id": vid_i,
            "score": round(float(c_item["score"]), 6),
            "branch": branch_tag,
            "ocr_rank": clustering.per_video_ocr_rank.get(vid_i),
            "asr_rank": clustering.per_video_asr_rank.get(vid_i),
            "caption_rank": clustering.per_video_caption_rank.get(vid_i),
            "exact_span_match": bool(fusion.per_video_exact_span.get(vid_i, False)),
            "evidence_status": "lexical_only",
        })
        if len(out) >= 20:
            break
    return out


def refine_and_finalize_moments(
    config: FinalizeStageConfig,
    deps: FinalizeStageDeps,
    *,
    original_query: str,
    query: str,
    top_k: int,
    ranking_mode: str,
    ablation_config: str,
    modality_intent: str,
    qa: QueryAnalysisResult,
    vis_out: VisualRetrievalStageOutput,
    lex_out: LexicalRetrievalStageOutput,
    clustering: CandidateClusteringOutput,
    fusion: FusionStageOutput,
    s6_cands: Stage6CandidatesOutput,
    s6_rerank: Stage6RerankOutput,
    stage2_fallback_reason: str | None,
    primary_q_768: np.ndarray,
    primary_q_864: np.ndarray,
    t_start: float,
    t_encode_end: float,
    t_fusion_end: float,
) -> FinalizeMomentsOutput:
    """Refine event boundaries, apply optional VLM reranker, populate diagnostics/timings, and aggregate."""
    lex_ts_by_vid: dict[str, list[float]] = defaultdict(list)
    if ablation_config == "A5":
        for c_lex in lex_out.ocr_candidates:
            lex_ts_by_vid[str(c_lex["video_id"])].append(float(c_lex["timestamp_sec"]))
        for c_lex in lex_out.asr_candidates:
            lex_ts_by_vid[str(c_lex["video_id"])].append(float(c_lex["timestamp_sec"]))

    video_event_chains = vis_out.video_event_chains
    if (
        config.enable_grounder_v2
        and config.grounder_stage6_fallback_top_k > 0
        and len(qa.sub_clauses) >= 2
        and config.multibackbone_features_dir is not None
        and ablation_config not in ("A0", "A1")
    ):
        s6_missing_vids: list[str] = []
        s6_rank_hints: dict[str, int] = {}
        for r_i, m_ag in enumerate(s6_rerank.aggregated_moments[: config.grounder_stage6_fallback_top_k]):
            v_ag = str(m_ag.video_id)
            if v_ag not in video_event_chains and len(deps.video_keyframes.get(v_ag, [])) >= 2:
                s6_missing_vids.append(v_ag)
                s6_rank_hints[v_ag] = r_i
        if s6_missing_vids:
            s6_batch = deps.batch_localize_grounder_v2_fn(
                s6_missing_vids,
                qa.sub_clause_ids,
                qa.sub_clauses,
                qa.sub_clause_rels,
                telemetry_list_out=vis_out.grounder_backend_telemetry,
                grounder_traces_out=(vis_out.grounder_traces if config.enable_grounder_trace else None),
                rank_hints=s6_rank_hints,
                stage_tag="stage7_fallback",
            )
            video_event_chains.update(s6_batch)

    final_results: list[RankedMoment] = []
    video_curve_cache = vis_out.video_curve_cache
    for rank_idx, moment in enumerate(s6_rerank.aggregated_moments, 1):
        vid = moment.video_id
        rep_t = moment.representative_timestamp_seconds
        kf_list = deps.video_keyframes.get(vid, [])
        v_dur = deps.video_durations.get(
            vid, (max(kf["pts_time"] for kf in kf_list) + 2.0) if kf_list else 300.0
        )

        best_idx = 0
        ts_array: list[float] = []
        exact_curve: list[float] = []
        if ablation_config in ("A0", "A1", "A2", "A3"):
            delta = min(5.0, 0.45 * v_dur)
            start_sec = max(0.0, rep_t - delta / 2.0)
            end_sec = min(v_dur, rep_t + delta / 2.0)
            if kf_list:
                best_idx = min(range(len(kf_list)), key=lambda i: abs(float(kf_list[i].get("pts_time", 0.0)) - rep_t))
        elif len(kf_list) > 1:
            ts_array = deps.video_kf_pts.get(vid) or [float(kf["pts_time"]) for kf in kf_list]
            if vid in video_curve_cache:
                exact_curve = video_curve_cache[vid][1].tolist()
            else:
                cached_pts, sims = deps.compute_video_visual_curve_fn(
                    vid, primary_q_864=primary_q_864, primary_q_768=primary_q_768, blend_768_864=True
                )
                if cached_pts:
                    ts_array = cached_pts
                video_curve_cache[vid] = (ts_array, sims)
                exact_curve = sims.tolist()

            anchor_win = vis_out.video_anchor_windows.get(vid)
            if ablation_config == "A5" and rank_idx <= 2:
                frame_vecs_768: np.ndarray | None = None
                vid_cl_curve: np.ndarray | None = None
                kf_fids_v = deps.video_kf_fids_arr.get(vid)
                n_ts = len(ts_array)
                if (
                    n_ts >= 15
                    and kf_fids_v is not None
                    and len(kf_fids_v) == n_ts
                    and deps.all_embeddings is not None
                    and len(deps.all_embeddings) > 0
                    and int(kf_fids_v.max()) < len(deps.all_embeddings)
                ):
                    frame_vecs_768 = deps.all_embeddings[kf_fids_v]
                if (
                    vis_out.clause_sims_all is not None
                    and kf_fids_v is not None
                    and len(kf_fids_v) == n_ts
                    and int(kf_fids_v.max()) < vis_out.clause_sims_all.shape[1]
                ):
                    vid_cl_curve = vis_out.clause_sims_all[:, kf_fids_v]
                vp_sub_curve = (
                    deps.videoprism_retriever.get_subclip_curve(vid, query, qa.sub_clauses)
                    if (
                        n_ts >= 15
                        and config.enable_videoprism
                        and deps.videoprism_retriever is not None
                        and deps.videoprism_retriever.available
                    )
                    else None
                )
                start_sec, end_sec, fused_boundary_curve = localize_moments_multimodal_dp(
                    timestamps=ts_array,
                    visual_scores=exact_curve,
                    v_dur=v_dur,
                    frame_vectors_768=frame_vecs_768,
                    subclip_curve=vp_sub_curve,
                    clause_curves=vid_cl_curve,
                    lexical_timestamps=lex_ts_by_vid.get(vid, ()),
                    rep_timestamp=rep_t,
                    anchor_window=anchor_win,
                    decay_lambda=0.015,
                    c_thresh=0.45,
                    max_gap_sec=4.0,
                    max_dur_ratio=0.45,
                )
                if n_ts >= 20:
                    exact_curve = fused_boundary_curve
                rep_t = 0.5 * (start_sec + end_sec)
                best_idx = min(range(n_ts), key=lambda i: abs(ts_array[i] - rep_t))
            else:
                if anchor_win is not None:
                    t_mid = (anchor_win[0] + anchor_win[1]) / 2.0
                    best_idx = min(range(len(ts_array)), key=lambda i: abs(ts_array[i] - t_mid))
                else:
                    best_idx = min(range(len(ts_array)), key=lambda i: abs(ts_array[i] - rep_t))
                start_sec, end_sec = expand_boundary_contrast(
                    ts=ts_array,
                    curve=exact_curve,
                    v_dur=v_dur,
                    anchor_idx=best_idx,
                    anchor_window=anchor_win,
                    decay_lambda=0.015,
                    c_thresh=0.45,
                    max_gap_sec=4.0,
                    max_dur_ratio=0.45,
                )
        else:
            delta = min(5.0, 0.45 * v_dur)
            start_sec = max(0.0, rep_t - delta / 2.0)
            end_sec = min(v_dur, rep_t + delta / 2.0)

        s_orig_idx, e_orig_idx, rep_orig_idx, ev_indices = _resolve_moment_frame_indices(
            kf_list, start_sec, end_sec, best_idx
        )
        chain_obj = video_event_chains.get(vid)
        if (
            chain_obj is None
            and rank_idx <= config.grounder_stage6_fallback_top_k
            and config.enable_grounder_v2
            and len(qa.sub_clauses) >= 2
            and len(kf_list) >= 2
            and ablation_config not in ("A0", "A1")
        ):
            kf_fids_fb = deps.video_kf_fids_arr.get(vid)
            ts_fb = deps.video_kf_pts.get(vid) or [float(kf["pts_time"]) for kf in kf_list]
            ords_fb = [int(kf.get("source_frame_index", i_k)) for i_k, kf in enumerate(kf_list)]
            cl_fb: np.ndarray | None = None
            emb_fb: np.ndarray | None = None
            if (
                vis_out.clause_sims_all is not None
                and kf_fids_fb is not None
                and len(kf_fids_fb) == len(ts_fb)
                and int(kf_fids_fb.max()) < vis_out.clause_sims_all.shape[1]
            ):
                cl_fb = vis_out.clause_sims_all[:, kf_fids_fb]
            if (
                kf_fids_fb is not None
                and len(kf_fids_fb) == len(ts_fb)
                and deps.all_embeddings is not None
                and len(deps.all_embeddings) > 0
                and int(kf_fids_fb.max()) < len(deps.all_embeddings)
            ):
                emb_fb = deps.all_embeddings[kf_fids_fb]
            if cl_fb is not None:
                tr_s7: dict[str, Any] | None = {} if config.enable_grounder_trace else None
                tel_s7: dict[str, Any] = {"stage": "stage7_fallback", "rank_hint": int(rank_idx - 1)}
                chain_obj = deps.localize_grounder_v2_fn(
                    vid,
                    ts_fb,
                    ords_fb,
                    cl_fb,
                    qa.sub_clause_ids,
                    qa.sub_clauses,
                    qa.sub_clause_rels,
                    frame_embs_768=emb_fb,
                    clause_embeddings=vis_out.sub_vecs_768_mat,
                    trace_out=tr_s7,
                    telemetry_out=tel_s7,
                )
                vis_out.grounder_backend_telemetry.append(tel_s7)
                if tr_s7:
                    vis_out.grounder_traces[vid] = tr_s7
                if chain_obj is not None:
                    video_event_chains[vid] = chain_obj
        ev_spans_tuple = chain_obj.to_dict_list() if chain_obj is not None else ()
        final_results.append(
            RankedMoment(
                moment_id=f"{vid}_{round(start_sec, 1)}_{round(end_sec, 1)}",
                video_id=vid,
                moment_start_seconds=round(start_sec, 2),
                moment_end_seconds=round(end_sec, 2),
                start_original_frame_index=s_orig_idx,
                end_original_frame_index=e_orig_idx,
                representative_original_frame_index=rep_orig_idx,
                representative_timestamp_seconds=round(rep_t, 2),
                ranking_score=round(float(moment.ranking_score), 5),
                match_status=moment.match_status,
                evidence_frame_indices=ev_indices,
                event_spans=ev_spans_tuple,
            )
        )

        if ablation_config == "A5" and rank_idx == 1 and len(kf_list) > 3 and exact_curve:
            extra_windows = propose_soft_nms_secondary_windows(
                ts=ts_array,
                curve=exact_curve,
                v_dur=v_dur,
                primary_start=start_sec,
                primary_end=end_sec,
                base_ranking_score=float(moment.ranking_score),
                iou_thresh=0.30,
                decay_lambda=0.015,
                c_thresh=0.45,
                max_gap_sec=4.0,
                max_dur_ratio=0.45,
            )
            for p_idx, (st_p, et_p, rep_t_p, win_p_score) in enumerate(extra_windows, 2):
                best_idx_p = min(range(len(ts_array)), key=lambda i: abs(ts_array[i] - rep_t_p))
                s_orig_p, e_orig_p, rep_orig_p, ev_indices_p = _resolve_moment_frame_indices(
                    kf_list, st_p, et_p, best_idx_p
                )
                final_results.append(
                    RankedMoment(
                        moment_id=f"{vid}_{round(st_p, 1)}_{round(et_p, 1)}_win{p_idx}",
                        video_id=vid,
                        moment_start_seconds=round(st_p, 2),
                        moment_end_seconds=round(et_p, 2),
                        start_original_frame_index=s_orig_p,
                        end_original_frame_index=e_orig_p,
                        representative_original_frame_index=rep_orig_p,
                        representative_timestamp_seconds=round(rep_t_p, 2),
                        ranking_score=round(win_p_score, 5),
                        match_status=f"{moment.match_status}+multi_window",
                        evidence_frame_indices=ev_indices_p,
                    )
                )

    final_results.sort(key=lambda m: float(m.ranking_score), reverse=True)
    final_results, cand_moments, vlm_rerank_stats = deps.apply_vlm_reranker_fn(
        query, final_results, s6_rerank.cand_moments, video_event_chains, ablation_config
    )

    t_boundary_end = time.perf_counter()

    t_parse_ms = (qa.t_parse_end - t_start) * 1000.0
    t_encode_ms = (t_encode_end - qa.t_parse_end) * 1000.0 + lex_out.t_e5_encode_ms
    t_faiss_ms = (vis_out.t_faiss_end - t_encode_end) * 1000.0
    t_fts5_ms = max(0.0, (lex_out.t_fts5_end - vis_out.t_faiss_end) * 1000.0 - lex_out.t_e5_encode_ms)
    t_fusion_ms = (t_fusion_end - lex_out.t_fts5_end) * 1000.0
    t_boundary_ms = (t_boundary_end - t_fusion_end) * 1000.0
    t_non_neural_ms = t_faiss_ms + t_fts5_ms + t_fusion_ms + t_boundary_ms
    t_total_ms = (t_boundary_end - t_start) * 1000.0

    timings = {
        "t_parse_ms": t_parse_ms,
        "t_encode_ms": t_encode_ms,
        "t_faiss_ms": t_faiss_ms,
        "t_fts5_ms": t_fts5_ms,
        "t_fusion_ms": t_fusion_ms,
        "t_boundary_ms": t_boundary_ms,
        "t_non_neural_ms": t_non_neural_ms,
        "t_total_ms": t_total_ms,
    }
    union_candidate_ids = list(
        dict.fromkeys([*lex_out.visual_candidate_ids, *clustering.lex_ordered_vids, *lex_out.caption_ordered_vids])
    )
    ranked_video_ids_default = [
        m.video_id for m in deps.build_ranked_videos_fn(final_results, cand_moments, top_k=top_k)
    ]
    pre_fusion_vis_sorted = sorted(
        lex_out.pre_fusion_vis_map.items(), key=lambda item: (-float(item[1]), str(item[0]))
    )
    after_rerank_videos = deps.build_ranked_videos_fn(final_results, cand_moments, top_k=20)
    stage_traces: dict[str, Any] = {
        "before_base_fusion": {
            "visual_candidates": [
                {
                    "rank": rank_i,
                    "video_id": vid_i,
                    "score": round(float(sc_i), 6),
                    "visual_score": round(float(sc_i), 6),
                    "ocr_rank": clustering.per_video_ocr_rank.get(vid_i),
                    "asr_rank": clustering.per_video_asr_rank.get(vid_i),
                    "caption_rank": clustering.per_video_caption_rank.get(vid_i),
                    "exact_span_match": bool(fusion.per_video_exact_span.get(vid_i, False)),
                    "evidence_status": "visual_only",
                }
                for rank_i, (vid_i, sc_i) in enumerate(pre_fusion_vis_sorted[:20], 1)
            ],
            "ocr_candidates": _dedup_lex_trace(lex_out.ocr_candidates, "ocr", clustering, fusion),
            "asr_candidates": _dedup_lex_trace(lex_out.asr_candidates, "asr", clustering, fusion),
            "caption_candidates": [
                {
                    "rank": rank_i,
                    "video_id": vid_i,
                    "caption_rank": rank_i,
                    "branches": sorted(lex_out.per_video_cap_sources.get(vid_i, ())),
                    "ocr_rank": clustering.per_video_ocr_rank.get(vid_i),
                    "asr_rank": clustering.per_video_asr_rank.get(vid_i),
                    "exact_span_match": bool(fusion.per_video_exact_span.get(vid_i, False)),
                    "evidence_status": "caption_only",
                }
                for rank_i, vid_i in enumerate(lex_out.caption_ordered_vids[:20], 1)
            ],
        },
        "before_rerank": _trace_moment_rows(
            s6_rerank.pre_rerank_sorted, s6_cands.vid_best_cluster, lex_out.pre_fusion_vis_map, clustering, fusion
        ),
        "after_rerank": _trace_moment_rows(
            after_rerank_videos, s6_cands.vid_best_cluster, lex_out.pre_fusion_vis_map, clustering, fusion
        ),
    }

    std_pool = list(final_results[:20])
    routing_plan = qa.routing_plan
    diagnostics = {
        "original_query": original_query,
        "evidence_pool_scores": [round(float(m.ranking_score), 5) for m in std_pool],
        "evidence_pool_raw_visual_scores": [
            round(float(getattr(m, "visual_score", None) if getattr(m, "visual_score", None) is not None else m.ranking_score), 5)
            for m in std_pool
        ],
        "evidence_pool_video_ids": [str(m.video_id) for m in std_pool],
        "lexical_status": (
            "complete"
            if qa.fts_query and deps.db_conn is not None and ablation_config not in ("A0", "A1", "A2")
            else "not_run"
        ),
        "modality_intent": modality_intent,
        "p85_coverage_mode": config.p85_coverage_mode,
        "stage2_retrieval_path": vis_out.stage2_retrieval_path,
        "video_proposal_stats": vis_out.video_proposal_stats,
        "stage_traces": stage_traces,
        "visual_top30_vids": set(lex_out.visual_candidate_ids[:30]),
        "visual_top120_vids": set(lex_out.visual_candidate_ids[:120]),
        "lexical_top30_vids": set(clustering.lex_ordered_vids[:30]),
        "ocr_vids": list(dict.fromkeys(c["video_id"] for c in lex_out.ocr_candidates)),
        "asr_vids": list(dict.fromkeys(c["video_id"] for c in lex_out.asr_candidates)),
        "caption_vids": lex_out.caption_ordered_vids,
        "visual_candidate_ids": lex_out.visual_candidate_ids,
        "visual_frame_depth": lex_out.visual_frame_depth,
        "visual_distinct_videos": lex_out.visual_distinct_videos,
        "union_candidate_ids": union_candidate_ids,
        "union_dedup_vids": union_candidate_ids,
        "pre_rerank_video_ids": s6_rerank.pre_rerank_video_ids,
        "shortlist_before_rerank_vids": s6_rerank.pre_rerank_video_ids,
        "a5_pool_ids": s6_rerank.a5_pool_ids,
        "clip_pool_ids": s6_rerank.clip_pool_ids,
        "reranker_input_ids": s6_rerank.reranker_input_ids,
        "ranked_video_ids": ranked_video_ids_default,
        "fused_top10_vids": set(s6_rerank.pre_rerank_video_ids[:10]),
        "all_candidate_moments": cand_moments,
        "visual_candidates": vis_out.visual_candidates[:30],
        "ocr_candidates": lex_out.ocr_candidates[:15],
        "asr_candidates": lex_out.asr_candidates[:15],
        "candidate_ltr_features": s6_cands.cand_ltr_features,
        "viterbi_modality_availability": vis_out.viterbi_availability,
        "grounder_traces": vis_out.grounder_traces,
        "grounder_backend_telemetry": vis_out.grounder_backend_telemetry,
        "feature_flags": {
            "stage2_selection_mode": config.stage2_selection_mode,
            "video_proposal_mode": config.video_proposal_mode,
            "video_proposal_top_n": config.video_proposal_top_n,
            "video_proposal_anchors_per_video": config.video_proposal_anchors_per_video,
            "video_proposal_min_pts_gap": config.video_proposal_min_pts_gap,
            "video_proposal_clip_reserve_ratio": config.video_proposal_clip_reserve_ratio,
            "disable_pure_visual_lexical_bonus": config.disable_pure_visual_lexical_bonus,
            "enable_spatial_patches": config.enable_spatial_patches,
            "enable_vlm_caption_lexical": config.enable_vlm_caption_lexical,
            "enable_vlm_caption_dense": config.enable_vlm_caption_dense,
            "enable_temporal_rerank": config.enable_temporal_rerank,
            "temporal_rerank_mode": config.temporal_rerank_mode,
            "temporal_rerank_lambda": config.temporal_rerank_lambda,
            "temporal_rerank_top_k": config.temporal_rerank_top_k,
            "temporal_rerank_window_sec": config.temporal_rerank_window_sec,
            "temporal_rerank_max_frames": config.temporal_rerank_max_frames,
            "temporal_rerank_tau": config.temporal_rerank_tau,
            "enable_clip_branch": config.enable_clip_branch,
            "enable_clip_consensus_boost": config.enable_clip_consensus_boost,
            "enable_videoprism": config.enable_videoprism,
            "clip_reserve_k": config.clip_reserve_k,
            "clip_window_size": config.clip_window_size,
            "ltr_blend_weight": config.ltr_blend_weight,
        },
        "feature_compute_counts": {
            "late_interaction_scored_candidates": s6_cands.late_interaction_scored_candidates,
            "vlm_caption_lexical_hits": lex_out.vlm_caption_lexical_hits,
            "vlm_caption_dense_hits": lex_out.vlm_caption_dense_hits,
            "temporal_rerank_scored_candidates": s6_rerank.temporal_rerank_scored_candidates,
        },
        "ltr_stats": s6_rerank.ltr_stats,
        "detector_evidence_status": {
            "frame_object_runs_present": config.has_frame_object_runs,
            "covered_videos_count": config.detector_covered_videos_count,
        },
        "clip_branch_stats": s6_rerank.clip_branch_stats,
        "clip_consensus_stats": s6_rerank.clip_consensus_stats,
        "videoprism_stats": s6_rerank.videoprism_stats,
        "temporal_rerank_stats": s6_rerank.temporal_rerank_stats,
        "vlm_rerank_enabled": bool(config.vlm_rerank_enabled),
        "vlm_rerank_stats": vlm_rerank_stats,
        "fast_reranker": {"mode": config.fast_reranker_mode, "applied": False, "fallback": True},
        "query_plan_mode": routing_plan.routing_mode if routing_plan is not None else None,
        "parser_status": str(
            getattr(getattr(getattr(routing_plan, "query_graph", None), "parser", None), "status", None)
            or ("rule" if qa.event_chain_source == "rule_event_chain" else "unknown")
        ),
        "event_clauses": list(qa.sub_clauses),
        "event_clause_ids": list(qa.sub_clause_ids),
        "event_relations_to_prev": list(qa.sub_clause_rels),
        "temporal_edges": [dict(e) for e in qa.temporal_edges],
        "event_chain_source": qa.event_chain_source,
        "embedding_source": "store" if vis_out.prefetched_vpg else "none",
        "online_text_encoded": False,
        "active_mb_backbones": ["pe_bigg", "pe_l", "sig400"] if vis_out.prefetched_vpg else [],
        "fallback_reason": stage2_fallback_reason,
        "query_plan_cache_hit": routing_plan.cache_hit if routing_plan is not None else None,
        "llm_enabled": bool(getattr(getattr(deps.query_decomposer, "llm_backend", None), "enabled", False)),
        "query_plan_prompt_version": getattr(deps.query_decomposer, "prompt_version", None),
        "query_decomposer_stats": (
            deps.query_decomposer.get_stats() if hasattr(deps.query_decomposer, "get_stats") else None
        ),
        "degraded": deps.build_degraded_diagnostics_fn(ablation_config),
        "translation": dict(config.last_translation_info) if config.last_translation_info else None,
    }

    # Stage 7: Video Diversity Aggregation & RankedMoment Output
    if ranking_mode == "diverse_video":
        seen_vids: set[str] = set()
        diverse_moments: list[RankedMoment] = []
        for m in final_results:
            if m.video_id not in seen_vids:
                seen_vids.add(m.video_id)
                diverse_moments.append(m)
        out_moments = diverse_moments[:top_k]
    else:
        out_moments = final_results[:top_k]
    return FinalizeMomentsOutput(
        moments=out_moments,
        timings=timings,
        diagnostics=diagnostics,
        active_query_sims=None,
    )
