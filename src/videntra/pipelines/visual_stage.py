"""Stage 2 (FAISS/alignment/VPG prefetch) and Stage 2b (parallel VideoPrism) orchestration."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import time
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.indexing.augmented_vector import build_query_864d_vector
from videntra.query.schemas import ModalityRoutingPlan
from videntra.relations.entities import compute_object_verification_boost
from videntra.retrieval.alignment import (
    EventChainLocalizationResult,
    align_sequential_keyframe_clauses,
    localize_event_chain_dp,
    temporal_sinkhorn_alignment_score,
)
from videntra.retrieval.result_assembly import (
    fast_object_boost_from_summary as _fast_object_boost_from_summary,
)
from videntra.retrieval.videoprism_branch import VideoPrismRetrievalResult
from videntra.retrieval.visual import ensemble_clause_scores

from .context import VisualRetrievalStageOutput


def run_visual_and_videoprism_stage(
    pipeline: Any,
    *,
    query: str,
    ablation_config: str,
    filters: dict[str, Any] | None,
    routing_plan: ModalityRoutingPlan | None,
    sub_clauses: Sequence[str],
    sub_clause_ids: Sequence[str],
    sub_clause_rels: Sequence[str],
    obj_reqs: Sequence[Mapping[str, Any]],
    batch_vecs: np.ndarray,
    primary_q_768: np.ndarray,
    primary_q_864: np.ndarray,
    primary_q_864_mat: np.ndarray,
) -> tuple[VisualRetrievalStageOutput, dict[str, float]]:
    """Execute Stage 2 (visual/multi-clause/alignment) and Stage 2b (parallel VideoPrism)."""
    ntotal_aug = int(pipeline.aug_index.ntotal) if pipeline.aug_index is not None else len(pipeline.augmented_embeddings)
    avg_kf_per_vid = float(ntotal_aug) / max(1.0, float(len(pipeline.video_keyframes)))
    density_scale = min(2.5, max(1.0, avg_kf_per_vid / 10.0))
    search_depth = min(ntotal_aug, int(round(pipeline.search_depth * density_scale)))
    visual_candidates: list[dict[str, Any]] = []
    video_anchor_windows: dict[str, tuple[float, float]] = {}
    video_event_chains: dict[str, EventChainLocalizationResult] = {}
    vpg_rerank_signals: dict[str, tuple[float, float]] = {}
    video_min_clause_sim: dict[str, float] = {}
    video_seq_scores: dict[str, float] = {}
    grounder_traces: dict[str, dict[str, Any]] = {}
    grounder_backend_telemetry: list[dict[str, Any]] = []
    viterbi_availability: dict[str, dict[str, str]] = {}
    stage2_retrieval_path = "uninitialized"
    prefetched_vpg: dict[str, EventChainLocalizationResult] = {}
    active_sims_768_all: np.ndarray | None = None
    active_sims_864_all: np.ndarray | None = None
    active_sims_comb_all: np.ndarray | None = None
    clause_sims_all: np.ndarray | None = None
    sub_vecs_768_mat: np.ndarray | None = None
    pipeline._active_query_sims = None
    video_proposal_stats: dict[str, Any] = {
        "mode": pipeline.video_proposal_mode,
        "selected_videos_count": 0,
        "clip_reserved_count": 0,
        "anchors_emitted": 0,
        "top10_videos": [],
    }

    if sub_clauses and ablation_config not in ("A0", "A1"):
        sub_vecs_768 = batch_vecs[2:]
        sub_vecs_768_mat = np.asarray(sub_vecs_768, dtype=np.float32)
        sub_q_864 = [
            build_query_864d_vector(sv, sc, pipeline.coco_idf_map)
            for sv, sc in zip(sub_vecs_768, sub_clauses)
        ]
        sub_q_864_mat = np.vstack([np.asarray(sv, dtype=np.float32).reshape(1, -1) for sv in sub_q_864])
        all_864_vecs = np.vstack([primary_q_864_mat, sub_q_864_mat])
        has_matched_768 = (
            pipeline.all_embeddings is not None
            and len(pipeline.all_embeddings) == len(pipeline.augmented_embeddings)
            and len(pipeline.augmented_embeddings) > 0
        )
        if has_matched_768:
            all_768_vecs = np.vstack([primary_q_768] + [sv.reshape(1, -1) for sv in sub_vecs_768])
            all_sims_768, all_sims_864 = pipeline._compute_768_and_864_sims(all_768_vecs, all_864_vecs)
            active_sims_768_all = all_sims_768[0]
            active_sims_864_all = all_sims_864[0]
            all_sims_mat = (0.70 * all_sims_768 + 0.30 * all_sims_864).astype(np.float32)
            active_sims_comb_all = all_sims_mat[0]
        else:
            all_sims_864 = (pipeline.augmented_embeddings @ np.ascontiguousarray(all_864_vecs.T, dtype=np.float32)).T
            active_sims_864_all = all_sims_864[0]
            all_sims_mat = all_sims_864
            active_sims_comb_all = active_sims_864_all
        clause_sims_all = all_sims_mat[1:] if len(all_sims_mat) > 1 else None
        valid_mask = pipeline._build_stage2_valid_mask(all_sims_mat.shape[1], filters)
        k_part = min(search_depth, int(np.count_nonzero(valid_mask)))
        stage2_retrieval_path = "multiclause_exact_numpy"

        ids_batch_list: list[np.ndarray] = []
        scores_batch_list: list[np.ndarray] = []
        for row_sims in all_sims_mat:
            top_fids, top_scores = pipeline._select_topk_valid_frames(row_sims, valid_mask, k_part)
            ids_batch_list.append(np.asarray(top_fids, dtype=np.int64))
            scores_batch_list.append(np.asarray(top_scores, dtype=np.float32))

        full_scores = scores_batch_list[0] if scores_batch_list else np.zeros(0, dtype=np.float32)
        full_ids = ids_batch_list[0] if ids_batch_list else np.zeros(0, dtype=np.int64)
        full_map = dict(zip(full_ids.tolist(), full_scores.tolist()))
        clause_maps = [
            dict(zip(ids_batch_list[i + 1].tolist(), scores_batch_list[i + 1].tolist()))
            for i in range(len(sub_clauses))
        ]

        cand_faiss_ids = set(full_ids.tolist())
        for c_ids in ids_batch_list[1:]:
            cand_faiss_ids.update(c_ids.tolist())
        cand_vids = {
            pipeline.keyframe_map[fid]["video_id"]
            for fid in cand_faiss_ids
            if fid in pipeline.keyframe_map
        }

        vid_full_max: dict[str, float] = defaultdict(float)
        vid_clause_max: dict[str, list[float]] = defaultdict(lambda: [0.0] * len(sub_clauses))
        for fid in cand_faiss_ids:
            if fid not in pipeline.keyframe_map:
                continue
            vid = pipeline.keyframe_map[fid]["video_id"]
            if fid in full_map and full_map[fid] > vid_full_max[vid]:
                vid_full_max[vid] = float(full_map[fid])
            for i, cm in enumerate(clause_maps):
                if fid in cm and cm[fid] > vid_clause_max[vid][i]:
                    vid_clause_max[vid][i] = float(cm[fid])

        is_long_multievent = len(sub_clauses) >= 3 or len(query.split()) > 30
        vid_prelim_scores: dict[str, float] = {}
        for vid in cand_vids:
            s_full = vid_full_max.get(vid, 0.0)
            cl_vals = vid_clause_max[vid]
            s_cl_avg = sum(cl_vals) / max(1, len(cl_vals))
            s_cl_min = min(cl_vals) if cl_vals else 0.0
            s_cl_maxsim = 0.75 * s_cl_avg + 0.25 * s_cl_min
            if is_long_multievent and len(sub_clauses) >= 2:
                vid_prelim_scores[vid] = 0.35 * s_full + 0.65 * s_cl_maxsim
            else:
                vid_prelim_scores[vid] = 0.65 * s_full + 0.35 * s_cl_avg

        top_aligned_vids = sorted(cand_vids, key=lambda v: (-vid_prelim_scores.get(v, 0.0), v))[:35]
        vpg_batch_active = False
        if pipeline.enable_grounder_v2 and len(sub_clauses) >= 2 and pipeline.multibackbone_features_dir is not None:
            vpg_top_vids = top_aligned_vids[: pipeline.grounder_v2_top_k_videos]
            prefetched_vpg = pipeline._batch_localize_with_grounder_v2(
                vpg_top_vids,
                sub_clause_ids,
                sub_clauses,
                sub_clause_rels,
                vpg_signals_out=vpg_rerank_signals,
                telemetry_list_out=grounder_backend_telemetry,
                grounder_traces_out=(grounder_traces if pipeline.enable_grounder_trace else None),
                rank_hints={v: r for r, v in enumerate(vpg_top_vids)},
                stage_tag="stage2",
            )
            vpg_batch_active = bool(prefetched_vpg)

        for cvid_rank, cvid in enumerate(top_aligned_vids):
            kf_list = pipeline.video_keyframes.get(cvid, [])
            if len(kf_list) >= 2:
                cand_ts = pipeline.video_kf_pts.get(cvid) or [kf["pts_time"] for kf in kf_list]
                cand_mat = pipeline.video_kf_matrix.get(cvid)
                if cand_mat is None:
                    kf_fids = [int(kf["faiss_id"]) for kf in kf_list]
                    cand_mat = pipeline.augmented_embeddings[kf_fids]
                use_se_viterbi = (
                    routing_plan is not None
                    and (
                        routing_plan.routing_mode == "llm_compact"
                        or routing_plan.has_temporal_constraints
                    )
                    and len(sub_q_864) >= 2
                    and cand_mat.shape[0] >= 2
                    and (
                        routing_plan.has_temporal_constraints
                        or (len(routing_plan.ocr_phrases) + len(routing_plan.asr_phrases)) >= 1
                    )
                )
                clause_frame_sims: np.ndarray | None = None
                cvid_fids = pipeline.video_kf_fids.get(cvid) or [int(kf["faiss_id"]) for kf in kf_list]
                if has_matched_768:
                    if len(cvid_fids) == len(cand_ts) and all(0 <= fid < all_sims_mat.shape[1] for fid in cvid_fids):
                        clause_frame_sims = all_sims_mat[1:, cvid_fids]
                if clause_frame_sims is None:
                    clause_frame_sims = sub_q_864_mat @ cand_mat.T
                per_clause_max = np.max(clause_frame_sims, axis=1)
                mv_set_sim = 0.65 * float(np.mean(per_clause_max)) + 0.35 * float(np.min(per_clause_max))
                video_min_clause_sim[cvid] = float(np.min(per_clause_max))

                if vpg_batch_active and cvid_rank >= pipeline.grounder_v2_top_k_videos and cvid not in prefetched_vpg:
                    video_seq_scores[cvid] = mv_set_sim
                    continue

                seq_score = 0.0
                anchor_win: tuple[float, float] | None = None
                cand_ords = [int(kf.get("source_frame_index", i_k)) for i_k, kf in enumerate(kf_list)]
                frame_embs_768: np.ndarray | None = None
                if (
                    has_matched_768
                    and len(cvid_fids) == len(cand_ts)
                    and pipeline.all_embeddings is not None
                    and len(pipeline.all_embeddings) > 0
                ):
                    kf_fids_np = np.asarray(cvid_fids, dtype=np.int64)
                    if int(kf_fids_np.max()) < len(pipeline.all_embeddings):
                        frame_embs_768 = pipeline.all_embeddings[kf_fids_np]

                if cvid in prefetched_vpg:
                    gv2_res = prefetched_vpg[cvid]
                    video_event_chains[cvid] = gv2_res
                    anchor_win = (float(gv2_res.overall_start_sec), float(gv2_res.overall_end_sec))
                    cand_ts_np = np.asarray(cand_ts, dtype=np.float64)
                    span_sims: list[float] = []
                    for k_sp, sp in enumerate(gv2_res.spans):
                        in_sp = (cand_ts_np >= sp.start_sec) & (cand_ts_np <= sp.end_sec)
                        span_sims.append(
                            float(np.mean(clause_frame_sims[k_sp, in_sp]))
                            if np.any(in_sp)
                            else float(per_clause_max[k_sp])
                        )
                    dom_bonus = 0.05 * float(np.clip(gv2_res.directional_order_margin, -2.0, 2.0))
                    seq_score = float(np.mean(span_sims)) + dom_bonus
                elif (
                    pipeline.enable_grounder_v2
                    and len(sub_clauses) >= 2
                    and cvid_rank < pipeline.grounder_v2_top_k_videos
                ):
                    tr_s2: dict[str, Any] | None = {} if pipeline.enable_grounder_trace else None
                    tel_s2: dict[str, Any] = {"stage": "stage2", "rank_hint": int(cvid_rank)}
                    gv2_res = pipeline._localize_with_grounder_v2(
                        cvid,
                        cand_ts,
                        cand_ords,
                        clause_frame_sims,
                        sub_clause_ids,
                        sub_clauses,
                        sub_clause_rels,
                        frame_embs_768=frame_embs_768,
                        clause_embeddings=sub_vecs_768_mat,
                        trace_out=tr_s2,
                        telemetry_out=tel_s2,
                    )
                    grounder_backend_telemetry.append(tel_s2)
                    if "vpg_vid_match" in tel_s2 and "vpg_span_align" in tel_s2:
                        vpg_rerank_signals[cvid] = (
                            float(tel_s2["vpg_vid_match"]),
                            float(tel_s2["vpg_span_align"]),
                        )
                    if tr_s2:
                        grounder_traces[cvid] = tr_s2
                    if gv2_res is not None:
                        video_event_chains[cvid] = gv2_res
                        anchor_win = (float(gv2_res.overall_start_sec), float(gv2_res.overall_end_sec))
                        cand_ts_np = np.asarray(cand_ts, dtype=np.float64)
                        span_sims = []
                        for k_sp, sp in enumerate(gv2_res.spans):
                            in_sp = (cand_ts_np >= sp.start_sec) & (cand_ts_np <= sp.end_sec)
                            span_sims.append(
                                float(np.mean(clause_frame_sims[k_sp, in_sp]))
                                if np.any(in_sp)
                                else float(per_clause_max[k_sp])
                            )
                        dom_bonus = 0.05 * float(np.clip(gv2_res.directional_order_margin, -2.0, 2.0))
                        seq_score = float(np.mean(span_sims)) + dom_bonus

                if use_se_viterbi and cvid not in video_event_chains:
                    w_ocr_v = 0.7 if routing_plan.has_explicit_ocr_intent else 0.4
                    w_asr_v = 0.7 if routing_plan.has_explicit_asr_intent else 0.4
                    ocr_curves, asr_curves, modal_avail = pipeline._build_clause_multimodal_curves(
                        cvid,
                        cand_ts,
                        sub_clauses,
                        routing_plan.ocr_phrases,
                        routing_plan.asr_phrases,
                    )
                    viterbi_availability[cvid] = modal_avail
                    chain_res = localize_event_chain_dp(
                        timestamps_sec=cand_ts,
                        event_vis_curves=clause_frame_sims,
                        clause_ids=sub_clause_ids,
                        clause_texts=sub_clauses,
                        relations_to_prev=sub_clause_rels,
                        event_ocr_curves=ocr_curves,
                        event_asr_curves=asr_curves,
                        event_weights=[(1.0, w_ocr_v, w_asr_v)] * len(sub_q_864),
                        frame_ordinals=cand_ords,
                        v_dur_sec=pipeline.video_durations.get(cvid),
                        max_gap_sec=35.0,
                    )
                    if chain_res is not None:
                        seq_score = float(chain_res.avg_score)
                        anchor_win = (float(chain_res.overall_start_sec), float(chain_res.overall_end_sec))
                        video_event_chains[cvid] = chain_res
                if anchor_win is None:
                    seq_score, anchor_win = align_sequential_keyframe_clauses(
                        cand_matrix=cand_mat,
                        cand_timestamps=cand_ts,
                        clause_vectors=sub_q_864,
                        max_transition_sec=35.0,
                        precomputed_clause_curves=clause_frame_sims,
                    )
                    if len(sub_clauses) >= 2 and clause_frame_sims.shape[0] >= 2:
                        chain_res_vis = localize_event_chain_dp(
                            timestamps_sec=cand_ts,
                            event_vis_curves=clause_frame_sims,
                            clause_ids=sub_clause_ids,
                            clause_texts=sub_clauses,
                            relations_to_prev=sub_clause_rels,
                            frame_ordinals=cand_ords,
                            v_dur_sec=pipeline.video_durations.get(cvid),
                            max_gap_sec=45.0,
                        )
                        if chain_res_vis is not None:
                            video_event_chains[cvid] = chain_res_vis
                if len(sub_clauses) >= 2 and clause_frame_sims.shape[0] >= 2:
                    t_sot_score = temporal_sinkhorn_alignment_score(
                        clause_frame_sims,
                        timestamps_sec=cand_ts,
                        max_gap_sec=35.0,
                    )
                    multi_clause_blend = 0.70 * mv_set_sim + 0.30 * t_sot_score
                    seq_score = (0.80 * seq_score + 0.20 * multi_clause_blend) if seq_score > 0.0 else multi_clause_blend
                video_seq_scores[cvid] = seq_score
                if anchor_win is not None:
                    video_anchor_windows[cvid] = anchor_win

        if is_long_multievent and len(sub_clauses) >= 2:
            seq_weight = 0.55
        elif routing_plan is not None and routing_plan.routing_mode == "llm_compact" and routing_plan.has_temporal_constraints:
            seq_weight = 0.45
        else:
            seq_weight = 0.35
        scored_visual: list[tuple[int, float]] = []
        for fid in cand_faiss_ids:
            if fid not in pipeline.keyframe_map:
                continue
            if fid in full_map:
                s_full = float(full_map[fid])
            else:
                s_full_864 = float(np.dot(pipeline.augmented_embeddings[fid], primary_q_864.flatten()))
                if has_matched_768:
                    s_full_768 = float(np.dot(pipeline.all_embeddings[fid], primary_q_768.flatten()))
                    s_full = 0.70 * s_full_768 + 0.30 * s_full_864
                else:
                    s_full = s_full_864
            vid = pipeline.keyframe_map[fid]["video_id"]
            if vid in video_seq_scores:
                s_comb = (1.0 - seq_weight) * s_full + seq_weight * video_seq_scores[vid]
            else:
                c_scores = [float(cm.get(fid, 0.0)) for cm in clause_maps]
                s_comb = ensemble_clause_scores(full_score=s_full, clause_scores=c_scores)
            scored_visual.append((int(fid), float(s_comb)))

        scored_visual.sort(key=lambda x: (-x[1], x[0]))
        if pipeline.video_proposal_mode != "frame_topk":
            vis_hits, video_proposal_stats = pipeline._build_video_level_visual_proposals(
                scored_visual, None, primary_q_768, filters
            )
        else:
            vis_hits = scored_visual[:search_depth]
    elif ablation_config == "A0":
        if pipeline.all_embeddings is not None and len(pipeline.all_embeddings) > 0:
            sims_768_all = (pipeline.all_embeddings @ primary_q_768.reshape(-1)).astype(np.float32)
            active_sims_768_all = sims_768_all
            valid_mask = pipeline._build_stage2_valid_mask(len(sims_768_all), filters)
            stage2_retrieval_path = "a0_exact_numpy"
            if pipeline.video_proposal_mode != "frame_topk":
                vis_hits, video_proposal_stats = pipeline._build_video_level_visual_proposals(
                    sims_768_all, valid_mask, primary_q_768, filters
                )
            else:
                top_fids, top_scores = pipeline._select_topk_valid_frames(sims_768_all, valid_mask, search_depth)
                vis_hits = list(zip(top_fids, top_scores))
        elif pipeline.index is not None and pipeline.index.ntotal > 0:
            stage2_retrieval_path = "a0_faiss_fallback"
            fetch_k = (
                min(int(pipeline.index.ntotal), max(search_depth * 4, search_depth + 256))
                if filters
                else min(int(pipeline.index.ntotal), search_depth)
            )
            sc_768, id_768 = pipeline.index.search(primary_q_768, fetch_k)
            scored_a0 = [
                (int(fid), float(sc))
                for fid, sc in zip(id_768[0], sc_768[0])
                if int(fid) in pipeline.keyframe_map
                and pipeline._video_passes_filters(pipeline.keyframe_map[int(fid)]["video_id"], filters)
            ]
            scored_a0.sort(key=lambda x: (-x[1], x[0]))
            if pipeline.video_proposal_mode != "frame_topk":
                vis_hits, video_proposal_stats = pipeline._build_video_level_visual_proposals(
                    scored_a0, None, primary_q_768, filters
                )
            else:
                vis_hits = scored_a0[:search_depth]
        else:
            stage2_retrieval_path = "a0_empty"
            vis_hits = []
    else:
        w_768, w_864 = 0.70, 0.30
        has_matched_768_single = (
            pipeline.all_embeddings is not None
            and pipeline.augmented_embeddings is not None
            and len(pipeline.all_embeddings) == len(pipeline.augmented_embeddings)
            and len(pipeline.augmented_embeddings) > 0
        )
        if has_matched_768_single:
            sims_768_all, sims_864_all = pipeline._compute_768_and_864_sims(
                primary_q_768.reshape(-1),
                primary_q_864_mat.reshape(-1),
            )
            active_sims_768_all = sims_768_all
            active_sims_864_all = sims_864_all
            valid_mask = pipeline._build_stage2_valid_mask(len(sims_864_all), filters)
            if pipeline.stage2_selection_mode == "exact":
                stage2_retrieval_path = "exact_blended_numpy"
                sims_comb_all = (w_768 * sims_768_all + w_864 * sims_864_all).astype(np.float32)
                active_sims_comb_all = sims_comb_all
                if pipeline.video_proposal_mode != "frame_topk":
                    vis_hits, video_proposal_stats = pipeline._build_video_level_visual_proposals(
                        sims_comb_all, valid_mask, primary_q_768, filters
                    )
                else:
                    top_fids, top_scores = pipeline._select_topk_valid_frames(sims_comb_all, valid_mask, search_depth)
                    vis_hits = list(zip(top_fids, top_scores))
            else:
                stage2_retrieval_path = "legacy_union_numpy"
                top768_fids, _ = pipeline._select_topk_valid_frames(sims_768_all, valid_mask, search_depth)
                top864_fids, _ = pipeline._select_topk_valid_frames(sims_864_all, valid_mask, search_depth)
                cand_fids_arr = np.unique(np.asarray(top768_fids + top864_fids, dtype=np.int64))
                if cand_fids_arr.size == 0:
                    vis_hits = []
                else:
                    sims_comb = (w_768 * sims_768_all[cand_fids_arr] + w_864 * sims_864_all[cand_fids_arr]).astype(np.float32)
                    scored_union = [(int(cand_fids_arr[i]), float(sims_comb[i])) for i in range(cand_fids_arr.size)]
                    scored_union.sort(key=lambda x: (-x[1], x[0]))
                    if pipeline.video_proposal_mode != "frame_topk":
                        vis_hits, video_proposal_stats = pipeline._build_video_level_visual_proposals(
                            scored_union, None, primary_q_768, filters
                        )
                    else:
                        vis_hits = scored_union[:search_depth]
        else:
            stage2_retrieval_path = "faiss_fallback"
            if pipeline.aug_index is not None and pipeline.aug_index.ntotal > 0:
                fetch_k = (
                    min(int(pipeline.aug_index.ntotal), max(search_depth * 4, search_depth + 256))
                    if filters
                    else min(int(pipeline.aug_index.ntotal), search_depth)
                )
                _, id_864 = pipeline.aug_index.search(primary_q_864_mat, fetch_k)
                raw_ids_864 = [int(x) for x in id_864[0].tolist()]
            else:
                sims_864_all = (pipeline.augmented_embeddings @ primary_q_864_mat.reshape(-1)).astype(np.float32)
                valid_mask_864 = pipeline._build_stage2_valid_mask(len(sims_864_all), filters)
                raw_ids_864, _ = pipeline._select_topk_valid_frames(sims_864_all, valid_mask_864, search_depth)

            if pipeline.index is not None and pipeline.index.ntotal > 0:
                fetch_768 = (
                    min(int(pipeline.index.ntotal), max(search_depth * 4, search_depth + 256))
                    if filters
                    else min(int(pipeline.index.ntotal), search_depth)
                )
                _, id_768 = pipeline.index.search(primary_q_768, fetch_768)
                raw_ids_768 = [int(x) for x in id_768[0].tolist()]
            else:
                raw_ids_768 = []

            cand_fids = [
                fid
                for fid in dict.fromkeys(raw_ids_768 + raw_ids_864)
                if fid in pipeline.keyframe_map
                and pipeline._video_passes_filters(pipeline.keyframe_map[fid]["video_id"], filters)
            ]
            if not cand_fids:
                vis_hits = []
            else:
                if pipeline.all_embeddings is not None and len(pipeline.all_embeddings) > max(cand_fids, default=-1):
                    cand_mat_768 = pipeline.all_embeddings[cand_fids]
                elif pipeline.augmented_embeddings is not None and len(pipeline.augmented_embeddings) > max(cand_fids, default=-1):
                    cand_mat_768 = pipeline.augmented_embeddings[cand_fids, :768]
                else:
                    cand_mat_768 = np.zeros((len(cand_fids), 768), dtype=np.float32)
                cand_mat_864 = pipeline.augmented_embeddings[cand_fids]
                sims_768 = (cand_mat_768 @ primary_q_768.T).flatten()
                sims_864 = (cand_mat_864 @ primary_q_864_mat.T).flatten()
                sims_comb = w_768 * sims_768 + w_864 * sims_864
                scored_visual = [(int(cand_fids[i]), float(sims_comb[i])) for i in range(len(cand_fids))]
                scored_visual.sort(key=lambda x: (-x[1], x[0]))
                if pipeline.video_proposal_mode != "frame_topk":
                    vis_hits, video_proposal_stats = pipeline._build_video_level_visual_proposals(
                        scored_visual, None, primary_q_768, filters
                    )
                else:
                    vis_hits = scored_visual[:search_depth]

    if pipeline.video_proposal_mode == "frame_topk" and len(vis_hits) > pipeline.search_depth:
        vis_hits = pipeline._deduplicate_burst_visual_hits(
            vis_hits, pipeline.keyframe_map, pipeline.search_depth, min_pts_gap=0.55
        )

    for fid, raw_score in vis_hits:
        info = pipeline.keyframe_map[fid]
        vid = info["video_id"]
        t_sec = info["pts_time"]
        final_score = raw_score
        obj_boost = 0.0
        if obj_reqs and ablation_config != "A0":
            detector_ran = vid in pipeline.detector_covered_videos
            obj_summary = pipeline.keyframe_obj_summary.get(fid)
            if obj_summary is not None:
                obj_boost = _fast_object_boost_from_summary(obj_reqs, obj_summary, detector_ran=detector_ran)
            else:
                nearby_objs = pipeline.keyframe_obj_window.get(fid)
                if nearby_objs is None:
                    v_objs = pipeline.video_objects.get(vid, [])
                    if v_objs:
                        pts_arr = pipeline.video_obj_pts.get(vid)
                        if pts_arr is not None:
                            lo_idx = bisect_left(pts_arr, t_sec - 3.5)
                            hi_idx = bisect_right(pts_arr, t_sec + 3.5)
                            nearby_objs = v_objs[lo_idx:hi_idx]
                        else:
                            nearby_objs = [o for o in v_objs if (t_sec - 3.5) <= o["pts_sec"] <= (t_sec + 3.5)]
                    else:
                        nearby_objs = []
                obj_boost = compute_object_verification_boost(obj_reqs, nearby_objs, detector_ran=detector_ran)
            final_score += 0.08 * obj_boost

        visual_candidates.append({
            "video_id": vid,
            "timestamp_sec": t_sec,
            "score": float(final_score),
            "branch": "visual",
            "branch_provenance": {"visual"},
            "faiss_id": fid,
            "obj_boost": float(obj_boost),
        })

    pipeline._active_query_sims = {
        "q_864": primary_q_864,
        "q_768": primary_q_768,
        "sims_768_all": active_sims_768_all,
        "sims_864_all": active_sims_864_all,
        "sims_comb_all": active_sims_comb_all,
    }
    t_faiss_end = time.perf_counter()

    # Stage 2b (Step D): Parallel VideoPrism-LvT-B Clip + Sub-clip Retrieval
    vp_retrieval_res: VideoPrismRetrievalResult | None = None
    vp_rank_map: dict[str, int] = {}
    if (
        pipeline.enable_videoprism
        and pipeline.videoprism_retriever is not None
        and pipeline.videoprism_retriever.available
        and ablation_config == "A5"
    ):
        allowed_vids_vp: set[str] | None = None
        if filters:
            allowed_vids_vp = {
                v for v in pipeline.videoprism_retriever.video_ids if pipeline._video_passes_filters(v, filters)
            }
        vp_retrieval_res = pipeline.videoprism_retriever.retrieve_parallel(
            query=query,
            clauses=sub_clauses,
            top_n=pipeline.videoprism_top_n,
            allowed_video_ids=allowed_vids_vp,
        )
        if vp_retrieval_res.status == "ok":
            vp_rank_map = {vid: r for r, (vid, _) in enumerate(vp_retrieval_res.ranked_videos, 1)}

    return (
        VisualRetrievalStageOutput(
            visual_candidates=visual_candidates,
            video_anchor_windows=video_anchor_windows,
            video_event_chains=video_event_chains,
            vpg_rerank_signals=vpg_rerank_signals,
            video_min_clause_sim=video_min_clause_sim,
            stage2_retrieval_path=stage2_retrieval_path,
            prefetched_vpg=prefetched_vpg,
            active_sims_768_all=active_sims_768_all,
            active_sims_864_all=active_sims_864_all,
            active_sims_comb_all=active_sims_comb_all,
            clause_sims_all=clause_sims_all,
            sub_vecs_768_mat=sub_vecs_768_mat,
            video_proposal_stats=video_proposal_stats,
            vp_retrieval_res=vp_retrieval_res,
            vp_rank_map=vp_rank_map,
            grounder_traces=grounder_traces,
            grounder_backend_telemetry=grounder_backend_telemetry,
            viterbi_availability=viterbi_availability,
            t_faiss_end=t_faiss_end,
        ),
        video_seq_scores,
    )
