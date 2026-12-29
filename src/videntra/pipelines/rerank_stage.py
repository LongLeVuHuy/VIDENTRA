"""Stage 6 candidate feature assembly and multi-signal reranking (VideoPrism, LTR, Clip, Temporal, VPG)."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.query.schemas import ModalityRoutingPlan
from videntra.ranking.features import (
    LTR_FEATURE_NAMES,
    LTR_FEATURE_NAMES_V2,
    compute_query_z_scores,
)
from videntra.retrieval.alignment import (
    EventChainLocalizationResult,
    query_guided_temporal_attention_score,
)
from videntra.retrieval.clip_branch import ClipBranchScoreResult
from videntra.retrieval.videoprism_branch import VideoPrismRetrievalResult
from videntra.retrieval.visual import RankedMoment


@dataclass(slots=True)
class Stage6CandidatesOutput:
    """Intermediate Stage 6 candidate moments and LTR feature map."""

    cand_moments: list[RankedMoment]
    cand_ltr_features: dict[str, dict[str, Any]]
    vid_best_cluster: dict[str, dict[str, Any]]
    late_interaction_scored_candidates: int


@dataclass(slots=True)
class Stage6RerankOutput:
    """Post-rerank candidate list, top-K aggregated pool, and reranker telemetry."""

    cand_moments: list[RankedMoment]
    aggregated_moments: list[RankedMoment]
    pre_rerank_sorted: list[RankedMoment]
    pre_rerank_video_ids: list[str]
    a5_pool_ids: list[str]
    clip_pool_ids: list[str]
    reranker_input_ids: list[str]
    videoprism_stats: dict[str, Any]
    ltr_stats: dict[str, Any]
    clip_branch_stats: dict[str, Any]
    clip_consensus_stats: dict[str, Any]
    temporal_rerank_stats: dict[str, Any]
    temporal_rerank_scored_candidates: int


def build_stage6_candidates(
    pipeline: Any,
    *,
    query: str,
    ablation_config: str,
    filters: dict[str, Any] | None,
    routing_plan: ModalityRoutingPlan | None,
    sub_clauses: Sequence[str],
    high_spec_tokens: set[str],
    proper_nouns_lower: set[str],
    quoted_phrases: Sequence[str],
    visual_candidates: Sequence[Mapping[str, Any]],
    clusters: Sequence[dict[str, Any]],
    clusters_by_video: Mapping[str, Sequence[dict[str, Any]]],
    by_video_raw: Mapping[str, list[tuple[float, float, float, float, str]]],
    video_seq_scores: Mapping[str, float],
    video_min_clause_sim: Mapping[str, float],
    active_sims_768_all: np.ndarray | None,
    clause_sims_all: np.ndarray | None,
    primary_q_768: np.ndarray,
    primary_q_864: np.ndarray,
) -> Stage6CandidatesOutput:
    """Aggregate cluster scores per video and compute LTR/spatial/attention features."""
    z_stats = compute_query_z_scores([float(c["score"]) for c in visual_candidates], top_k=120)
    vid_best_cluster: dict[str, dict[str, Any]] = {}
    for cl in clusters:
        vid_c = cl["video_id"]
        prev = vid_best_cluster.get(vid_c)
        if prev is None or float(cl["visual_sim"]) > float(prev["visual_sim"]):
            vid_best_cluster[vid_c] = cl

    sp_enabled, _ = pipeline._is_spatial_patches_enabled(ablation_config)
    sa_query_ctx = (
        pipeline.spatial_action_verifier.prepare_query_context(
            query,
            sub_clauses,
            query_graph=(routing_plan.query_graph if routing_plan is not None else None),
        )
        if ablation_config not in ("A0", "A1", "A2", "A3")
        else None
    )
    late_interaction_scored_candidates = 0
    cand_moments: list[RankedMoment] = []
    cand_ltr_features: dict[str, dict[str, Any]] = {}
    k_high_len = len(high_spec_tokens)
    sa_has_obj_or_motion = sa_query_ctx is not None and bool(
        sa_query_ctx.get("obj_reqs")
        or sa_query_ctx.get("spatial_rels")
        or sa_query_ctx.get("has_motion_cue")
    )
    sa_has_order = sa_query_ctx is not None and bool(
        sa_query_ctx.get("has_order_cue") or len(sub_clauses) >= 2
    )
    if len(by_video_raw) <= 25:
        top_heavy_vids = set(by_video_raw.keys())
    else:
        top_heavy_vids = {
            v
            for v, _ in sorted(
                ((v_k, max(x[0] for x in v_items)) for v_k, v_items in by_video_raw.items()),
                key=lambda kv: (-kv[1], kv[0]),
            )[:25]
        }

    tc_score_by_vid: dict[str, float] = {}
    tc_mat = pipeline.temporal_context_768
    if tc_mat is not None and len(tc_mat) > 0 and primary_q_768 is not None and by_video_raw:
        tc_n = len(tc_mat)
        tc_vids: list[str] = []
        tc_fids: list[int] = []
        for vid_tc, v_items_tc in by_video_raw.items():
            b_cl_tc = vid_best_cluster.get(vid_tc)
            rf_tc = b_cl_tc.get("faiss_id") if b_cl_tc is not None else None
            if rf_tc is None:
                b_item_tc = max(v_items_tc, key=lambda x: x[0])
                b_t_tc = (
                    float(b_cl_tc.get("rep_timestamp", b_item_tc[3]))
                    if b_cl_tc is not None
                    else float(b_item_tc[3])
                )
                pts_tc = pipeline.video_kf_pts.get(vid_tc)
                fids_tc = pipeline._video_kf_fids_arr.get(vid_tc)
                if pts_tc is not None and fids_tc is not None and len(pts_tc) == len(fids_tc) and len(pts_tc) > 0:
                    pos_tc = bisect_left(pts_tc, b_t_tc)
                    if pos_tc == 0:
                        n_tc = 0
                    elif pos_tc >= len(pts_tc):
                        n_tc = len(pts_tc) - 1
                    else:
                        n_tc = pos_tc if (pts_tc[pos_tc] - b_t_tc) < (b_t_tc - pts_tc[pos_tc - 1]) else (pos_tc - 1)
                    rf_tc = int(fids_tc[n_tc])
                else:
                    kf_v_tc = pipeline.video_keyframes.get(vid_tc, [])
                    if kf_v_tc:
                        nearest_tc = min(kf_v_tc, key=lambda k: abs(float(k.get("pts_time", 0.0)) - b_t_tc))
                        rf_tc = int(nearest_tc["faiss_id"])
            if rf_tc is not None and 0 <= int(rf_tc) < tc_n:
                tc_vids.append(vid_tc)
                tc_fids.append(int(rf_tc))
        if tc_fids:
            tc_arr = np.asarray(tc_fids, dtype=np.int64)
            tc_dots = (tc_mat[tc_arr] @ primary_q_768.reshape(-1)).tolist()
            tc_score_by_vid = dict(zip(tc_vids, (float(x) for x in tc_dots)))

    for vid, vid_items in by_video_raw.items():
        if not pipeline._video_passes_filters(vid, filters):
            continue
        m_count = len(vid_items)
        if m_count > 1:
            vid_items.sort(key=lambda x: x[0], reverse=True)
        s_max = vid_items[0][0]
        n_kf = len(pipeline.video_keyframes.get(vid, []))

        if m_count == 1:
            top3_mean = s_max
            top5_mean = s_max
            adjacent_pairs = 0
            local_window_mean = s_max
        else:
            scores = [x[0] for x in vid_items]
            top3_mean = sum(scores[: min(m_count, 3)]) / min(m_count, 3)
            top5_mean = sum(scores[: min(m_count, 5)]) / min(m_count, 5)
            adjacent_pairs = pipeline._count_spaced_adjacent_pairs(
                vid_items, min_spacing_sec=1.5, max_gap_sec=6.0
            )
            best_rep_tmp = vid_items[0][3]
            local_window_scores = sorted(
                (x[0] for x in vid_items if abs(x[3] - best_rep_tmp) <= 3.5),
                reverse=True,
            )[:2]
            local_window_mean = (sum(local_window_scores) / len(local_window_scores)) if local_window_scores else s_max

        effective_s_max = max(0.0, s_max)
        v_dur_norm = float(pipeline.video_durations.get(vid, max(10.0, float(n_kf) * 1.5)))
        eff_n_kf = min(float(n_kf), max(1.0, v_dur_norm / 2.0))
        ratio = min(1.0, adjacent_pairs / max(1.0, eff_n_kf - 1.0))
        density_bonus = (0.060 * effective_s_max) * min(adjacent_pairs, 3) + 0.015 * effective_s_max * ratio
        if eff_n_kf > 30.0 and s_max < 0.225 and (m_count / eff_n_kf) < 0.12:
            density_bonus *= 0.50

        best_sc, best_st, best_et, best_rep_t, best_branch = vid_items[0]

        tail_adjustment = 0.0
        spike_drop_val = 0.0
        if ablation_config != "A0" and m_count == 1 and n_kf >= 3 and best_branch == "visual":
            top2_vis = pipeline._video_top2_visual_scores(
                vid,
                primary_q_864=primary_q_864,
                primary_q_768=primary_q_768,
            )
            if top2_vis is not None:
                kf1, kf2 = top2_vis
                spike_drop = kf1 - kf2
                spike_drop_val = max(0.0, spike_drop)
                if spike_drop > 0.20:
                    tail_adjustment = -0.05 * (spike_drop - 0.20)
                elif kf2 >= 0.88 * kf1 and kf2 >= 0.42:
                    tail_adjustment = 0.012 * kf2

        if best_branch in ("asr", "ocr", "asr+ocr") and (
            len(proper_nouns_lower) >= 1 or len(quoted_phrases) >= 1 or m_count == 1
        ):
            video_score = 0.85 * s_max + 0.10 * top3_mean + 0.05 * top5_mean + density_bonus + tail_adjustment
        elif "asr" in best_branch or "ocr" in best_branch:
            video_score = 0.65 * s_max + 0.15 * top3_mean + 0.20 * top5_mean + density_bonus + tail_adjustment
        elif ablation_config == "A5":
            video_score = (
                0.54 * s_max
                + 0.15 * top3_mean
                + 0.29 * top5_mean
                + 0.02 * local_window_mean
                + density_bonus
                + tail_adjustment
            )
        else:
            video_score = 0.55 * s_max + 0.15 * top3_mean + 0.30 * top5_mean + density_bonus + tail_adjustment

        if pipeline.stage5_seq_blend_weight > 0.0 and len(sub_clauses) >= 2 and vid in video_seq_scores:
            w_s5 = min(0.85, max(0.0, float(pipeline.stage5_seq_blend_weight)))
            video_score = (1.0 - w_s5) * video_score + w_s5 * float(video_seq_scores[vid])

        if m_count == 1 and best_branch not in ("supported", "partial", "unknown", "contradicted"):
            branch_attribution = best_branch if best_branch else "visual"
        else:
            all_branches_in_video: set[str] = set()
            for item in vid_items:
                b_status = item[4]
                if b_status and b_status not in ("supported", "partial", "unknown", "contradicted"):
                    for b in b_status.split("+"):
                        all_branches_in_video.add(b.strip())
            branch_attribution = "+".join(sorted(all_branches_in_video)) if all_branches_in_video else "visual"

        best_cl = vid_best_cluster.get(vid, {})
        v_clusters = clusters_by_video.get(vid, ())
        best_vis_t = float(best_cl.get("rep_timestamp", best_rep_t))
        if len(v_clusters) == 1:
            v_s0 = float(v_clusters[0]["visual_sim"])
            top3_vis_mean = v_s0
            top5_vis_mean = v_s0
            local_vis_coherence = v_s0
        else:
            vid_vis_sims = sorted((float(cl["visual_sim"]) for cl in v_clusters), reverse=True)
            if vid_vis_sims:
                top3_vis_mean = sum(vid_vis_sims[: min(len(vid_vis_sims), 3)]) / min(len(vid_vis_sims), 3)
                top5_vis_mean = sum(vid_vis_sims[: min(len(vid_vis_sims), 5)]) / min(len(vid_vis_sims), 5)
            else:
                top3_vis_mean = 0.0
                top5_vis_mean = 0.0
            local_vis_scores = sorted(
                (float(cl["visual_sim"]) for cl in v_clusters if abs(float(cl["rep_timestamp"]) - best_vis_t) <= 3.5),
                reverse=True,
            )[:2]
            local_vis_coherence = (
                (sum(local_vis_scores) / len(local_vis_scores))
                if local_vis_scores
                else float(best_cl.get("visual_sim", 0.0))
            )

        vis_ctx_coherence = tc_score_by_vid.get(vid, float(local_vis_coherence))

        if vid in top_heavy_vids and sp_enabled and pipeline.spatial_patches is not None and len(pipeline.spatial_patches) > 0:
            late_interaction_scored_candidates += 1
            late_int_sc = pipeline._score_late_interaction_window(vid, best_st - 2.0, best_et + 2.0, primary_q_768)
        else:
            late_int_sc = 0.0

        att_sc = 0.0
        if vid in top_heavy_vids and ablation_config not in ("A0", "A1"):
            use_768_att = (
                pipeline.all_embeddings is not None
                and len(pipeline.all_embeddings) > 0
                and primary_q_768 is not None
            )
            att_q = primary_q_768.reshape(-1) if use_768_att else primary_q_864.reshape(-1)
            att_emb_mat = pipeline.all_embeddings if use_768_att else pipeline.augmented_embeddings
            if att_emb_mat is not None and len(att_emb_mat) > 0:
                n_att_mat = len(att_emb_mat)
                valid_fids: list[int] | np.ndarray = ()
                pts_v = pipeline.video_kf_pts.get(vid)
                fids_arr_v = pipeline._video_kf_fids_arr.get(vid)
                if (
                    pts_v is not None
                    and fids_arr_v is not None
                    and len(pts_v) == len(fids_arr_v)
                    and len(pts_v) > 0
                    and int(fids_arr_v.max()) < n_att_mat
                ):
                    i_l = bisect_left(pts_v, best_st - 2.0)
                    i_r = bisect_right(pts_v, best_et + 2.0)
                    span_cnt = i_r - i_l
                    if 1 <= span_cnt <= 5:
                        valid_fids = fids_arr_v[i_l:i_r]
                    else:
                        if span_cnt == 0:
                            pos_mid = bisect_left(pts_v, best_rep_t)
                            cand_l = max(0, pos_mid - 5)
                            cand_r = min(len(pts_v), pos_mid + 5)
                        else:
                            cand_l, cand_r = i_l, i_r
                        picked_idxs = sorted(range(cand_l, cand_r), key=lambda idx_k: abs(pts_v[idx_k] - best_rep_t))[:5]
                        picked_idxs.sort()
                        valid_fids = fids_arr_v[picked_idxs]
                else:
                    kf_list = pipeline.video_keyframes.get(vid, [])
                    if kf_list:
                        win_kfs = [
                            k for k in kf_list if (best_st - 2.0) <= float(k.get("pts_time", 0.0)) <= (best_et + 2.0)
                        ]
                        if not win_kfs:
                            win_kfs = sorted(
                                kf_list, key=lambda k: abs(float(k.get("pts_time", 0.0)) - best_rep_t)
                            )[:5]
                        elif len(win_kfs) > 5:
                            win_kfs = sorted(
                                win_kfs, key=lambda k: abs(float(k.get("pts_time", 0.0)) - best_rep_t)
                            )[:5]
                            win_kfs.sort(key=lambda k: float(k.get("pts_time", 0.0)))
                        valid_fids = [int(k["faiss_id"]) for k in win_kfs if 0 <= int(k["faiss_id"]) < n_att_mat]
                if len(valid_fids) > 0:
                    pre_att_cos = (
                        active_sims_768_all[valid_fids]
                        if (use_768_att and active_sims_768_all is not None and pipeline._all_embeddings_unit_norm)
                        else None
                    )
                    att_sc = float(
                        query_guided_temporal_attention_score(
                            att_q,
                            att_emb_mat[valid_fids],
                            tau=12.0,
                            precomputed_cos_sims=pre_att_cos,
                            assume_unit_norm=bool(use_768_att and pipeline._all_embeddings_unit_norm),
                        )
                    )

        sa_graph_score = 0.0
        sa_spatial_score = 0.0
        sa_order_score = 0.0
        vid_dedup_objs = pipeline._dedup_video_objects.get(vid, ())
        if vid in top_heavy_vids and sa_query_ctx is not None and (
            sa_has_order or (sa_has_obj_or_motion and bool(vid_dedup_objs))
        ):
            vid_clause_curve: np.ndarray | None = None
            kf_fids_v = pipeline._video_kf_fids_arr.get(vid)
            if clause_sims_all is not None and kf_fids_v is not None and len(kf_fids_v) >= 2:
                if int(kf_fids_v.max()) < clause_sims_all.shape[1]:
                    vid_clause_curve = clause_sims_all[:, kf_fids_v]
            elif (
                pipeline.videoprism_retriever is not None
                and pipeline.videoprism_retriever.available
                and len(sub_clauses) >= 2
            ):
                vp_curve = pipeline.videoprism_retriever.get_subclip_curve(vid, query, sub_clauses)
                if vp_curve is not None and vp_curve[2] is not None:
                    vid_clause_curve = vp_curve[2]
            sa_res = pipeline.spatial_action_verifier.verify_candidate(
                query_ctx=sa_query_ctx,
                video_id=vid,
                window_start=best_st,
                window_end=best_et,
                video_objects=vid_dedup_objs,
                video_obj_pts=pipeline._dedup_video_obj_pts.get(vid),
                detector_ran=(vid in pipeline.detector_covered_videos),
                clause_curve=vid_clause_curve,
                already_deduplicated=True,
            )
            sa_graph_score = float(sa_res.score)
            sa_spatial_score = float(sa_res.spatial_predicate_score)
            sa_order_score = float(sa_res.action_order_score)
            if abs(sa_graph_score) > 1e-6:
                video_score += 0.012 * sa_graph_score

        s_vis_blend_val = float(best_cl.get("visual_sim", 0.0))
        subclause_weak_val = float(video_min_clause_sim.get(vid, s_vis_blend_val))
        coherence_ratio = (
            float(local_vis_coherence) / max(s_vis_blend_val, 0.05) if s_vis_blend_val > 0.0 else 0.0
        )
        win_energy_conc = min(1.5, coherence_ratio * (1.0 + 0.10 * min(adjacent_pairs, 3)))
        z_vis_val = ((s_vis_blend_val - z_stats.mean) / (z_stats.std + 1e-6)) if z_stats is not None else 0.0
        delta_z_vis_val = (z_stats.z_max - z_vis_val) if z_stats is not None else 0.0
        fts_raw_val = float(best_cl.get("fts_score", 0.0))
        bm25_log_val = math.log1p(max(0.0, fts_raw_val))
        m_high_val = max(0.0, float(best_cl.get("m_high", 0.0)))
        k_high_val = max(1.0, float(best_cl.get("k_high", max(1, k_high_len))))
        high_spec_cov_val = m_high_val / k_high_val
        rrf_ocr_val = float(best_cl.get("rrf_ocr", 0.0))
        rrf_asr_val = float(best_cl.get("rrf_asr", 0.0))
        lex_rrf_sum = rrf_ocr_val + rrf_asr_val
        vis_lex_syn_val = max(0.0, s_vis_blend_val - 0.12) * lex_rrf_sum
        unver_lex_haz_val = max(0.0, 0.50 - z_vis_val) * lex_rrf_sum

        cand_ltr_features[vid] = {
            "s_vis_blend_max": s_vis_blend_val,
            "z_vis_max": float(z_vis_val),
            "delta_z_vis": float(delta_z_vis_val),
            "s_vis_top3_mean": float(top3_vis_mean),
            "s_vis_top5_mean": float(top5_vis_mean),
            "s_vis_ctx_coherence": float(vis_ctx_coherence),
            "s_late_interaction": float(late_int_sc),
            "spike_drop_ratio": float(spike_drop_val),
            "rrf_vis": float(best_cl.get("rrf_vis", 0.0)),
            "rrf_ocr": rrf_ocr_val,
            "rrf_asr": rrf_asr_val,
            "fts_score": fts_raw_val,
            "bm25_log_score": float(bm25_log_val),
            "m_high": m_high_val,
            "k_high": k_high_val,
            "high_spec_token_coverage": float(high_spec_cov_val),
            "anchor_lexical_match": float(best_cl.get("anchor_match", 0.0)),
            "number_consistency": float(best_cl.get("num_consist", 1.0)),
            "yolo_object_verification_boost": float(best_cl.get("obj_boost", 0.0)),
            "graph_relation_score": sa_graph_score,
            "spatial_predicate_score": sa_spatial_score,
            "action_order_score": sa_order_score,
            "rrf_vp": float(best_cl.get("rrf_vp", 0.0)),
            "lex_reliability_score": float(best_cl.get("lex_reliability_score", 0.0)),
            "llm_modality_alignment": (
                1.0
                if (
                    routing_plan is not None
                    and routing_plan.routing_mode == "llm_compact"
                    and (
                        (routing_plan.has_explicit_ocr_intent and "ocr" in branch_attribution)
                        or (routing_plan.has_explicit_asr_intent and "asr" in branch_attribution)
                    )
                )
                else 0.0
            ),
            "vis_lexical_synergy": float(vis_lex_syn_val),
            "unverified_lexical_hazard": float(unver_lex_haz_val),
            "subclause_weakest_link": subclause_weak_val,
            "window_energy_concentration": float(win_energy_conc),
            "temporal_attention_coherence": float(att_sc),
            "rrf_vis_caption": float(best_cl.get("rrf_vis_caption", 0.0)),
            "vp_whole_cos": 0.0,
            "vp_subclip_max": 0.0,
            "vp_z": 0.0,
            "vp_csls": 0.0,
        }
        cand_moments.append(
            RankedMoment(
                moment_id=f"{vid}_{round(best_rep_t, 1)}",
                video_id=vid,
                moment_start_seconds=best_st,
                moment_end_seconds=best_et,
                start_original_frame_index=0,
                end_original_frame_index=0,
                representative_original_frame_index=0,
                representative_timestamp_seconds=best_rep_t,
                ranking_score=video_score,
                match_status=branch_attribution,
            )
        )

    return Stage6CandidatesOutput(
        cand_moments=cand_moments,
        cand_ltr_features=cand_ltr_features,
        vid_best_cluster=vid_best_cluster,
        late_interaction_scored_candidates=late_interaction_scored_candidates,
    )


def rerank_stage6_candidates(
    pipeline: Any,
    *,
    query: str,
    top_k: int,
    ablation_config: str,
    filters: dict[str, Any] | None,
    sub_clauses: Sequence[str],
    cand_moments: list[RankedMoment],
    cand_ltr_features: dict[str, dict[str, Any]],
    vid_ltr_eligible: set[str],
    per_video_exact_span: Mapping[str, bool],
    vp_retrieval_res: VideoPrismRetrievalResult | None,
    vp_rank_map: Mapping[str, int],
    video_event_chains: Mapping[str, EventChainLocalizationResult],
    vpg_rerank_signals: Mapping[str, tuple[float, float]],
    active_sims_768_all: np.ndarray | None,
    primary_q_768: np.ndarray,
) -> Stage6RerankOutput:
    """Apply Step H VideoPrism, LTR, Clip consensus/reserve, temporal, DP, and VPG reranking."""
    pre_rerank_sorted = sorted(cand_moments, key=lambda m: (-float(m.ranking_score), str(m.video_id)))
    pre_rerank_video_ids: list[str] = list(dict.fromkeys(m.video_id for m in pre_rerank_sorted))

    videoprism_stats: dict[str, Any] = {
        "enabled": bool(pipeline.enable_videoprism),
        "available": bool(pipeline.videoprism_retriever is not None and pipeline.videoprism_retriever.available),
        "status": pipeline.videoprism_retriever.status if pipeline.videoprism_retriever is not None else "disabled",
        "retrieval_status": vp_retrieval_res.status if vp_retrieval_res is not None else "skipped",
        "query_source": vp_retrieval_res.query_source if vp_retrieval_res is not None else "none",
        "retrieved_count": len(vp_rank_map),
        "reranked_top20_count": 0,
        "top1_flipped": False,
    }
    if (
        ablation_config == "A5"
        and pipeline.enable_videoprism
        and pipeline.videoprism_retriever is not None
        and pipeline.videoprism_retriever.available
        and pre_rerank_video_ids
    ):
        vp_union_vids = (
            [v for v, _ in vp_retrieval_res.ranked_videos[: pipeline.videoprism_rerank_top_k] if v in cand_ltr_features]
            if vp_retrieval_res is not None
            else []
        )
        vp_top_k_vids = list(dict.fromkeys([*pre_rerank_video_ids[: pipeline.videoprism_rerank_top_k], *vp_union_vids]))
        vp_rerank_sigs = pipeline.videoprism_retriever.rerank_top_candidates(
            query=query,
            clauses=sub_clauses,
            candidate_video_ids=vp_top_k_vids,
            retrieval_result=vp_retrieval_res,
        )
        if vp_rerank_sigs:
            videoprism_stats["reranked_top20_count"] = len(vp_rerank_sigs)
            pre_vp_top1 = pre_rerank_video_ids[0]
            vp_adjusted: list[RankedMoment] = []
            for m in cand_moments:
                sig = vp_rerank_sigs.get(m.video_id)
                if sig is None:
                    vp_adjusted.append(m)
                    continue
                fdict = cand_ltr_features.get(m.video_id)
                if fdict is not None:
                    fdict["vp_whole_cos"] = float(sig.whole_cos)
                    fdict["vp_subclip_max"] = float(sig.subclip_max_cos)
                    fdict["vp_z"] = float(sig.vp_z)
                    fdict["vp_csls"] = float(sig.csls_score)
                    fdict["vp_clause_order"] = float(sig.clause_order_score)
                delta_vp = pipeline.videoprism_rerank_weight * float(np.tanh(0.75 * sig.vp_z))
                if per_video_exact_span.get(m.video_id, False):
                    delta_vp *= 0.35
                vp_adjusted.append(
                    RankedMoment(
                        moment_id=m.moment_id,
                        video_id=m.video_id,
                        moment_start_seconds=m.moment_start_seconds,
                        moment_end_seconds=m.moment_end_seconds,
                        start_original_frame_index=m.start_original_frame_index,
                        end_original_frame_index=m.end_original_frame_index,
                        representative_original_frame_index=m.representative_original_frame_index,
                        representative_timestamp_seconds=m.representative_timestamp_seconds,
                        ranking_score=float(m.ranking_score) + delta_vp,
                        match_status=(m.match_status if "videoprism" in m.match_status else f"{m.match_status}+videoprism"),
                    )
                )
            cand_moments = vp_adjusted
            post_vp_top1 = max(cand_moments, key=lambda x: float(x.ranking_score)).video_id
            videoprism_stats["top1_flipped"] = bool(post_vp_top1 != pre_vp_top1)

    pre_ltr_videos = pipeline._build_ranked_videos(cand_moments, cand_moments, top_k=5)
    pre_ltr_top1 = pre_ltr_videos[0].video_id if pre_ltr_videos else None
    pre_ltr_top5 = [m.video_id for m in pre_ltr_videos]
    pre_ltr_top1_margin = (
        float(pre_ltr_videos[0].ranking_score) - float(pre_ltr_videos[1].ranking_score)
        if len(pre_ltr_videos) >= 2
        else None
    )
    eff_ltr_weight = float(pipeline.ltr_blend_weight)
    if (
        abs(eff_ltr_weight - 0.015) <= 1e-9
        and pipeline.ltr_ranker.is_loaded
        and pipeline.ltr_ranker.model_type == "tree_ensemble"
        and isinstance(pipeline.ltr_ranker.metadata, dict)
        and pipeline.ltr_ranker.metadata.get("blend_weight") is not None
    ):
        eff_ltr_weight = float(pipeline.ltr_ranker.metadata["blend_weight"])

    ltr_stats: dict[str, Any] = {
        "enabled": bool(pipeline.ltr_ranker.is_loaded and eff_ltr_weight > 0.0),
        "applied": False,
        "reason": (
            None
            if (pipeline.ltr_ranker.is_loaded and eff_ltr_weight > 0.0)
            else ("disabled_by_weight" if eff_ltr_weight <= 0.0 else "ltr_not_loaded")
        ),
        "ltr_blend_weight": float(eff_ltr_weight),
        "eligible_candidates": 0,
        "total_candidates": len(cand_moments),
        "delta_min": 0.0,
        "delta_p50": 0.0,
        "delta_max": 0.0,
        "max_abs_delta": 0.0,
        "pre_ltr_top1": pre_ltr_top1,
        "post_ltr_top1": pre_ltr_top1,
        "top1_flipped": False,
        "top5_changed": False,
        "pre_ltr_top1_margin": round(pre_ltr_top1_margin, 6) if pre_ltr_top1_margin is not None else None,
        "flip_base_margin": None,
    }
    ltr_multievent_guard = bool(pipeline.skip_ltr_on_multievent and pipeline.enable_grounder_v2 and len(sub_clauses) >= 2)
    if pipeline.ltr_ranker.is_loaded and cand_moments and eff_ltr_weight > 0.0 and not ltr_multievent_guard:
        active_ltr_names = (
            LTR_FEATURE_NAMES_V2
            if int(getattr(pipeline.ltr_ranker, "n_features", len(LTR_FEATURE_NAMES))) == len(LTR_FEATURE_NAMES_V2)
            else LTR_FEATURE_NAMES
        )
        ltr_matrix = np.array(
            [[float(cand_ltr_features[m.video_id].get(name, 0.0)) for name in active_ltr_names] for m in cand_moments],
            dtype=np.float32,
        )
        ltr_scores = pipeline.ltr_ranker.score_matrix(ltr_matrix)
        eligible_deltas: list[float] = []
        updated_ltr_moments: list[RankedMoment] = []
        for m, ltr_sc in zip(cand_moments, ltr_scores.tolist()):
            is_elig = m.video_id in vid_ltr_eligible
            delta = eff_ltr_weight * float(np.tanh(ltr_sc)) if is_elig else 0.0
            if is_elig:
                eligible_deltas.append(delta)
            updated_ltr_moments.append(
                RankedMoment(
                    moment_id=m.moment_id,
                    video_id=m.video_id,
                    moment_start_seconds=m.moment_start_seconds,
                    moment_end_seconds=m.moment_end_seconds,
                    start_original_frame_index=m.start_original_frame_index,
                    end_original_frame_index=m.end_original_frame_index,
                    representative_original_frame_index=m.representative_original_frame_index,
                    representative_timestamp_seconds=m.representative_timestamp_seconds,
                    ranking_score=float(m.ranking_score) + delta,
                    match_status=m.match_status,
                )
            )
        cand_moments = updated_ltr_moments
        post_ltr_videos = pipeline._build_ranked_videos(cand_moments, cand_moments, top_k=5)
        post_ltr_top1 = post_ltr_videos[0].video_id if post_ltr_videos else None
        post_ltr_top5 = [m.video_id for m in post_ltr_videos]
        top1_flipped = bool(pre_ltr_top1 is not None and post_ltr_top1 is not None and post_ltr_top1 != pre_ltr_top1)
        d_arr = np.asarray(eligible_deltas, dtype=np.float64) if eligible_deltas else np.zeros(1, dtype=np.float64)
        ltr_stats.update({
            "applied": bool(eligible_deltas),
            "reason": "applied" if eligible_deltas else "no_eligible_candidates",
            "eligible_candidates": len(eligible_deltas),
            "delta_min": round(float(np.min(d_arr)), 6),
            "delta_p50": round(float(np.median(d_arr)), 6),
            "delta_max": round(float(np.max(d_arr)), 6),
            "max_abs_delta": round(float(np.max(np.abs(d_arr))), 6),
            "post_ltr_top1": post_ltr_top1,
            "top1_flipped": top1_flipped,
            "top5_changed": post_ltr_top5 != pre_ltr_top5,
            "flip_base_margin": round(pre_ltr_top1_margin, 6) if (top1_flipped and pre_ltr_top1_margin is not None) else None,
        })

    precomputed_clip_score_res: ClipBranchScoreResult | None = None
    if ablation_config == "A5" and pipeline.enable_clip_consensus_boost:
        cand_moments, precomputed_clip_score_res, clip_consensus_stats = pipeline._apply_clip_consensus_boost(
            cand_moments,
            primary_q_768,
            filters,
            precomputed_frame_dots=(active_sims_768_all if pipeline._all_embeddings_unit_norm else None),
        )
    else:
        pre_cons_top_k = [
            m.video_id for m in pipeline._build_ranked_videos(cand_moments, cand_moments, top_k=10)
        ] if cand_moments else []
        clip_consensus_stats = {
            "enabled": bool(pipeline.enable_clip_consensus_boost),
            "applied": False,
            "reason": "disabled_by_flag" if ablation_config == "A5" else "ablation_not_a5",
            "rule": None,
            "pre_consensus_top_k": pre_cons_top_k,
            "post_consensus_top_k": list(pre_cons_top_k),
            "top1_changed": False,
            "a5_top1_video_id": pre_cons_top_k[0] if pre_cons_top_k else None,
            "branch_top1_video_id": None,
            "rank_frame": None,
            "rank_clip": None,
            "f_diff": None,
            "c_diff": None,
            "a5_gap": None,
            "boost": 0.0,
            "valid_gallery_count": 0,
        }
    pipeline._last_clip_score_res = precomputed_clip_score_res
    cand_moments.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))

    clip_branch_stats: dict[str, Any] = {}
    if pipeline.enable_clip_branch:
        cand_moments, a5_pool_ids, clip_pool_ids, clip_branch_stats = pipeline._apply_clip_reserve_stage(
            cand_moments, primary_q_768, filters, precomputed_score_res=precomputed_clip_score_res
        )
    else:
        a5_pool_ids = [m.video_id for m in pipeline._build_ranked_videos(cand_moments, cand_moments, top_k=top_k)]
        clip_pool_ids = []

    tr_enabled, _ = pipeline._is_temporal_rerank_enabled(ablation_config)
    temporal_rerank_stats: dict[str, Any] = {}
    temporal_rerank_scored_candidates = 0
    if tr_enabled:
        if pipeline.enable_clip_branch and clip_pool_ids:
            reranker_input_ids = list(clip_pool_ids)
            rerank_k_override: int | None = len(clip_pool_ids)
        else:
            reranker_input_ids = list(dict.fromkeys(m.video_id for m in cand_moments))[: pipeline.temporal_rerank_top_k]
            rerank_k_override = None
        if float(pipeline.temporal_rerank_lambda) != 0.0 and cand_moments:
            cand_moments, temporal_rerank_stats = pipeline._apply_temporal_rerank(
                cand_moments, primary_q_768, top_k_override=rerank_k_override
            )
            temporal_rerank_scored_candidates = int(temporal_rerank_stats.get("scored_count", 0))
            cand_moments.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))
    else:
        reranker_input_ids = (
            list(clip_pool_ids) if (pipeline.enable_clip_branch and clip_pool_ids) else list(pre_rerank_video_ids)
        )

    if pipeline.grounder_dp_rerank_weight > 0.0 and len(sub_clauses) >= 2 and video_event_chains and cand_moments:
        raw_dp_coh: dict[str, float] = {
            vid_dp: 0.70 * float(ch_dp.avg_score) + 0.30 * float(np.clip(ch_dp.directional_order_margin, -1.0, 1.0))
            for vid_dp, ch_dp in video_event_chains.items()
        }
        mean_dp_coh = float(sum(raw_dp_coh.values())) / float(len(raw_dp_coh))
        w_dp = float(pipeline.grounder_dp_rerank_weight)
        cand_moments = [
            RankedMoment(
                moment_id=m_dp.moment_id,
                video_id=m_dp.video_id,
                moment_start_seconds=m_dp.moment_start_seconds,
                moment_end_seconds=m_dp.moment_end_seconds,
                start_original_frame_index=m_dp.start_original_frame_index,
                end_original_frame_index=m_dp.end_original_frame_index,
                representative_original_frame_index=m_dp.representative_original_frame_index,
                representative_timestamp_seconds=m_dp.representative_timestamp_seconds,
                ranking_score=float(m_dp.ranking_score) + w_dp * (raw_dp_coh[m_dp.video_id] - mean_dp_coh),
                match_status=m_dp.match_status,
            )
            if m_dp.video_id in raw_dp_coh
            else m_dp
            for m_dp in cand_moments
        ]
        cand_moments.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))

    if (
        pipeline.grounder_vpg_rerank_weight > 0.0
        and len(sub_clauses) >= 2
        and len(vpg_rerank_signals) >= 2
        and cand_moments
    ):
        vm_vals = [v[0] for v in vpg_rerank_signals.values()]
        sa_vals = [v[1] for v in vpg_rerank_signals.values()]
        mu_vm, sd_vm = float(np.mean(vm_vals)), max(1e-4, float(np.std(vm_vals)))
        mu_sa, sd_sa = float(np.mean(sa_vals)), max(1e-4, float(np.std(sa_vals)))
        w_vpg = float(pipeline.grounder_vpg_rerank_weight)
        vpg_reranked: list[RankedMoment] = []
        for m_vp in cand_moments:
            sigs = vpg_rerank_signals.get(m_vp.video_id)
            if sigs is None:
                vpg_reranked.append(m_vp)
            else:
                z_comb = (
                    pipeline.grounder_vpg_alpha * ((sigs[0] - mu_vm) / sd_vm)
                    + pipeline.grounder_vpg_beta * ((sigs[1] - mu_sa) / sd_sa)
                )
                vpg_reranked.append(
                    RankedMoment(
                        moment_id=m_vp.moment_id,
                        video_id=m_vp.video_id,
                        moment_start_seconds=m_vp.moment_start_seconds,
                        moment_end_seconds=m_vp.moment_end_seconds,
                        start_original_frame_index=m_vp.start_original_frame_index,
                        end_original_frame_index=m_vp.end_original_frame_index,
                        representative_original_frame_index=m_vp.representative_original_frame_index,
                        representative_timestamp_seconds=m_vp.representative_timestamp_seconds,
                        ranking_score=float(m_vp.ranking_score) + w_vpg * z_comb,
                        match_status=m_vp.match_status,
                    )
                )
        cand_moments = vpg_reranked
        cand_moments.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))

    return Stage6RerankOutput(
        cand_moments=cand_moments,
        aggregated_moments=cand_moments[:top_k],
        pre_rerank_sorted=pre_rerank_sorted,
        pre_rerank_video_ids=pre_rerank_video_ids,
        a5_pool_ids=a5_pool_ids,
        clip_pool_ids=clip_pool_ids,
        reranker_input_ids=reranker_input_ids,
        videoprism_stats=videoprism_stats,
        ltr_stats=ltr_stats,
        clip_branch_stats=clip_branch_stats,
        clip_consensus_stats=clip_consensus_stats,
        temporal_rerank_stats=temporal_rerank_stats,
        temporal_rerank_scored_candidates=temporal_rerank_scored_candidates,
    )
