"""Standalone unit tests for decoupled pipeline stage modules (P9).

Every stage is tested directly with narrow config/deps dataclasses and tiny
fakes — zero UnifiedMultimodalSearchPipeline instantiation.
"""
from __future__ import annotations

import faiss
import numpy as np

from videntra.fusion.candidate_fusion import (
    cluster_multimodal_candidates,
    fuse_lexical_visual_clusters,
)
from videntra.localization.vpg_transformer import (
    EventChainLocalizationResult,
    EventSpanPrediction,
)
from videntra.pipelines.context import (
    FinalizeStageConfig,
    FinalizeStageDeps,
    LeanCascadeConfig,
    LeanCascadeDeps,
    LexicalStageDeps,
    Stage6CandidateDeps,
    Stage6RerankDeps,
    VisualStageCallbacks,
    VisualStageConfig,
    VisualStageIndexView,
)
from videntra.pipelines.lean_cascade import run_lean_vpg_cascade
from videntra.pipelines.lexical_stage import run_lexical_stage
from videntra.pipelines.localization_finalize_stage import refine_and_finalize_moments
from videntra.pipelines.query_stage import (
    QueryAnalysisResult,
    analyze_query_stage,
    apply_relation_rerank,
    execute_fast_search,
)
from videntra.pipelines.rerank_stage import (
    build_stage6_candidates,
    rerank_stage6_candidates,
)
from videntra.pipelines.visual_stage import (
    compute_density_search_depth,
    run_visual_and_videoprism_stage,
    score_preliminary_multiclause_videos,
)
from videntra.query.rules import EventClause
from videntra.retrieval.visual import RankedMoment


def _make_fake_index_assets():
    aug_embs = np.zeros((3, 864), dtype=np.float32)
    aug_embs[0, 0] = 0.90
    aug_embs[1, 0] = 0.60
    aug_embs[2, 0] = 0.30
    aug_index = faiss.IndexFlatIP(864)
    aug_index.add(aug_embs)
    embs_768 = np.zeros((3, 768), dtype=np.float32)
    embs_768[0, 0] = 0.90
    embs_768[1, 0] = 0.60
    embs_768[2, 0] = 0.30
    index_768 = faiss.IndexFlatIP(768)
    index_768.add(embs_768)
    keyframe_map = {
        i: {"video_id": f"v{i}", "pts_time": float(i * 4 + 2), "source_frame_index": i * 10}
        for i in range(3)
    }
    video_keyframes = {
        f"v{i}": [{"faiss_id": i, "pts_time": float(i * 4 + 2), "source_frame_index": i * 10}]
        for i in range(3)
    }
    video_kf_fids = {f"v{i}": [i] for i in range(3)}
    video_kf_fids_arr = {f"v{i}": np.asarray([i], dtype=np.int64) for i in range(3)}
    video_kf_pts = {f"v{i}": [float(i * 4 + 2)] for i in range(3)}
    video_kf_matrix = {f"v{i}": embs_768[i : i + 1] for i in range(3)}
    video_durations = {f"v{i}": 30.0 for i in range(3)}
    return {
        "aug_embs": aug_embs,
        "aug_index": aug_index,
        "embs_768": embs_768,
        "index_768": index_768,
        "keyframe_map": keyframe_map,
        "video_keyframes": video_keyframes,
        "video_kf_fids": video_kf_fids,
        "video_kf_fids_arr": video_kf_fids_arr,
        "video_kf_pts": video_kf_pts,
        "video_kf_matrix": video_kf_matrix,
        "video_durations": video_durations,
    }


class _FakeDecomposer:
    def decompose(self, query: str, mode: str = "accurate"):
        return None


def _fake_extract_event_chain(query: str, routing_plan, *, ablation_config: str = "A5"):
    return (
        [EventClause(clause_id="e0", text=query, relation_to_prev="start")],
        [],
        "rule_event_chain",
    )


def _fake_prepare_fts5(original_query: str):
    toks = [t.lower() for t in original_query.split() if len(t) > 2]
    return (" ".join(toks), [], set(toks), set(), set())


def test_query_stage_analysis_and_supplemental_objects():
    res = analyze_query_stage(
        query_decomposer=_FakeDecomposer(),
        extract_event_chain_fn=_fake_extract_event_chain,
        prepare_fts5_fn=_fake_prepare_fts5,
        original_query="a man riding a bike then watching tv",
        query="a man riding a bike then watching tv",
        mode="accurate",
        ablation_config="A5",
    )
    assert isinstance(res, QueryAnalysisResult)
    assert len(res.sub_clauses) >= 1
    assert any(o["class_name"] == "bicycle" for o in res.obj_reqs)
    assert not any(o["class_name"] == "clock" for o in res.obj_reqs)
    assert all("canonical_class" in o for o in res.obj_reqs)
    assert res.p2 == f"a video frame showing {res.p1}"


def test_apply_relation_rerank_preserves_unknown_and_penalizes_contradicted():
    m_sup = RankedMoment("m1", "v1", 0.0, 4.0, 0, 10, 5, 2.0, 0.50)
    m_unk = RankedMoment("m2", "v2", 0.0, 4.0, 0, 10, 5, 2.0, 0.60)
    m_con = RankedMoment("m3", "v3", 0.0, 4.0, 0, 10, 5, 2.0, 0.90)
    assessments = [
        {"status": "supported", "structural_score": 1.0, "unresolved_predicates": []},
        {"status": "unknown", "structural_score": 0.0, "unresolved_predicates": ["p1"]},
        {"status": "contradicted", "structural_score": 0.0, "unresolved_predicates": []},
    ]
    out_m, out_a = apply_relation_rerank([m_sup, m_unk, m_con], assessments)
    assert [m.video_id for m in out_m] == ["v2", "v1", "v3"]
    assert out_m[0].ranking_score == 0.60
    assert out_m[1].ranking_score == 0.58
    assert out_m[2].ranking_score == round(0.90 * 0.15, 5)
    assert [a["status"] for a in out_a] == ["unknown", "supported", "contradicted"]


def test_execute_fast_search_contract():
    assets = _make_fake_index_assets()
    q_864 = np.zeros((1, 864), dtype=np.float32)
    q_864[0, 0] = 1.0
    out = execute_fast_search(
        aug_index=assets["aug_index"],
        keyframe_map=assets["keyframe_map"],
        video_durations=assets["video_durations"],
        search_depth=10,
        video_passes_filters_fn=lambda vid, flt: True,
        original_query="test",
        primary_q_864_mat=q_864,
        top_k=2,
        ranking_mode="diverse_video",
        filters=None,
        t_start=0.0,
        t_parse_end=0.001,
        t_encode_end=0.002,
    )
    assert [m.video_id for m in out.moments] == ["v0", "v1"]
    assert out.evidence_pool["evidence_pool_video_ids"] == ["v0", "v1", "v2"]
    assert out.timings["t_fts5_ms"] == 0.0
    assert out.timings["t_fusion_ms"] == 0.0


def test_visual_stage_pure_helpers():
    assert compute_density_search_depth(100, 300, 30) == 100
    assert compute_density_search_depth(100, 500, 20) == 250  # avg 25 -> scale 2.5
    assert compute_density_search_depth(100, 120, 2) == 120  # clamped to ntotal_aug

    scores_short = score_preliminary_multiclause_videos(
        {"v0", "v1"},
        {"v0": 1.0, "v1": 0.0},
        {"v0": [0.0, 0.0], "v1": [1.0, 1.0]},
        num_clauses=2,
        is_long_multievent=False,
    )
    assert scores_short["v0"] > scores_short["v1"]

    scores_long = score_preliminary_multiclause_videos(
        {"v0", "v1"},
        {"v0": 1.0, "v1": 0.0},
        {"v0": [0.0, 0.0], "v1": [1.0, 1.0]},
        num_clauses=2,
        is_long_multievent=True,
    )
    assert scores_long["v1"] > scores_long["v0"]


def test_visual_stage_standalone_returns_candidates_and_active_sims():
    assets = _make_fake_index_assets()
    config = VisualStageConfig(
        search_depth=10,
        enable_grounder_v2=False,
        enable_grounder_trace=False,
        grounder_v2_top_k_videos=2,
        multibackbone_features_dir=None,
        video_proposal_mode="frame_topk",
        stage2_selection_mode="frame_topk",
        enable_videoprism=False,
        videoprism_top_n=10,
    )
    index_view = VisualStageIndexView(
        aug_index=assets["aug_index"],
        index=assets["index_768"],
        augmented_embeddings=assets["aug_embs"],
        all_embeddings=assets["embs_768"],
        coco_idf_map={},
        keyframe_map=assets["keyframe_map"],
        video_keyframes=assets["video_keyframes"],
        video_kf_fids=assets["video_kf_fids"],
        video_kf_pts=assets["video_kf_pts"],
        video_kf_matrix=assets["video_kf_matrix"],
        video_durations=assets["video_durations"],
        detector_covered_videos=set(),
        keyframe_obj_summary={},
        keyframe_obj_window={},
        video_objects={},
        video_obj_pts={},
        videoprism_retriever=None,
    )

    def _compute_sims(q768, q864):
        s768 = (assets["embs_768"] @ q768.T).T
        s864 = (assets["aug_embs"] @ q864.T).T
        return s768.astype(np.float32), s864.astype(np.float32)

    def _select_topk(row_sims, valid_mask, k_part):
        idx = np.argsort(-row_sims)[:k_part]
        return [int(i) for i in idx], [float(row_sims[i]) for i in idx]

    callbacks = VisualStageCallbacks(
        compute_768_and_864_sims_fn=_compute_sims,
        build_stage2_valid_mask_fn=lambda n, flt: np.ones(n, dtype=bool),
        select_topk_valid_frames_fn=_select_topk,
        build_video_level_visual_proposals_fn=lambda *a, **kw: ([], {}),
        deduplicate_burst_visual_hits_fn=lambda hits, *a, **kw: list(hits),
        batch_localize_grounder_v2_fn=lambda *a, **kw: {},
        localize_grounder_v2_fn=lambda *a, **kw: None,
        build_clause_multimodal_curves_fn=lambda *a, **kw: (None, None, {}),
        video_passes_filters_fn=lambda vid, flt: True,
    )
    batch_vecs = np.zeros((3, 768), dtype=np.float32)
    batch_vecs[:, 0] = 1.0
    q_768 = batch_vecs[0:1]
    q_864 = np.zeros((864,), dtype=np.float32)
    q_864[0] = 1.0
    q_864_mat = q_864.reshape(1, -1)

    vis_out, seq_scores = run_visual_and_videoprism_stage(
        config,
        index_view,
        callbacks,
        query="a man runs",
        ablation_config="A5",
        filters=None,
        routing_plan=None,
        sub_clauses=["a man runs"],
        sub_clause_ids=["e0"],
        sub_clause_rels=["start"],
        obj_reqs=[],
        batch_vecs=batch_vecs,
        primary_q_768=q_768,
        primary_q_864=q_864,
        primary_q_864_mat=q_864_mat,
    )
    assert [c["video_id"] for c in vis_out.visual_candidates] == ["v0", "v1", "v2"]
    assert vis_out.stage2_retrieval_path == "multiclause_exact_numpy"
    assert vis_out.active_query_sims is not None
    assert isinstance(seq_scores, dict)


def test_lexical_stage_handles_missing_db_gracefully():
    deps = LexicalStageDeps(
        db_conn=None,
        e5_text_index=None,
        e5_caption_index=None,
        has_vlm_caption_fts=False,
        is_vlm_caption_dense_enabled_fn=lambda cfg: (False, "disabled"),
        is_vlm_caption_lexical_enabled_fn=lambda cfg: (False, "disabled"),
        compute_lexical_quality_fn=lambda *a, **kw: (0.0, 0.0),
        encode_e5_query_fn=lambda q: None,
        search_e5_text_index_fn=lambda *a, **kw: [],
        search_e5_caption_index_fn=lambda *a, **kw: [],
        lookup_true_visual_sim_fn=lambda *a, **kw: 0.0,
        video_passes_filters_fn=lambda vid, flt: True,
    )
    q_768 = np.zeros((1, 768), dtype=np.float32)
    q_864 = np.zeros((1, 864), dtype=np.float32)
    out = run_lexical_stage(
        deps,
        query="a man runs",
        ablation_config="A5",
        filters=None,
        routing_plan=None,
        fts_query="man runs",
        quoted_phrases=[],
        high_spec_tokens={"man", "runs"},
        low_spec_tokens=set(),
        visual_candidates=[{"video_id": "v0", "timestamp_sec": 2.0, "score": 0.9, "faiss_id": 0}],
        primary_q_864=q_864,
        primary_q_768=q_768,
        video_curve_cache={},
    )
    assert out.ocr_candidates == []
    assert out.asr_candidates == []
    assert out.visual_candidate_ids == ["v0"]
    assert out.visual_distinct_videos == 1


def test_cluster_and_fuse_visual_and_missing_lexical():
    assets = _make_fake_index_assets()
    q_768 = np.zeros((1, 768), dtype=np.float32)
    q_768[0, 0] = 1.0
    q_864 = np.zeros((1, 864), dtype=np.float32)
    q_864[0, 0] = 1.0
    vis = [
        {"video_id": "v0", "timestamp_sec": 2.0, "score": 0.90, "branch": "visual", "branch_provenance": {"visual"}, "faiss_id": 0, "obj_boost": 0.0},
        {"video_id": "v1", "timestamp_sec": 6.0, "score": 0.60, "branch": "visual", "branch_provenance": {"visual"}, "faiss_id": 1, "obj_boost": 0.0},
    ]
    cl_out = cluster_multimodal_candidates(
        videoprism_union_k=10,
        video_keyframes=assets["video_keyframes"],
        lookup_true_visual_sim_fn=lambda *a, **kw: 0.0,
        visual_candidates=vis,
        ocr_candidates=[],
        asr_candidates=[],
        caption_only_candidates=[],
        caption_ordered_vids=[],
        vp_retrieval_res=None,
        vp_rank_map={},
        primary_q_864=q_864,
        primary_q_768=q_768,
        video_curve_cache={},
    )
    assert cl_out.vis_ordered_vids == ["v0", "v1"]
    assert cl_out.lex_ordered_vids == []
    assert len(cl_out.clusters) == 2

    fus_out = fuse_lexical_visual_clusters(
        cl_out.clusters,
        high_spec_tokens={"runs"},
        low_spec_tokens=set(),
        proper_nouns_lower=set(),
        quoted_phrases=[],
        modality_intent="visual",
        routing_plan=None,
        disable_pure_visual_lexical_bonus=False,
    )
    assert set(fus_out.by_video_raw.keys()) == {"v0", "v1"}
    assert fus_out.vid_ltr_eligible == {"v0", "v1"}
    assert fus_out.per_video_evidence_status == {"v0": "visual_only", "v1": "visual_only"}


def test_stage6_candidates_rerank_and_finalize_standalone():
    assets = _make_fake_index_assets()
    q_768 = np.zeros((1, 768), dtype=np.float32)
    q_768[0, 0] = 1.0
    q_864 = np.zeros((1, 864), dtype=np.float32)
    q_864[0, 0] = 1.0
    vis = [
        {"video_id": "v0", "timestamp_sec": 2.0, "score": 0.90, "branch": "visual", "branch_provenance": {"visual"}, "faiss_id": 0, "obj_boost": 0.0},
        {"video_id": "v1", "timestamp_sec": 6.0, "score": 0.60, "branch": "visual", "branch_provenance": {"visual"}, "faiss_id": 1, "obj_boost": 0.0},
    ]
    cl_out = cluster_multimodal_candidates(
        videoprism_union_k=10,
        video_keyframes=assets["video_keyframes"],
        lookup_true_visual_sim_fn=lambda *a, **kw: 0.0,
        visual_candidates=vis,
        ocr_candidates=[],
        asr_candidates=[],
        caption_only_candidates=[],
        caption_ordered_vids=[],
        vp_retrieval_res=None,
        vp_rank_map={},
        primary_q_864=q_864,
        primary_q_768=q_768,
        video_curve_cache={},
    )
    fus_out = fuse_lexical_visual_clusters(
        cl_out.clusters,
        high_spec_tokens={"runs"},
        low_spec_tokens=set(),
        proper_nouns_lower=set(),
        quoted_phrases=[],
        modality_intent="visual",
        routing_plan=None,
        disable_pure_visual_lexical_bonus=False,
    )

    class _NoOpSpatialVerifier:
        def prepare_query_context(self, *a, **kw):
            return None

    cand_deps = Stage6CandidateDeps(
        all_embeddings=assets["embs_768"],
        all_embeddings_unit_norm=False,
        augmented_embeddings=assets["aug_embs"],
        temporal_context_768=None,
        spatial_patches=None,
        video_keyframes=assets["video_keyframes"],
        video_kf_pts=assets["video_kf_pts"],
        video_kf_fids_arr=assets["video_kf_fids_arr"],
        video_durations=assets["video_durations"],
        dedup_video_objects={},
        dedup_video_obj_pts={},
        detector_covered_videos=set(),
        videoprism_retriever=None,
        spatial_action_verifier=_NoOpSpatialVerifier(),
        stage5_seq_blend_weight=0.0,
        is_spatial_patches_enabled_fn=lambda cfg: (False, "disabled"),
        video_passes_filters_fn=lambda vid, flt: True,
        count_spaced_adjacent_pairs_fn=lambda *a, **kw: 0,
        video_top2_visual_scores_fn=lambda *a, **kw: None,
        score_late_interaction_window_fn=lambda *a, **kw: 0.0,
    )
    s6_cands = build_stage6_candidates(
        cand_deps,
        query="a man runs",
        ablation_config="A5",
        filters=None,
        routing_plan=None,
        sub_clauses=["a man runs"],
        high_spec_tokens={"runs"},
        proper_nouns_lower=set(),
        quoted_phrases=[],
        visual_candidates=vis,
        clusters=cl_out.clusters,
        clusters_by_video=cl_out.clusters_by_video,
        by_video_raw=fus_out.by_video_raw,
        video_seq_scores={},
        video_min_clause_sim={},
        active_sims_768_all=None,
        clause_sims_all=None,
        primary_q_768=q_768,
        primary_q_864=q_864,
    )
    assert {m.video_id for m in s6_cands.cand_moments} == {"v0", "v1"}

    def _build_ranked(primary, fallback=None, top_k=20):
        return sorted(primary, key=lambda m: (-float(m.ranking_score), str(m.video_id)))[:top_k]

    class _UnloadedLTR:
        is_loaded = False
        model_type = ""
        metadata: dict = {}

    rerank_deps = Stage6RerankDeps(
        enable_videoprism=False,
        videoprism_retriever=None,
        videoprism_rerank_top_k=10,
        videoprism_rerank_weight=0.0,
        ltr_ranker=_UnloadedLTR(),
        ltr_blend_weight=0.0,
        skip_ltr_on_multievent=True,
        enable_grounder_v2=False,
        enable_clip_consensus_boost=False,
        enable_clip_branch=False,
        all_embeddings_unit_norm=False,
        temporal_rerank_lambda=0.0,
        temporal_rerank_top_k=10,
        grounder_dp_rerank_weight=0.0,
        grounder_vpg_rerank_weight=0.0,
        grounder_vpg_alpha=0.0,
        grounder_vpg_beta=0.0,
        is_temporal_rerank_enabled_fn=lambda cfg: (False, "disabled"),
        build_ranked_videos_fn=_build_ranked,
        apply_clip_consensus_boost_fn=lambda moms, *a, **kw: (moms, None, {"enabled": False}),
        apply_clip_reserve_stage_fn=lambda moms, *a, **kw: (moms, [m.video_id for m in moms], [], {"enabled": False}),
        apply_temporal_rerank_fn=lambda moms, *a, **kw: (moms, {"enabled": False}),
    )
    s6_rerank = rerank_stage6_candidates(
        rerank_deps,
        query="a man runs",
        top_k=2,
        ablation_config="A5",
        filters=None,
        sub_clauses=["a man runs"],
        cand_moments=list(s6_cands.cand_moments),
        cand_ltr_features=dict(s6_cands.cand_ltr_features),
        vid_ltr_eligible=set(fus_out.vid_ltr_eligible),
        per_video_exact_span=dict(fus_out.per_video_exact_span),
        vp_retrieval_res=None,
        vp_rank_map={},
        video_event_chains={},
        vpg_rerank_signals={},
        active_sims_768_all=None,
        primary_q_768=q_768,
    )
    assert [m.video_id for m in s6_rerank.aggregated_moments] == ["v0", "v1"]
    assert s6_rerank.clip_score_res is None

    qa = analyze_query_stage(
        query_decomposer=_FakeDecomposer(),
        extract_event_chain_fn=_fake_extract_event_chain,
        prepare_fts5_fn=_fake_prepare_fts5,
        original_query="a man runs",
        query="a man runs",
        mode="accurate",
        ablation_config="A5",
    )
    lex_deps = LexicalStageDeps(
        db_conn=None,
        e5_text_index=None,
        e5_caption_index=None,
        has_vlm_caption_fts=False,
        is_vlm_caption_dense_enabled_fn=lambda cfg: (False, "disabled"),
        is_vlm_caption_lexical_enabled_fn=lambda cfg: (False, "disabled"),
        compute_lexical_quality_fn=lambda *a, **kw: (0.0, 0.0),
        encode_e5_query_fn=lambda q: None,
        search_e5_text_index_fn=lambda *a, **kw: [],
        search_e5_caption_index_fn=lambda *a, **kw: [],
        lookup_true_visual_sim_fn=lambda *a, **kw: 0.0,
        video_passes_filters_fn=lambda vid, flt: True,
    )
    lex_out = run_lexical_stage(
        lex_deps,
        query="a man runs",
        ablation_config="A5",
        filters=None,
        routing_plan=None,
        fts_query="man runs",
        quoted_phrases=[],
        high_spec_tokens={"runs"},
        low_spec_tokens=set(),
        visual_candidates=vis,
        primary_q_864=q_864,
        primary_q_768=q_768,
        video_curve_cache={},
    )
    from videntra.pipelines.context import VisualRetrievalStageOutput

    vis_out = VisualRetrievalStageOutput(
        visual_candidates=vis,
        video_anchor_windows={},
        video_event_chains={},
        vpg_rerank_signals={},
        video_min_clause_sim={},
        stage2_retrieval_path="multiclause_exact_numpy",
        prefetched_vpg={},
        active_sims_768_all=None,
        active_sims_864_all=None,
        active_sims_comb_all=None,
        clause_sims_all=None,
        sub_vecs_768_mat=None,
        video_proposal_stats={"mode": "legacy"},
        vp_retrieval_res=None,
        vp_rank_map={},
        t_faiss_end=0.005,
    )
    fin_cfg = FinalizeStageConfig(
        enable_grounder_v2=False,
        enable_grounder_trace=False,
        grounder_stage6_fallback_top_k=0,
        multibackbone_features_dir=None,
        enable_videoprism=False,
        p85_coverage_mode="legacy",
        stage2_selection_mode="frame_topk",
        video_proposal_mode="frame_topk",
        video_proposal_top_n=20,
        video_proposal_anchors_per_video=1,
        video_proposal_min_pts_gap=4.0,
        video_proposal_clip_reserve_ratio=0.0,
        disable_pure_visual_lexical_bonus=False,
        enable_spatial_patches=False,
        enable_vlm_caption_lexical=False,
        enable_vlm_caption_dense=False,
        enable_temporal_rerank=False,
        temporal_rerank_mode="off",
        temporal_rerank_lambda=0.0,
        temporal_rerank_top_k=10,
        temporal_rerank_window_sec=10.0,
        temporal_rerank_max_frames=16,
        temporal_rerank_tau=0.1,
        enable_clip_branch=False,
        enable_clip_consensus_boost=False,
        clip_reserve_k=0,
        clip_window_size=4,
        ltr_blend_weight=0.0,
        fast_reranker_mode="off",
        has_frame_object_runs=False,
        detector_covered_videos_count=0,
        vlm_rerank_enabled=False,
        last_translation_info=None,
    )
    fin_deps = FinalizeStageDeps(
        db_conn=None,
        video_keyframes=assets["video_keyframes"],
        video_durations=assets["video_durations"],
        video_kf_pts=assets["video_kf_pts"],
        video_kf_fids_arr=assets["video_kf_fids_arr"],
        all_embeddings=assets["embs_768"],
        videoprism_retriever=None,
        query_decomposer=_FakeDecomposer(),
        batch_localize_grounder_v2_fn=lambda *a, **kw: {},
        localize_grounder_v2_fn=lambda *a, **kw: None,
        compute_video_visual_curve_fn=lambda *a, **kw: ([], np.zeros(0, dtype=np.float32)),
        apply_vlm_reranker_fn=lambda q, fin, cands, *a, **kw: (fin, cands, {"enabled": False}),
        build_ranked_videos_fn=_build_ranked,
        build_degraded_diagnostics_fn=lambda cfg: {},
    )
    fin_out = refine_and_finalize_moments(
        fin_cfg,
        fin_deps,
        original_query="a man runs",
        query="a man runs",
        top_k=2,
        ranking_mode="diverse_video",
        ablation_config="A5",
        modality_intent="visual",
        qa=qa,
        vis_out=vis_out,
        lex_out=lex_out,
        clustering=cl_out,
        fusion=fus_out,
        s6_cands=s6_cands,
        s6_rerank=s6_rerank,
        stage2_fallback_reason="unit_test_fallback",
        primary_q_768=q_768,
        primary_q_864=q_864,
        t_start=0.0,
        t_encode_end=0.002,
        t_fusion_end=0.008,
    )
    assert [m.video_id for m in fin_out.moments] == ["v0", "v1"]
    assert fin_out.diagnostics["fallback_reason"] == "unit_test_fallback"
    assert fin_out.timings["t_total_ms"] >= 0.0
    assert fin_out.active_query_sims is None


def _make_lean_cfg_deps(assets, *, enable_grounder_v2: bool = True, mb_dir: str | None = "."):
    fake_fd = {
        "duration": 30.0,
        "pts_sec": np.linspace(1.0, 29.0, 12, dtype=np.float64),
        "ordinals": np.arange(12, dtype=np.int64),
        "sig400": np.ones((12, 1152), dtype=np.float32),
    }
    mb_store = {
        "frame_data": {"full::v0": fake_fd, "full::v1": fake_fd},
        "tmap": {},
        "norm_tmap": {},
        "norm_fn": lambda s: s,
        "tvecs": {},
    }

    def _det_vpg(cvids, *a, **kw):
        vpg_sig = kw.get("vpg_signals_out")
        res = {}
        for i, vid in enumerate(cvids):
            sp = EventSpanPrediction("e0", "a man runs", "start", 1.0, 10.0, 2, 5.0, 1, 4, 0.9 - 0.1 * i, "supported")
            res[vid] = EventChainLocalizationResult(0.9 - 0.1 * i, 0.9 - 0.1 * i, 0.0, 0.1, (sp,), 1.0, 10.0, True)
            if vpg_sig is not None:
                vpg_sig[vid] = (0.9 - 0.1 * i, 0.5)
        return res

    cfg = LeanCascadeConfig(
        enable_grounder_v2=enable_grounder_v2,
        multibackbone_features_dir=mb_dir,
        defer_768_encode_mode="conditional_fallback",
        coarse_to_fine_top_k=0,
        c2f_multiscale_fusion=False,
        c2f_base_fine_weight=0.5,
        c2f_fusion_temp=1.0,
        c2f_k4_fine_bonus=0.0,
        fast_reranker_mode="off",
        fast_reranker_dir=None,
        grounder_vpg_alpha=0.5,
        grounder_vpg_rerank_weight=0.5,
        grounder_calibrate_overlength=False,
        vprg_ground_top_k=False,
        p85_coverage_mode="legacy",
        capture_vpg_signals=False,
        capture_reloc_inputs=False,
        selective_reloc_config=None,
        db_path=None,
        original_query="a man runs",
        last_translation_info=None,
        vlm_rerank_enabled=False,
    )
    deps = LeanCascadeDeps(
        db_conn=None,
        aug_index=assets["aug_index"],
        keyframe_map=assets["keyframe_map"],
        video_durations=assets["video_durations"],
        video_keyframes=assets["video_keyframes"],
        video_kf_matrix=assets["video_kf_matrix"],
        query_decomposer=_FakeDecomposer(),
        ensure_mb_store_fn=lambda: mb_store,
        ensure_mb_dense128_store_fn=lambda: None,
        ensure_mb_packed_and_hubness_fn=lambda mb: None,
        ensure_grounder_v2_fn=lambda: None,
        ensure_fast_reranker_fn=lambda *a, **kw: None,
        resolve_or_encode_mb_clauses_fn=lambda mb, clauses: (
            {"sig400": np.ones((len(clauses), 1152), dtype=np.float32)},
            ("sig400",),
            False,
        ),
        shortlist_3bb_candidates_fn=lambda *a, **kw: [("v0", 0.9), ("v1", 0.6)],
        query_lexical_candidates_fn=lambda *a, **kw: ({}, {"ocr_hits": 0, "asr_hits": 0, "e5_hits": 0}),
        batch_localize_grounder_v2_fn=_det_vpg,
        apply_selective_relocalization_fn=lambda **kw: {},
        select_matching_frame_data_fn=lambda *a, **kw: None,
        build_reloc_payload_fn=lambda **kw: None,
        apply_vlm_reranker_fn=lambda q, fin, cands, *a, **kw: (fin, cands, {"enabled": False}),
        build_degraded_diagnostics_fn=lambda cfg_name: {},
        video_passes_filters_fn=lambda vid, flt: True,
    )
    return cfg, deps


def test_lean_cascade_aborts_cleanly_on_missing_preconditions():
    assets = _make_fake_index_assets()
    cfg, deps = _make_lean_cfg_deps(assets, enable_grounder_v2=False, mb_dir=None)
    reasons: list[str] = []
    out = run_lean_vpg_cascade(
        cfg,
        deps,
        query="a man runs",
        top_k=2,
        ranking_mode="diverse_video",
        filters=None,
        ablation_config="A5",
        routing_plan=None,
        modality_intent="visual",
        sub_clauses=[],
        sub_clause_ids=[],
        sub_clause_rels=[],
        fallback_reason_out=reasons,
        primary_q_864_mat=None,
        t_start=0.0,
        t_parse_end=0.001,
        t_encode_end=0.002,
    )
    assert out is None
    assert reasons == ["lean_cascade_preconditions_unmet"]


def test_lean_cascade_shortlist_and_timing_invariant():
    assets = _make_fake_index_assets()
    cfg, deps = _make_lean_cfg_deps(assets)
    events: list[str] = []
    out = run_lean_vpg_cascade(
        cfg,
        deps,
        query="a man runs",
        top_k=2,
        ranking_mode="diverse_video",
        filters=None,
        ablation_config="A5",
        routing_plan=None,
        modality_intent="visual",
        sub_clauses=["a man runs"],
        sub_clause_ids=["e0"],
        sub_clause_rels=["start"],
        primary_q_864_mat=None,
        t_start=0.0,
        t_parse_end=0.001,
        t_encode_end=0.002,
        stage_callback=lambda name, payload: events.append(name),
    )
    assert out is not None
    assert [m.video_id for m in out.moments] == ["v0", "v1"]
    assert events == ["stage1_vpg"]
    assert out.diagnostics["fallback_reason"] is None
    assert out.timings["t_fts5_ms"] == 0.0
    assert out.timings["t_fusion_ms"] == 0.0
    assert out.rf_state is not None
