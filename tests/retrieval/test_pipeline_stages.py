"""Unit tests for decomposed pipeline stage modules (P2)."""
from __future__ import annotations

import faiss
import numpy as np

from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline
from videntra.retrieval.visual import RankedMoment


def _make_min_pipeline() -> UnifiedMultimodalSearchPipeline:
    p = UnifiedMultimodalSearchPipeline(lazy_load=True, use_disk_cache=False)
    p.augmented_embeddings = np.zeros((3, 864), dtype=np.float32)
    p.augmented_embeddings[0, 0] = 0.90
    p.augmented_embeddings[1, 0] = 0.60
    p.augmented_embeddings[2, 0] = 0.30
    p.aug_index = faiss.IndexFlatIP(864)
    p.aug_index.add(p.augmented_embeddings)
    p.keyframe_map = {
        i: {"video_id": f"v{i}", "pts_time": float(i * 4 + 2), "source_frame_index": i * 10}
        for i in range(3)
    }
    p.video_keyframes = {
        f"v{i}": [{"faiss_id": i, "pts_time": float(i * 4 + 2), "source_frame_index": i * 10}]
        for i in range(3)
    }
    p.video_durations = {f"v{i}": 30.0 for i in range(3)}

    def _encode(texts):
        v = np.zeros((len(texts), 768), dtype=np.float32)
        v[:, 0] = 1.0
        return v

    p.encode_texts = _encode
    return p


def test_query_stage_analysis_and_supplemental_objects():
    from videntra.pipelines.query_stage import QueryAnalysisResult, analyze_query_stage

    p = _make_min_pipeline()
    res = analyze_query_stage(
        p,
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
    from videntra.pipelines.query_stage import apply_relation_rerank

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
    from videntra.pipelines.query_stage import execute_fast_search

    p = _make_min_pipeline()
    q_864 = np.zeros((1, 864), dtype=np.float32)
    q_864[0, 0] = 1.0
    out = execute_fast_search(
        p,
        original_query="test",
        primary_q_864_mat=q_864,
        top_k=2,
        ranking_mode="diverse_video",
        filters=None,
        t_start=0.0,
        t_parse_end=0.001,
        t_encode_end=0.002,
    )
    assert [m.video_id for m in out] == ["v0", "v1"]
    assert p._last_evidence_pool["evidence_pool_video_ids"] == ["v0", "v1", "v2"]
    assert p.last_timings["t_fts5_ms"] == 0.0
    assert p.last_timings["t_fusion_ms"] == 0.0



def test_lean_cascade_aborts_cleanly_on_missing_preconditions():
    from videntra.pipelines.lean_cascade import run_lean_vpg_cascade

    p = _make_min_pipeline()
    reasons: list[str] = []
    out = run_lean_vpg_cascade(
        p,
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
    from videntra.localization.vpg_transformer import (
        EventChainLocalizationResult,
        EventSpanPrediction,
    )
    from videntra.pipelines.lean_cascade import run_lean_vpg_cascade

    p = _make_min_pipeline()
    p.enable_grounder_v2 = True
    p.multibackbone_features_dir = "."
    p.defer_768_encode_mode = "conditional_fallback"
    fake_fd = {
        "duration": 30.0,
        "pts_sec": np.linspace(1.0, 29.0, 12, dtype=np.float64),
        "ordinals": np.arange(12, dtype=np.int64),
        "sig400": np.ones((12, 1152), dtype=np.float32),
    }
    p._mb_store = {
        "frame_data": {"full::v0": fake_fd, "full::v1": fake_fd},
        "tmap": {},
        "norm_tmap": {},
        "norm_fn": lambda s: s,
        "tvecs": {},
    }
    p._resolve_or_encode_mb_clauses = lambda mb, clauses: (
        {"sig400": np.ones((len(clauses), 1152), dtype=np.float32)},
        ("sig400",),
        False,
    )
    p._shortlist_3bb_candidates = lambda *a, **kw: [("v0", 0.9), ("v1", 0.6)]

    def _det_vpg(cvids, *a, **kw):
        vpg_sig = kw.get("vpg_signals_out")
        res = {}
        for i, vid in enumerate(cvids):
            sp = EventSpanPrediction("e0", "a man runs", "start", 1.0, 10.0, 2, 5.0, 1, 4, 0.9 - 0.1 * i, "supported")
            res[vid] = EventChainLocalizationResult(0.9 - 0.1 * i, 0.9 - 0.1 * i, 0.0, 0.1, (sp,), 1.0, 10.0, True)
            if vpg_sig is not None:
                vpg_sig[vid] = (0.9 - 0.1 * i, 0.5)
        return res

    p._batch_localize_with_grounder_v2 = _det_vpg
    events: list[str] = []
    out = run_lean_vpg_cascade(
        p,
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
    assert [m.video_id for m in out] == ["v0", "v1"]
    assert events == ["stage1_vpg"]
    assert p.last_diagnostics["fallback_reason"] is None
    assert p.last_timings["t_fts5_ms"] == 0.0
    assert p.last_timings["t_fusion_ms"] == 0.0


def test_cluster_and_fuse_visual_and_missing_lexical():
    from videntra.fusion.candidate_fusion import (
        cluster_multimodal_candidates,
        fuse_lexical_visual_clusters,
    )

    p = _make_min_pipeline()
    q_768 = np.zeros((1, 768), dtype=np.float32)
    q_768[0, 0] = 1.0
    q_864 = np.zeros((1, 864), dtype=np.float32)
    q_864[0, 0] = 1.0
    vis = [
        {"video_id": "v0", "timestamp_sec": 2.0, "score": 0.90, "branch": "visual", "branch_provenance": {"visual"}, "faiss_id": 0, "obj_boost": 0.0},
        {"video_id": "v1", "timestamp_sec": 6.0, "score": 0.60, "branch": "visual", "branch_provenance": {"visual"}, "faiss_id": 1, "obj_boost": 0.0},
    ]
    cl_out = cluster_multimodal_candidates(
        p,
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


def test_lexical_stage_handles_missing_db_gracefully():
    from videntra.pipelines.lexical_stage import run_lexical_stage

    p = _make_min_pipeline()
    p.db_conn = None
    q_768 = np.zeros((1, 768), dtype=np.float32)
    q_864 = np.zeros((1, 864), dtype=np.float32)
    out = run_lexical_stage(
        p,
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


