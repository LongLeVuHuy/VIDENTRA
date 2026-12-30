"""Characterization & telemetry invariant tests before/after incremental refactoring of unified_pipeline."""
from __future__ import annotations

from dataclasses import replace as dataclass_replace
import faiss
import numpy as np

from videntra.retrieval.unified_pipeline import (
    UnifiedMultimodalSearchPipeline,
    unified_result_dict,
)


def _make_char_pipeline() -> UnifiedMultimodalSearchPipeline:
    p = UnifiedMultimodalSearchPipeline(lazy_load=True, use_disk_cache=False)
    p.augmented_embeddings = np.zeros((3, 864), dtype=np.float32)
    p.augmented_embeddings[0, 0] = 0.95
    p.augmented_embeddings[1, 0] = 0.65
    p.augmented_embeddings[2, 0] = 0.35
    p.aug_index = faiss.IndexFlatIP(864)
    p.aug_index.add(p.augmented_embeddings)
    p.index = faiss.IndexFlatIP(768)
    p.index.add(np.zeros((3, 768), dtype=np.float32))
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
        vec = np.zeros((len(texts), 768), dtype=np.float32)
        vec[:, 0] = 1.0
        return vec

    p.encode_texts = _encode
    return p


def test_characterization_search_with_metadata_contract():
    p = _make_char_pipeline()
    out = p.search_with_metadata(
        snapshot_id="char_s1",
        query="a man runs then drinks water",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert out["snapshot_id"] == "char_s1"
    assert len(out["moments"]) == 2
    assert out["moments"][0].video_id == "v0"
    assert isinstance(out["diagnostics"], dict)
    assert isinstance(out["timings"], dict)
    for k in ("t_parse_ms", "t_encode_ms", "t_faiss_ms", "t_non_neural_ms", "t_total_ms"):
        assert k in out["timings"]
        assert out["timings"][k] >= 0.0
    d0 = unified_result_dict(out["moments"][0], "char_s1")
    assert d0["video_id"] == "v0"
    assert "provenance" in d0 and "timing_metadata" in d0


def test_t_non_neural_ms_excludes_vpg_and_vlm_time():
    """Phase 8 telemetry invariant: t_non_neural_ms must exclude neural VPG and VLM execution."""
    # Direct formula check on lean cascade timings dict contract via synthetic lean run
    from videntra.retrieval.visual import RankedMoment

    p = _make_char_pipeline()
    # Mock lean cascade dependencies minimally to exercise line 3766 timing block
    p.lean_vpg_cascade = True
    p.multibackbone_features_dir = "."  # truthy sentinel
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
    p._resolve_or_encode_mb_clauses = lambda mb, clauses: ({"sig400": np.ones((len(clauses), 1152), dtype=np.float32)}, ("sig400",), True)
    p._shortlist_3bb_candidates = lambda *a, **kw: [("v0", 0.9), ("v1", 0.6)]

    import time

    def _slow_vpg(*a, **kw):
        time.sleep(0.03)
        from videntra.localization.vpg_transformer import EventChainLocalizationResult, EventSpanPrediction
        sp = EventSpanPrediction("e0", "a man runs", "start", 1.0, 10.0, 2, 5.0, 1, 4, 0.9, "supported")
        res = EventChainLocalizationResult(0.9, 0.9, 0.0, 0.1, (sp,), 1.0, 10.0, True)
        vpg_sig = kw.get("vpg_signals_out")
        if vpg_sig is not None:
            vpg_sig["v0"] = (0.9, 0.5)
            vpg_sig["v1"] = (0.6, 0.3)
        return {"v0": res, "v1": res}

    p._batch_localize_with_grounder_v2 = _slow_vpg
    out = p.search_with_metadata(
        snapshot_id="char_s1",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    t = out["timings"]
    assert t["t_vpg_ms"] >= 20.0
    assert t["t_non_neural_ms"] < t["t_vpg_ms"]
    assert "t_fast_rerank_ms" in t


def test_apply_selective_relocalization_with_numpy_embeddings():
    """Regression test: numpy ndarray dict lookup must never trigger ambiguous truth-value ValueError."""
    from videntra.localization.vpg_transformer import EventChainLocalizationResult, EventSpanPrediction

    p = _make_char_pipeline()
    p.selective_reloc_config = {
        "enabled": True,
        "mode": "full_selective",
        "uncertainty_mode": "rule_based",
        "scorer_mode": "training_free",
        "max_events_to_refine": 2,
        "uncertainty_thresh": 0.1,
        "delta_accept": 0.01,
        "use_chain_dp": True,
    }
    sp0 = EventSpanPrediction("e0", "a man runs", "start", 1.0, 12.0, 2, 5.0, 0, 5, 0.7, "supported")
    sp1 = EventSpanPrediction("e1", "a man drinks", "before", 13.0, 25.0, 8, 18.0, 6, 11, 0.7, "supported")
    chains = {"v0": EventChainLocalizationResult(0.8, 0.7, 0.0, 0.1, (sp0, sp1), 1.0, 25.0, True)}
    fd = {
        "duration": 30.0,
        "pts_sec": np.linspace(1.0, 29.0, 12, dtype=np.float64),
        "ordinals": np.arange(12, dtype=np.int64),
        "sig400": np.random.RandomState(42).randn(12, 64).astype(np.float32),
        "pe_l": np.random.RandomState(7).randn(12, 64).astype(np.float32),
    }
    mb48 = {"frame_data": {"full::v0": fd}}
    cl_embs = {
        "sig400": np.ones((2, 64), dtype=np.float32),
        "pe_l": np.ones((2, 64), dtype=np.float32),
    }
    sigs = {"v0": (0.8, 0.6)}
    p._apply_selective_relocalization_to_chains(
        vpg_chains=chains,
        event_sigs_map={},
        vpg_signals=sigs,
        cand_vids=["v0"],
        sub_clauses=["a man runs", "a man drinks"],
        sub_clause_rels=["start", "before"],
        cl_embs_mb=cl_embs,
        active_bbs=("sig400", "pe_l"),
        mb48=mb48,
        mb128=None,
    )
    assert p._last_selective_reloc_stats["videos_processed"] == 1
    assert len(chains["v0"].spans) == 2


def _make_lean_char_pipeline(
    *,
    num_videos: int = 2,
    shortlist_scores: list[tuple[str, float]] | None = None,
    defer_mode: str = "conditional_fallback",
) -> tuple[UnifiedMultimodalSearchPipeline, dict[str, int]]:
    from videntra.localization.vpg_transformer import (
        EventChainLocalizationResult,
        EventSpanPrediction,
    )

    p = _make_char_pipeline()
    p.lean_vpg_cascade = True
    p.enable_grounder_v2 = True
    p.multibackbone_features_dir = "."
    p.defer_768_encode_mode = defer_mode
    encode_calls = {"count": 0}
    orig_encode = p.encode_texts

    def _counting_encode(texts):
        encode_calls["count"] += 1
        return orig_encode(texts)

    p.encode_texts = _counting_encode
    fake_fd = {
        "duration": 30.0,
        "pts_sec": np.linspace(1.0, 29.0, 12, dtype=np.float64),
        "ordinals": np.arange(12, dtype=np.int64),
        "sig400": np.ones((12, 1152), dtype=np.float32),
    }
    p._mb_store = {
        "frame_data": {f"full::v{i}": fake_fd for i in range(num_videos)},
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
    scores = shortlist_scores if shortlist_scores is not None else [
        (f"v{i}", round(0.9 - 0.1 * i, 4)) for i in range(num_videos)
    ]
    p._shortlist_3bb_candidates = lambda *a, **kw: list(scores)

    def _det_vpg(*a, **kw):
        out = {}
        vpg_sig = kw.get("vpg_signals_out")
        cands = a[0] if len(a) > 0 else [vid for vid, _ in scores]
        for idx, vid in enumerate(cands):
            sp = EventSpanPrediction(
                "e0", "a man runs", "start", 1.0, 10.0, 2, 5.0, 1, 4,
                max(0.1, 0.9 - 0.05 * idx), "supported",
            )
            out[vid] = EventChainLocalizationResult(
                max(0.1, 0.9 - 0.05 * idx),
                max(0.1, 0.9 - 0.05 * idx),
                0.0,
                0.1,
                (sp,),
                1.0,
                10.0,
                True,
            )
            if vpg_sig is not None:
                vpg_sig[vid] = (max(0.1, 0.9 - 0.05 * idx), 0.5)
        return out

    p._batch_localize_with_grounder_v2 = _det_vpg
    return p, encode_calls


def test_characterization_empty_query_after_valid_query_resets_state():
    p = _make_char_pipeline()
    valid = p.search_with_metadata(
        snapshot_id="s_valid",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert len(valid["moments"]) == 2
    assert p.last_timings
    assert p.last_diagnostics

    assert p.search("   ") == []
    assert p.last_timings == {}
    assert p.last_diagnostics == {}
    assert p.last_translation_info is None
    assert p._last_clip_score_res is None
    assert p._last_primary_q_768 is None

    empty_meta = p.search_with_metadata(snapshot_id="s_empty", query="")
    assert empty_meta["moments"] == []
    assert empty_meta["ranked_videos"] == []
    assert empty_meta["timings"]["lock_wait_ms"] >= 0.0
    assert empty_meta["timings"]["inference_ms"] >= 0.0
    assert "t_faiss_ms" not in empty_meta["timings"]
    assert empty_meta["diagnostics"]["ranked_videos"] == []
    assert empty_meta["evidence_pool"] == {}


def test_characterization_fast_mode_exit_and_tie_breaking():
    p = UnifiedMultimodalSearchPipeline(lazy_load=True, use_disk_cache=False)
    p.augmented_embeddings = np.zeros((3, 864), dtype=np.float32)
    p.augmented_embeddings[0, 0] = 0.85
    p.augmented_embeddings[1, 0] = 0.85
    p.augmented_embeddings[2, 0] = 0.40
    p.aug_index = faiss.IndexFlatIP(864)
    p.aug_index.add(p.augmented_embeddings)
    p.index = faiss.IndexFlatIP(768)
    p.index.add(np.zeros((3, 768), dtype=np.float32))
    p.keyframe_map = {
        0: {"video_id": "va", "pts_time": 4.0, "source_frame_index": 12},
        1: {"video_id": "vb", "pts_time": 8.0, "source_frame_index": 24},
        2: {"video_id": "vc", "pts_time": 12.0, "source_frame_index": 36},
    }
    p.video_keyframes = {
        "va": [{"faiss_id": 0, "pts_time": 4.0, "source_frame_index": 12}],
        "vb": [{"faiss_id": 1, "pts_time": 8.0, "source_frame_index": 24}],
        "vc": [{"faiss_id": 2, "pts_time": 12.0, "source_frame_index": 36}],
    }
    p.video_durations = {"va": 30.0, "vb": 30.0, "vc": 30.0}

    def _encode(texts):
        v = np.zeros((len(texts), 768), dtype=np.float32)
        v[:, 0] = 1.0
        return v

    p.encode_texts = _encode
    out = p.search_with_metadata(
        snapshot_id="s_fast",
        query="a man runs",
        top_k=3,
        mode="fast",
        ranking_mode="diverse_video",
    )
    moments = out["moments"]
    assert [m.video_id for m in moments] == ["vb", "va", "vc"]
    assert [m.ranking_score for m in moments] == [0.81603, 0.81603, 0.38401]
    assert [(m.start_original_frame_index, m.end_original_frame_index, m.representative_original_frame_index) for m in moments] == [
        (24, 24, 24),
        (12, 12, 12),
        (36, 36, 36),
    ]
    assert [m.representative_timestamp_seconds for m in moments] == [8.0, 4.0, 12.0]
    assert all(m.match_status == "visual" for m in moments)
    assert out["evidence_pool"]["evidence_pool_video_ids"] == ["vb", "va", "vc"]
    assert out["evidence_pool"]["evidence_pool_scores"] == [0.81603, 0.81603, 0.38401]
    t = out["timings"]
    assert t["t_fts5_ms"] == 0.0
    assert t["t_fusion_ms"] == 0.0
    assert t["t_boundary_ms"] == 0.0
    assert t["t_non_neural_ms"] >= 0.0


def test_characterization_lean_vpg_success_callbacks_and_fields():
    p, encode_calls = _make_lean_char_pipeline(num_videos=2)
    cb_events: list[tuple[str, list[str]]] = []

    def _cb(stage_name: str, payload: dict):
        cb_events.append((stage_name, sorted(payload.keys())))

    out = p.search_with_metadata(
        snapshot_id="s_lean",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
        stage_callback=_cb,
    )
    assert encode_calls["count"] == 1  # num_videos=2 < 20 triggers conditional_fallback 768d encode
    assert [m.video_id for m in out["moments"]] == ["v0", "v1"]
    assert out["moments"][0].ranking_score >= out["moments"][1].ranking_score
    assert len(out["moments"][0].event_spans) == 1
    assert out["moments"][0].representative_original_frame_index == 0
    assert out["moments"][0].representative_timestamp_seconds == 2.0
    assert out["diagnostics"]["lean_vpg_cascade_used"] is True
    assert out["diagnostics"]["fallback_reason"] is None
    assert cb_events == [("stage1_vpg", ["diagnostics", "moments", "parser_status", "query_graph", "timings"])]
    assert out["timings"]["t_fts5_ms"] == 0.0
    assert out["timings"]["t_fusion_ms"] == 0.0
    assert "t_fast_rerank_ms" in out["timings"]


def test_characterization_lean_vpg_returns_none_falls_back_to_legacy():
    p, encode_calls = _make_lean_char_pipeline(num_videos=2)
    p._resolve_or_encode_mb_clauses = lambda mb, clauses: (None, (), False)
    out = p.search_with_metadata(
        snapshot_id="s_fb",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert encode_calls["count"] == 1
    assert out["diagnostics"]["fallback_reason"] == "clause_encoding_unavailable"
    assert [m.video_id for m in out["moments"]] == ["v0", "v1"]
    assert "t_faiss_ms" in out["timings"]


def test_characterization_missing_ocr_asr_degrades_gracefully():
    p = _make_char_pipeline()
    p.db_conn = None
    out = p.search_with_metadata(
        snapshot_id="s_no_lex",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert [m.video_id for m in out["moments"]] == ["v0", "v1"]
    degraded = out["diagnostics"]["degraded"]
    assert isinstance(degraded, dict)
    assert degraded["lexical_db"] == {"status": "missing_artifact", "reason": "db_conn_none"}
    assert degraded["e5_text_index"] == {"status": "missing_artifact", "reason": "e5_text_index_not_loaded"}


def test_characterization_filter_empties_all_results():
    p = _make_char_pipeline()
    out = p.search_with_metadata(
        snapshot_id="s_filter_empty",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
        filters={"video_ids": ["nonexistent_vid"]},
    )
    assert out["moments"] == []
    assert out["ranked_videos"] == []
    assert isinstance(out["timings"], dict)
    assert isinstance(out["diagnostics"], dict)


def test_characterization_lazy_768_encoding_invocation_count():
    # Strong shortlist (>= 20 videos, clear top1-top2 margin, top1 >= 0.22) => 0 calls
    strong_scores = [(f"v{i}", round(0.95 - 0.03 * i, 4)) for i in range(20)]
    p_strong, calls_strong = _make_lean_char_pipeline(
        num_videos=20,
        shortlist_scores=strong_scores,
        defer_mode="conditional_fallback",
    )
    out_s = p_strong.search_with_metadata(
        snapshot_id="s_lazy_strong",
        query="a man runs",
        top_k=5,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert len(out_s["moments"]) == 5
    assert calls_strong["count"] == 0

    # Weak shortlist (top1 < 0.22 and < 20 candidates) => 1 lazy fallback encode
    weak_scores = [("v0", 0.15), ("v1", 0.14)]
    p_weak, calls_weak = _make_lean_char_pipeline(
        num_videos=2,
        shortlist_scores=weak_scores,
        defer_mode="conditional_fallback",
    )
    out_w = p_weak.search_with_metadata(
        snapshot_id="s_lazy_weak",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert len(out_w["moments"]) == 2
    assert calls_weak["count"] == 1


def test_characterization_consecutive_requests_isolate_state():
    p = _make_char_pipeline()
    first = p.search_with_metadata(
        snapshot_id="s_iso_1",
        query="a man runs",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    first_vids = [m.video_id for m in first["moments"]]
    first_diag_q = first["diagnostics"]["original_query"]
    assert first_vids == ["v0", "v1"]
    assert first_diag_q == "a man runs"

    second = p.search_with_metadata(
        snapshot_id="s_iso_2",
        query="a dog jumps",
        top_k=1,
        mode="fast",
        ranking_mode="diverse_video",
        filters={"video_ids": ["v2"]},
    )
    assert [m.video_id for m in second["moments"]] == ["v2"]
    assert second["evidence_pool"]["original_query"] == "a dog jumps"
    assert second["timings"]["t_fts5_ms"] == 0.0
    assert second["timings"]["t_fusion_ms"] == 0.0
    # Verify first snapshot's returned dicts were not mutated by second call
    assert [m.video_id for m in first["moments"]] == first_vids
    assert first["diagnostics"]["original_query"] == first_diag_q

    third = p.search_with_metadata(
        snapshot_id="s_iso_3",
        query="a cat sleeps",
        top_k=2,
        mode="accurate",
        ranking_mode="diverse_video",
    )
    assert [m.video_id for m in third["moments"]] == ["v0", "v1"]
    assert third["diagnostics"]["original_query"] == "a cat sleeps"
    assert third["snapshot_id"] == "s_iso_3"

