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
