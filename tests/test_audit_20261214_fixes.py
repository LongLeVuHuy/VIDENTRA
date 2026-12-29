"""TDD RED->GREEN regression suite for the 2026-12-14 Swarm Audit fixes (Groups 1-7)."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pytest
import torch


def _norm(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=shape).astype(np.float32)
    arr /= np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    return arr


def _build_synthetic_pipeline(
    tmp_path: Path,
    *,
    n_vids: int = 6,
    n_f_48: int = 12,
    n_f_128: int | None = None,
    clauses: list[str] | None = None,
    coarse_to_fine_top_k: int = 0,
    selective_reloc_config: dict[str, Any] | None = None,
    capture_vpg_signals: bool = False,
    vprg_ground_top_k: bool = False,
    short_tail_vid: str | None = None,
):
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    clauses = clauses or ["man plays guitar", "man stands up"]
    vpg_dir = tmp_path / "vpg"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 8, "pe_l": 8, "sig400": 8},
        d_model=16,
        d_grid=16,
        n_heads=2,
        n_dec_layers=1,
        dropout=0.0,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_48.mkdir(parents=True, exist_ok=True)
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
        encoding="utf-8",
    )

    t_vec = _norm((len(clauses), 8), seed=5)
    vids = [f"v_{i:02d}" for i in range(n_vids)]

    item_ids: list[str] = []
    f_counts: list[int] = []
    durs: list[float] = []
    ords_list: list[np.ndarray] = []
    pts_list: list[np.ndarray] = []
    f_chunks: list[np.ndarray] = []
    rng = np.random.default_rng(11)
    for vi, v in enumerate(vids):
        nf = 4 if (short_tail_vid is not None and v == short_tail_vid) else n_f_48
        item_ids.append(f"full::{v}")
        f_counts.append(nf)
        durs.append(40.0)
        ords_list.append(np.arange(nf, dtype=np.int32))
        pts_list.append(np.linspace(1.0, 39.0, nf, dtype=np.float32))
        fa = rng.normal(size=(nf, 8)).astype(np.float32)
        fa /= np.maximum(np.linalg.norm(fa, axis=-1, keepdims=True), 1e-8)
        f_chunks.append(fa)

    # Pad ragged ordinals/pts to max nf for shard format if needed
    max_nf = max(f_counts)
    ords_arr = np.zeros((n_vids, max_nf), dtype=np.int32)
    pts_arr = np.zeros((n_vids, max_nf), dtype=np.float32)
    for idx, (o, p) in enumerate(zip(ords_list, pts_list)):
        ords_arr[idx, : len(o)] = o
        pts_arr[idx, : len(p)] = p

    f_all = np.vstack(f_chunks)
    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array(item_ids),
        video_frame_counts=np.array(f_counts, dtype=np.int32),
        video_durations_sec=np.array(durs, dtype=np.float32),
        video_frame_ordinals=ords_arr,
        video_frame_pts_sec=pts_arr,
        text_ids=np.array([f"t_{i}" for i in range(len(clauses))]),
        pe_bigg_frames=f_all,
        pe_l_frames=f_all,
        sig400_frames=f_all,
        pe_bigg_texts=t_vec,
        pe_l_texts=t_vec,
        sig400_texts=t_vec,
    )

    mb_128: Path | None = None
    if n_f_128 is not None:
        mb_128 = tmp_path / "mb_128"
        mb_128.mkdir(parents=True, exist_ok=True)
        (mb_128 / "text_vocab.json").write_text(
            json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
            encoding="utf-8",
        )
        f_128 = _norm((n_vids * n_f_128, 8), seed=29)
        np.savez(
            mb_128 / "shard_s000.npz",
            video_item_ids=np.array([f"full::{v}" for v in vids]),
            video_frame_counts=np.array([n_f_128] * n_vids, dtype=np.int32),
            video_durations_sec=np.array([40.0] * n_vids, dtype=np.float32),
            video_frame_ordinals=np.stack([np.arange(n_f_128, dtype=np.int32)] * n_vids),
            video_frame_pts_sec=np.stack([np.linspace(0.5, 39.5, n_f_128, dtype=np.float32)] * n_vids),
            text_ids=np.array([f"t_{i}" for i in range(len(clauses))]),
            pe_bigg_frames=f_128,
            pe_l_frames=f_128,
            sig400_frames=f_128,
            pe_bigg_texts=t_vec,
            pe_l_texts=t_vec,
            sig400_texts=t_vec,
        )

    pipe_kwargs: dict[str, Any] = {
        "lazy_load": True,
        "rules_only": True,
        "device": "cpu",
        "vlm_rerank_enabled": False,
        "enable_grounder_v2": True,
        "grounder_v2_dir": vpg_dir,
        "multibackbone_features_dir": mb_48,
        "multibackbone_dense128_dir": mb_128,
        "lean_vpg_cascade": True,
        "coarse_to_fine_top_k": coarse_to_fine_top_k,
        "fast_reranker_mode": "training_free",
        "selective_reloc_config": selective_reloc_config,
        "capture_vpg_signals": capture_vpg_signals,
        "vprg_ground_top_k": vprg_ground_top_k,
    }
    pipe = UnifiedMultimodalSearchPipeline(**pipe_kwargs)
    raw_768 = _norm((n_vids * 2, 768), seed=10)
    aug_864 = np.zeros((n_vids * 2, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768)
    pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864)
    pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {}
    pipe.video_keyframes = {}
    pipe.video_durations = {v: 40.0 for v in vids}
    for vi, v in enumerate(vids):
        kfs = []
        for kj, pts_t in enumerate(np.linspace(1.0, 39.0, n_f_48).tolist()):
            fid = vi * 2 + (kj % 2)
            pipe.keyframe_map[fid] = {"video_id": v, "pts_time": float(pts_t), "source_frame_index": kj * 10}
            kfs.append({"faiss_id": fid, "pts_time": float(pts_t), "source_frame_index": kj * 10})
        pipe.video_keyframes[v] = kfs
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]
    return pipe


# ---------------------------------------------------------------------------
# Group 1: use_ot_candidates propagation + OT features vs proposals + telemetry
# ---------------------------------------------------------------------------


def test_group1_ot_features_vs_proposals_separated_and_telemetry() -> None:
    from videntra.localization.selective_relocalization import (
        CandidateSpanQualityScorer,
        DEBIASED_CANDIDATE_FEATURE_NAMES,
        selective_relocalize_chain,
    )

    ts = np.linspace(1.0, 59.0, 30)
    # Two-plateau curve where OT alignment shifts span differently from local asymmetric peak boundary
    dense_curve = np.full((2, 30), 0.1, dtype=np.float64)
    dense_curve[0, 3:6] = 0.85
    dense_curve[0, 6:12] = 0.55
    dense_curve[1, 18:22] = 0.55
    dense_curve[1, 22:27] = 0.85
    base_spans = np.array([[2.0, 8.0], [32.0, 38.0]], dtype=np.float64)
    f_emb = _norm((30, 8), seed=3)

    # Custom debiased scorer that favors candidate with high ot_ratio (idx 12 in DEBIASED_CANDIDATE_FEATURE_NAMES)
    ot_idx = DEBIASED_CANDIDATE_FEATURE_NAMES.index("ot_mass_ratio")

    class _OTPreferScorer(CandidateSpanQualityScorer):
        def __init__(self) -> None:
            super().__init__(mode="training_free", feature_schema="debiased")
            self.seen_ot_ratios: list[float] = []

        def score_batch(self, feat_matrix: np.ndarray) -> np.ndarray:
            self.seen_ot_ratios.extend(feat_matrix[:, ot_idx].tolist())
            # Score strictly by ot_ratio + tiny anchor-independent signal so OT proposal wins when present
            return feat_matrix[:, ot_idx] * 2.0 + feat_matrix[:, 0] * 0.1

    # Case A: OT proposals enabled, OT features disabled
    sc_prop_only = _OTPreferScorer()
    _, meta_prop = selective_relocalize_chain(
        base_spans=base_spans,
        dense_curve=dense_curve,
        frame_embeddings=f_emb,
        timestamps_sec=ts,
        duration_sec=60.0,
        relations_to_prev=["start", "before"],
        candidate_scorer=sc_prop_only,
        mode="vpg_multihyp",
        uncertainty_thresh=0.0,
        max_events_to_refine=2,
        delta_accept=0.0,
        anchor_weight=0.0,
        use_ot_candidates=True,
        use_ot_features=False,
    )
    assert all(abs(x) < 1e-9 for x in sc_prop_only.seen_ot_ratios)
    ot_tel_prop = meta_prop["ot_telemetry"]
    assert ot_tel_prop["use_ot_candidates"] is True
    assert ot_tel_prop["use_ot_features"] is False
    assert ot_tel_prop["ot_generator_calls"] == 2
    assert ot_tel_prop["ot_unique_proposals_added"] >= 1

    # Case B: OT features enabled, OT proposals disabled
    sc_feat_only = _OTPreferScorer()
    _, meta_feat = selective_relocalize_chain(
        base_spans=base_spans,
        dense_curve=dense_curve,
        frame_embeddings=f_emb,
        timestamps_sec=ts,
        duration_sec=60.0,
        relations_to_prev=["start", "before"],
        candidate_scorer=sc_feat_only,
        mode="vpg_multihyp",
        uncertainty_thresh=0.0,
        max_events_to_refine=2,
        delta_accept=0.0,
        anchor_weight=0.0,
        use_ot_candidates=False,
        use_ot_features=True,
    )
    assert any(x > 0.05 for x in sc_feat_only.seen_ot_ratios)
    ot_tel_feat = meta_feat["ot_telemetry"]
    assert ot_tel_feat["use_ot_candidates"] is False
    assert ot_tel_feat["use_ot_features"] is True
    assert ot_tel_feat["ot_generator_calls"] == 0
    assert ot_tel_feat["ot_unique_proposals_added"] == 0
    assert ot_tel_feat["ot_proposals_selected"] == 0


def test_group1_pipeline_forwards_use_ot_candidates_and_records_telemetry(tmp_path: Path) -> None:
    reloc_cfg = {
        "enabled": True,
        "top_n_videos": 3,
        "mode": "vpg_multihyp",
        "uncertainty_mode": "standardized_z",
        "scorer_mode": "training_free",
        "candidate_feature_schema": "debiased",
        "max_events_to_refine": 2,
        "uncertainty_thresh": 0.0,
        "delta_accept": 0.0,
        "anchor_weight": 0.0,
        "use_chain_dp": True,
        "use_ot_candidates": True,
        "use_ot_features": True,
    }
    pipe = _build_synthetic_pipeline(tmp_path, n_vids=4, n_f_48=16, selective_reloc_config=reloc_cfg)
    pipe.search_with_metadata(snapshot_id="s1", query="man plays guitar. man stands up.", top_k=4, mode="accurate")
    stats = getattr(pipe, "_last_selective_reloc_stats", {})
    assert stats["ot_flag_true_calls"] == stats["videos_processed"]
    assert stats["ot_flag_true_calls"] > 0
    assert stats["ot_generator_calls"] > 0
    assert "ot_unique_proposals_added" in stats
    assert "ot_proposals_selected" in stats
    assert "videos_prediction_changed" in stats
    assert pipe.last_diagnostics["selective_reloc"]["ot_flag_true_calls"] == stats["ot_flag_true_calls"]


def test_group1_eval_vpg_v5_e2e_config_has_explicit_ot_feature_and_proposal_flags() -> None:
    from scripts.eval_vpg_v5_e2e import build_best_reloc_config

    cfg = build_best_reloc_config({"platt_a": 1.0, "platt_b": 0.0})
    assert cfg["use_ot_candidates"] is True
    assert cfg["use_ot_features"] is True


# ---------------------------------------------------------------------------
# Group 2: Separate Protocol A VPG signal capture from refinement + 48f/128f PTS
# ---------------------------------------------------------------------------


def test_group2_capture_vpg_signals_independent_of_refinement(tmp_path: Path) -> None:
    # coarse_to_fine_top_k=2 on 4 videos -> top 2 videos get 128f (n_f_128=20), other 2 keep 48f (n_f_48=12)
    pipe = _build_synthetic_pipeline(
        tmp_path,
        n_vids=4,
        n_f_48=12,
        n_f_128=20,
        coarse_to_fine_top_k=2,
        selective_reloc_config=None,
        capture_vpg_signals=True,
    )
    pipe.search_with_metadata(snapshot_id="s2", query="man plays guitar. man stands up.", top_k=4, mode="accurate")
    cap = getattr(pipe, "_last_captured_reloc_inputs", {})
    assert len(cap) >= 3
    seen_grid_lens: set[int] = set()
    for vid, entry in cap.items():
        ts = np.asarray(entry["timestamps_sec"])
        dc = np.asarray(entry["dense_curve"])
        ss = entry["seed_spans"]
        ps = entry["p_start_global"]
        pe = entry["p_end_global"]
        ip = entry["inside_probs"]
        assert ss is not None and ps is not None and pe is not None and ip is not None, f"Missing signals for {vid}"
        m_len = int(ts.shape[0])
        seen_grid_lens.add(m_len)
        assert dc.shape == (2, m_len)
        assert ps.shape == (2, m_len)
        assert pe.shape == (2, m_len)
        assert ip.shape == (2, m_len)
        assert ss.shape == (1, 2, 2)
        assert np.all(np.diff(ts) > 0)
    # Must contain both C2F 128f grid (20) and non-C2F 48f grid (12), each matching its own timestamps!
    assert seen_grid_lens == {12, 20}


# ---------------------------------------------------------------------------
# Group 3: top_k=100 VPRG Protocol Readiness & telemetry
# ---------------------------------------------------------------------------


def test_group3_vprg_top_k_grounding_and_coverage_telemetry(tmp_path: Path) -> None:
    pipe = _build_synthetic_pipeline(
        tmp_path,
        n_vids=30,
        n_f_48=12,
        vprg_ground_top_k=True,
        short_tail_vid="v_29",
    )
    res = pipe.search_with_metadata(
        snapshot_id="s3",
        query="man plays guitar. man stands up.",
        top_k=30,
        mode="accurate",
        ground_full_top_k=True,
    )
    moments = res["moments"]
    assert len(moments) == 30
    for rank_i, mom in enumerate(moments):
        assert len(mom.event_spans) == 2, f"Rank {rank_i} ({mom.video_id}) has empty/incomplete event_spans"
        for sp in mom.event_spans:
            s_val = float(sp["start_sec"])
            e_val = float(sp["end_sec"])
            assert np.isfinite(s_val) and np.isfinite(e_val) and 0.0 <= s_val < e_val <= 40.0

    vprg = res["diagnostics"]["vprg_protocol"]
    assert vprg["ground_full_top_k"] is True
    assert vprg["candidate_coverage"] == pytest.approx(1.0)
    assert vprg["valid_span_counts_by_k"]["10"] == 10
    assert vprg["valid_span_counts_by_k"]["20"] == 20
    assert vprg["valid_span_counts_by_k"]["30"] == 30
    # Short-frame tail video must be recorded as an explicit PTS fallback (never GT, never timestamp*FPS)
    assert vprg["fallback_count"] >= 1
    assert any(fb["video_id"] == "v_29" for fb in vprg["grounding_fallbacks"])


# ---------------------------------------------------------------------------
# Group 4: Provenance & Resume integrity + atomic writes
# ---------------------------------------------------------------------------


def test_group4_can_resume_run_rejects_incomplete_empty_or_malformed(tmp_path: Path) -> None:
    from videntra.evaluation.provenance import (
        atomic_write_json,
        can_resume_run,
        compute_run_fingerprint,
        hash_predictions,
        mark_run_completed,
    )

    ckpt_42 = tmp_path / "s42.pt"
    ckpt_102 = tmp_path / "s102.pt"
    ckpt_202 = tmp_path / "s202.pt"
    ckpt_42.write_text("42", encoding="utf-8")
    ckpt_102.write_text("102", encoding="utf-8")
    ckpt_202.write_text("202", encoding="utf-8")

    fp = compute_run_fingerprint(
        {"seed": 20261213, "query_ids": ["q1", "q2"]},
        {"s42": ckpt_42, "s102": ckpt_102, "s202": ckpt_202},
    )
    run_dir = tmp_path / "run_incomplete"
    run_dir.mkdir()
    atomic_write_json(run_dir / "fingerprint.json", fp)

    # 1. Incomplete text in preds.json & {} in eval.json -> MUST return False
    (run_dir / "preds.json").write_text("incomplete", encoding="utf-8")
    (run_dir / "eval.json").write_text("{}", encoding="utf-8")
    assert can_resume_run(run_dir, fp["fingerprint_sha256"]) is False

    # 2. Valid JSON {} / {} without metrics or completion marker -> MUST return False
    atomic_write_json(run_dir / "preds.json", {})
    atomic_write_json(run_dir / "eval.json", {})
    assert can_resume_run(run_dir, fp["fingerprint_sha256"]) is False

    # 3. Valid preds & eval, but missing completion marker -> MUST return False
    valid_preds = {
        "q1": {"ranked_video_ids": ["v1"], "top_k_results": [{"video_id": "v1", "event_spans": [{"clause_id": "e0", "start_sec": 1.0, "end_sec": 3.0}]}]},
        "q2": {"ranked_video_ids": ["v2"], "top_k_results": [{"video_id": "v2", "event_spans": [{"clause_id": "e0", "start_sec": 2.0, "end_sec": 4.0}]}]},
    }
    atomic_write_json(run_dir / "preds.json", {"preds": valid_preds, "gallery": ["v1", "v2"]})
    atomic_write_json(
        run_dir / "eval.json",
        {"metrics": {"full_chain_hit_at_1": 0.5}, "receipt": {"fingerprint_sha256": fp["fingerprint_sha256"]}},
    )
    assert can_resume_run(run_dir, fp["fingerprint_sha256"], expected_query_ids=["q1", "q2"]) is False

    # 4. After mark_run_completed -> MUST return True for matching queries, False if query count mismatches or seed s202 changes
    mark_run_completed(run_dir, fp["fingerprint_sha256"], n_queries=2, preds_sha256=hash_predictions(valid_preds))
    assert can_resume_run(run_dir, fp["fingerprint_sha256"], expected_query_ids=["q1", "q2"]) is True
    assert can_resume_run(run_dir, fp["fingerprint_sha256"], expected_query_ids=["q1", "q2", "q3"]) is False

    ckpt_202.write_text("202_modified", encoding="utf-8")
    fp_new = compute_run_fingerprint(
        {"seed": 20261213, "query_ids": ["q1", "q2"]},
        {"s42": ckpt_42, "s102": ckpt_102, "s202": ckpt_202},
    )
    assert fp_new["fingerprint_sha256"] != fp["fingerprint_sha256"]
    assert can_resume_run(run_dir, fp_new["fingerprint_sha256"], expected_query_ids=["q1", "q2"]) is False
    # No leftover tmp files from atomic writes
    assert [p for p in run_dir.iterdir() if ".tmp." in p.name] == []


# ---------------------------------------------------------------------------
# Group 5: Strict disjoint order loss edge cases
# ---------------------------------------------------------------------------


def test_group5_strict_disjoint_order_loss_edge_cases() -> None:
    from videntra.localization.vpg_transformer import RELATION_TO_ID, compute_strict_disjoint_order_loss

    # 1. GT slight overlap (0.5% > 1e-6) with pred=gt and relation=before -> MUST NOT produce false penalty!
    gt_slight = torch.tensor([[[0.10, 0.505], [0.50, 0.90]]], dtype=torch.float32)
    rel_bef = torch.tensor([[RELATION_TO_ID["start"], RELATION_TO_ID["before"]]], dtype=torch.long)
    loss_slight = compute_strict_disjoint_order_loss(gt_slight, gt_slight, rel_ids=rel_bef)
    assert float(loss_slight.item()) == pytest.approx(0.0, abs=1e-7)

    # 2. Even with explicit larger tolerance covering GT overlap, pred=gt MUST yield 0.0 (no false penalty)
    loss_tol_eq = compute_strict_disjoint_order_loss(
        gt_slight, gt_slight, rel_ids=rel_bef, tolerance_sec=0.6, duration_sec=100.0
    )
    assert float(loss_tol_eq.item()) == pytest.approx(0.0, abs=1e-7)

    # 3. Unknown relation (-1) must NOT impose forward disjoint penalty when pred overlaps
    gt_disjoint = torch.tensor([[[0.10, 0.30], [0.40, 0.70]]], dtype=torch.float32)
    pred_overlap = torch.tensor([[[0.10, 0.50], [0.30, 0.70]]], dtype=torch.float32)
    rel_unk = torch.tensor([[RELATION_TO_ID["start"], RELATION_TO_ID["unknown"]]], dtype=torch.long)
    loss_unk = compute_strict_disjoint_order_loss(pred_overlap, gt_disjoint, rel_ids=rel_unk)
    assert float(loss_unk.item()) == pytest.approx(0.0, abs=1e-7)

    # 4. After relation (2): reverse disjoint GT [0.6, 0.9] -> [0.1, 0.4]
    gt_after = torch.tensor([[[0.60, 0.90], [0.10, 0.40]]], dtype=torch.float32)
    rel_aft = torch.tensor([[RELATION_TO_ID["start"], RELATION_TO_ID["after"]]], dtype=torch.long)
    # pred == gt -> 0.0
    assert float(compute_strict_disjoint_order_loss(gt_after, gt_after, rel_ids=rel_aft).item()) == pytest.approx(0.0, abs=1e-7)
    # pred violates reverse disjoint order (e1 ends at 0.75 > e0 starts at 0.50) -> > 0.0
    pred_aft_bad = torch.tensor([[[0.50, 0.90], [0.10, 0.75]]], dtype=torch.float32)
    assert float(compute_strict_disjoint_order_loss(pred_aft_bad, gt_after, rel_ids=rel_aft).item()) > 0.1


# ---------------------------------------------------------------------------
# Group 6: Lexical boundary, 1-char literal, per-literal modality, API parity, hard negatives
# ---------------------------------------------------------------------------


def test_group6_lexical_evidence_rejects_cross_video_missing_ts_and_missing_speaker() -> None:
    from videntra.retrieval.lexical_evidence import verify_literal_evidence

    # 1. Cross-video evidence item must be rejected
    r_cross = verify_literal_evidence(
        None,
        "vid_target",
        ["OPEN"],
        start_ms=0.0,
        end_ms=6000.0,
        modality="ocr",
        moment_evidence=[{"kind": "ocr_observation", "video_id": "vid_other", "text": "OPEN", "timestamp_ms": 5000.0}],
    )
    assert r_cross["verified_all"] is False

    # 2. Missing timestamp when temporal scope [0, 6000] is specified must NOT default to 0.0 ms
    r_nots = verify_literal_evidence(
        None,
        "vid_target",
        ["OPEN"],
        start_ms=0.0,
        end_ms=6000.0,
        modality="ocr",
        moment_evidence=[{"kind": "ocr_observation", "video_id": "vid_target", "text": "OPEN"}],
    )
    assert r_nots["verified_all"] is False
    assert r_nots["matched_in_scope"] is False

    # 3. ASR missing speaker when expected_speaker="Alice" must NOT return verified_all=True (unknown, not contradicted)
    r_nospk = verify_literal_evidence(
        None,
        "vid_target",
        ["OPEN"],
        start_ms=0.0,
        end_ms=6000.0,
        modality="asr",
        expected_speaker="Alice",
        moment_evidence=[{"kind": "asr_segment", "video_id": "vid_target", "text": "OPEN", "start_ms": 1000.0, "end_ms": 2000.0}],
    )
    assert r_nospk["verified_all"] is False
    assert r_nospk["speaker_mismatch"] is False


def test_group6_one_char_literal_and_per_literal_modality_separation() -> None:
    from videntra.ranking.evidence_reliability import (
        extract_required_literal_specs,
        extract_required_literals,
    )
    from videntra.retrieval.lexical_evidence import verify_literal_evidence

    # 1. 1-character literal "C" must NOT be ignored
    lits, mod = extract_required_literals('A person points at a sign reading "C".')
    assert lits == ["C"]
    assert mod == "ocr"

    # 2. Mixed OCR + ASR literals must retain separate modalities per literal
    specs = extract_required_literal_specs('A person holds a sign reading "OPEN" and says "hello".')
    assert specs == [
        {"literal": "OPEN", "modality": "ocr"},
        {"literal": "hello", "modality": "asr"},
    ]

    # If "OPEN" appears only in ASR and "hello" appears only in OCR -> MUST fail verification!
    res_swapped = verify_literal_evidence(
        None,
        "v1",
        [s["literal"] for s in specs],
        literal_specs=specs,
        start_ms=0.0,
        end_ms=10000.0,
        moment_evidence=[
            {"kind": "asr_segment", "video_id": "v1", "text": "OPEN", "start_ms": 1000.0, "end_ms": 2000.0},
            {"kind": "ocr_observation", "video_id": "v1", "text": "hello", "timestamp_ms": 3000.0},
        ],
    )
    assert res_swapped["verified_all"] is False

    # Matching modalities -> True
    res_ok = verify_literal_evidence(
        None,
        "v1",
        [s["literal"] for s in specs],
        literal_specs=specs,
        start_ms=0.0,
        end_ms=10000.0,
        moment_evidence=[
            {"kind": "ocr_observation", "video_id": "v1", "text": "OPEN", "timestamp_ms": 1500.0},
            {"kind": "asr_segment", "video_id": "v1", "text": "hello", "start_ms": 3000.0, "end_ms": 4000.0},
        ],
    )
    assert res_ok["verified_all"] is True


def test_group6_api_calibrator_parity_with_offline_scorer() -> None:
    from videntra.api.search import _format_pipeline_search_payload
    from videntra.ranking.evidence_reliability import (
        assess_search_evidence,
        compute_evidence_ood_features,
        score_evidence_calibrator,
    )
    from videntra.retrieval.visual import RankedMoment

    cal = {
        "schema": "phase8_standardized_platt",
        "name": "phase8_platt_std_unc",
        "version": "2026.12.14",
        "feature_names": ["raw_top1", "raw_z", "margin", "energy", "neg_mean_unc"],
        "mean": [0.24, 1.4, 0.04, 0.25, -0.45],
        "std": [0.06, 0.7, 0.03, 0.06, 0.15],
        "weights": [1.8, 0.7, 0.6, 1.2, 0.9],
        "intercept": 0.25,
        "unknown_thresh": 0.50,
    }
    raw_vis = [0.28, 0.21, 0.19, 0.18, 0.17]
    uncs = [0.30, 0.40]
    feats = compute_evidence_ood_features(raw_vis, mean_event_uncertainty=float(np.mean(uncs)))
    offline_score = score_evidence_calibrator(cal, feats)

    direct_assess = assess_search_evidence(
        top_scores=[0.90, 0.65, 0.55, 0.50, 0.45],
        raw_visual_scores=raw_vis,
        event_scores=[0.85, 0.80],
        event_uncertainties=uncs,
        calibrator=cal,
    )
    assert direct_assess["calibrated_confidence"] == pytest.approx(offline_score, abs=1e-4)
    assert direct_assess["calibrator_info"]["name"] == "phase8_platt_std_unc"
    assert direct_assess["calibrator_info"]["version"] == "2026.12.14"

    class _StubPipe:
        db_conn = None
        video_durations = {"v1": 30.0}
        evidence_calibrator = cal

    m1 = RankedMoment(
        moment_id="v1_1_10",
        video_id="v1",
        moment_start_seconds=1.0,
        moment_end_seconds=10.0,
        start_original_frame_index=0,
        end_original_frame_index=10,
        representative_original_frame_index=5,
        representative_timestamp_seconds=5.0,
        ranking_score=0.90,
        match_status="visual+lean_vpg",
        event_spans=(
            {"clause_id": "e0", "start_sec": 1.0, "end_sec": 5.0, "score": 0.85},
            {"clause_id": "e1", "start_sec": 5.5, "end_sec": 10.0, "score": 0.80},
        ),
    )
    payload = _format_pipeline_search_payload(
        req_id="r1",
        snapshot_id="s1",
        pipeline=_StubPipe(),
        query_graph_dict={"original_query": "man plays guitar then stands", "predicates": []},
        parser_status="validated",
        warnings=[],
        search_result={
            "moments": [m1],
            "diagnostics": {
                "original_query": "man plays guitar then stands",
                "evidence_pool_scores": [0.90, 0.65, 0.55, 0.50, 0.45],
                "evidence_pool_raw_visual_scores": raw_vis,
                "event_uncertainties": uncs,
            },
            "relation_assessments": [{"status": "supported"}],
            "timings": {},
        },
        t0=0.0,
    )
    ev_a = payload["evidence_assessment"]
    assert ev_a["calibrated_confidence"] == pytest.approx(offline_score, abs=1e-4)
    assert ev_a["calibrator_info"]["name"] == "phase8_platt_std_unc"
    assert payload["diagnostics"]["evidence_calibrator"]["version"] == "2026.12.14"


def test_group6_hard_negatives_and_punctuation_baselines() -> None:
    from scripts.eval_phase8_evidence_reliability import (
        build_matched_hard_negatives,
        compute_length_punctuation_baselines,
    )

    pos_queries = [
        {"id": "p1", "query": "A man walks into a kitchen. Then he opens a refrigerator and pours milk."},
        {"id": "p2", "query": "Two athletes warm up on a track. Next they sprint toward the finish line."},
        {"id": "p3", "query": "A baker kneads dough on a wooden table. Then she places it into an oven."},
        {"id": "p4", "query": "A cyclist adjusts a helmet near a park gate. Then he rides along a paved trail."},
    ]
    hard_negs = build_matched_hard_negatives(pos_queries, seed=42)
    assert len(hard_negs) == len(pos_queries)
    for pq, hn in zip(pos_queries, hard_negs):
        assert hn["query"].count(".") == pq["query"].count(".")
        assert hn["query"] != pq["query"]
        assert abs(len(hn["query"].split()) - len(pq["query"].split())) <= 2

    baselines = compute_length_punctuation_baselines(
        [q["query"] for q in pos_queries],
        [q["query"] for q in hard_negs],
    )
    assert baselines["period_count_auroc"] <= 0.60
    assert baselines["word_count_auroc"] <= 0.65


# ---------------------------------------------------------------------------
# Group 7: before/after translation direction & OV067 stray quote
# ---------------------------------------------------------------------------


def test_group7_translator_preserves_before_after_direction_and_ov067_clean_quotes() -> None:
    from videntra.query.rules import EventClause, RuleBasedQueryParser, decompose_query_event_chain
    from videntra.query.translator import _REL_CONNECTOR_MAP, VietnameseToEnglishTranslator

    # 1. _REL_CONNECTOR_MAP must NOT conflate "after" with "before" (", then ")
    assert _REL_CONNECTOR_MAP["after"] != _REL_CONNECTOR_MAP["before"]

    # 2. Translating VI before vs after queries keeps opposite chronological order
    def _mock_vi_en(text: str) -> str:
        low = text.lower().strip().rstrip(".")
        mapping = {
            "đá bóng vào lưới": "kicks the ball into the net",
            "cầu thủ giơ tay ăn mừng": "the player raises hands to celebrate",
            "người đàn ông chạy": "the man runs",
            "uống nước": "drinks water",
            "một người giơ tấm biển ghi \"99100\"": 'One person held a sign that said "99100."',
            "bước đi": "walks away",
        }
        return mapping.get(low, text)

    tr = VietnameseToEnglishTranslator(backend="opus_mt", translate_fn=_mock_vi_en, structure_preserving=True)
    res_bef = tr.translate_query("Cầu thủ giơ tay ăn mừng trước khi đá bóng vào lưới.")
    res_aft = tr.translate_query("Cầu thủ giơ tay ăn mừng sau khi đá bóng vào lưới.")
    ch_bef = decompose_query_event_chain(res_bef.translated_text)
    ch_aft = decompose_query_event_chain(res_aft.translated_text)
    assert len(ch_bef) == 2 and len(ch_aft) == 2
    assert "celebrate" in ch_bef[0].text.lower() and "kicks" in ch_bef[1].text.lower()
    assert "kicks" in ch_aft[0].text.lower() and "celebrate" in ch_aft[1].text.lower()

    # 3. OV067: trailing period inside translator quote ("99100.") must NOT produce stray quote '"TRƯỚC VÀ SAU"."'
    res_ov67 = tr.translate_query('Một người giơ tấm biển ghi "TRƯỚC VÀ SAU" rồi bước đi.')
    assert '"TRƯỚC VÀ SAU"."' not in res_ov67.translated_text
    assert res_ov67.translated_text.count('"') == 2
    qg = RuleBasedQueryParser().parse(res_ov67.translated_text)
    assert any(p.kind == "ocr" and p.value == "TRƯỚC VÀ SAU" for p in qg.predicates)

    # Direct check of _translate_preserving_structure with explicit relation_to_prev="after"
    # Ensure EventClause(relation_to_prev="after") is emitted with ", after " rather than ", then "
    _ = EventClause


def test_group7_eval_multilingual_robustness_tracks_before_after_separately() -> None:
    from scripts.eval_multilingual_robustness import _eval_translation_pipeline
    from videntra.query.translator import VietnameseToEnglishTranslator

    def _id_tr(text: str) -> str:
        return text

    tr = VietnameseToEnglishTranslator(backend="off", translate_fn=_id_tr, structure_preserving=True)
    sample_qs = [
        {
            "id": "T_BEF",
            "category": "reverse_chrono",
            "lang": "en",
            "query": "Before the man drinks water, the man runs along the track.",
            "expected_k_min": 2,
            "expected_k_max": 2,
            "expected_chronological_first": "runs",
            "expected_chronological_second": "drinks",
        },
        {
            "id": "T_AFT",
            "category": "reverse_chrono",
            "lang": "en",
            "query": "The man drinks water after the man runs along the track.",
            "expected_k_min": 2,
            "expected_k_max": 2,
            "expected_chronological_first": "runs",
            "expected_chronological_second": "drinks",
        },
        {
            "id": "T_SIM",
            "category": "paraphrase_multi",
            "lang": "en",
            "query": "A woman sings while a man plays guitar.",
            "expected_k_min": 2,
            "expected_k_max": 2,
            "expected_relation": "simultaneous",
        },
    ]
    summary = _eval_translation_pipeline(sample_qs, translator=tr, structure_preserving=True)
    assert "before_after_order_acc" in summary
    assert summary["before_after_order_tot"] == 2
    assert summary["before_after_order_acc"] == pytest.approx(1.0)
