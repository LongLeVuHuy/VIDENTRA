"""TDD test suite for Track 2 TVR Round 2 (R2-H2, R2-H1, R2-H3) — strictly CPU-only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from videntra.evaluation.tvr_vcmr_evaluator import evaluate_tvr_vcmr
from videntra.runtime.checkpointing import (
    atomic_torch_save,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
    restore_rng_state,
)


# ---------------------------------------------------------------------------
# 1. R2-H2: Subtitle BM25 + Probabilistic Ranking & Zero-Starvation NMS
# ---------------------------------------------------------------------------


def test_bm25_speaker_dialogue_deterministic_and_zero_leakage(tmp_path: Path) -> None:
    from videntra.benchmarks.tvr.bm25_subtitle import SubtitleBM25Index

    sub_path = tmp_path / "subs.jsonl"
    rows = [
        {
            "vid_name": "friends_s01e01_clip_01",
            "sub": [
                {"text": " Rachel : Where is my wedding dress?", "start": 0.5, "end": 2.5},
                {"text": " Monica : Check the closet in the hallway.", "start": 2.6, "end": 5.0},
            ],
        },
        {
            "vid_name": "house_s02e05_clip_02",
            "sub": [
                {"text": " House : His white blood cell count is dropping fast.", "start": 1.0, "end": 4.0},
                {"text": " Chase : Should we start antibiotics?", "start": 4.2, "end": 6.0},
            ],
        },
        {
            "vid_name": "leaked_outside_gallery_clip_99",
            "sub": [
                {"text": " Rachel : wedding dress closet hallway antibiotics", "start": 0.0, "end": 2.0},
            ],
        },
    ]
    sub_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    gallery_a = ["friends_s01e01_clip_01", "house_s02e05_clip_02"]
    gallery_b = ["house_s02e05_clip_02", "friends_s01e01_clip_01"]

    idx_a = SubtitleBM25Index.from_jsonl(sub_path, gallery_a)
    idx_b = SubtitleBM25Index.from_jsonl(sub_path, gallery_b)

    assert idx_a.video_ids == gallery_a
    assert "leaked_outside_gallery_clip_99" not in idx_a.video_ids

    queries = [
        "Rachel asks about her wedding dress",
        "Chase talks about starting antibiotics with House",
    ]
    sc_a = idx_a.score_queries(queries)
    sc_b = idx_b.score_queries(queries)

    assert sc_a.shape == (2, 2)
    # Permuting gallery order must not change any (query, vid_name) score
    assert np.allclose(sc_a[:, 0], sc_b[:, 1], atol=1e-6)
    assert np.allclose(sc_a[:, 1], sc_b[:, 0], atol=1e-6)

    # Correct video ranks top-1 for both queries
    assert idx_a.video_ids[int(np.argmax(sc_a[0]))] == "friends_s01e01_clip_01"
    assert idx_a.video_ids[int(np.argmax(sc_a[1]))] == "house_s02e05_clip_02"


def test_rrf_fuse_vr_and_bm25_and_query_adaptive_fusion() -> None:
    from videntra.benchmarks.tvr.bm25_subtitle import (
        query_adaptive_vr_bm25_fusion,
        rank_calibrated_hero_own_fusion,
        rrf_fuse_vr_and_bm25,
    )

    neural_top = {
        "101": [["v1", 5.0], ["v2", 4.0], ["v3", 3.0]],
        "102": [["v2", 5.0], ["v3", 4.0], ["v1", 3.0]],
    }
    bm25_top = {
        "101": [["v3", 12.0], ["v4", 9.0], ["v1", 7.0], ["v_zero", 0.0]],
        "102": [["v1", 15.0], ["v2", 8.0]],
    }
    fused = rrf_fuse_vr_and_bm25(neural_top, bm25_top, k_rrf=20, w_bm25=0.8, top_k=10)
    assert set(fused.keys()) == {"101", "102"}
    vids_101 = [v for v, _ in fused["101"]]
    assert "v4" in vids_101
    assert "v_zero" not in vids_101
    assert fused["101"] == sorted(fused["101"], key=lambda x: (-x[1], x[0]))

    # Query-adaptive fusion must amplify BM25 weight when p_t + p_vt is high
    sim_n = np.array([[1.0, 0.9], [1.0, 0.9]], dtype=np.float32)
    sim_b = np.array([[0.0, 2.0], [0.0, 2.0]], dtype=np.float32)
    p_type = np.array([[0.95, 0.03, 0.02], [0.02, 0.90, 0.08]], dtype=np.float32)
    out = query_adaptive_vr_bm25_fusion(sim_n, sim_b, p_type=p_type, lam0=0.1, lam_t=0.6, lam_vt=0.4)
    # Row 1 (t-dominant) should boost col 1 substantially more than row 0 (v-dominant)
    assert (out[1, 1] - out[1, 0]) > (out[0, 1] - out[0, 0])

    # Parameter-free HERO + Own-VR rank fusion keeps Own-VR-only videos outside HERO top-100
    hero = {"1": [["v_h1", 0.9], ["v_h2", 0.8]]}
    own = {"1": [["v_own_only", 2.5], ["v_h2", 2.0]]}
    merged = rank_calibrated_hero_own_fusion(hero, own, w_hero=0.5, k_r=20, top_k=3)
    merged_vids = [v for v, _ in merged["1"]]
    assert "v_own_only" in merged_vids
    assert "v_h2" in merged_vids


def test_fuse_vr_score_maps_deterministic_and_positive_filter() -> None:
    from videntra.benchmarks.tvr.bm25_subtitle import fuse_vr_score_maps

    m_v2 = {"10": [["v1", 5.0], ["v2", 3.0]]}
    m_v3 = {"10": [["v2", 8.0], ["v3", 6.0]]}
    m_bm = {"10": [["v2", 20.0], ["v_zero", 0.0]]}

    fused = fuse_vr_score_maps(
        [m_v2, m_v3, m_bm],
        [0.7, 1.0, 0.15],
        z_normalize=True,
        filter_positive_mask=[False, False, True],
        top_k=10,
    )
    assert "10" in fused
    vids = [x[0] for x in fused["10"]]
    assert vids[0] == "v2"
    assert "v_zero" not in vids
    assert fused["10"] == sorted(fused["10"], key=lambda x: (-x[1], x[0]))


def test_per_video_nms_before_global_sort_matches_exact_untruncated_nms() -> None:
    from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms

    # Construct 15 videos: video "v00" has 650 slightly overlapping/high-scoring spans,
    # while "v14" has a clean high-scoring span ranked after v00's 600th raw span.
    preds: list[tuple[str, float, float, float]] = []
    for j in range(620):
        # All inside [0, 10] with IoU > 0.7 with each other (except first)
        preds.append(("v00", 0.0 + 0.001 * (j % 5), 10.0, 10.0 - 0.001 * j))
    # Video v14 is ranked below v00's 620 raw spans, so global top-600 pre-NMS starves it!
    preds.append(("v14", 20.0, 26.0, 9.0))

    # Old truncated pre-NMS loses v14
    old_truncated = sorted(preds, key=lambda x: -x[3])[:600]
    assert all(x[0] != "v14" for x in old_truncated)

    # Zero-starvation per-video NMS keeps v14 in top-2!
    kept = zero_starvation_per_video_nms(
        preds,
        iou_thr=0.7,
        per_video_top_m=40,
        per_video_max_keep=15,
        max_after_nms=100,
    )
    assert kept[0][0] == "v00"
    assert kept[1][0] == "v14"

    # Parity check: when per_video_top_m=1000 and per_video_max_keep=100,
    # per-video NMS -> global sort top-100 equals global sort (untruncated) -> per-video NMS -> top-100
    rng = np.random.default_rng(42)
    rand_preds = [
        (f"v{int(rng.integers(0, 8)):02d}", float(st), float(st + rng.uniform(1.0, 8.0)), float(rng.normal()))
        for st in rng.uniform(0.0, 50.0, size=200)
    ]
    a = zero_starvation_per_video_nms(rand_preds, iou_thr=0.7, per_video_top_m=1000, per_video_max_keep=100, max_after_nms=100)
    # Reference exact untruncated global-sort -> per-video NMS
    sorted_ref = sorted(rand_preds, key=lambda x: (-x[3], x[0], x[1], x[2]))
    by_v: dict[str, list[tuple[str, float, float, float]]] = {}
    ref_out: list[tuple[str, float, float, float]] = []
    for v, s, e, sc in sorted_ref:
        prev = by_v.get(v, [])
        if any(
            max(0.0, min(e, pe) - max(s, ps)) / max(1e-12, max(e, pe) - min(s, ps)) > 0.7
            for _, ps, pe, _ in prev
        ):
            continue
        by_v.setdefault(v, []).append((v, s, e, sc))
        ref_out.append((v, s, e, sc))
        if len(ref_out) >= 100:
            break
    assert a == ref_out


def test_log_softmax_vr_score_bounded_and_shift_invariant() -> None:
    from videntra.benchmarks.tvr.postprocess_vcmr import compute_calibrated_span_scores

    log_p_sn = np.array([[-1.0, -2.0], [-1.5, -0.5]], dtype=np.float64)
    log_iou = np.array([[-0.2, -0.4], [-0.3, -0.1]], dtype=np.float64)
    vr_scores = np.array([4.0, 2.0], dtype=np.float64)
    vm_scores = np.array([1.0, -1.0], dtype=np.float64)

    s1 = compute_calibrated_span_scores(
        log_p_sn, log_iou, vr_scores, vm_scores, alpha_vr=1.2, gamma_vm=0.4, beta_iou=0.5, tau_vr=1.0, tau_vm=1.0
    )
    s2 = compute_calibrated_span_scores(
        log_p_sn, log_iou, vr_scores + 100.0, vm_scores - 50.0, alpha_vr=1.2, gamma_vm=0.4, beta_iou=0.5, tau_vr=1.0, tau_vm=1.0
    )
    assert np.allclose(s1, s2, atol=1e-7)


def test_no_forced_diverse_video_allows_multiple_moments() -> None:
    from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms

    preds = [
        ("v_best", 2.0, 6.0, 9.5),
        ("v_best", 30.0, 35.0, 9.2),
        ("v_other", 10.0, 15.0, 5.0),
    ]
    kept = zero_starvation_per_video_nms(preds, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100)
    assert [(x[0], x[1], x[2]) for x in kept[:2]] == [("v_best", 2.0, 6.0), ("v_best", 30.0, 35.0)]


def test_postprocess_parity_with_tvr_eval() -> None:
    from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms

    gt = [
        {"desc_id": 1, "desc": "q1", "type": "v", "vid_name": "v0", "ts": [1.5, 4.5]},
        {"desc_id": 2, "desc": "q2", "type": "t", "vid_name": "v1", "ts": [10.0, 14.0]},
    ]
    p1 = zero_starvation_per_video_nms([("v0", 1.5, 4.5, 5.0), ("v1", 0.0, 2.0, 1.0)])
    p2 = zero_starvation_per_video_nms([("v0", 0.0, 2.0, 3.0), ("v1", 10.0, 14.0, 2.0)])
    res = evaluate_tvr_vcmr(gt, {1: p1, 2: p2}, use_upstream_if_available=True)
    assert res["metrics"]["0.7-r1"] == pytest.approx(50.0)
    assert res["metrics"]["0.7-r5"] == pytest.approx(100.0)


def test_hero_dev_lmdb_leakage_guard(tmp_path: Path) -> None:
    from videntra.benchmarks.tvr.postprocess_vcmr import validate_vr_shortlist_path

    leaked = tmp_path / "train_select100_top2000" / "data.mdb"
    with pytest.raises(ValueError, match="leakage|train_select100_top2000"):
        validate_vr_shortlist_path(leaked)

    val_path = tmp_path / "tvr_val_release.jsonl"
    with pytest.raises(ValueError, match="locked|tvr_val"):
        validate_vr_shortlist_path(val_path)

    clean = tmp_path / "tvr_dev_vr_v2_bm25_rrf_top100.json"
    validate_vr_shortlist_path(clean)


# ---------------------------------------------------------------------------
# 2. R2-H1: VIDENTRA-VR-TVR v3 (Cross-Modal V<->S, Multi-Scale, FrameCL)
# ---------------------------------------------------------------------------


def test_sub_mask_excludes_zero_vectors_and_no_nan_without_subs() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3, compute_nonzero_sub_mask

    s_feat = torch.zeros((2, 6, 768), dtype=torch.float32)
    s_feat[0, :3] = 0.25  # clips 3..5 are zero-padded
    # sample 1 has all zero subtitles
    raw_mask = torch.ones((2, 6), dtype=torch.bool)
    s_mask = compute_nonzero_sub_mask(s_feat, raw_mask)
    assert torch.equal(s_mask[0], torch.tensor([True, True, True, False, False, False]))
    assert not bool(s_mask[1].any())

    model = VIDENTRAVRStage1V3(d_model=64, nhead=4, dropout=0.0)
    v_feat = torch.randn((2, 6, 4352), dtype=torch.float32)
    v_mask = torch.ones((2, 6), dtype=torch.bool)
    v_enc = model.encode_video(v_feat, v_mask, s_feat, raw_mask)
    assert bool(v_enc["has_s"][0]) is True
    assert bool(v_enc["has_s"][1]) is False
    assert torch.isfinite(v_enc["v_clips"]).all()
    assert torch.isfinite(v_enc["s_clips"]).all()


def test_vr_v3_shapes_multiscale_maxsim_and_router() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3

    model = VIDENTRAVRStage1V3(d_model=64, nhead=4, clip_scales=(1, 3, 5, 9), dropout=0.0)
    bs, l_q, t_v = 4, 8, 12
    q_feat = torch.randn((bs, l_q, 768))
    q_mask = torch.ones((bs, l_q), dtype=torch.bool)
    v_feat = torch.randn((bs, t_v, 4352))
    v_mask = torch.ones((bs, t_v), dtype=torch.bool)
    s_feat = torch.randn((bs, t_v, 768))
    s_mask = torch.ones((bs, t_v), dtype=torch.bool)

    q_enc = model.encode_query(q_feat, q_mask)
    v_enc = model.encode_video(v_feat, v_mask, s_feat, s_mask)
    assert q_enc["q_v"].shape == (bs, 64)
    assert q_enc["q_s"].shape == (bs, 64)
    assert q_enc["type_logits"].shape == (bs, 3)
    assert q_enc["gate"].shape == (bs, 2)
    assert bool(((q_enc["gate"] > 0.0) & (q_enc["gate"] < 1.0)).all())

    # Multi-scale length with stride=max(1, k//2): 12 + 10 + 4 + 1 = 27
    assert v_enc["v_clips"].shape == (bs, 27, 64)
    assert v_enc["s_clips"].shape == (bs, 27, 64)

    s_joint, s_v, s_s = model.score_pair_matrix(q_enc, v_enc)
    assert s_joint.shape == (bs, bs)
    assert s_v.shape == (bs, bs)
    assert s_s.shape == (bs, bs)
    assert torch.isfinite(s_joint).all()

    # Short video T=2 (< max scale 9) must still run cleanly
    v_enc_short = model.encode_video(v_feat[:, :2], v_mask[:, :2], s_feat[:, :2], s_mask[:, :2])
    assert v_enc_short["v_clips"].shape == (bs, 2, 64)
    sj_s, _, _ = model.score_pair_matrix(q_enc, v_enc_short)
    assert torch.isfinite(sj_s).all()


def test_vr_v3_logmeanexp_length_invariant() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3

    model = VIDENTRAVRStage1V3(d_model=16, nhead=4, clip_scales=(1,), tau_pool=0.1, dropout=0.0)
    q = torch.zeros((1, 16), dtype=torch.float32)
    q[0, 0] = 1.0
    # Construct unit vectors having exact cosine c = 0.42 with q
    c = 0.42
    rem = math.sqrt(1.0 - c * c)
    c10 = torch.zeros((1, 10, 16), dtype=torch.float32)
    c10[:, :, 0] = c
    c10[:, :, 1] = rem
    c100 = torch.zeros((1, 100, 16), dtype=torch.float32)
    c100[:, :, 0] = c
    c100[:, :, 1] = rem

    s10 = model._max_lse_chunk(q, c10, torch.ones((1, 10), dtype=torch.bool))
    s100 = model._max_lse_chunk(q, c100, torch.ones((1, 100), dtype=torch.bool))
    assert float(s10.item()) == pytest.approx(c, abs=1e-5)
    assert float(s100.item()) == pytest.approx(c, abs=1e-5)


def test_vr_v3_framecl_visual_ignores_t_only_queries() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3, compute_vr_v3_loss

    torch.manual_seed(11)
    model = VIDENTRAVRStage1V3(d_model=64, nhead=4, dropout=0.0)
    bs, l_q, t_v = 4, 6, 10
    q_feat = torch.randn((bs, l_q, 768), requires_grad=True)
    q_mask = torch.ones((bs, l_q), dtype=torch.bool)
    v_feat = torch.randn((bs, t_v, 4352), requires_grad=True)
    v_mask = torch.ones((bs, t_v), dtype=torch.bool)
    s_feat = torch.randn((bs, t_v, 768))
    s_mask = torch.ones((bs, t_v), dtype=torch.bool)
    # Row 0, 1 are "v"; Row 2 is "t"-only; Row 3 is "vt"
    q_type = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    i_s = torch.tensor([1, 2, 0, 3], dtype=torch.long)
    i_e = torch.tensor([3, 4, 2, 6], dtype=torch.long)

    batch_a = {
        "q_feat": q_feat, "q_mask": q_mask,
        "v_feat": v_feat, "v_mask": v_mask,
        "s_feat": s_feat, "s_mask": s_mask,
        "q_type": q_type, "i_s": i_s, "i_e": i_e,
    }
    _, _, parts_a = compute_vr_v3_loss(model, batch_a, return_tensors=True)
    grad_v = torch.autograd.grad(parts_a["l_frame_vis"], v_feat, retain_graph=True, allow_unused=True)[0]
    if grad_v is not None:
        assert torch.allclose(grad_v[2], torch.zeros_like(grad_v[2]), atol=1e-7)

    v_mod = v_feat.detach().clone()
    v_mod[2] += 10.0
    _, _, parts_b = compute_vr_v3_loss(model, dict(batch_a, v_feat=v_mod), return_tensors=True)
    assert float(parts_a["l_frame_vis"].item()) == pytest.approx(float(parts_b["l_frame_vis"].item()), abs=1e-6)


def test_vr_v3_cpu_backed_chunked_scoring_parity() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3

    torch.manual_seed(5)
    model = VIDENTRAVRStage1V3(d_model=64, nhead=4, dropout=0.0)
    model.eval()
    qf = torch.randn((3, 6, 768))
    qm = torch.ones((3, 6), dtype=torch.bool)
    vf = torch.randn((5, 10, 4352))
    vm = torch.ones((5, 10), dtype=torch.bool)
    sf = torch.randn((5, 10, 768))
    sm = torch.ones((5, 10), dtype=torch.bool)

    with torch.no_grad():
        q_enc = model.encode_query(qf, qm)
        v_enc = model.encode_video(vf, vm, sf, sm)
        sj_full, sv_full, ss_full = model.score_pair_matrix(q_enc, v_enc, video_chunk=None)
        v_enc_cpu = {k: v.cpu() for k, v in v_enc.items()}
        sj_chunk, sv_chunk, ss_chunk = model.score_pair_matrix(q_enc, v_enc_cpu, video_chunk=2)
    assert torch.allclose(sj_full, sj_chunk, atol=1e-6)
    assert torch.allclose(sv_full, sv_chunk, atol=1e-6)
    assert torch.allclose(ss_full, ss_chunk, atol=1e-6)


def test_type_masked_unimodal_loss_ignores_v_in_sub() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3, compute_vr_v3_loss

    torch.manual_seed(7)
    model = VIDENTRAVRStage1V3(d_model=64, nhead=4, dropout=0.0)
    bs, l_q, t_v = 4, 6, 10
    q_feat = torch.randn((bs, l_q, 768))
    q_mask = torch.ones((bs, l_q), dtype=torch.bool)
    v_feat = torch.randn((bs, t_v, 4352), requires_grad=True)
    v_mask = torch.ones((bs, t_v), dtype=torch.bool)
    s_feat = torch.randn((bs, t_v, 768), requires_grad=True)
    s_mask = torch.ones((bs, t_v), dtype=torch.bool)
    # 0, 1 are "v"; 2 is "t"; 3 is "vt"
    q_type = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    i_s = torch.tensor([1, 2, 0, 3], dtype=torch.long)
    i_e = torch.tensor([3, 4, 2, 6], dtype=torch.long)

    batch_a = {
        "q_feat": q_feat, "q_mask": q_mask,
        "v_feat": v_feat, "v_mask": v_mask,
        "s_feat": s_feat, "s_mask": s_mask,
        "q_type": q_type, "i_s": i_s, "i_e": i_e,
    }
    _, info_a, parts_a = compute_vr_v3_loss(model, batch_a, return_tensors=True)
    # Gradient of l_sub w.r.t. s_feat on type=="v" rows (0, 1) MUST be identically 0
    grad_s_from_lsub = torch.autograd.grad(parts_a["l_sub"], s_feat, retain_graph=True, allow_unused=True)[0]
    if grad_s_from_lsub is not None:
        assert torch.allclose(grad_s_from_lsub[:2], torch.zeros_like(grad_s_from_lsub[:2]), atol=1e-7)

    # Perturbing s_feat on type=="v" rows must not change l_sub value
    s_feat_mod = s_feat.detach().clone()
    s_feat_mod[:2] += 10.0
    batch_b = dict(batch_a, s_feat=s_feat_mod)
    _, info_b, _ = compute_vr_v3_loss(model, batch_b, return_tensors=True)
    assert info_a["l_sub"] == pytest.approx(info_b["l_sub"], abs=1e-6)


def test_framecl_positive_clip_mask_bounds_and_short_video() -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import compute_framecl_loss

    torch.manual_seed(3)
    bs, t_v, d = 3, 5, 32
    q = torch.nn.functional.normalize(torch.randn((bs, d)), dim=-1)
    h = torch.nn.functional.normalize(torch.randn((bs, t_v, d)), dim=-1)
    v_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, False, False, False, False],  # 1-clip video -> no intra-video negatives!
            [True, True, True, False, False],     # span covers entire valid video [0..2]
        ],
        dtype=torch.bool,
    )
    i_s = torch.tensor([1, 0, 0], dtype=torch.long)
    i_e = torch.tensor([2, 0, 2], dtype=torch.long)
    loss = compute_framecl_loss(q, h, v_mask, i_s, i_e, tau=0.07)
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0


def test_vr_v3_synthetic_forward_backward_and_atomic_checkpoint_resume(tmp_path: Path) -> None:
    from videntra.benchmarks.tvr.model_vr_v3 import VIDENTRAVRStage1V3, compute_vr_v3_loss

    model = VIDENTRAVRStage1V3(d_model=64, nhead=4, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    batch = {
        "q_feat": torch.randn((4, 6, 768)),
        "q_mask": torch.ones((4, 6), dtype=torch.bool),
        "v_feat": torch.randn((4, 10, 4352)),
        "v_mask": torch.ones((4, 10), dtype=torch.bool),
        "s_feat": torch.randn((4, 10, 768)),
        "s_mask": torch.ones((4, 10), dtype=torch.bool),
        "q_type": torch.tensor([0, 1, 2, 0], dtype=torch.long),
        "i_s": torch.tensor([0, 2, 4, 1], dtype=torch.long),
        "i_e": torch.tensor([2, 5, 6, 3], dtype=torch.long),
    }
    loss, info = compute_vr_v3_loss(model, batch)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    opt.step()
    sched.step()

    ckpt_path = tmp_path / "latest_vr_v3.pt"
    payload = build_checkpoint_payload(
        epoch=1,
        model_state_dict=model.state_dict(),
        opt_state_dict=opt.state_dict(),
        sched_state_dict=sched.state_dict(),
        best_score=float(info["loss"]),
        best_ep=1,
        global_step=1,
        args={"d_model": 64},
        rng_state=capture_rng_state(),
    )
    atomic_torch_save(payload, ckpt_path)
    loaded = load_resume_checkpoint(ckpt_path, map_location="cpu")
    assert loaded is not None and loaded["epoch"] == 1
    assert restore_rng_state(loaded["rng_state"]) is True

    with pytest.raises(FileNotFoundError):
        load_resume_checkpoint(tmp_path / "nonexistent.pt")


# ---------------------------------------------------------------------------
# 3. R2-H3: VIDENTRA-VCMR-TVR v3 (Stage-2 v3)
# ---------------------------------------------------------------------------


def test_modality_loss_masking_strict_and() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v3 import compute_modality_loss_masks

    # type="v" with gt_sub_any=True MUST give use_sub_loss=False (AND, not OR!)
    assert compute_modality_loss_masks("v", True) == (True, False)
    assert compute_modality_loss_masks("v", False) == (True, False)
    assert compute_modality_loss_masks("t", True) == (False, True)
    assert compute_modality_loss_masks("t", False) == (False, False)
    assert compute_modality_loss_masks("vt", True) == (True, True)
    assert compute_modality_loss_masks("vt", False) == (True, False)


def test_sigmoid_moe_gate_non_exclusive() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v3 import VIDENTRAVCMRStage2V3

    model = VIDENTRAVCMRStage2V3(d_model=64, nhead=4, max_ctx_len=16, max_pred_l=8, span_h=32, span_chunk=4)
    # Force final linear layer bias of q_moe_gate to +2.0 so sigmoid([2, 2]) > 0.85 for BOTH modalities
    with torch.no_grad():
        last_linear = model.q_moe_gate[-1]
        assert isinstance(last_linear, torch.nn.Linear)
        last_linear.weight.zero_()
        last_linear.bias.fill_(2.0)

    qf = torch.randn((2, 5, 768))
    qm = torch.ones((2, 5), dtype=torch.bool)
    _, gate, type_logits = model.encode_query(qf, qm)
    assert gate.shape == (2, 2)
    assert type_logits.shape == (2, 3)
    assert bool((gate > 0.85).all())
    assert float(gate[0].sum().item()) > 1.7


def test_separate_start_end_bigru_and_chunked_span_head() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v3 import VIDENTRAVCMRStage2V3

    m1 = VIDENTRAVCMRStage2V3(d_model=64, nhead=4, max_ctx_len=16, max_pred_l=8, span_h=32, span_chunk=2, dropout=0.0)
    m1.eval()
    assert m1.shared_head.st_gru is not m1.shared_head.ed_gru
    assert m1.shared_head.st_gru.num_layers == 2
    assert m1.shared_head.ed_gru.num_layers == 2
    assert m1.shared_head.st_gru.bidirectional is True

    qf = torch.randn((2, 5, 768))
    qm = torch.ones((2, 5), dtype=torch.bool)
    vf = torch.randn((2, 3, 12, 4352))
    vm = torch.ones((2, 3, 12), dtype=torch.bool)
    sf = torch.randn((2, 3, 12, 768))
    sm = torch.ones((2, 3, 12), dtype=torch.bool)

    with torch.no_grad():
        out_c2 = m1(qf, qm, vf, vm, sf, sm, eval_only=True)
        m1.shared_head.span_chunk = 32
        out_c32 = m1(qf, qm, vf, vm, sf, sm, eval_only=True)
    assert torch.allclose(out_c2["fus"]["span_logit"], out_c32["fus"]["span_logit"], atol=1e-5)
    assert torch.allclose(out_c2["fus"]["iou_logit"], out_c32["fus"]["iou_logit"], atol=1e-5)


def test_neighborhood_offset_gradients_reach_adjacent_clips_and_short_giou_weight() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v3 import compute_neighborhood_offset_loss

    bs, t_len = 2, 12
    dst = torch.zeros((bs, t_len), dtype=torch.float32, requires_grad=True)
    ded = torch.zeros((bs, t_len), dtype=torch.float32, requires_grad=True)
    i_s = torch.tensor([3, 5], dtype=torch.long)
    i_e = torch.tensor([4, 9], dtype=torch.long)
    st = torch.tensor([4.8, 7.6], dtype=torch.float32)  # duration 2.4s (<4.5s) vs 7.2s (>=4.5s)
    ed = torch.tensor([7.2, 14.8], dtype=torch.float32)
    dur = torch.tensor([18.0, 18.0], dtype=torch.float32)
    v_mask_pos = torch.ones((bs, t_len), dtype=torch.bool)

    loss_off = compute_neighborhood_offset_loss(dst, ded, v_mask_pos, i_s, i_e, st, ed, dur)
    loss_off.backward()
    assert dst.grad is not None and ded.grad is not None

    # Gradients must be non-zero at i_s-1, i_s, i_s+1 and i_e-1, i_e, i_e+1!
    for b in range(bs):
        for off in (-1, 0, 1):
            assert float(dst.grad[b, int(i_s[b]) + off].abs().item()) > 0.0
            assert float(ded.grad[b, int(i_e[b]) + off].abs().item()) > 0.0
        # Outside +-1 neighborhood must have zero gradient
        assert float(dst.grad[b, 0].abs().item()) == 0.0

    # Verify short moment (<4.5s) gets 1.5x GIoU weight vs >=4.5s
    dst_short = torch.zeros((1, 10), requires_grad=True)
    ded_short = torch.zeros((1, 10), requires_grad=True)
    l_short = compute_neighborhood_offset_loss(
        dst_short, ded_short, torch.ones((1, 10), dtype=torch.bool),
        torch.tensor([2]), torch.tensor([3]), torch.tensor([3.2]), torch.tensor([5.6]), torch.tensor([15.0]),
        short_dur_sec=4.5, short_giou_weight=1.5,
    )
    l_base = compute_neighborhood_offset_loss(
        dst_short, ded_short, torch.ones((1, 10), dtype=torch.bool),
        torch.tensor([2]), torch.tensor([3]), torch.tensor([3.2]), torch.tensor([5.6]), torch.tensor([15.0]),
        short_dur_sec=4.5, short_giou_weight=1.0,
    )
    assert float(l_short.item()) > float(l_base.item())


def test_vcmr_v3_synthetic_forward_backward_and_atomic_checkpoint_resume(tmp_path: Path) -> None:
    from videntra.benchmarks.tvr.model_vcmr_v3 import VIDENTRAVCMRStage2V3, compute_vcmr_losses_v3

    model = VIDENTRAVCMRStage2V3(d_model=64, nhead=4, max_ctx_len=16, max_pred_l=8, span_h=32, span_chunk=4, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    bs, m_cand, t_len, l_q = 2, 4, 12, 6
    batch = {
        "q_feat": torch.randn((bs, l_q, 768)),
        "q_mask": torch.ones((bs, l_q), dtype=torch.bool),
        "v_feat": torch.randn((bs, m_cand, t_len, 4352)),
        "v_mask": torch.ones((bs, m_cand, t_len), dtype=torch.bool),
        "s_feat": torch.randn((bs, m_cand, t_len, 768)),
        "s_mask": torch.ones((bs, m_cand, t_len), dtype=torch.bool),
        "i_s": torch.tensor([1, 3], dtype=torch.long),
        "i_e": torch.tensor([2, 6], dtype=torch.long),
        "st": torch.tensor([1.6, 4.7], dtype=torch.float32),
        "ed": torch.tensor([4.1, 10.2], dtype=torch.float32),
        "dur": torch.tensor([18.0, 18.0], dtype=torch.float32),
        "use_vis": torch.tensor([True, False], dtype=torch.bool),
        "use_sub": torch.tensor([False, True], dtype=torch.bool),
        "q_type": torch.tensor([0, 1], dtype=torch.long),
    }

    out = model(
        batch["q_feat"], batch["q_mask"],
        batch["v_feat"], batch["v_mask"],
        batch["s_feat"], batch["s_mask"],
        eval_only=False,
    )
    loss, info = compute_vcmr_losses_v3(model, out, batch)
    assert torch.isfinite(loss)
    assert "type" in info
    opt.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    opt.step()

    ckpt = tmp_path / "latest_vcmr_v3.pt"
    atomic_torch_save(
        build_checkpoint_payload(epoch=1, model_state_dict=model.state_dict(), opt_state_dict=opt.state_dict()),
        ckpt,
    )
    loaded = load_resume_checkpoint(ckpt, map_location="cpu")
    assert loaded is not None and loaded["epoch"] == 1
    with pytest.raises(FileNotFoundError):
        load_resume_checkpoint(tmp_path / "missing_vcmr.pt")
