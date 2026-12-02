import json
from pathlib import Path

import numpy as np
import pytest

from videntra.ranking.cross_modal_adapter import (
    adapt_vectors_with_checkpoint,
    score_cross_modal_adapter_gallery,
    train_cross_modal_adapter,
)
from videntra.ranking.vedje_reranker import (
    TrainQueryBankHubness,
    apply_qb_dis_matrix,
    apply_qb_znorm_matrix,
    compute_spaced_top2_frame_score,
    compute_xpool_score,
    detect_false_negative_mask,
    score_vedje_reranker_batch,
    train_vedje_reranker,
)
from videntra.ranking.vlm_reranker import (
    blend_stage1_and_vlm_predictions,
    debias_vlm_scores,
)


def _norm(shape: tuple[int, ...], seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=shape).astype(np.float32)
    return arr / np.maximum(1e-12, np.linalg.norm(arr, axis=-1, keepdims=True))


def test_qb_dis_and_qb_znorm_reduce_hubness_inductively() -> None:
    rng = np.random.default_rng(42)
    bank = _norm((120, 32), seed=42)
    hub_dir = bank[:20].mean(axis=0)
    hub_dir = hub_dir / np.linalg.norm(hub_dir)

    vids = _norm((5, 32), seed=99)
    # Force video index 0 to be a massive generic hub close to bank direction
    vids[0] = 0.92 * hub_dir + 0.08 * vids[0]
    vids[0] /= np.linalg.norm(vids[0])

    qb = TrainQueryBankHubness(bank, k_hub=10, temperature=0.05)
    priors = qb.compute_video_priors(vids)
    assert "lse_sum_005" in priors and "bank_mean" in priors and "bank_std" in priors
    assert priors["bank_mean"][0] > priors["bank_mean"][2]

    # Query aligns genuinely with video 2, while hub video 0 has inflated raw cosine
    q = 0.85 * vids[2] + 0.15 * hub_dir
    q /= np.linalg.norm(q)
    raw = (q[None, :] @ vids.T).astype(np.float64)
    dis = apply_qb_dis_matrix(raw, priors, tau=0.05)
    zn = apply_qb_znorm_matrix(raw, priors)

    assert int(np.argmax(dis[0])) == 2
    assert int(np.argmax(zn[0])) == 2
    # Must be strictly query-independent across columns: single query vs 2-query batch identical for query 0
    raw2 = np.vstack([raw, (vids[3][None, :] @ vids.T).astype(np.float64)])
    dis2 = apply_qb_dis_matrix(raw2, priors, tau=0.05)
    np.testing.assert_allclose(dis[0], dis2[0], atol=1e-12)


def test_residual_cross_modal_adapter_trains_and_projects_cleanly(tmp_path: Path) -> None:
    n_vid = 40
    dims = {"vp": 16, "pe_bigg": 24, "dfn": 16}
    v_feats = {b: _norm((n_vid, d), seed=10 + i) for i, (b, d) in enumerate(dims.items())}
    # Build 2 noisy domain-shifted captions per video
    pair_vid = np.repeat(np.arange(n_vid), 2)
    shift_vec = {b: _norm((d,), seed=200 + i) for i, (b, d) in enumerate(dims.items())}
    q_feats = {}
    for i, (b, d) in enumerate(dims.items()):
        base = v_feats[b][pair_vid] + 0.35 * shift_vec[b][None, :] + 0.15 * _norm((len(pair_vid), d), seed=300 + i)
        q_feats[b] = (base / np.maximum(1e-12, np.linalg.norm(base, axis=1, keepdims=True))).astype(np.float32)

    vid_groups = [f"sg_{i}" for i in range(n_vid)]
    pair_groups = [vid_groups[int(v)] for v in pair_vid]
    ckpt = tmp_path / "adapter.pt"
    res = train_cross_modal_adapter(
        backbone_dims=dims,
        train_video_feats=v_feats,
        train_query_feats=q_feats,
        pair_video_idx=pair_vid,
        pair_source_groups=pair_groups,
        video_source_groups=vid_groups,
        checkpoint_out=ckpt,
        joint_dim=32,
        hidden_dim=16,
        epochs=6,
        batch_size=16,
        seed=7,
    )
    assert res.epochs_ran == 6
    assert ckpt.is_file()

    sims = score_cross_modal_adapter_gallery(ckpt, video_feats=v_feats, query_feats=q_feats)
    assert sims["joint"].shape == (len(pair_vid), n_vid)
    assert set(sims.keys()) == {"joint", "vp", "pe_bigg", "dfn"}

    proj = adapt_vectors_with_checkpoint(ckpt, video_feats=v_feats, query_feats=q_feats)
    v_norms = np.linalg.norm(proj["videos"]["joint"], axis=1)
    np.testing.assert_allclose(v_norms, np.ones(n_vid), atol=1e-5)


def test_vedje_false_negative_filter_training_and_hubness_invariance(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261122)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pos_v = np.array([0.95, 0.31, 0.0, 0.0], dtype=np.float32)
    fn_v = np.array([0.94, 0.34, 0.0, 0.0], dtype=np.float32)  # visually near-duplicate
    tn_v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    keep = detect_false_negative_mask(
        q,
        [
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.array([[0.1, 0.1, 0.9, 0.0]], dtype=np.float32),
        ],
        pos_v,
        np.stack([pos_v, fn_v, tn_v], axis=0),
        [True, False, False],
        text_sim_thresh=0.80,
        vis_sim_thresh=0.95,
    )
    assert keep.tolist() == [True, False, True]

    # Build synthetic Top-5 examples for VEDJE training
    examples = []
    for i in range(16):
        q_vec = rng.normal(size=16).astype(np.float32)
        q_vec /= np.linalg.norm(q_vec)
        vp_whole = rng.normal(size=(5, 16)).astype(np.float32)
        vp_whole[2] = 0.8 * q_vec + 0.2 * vp_whole[2]
        vp_whole /= np.linalg.norm(vp_whole, axis=1, keepdims=True)
        vp_wins = [rng.normal(size=(2, 16)).astype(np.float32) for _ in range(5)]
        sig_fr = [rng.normal(size=(4, 16)).astype(np.float32) for _ in range(5)]
        sig_fr[2][0] = q_vec.copy()
        scalars = rng.normal(size=(5, 6)).astype(np.float32)
        prior = np.array([0.2, 0.15, 0.12, 0.10, 0.08], dtype=np.float32)
        examples.append({
            "vp_q": q_vec,
            "sig_q": q_vec,
            "vp_whole": vp_whole,
            "vp_wins": vp_wins,
            "sig_frames": sig_fr,
            "scalars": scalars,
            "stage1_prior": prior,
            "target_pos": 2,
            "neg_keep_mask": np.array([True, False, True, True, True], dtype=bool),
        })

    ckpt = tmp_path / "vedje.pt"
    train_res = train_vedje_reranker(examples[:12], examples[12:], checkpoint_out=ckpt, epochs=5, batch_size=4)
    assert train_res.false_negatives_masked == 12
    preds = score_vedje_reranker_batch(ckpt, examples[12:])
    assert len(preds) == 4 and all(p.shape == (5,) and np.isfinite(p).all() for p in preds)

    # X-Pool & spaced top-2 checks
    f_bank = np.stack([q_vec, q_vec, -q_vec], axis=0)
    assert compute_xpool_score(f_bank, q_vec) > 0.8
    assert compute_spaced_top2_frame_score(f_bank, [0.0, 0.4, 2.5], q_vec, min_pts_gap=1.5) < 0.1

    # QB-CSLS query-independence & order invariance check
    train_bank = rng.normal(size=(30, 16)).astype(np.float32)
    gal_vecs = rng.normal(size=(25, 16)).astype(np.float32)
    qb = TrainQueryBankHubness(train_bank, k_hub=10)
    priors = qb.compute_video_priors(gal_vecs)
    s_single = qb.score_query_against_gallery(q_vec, gal_vecs @ q_vec, priors)["csls"]
    s_again = qb.score_query_against_gallery(q_vec, gal_vecs @ q_vec, priors)["csls"]
    assert np.allclose(s_single, s_again, atol=1e-7)


def test_margin_gated_vlm_blending_preserves_confident_queries() -> None:
    base_preds = [
        {"query_id": "q_conf", "gallery": "g", "ranked_video_ids": ["v1", "v2", "v3", "v4"]},
        {"query_id": "q_unc", "gallery": "g", "ranked_video_ids": ["v1", "v2", "v3", "v4"]},
    ]
    top20 = {
        "q_conf": {"v1": 2.5, "v2": 0.4, "v3": 0.1, "v4": -0.2},  # margin = 2.1 >= 1.0
        "q_unc": {"v1": 1.05, "v2": 1.00, "v3": 0.2, "v4": -0.5},  # margin = 0.05 < 1.0
    }
    vlm_scores = {
        "q_conf": {"v1": -2.0, "v2": 3.0, "v3": 0.0},
        "q_unc": {"v1": -1.5, "v2": 3.2, "v3": 0.1},
    }
    out = blend_stage1_and_vlm_predictions(
        base_preds, top20, vlm_scores, margin_gate=1.0, w_vlm=0.8, top_k_rerank=3,
    )
    assert out[0]["ranked_video_ids"] == ["v1", "v2", "v3", "v4"]
    assert out[1]["ranked_video_ids"][0] == "v2"
    assert set(out[1]["ranked_video_ids"]) == {"v1", "v2", "v3", "v4"}


def test_vlm_debiasing_and_margin_raw_fusion() -> None:
    raw_vlm = {
        "q1": {"v1": 2.0, "v2": 1.0, "v3": 0.0},
        "q2": {"v1": 2.0, "v2": 0.5, "v3": 1.5},
    }
    deb = debias_vlm_scores(raw_vlm, alpha=1.0, shrink=0.0)
    # v1 appears high across queries so its debiased margin decreases relative to unbiased candidates
    assert deb["q1"]["v1"] < deb["q1"]["v2"]
    preds = [{"query_id": "q1", "gallery": "g", "ranked_video_ids": ["v1", "v2", "v3"]}]
    top20 = {"q1": {"v1": 1.1, "v2": 1.05, "v3": 0.2}}
    out = blend_stage1_and_vlm_predictions(
        preds, top20, raw_vlm, margin_gate=0.5, w_vlm=0.8, top_k_rerank=3, mode="margin_raw", debias_alpha=1.0, debias_shrink=0.0,
    )
    assert out[0]["ranked_video_ids"][0] == "v2"


def test_ensure_vlm_lm_head_tied_respects_config_flag() -> None:
    import torch
    from types import SimpleNamespace
    from videntra.ranking.vlm_reranker import ensure_vlm_lm_head_tied

    class _DummyVLM(torch.nn.Module):
        def __init__(self, tie_flag: bool) -> None:
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=tie_flag, text_config=None)
            self.embed = torch.nn.Embedding(4, 8)
            self.lm_head = torch.nn.Linear(8, 4, bias=False)
            self.tied_called = False

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

        def tie_weights(self) -> None:
            self.tied_called = True

    untied_7b = _DummyVLM(False)
    orig_head = untied_7b.lm_head.weight.detach().clone()
    ensure_vlm_lm_head_tied(untied_7b)
    assert untied_7b.tied_called is False
    assert untied_7b.lm_head.weight.data_ptr() != untied_7b.embed.weight.data_ptr()
    assert torch.allclose(untied_7b.lm_head.weight, orig_head)

    tied_3b = _DummyVLM(True)
    ensure_vlm_lm_head_tied(tied_3b)
    assert tied_3b.tied_called is True
    assert tied_3b.lm_head.weight.data_ptr() == tied_3b.embed.weight.data_ptr()


def test_qwen25_vl_reranker_offline_cache_and_margin_gate(tmp_path: Path) -> None:
    import gzip
    from videntra.ranking import Qwen25VLReranker, VLMFusionConfig

    cache_file = tmp_path / "vlm_cache.jsonl.gz"
    rows = [
        {"query_id": "q_unc", "candidate_video_ids": ["v1", "v2", "v3"], "vlm_scores": [-0.5, 2.5, 0.0]},
        {"query_id": "q_conf", "candidate_video_ids": ["v1", "v2", "v3"], "vlm_scores": [-2.0, 4.0, 0.0]},
    ]
    with gzip.open(cache_file, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    rr = Qwen25VLReranker(
        score_cache_path=cache_file,
        fusion_config=VLMFusionConfig(margin_gate=1.0, w_vlm=0.8, top_k_rerank=3, mode="margin_raw"),
    )
    assert rr.enabled is True
    new_unc, st_unc = rr.rerank_video_scores("cat chasing ball", [("v1", 1.05), ("v2", 1.00), ("v3", 0.2)], {}, query_id="q_unc")
    assert st_unc["applied"] is True
    assert new_unc[0] == "v2"

    new_conf, st_conf = rr.rerank_video_scores("dog running", [("v1", 4.5), ("v2", 1.0), ("v3", 0.2)], {}, query_id="q_conf")
    assert st_conf["applied"] is False
    assert st_conf["reason"] == "margin_confident"
    assert new_conf == ["v1", "v2", "v3"]
