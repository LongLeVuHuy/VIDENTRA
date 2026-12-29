"""TDD test suite for Round 3 R3-H1 (VIDENTRA-VCMR-TVR v4) — strictly CPU-only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from videntra.benchmarks.tvr.postprocess_vcmr import (
    validate_vr_shortlist_path,
    zero_starvation_per_video_nms,
)
from videntra.runtime.checkpointing import (
    atomic_torch_save,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
    restore_rng_state,
)


def test_local_windowed_attn_strictly_zeroes_outside_window() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import _LocalWindowSelfAttn

    torch.manual_seed(0)
    attn = _LocalWindowSelfAttn(d_model=64, nhead=4, win_size=5, dropout=0.0)
    attn.eval()

    x = torch.randn((2, 12, 64))
    mask = torch.ones((2, 12), dtype=torch.bool)
    with torch.no_grad():
        out_base = attn(x, mask)

    # Perturb position t=9 (|9 - 0| = 9 > half_w=2): output at t=0 MUST be identically unchanged
    x_far = x.clone()
    x_far[:, 9] += 50.0
    with torch.no_grad():
        out_far = attn(x_far, mask)
    assert float((out_far[:, 0] - out_base[:, 0]).abs().max().item()) == 0.0

    # Perturb position t=2 (within +-2 window of t=0): output at t=0 SHOULD change
    x_near = x.clone()
    x_near[:, 2] += 50.0
    with torch.no_grad():
        out_near = attn(x_near, mask)
    assert float((out_near[:, 0] - out_base[:, 0]).abs().max().item()) > 1e-3

    # Padded positions must never produce NaN and must output exact zeros
    pad_mask = torch.zeros((2, 12), dtype=torch.bool)
    pad_mask[:, :4] = True
    with torch.no_grad():
        out_pad = attn(x, pad_mask)
    assert torch.isfinite(out_pad).all()
    assert float(out_pad[:, 4:].abs().max().item()) == 0.0


def test_packed_bigru_invariant_to_trailing_padding() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import _PackedBoundaryOffsetHead

    torch.manual_seed(1)
    head = _PackedBoundaryOffsetHead(d_model=64, dropout=0.0)
    head.eval()

    z12 = torch.randn((2, 12, 64))
    z20 = torch.zeros((2, 20, 64))
    z60 = torch.zeros((2, 60, 64))
    z20[:, :12] = z12
    z60[:, :12] = z12
    # Add garbage in padded tail to confirm zero contamination
    z20[:, 12:] = 99.0
    z60[:, 12:] = -77.0

    m20 = torch.zeros((2, 20), dtype=torch.bool)
    m60 = torch.zeros((2, 60), dtype=torch.bool)
    m20[:, :12] = True
    m60[:, :12] = True

    with torch.no_grad():
        o20 = head(z20, m20, compute_offset=True)
        o60 = head(z60, m60, compute_offset=True)

    assert torch.allclose(o20["b_st"][:, :12], o60["b_st"][:, :12], atol=1e-4)
    assert torch.allclose(o20["b_ed"][:, :12], o60["b_ed"][:, :12], atol=1e-4)
    assert torch.allclose(o20["delta_st"][:, :12], o60["delta_st"][:, :12], atol=1e-4)
    assert torch.allclose(o20["delta_ed"][:, :12], o60["delta_ed"][:, :12], atol=1e-4)

    # Sparse subtitle mask with leading silent clips (0..2 False) and later active clip (5..9 True)
    sub_mask = torch.zeros((1, 15), dtype=torch.bool)
    sub_mask[0, 5:10] = True
    z_sub = torch.randn((1, 15, 64))
    with torch.no_grad():
        o_sub = head(z_sub, sub_mask, compute_offset=False)
    # Active positions 5..9 must be unmasked (not -1e4) while silent/padded positions are -1e4
    assert bool((o_sub["b_st"][0, 5:10] > -100.0).all())
    assert bool((o_sub["b_ed"][0, 5:10] > -100.0).all())
    assert bool((o_sub["b_st"][0, :5] <= -1e3).all())


def test_netvlad_sigmoid_moe_masked_and_non_exclusive() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import _MaskedNetVLAD, VIDENTRAVCMRStage2V4

    torch.manual_seed(2)
    vlad = _MaskedNetVLAD(feature_size=32, cluster_size=8)
    vlad.eval()

    q = torch.randn((2, 10, 32))
    qm = torch.zeros((2, 10), dtype=torch.bool)
    qm[:, :4] = True
    q_mut = q.clone()
    q_mut[:, 4:] += 100.0

    with torch.no_grad():
        v1 = vlad(q, qm)
        v2 = vlad(q_mut, qm)
    assert v1.shape == (2, 8 * 32)
    assert torch.allclose(v1, v2, atol=1e-6)

    model = VIDENTRAVCMRStage2V4(d_model=64, nhead=4, max_ctx_len=16, max_desc_len=10, vlad_clusters=8, dropout=0.0)
    with torch.no_grad():
        model.moe_fc.weight.zero_()
        model.moe_fc.bias.fill_(2.0)
    qf = torch.randn((2, 6, 768))
    q_mask = torch.ones((2, 6), dtype=torch.bool)
    _, gate = model.encode_query(qf, q_mask)
    assert gate.shape == (2, 2)
    assert bool((gate > 0.85).all())
    assert float(gate[0].sum().item()) > 1.7


def test_vcmr_v4_clean_loss_and_modality_masking() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import (
        VIDENTRAVCMRStage2V4,
        compute_modality_loss_masks,
        compute_vcmr_losses_v4,
    )

    assert compute_modality_loss_masks("v", True) == (True, False)
    assert compute_modality_loss_masks("t", True) == (False, True)
    assert compute_modality_loss_masks("vt", True) == (True, True)
    assert compute_modality_loss_masks("t", False) == (False, False)

    torch.manual_seed(3)
    model = VIDENTRAVCMRStage2V4(d_model=64, nhead=4, max_ctx_len=16, max_desc_len=8, vlad_clusters=8, dropout=0.0)
    bs, m_cand, t_len, l_q = 2, 3, 12, 6
    batch = {
        "q_feat": torch.randn((bs, l_q, 768)),
        "q_mask": torch.ones((bs, l_q), dtype=torch.bool),
        "v_feat": torch.randn((bs, m_cand, t_len, 4352)),
        "v_mask": torch.ones((bs, m_cand, t_len), dtype=torch.bool),
        "s_feat": torch.randn((bs, m_cand, t_len, 768)),
        "s_mask": torch.ones((bs, m_cand, t_len), dtype=torch.bool),
        "i_s": torch.tensor([3, 5], dtype=torch.long),
        "i_e": torch.tensor([4, 8], dtype=torch.long),
        "st": torch.tensor([4.8, 7.6], dtype=torch.float32),
        "ed": torch.tensor([7.2, 13.4], dtype=torch.float32),
        "dur": torch.tensor([18.0, 18.0], dtype=torch.float32),
        "use_vis": torch.tensor([True, False], dtype=torch.bool),
        "use_sub": torch.tensor([False, True], dtype=torch.bool),
    }

    out = model(
        batch["q_feat"], batch["q_mask"],
        batch["v_feat"], batch["v_mask"],
        batch["s_feat"], batch["s_mask"],
        eval_only=False,
    )
    loss, info = compute_vcmr_losses_v4(model, out, batch, offset_weight=0.35)
    assert torch.isfinite(loss)
    assert info["total"] == pytest.approx(info["bnd"] + 0.35 * info["off"], abs=1e-4)

    # Check gradient of offset loss reaches all 3 adjacent clips [i_s-1, i_s, i_s+1]
    out["fus"]["delta_st"].retain_grad()
    out["fus"]["delta_ed"].retain_grad()
    loss.backward()
    dst_g = out["fus"]["delta_st"].grad.reshape(bs, m_cand, t_len)[:, 0, :]
    ded_g = out["fus"]["delta_ed"].grad.reshape(bs, m_cand, t_len)[:, 0, :]
    for b in range(bs):
        for off in (-1, 0, 1):
            assert float(dst_g[b, int(batch["i_s"][b]) + off].abs().item()) > 0.0
            assert float(ded_g[b, int(batch["i_e"][b]) + off].abs().item()) > 0.0

    # Shared-Norm denominator in l_vis and l_sub MUST include negative videos (m=1..M-1)
    with torch.no_grad():
        _, info_base = compute_vcmr_losses_v4(model, out, batch, offset_weight=0.35)
        out_mod = {
            "fus": out["fus"],
            "vis": {"b_st": out["vis"]["b_st"].clone(), "b_ed": out["vis"]["b_ed"].clone()},
            "sub": {"b_st": out["sub"]["b_st"].clone(), "b_ed": out["sub"]["b_ed"].clone()},
        }
        # Perturb negative video m=1 (row indices m_cand*b + 1)
        out_mod["vis"]["b_st"].reshape(bs, m_cand, t_len)[:, 1, :] += 5.0
        out_mod["sub"]["b_st"].reshape(bs, m_cand, t_len)[:, 1, :] += 5.0
        _, info_mod = compute_vcmr_losses_v4(model, out_mod, batch, offset_weight=0.35)
    assert info_mod["bnd_vis"] != pytest.approx(info_base["bnd_vis"], abs=1e-5)
    assert info_mod["bnd_sub"] != pytest.approx(info_base["bnd_sub"], abs=1e-5)


def test_vcmr_v4_inference_logprob_matches_demul_product() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import decode_vcmr_v4_spans

    rng = np.random.default_rng(7)
    k_cand, t_len, max_pred_l = 4, 40, 36
    b_st = torch.tensor(rng.normal(size=(k_cand, t_len)), dtype=torch.float32)
    b_ed = torch.tensor(rng.normal(size=(k_cand, t_len)), dtype=torch.float32)
    dst = torch.zeros((k_cand, t_len), dtype=torch.float32)
    ded = torch.zeros((k_cand, t_len), dtype=torch.float32)
    v_mask = torch.ones((k_cand, t_len), dtype=torch.bool)
    vr_scores = np.array([3.2, 2.1, 1.5, 0.4], dtype=np.float32)
    vid_names = [f"v{i}" for i in range(k_cand)]
    vid_durs = [60.0] * k_cand

    cands = decode_vcmr_v4_spans(
        b_st=b_st,
        b_ed=b_ed,
        delta_st=dst,
        delta_ed=ded,
        valid_mask=v_mask,
        vr_scores=vr_scores,
        vid_names=vid_names,
        vid_durs=vid_durs,
        alpha_vr=2.0,
        tau_vr=1.0,
        max_pred_l=max_pred_l,
        per_video_top_m=40,
        normalize_vr_scores=False,
    )
    kept = zero_starvation_per_video_nms(cands, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100)
    assert len(kept) > 0

    # Exact DeMUL probability product reference (no truncation):
    p_st = F.softmax(b_st.reshape(-1), dim=-1).reshape(k_cand, t_len).numpy()
    p_ed = F.softmax(b_ed.reshape(-1), dim=-1).reshape(k_cand, t_len).numpy()
    p_vr = F.softmax(torch.tensor(vr_scores, dtype=torch.float32), dim=-1).numpy()

    ref_triplets = []
    for mi in range(k_cand):
        for s in range(t_len):
            for e in range(s, min(t_len, s + max_pred_l)):
                prod = float(p_st[mi, s] * p_ed[mi, e] * (p_vr[mi] ** 2))
                ref_triplets.append((vid_names[mi], round(s * 1.5, 3), round((e + 1) * 1.5, 3), prod))
    ref_kept = zero_starvation_per_video_nms(ref_triplets, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100)

    # Top-20 spans must match 100% in video & timestamp order
    assert [(x[0], x[1], x[2]) for x in kept[:20]] == [(x[0], x[1], x[2]) for x in ref_kept[:20]]


def test_vcmr_v4_trainer_resume_and_zero_leakage(tmp_path: Path) -> None:
    from scripts.train_tvr_vcmr_v4 import validate_v4_run_paths
    from videntra.benchmarks.protocol_guard import TrustedSplitRegistry
    from videntra.benchmarks.tvr.common import sha256_file

    # Leakage / split guards
    with pytest.raises(ValueError, match="train_select100_top2000|leakage"):
        validate_vr_shortlist_path(tmp_path / "train_select100_top2000" / "data.mdb")
    with pytest.raises(ValueError, match="tvr_val|locked"):
        validate_vr_shortlist_path(tmp_path / "tvr_val_release.jsonl")
    train_rel = tmp_path / "tvr_train_release.jsonl"
    train_rel.write_text('{"desc_id":1}\n', encoding="utf-8")
    dev_f = tmp_path / "tvr_dev.jsonl"
    dev_f.write_text('{"desc_id":2}\n', encoding="utf-8")
    lock_f = tmp_path / "track2_vcmr_tvr_val.lock.json"
    lock_f.write_text('{"track":"tvr_val"}\n', encoding="utf-8")
    reg_v4 = TrustedSplitRegistry(
        split_hashes={
            "tvr_train_release": sha256_file(train_rel),
            "tvr_dev": sha256_file(dev_f),
        },
        hash_to_split={
            sha256_file(train_rel): "tvr_train_release",
            sha256_file(dev_f): "tvr_dev",
        },
        track2_lock_path=lock_f.resolve(),
        track2_lock_sha256=sha256_file(lock_f),
    )
    with pytest.raises(ValueError, match="allow-full-train|tvr_train_release"):
        validate_v4_run_paths(
            train_jsonl=train_rel,
            eval_jsonl=dev_f,
            vr_top100_path=tmp_path / "tvr_dev_vr_ens_bm25_top100.json",
            allow_full_train=False,
            allow_locked_val=False,
            lock_sha256=None,
            registry=reg_v4,
        )

    # Atomic resume + strict failure on missing/corrupt checkpoint
    with pytest.raises(FileNotFoundError):
        load_resume_checkpoint(tmp_path / "missing_v4.pt")
    corrupt = tmp_path / "corrupt_v4.pt"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError):
        load_resume_checkpoint(corrupt)

    w = {"p": torch.tensor([1.0, 2.0])}
    ck_path = tmp_path / "latest_vcmr_v4.pt"
    atomic_torch_save(
        build_checkpoint_payload(epoch=2, model_state_dict=w, global_step=100, rng_state=capture_rng_state()),
        ck_path,
    )
    loaded = load_resume_checkpoint(ck_path, map_location="cpu")
    assert loaded is not None and loaded["epoch"] == 2 and loaded["global_step"] == 100
    assert restore_rng_state(loaded["rng_state"]) is True


def test_vcmr_v4_init_signal_variance_and_moe_scale() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4
    from scripts.train_tvr_vcmr_v4 import collate_vcmr_v4_batch

    torch.manual_seed(42)
    model = VIDENTRAVCMRStage2V4(d_model=384, nhead=8, max_ctx_len=100, max_desc_len=30, dropout=0.0)
    model.eval()
    assert model.vlad_pool.cluster_size == 16
    assert model.shared_head.st_gru.num_layers == 1
    assert model.shared_head.ed_gru.num_layers == 1

    # L2-normalized inputs matching TVRFeatureBank (||x||_2 = 1 per token)
    bs, t_len, l_q = 8, 20, 10
    vf = F.normalize(torch.randn((bs, t_len, 4352)), dim=-1)
    sf = F.normalize(torch.randn((bs, t_len, 768)), dim=-1)
    qf = F.normalize(torch.randn((bs, l_q, 768)), dim=-1)
    qm = torch.ones((bs, l_q), dtype=torch.bool)

    with torch.no_grad():
        v_sig = model.v_proj(model.v_in_norm(vf))
        s_sig = model.s_proj(model.s_in_norm(sf))
        q_sig = model.q_proj(model.q_in_norm(qf))

        pos = torch.arange(t_len, dtype=torch.long).unsqueeze(0).expand(bs, -1)
        pos_e = model.pos_emb(pos)
        v_te = model.type_emb(torch.zeros((bs, t_len), dtype=torch.long))
        s_te = model.type_emb(torch.ones((bs, t_len), dtype=torch.long))
        q_te = model.type_emb(torch.ones((bs, l_q), dtype=torch.long))

        v_frac = float(v_sig.var().item() / max(1e-12, (v_sig + pos_e + v_te).var().item()))
        s_frac = float(s_sig.var().item() / max(1e-12, (s_sig + pos_e + s_te).var().item()))
        q_frac = float(q_sig.var().item() / max(1e-12, (q_sig + q_te).var().item()))

        assert v_frac >= 0.90
        assert s_frac >= 0.90
        assert q_frac >= 0.90

        # Check NetVLAD MoE gate logit spread >= 0.15 across random queries
        hq = model.q_ln(q_sig + q_te)
        hq = model.q_encoder(hq)
        pooled = model.vlad_pool(hq, qm)
        moe_logits = model.moe_fc(pooled)
        assert float(moe_logits.std().item()) >= 0.15

    # Check collate_vcmr_v4_batch precomputes CPU lengths and forward parity holds
    raw_batch = [
        {
            "q_arr": np.random.randn(6, 768).astype(np.float16),
            "v_list": [np.ones((8, 4352), dtype=np.float16), np.ones((5, 4352), dtype=np.float16)],
            "s_list": [np.concatenate([np.zeros((2, 768)), np.ones((4, 768))], axis=0).astype(np.float16), np.zeros((5, 768), dtype=np.float16)],
            "i_s": 1, "i_e": 3, "st": 1.6, "ed": 5.0, "dur": 12.0,
            "use_vis": True, "use_sub": True, "q_type": 2,
        }
    ]
    collated = collate_vcmr_v4_batch(raw_batch)
    assert "lengths_cpu" in collated
    assert collated["lengths_cpu"]["vis"].tolist() == [8, 5]
    assert collated["lengths_cpu"]["sub"].tolist() == [6, 1]
    assert collated["lengths_cpu"]["fus"].tolist() == [8, 5]

    with torch.no_grad():
        o_fast = model(
            collated["q_feat"].float(), collated["q_mask"],
            collated["v_feat"].float(), collated["v_mask"],
            collated["s_feat"].float(), collated["s_mask"],
            lengths_cpu=collated["lengths_cpu"],
            eval_only=False,
        )
        o_ref = model(
            collated["q_feat"].float(), collated["q_mask"],
            collated["v_feat"].float(), collated["v_mask"],
            collated["s_feat"].float(), collated["s_mask"],
            lengths_cpu=None,
            eval_only=False,
        )
    assert torch.allclose(o_fast["fus"]["b_st"], o_ref["fus"]["b_st"], atol=1e-5)
    assert torch.allclose(o_fast["sub"]["b_ed"], o_ref["sub"]["b_ed"], atol=1e-5)


def test_vcmr_v4_zero_sync_losses_and_precomputed_dataset_parity() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4, compute_vcmr_losses_v4
    from videntra.benchmarks.tvr.model_vr_v3 import compute_nonzero_sub_mask
    from scripts.train_tvr_vcmr_v3 import TVRVCMRTrainDatasetV3
    from scripts.train_tvr_vcmr_v4 import collate_vcmr_v4_batch

    torch.manual_seed(13)
    model = VIDENTRAVCMRStage2V4(d_model=64, nhead=4, max_ctx_len=16, max_desc_len=8, dropout=0.0)
    bs, m_cand, t_len, l_q = 2, 3, 10, 5
    batch = {
        "q_feat": torch.randn((bs, l_q, 768)),
        "q_mask": torch.ones((bs, l_q), dtype=torch.bool),
        "v_feat": torch.randn((bs, m_cand, t_len, 4352)),
        "v_mask": torch.ones((bs, m_cand, t_len), dtype=torch.bool),
        "s_feat": torch.randn((bs, m_cand, t_len, 768)),
        "s_mask": torch.ones((bs, m_cand, t_len), dtype=torch.bool),
        "i_s": torch.tensor([1, 2], dtype=torch.long),
        "i_e": torch.tensor([3, 5], dtype=torch.long),
        "st": torch.tensor([1.6, 3.1], dtype=torch.float32),
        "ed": torch.tensor([5.8, 8.9], dtype=torch.float32),
        "dur": torch.tensor([15.0, 15.0], dtype=torch.float32),
        "use_vis": torch.tensor([False, False], dtype=torch.bool),
        "use_sub": torch.tensor([False, False], dtype=torch.bool),
    }
    out = model(batch["q_feat"], batch["q_mask"], batch["v_feat"], batch["v_mask"], batch["s_feat"], batch["s_mask"])
    l_sync, info_sync = compute_vcmr_losses_v4(model, out, batch, sync_scalars=True)
    l_nosync, info_nosync = compute_vcmr_losses_v4(model, out, batch, sync_scalars=False)
    assert isinstance(info_nosync["total"], torch.Tensor)
    assert info_nosync["total"].ndim == 0
    assert float((l_sync - l_nosync).abs().item()) < 1e-6
    assert float(info_nosync["bnd_vis"].item()) == 0.0
    assert float(info_nosync["bnd_sub"].item()) == 0.0
    for k in info_sync:
        assert float(info_nosync[k].item()) == pytest.approx(info_sync[k], abs=1e-6)

    # Verify TVRVCMRTrainDatasetV3 precomputes s_nz_list & clean_pools matching compute_nonzero_sub_mask
    class _MockBank:
        def __init__(self) -> None:
            self.vis_feats = {
                "v0": np.ones((6, 4352), dtype=np.float16),
                "v1": np.ones((5, 4352), dtype=np.float16),
                "v2": np.ones((4, 4352), dtype=np.float16),
            }
            s0 = np.zeros((6, 768), dtype=np.float16)
            s0[2:4] = 0.5
            self.sub_feats = {
                "v0": s0,
                "v1": np.zeros((0, 768), dtype=np.float16),
                "v2": np.ones((4, 768), dtype=np.float16),
            }
            self.query_feats = {101: np.ones((5, 768), dtype=np.float16)}

    rows = [{"desc_id": 101, "vid_name": "v0", "ts": [3.0, 5.8], "duration": 9.0, "type": "vt"}]
    negs_map = {"101": ["v0", "outside_leaked_vid", "v1", "v2"]}
    ds = TVRVCMRTrainDatasetV3(rows, ["v0", "v1", "v2"], negs_map, _MockBank(), n_neg=2, seed=7)
    assert hasattr(ds, "sub_nz_by_vid")
    assert hasattr(ds, "clean_pools")
    assert ds.clean_pools[0] == ["v1", "v2"]
    item = ds[0]
    assert "s_nz_list" in item
    collated = collate_vcmr_v4_batch([item])
    ref_sm0 = compute_nonzero_sub_mask(collated["s_feat"][0, 0].float())
    assert torch.equal(collated["s_mask"][0, 0], ref_sm0)


def test_vcmr_v4_decode_vr_score_scale_invariance() -> None:
    from videntra.benchmarks.tvr.model_vcmr_v4 import decode_vcmr_v4_spans

    rng = np.random.default_rng(19)
    k_cand, t_len, max_pred_l = 5, 24, 16
    b_st = torch.tensor(rng.normal(size=(k_cand, t_len)), dtype=torch.float32)
    b_ed = torch.tensor(rng.normal(size=(k_cand, t_len)), dtype=torch.float32)
    dst = torch.zeros((k_cand, t_len), dtype=torch.float32)
    ded = torch.zeros((k_cand, t_len), dtype=torch.float32)
    v_mask = torch.ones((k_cand, t_len), dtype=torch.bool)
    vr_base = np.array([2.4, 1.8, 0.9, -0.3, -1.2], dtype=np.float32)
    vid_names = [f"v{i}" for i in range(k_cand)]
    vid_durs = [36.0] * k_cand

    ref = decode_vcmr_v4_spans(
        b_st=b_st, b_ed=b_ed, delta_st=dst, delta_ed=ded, valid_mask=v_mask,
        vr_scores=vr_base, vid_names=vid_names, vid_durs=vid_durs,
        alpha_vr=2.5, tau_vr=1.5, max_pred_l=max_pred_l, per_video_top_m=20,
        normalize_vr_scores=True,
    )
    for scaled in (vr_base * 100.0 + 50.0, vr_base * 0.05 - 12.0):
        cand = decode_vcmr_v4_spans(
            b_st=b_st, b_ed=b_ed, delta_st=dst, delta_ed=ded, valid_mask=v_mask,
            vr_scores=scaled, vid_names=vid_names, vid_durs=vid_durs,
            alpha_vr=2.5, tau_vr=1.5, max_pred_l=max_pred_l, per_video_top_m=20,
            normalize_vr_scores=True,
        )
        assert len(cand) == len(ref) > 0
        ref_s = sorted(ref, key=lambda x: (-x[3], x[0], x[1], x[2]))
        cand_s = sorted(cand, key=lambda x: (-x[3], x[0], x[1], x[2]))
        assert [(x[0], x[1], x[2]) for x in cand_s] == [(x[0], x[1], x[2]) for x in ref_s]
        for a, b in zip(cand_s, ref_s):
            assert a[3] == pytest.approx(b[3], abs=1e-5)

    # K=1 boundary case must stay finite (no div-by-zero from std=0)
    one = decode_vcmr_v4_spans(
        b_st=b_st[:1], b_ed=b_ed[:1], delta_st=dst[:1], delta_ed=ded[:1], valid_mask=v_mask[:1],
        vr_scores=np.array([42.0], dtype=np.float32), vid_names=["v0"], vid_durs=[36.0],
        normalize_vr_scores=True,
    )
    assert len(one) > 0 and all(np.isfinite(x[3]) for x in one)


def test_eval_tvr_vcmr_v4_final_lock_fusion_ensemble_and_bootstrap(tmp_path: Path) -> None:
    import hashlib
    import lmdb
    import msgpack
    from scripts.eval_tvr_vcmr_v4_final import (
        build_calibrated_vr_fusion,
        evaluate_and_bootstrap_vs_demul,
        load_demul_predictions_by_desc_id,
        load_hero_val_top100_lmdb,
        verify_locked_val_guard,
    )
    from scripts.train_tvr_vr_v3 import validate_vr_v3_run_paths

    from videntra.benchmarks.protocol_guard import TrustedSplitRegistry

    lock_file = tmp_path / "track2.lock.json"
    lock_file.write_text('{"track":"tvr_val"}\n', encoding="utf-8")
    good_sha = hashlib.sha256(lock_file.read_bytes()).hexdigest()
    injected_reg = TrustedSplitRegistry(
        split_hashes={},
        hash_to_split={},
        track2_lock_path=lock_file.resolve(),
        track2_lock_sha256=good_sha,
    )

    with pytest.raises(ValueError, match="allow-locked-val"):
        verify_locked_val_guard(allow_locked_val=False, lock_sha256=good_sha, lock_file=lock_file, registry=injected_reg)
    other = tmp_path / "untrusted.lock.json"
    other.write_bytes(lock_file.read_bytes())
    with pytest.raises(ValueError, match="Untrusted lock file"):
        verify_locked_val_guard(allow_locked_val=True, lock_sha256=good_sha, lock_file=other, registry=injected_reg)
    with pytest.raises(ValueError, match="lock-sha256|mismatch"):
        verify_locked_val_guard(allow_locked_val=True, lock_sha256="0" * 64, lock_file=lock_file, registry=injected_reg)
    verify_locked_val_guard(allow_locked_val=True, lock_sha256=good_sha, lock_file=lock_file, registry=injected_reg)

    with pytest.raises(ValueError, match="allow-full-train|tvr_train_release"):
        validate_vr_v3_run_paths(
            train_jsonl=tmp_path / "tvr_train_release.jsonl",
            eval_jsonl=tmp_path / "tvr_dev.jsonl",
            allow_full_train=False, allow_locked_val=False, lock_sha256=None, lock_file=lock_file,
        )
    with pytest.raises(ValueError, match="allow-locked-val|tvr_val"):
        validate_vr_v3_run_paths(
            train_jsonl=tmp_path / "tvr_train_release.jsonl",
            eval_jsonl=tmp_path / "tvr_val_release.jsonl",
            allow_full_train=True, allow_locked_val=False, lock_sha256=None, lock_file=lock_file,
        )
    validate_vr_v3_run_paths(
        train_jsonl=tmp_path / "tvr_train_release.jsonl",
        eval_jsonl=tmp_path / "tvr_val_release.jsonl",
        allow_full_train=True, allow_locked_val=True, lock_sha256=good_sha, lock_file=lock_file,
    )

    # HERO msgpack LMDB loading + calibrated fusion scale invariance
    lmdb_dir = tmp_path / "hero_lmdb"
    env = lmdb.open(str(lmdb_dir), map_size=1 << 20)
    with env.begin(write=True) as txn:
        txn.put(b"10", msgpack.dumps([[1, 800.0], [0, 200.0], [2, 100.0]]))
        txn.put(b"20", msgpack.dumps([[2, 50.0], [1, 10.0]]))
    env.close()
    v2d_val = {"v0": [30.0, 0], "v1": [30.0, 1], "v2": [30.0, 2]}
    hero_map = load_hero_val_top100_lmdb(lmdb_dir, v2d_val, expected_desc_ids=[10, 20])
    assert hero_map["10"][0] == ["v1", 800.0]

    own_map = {"10": [["v0", 3.0], ["v2", 2.0], ["v1", 1.0]], "20": [["v1", 5.0], ["v0", 4.0]]}
    fused_a = build_calibrated_vr_fusion(hero_map, own_map, w_hero=0.65, w_own=0.35, top_k=3)
    hero_scaled = {k: [[vn, sc * 50.0 - 100.0] for vn, sc in lst] for k, lst in hero_map.items()}
    own_scaled = {k: [[vn, sc * 0.1 + 7.0] for vn, sc in lst] for k, lst in own_map.items()}
    fused_b = build_calibrated_vr_fusion(hero_scaled, own_scaled, w_hero=0.65, w_own=0.35, top_k=3)
    assert [x[0] for x in fused_a["10"]] == [x[0] for x in fused_b["10"]]
    assert [x[1] for x in fused_a["10"]] == pytest.approx([x[1] for x in fused_b["10"]], abs=1e-5)

    # DeMUL loader + 8-col + v/t/vt bootstrap summary
    demul_doc = {
        "video2idx": {"v0": 0, "v1": 1, "v2": 2},
        "VCMR": [
            {"desc_id": 10, "desc": "q1", "predictions": [[0, 1.0, 4.0, 0.9]]},
            {"desc_id": 20, "desc": "q2", "predictions": [[2, 2.0, 5.0, 0.8]]},
            {"desc_id": 30, "desc": "q3", "predictions": [[1, 1.0, 3.0, 0.7]]},
        ],
    }
    demul_preds = load_demul_predictions_by_desc_id(demul_doc)
    assert demul_preds[10] == [("v0", 1.0, 4.0, 0.9)]
    gt = [
        {"desc_id": 10, "vid_name": "v0", "ts": [1.0, 4.0], "type": "v"},
        {"desc_id": 20, "vid_name": "v1", "ts": [2.0, 5.0], "type": "t"},
        {"desc_id": 30, "vid_name": "v1", "ts": [1.0, 3.0], "type": "vt"},
    ]
    cand_preds = {
        10: [("v0", 1.0, 4.0, 0.9)],
        20: [("v1", 2.0, 5.0, 0.9)],  # rescued!
        30: [("v1", 1.0, 3.0, 0.9)],
    }
    rep = evaluate_and_bootstrap_vs_demul(
        gt, cand_preds, demul_preds, n_resamples=50, seed=20261215, use_upstream_if_available=False
    )
    assert rep["vcmr"]["metrics"]["0.7-r1"] == 100.0
    assert len(rep["bootstrap_8cols"]) == 8
    assert set(rep["bootstrap_subgroups"].keys()) == {"v", "t", "vt"}

    # 2-checkpoint ensemble logit-averaging parity
    from scripts.eval_tvr_vcmr_v4_final import run_ensemble_inference_and_eval
    from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4, decode_vcmr_v4_spans
    from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms

    torch.manual_seed(23)
    m1 = VIDENTRAVCMRStage2V4(d_model=64, nhead=4, max_ctx_len=16, max_desc_len=8, dropout=0.0).eval()
    m2 = VIDENTRAVCMRStage2V4(d_model=64, nhead=4, max_ctx_len=16, max_desc_len=8, dropout=0.0).eval()

    class _TinyBank:
        def __init__(self) -> None:
            rng_b = np.random.default_rng(5)
            self.vis_feats = {
                "v0": rng_b.normal(size=(6, 4352)).astype(np.float16),
                "v1": rng_b.normal(size=(5, 4352)).astype(np.float16),
            }
            self.sub_feats = {
                "v0": rng_b.normal(size=(6, 768)).astype(np.float16),
                "v1": np.zeros((5, 768), dtype=np.float16),
            }
            self.query_feats = {10: rng_b.normal(size=(4, 768)).astype(np.float16)}

    bank_e = _TinyBank()
    rows_e = [{"desc_id": 10, "vid_name": "v0", "ts": [1.0, 4.0], "type": "v"}]
    v2d_e = {"v0": [9.0, 0], "v1": [7.5, 1]}
    reg_e = {"own_vr": {"10": [["v0", 2.0], ["v1", 1.0]]}}
    ens_out = run_ensemble_inference_and_eval(
        models=[m1, m2],
        val_rows=rows_e,
        v2d_val=v2d_e,
        regimes=reg_e,
        bank=bank_e,
        device=torch.device("cpu"),
        top_k_vr=2,
        alpha_vr=2.0,
        tau_vr=1.0,
    )
    # Manual reference average of m1 and m2 logits
    qf_t = torch.from_numpy(bank_e.query_feats[10]).float().unsqueeze(0)
    qm_t = torch.ones((1, 4), dtype=torch.bool)
    vf_t = torch.zeros((1, 2, 6, 4352), dtype=torch.float32)
    vm_t = torch.zeros((1, 2, 6), dtype=torch.bool)
    sf_t = torch.zeros((1, 2, 6, 768), dtype=torch.float32)
    sm_t = torch.zeros((1, 2, 6), dtype=torch.bool)
    vf_t[0, 0, :6] = torch.from_numpy(bank_e.vis_feats["v0"]).float()
    vf_t[0, 1, :5] = torch.from_numpy(bank_e.vis_feats["v1"]).float()
    vm_t[0, 0, :6] = True
    vm_t[0, 1, :5] = True
    sf_t[0, 0, :6] = torch.from_numpy(bank_e.sub_feats["v0"]).float()
    sm_t[0, 0, :6] = True
    with torch.no_grad():
        o1 = m1(qf_t, qm_t, vf_t, vm_t, sf_t, sm_t, eval_only=True)
        o2 = m2(qf_t, qm_t, vf_t, vm_t, sf_t, sm_t, eval_only=True)
        avg_c = decode_vcmr_v4_spans(
            b_st=0.5 * (o1["fus"]["b_st"] + o2["fus"]["b_st"]),
            b_ed=0.5 * (o1["fus"]["b_ed"] + o2["fus"]["b_ed"]),
            delta_st=0.5 * (o1["fus"]["delta_st"] + o2["fus"]["delta_st"]),
            delta_ed=0.5 * (o1["fus"]["delta_ed"] + o2["fus"]["delta_ed"]),
            valid_mask=o1["fus_mask"].reshape(2, 6),
            vr_scores=np.array([2.0, 1.0], dtype=np.float32),
            vid_names=["v0", "v1"],
            vid_durs=[9.0, 7.5],
            alpha_vr=2.0,
            tau_vr=1.0,
            max_pred_l=m1.max_pred_l,
            per_video_top_m=40,
            normalize_vr_scores=True,
        )
        ref_kept = zero_starvation_per_video_nms(avg_c, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100)
    got_kept = ens_out["preds_by_regime"]["own_vr"][10]
    assert [(x[0], x[1], x[2]) for x in got_kept[:10]] == [(x[0], x[1], x[2]) for x in ref_kept[:10]]
