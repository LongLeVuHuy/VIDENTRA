"""TDD tests for H-CORE-5 (ALGO-4): RelAware-CHNM, Pre->Post Delta & Reliability-Gated Soft-Min."""
from __future__ import annotations

import pytest
import torch

from videntra.localization.counterfactual_negatives import (
    EntityStateSwapResult,
    IntraEventPrePostDelta,
    ReliabilityGatedSoftMinPool,
    build_train_clean_counterfactual_pairs,
    compute_chnm_margin_loss,
    sample_disjoint_order_swap,
    sample_entity_or_state_swap,
    sample_partial_chain_swap,
    sample_repeat_duplication,
    sample_video_reversal,
)


def _ortho_clauses(k: int = 3, d: int = 8) -> torch.Tensor:
    eye = torch.eye(d, dtype=torch.float32)[:k]
    return eye.unsqueeze(0).clone()  # (1, K, D)


def test_zero_leakage_split_guard_rejects_eval_splits() -> None:
    ce = {"sig400": _ortho_clauses(2, 8)}
    ws = torch.tensor([[0.5, 0.5]])
    rel = torch.tensor([[0, 1]])
    gt = torch.tensor([[[0.0, 0.3], [0.5, 0.8]]])
    fe = {"sig400": torch.randn(1, 10, 8)}
    pts = torch.linspace(0.0, 10.0, 10).unsqueeze(0)
    dur = torch.tensor([10.0])

    for bad in ("tune", "valid_confirm", "val_2", "test", "fresh_test", "tvr_val"):
        with pytest.raises(ValueError, match="Zero-leakage"):
            sample_disjoint_order_swap(ce, ws, rel, gt, split_name=bad)
        with pytest.raises(ValueError, match="Zero-leakage"):
            sample_video_reversal(fe, pts, dur, gt, ce, split_name=bad)
        with pytest.raises(ValueError, match="Zero-leakage"):
            sample_partial_chain_swap(ce, ws, rel, split_name=bad)
        with pytest.raises(ValueError, match="Zero-leakage"):
            sample_repeat_duplication(ce, ws, rel, split_name=bad)
        with pytest.raises(ValueError, match="Zero-leakage"):
            sample_entity_or_state_swap(ce, ws, rel, split_name=bad)
        with pytest.raises(ValueError, match="Zero-leakage"):
            build_train_clean_counterfactual_pairs([], split_name=bad)


def test_disjoint_order_swap_updates_rel_ids_and_guards_overlap_ce2() -> None:
    # Batch 0: 3 disjoint events [0,0.2], [0.4,0.6], [0.8,1.0]
    # Batch 1: 2 overlapping/simultaneous events [0.0,0.6], [0.2,0.8] -> MUST NOT swap!
    ce = {"sig400": torch.cat([_ortho_clauses(3, 8), _ortho_clauses(3, 8)], dim=0)}
    ws = torch.tensor([[0.2, 0.3, 0.5], [0.3, 0.3, 0.4]])
    rel = torch.tensor([[0, 1, 1], [0, 3, 3]])
    gt = torch.tensor([
        [[0.0, 0.2], [0.4, 0.6], [0.8, 1.0]],
        [[0.0, 0.6], [0.2, 0.8], [0.3, 0.9]],  # all overlapping
    ])
    gen = torch.Generator().manual_seed(42)
    sw_ce, sw_ws, sw_rel, valid = sample_disjoint_order_swap(
        ce, ws, rel, gt, split_name="train_clean", generator=gen
    )
    assert bool(valid[0]) is True
    assert bool(valid[1]) is False  # CE-2 guard: overlapping chain never corrupted!
    assert torch.equal(sw_ce["sig400"][1], ce["sig400"][1])
    assert torch.equal(sw_rel[1], rel[1])
    # In batch 0, exactly 2 positions swapped -> at least one adjacent rel_id must flip to 'after' (2)
    assert not torch.equal(sw_ce["sig400"][0], ce["sig400"][0])
    assert torch.any(sw_rel[0, 1:] == 2)
    assert int(sw_rel[0, 0]) == 0
    assert torch.isclose(sw_ws[0].sum(), torch.tensor(1.0))


def test_video_reversal_and_prepost_delta_zero_double_counting() -> None:
    d = 8
    # Construct frame sequence where Pre=[0.0,0.2) is +e0, In=[0.2,0.8] is HUGE random spike, Post=(0.8,1.0] is +e1
    tau = torch.linspace(0.05, 0.95, 10).unsqueeze(0)  # (1, 10)
    v_seq = torch.zeros(1, 10, d)
    v_seq[0, 0:2, 0] = 1.0   # Pre (0.05, 0.15)
    v_seq[0, 2:8, 5] = 999.0 # Interior [0.25..0.75] — must be IGNORED 100%!
    v_seq[0, 8:10, 1] = 1.0  # Post (0.85, 0.95)
    spans = torch.tensor([[[0.20, 0.80]]])

    head = IntraEventPrePostDelta(
        d_model=d, min_ctx=0.10, max_ctx=0.20, ctx_frac=0.30, state_mode="global_legacy"
    )
    resid0, dv, valid = head(v_seq, spans, tau)
    assert bool(valid[0, 0]) is True
    # Zero-init residual starts cleanly at 0.0
    assert float(resid0.detach().abs().max()) == 0.0
    # Zero double counting: changing interior v_seq[:, 2:8] changes dv by EXACT 0.0!
    v_seq_alt = v_seq.clone()
    v_seq_alt[0, 2:8] = -500.0
    dv_alt, _ = head.compute_delta(v_seq_alt, spans, tau)
    torch.testing.assert_close(dv, dv_alt, atol=0.0, rtol=0.0)

    # Under video reversal (flip frames & mirror spans), delta_v must negate EXACTLY!
    v_rev = torch.flip(v_seq, dims=[1])
    tau_rev = 1.0 - torch.flip(tau, dims=[1])
    spans_rev = torch.stack([1.0 - spans[..., 1], 1.0 - spans[..., 0]], dim=-1)
    dv_rev, _ = head.compute_delta(v_rev, spans_rev, tau_rev)
    torch.testing.assert_close(dv_rev, -dv, atol=1e-6, rtol=0.0)

    # Verify sample_video_reversal valid mask skips cyclic/symmetric sequences
    ce_sym = {"sig400": torch.ones(1, 2, d)}
    ce_diff = {"sig400": _ortho_clauses(2, d)}
    gt = torch.tensor([[[0.0, 0.3], [0.5, 0.8]]])
    pts = torch.linspace(0.0, 10.0, 10).unsqueeze(0)
    dur = torch.tensor([10.0])
    _, _, vm_sym = sample_video_reversal({"sig400": v_seq}, pts, dur, gt, ce_sym, split_name="train_clean")
    rev_fe, rev_pts, vm_diff = sample_video_reversal({"sig400": v_seq}, pts, dur, gt, ce_diff, split_name="train_clean")
    assert bool(vm_sym[0]) is False
    assert bool(vm_diff[0]) is True
    assert torch.all(rev_pts[0, :-1] <= rev_pts[0, 1:])  # ascending preserved
    torch.testing.assert_close(rev_fe["sig400"][0, 0], v_seq[0, -1])


def test_partial_swap_and_repeat_duplication_and_loss_grads() -> None:
    torch.manual_seed(0)
    d = 16
    b0 = torch.eye(d)[:3]
    # Make donor b1 share moderate similarity ~0.6 with b0 clauses
    b1 = 0.60 * b0 + 0.80 * torch.eye(d)[3:6]
    ce = {"sig400": torch.stack([b0, b1], dim=0)}
    ws = torch.full((2, 3), 1.0 / 3.0)
    rel = torch.tensor([[0, 1, 1], [0, 1, 1]])

    p_ce, p_ws, p_rel, p_valid = sample_partial_chain_swap(ce, ws, rel, split_name="train_clean")
    assert bool(p_valid.all())
    # Exactly 1 clause replaced in each sequence (2 remain identical!)
    for bi in range(2):
        n_diff = int((~torch.isclose(p_ce["sig400"][bi], ce["sig400"][bi]).all(dim=-1)).sum().item())
        assert n_diff == 1

    r_ce, r_ws, r_rel, r_valid = sample_repeat_duplication(ce, ws, rel, split_name="train_clean")
    assert r_ce["sig400"].shape == (2, 4, d)
    assert bool(r_valid.all())
    assert torch.isclose(r_ws.sum(dim=-1), torch.ones(2)).all()
    assert int((r_rel == 1).sum().item()) >= 2

    # CHNM margin loss: finite grads and masked-out invalid batch contributes exact zero
    pos = torch.tensor([1.0, 1.0], requires_grad=True)
    neg_val = torch.tensor([0.8, 0.8], requires_grad=True)
    neg_inv = torch.tensor([100.0, 100.0], requires_grad=True)
    loss = compute_chnm_margin_loss(
        pos,
        {
            "order_swap": (neg_val, torch.tensor([True, False])),
            "reversal": (neg_inv, torch.tensor([False, False])),
        },
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(pos.grad).all()
    assert neg_inv.grad is None or float(neg_inv.grad.abs().sum()) == 0.0  # masked out cleanly!
    assert neg_val.grad is not None and float(neg_val.grad[1]) == 0.0 and float(neg_val.grad[0]) > 0.0


def test_reliability_gated_softmin_unknown_abstention_ce5() -> None:
    """CE-5: Unobserved clause (r_k = 0) must produce ZERO effect on pooled video score."""
    pool = ReliabilityGatedSoftMinPool(alpha=0.65, beta=2.0)
    m_a = torch.tensor([[2.0, 2.0, -100.0], [1.0, 1.0, 1.0]])
    m_b = torch.tensor([[2.0, 2.0, +100.0], [1.0, 1.0, 1.0]])
    r = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])  # row 0 ignores k=2; row 1 all unknown!

    out_a = pool(m_a, r)
    out_b = pool(m_b, r)
    torch.testing.assert_close(out_a, out_b, atol=1e-6, rtol=0.0)
    assert float(out_a[0]) == pytest.approx(2.0, abs=1e-5)
    assert float(out_a[1]) == pytest.approx(0.0, abs=1e-6)  # all unknown -> neutral 0.0


def test_sample_entity_or_state_swap_lexical_and_role_axes() -> None:
    d = 16
    base0 = torch.eye(d)[:3]
    base1 = torch.eye(d)[3:6]
    # Construct donor pool where donor vectors sit strictly inside [0.55, 0.88] cosine band
    donor0_actor = 0.72 * base0[0] + (1.0 - 0.72**2) ** 0.5 * torch.eye(d)[10]
    donor0_obj = 0.75 * base0[1] + (1.0 - 0.75**2) ** 0.5 * torch.eye(d)[11]
    donor0_state = 0.70 * base0[2] + (1.0 - 0.70**2) ** 0.5 * torch.eye(d)[12]
    donor_pool = {"sig400": torch.stack([donor0_actor, donor0_obj, donor0_state], dim=0)}
    donor_texts = [
        "A woman opens a door carefully.",
        "A man picks up a bowl from the table.",
        "A girl closes the fridge slowly.",
    ]
    donor_roles = [
        {"actor": "woman", "action": "open", "object": "door", "state": "open"},
        {"actor": "man", "action": "pick_up", "object": "bowl", "state": "held"},
        {"actor": "girl", "action": "close", "object": "fridge", "state": "closed"},
    ]

    ce = {"sig400": torch.stack([base0, base1], dim=0)}
    ws = torch.full((2, 3), 1.0 / 3.0)
    rel = torch.tensor([[0, 1, 1], [0, 1, 1]])
    clause_texts = [
        [
            "A man opens a door carefully.",
            "A man picks up a bottle from the table.",
            "A girl opens the fridge slowly.",
        ],
        [
            "A woman enters the kitchen.",
            "She fills a cup with water.",
            "She puts down a knife on the counter.",
        ],
    ]
    clause_roles = [
        [
            {"actor": "man", "action": "open", "object": "door", "state": "open"},
            {"actor": "man", "action": "pick_up", "object": "bottle", "state": "held"},
            {"actor": "girl", "action": "open", "object": "fridge", "state": "open"},
        ],
        [
            {"actor": "woman", "action": "enter", "object": "kitchen", "state": "inside"},
            {"actor": "woman", "action": "fill", "object": "cup", "state": "full"},
            {"actor": "woman", "action": "put_down", "object": "knife", "state": "resting"},
        ],
    ]

    for swap_type, expected_type in [
        ("actor_swap", "actor_swap"),
        ("object_swap", "object_swap"),
        ("state_swap", "state_swap"),
    ]:
        res = sample_entity_or_state_swap(
            ce,
            ws,
            rel,
            split_name="train_clean",
            swap_type=swap_type,
            clause_texts=clause_texts,
            clause_roles=clause_roles,
            donor_pool=donor_pool,
            donor_texts=donor_texts,
            donor_roles=donor_roles,
            generator=torch.Generator().manual_seed(7),
        )
        assert isinstance(res, EntityStateSwapResult)
        assert bool(res.valid_mask[0]) is True
        assert res.neg_types[0] == expected_type
        assert res.provenance[0] in {"donor_role_swap", "lexical_swap"}
        assert 0.55 <= float(res.donor_cos[0]) <= 0.88
        assert res.swapped_texts[0] != res.original_texts[0]
        # Exactly 1 clause modified in batch 0
        n_diff = int((~torch.isclose(res.clause_embs["sig400"][0], ce["sig400"][0]).all(dim=-1)).sum().item())
        assert n_diff == 1


def test_sample_entity_or_state_swap_embedding_proxy_band_strict() -> None:
    d = 16
    base = torch.eye(d)[:2].unsqueeze(0)  # (1, 2, d)
    # Donor 0 too similar (cos=0.98 > 0.88), Donor 1 too dissimilar (cos=0.10 < 0.55)
    ortho = torch.eye(d)[10]
    too_close = torch.nn.functional.normalize(0.98 * base[0, 0] + 0.20 * ortho, dim=-1)
    too_far = torch.nn.functional.normalize(0.10 * base[0, 0] + 0.99 * ortho, dim=-1)
    in_band = torch.nn.functional.normalize(0.72 * base[0, 0] + 0.69 * ortho, dim=-1)

    ws = torch.tensor([[0.5, 0.5]])
    rel = torch.tensor([[0, 1]])

    res_empty = sample_entity_or_state_swap(
        {"sig400": base},
        ws,
        rel,
        split_name="train_clean",
        swap_type="actor_swap",
        donor_pool={"sig400": torch.stack([too_close, too_far], dim=0)},
        cos_low=0.55,
        cos_high=0.88,
    )
    assert bool(res_empty.valid_mask[0]) is False
    assert res_empty.provenance[0] == "none"

    res_ok = sample_entity_or_state_swap(
        {"sig400": base},
        ws,
        rel,
        split_name="train_clean",
        swap_type="object_swap",
        donor_pool={"sig400": torch.stack([too_close, too_far, in_band], dim=0)},
        cos_low=0.55,
        cos_high=0.88,
    )
    assert bool(res_ok.valid_mask[0]) is True
    assert res_ok.neg_types[0] == "object_swap"
    assert res_ok.provenance[0] == "embedding_proxy"
    assert 0.55 <= float(res_ok.donor_cos[0]) <= 0.88


def test_build_train_clean_counterfactual_pairs_all_four_axes() -> None:
    records = [
        {
            "query_id": "q1",
            "video_id": "v1",
            "source_group_id": "v1",
            "events": [
                {"clause_id": "e0", "start_sec": 0.0, "end_sec": 4.0, "text": "A man opens a bottle on the table."},
                {"clause_id": "e1", "start_sec": 5.0, "end_sec": 9.0, "text": "He picks up a cup and fills it with water."},
                {"clause_id": "e2", "start_sec": 10.0, "end_sec": 14.0, "text": "The woman enters the kitchen and closes a door."},
            ],
        },
        {
            "query_id": "q2",
            "video_id": "v2",
            "source_group_id": "v2",
            "events": [
                {"clause_id": "e0", "start_sec": 0.0, "end_sec": 8.0, "text": "People are playing with an apple."},
                {"clause_id": "e1", "start_sec": 2.0, "end_sec": 10.0, "text": "People are standing together."},  # overlaps!
            ],
        },
    ]
    report = build_train_clean_counterfactual_pairs(records, split_name="train_clean")
    assert report["split_name"] == "train_clean"
    assert report["n_records"] == 2
    assert report["n_events"] == 5
    counts = report["counts"]
    assert counts["actor_swap"] >= 2
    assert counts["object_swap"] >= 2
    assert counts["state_swap"] >= 3  # opens->closes, picks up->puts down, fills->empties, enters->exits, closes->opens
    assert counts["order_swap"] >= 1  # q1 has disjoint pairs; q2 overlaps so NO order_swap for q2

    q2_orders = [p for p in report["pairs"] if p["query_id"] == "q2" and p["neg_type"] == "order_swap"]
    assert len(q2_orders) == 0

    for p in report["pairs"]:
        assert p["neg_type"] in {"actor_swap", "object_swap", "state_swap", "order_swap"}
        assert p["original_text"] != p["counterfactual_text"]
        assert p["is_proxy"] is False
        assert p["provenance"] in {"lexical_swap", "temporal_disjoint_swap"}

    # Check plural agreement preserved for "People are"
    q2_actors = [p for p in report["pairs"] if p["query_id"] == "q2" and p["neg_type"] == "actor_swap"]
    assert len(q2_actors) >= 1
    assert not q2_actors[0]["counterfactual_text"].lower().startswith(("a man are", "a woman are", "a boy are", "a girl are"))


def test_lexical_swap_filters_filming_meta_and_false_state_senses() -> None:
    records = [
        {
            "query_id": "q_noise",
            "video_id": "v_noise",
            "source_group_id": "v_noise",
            "events": [
                {"clause_id": "e0", "start_sec": 0.0, "end_sec": 4.0, "text": "The girl smiles at the camera while walking."},
                {"clause_id": "e1", "start_sec": 5.0, "end_sec": 9.0, "text": "He stands close to the wall."},
                {"clause_id": "e2", "start_sec": 10.0, "end_sec": 14.0, "text": "They play music on the drums."},
                {"clause_id": "e3", "start_sec": 15.0, "end_sec": 19.0, "text": "The game is finished quickly."},
            ],
        }
    ]
    report = build_train_clean_counterfactual_pairs(records, split_name="train_clean")
    obj_rules = [p["swap_rule"] for p in report["pairs"] if p["neg_type"] == "object_swap"]
    state_rules = [p["swap_rule"] for p in report["pairs"] if p["neg_type"] == "state_swap"]
    actor_rules = [p["swap_rule"] for p in report["pairs"] if p["neg_type"] == "actor_swap"]
    assert not any("camera" in r for r in obj_rules)
    assert not any("drums" in r for r in obj_rules)
    assert not any(r.startswith("close->") for r in state_rules)
    assert not any("began" in r for r in state_rules)
    assert not any("->we" in r for r in actor_rules)


def test_chnm_margin_loss_supports_all_four_counterfactual_axes() -> None:
    pos = torch.tensor([1.2, 1.0, 0.9], requires_grad=True)
    negs = {
        "actor_swap": (torch.tensor([1.1, 0.5, 0.4], requires_grad=True), torch.tensor([True, True, False])),
        "object_swap": (torch.tensor([0.9, 0.8, 0.2], requires_grad=True), torch.tensor([True, False, True])),
        "state_swap": (torch.tensor([1.0, 0.9, 0.7], requires_grad=True), torch.tensor([False, True, True])),
        "order_swap": (torch.tensor([0.8, 0.7, 0.6], requires_grad=True), torch.tensor([True, True, True])),
    }
    loss = compute_chnm_margin_loss(pos, negs)
    loss.backward()
    assert torch.isfinite(loss)
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    for axis, (tensor, mask) in negs.items():
        assert tensor.grad is not None, f"missing grad for {axis}"
        assert torch.isfinite(tensor.grad).all(), f"non-finite grad for {axis}"
        assert float(tensor.grad[~mask].abs().sum()) == 0.0, f"masked grad leaked for {axis}"
        assert float(tensor.grad[mask].abs().sum()) > 0.0, f"zero active grad for {axis}"


def test_heterogeneous_backbone_dims_supported() -> None:
    """Real VIDENTRA backbones have heterogeneous dims (pe_bigg=1280, pe_l=1024, sig400=1152)."""
    torch.manual_seed(123)
    dims = {"pe_bigg": 1280, "pe_l": 1024, "sig400": 1152}
    ce = {}
    for bb, d in dims.items():
        b0 = torch.eye(d)[:3]
        b1 = 0.65 * b0 + (1.0 - 0.65**2) ** 0.5 * torch.eye(d)[3:6]
        ce[bb] = torch.stack([b0, b1], dim=0)
    ws = torch.full((2, 3), 1.0 / 3.0)
    rel = torch.tensor([[0, 1, 1], [0, 1, 1]])
    gt = torch.tensor([
        [[0.0, 0.2], [0.4, 0.6], [0.8, 1.0]],
        [[0.0, 0.2], [0.4, 0.6], [0.8, 1.0]],
    ])
    fe = {bb: torch.randn(2, 8, d) for bb, d in dims.items()}
    pts = torch.linspace(0.0, 10.0, 8).unsqueeze(0).expand(2, -1).clone()
    dur = torch.tensor([10.0, 10.0])

    p_ce, _, _, p_valid = sample_partial_chain_swap(ce, ws, rel, split_name="train_clean")
    assert bool(p_valid.all())
    for bb, d in dims.items():
        assert p_ce[bb].shape == (2, 3, d)

    o_ce, _, _, o_valid = sample_disjoint_order_swap(ce, ws, rel, gt, split_name="train_clean")
    assert bool(o_valid.all())
    for bb, d in dims.items():
        assert o_ce[bb].shape == (2, 3, d)

    r_ce, _, _, r_valid = sample_repeat_duplication(ce, ws, rel, split_name="train_clean")
    assert bool(r_valid.all())
    for bb, d in dims.items():
        assert r_ce[bb].shape == (2, 4, d)

    v_fe, _, v_valid = sample_video_reversal(fe, pts, dur, gt, ce, split_name="train_clean")
    assert bool(v_valid.all())
    for bb, d in dims.items():
        assert v_fe[bb].shape == (2, 8, d)

    e_res = sample_entity_or_state_swap(ce, ws, rel, split_name="train_clean", cos_low=0.55, cos_high=0.88)
    assert bool(e_res.valid_mask.all())
    for bb, d in dims.items():
        assert e_res.clause_embs[bb].shape == (2, 3, d)


def test_hcore7_query_conditioned_bilinear_state_delta_and_loss() -> None:
    """H-CORE-7: query-conditioned bilinear Pre->Post delta satisfies:
    (a) exact 0.0 interior dependence,
    (b) opposite signs under v_post <-> v_pre swap,
    (c) distinct q_state_dir directions for different query embeddings,
    (d) zero-init residual (alpha_state=0.0) for exact warm-start parity,
    (e) L_state_dir finite gradients pushing (+delta_v, q) > (-delta_v, q) and > (+delta_v, q_swap).
    """
    from videntra.localization.counterfactual_negatives import compute_state_dir_reversal_loss

    torch.manual_seed(7)
    d = 16
    tau = torch.linspace(0.05, 0.95, 10).unsqueeze(0).expand(2, -1).contiguous()
    v_seq = torch.zeros(2, 10, d)
    # Pre=[0.0,0.2), Interior=[0.2,0.8] (giant decoy!), Post=(0.8,1.0]
    v_seq[0, 0:2, 0] = 1.0
    v_seq[0, 2:8, 5] = 999.0
    v_seq[0, 8:10, 1] = 1.0
    v_seq[1, 0:2, 2] = 1.0
    v_seq[1, 2:8, 6] = -777.0
    v_seq[1, 8:10, 3] = 1.0
    spans = torch.tensor([[[0.20, 0.80]], [[0.20, 0.80]]])

    q_open = torch.randn(2, 1, d)
    q_close = -q_open.clone()

    head = IntraEventPrePostDelta(
        d_model=d, d_state=d, min_ctx=0.10, max_ctx=0.20, ctx_frac=0.30, state_mode="query_conditioned"
    )
    # (d) Zero-init residual scale alpha_state = 0.0
    assert float(head.alpha_state.detach().item()) == 0.0
    sc_open = head.score_bilinear(v_seq, spans, tau, clause_ctx=q_open)
    assert bool(sc_open["valid_mask"].all())
    assert float(sc_open["resid"].detach().abs().max()) == 0.0
    assert sc_open["q_dir"].shape == (2, 1, d)
    assert sc_open["v_delta"].shape == (2, 1, d)

    # (a) Exact 0.0 interior dependence
    v_alt = v_seq.clone()
    v_alt[:, 2:8, :] = 12345.0
    sc_alt = head.score_bilinear(v_alt, spans, tau, clause_ctx=q_open)
    torch.testing.assert_close(sc_open["v_delta"], sc_alt["v_delta"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(sc_open["state_cos"], sc_alt["state_cos"], atol=0.0, rtol=0.0)

    # (b) Opposite signs under v_post <-> v_pre swap (temporal reversal!)
    v_rev = torch.flip(v_seq, dims=[1])
    tau_rev = 1.0 - torch.flip(tau, dims=[1])
    spans_rev = torch.stack([1.0 - spans[..., 1], 1.0 - spans[..., 0]], dim=-1)
    sc_rev = head.score_bilinear(v_rev, spans_rev, tau_rev, clause_ctx=q_open)
    torch.testing.assert_close(sc_rev["v_delta"], -sc_open["v_delta"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(sc_rev["state_cos"], -sc_open["state_cos"], atol=1e-6, rtol=0.0)

    # (c) Distinct query embeddings produce distinct q_dir directions (antonyms negate!)
    sc_close = head.score_bilinear(v_seq, spans, tau, clause_ctx=q_close)
    assert not torch.allclose(sc_open["q_dir"], sc_close["q_dir"], atol=1e-4)
    torch.testing.assert_close(sc_close["q_dir"], -sc_open["q_dir"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(sc_close["state_cos"], -sc_open["state_cos"], atol=1e-6, rtol=0.0)

    # Verify non-zero alpha_state produces non-zero opposite residual
    with torch.no_grad():
        head.alpha_state.fill_(0.5)
    sc_on = head.score_bilinear(v_seq, spans, tau, clause_ctx=q_open)
    sc_on_rev = head.score_bilinear(v_rev, spans_rev, tau_rev, clause_ctx=q_open)
    torch.testing.assert_close(sc_on_rev["resid"], -sc_on["resid"], atol=1e-6, rtol=0.0)
    with torch.no_grad():
        head.alpha_state.zero_()

    # (e) L_state_dir gives finite non-zero gradients to W_t and W_v even when alpha_state == 0.0!
    head.zero_grad(set_to_none=True)
    sc_p = head.score_bilinear(v_seq, spans, tau, clause_ctx=q_open)
    q_dir_sw = head.compute_query_dir(q_close)
    loss_sd = compute_state_dir_reversal_loss(
        sc_p["q_dir"],
        sc_p["v_delta"],
        sc_p["valid_mask"],
        q_dir_swap=q_dir_sw,
        swap_valid_mask=torch.tensor([[True], [False]]),
    )
    assert torch.isfinite(loss_sd).item() and float(loss_sd.item()) > 0.0
    loss_sd.backward()
    assert head.q_proj.weight.grad is not None and torch.isfinite(head.q_proj.weight.grad).all()
    assert head.v_proj.weight.grad is not None and torch.isfinite(head.v_proj.weight.grad).all()
    assert float(head.q_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(head.v_proj.weight.grad.abs().sum().item()) > 0.0

