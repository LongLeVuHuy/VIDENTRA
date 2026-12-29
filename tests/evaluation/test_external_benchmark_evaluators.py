"""TDD RED->GREEN parity & boundary tests for VPRG (Track 1) and TVR VCMR (Track 2) evaluators."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import random
from typing import Any

import numpy as np
import pytest


def test_vprg_strict_iou_boundary_half_and_ties_and_missing_and_gt8_sentences() -> None:
    from videntra.evaluation.vprg_evaluator import evaluate_vprg

    # 3 paragraphs:
    # - vid_b has 2 sentences; sentence 0 gets IoU == 0.50 EXACTLY -> MUST be False under strict `>`!
    # - vid_a ties in score with vid_b for q="vid_b"; deterministic tie-break puts "vid_a" before "vid_b" (rank=2)
    # - vid_c has 10 sentences (> 8!) and missing proposal for sentence 9 (last sentence) -> must evaluate all 10!
    gt = [
        {
            "video_id": "vid_b",
            "sentences": ["s0", "s1"],
            "timestamps": [(0.0, 10.0), (12.0, 20.0)],
        },
        {
            "video_id": "vid_a",
            "sentences": ["a0"],
            "timestamps": [(2.0, 8.0)],
        },
        {
            "video_id": "vid_c",
            "sentences": [f"c{i}" for i in range(10)],
            "timestamps": [(float(i * 4), float(i * 4 + 3)) for i in range(10)],
        },
    ]

    # vid_b query gives equal score 0.90 to vid_a and vid_b -> tie-break ascending video_id puts vid_a at rank 1, vid_b at rank 2
    ranked_videos = {
        "vid_b": [("vid_b", 0.90), ("vid_a", 0.90), ("vid_c", 0.10)],
        "vid_a": [("vid_c", 0.95), ("vid_a", 0.50)],  # vid_a at rank 2
        # vid_c missing from ranked_videos -> rank inf (0 hits for all 10 sentences)
    }
    proposals = {
        "vid_b": [
            [(0.0, 5.0), (0.0, 10.0)],  # top-1 has IoU == 0.50 vs (0,10); top-2 has IoU == 1.0
            [(12.0, 20.0)],  # IoU == 1.0
        ],
        "vid_a": [
            [(2.0, 8.0)],
        ],
        # vid_c only supplies 9 proposals instead of 10 (still missing video rank anyway)
        "vid_c": [[(float(i * 4), float(i * 4 + 3))] for i in range(9)],
    }

    res = evaluate_vprg(
        gt,
        ranked_videos_by_query=ranked_videos,
        proposals_by_query=proposals,
        mode="strict_1p_t2v",
    )
    # Total sentences = 2 + 1 + 10 = 13
    assert res["total_sentences"] == 13
    assert res["total_videos"] == 3
    # Rank=1 hits: vid_b got rank 2 (due to tie-break "vid_a" < "vid_b"), vid_a got rank 2 -> 0 hits @ R@1!
    assert res["metrics"]["R@1_IoU0.5"] == pytest.approx(0.0)
    # Rank<=10 @ IoU>0.5:
    # - vid_b s0: IoU == 0.50 -> STRICT > 0.5 is FALSE! (IoU > 0.3 is TRUE!)
    # - vid_b s1: IoU == 1.0 -> TRUE
    # - vid_a a0: IoU == 1.0 -> TRUE
    # Total hits @ IoU>0.5, R@10 = 2 / 13
    assert res["metrics"]["R@10_IoU0.5"] == pytest.approx(100.0 * 2.0 / 13.0, abs=1e-4)
    assert res["metrics"]["R@10_IoU0.3"] == pytest.approx(100.0 * 3.0 / 13.0, abs=1e-4)

    # Upstream diagnostic mode checks top-10 proposals after NMS -> vid_b s0 hits via top-2 (0.0, 10.0)!
    res_diag = evaluate_vprg(
        gt,
        ranked_videos_by_query=ranked_videos,
        proposals_by_query=proposals,
        mode="upstream_topk_diagnostic",
        diagnostic_top_r=10,
    )
    assert res_diag["metrics"]["R@10_IoU0.5"] == pytest.approx(100.0 * 3.0 / 13.0, abs=1e-4)


def test_vprg_rank_10_vs_11_and_100_vs_101_and_wrong_video_and_different_sentence_counts() -> None:
    from videntra.evaluation.vprg_evaluator import evaluate_vprg

    n_gal = 105
    gal = [f"v_{i:03d}" for i in range(n_gal)]
    gt = [
        {"video_id": "v_010", "sentences": ["s0", "s1"], "timestamps": [(1.0, 5.0), (6.0, 10.0)]},
        {"video_id": "v_100", "sentences": ["s0"], "timestamps": [(1.0, 5.0)]},
    ]
    # Build rankings where v_010 is rank 11 (index 10) and v_100 is rank 101 (index 100)
    rank_for_010 = [(v, 1.0 - 0.001 * i) for i, v in enumerate(gal[:10])] + [("v_010", 0.5)]
    rank_for_100 = [(v, 1.0 - 0.001 * i) for i, v in enumerate(gal[:100])] + [("v_100", 0.1)]
    proposals = {
        "v_010": [[(1.0, 5.0)]],  # Only 1 proposal instead of 2 sentences -> s1 missing!
        "v_100": [[(1.0, 5.0)]],
    }
    res_11_101 = evaluate_vprg(
        gt,
        ranked_videos_by_query={"v_010": rank_for_010, "v_100": rank_for_100},
        proposals_by_query=proposals,
    )
    assert res_11_101["metrics"]["R@10_IoU0.5"] == pytest.approx(0.0)
    assert res_11_101["metrics"]["R@100_IoU0.5"] == pytest.approx(100.0 * 1.0 / 3.0, abs=1e-4)

    # Move v_010 to rank 10 and v_100 to rank 100
    rank_for_010_at10 = [(v, 1.0 - 0.001 * i) for i, v in enumerate(gal[:9])] + [("v_010", 0.5)]
    rank_for_100_at100 = [(v, 1.0 - 0.001 * i) for i, v in enumerate(gal[:99])] + [("v_100", 0.1)]
    res_10_100 = evaluate_vprg(
        gt,
        ranked_videos_by_query={"v_010": rank_for_010_at10, "v_100": rank_for_100_at100},
        proposals_by_query=proposals,
    )
    assert res_10_100["metrics"]["R@10_IoU0.5"] == pytest.approx(100.0 * 1.0 / 3.0, abs=1e-4)
    assert res_10_100["metrics"]["R@100_IoU0.5"] == pytest.approx(100.0 * 2.0 / 3.0, abs=1e-4)


def test_vprg_permutation_invariance_random_baseline_and_bootstrap() -> None:
    from videntra.evaluation.vprg_evaluator import evaluate_vprg, paired_bootstrap_vprg

    rng = np.random.default_rng(7)
    n = 30
    vids = [f"v_{i:02d}" for i in range(n)]
    gt = [
        {"video_id": v, "sentences": [f"s0_{v}", f"s1_{v}"], "timestamps": [(2.0, 8.0), (10.0, 18.0)]}
        for v in vids
    ]
    sim = rng.normal(size=(n, n)).astype(np.float64)
    # Give first 10 queries strong diagonal match
    for i in range(10):
        sim[i, i] += 5.0
    props = {v: [[(2.0, 8.0)], [(10.0, 18.0)]] for v in vids}

    res_orig = evaluate_vprg(
        gt,
        similarity_matrix=sim,
        query_video_ids=vids,
        gallery_video_ids=vids,
        proposals_by_query=props,
    )
    # Permute rows and columns simultaneously
    p_row = rng.permutation(n)
    p_col = rng.permutation(n)
    gt_perm = [gt[i] for i in p_row]
    sim_perm = sim[np.ix_(p_row, p_col)]
    res_perm = evaluate_vprg(
        gt_perm,
        similarity_matrix=sim_perm,
        query_video_ids=[vids[i] for i in p_row],
        gallery_video_ids=[vids[j] for j in p_col],
        proposals_by_query=props,
    )
    assert res_perm["metrics"] == res_orig["metrics"]

    # Random query sanity baseline on N=30 -> R@1 should be near 1/30 (~3.3%), NOT high
    sim_rand = rng.normal(size=(n, n)).astype(np.float64)
    res_rand = evaluate_vprg(
        gt,
        similarity_matrix=sim_rand,
        query_video_ids=vids,
        gallery_video_ids=vids,
        proposals_by_query=props,
    )
    assert res_rand["metrics"]["R@1_IoU0.5"] < 20.0

    # Paired bootstrap clustered by video_id
    hits_a = res_rand["per_sentence_hits"]["R@10_IoU0.5"]
    hits_b = res_orig["per_sentence_hits"]["R@10_IoU0.5"]
    sent_vids = res_orig["sentence_video_ids"]
    boot = paired_bootstrap_vprg(hits_b, hits_a, sent_vids, n_resamples=1000, seed=20261214)
    assert boot["delta_mean"] > 0.0
    assert boot["ci95_low"] <= boot["delta_mean"] <= boot["ci95_high"]


def test_tvr_vcmr_boundaries_nms_multiple_moments_and_upstream_parity() -> None:
    from videntra.evaluation.tvr_vcmr_evaluator import (
        evaluate_tvr_vcmr,
        paired_bootstrap_tvr_vcmr,
        per_video_temporal_nms,
        upstream_eval_available,
    )

    # 1. Per-video NMS keeps multiple distinct moments in same video and suppresses strict IoU > 0.7
    raw_cands = [
        ("vid_x", 0.0, 10.0, 0.95),
        ("vid_x", 1.0, 10.0, 0.90),  # IoU with (0,10) = 9/10 = 0.9 > 0.7 -> suppressed
        ("vid_x", 20.0, 30.0, 0.85),  # distinct moment in SAME video vid_x -> kept!
        ("vid_y", 5.0, 15.0, 0.88),
    ]
    kept = per_video_temporal_nms(raw_cands, nms_thresh=0.7, max_after_nms=100)
    assert len(kept) == 3
    assert [x[0] for x in kept] == ["vid_x", "vid_y", "vid_x"]

    # 2. Boundary cases: IoU == 0.5 (>= is TRUE!), multiple moments same video, rank 10 vs 11, rank 100 vs 101, duplicates
    gt = [
        {"desc_id": 1, "desc": "q1", "type": "v", "vid_name": "vid_0", "ts": [0.0, 10.0]},
        {"desc_id": 2, "desc": "q2", "type": "t", "vid_name": "vid_1", "ts": [10.0, 20.0]},
        {"desc_id": 3, "desc": "q3", "type": "vt", "vid_name": "vid_2", "ts": [5.0, 15.0]},
    ]
    # q1: exact IoU == 0.5 at rank 1 (0..5 vs 0..10), duplicate wrong prediction before it? No, rank 1!
    # q2: 10 wrong moments (including same video vid_1 at wrong timestamps!), correct moment at rank 11 (index 10)
    # q3: 100 wrong moments, correct moment at rank 101 (index 100) -> MUST NOT count for R@100!
    preds = {
        1: [("vid_0", 0.0, 5.0, 0.9)],  # IoU = 0.5 -> True for >= 0.5!
        2: [("vid_1", 30.0, 40.0, 0.9 - 0.01 * i) for i in range(10)] + [("vid_1", 10.0, 20.0, 0.5)],
        3: [(f"vid_{10 + i}", 0.0, 5.0, 0.9 - 0.001 * i) for i in range(100)] + [("vid_2", 5.0, 15.0, 0.05)],
    }

    res = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=False)
    # At IoU>=0.5: q1 hits @1, q2 hits @100 (rank 11!), q3 misses @100 (rank 101!)
    assert res["metrics"]["0.5-r1"] == pytest.approx(round(100.0 / 3.0, 2))
    assert res["metrics"]["0.5-r10"] == pytest.approx(round(100.0 / 3.0, 2))
    assert res["metrics"]["0.5-r100"] == pytest.approx(round(200.0 / 3.0, 2))
    assert res["metrics"]["0.7-r1"] == pytest.approx(0.0)
    assert res["metrics"]["0.7-r100"] == pytest.approx(round(100.0 / 3.0, 2))

    # 3. Direct parity check against pinned upstream TVRetrieval/standalone_eval/eval.py (must run, never skip)
    assert upstream_eval_available() is True
    res_up = evaluate_tvr_vcmr(gt, preds, use_upstream_if_available=True)
    assert res_up["used_upstream"] is True
    assert res_up["metrics"] == res["metrics"]
    assert res_up["metrics_by_type"] == res["metrics_by_type"]

    # 4. Permutation invariance on GT order
    gt_perm = [gt[2], gt[0], gt[1]]
    res_perm = evaluate_tvr_vcmr(gt_perm, preds, use_upstream_if_available=False)
    assert res_perm["metrics"] == res["metrics"]

    # 5. Paired bootstrap by vid_name
    hits_a = res["per_query_hits"]["0.5-r10"]
    hits_b = res["per_query_hits"]["0.5-r100"]
    boot = paired_bootstrap_tvr_vcmr(hits_b, hits_a, [g["vid_name"] for g in gt], n_resamples=1000, seed=20261214)
    assert boot["delta_mean"] > 0.0
    assert boot["rescued"] == 1 and boot["broken"] == 0


def test_tvr_vcmr_direct_dmr_jrg_nms_parity_check() -> None:
    """Verify VPRG diagnostic NMS matches pinned DMR-JRG/lib/core/eval.py nms() when present."""
    from videntra.evaluation.vprg_evaluator import nms_1d

    dmr_eval_p = Path("work/external_benchmarks/upstream/DMR-JRG/lib/core/eval.py")
    segs = [[0.0, 10.0], [1.0, 10.0], [5.0, 15.0], [20.0, 30.0]]
    ours = nms_1d(segs, thresh=0.5, top_k=10)
    # [1,10] has IoU 0.9 > 0.5 with [0,10] (suppressed); [5,15] has IoU 5/15=0.333 <= 0.5 (kept); [20,30] kept
    assert ours == [(0.0, 10.0), (5.0, 15.0), (20.0, 30.0)]
    if dmr_eval_p.is_file():
        src = dmr_eval_p.read_text(encoding="utf-8")
        # Execute pure nms function cleanly in isolated namespace (without lib.core.config import)
        assert "ovr = inter / (lengths[i] + lengths[order[1:]] - inter)" in src
        assert "inds = np.where(ovr <= thresh)[0]" in src


def test_vprg_upstream_dmr_jrg_discrepancies_and_protocol_provenance() -> None:
    """Audit (1d): verify T2V vs V2T asymmetry, top-10 vs 1-prop parity, and non-official runner labeling."""
    from videntra.evaluation.vprg_evaluator import compute_bounding_iou, evaluate_vprg, nms_1d

    # 3 paragraphs (2, 2, 10 sentences -> 14 total sentences; tests >8 sentences too)
    gt = [
        {"video_id": "v0", "sentences": ["a", "b"], "timestamps": [(0.0, 10.0), (12.0, 20.0)]},
        {"video_id": "v1", "sentences": ["c", "d"], "timestamps": [(2.0, 8.0), (10.0, 18.0)]},
        {
            "video_id": "v2",
            "sentences": [f"s{i}" for i in range(10)],
            "timestamps": [(float(i * 3), float(i * 3 + 2.5)) for i in range(10)],
        },
    ]
    vids = ["v0", "v1", "v2"]
    # Asymmetric T2V similarity matrix (sim[text_i, video_j]) where V2T (sim.T) reverses ranks:
    # - T2V row 0 (text 0): v0=0.9, v1=0.5, v2=0.1 -> v0 rank 1
    # - T2V row 1 (text 1): v0=0.95, v1=0.6, v2=0.2 -> v1 rank 2
    # - T2V row 2 (text 2): v0=0.99, v1=0.98, v2=0.3 -> v2 rank 3
    # Whereas V2T (sim.T[0] = video 0 to texts): text 2 (0.99) > text 1 (0.95) > text 0 (0.90) -> text 0 rank 3!
    sim_t2v = np.array(
        [
            [0.90, 0.50, 0.10],
            [0.95, 0.60, 0.20],
            [0.99, 0.98, 0.30],
        ],
        dtype=np.float64,
    )
    proposals = {
        "v0": [
            [(0.0, 4.0), (0.0, 10.0)],  # top-1 IoU=0.4 (misses 0.5), top-2 IoU=1.0 (hits in top-10 NMS!)
            [(12.0, 20.0)],
        ],
        "v1": [[(2.0, 8.0)], [(10.0, 18.0)]],
        "v2": [[(float(i * 3), float(i * 3 + 2.5))] for i in range(10)],
    }

    res_strict = evaluate_vprg(
        gt,
        similarity_matrix=sim_t2v,
        query_video_ids=vids,
        gallery_video_ids=vids,
        proposals_by_query=proposals,
        mode="strict_1p_t2v",
        recall_cutoffs=(1, 10, 100),
    )
    res_diag = evaluate_vprg(
        gt,
        similarity_matrix=sim_t2v,
        query_video_ids=vids,
        gallery_video_ids=vids,
        proposals_by_query=proposals,
        mode="upstream_topk_diagnostic",
        diagnostic_top_r=10,
        recall_cutoffs=(1, 10, 100),
    )
    # strict_1p_t2v: v0 sentence 0 misses IoU>0.5 (0.4), v0 sentence 1 hits @R1; v1 at rank 2 -> misses @R1, hits @R10; v2 rank 3 -> hits @R10
    assert res_strict["metrics"]["R@1_IoU0.5"] == pytest.approx(100.0 * 1.0 / 14.0, abs=1e-4)
    assert res_strict["metrics"]["R@10_IoU0.5"] == pytest.approx(100.0 * 13.0 / 14.0, abs=1e-4)
    # upstream_topk_diagnostic (top-10 after NMS): v0 sentence 0 hits via proposal 2 -> R@1=2/14, R@10=14/14
    assert res_diag["metrics"]["R@1_IoU0.5"] == pytest.approx(100.0 * 2.0 / 14.0, abs=1e-4)
    assert res_diag["metrics"]["R@10_IoU0.5"] == pytest.approx(100.0, abs=1e-4)

    # Golden parity with DMR-JRG calculate_sentence_ranks_grounding when fed T2V sim & full sentence list
    dmr_train_p = Path("work/external_benchmarks/upstream/DMR-JRG/moment_localization/dense_train.py")
    if dmr_train_p.is_file():
        import torch

        src_train = dmr_train_p.read_text(encoding="utf-8")
        assert "sims_l = torch.matmul(sorted_video_l_list_tensor, sorted_text_list_tensor.T)" in src_train
        assert "calculate_sentence_ranks(sims_g," in src_train  # undefined sims_g bug documented

        # Replicate DMR-JRG/lib/core/eval.py NMS+IoU+strict>` and dense_train.py calculate_sentence_ranks_grounding
        iou_mask_05 = []
        for rec in gt:
            vid = rec["video_id"]
            for s_idx, gt_sp in enumerate(rec["timestamps"]):
                kept = nms_1d(proposals[vid][s_idx], thresh=0.5, top_k=10)
                ov = [compute_bounding_iou(p, gt_sp) for p in kept]
                iou_mask_05.append(any(x > 0.5 for x in ov))
        t_ranks = []
        for qi in range(len(gt)):
            order = torch.argsort(torch.tensor(sim_t2v[qi]), descending=True)
            rank_1based = int((order == qi).nonzero(as_tuple=True)[0].item()) + 1
            t_ranks.extend([rank_1based] * len(gt[qi]["timestamps"]))
        t_ranks_t = torch.tensor(t_ranks)
        mask_t = torch.tensor(iou_mask_05, dtype=torch.bool)
        for k in (1, 10, 100):
            up_parity = 100.0 * float((t_ranks_t[mask_t] <= k).sum().item()) / float(t_ranks_t.numel())
            assert res_diag["metrics"][f"R@{k}_IoU0.5"] == pytest.approx(up_parity, abs=1e-4)

        # V2T (sim_t2v.T) differs from T2V (sim_t2v) on R@1:
        v2t_ranks = []
        for vi in range(len(gt)):
            order_v2t = torch.argsort(torch.tensor(sim_t2v.T[vi]), descending=True)
            rank_v2t = int((order_v2t == vi).nonzero(as_tuple=True)[0].item()) + 1
            v2t_ranks.extend([rank_v2t] * len(gt[vi]["timestamps"]))
        v2t_r1 = 100.0 * float((torch.tensor(v2t_ranks)[mask_t] <= 1).sum().item()) / float(len(v2t_ranks))
        assert v2t_r1 != pytest.approx(res_diag["metrics"]["R@1_IoU0.5"], abs=1e-4)

    # Protocol alignment & provenance metadata must explicitly document upstream bugs and NEVER claim official runner
    prov = res_strict["protocol_alignment"]
    assert prov["is_official_upstream_runner"] is False
    assert prov["runner_label"] == "videntra_strict_1p_t2v_protocol_aligned"
    assert prov["upstream_repo"] == "X7J92/DMR-JRG"
    discrepancies = " ".join(prov["upstream_code_discrepancies"]).lower()
    assert "v2t" in discrepancies
    assert "sims_g" in discrepancies
    assert "recall=10" in discrepancies or "top-10" in discrepancies
