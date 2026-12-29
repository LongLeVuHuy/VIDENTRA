"""Fast GPU-resident training, GIRL-RL post-training, and evaluation for Axial `CrossModalVPGTransformer`.

Zero-Leakage Rules:
- Trains strictly on `train_clean` (`2,100` train_sub / `300` internal_val, disjoint `source_group_id`).
- Tunes hyperparameters / reranking strictly on `Tune` (`400q`).
- Never evaluates `Test` or `fresh_test`; evaluates `Valid-Confirm` ONLY when explicitly invoked.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.run_activitynet_grounder_upgrade import (
    DEFAULT_UPGRADE_SEED,
    _build_or_load_tune_query_bank,
    _compute_stage1_calibrated_rankings,
    _load_locked_stage1_hparams,
    _split_train_clean_internal,
)
from videntra.storage.feature_store import (
    load_dense128_frame_data as _load_dense128_frame_data,
    load_split_feature_store as _load_split_feature_store,
)
from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    evaluate_activitynet_full_chain,
)
from videntra.localization.vpg_transformer import (
    RELATION_TO_ID,
    CrossModalVPGTransformer,
    JointVPGTransformerGrounder,
    compute_1d_giou_loss,
    compute_1d_wasserstein_distance,
    compute_asymmetric_duration_loss,
    compute_attention_alignment_loss,
    compute_boundary_focal_distribution_loss,
    compute_center_regression_loss,
    compute_order_margin_loss,
    compute_short_event_boundary_iou_loss,
    compute_strict_disjoint_order_loss,
    compute_temporal_wasserstein_reward,
    compute_worst_clause_chain_loss,
    enforce_monotonic_start_order,
    load_vpg_checkpoint,
    save_vpg_checkpoint,
)
from videntra.retrieval.alignment import _solve_pairwise_soft_dp, _voronoi_frame_edges

BACKBONE_DIMS_3BB: dict[str, int] = {
    "pe_bigg": 1280,
    "pe_l": 1024,
    "sig400": 1152,
}


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _build_query_records(
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build lightweight CPU records referencing `store` arrays."""
    fdata = store["frame_data"]
    tmap = store["text_str_to_idx"]
    tvecs = store["text_vecs"]
    records: list[dict[str, Any]] = []

    for r in manifest["activitynet"]["records"]:
        if r.get("task_kind") != "captions" or r.get("annotation_source") == "val_2":
            continue
        vid = str(r["video_id"])
        fkey = f"full::{vid}"
        if fkey not in fdata:
            continue
        fd = fdata[fkey]
        ts = np.asarray(fd["pts_sec"], dtype=np.float32)
        if len(ts) < 8:
            continue
        evs = list(r["events"])
        if len(evs) < 2:
            continue
        etxts = [str(ev["text"]).strip() for ev in evs]
        if not all(t in tmap for t in etxts):
            continue
        t_idxs = [int(tmap[t]) for t in etxts]
        dur = max(1.0, float(r["duration_sec"]), float(fd.get("duration", 0.0)), float(ts[-1]))
        gt_spans = np.array(
            [
                [
                    np.clip(float(ev["start_sec"]) / dur, 0.0, 0.99),
                    np.clip(max(float(ev["start_sec"]) + 0.1, float(ev["end_sec"])) / dur, 0.01, 1.0),
                ]
                for ev in evs
            ],
            dtype=np.float32,
        )
        word_counts = np.array([max(1.0, float(len(t.split()))) for t in etxts], dtype=np.float32)
        word_shares = word_counts / max(1.0, float(word_counts.sum()))
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        rel_ids = np.array([RELATION_TO_ID.get(rel, 1) for rel in rels], dtype=np.int64)

        records.append({
            "query_id": str(r["query_id"]),
            "video_id": vid,
            "duration_sec": dur,
            "pts_sec": ts,
            "frame_embs": {b: np.asarray(fd[b], dtype=np.float16) for b in BACKBONE_DIMS_3BB},
            "clause_embs": {b: np.asarray(tvecs[b][t_idxs], dtype=np.float16) for b in BACKBONE_DIMS_3BB},
            "gt_spans_norm": gt_spans,
            "gt_events": evs,
            "word_shares": word_shares,
            "rel_ids": rel_ids,
            "k_ev": len(evs),
        })
    return records


def _pack_gpu_buckets(
    records: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    store_on_cpu: bool = False,
) -> dict[int, dict[str, Any]]:
    """Pre-pack fixed-K buckets into GPU float16 or pageable CPU float16 tensors for large 9.2K-video scaling."""
    by_k: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_k.setdefault(int(r["k_ev"]), []).append(r)

    target_dev = torch.device("cpu") if store_on_cpu else device

    def _to_store(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=target_dev)

    packed: dict[int, dict[str, Any]] = {}
    for k_ev, items in by_k.items():
        m_min = min(len(it["pts_sec"]) for it in items)
        pts_t = _to_store(torch.from_numpy(np.stack([it["pts_sec"][:m_min] for it in items], axis=0)).to(dtype=torch.float32))
        dur_t = _to_store(torch.tensor([it["duration_sec"] for it in items], dtype=torch.float32))
        gt_t = _to_store(torch.from_numpy(np.stack([it["gt_spans_norm"] for it in items], axis=0)).to(dtype=torch.float32))
        ws_t = _to_store(torch.from_numpy(np.stack([it["word_shares"] for it in items], axis=0)).to(dtype=torch.float32))
        rel_t = _to_store(torch.from_numpy(np.stack([it["rel_ids"] for it in items], axis=0)).to(dtype=torch.long))
        frame_embs = {
            b: _to_store(torch.from_numpy(np.stack([it["frame_embs"][b][:m_min] for it in items], axis=0)).to(dtype=torch.float16))
            for b in BACKBONE_DIMS_3BB
        }
        clause_embs = {
            b: _to_store(torch.from_numpy(np.stack([it["clause_embs"][b] for it in items], axis=0)).to(dtype=torch.float16))
            for b in BACKBONE_DIMS_3BB
        }
        packed[k_ev] = {
            "count": len(items),
            "k_ev": k_ev,
            "m_v": m_min,
            "pts_sec": pts_t,
            "duration_sec": dur_t,
            "gt_spans": gt_t,
            "word_shares": ws_t,
            "rel_ids": rel_t,
            "frame_embs": frame_embs,
            "clause_embs": clause_embs,
            "items": items,
        }
    return packed


def _slice_gpu_batch(
    bk: Mapping[str, Any],
    idx: torch.Tensor,
    *,
    rng: np.random.Generator | None = None,
    augment: bool = False,
    multi_res_128: bool = False,
    target_device: torch.device | None = None,
) -> dict[str, Any]:
    """Slice a GPU or CPU bucket once on dim-0, then apply temporal subsampling + noise on device."""
    b_sz = int(idx.shape[0])
    m_v = int(bk["m_v"])
    k_ev = int(bk["k_ev"])
    store_dev = bk["pts_sec"].device
    device = target_device if target_device is not None else store_dev
    idx_s = idx.to(device=store_dev, dtype=torch.long)
    nb = bool(store_dev.type == "cpu" and device.type == "cuda")
    fe_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    pts_b = torch.index_select(bk["pts_sec"], 0, idx_s).to(device=device, non_blocking=nb)
    fe_b = {
        b: torch.index_select(bk["frame_embs"][b], 0, idx_s).to(device=device, dtype=fe_dtype, non_blocking=nb)
        for b in BACKBONE_DIMS_3BB
    }
    ce_b = {
        b: torch.index_select(bk["clause_embs"][b], 0, idx_s).to(device=device, dtype=fe_dtype, non_blocking=nb)
        for b in BACKBONE_DIMS_3BB
    }

    if augment and multi_res_128 and rng is not None and m_v >= 40 and rng.random() < 0.35:
        m_up = int(rng.choice([64, 96, 128] if k_ev <= 4 else [64, 96]))
        pos = torch.linspace(0.0, float(m_v - 1), m_up, device=device, dtype=torch.float32)
        i0 = pos.floor().long()
        i1 = torch.clamp(i0 + 1, max=m_v - 1)
        w_pts = (pos - i0.float()).view(1, m_up)
        pts_b = pts_b[:, i0] * (1.0 - w_pts) + pts_b[:, i1] * w_pts
        w_emb = w_pts.to(dtype=fe_dtype).unsqueeze(-1)
        fe_b = {
            b: F.normalize(v[:, i0] * (1.0 - w_emb) + v[:, i1] * w_emb, dim=-1)
            for b, v in fe_b.items()
        }
    elif augment and rng is not None and m_v >= 40 and rng.random() < 0.70:
        m_sub = int(rng.integers(max(36, int(m_v * 0.75)), m_v + 1))
        pick_np = np.sort(rng.choice(m_v, size=m_sub, replace=False))
        pick_d = torch.from_numpy(pick_np).to(device=device, dtype=torch.long)
        pts_b = torch.index_select(pts_b, 1, pick_d)
        fe_b = {b: torch.index_select(v, 1, pick_d) for b, v in fe_b.items()}

    if augment:
        for b in BACKBONE_DIMS_3BB:
            fe_b[b] = F.normalize(fe_b[b] + 0.025 * torch.randn_like(fe_b[b]), dim=-1)
            ce_b[b] = F.normalize(ce_b[b] + 0.025 * torch.randn_like(ce_b[b]), dim=-1)

    bb_drop_mask = None
    if augment and rng is not None and rng.random() < 0.15:
        mask_np = np.ones((b_sz, len(BACKBONE_DIMS_3BB)), dtype=np.float32)
        for i in range(b_sz):
            if rng.random() < 0.30:
                mask_np[i, int(rng.integers(0, len(BACKBONE_DIMS_3BB)))] = 0.0
        bb_drop_mask = torch.from_numpy(mask_np).to(device)

    return {
        "frame_embs": fe_b,
        "clause_embs": ce_b,
        "pts_sec": pts_b,
        "duration_sec": torch.index_select(bk["duration_sec"], 0, idx_s).to(device=device, non_blocking=nb),
        "gt_spans": torch.index_select(bk["gt_spans"], 0, idx_s).to(device=device, non_blocking=nb),
        "word_shares": torch.index_select(bk["word_shares"], 0, idx_s).to(device=device, non_blocking=nb),
        "rel_ids": torch.index_select(bk["rel_ids"], 0, idx_s).to(device=device, non_blocking=nb),
        "backbone_drop_mask": bb_drop_mask,
        "k_weight": float(np.sqrt(float(k_ev) / 3.0)),
    }


def _compute_2d_gt_iou(tau: torch.Tensor, gt_spans: torch.Tensor, ta: torch.Tensor, tb: torch.Tensor) -> torch.Tensor:
    """Vectorized ground-truth tIoU for upper-triangular spans `(B, K, S)` on GPU."""
    b_sz, m_v = tau.shape
    mids = 0.5 * (tau[:, :-1] + tau[:, 1:])
    le = torch.cat([torch.zeros((b_sz, 1), device=tau.device, dtype=tau.dtype), mids], dim=1)
    re = torch.cat([mids, torch.ones((b_sz, 1), device=tau.device, dtype=tau.dtype)], dim=1)

    sa = le[:, ta].unsqueeze(1)  # (B, 1, S)
    eb = re[:, tb].unsqueeze(1)  # (B, 1, S)
    gs = gt_spans[..., 0:1]      # (B, K, 1)
    ge = gt_spans[..., 1:2]      # (B, K, 1)

    inter = torch.clamp(torch.minimum(eb, ge) - torch.maximum(sa, gs), min=0.0)
    union = torch.clamp((eb - sa) + (ge - gs) - inter, min=1e-6)
    return inter / union


@torch.no_grad()
def _evaluate_packed_buckets(
    model: CrossModalVPGTransformer,
    buckets: Mapping[int, Mapping[str, Any]],
    *,
    device: torch.device,
    apply_order_projection: bool = True,
    max_queries: int | None = None,
) -> dict[str, float]:
    """Evaluate packed GPU buckets using exact evaluator rules."""
    model.eval()
    chain_hits = 0
    total_q = 0
    ev_hits = 0
    ev_tot = 0
    dur_ratios: list[float] = []
    k3_hits, k3_tot = 0, 0
    k4_hits, k4_tot = 0, 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for k_ev, bk in buckets.items():
        n_bk = int(bk["count"])
        for st in range(0, n_bk, 64):
            if max_queries is not None and total_q >= max_queries:
                break
            en = min(n_bk, st + 64)
            idx = torch.arange(st, en, dtype=torch.long)
            batch = _slice_gpu_batch(bk, idx, augment=False, target_device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    frame_embs=batch["frame_embs"],
                    clause_embs=batch["clause_embs"],
                    pts_sec=batch["pts_sec"],
                    duration_sec=batch["duration_sec"],
                    word_shares=batch["word_shares"],
                    rel_ids=batch["rel_ids"],
                )
            preds_np = out["pred_spans"].float().cpu().numpy().astype(np.float64)
            for i in range(en - st):
                it = bk["items"][st + i]
                dur = float(it["duration_sec"])
                sp_sec = preds_np[i] * dur
                if apply_order_projection:
                    sp_sec = enforce_monotonic_start_order(sp_sec, dur)
                gt_evs = it["gt_events"]
                order_pairs = _extract_gt_strict_order_pairs(gt_evs)
                pred_dicts = [
                    {
                        "clause_id": str(gt_evs[k]["clause_id"]),
                        "start_sec": float(sp_sec[k, 0]),
                        "end_sec": float(sp_sec[k, 1]),
                        "status": "supported",
                    }
                    for k in range(k_ev)
                ]
                ok, m_cnt, _ = _check_candidate_full_chain(
                    gt_evs, order_pairs, pred_dicts, tiou_threshold=0.5
                )
                total_q += 1
                ev_tot += k_ev
                ev_hits += m_cnt
                if ok:
                    chain_hits += 1
                if k_ev == 3:
                    k3_tot += 1
                    k3_hits += int(ok)
                elif k_ev >= 4:
                    k4_tot += 1
                    k4_hits += int(ok)
                for k in range(k_ev):
                    gd = max(0.1, float(gt_evs[k]["end_sec"]) - float(gt_evs[k]["start_sec"]))
                    pd = max(0.1, float(sp_sec[k, 1] - sp_sec[k, 0]))
                    dur_ratios.append(pd / gd)

    return {
        "val_chain_hit_at_1": round(chain_hits / max(1, total_q), 6),
        "val_per_event_tiou_05": round(ev_hits / max(1, ev_tot), 6),
        "val_k3_hit_at_1": round(k3_hits / max(1, k3_tot), 6),
        "val_k4_hit_at_1": round(k4_hits / max(1, k4_tot), 6),
        "val_dur_ratio_median": round(float(np.median(dur_ratios)) if dur_ratios else 1.0, 4),
    }


def _train_single_seed(
    seed: int,
    tr_buckets: Mapping[int, Mapping[str, Any]],
    va_buckets: Mapping[int, Mapping[str, Any]],
    out_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    d_model: int,
    d_grid: int,
    n_heads: int,
    n_enc_layers: int,
    n_dec_layers: int,
    dropout: float,
    weight_decay: float,
    min_span_dur: float,
    adapter_bottleneck: int,
    peak_window_radius: int,
    use_relation_prior: bool = False,
    use_motion_tokens: bool = False,
    multi_res_128: bool = False,
    use_ccl: bool = False,
    ccl_weight: float = 0.35,
    ema_decay: float = 0.995,
    use_2d_aux: bool = False,
    bk_cap: int = 192,
    neg_every: int = 2,
    lr: float,
    device: torch.device,
    init_from_dir: Path | None = None,
    override_peak_radius: int | None = None,
    dur_loss_weight: float = 0.0,
    dur_w_over: float = 1.0,
    dur_w_under: float = 0.25,
    sharp_targets: bool = False,
    center_loss_weight: float = 0.0,
    short_iou_weight: float = 0.0,
    strict_order_weight: float = 0.0,
    boundary_focal_weight: float = 0.0,
    k4_chain_boost: float = 1.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    init_ckpt = (Path(init_from_dir) / f"vpg_transformer_s{seed}.pt") if init_from_dir is not None else None
    if init_ckpt is not None and init_ckpt.is_file():
        model = load_vpg_checkpoint(init_ckpt, device=device)
        if override_peak_radius is not None:
            model.peak_window_radius = int(override_peak_radius)
    else:
        eff_pr = int(override_peak_radius) if override_peak_radius is not None else int(peak_window_radius)
        model = CrossModalVPGTransformer(
            backbone_dims=BACKBONE_DIMS_3BB,
            d_model=d_model,
            d_grid=d_grid,
            n_heads=n_heads,
            n_enc_layers=n_enc_layers,
            n_dec_layers=n_dec_layers,
            dropout=dropout,
            min_span_dur=min_span_dur,
            adapter_bottleneck=adapter_bottleneck,
            peak_window_radius=eff_pr,
            use_relation_prior=use_relation_prior,
            use_motion_tokens=use_motion_tokens,
        ).to(device)
    ema_model: CrossModalVPGTransformer | None = None
    ema_params: list[torch.Tensor] = []
    cur_params: list[torch.Tensor] = []
    if use_ccl:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_params = list(ema_model.parameters())
        cur_params = list(model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best_score = -1e9
    best_report: dict[str, Any] = {}
    ckpt_path = out_dir / f"vpg_transformer_s{seed}.pt"

    for ep in range(epochs):
        model.train()
        batches: list[tuple[int, torch.Tensor]] = []
        for k_ev, bk in tr_buckets.items():
            eff_bs = max(8, min(batch_size, int(bk_cap) // max(1, k_ev)))
            perm = rng.permutation(int(bk["count"]))
            for st in range(0, len(perm), eff_bs):
                batches.append((k_ev, torch.from_numpy(perm[st : st + eff_bs]).to(dtype=torch.long)))
        b_ord = rng.permutation(len(batches))
        w_ccl_cur = float(ccl_weight) * min(1.0, max(0.0, float(ep - 1) / 4.0)) if (use_ccl and ep >= 2) else 0.0

        ep_loss = 0.0
        for step_i, bi in enumerate(b_ord):
            k_ev, idx = batches[int(bi)]
            batch = _slice_gpu_batch(
                tr_buckets[k_ev],
                idx,
                rng=rng,
                augment=True,
                multi_res_128=multi_res_128,
                target_device=device,
            )
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    frame_embs=batch["frame_embs"],
                    clause_embs=batch["clause_embs"],
                    pts_sec=batch["pts_sec"],
                    duration_sec=batch["duration_sec"],
                    word_shares=batch["word_shares"],
                    rel_ids=batch["rel_ids"],
                    backbone_drop_mask=batch["backbone_drop_mask"],
                )
                pred = out["pred_spans"].float()
                gt = batch["gt_spans"].float()
                tau_f = out["tau"].float()

                # Length-aware short-event weighting (LA-DETR)
                gt_durs = torch.clamp(gt[..., 1] - gt[..., 0], min=1e-4)
                ev_w = torch.where(gt_durs < 0.12, 1.5, 1.0)
                ev_w = ev_w / torch.clamp(ev_w.mean(), min=1e-4)
                l_l1 = (F.smooth_l1_loss(pred, gt, beta=0.02, reduction="none").mean(dim=-1) * ev_w).mean()
                ps_p, pe_p = pred[..., 0], pred[..., 1]
                gs_p, ge_p = gt[..., 0], gt[..., 1]
                inter_p = torch.clamp(torch.minimum(pe_p, ge_p) - torch.maximum(ps_p, gs_p), min=0.0)
                union_p = torch.clamp((pe_p - ps_p) + (ge_p - gs_p) - inter_p, min=1e-6)
                enc_p = torch.clamp(torch.maximum(pe_p, ge_p) - torch.minimum(ps_p, gs_p), min=1e-6)
                giou_p = (inter_p / union_p) - (enc_p - union_p) / enc_p
                l_giou = ((1.0 - giou_p) * ev_w).mean()

                l_chain = compute_worst_clause_chain_loss(pred, gt, tau=6.0)
                l_ord = compute_order_margin_loss(pred, gt, margin=0.0)
                l_att = compute_attention_alignment_loss(
                    [a.float() for a in out["attn_maps"]],
                    out.get("p_start_global", out["p_start"]).float(),
                    out.get("p_end_global", out["p_end"]).float(),
                    tau_f,
                    gt,
                    inside_logits=out["inside_logits"].float(),
                    sharp_targets=bool(sharp_targets),
                )
                loss = 1.2 * l_l1 + 2.0 * l_giou + 1.5 * l_chain + 0.8 * l_ord + 0.5 * l_att
                if float(dur_loss_weight) > 0.0:
                    l_dur = compute_asymmetric_duration_loss(
                        pred, gt, w_over=float(dur_w_over), w_under=float(dur_w_under)
                    )
                    loss = loss + float(dur_loss_weight) * l_dur
                if float(center_loss_weight) > 0.0:
                    loss = loss + float(center_loss_weight) * compute_center_regression_loss(pred, gt)
                if float(short_iou_weight) > 0.0:
                    loss = loss + float(short_iou_weight) * compute_short_event_boundary_iou_loss(pred, gt)
                if float(strict_order_weight) > 0.0:
                    loss = loss + float(strict_order_weight) * compute_strict_disjoint_order_loss(
                        pred, gt, rel_ids=batch["rel_ids"]
                    )
                if float(boundary_focal_weight) > 0.0:
                    loss = loss + float(boundary_focal_weight) * compute_boundary_focal_distribution_loss(
                        out.get("p_start_global", out["p_start"]).float(),
                        out.get("p_end_global", out["p_end"]).float(),
                        gt,
                        tau_f,
                    )

                for aux_sp in out["layer_spans"][:-1]:
                    a_f = aux_sp.float()
                    a_giou, _ = compute_1d_giou_loss(a_f, gt)
                    a_l1 = F.smooth_l1_loss(a_f, gt, beta=0.02)
                    loss = loss + 0.25 * (a_l1 + 1.5 * a_giou)
                    if float(dur_loss_weight) > 0.0:
                        a_dur = compute_asymmetric_duration_loss(
                            a_f, gt, w_over=float(dur_w_over), w_under=float(dur_w_under)
                        )
                        loss = loss + 0.25 * float(dur_loss_weight) * a_dur

                if use_2d_aux:
                    # Auxiliary 2D span supervision for Hybrid Axial-VPG + DP
                    tiou_2d, p05_2d, ta, tb = model.predict_2d_span_maps(out["grid"], out["tau"])
                    y_iou_2d = _compute_2d_gt_iou(tau_f, gt, ta, tb)
                    y_p05_2d = (y_iou_2d >= 0.5).float()
                    l_2d = F.binary_cross_entropy_with_logits(tiou_2d.float(), y_iou_2d) + 0.4 * F.binary_cross_entropy_with_logits(
                        p05_2d.float(), y_p05_2d, pos_weight=torch.tensor(4.0, device=device)
                    )
                    loss = loss + 0.35 * l_2d

                # DMR-JRG positive + Hard-Negative video + Shuffled-Order clause negative match loss
                pos_ml = out["video_match_logit"].float()
                loss = loss + 0.30 * F.binary_cross_entropy_with_logits(pos_ml, torch.ones_like(pos_ml))
                b_sz = int(gt.shape[0])
                neg_mod = max(2, int(neg_every))
                if (step_i % neg_mod == 0) and b_sz >= 2:
                    with torch.no_grad():
                        q_mean = F.normalize(batch["clause_embs"]["sig400"].mean(dim=1), dim=-1)
                        v_mean = F.normalize(batch["frame_embs"]["sig400"].mean(dim=1), dim=-1)
                        g_sim = q_mean @ v_mean.T
                        g_sim.fill_diagonal_(-1e4)
                        hard_idx = g_sim.argmax(dim=-1)
                    neg_fe = {b: v[hard_idx] for b, v in batch["frame_embs"].items()}
                    out_neg = model(
                        frame_embs=neg_fe,
                        clause_embs=batch["clause_embs"],
                        pts_sec=batch["pts_sec"][hard_idx],
                        duration_sec=batch["duration_sec"][hard_idx],
                        word_shares=batch["word_shares"],
                        rel_ids=batch["rel_ids"],
                    )
                    neg_ml = out_neg["video_match_logit"].float()
                    loss = loss + 0.30 * F.binary_cross_entropy_with_logits(neg_ml, torch.zeros_like(neg_ml))
                elif (step_i % neg_mod == max(1, neg_mod // 2)) and k_ev >= 3:
                    perm_k = torch.roll(torch.arange(k_ev, device=device), shifts=1)
                    shuf_ce = {b: v[:, perm_k] for b, v in batch["clause_embs"].items()}
                    out_shuf = model(
                        frame_embs=batch["frame_embs"],
                        clause_embs=shuf_ce,
                        pts_sec=batch["pts_sec"],
                        duration_sec=batch["duration_sec"],
                        word_shares=batch["word_shares"][:, perm_k],
                        rel_ids=batch["rel_ids"],
                    )
                    shuf_ml = out_shuf["video_match_logit"].float()
                    loss = loss + 0.20 * F.binary_cross_entropy_with_logits(shuf_ml, torch.zeros_like(shuf_ml))

                # CCL Sentence-Removal Context Consistency (ICME 2025) on long multi-event chains
                if w_ccl_cur > 0.0 and ema_model is not None and k_ev >= 4 and (step_i % 4 == 0):
                    drop_k = int(rng.integers(0, k_ev))
                    keep_idx = torch.tensor([k_i for k_i in range(k_ev) if k_i != drop_k], device=device, dtype=torch.long)
                    with torch.no_grad():
                        out_tea = ema_model(
                            frame_embs=batch["frame_embs"],
                            clause_embs=batch["clause_embs"],
                            pts_sec=batch["pts_sec"],
                            duration_sec=batch["duration_sec"],
                            word_shares=batch["word_shares"],
                            rel_ids=batch["rel_ids"],
                        )
                        tgt_ccl = out_tea["pred_spans"][:, keep_idx].float().detach()
                    ws_sub = batch["word_shares"][:, keep_idx]
                    ws_sub = ws_sub / torch.clamp(ws_sub.sum(dim=-1, keepdim=True), min=1e-4)
                    rel_sub = batch["rel_ids"][:, keep_idx].clone()
                    rel_sub[:, 0] = 0
                    out_stu = model(
                        frame_embs=batch["frame_embs"],
                        clause_embs={b: v[:, keep_idx] for b, v in batch["clause_embs"].items()},
                        pts_sec=batch["pts_sec"],
                        duration_sec=batch["duration_sec"],
                        word_shares=ws_sub,
                        rel_ids=rel_sub,
                    )
                    pred_stu = out_stu["pred_spans"].float()
                    ccl_giou, _ = compute_1d_giou_loss(pred_stu, tgt_ccl)
                    ccl_l1 = F.smooth_l1_loss(pred_stu, tgt_ccl, beta=0.02)
                    loss = loss + w_ccl_cur * (ccl_l1 + 1.5 * ccl_giou)

                if k_ev >= 4 and float(k4_chain_boost) != 1.0:
                    loss = loss * float(k4_chain_boost)
                loss = loss * batch["k_weight"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema_model is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, cur_params, 1.0 - float(ema_decay))
            ep_loss += float(loss.detach().item())

        sched.step()

        if ep == 0 or ep % 3 == 2 or ep == epochs - 1:
            val_m = _evaluate_packed_buckets(model, va_buckets, device=device)
            sel = val_m["val_chain_hit_at_1"] + 0.30 * val_m["val_per_event_tiou_05"] + 0.25 * val_m["val_k4_hit_at_1"]
            save_mdl = model
            tag_ema = ""
            if ema_model is not None:
                val_ema = _evaluate_packed_buckets(ema_model, va_buckets, device=device)
                sel_ema = val_ema["val_chain_hit_at_1"] + 0.30 * val_ema["val_per_event_tiou_05"] + 0.25 * val_ema["val_k4_hit_at_1"]
                if sel_ema > sel:
                    val_m = val_ema
                    sel = sel_ema
                    save_mdl = ema_model
                    tag_ema = " [EMA]"
            print(
                f"[vpg-axial] seed={seed} ep={ep+1}/{epochs}{tag_ema} loss={ep_loss/max(1,len(b_ord)):.4f} "
                f"val_chain={val_m['val_chain_hit_at_1']:.4f} val_ev={val_m['val_per_event_tiou_05']:.4f} "
                f"k3={val_m['val_k3_hit_at_1']:.4f} k4={val_m['val_k4_hit_at_1']:.4f} "
                f"dur_r={val_m['val_dur_ratio_median']:.3f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            if sel > best_score:
                best_score = sel
                best_report = {"seed": seed, "best_epoch": ep + 1, "ema_selected": bool(tag_ema), **val_m}
                save_vpg_checkpoint(save_mdl, ckpt_path, extra_meta=best_report)

    tr_final = _evaluate_packed_buckets(model, tr_buckets, device=device, max_queries=400)
    best_report["train_sample_chain_hit_at_1"] = tr_final["val_chain_hit_at_1"]
    best_report["train_sample_k4_hit_at_1"] = tr_final["val_k4_hit_at_1"]
    print(
        f"[vpg-axial] seed={seed} DONE best_ep={best_report.get('best_epoch')} "
        f"val_chain={best_report.get('val_chain_hit_at_1')} train_sample_chain={tr_final['val_chain_hit_at_1']} "
        f"train_sample_k4={tr_final['val_k4_hit_at_1']}",
        flush=True,
    )
    return best_report


def _rl_posttrain_seed(
    ckpt_in: Path,
    ckpt_out: Path,
    tr_buckets: Mapping[int, Mapping[str, Any]],
    va_buckets: Mapping[int, Mapping[str, Any]],
    *,
    rl_epochs: int = 8,
    batch_size: int = 32,
    bk_cap: int = 192,
    group_size: int = 12,
    sigma: float = 0.035,
    lr: float = 2e-4,
    w1_reward_weight: float = 1.0,
    device: torch.device,
) -> dict[str, Any]:
    """GIRL-DETR Gradient-Isolated RL Post-Training directly optimizing Full-Chain Hit@1 & min tIoU."""
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_vpg_checkpoint(ckpt_in, device=device)
    sft_ref = copy.deepcopy(model).eval()
    for p in sft_ref.parameters():
        p.requires_grad_(False)

    for name, p in model.named_parameters():
        is_head = any(
            name.startswith(pref)
            for pref in ("frame_head", "t_ctx_to_grid", "offset_head")
        )
        p.requires_grad_(is_head)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(2026)

    # TimeLens2 Rollout-Guided Hard-Sample Mining: measure SFT baseline competence per item
    hard_weights: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for k_ev, bk in tr_buckets.items():
            n_bk = int(bk["count"])
            w_arr = np.ones((n_bk,), dtype=np.float32)
            for st in range(0, n_bk, 64):
                en = min(n_bk, st + 64)
                idx_eval = torch.arange(st, en, dtype=torch.long)
                b_ev = _slice_gpu_batch(bk, idx_eval, augment=False, target_device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    mu0 = sft_ref(
                        frame_embs=b_ev["frame_embs"],
                        clause_embs=b_ev["clause_embs"],
                        pts_sec=b_ev["pts_sec"],
                        duration_sec=b_ev["duration_sec"],
                        word_shares=b_ev["word_shares"],
                        rel_ids=b_ev["rel_ids"],
                    )["pred_spans"].float()
                gt0 = b_ev["gt_spans"].float()
                inter0 = torch.clamp(torch.minimum(mu0[..., 1], gt0[..., 1]) - torch.maximum(mu0[..., 0], gt0[..., 0]), min=0.0)
                union0 = torch.clamp((mu0[..., 1] - mu0[..., 0]) + (gt0[..., 1] - gt0[..., 0]) - inter0, min=1e-6)
                min_iou0 = (inter0 / union0).min(dim=-1).values.cpu().numpy()
                is_hard = min_iou0 < 0.5
                w_arr[st:en] = np.where(is_hard, 2.5 if k_ev >= 4 else 1.8, 0.7)
            hard_weights[k_ev] = w_arr / max(1e-6, float(w_arr.sum()))

    base_val = _evaluate_packed_buckets(model, va_buckets, device=device)
    best_score = base_val["val_chain_hit_at_1"] + 0.30 * base_val["val_per_event_tiou_05"] + 0.25 * base_val["val_k4_hit_at_1"]
    best_report = {"source_ckpt": ckpt_in.name, "best_epoch": 0, **base_val}
    save_vpg_checkpoint(model, ckpt_out, extra_meta=best_report)
    print(f"[girl-rl] init {ckpt_in.name}: val_chain={base_val['val_chain_hit_at_1']:.4f} k4={base_val['val_k4_hit_at_1']:.4f}", flush=True)

    for ep in range(rl_epochs):
        model.train()
        batches: list[tuple[int, torch.Tensor]] = []
        for k_ev, bk in tr_buckets.items():
            eff_bs = max(8, min(batch_size, int(bk_cap) // max(1, k_ev)))
            n_bk = int(bk["count"])
            perm = rng.choice(n_bk, size=n_bk, replace=True, p=hard_weights[k_ev])
            for st in range(0, len(perm), eff_bs):
                batches.append((k_ev, torch.from_numpy(perm[st : st + eff_bs]).to(dtype=torch.long)))
        b_ord = rng.permutation(len(batches))

        for bi in b_ord:
            k_ev, idx = batches[int(bi)]
            batch = _slice_gpu_batch(tr_buckets[k_ev], idx, augment=False, target_device=device)
            gt = batch["gt_spans"].float()
            b_sz = int(gt.shape[0])

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                mu = model(
                    frame_embs=batch["frame_embs"],
                    clause_embs=batch["clause_embs"],
                    pts_sec=batch["pts_sec"],
                    duration_sec=batch["duration_sec"],
                    word_shares=batch["word_shares"],
                    rel_ids=batch["rel_ids"],
                )["pred_spans"].float()
                with torch.no_grad():
                    mu_ref = sft_ref(
                        frame_embs=batch["frame_embs"],
                        clause_embs=batch["clause_embs"],
                        pts_sec=batch["pts_sec"],
                        duration_sec=batch["duration_sec"],
                        word_shares=batch["word_shares"],
                        rel_ids=batch["rel_ids"],
                    )["pred_spans"].float()

            eps = torch.randn((group_size, b_sz, k_ev, 2), device=device) * sigma
            samples = torch.clamp(mu.unsqueeze(0).detach() + eps, 0.0, 1.0)
            s_samp = torch.clamp(samples[..., 0], 0.0, 0.985)
            e_samp = torch.clamp(torch.maximum(s_samp + 0.015, samples[..., 1]), 0.015, 1.0)
            samples = torch.stack([s_samp, e_samp], dim=-1)

            with torch.no_grad():
                gs = gt[..., 0].unsqueeze(0)
                ge = gt[..., 1].unsqueeze(0)
                inter = torch.clamp(torch.minimum(e_samp, ge) - torch.maximum(s_samp, gs), min=0.0)
                union = torch.clamp((e_samp - s_samp) + (ge - gs) - inter, min=1e-6)
                tious = inter / union

                tw = compute_temporal_wasserstein_reward(samples, gt.unsqueeze(0))
                min_tw = tw.min(dim=-1).values
                mean_tw = tw.mean(dim=-1)

                strict_mask = (ge[:, :, :, None] <= gs[:, :, None, :] + 1e-4) & (
                    (gs[:, :, :, None] < gs[:, :, None, :] - 1e-4) | (ge[:, :, :, None] < ge[:, :, None, :] - 1e-4)
                )
                bad_s = (s_samp[:, :, :, None] > s_samp[:, :, None, :] + 1e-4) & strict_mask
                bad_e = (e_samp[:, :, :, None] > e_samp[:, :, None, :] + 1e-4) & strict_mask
                order_ok = (~(bad_s | bad_e).any(dim=-1).any(dim=-1)).to(torch.float32)

                min_iou = tious.min(dim=-1).values
                mean_iou = tious.mean(dim=-1)
                chain_hit = ((min_iou >= 0.5).to(torch.float32) * order_ok)
                w1_w = float(w1_reward_weight)
                rewards = 1.0 * chain_hit + 0.50 * min_iou + 0.25 * mean_iou + w1_w * (0.40 * min_tw + 0.20 * mean_tw)

                r_mean = rewards.mean(dim=0, keepdim=True)
                r_std = torch.clamp(rewards.std(dim=0, keepdim=True, unbiased=False), min=1e-3)
                adv = torch.clamp((rewards - r_mean) / r_std, -3.0, 3.0)

            log_prob = -0.5 * (((samples - mu.unsqueeze(0)) / sigma) ** 2).sum(dim=(-1, -2))
            rl_loss = -(adv * log_prob).mean()
            kl_anchor = F.mse_loss(mu, mu_ref)
            total_loss = (rl_loss + 10.0 * kl_anchor) * batch["k_weight"]
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_m = _evaluate_packed_buckets(model, va_buckets, device=device)
        sel = val_m["val_chain_hit_at_1"] + 0.30 * val_m["val_per_event_tiou_05"] + 0.25 * val_m["val_k4_hit_at_1"]
        print(
            f"[girl-rl] {ckpt_in.name} ep={ep+1}/{rl_epochs} "
            f"val_chain={val_m['val_chain_hit_at_1']:.4f} val_ev={val_m['val_per_event_tiou_05']:.4f} "
            f"k3={val_m['val_k3_hit_at_1']:.4f} k4={val_m['val_k4_hit_at_1']:.4f}",
            flush=True,
        )
        if sel > best_score:
            best_score = sel
            best_report = {"source_ckpt": ckpt_in.name, "best_epoch": ep + 1, **val_m}
            save_vpg_checkpoint(model, ckpt_out, extra_meta=best_report)

    return best_report


@torch.no_grad()
def _eval_span2d_packed(
    model: CrossModalVPGTransformer,
    buckets: Mapping[int, Mapping[str, Any]],
    *,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate 2D top-1 chain Hit@1 & BCE loss on packed validation buckets."""
    model.eval()
    chain_hits = 0
    total_q = 0
    ev_hits = 0
    ev_tot = 0
    k4_hits = 0
    k4_tot = 0
    loss_sum = 0.0
    n_batches = 0
    pos_w = torch.tensor(4.0, device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for k_ev, bk in buckets.items():
        n_bk = int(bk["count"])
        for st in range(0, n_bk, 64):
            en = min(n_bk, st + 64)
            idx = torch.arange(st, en, dtype=torch.long)
            batch = _slice_gpu_batch(bk, idx, augment=False, target_device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    frame_embs=batch["frame_embs"],
                    clause_embs=batch["clause_embs"],
                    pts_sec=batch["pts_sec"],
                    duration_sec=batch["duration_sec"],
                    word_shares=batch["word_shares"],
                    rel_ids=batch["rel_ids"],
                )
            tiou_l, p05_l, ta, tb = model.predict_2d_span_maps(out["grid"].float(), out["tau"].float())
            gt = batch["gt_spans"].float()
            y_iou = _compute_2d_gt_iou(out["tau"].float(), gt, ta, tb)
            y_p05 = (y_iou >= 0.5).float()
            l_2d = F.binary_cross_entropy_with_logits(tiou_l.float(), y_iou) + 0.4 * F.binary_cross_entropy_with_logits(
                p05_l.float(), y_p05, pos_weight=pos_w
            )
            loss_sum += float(l_2d.item())
            n_batches += 1

            q = 0.5 * torch.sigmoid(tiou_l.float()) + 0.5 * torch.sigmoid(p05_l.float())
            best_cell = torch.argmax(q, dim=-1)  # (B, K)
            tau_np = out["tau"].float().cpu().numpy()
            ta_np = ta.cpu().numpy()
            tb_np = tb.cpu().numpy()
            best_np = best_cell.cpu().numpy()

            for i in range(en - st):
                it = bk["items"][st + i]
                dur = float(it["duration_sec"])
                tv = tau_np[i]
                mids = 0.5 * (tv[:-1] + tv[1:])
                le = np.concatenate([[0.0], mids]) * dur
                re = np.concatenate([mids, [1.0]]) * dur
                bc = best_np[i]
                sp_sec = np.stack([le[ta_np[bc]], re[tb_np[bc]]], axis=-1).astype(np.float64)
                sp_sec = enforce_monotonic_start_order(sp_sec, dur)
                gt_evs = it["gt_events"]
                order_pairs = _extract_gt_strict_order_pairs(gt_evs)
                pred_dicts = [
                    {
                        "clause_id": str(gt_evs[k]["clause_id"]),
                        "start_sec": float(sp_sec[k, 0]),
                        "end_sec": float(sp_sec[k, 1]),
                        "status": "supported",
                    }
                    for k in range(k_ev)
                ]
                ok, m_cnt, _ = _check_candidate_full_chain(gt_evs, order_pairs, pred_dicts, tiou_threshold=0.5)
                total_q += 1
                ev_tot += k_ev
                ev_hits += m_cnt
                chain_hits += int(ok)
                if k_ev >= 4:
                    k4_tot += 1
                    k4_hits += int(ok)

    return {
        "val_2d_loss": round(loss_sum / max(1, n_batches), 6),
        "val_2d_chain_hit_at_1": round(chain_hits / max(1, total_q), 6),
        "val_2d_pe": round(ev_hits / max(1, ev_tot), 6),
        "val_2d_k4_hit_at_1": round(k4_hits / max(1, k4_tot), 6),
    }


def _train_span2d_head_seed(
    ckpt_in: Path,
    ckpt_out: Path,
    tr_buckets: Mapping[int, Mapping[str, Any]],
    va_buckets: Mapping[int, Mapping[str, Any]],
    *,
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 32,
    bk_cap: int = 192,
    lr: float = 1e-3,
    device: torch.device,
) -> dict[str, Any]:
    """Train only `span2d_*` parameters while keeping the axial backbone & 1D heads frozen."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_vpg_checkpoint(ckpt_in, device=device)

    trainable_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        is_s2d = name.startswith("span2d_")
        param.requires_grad_(is_s2d)
        if is_s2d:
            trainable_params.append(param)
    if not trainable_params:
        raise RuntimeError(f"No span2d_* parameters found in checkpoint {ckpt_in}")

    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))
    pos_w = torch.tensor(4.0, device=device)

    base_val = _eval_span2d_packed(model, va_buckets, device=device)
    best_score = base_val["val_2d_chain_hit_at_1"] + 0.30 * base_val["val_2d_pe"]
    best_report = {"seed": seed, "source_ckpt": ckpt_in.name, "best_epoch": 0, **base_val}
    save_vpg_checkpoint(model, ckpt_out, extra_meta=best_report)
    print(
        f"[span2d] {ckpt_in.name} init loss={base_val['val_2d_loss']:.4f} "
        f"2d_chain={base_val['val_2d_chain_hit_at_1']:.4f} 2d_pe={base_val['val_2d_pe']:.4f} "
        f"2d_k4={base_val['val_2d_k4_hit_at_1']:.4f}",
        flush=True,
    )

    for ep in range(int(epochs)):
        model.eval()
        batches: list[tuple[int, torch.Tensor]] = []
        for k_ev, bk in tr_buckets.items():
            eff_bs = max(8, min(batch_size, int(bk_cap) // max(1, k_ev)))
            perm = rng.permutation(int(bk["count"]))
            for st in range(0, len(perm), eff_bs):
                batches.append((k_ev, torch.from_numpy(perm[st : st + eff_bs]).to(dtype=torch.long)))
        b_ord = rng.permutation(len(batches))
        ep_loss = 0.0

        for bi in b_ord:
            k_ev, idx = batches[int(bi)]
            batch = _slice_gpu_batch(tr_buckets[k_ev], idx, augment=False, target_device=device)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        frame_embs=batch["frame_embs"],
                        clause_embs=batch["clause_embs"],
                        pts_sec=batch["pts_sec"],
                        duration_sec=batch["duration_sec"],
                        word_shares=batch["word_shares"],
                        rel_ids=batch["rel_ids"],
                    )
            grid_det = out["grid"].detach().float()
            tau_det = out["tau"].detach().float()
            tiou_l, p05_l, ta, tb = model.predict_2d_span_maps(grid_det, tau_det)
            y_iou = _compute_2d_gt_iou(tau_det, batch["gt_spans"].float(), ta, tb)
            y_p05 = (y_iou >= 0.5).float()
            loss = F.binary_cross_entropy_with_logits(tiou_l.float(), y_iou) + 0.4 * F.binary_cross_entropy_with_logits(
                p05_l.float(), y_p05, pos_weight=pos_w
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            ep_loss += float(loss.detach().item())

        sched.step()
        val_m = _eval_span2d_packed(model, va_buckets, device=device)
        sel = val_m["val_2d_chain_hit_at_1"] + 0.30 * val_m["val_2d_pe"]
        print(
            f"[span2d] {ckpt_in.name} ep={ep+1}/{epochs} tr_loss={ep_loss/max(1,len(b_ord)):.4f} "
            f"val_loss={val_m['val_2d_loss']:.4f} 2d_chain={val_m['val_2d_chain_hit_at_1']:.4f} "
            f"2d_pe={val_m['val_2d_pe']:.4f} 2d_k4={val_m['val_2d_k4_hit_at_1']:.4f}",
            flush=True,
        )
        if sel > best_score:
            best_score = sel
            best_report = {"seed": seed, "source_ckpt": ckpt_in.name, "best_epoch": ep + 1, **val_m}
            save_vpg_checkpoint(model, ckpt_out, extra_meta=best_report)

    return best_report


@torch.no_grad()
def _hybrid_dp_localize(
    grounder: JointVPGTransformerGrounder,
    ts: np.ndarray,
    dur: float,
    frame_embs: Mapping[str, np.ndarray],
    clause_embs: Mapping[str, np.ndarray],
    cids: Sequence[str],
    *,
    max_ov_ratio: float = 0.50,
) -> list[dict[str, Any]]:
    """Optional Hybrid Axial-VPG 2D Span Map + Soft-Overlap DP decoding."""
    m_v = len(ts)
    first_b = next(b for b in grounder.backbone_names if b in clause_embs)
    k_ev = int(clause_embs[first_b].shape[0])
    f_tens = {
        b: torch.from_numpy(np.asarray(frame_embs[b], dtype=np.float32)).unsqueeze(0).to(grounder.device)
        for b in grounder.backbone_names
        if b in frame_embs
    }
    c_tens = {
        b: torch.from_numpy(np.asarray(clause_embs[b], dtype=np.float32)).unsqueeze(0).to(grounder.device)
        for b in grounder.backbone_names
        if b in clause_embs
    }
    pts_t = torch.from_numpy(ts.astype(np.float32)).unsqueeze(0).to(grounder.device)
    dur_t = torch.tensor([dur], dtype=torch.float32, device=grounder.device)

    piou_acc = None
    p05_acc = None
    ta_np = tb_np = None
    for mdl in grounder.models:
        out = mdl(frame_embs=f_tens, clause_embs=c_tens, pts_sec=pts_t, duration_sec=dur_t)
        tiou_l, p05_l, ta, tb = mdl.predict_2d_span_maps(out["grid"], out["tau"])
        p_i = torch.sigmoid(tiou_l)[0].cpu().numpy().astype(np.float64)
        p_05 = np.clip(torch.sigmoid(p05_l)[0].cpu().numpy().astype(np.float64), 1e-5, 1.0 - 1e-5)
        piou_acc = p_i if piou_acc is None else (piou_acc + p_i)
        p05_acc = p_05 if p05_acc is None else (p05_acc + p_05)
        if ta_np is None:
            ta_np = ta.cpu().numpy()
            tb_np = tb.cpu().numpy()

    assert piou_acc is not None and p05_acc is not None and ta_np is not None and tb_np is not None
    n_m = float(len(grounder.models))
    emit = np.full((k_ev, m_v, m_v), -np.inf, dtype=np.float64)
    emit[:, ta_np, tb_np] = 0.70 * (piou_acc / n_m) + 0.30 * np.log(p05_acc / n_m)

    le, re = _voronoi_frame_edges(ts.tolist(), dur)
    sol = _solve_pairwise_soft_dp(
        emit,
        w_gap=0.20,
        w_ov=0.35,
        w_edge=0.05,
        max_ov_ratio=max_ov_ratio,
        enforce_end_order=True,
        k_scale_overlap=False,
    )
    if sol is None:
        return []
    _, spans_idx = sol
    return [
        {
            "clause_id": str(cids[k]),
            "start_sec": round(float(le[a]), 4),
            "end_sec": round(float(re[b]), 4),
            "status": "supported",
        }
        for k, (a, b) in enumerate(spans_idx)
    ]


def evaluate_split(
    work_root: Path,
    split: str,
    model_dir: Path,
    *,
    extra_model_dirs: Sequence[Path] = (),
    use_dense128: bool = False,
    coarse_to_fine_top_k: int = 0,
    eval_hybrid_dp: bool = False,
    apply_order_projection: bool = True,
    top_k_rerank: int = 12,
    rerank_alphas: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0),
    rerank_betas: Sequence[float] = (0.0, 0.5, 1.0),
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate `JointVPGTransformerGrounder` + Multi-Signal DMR-JRG reranking on `tune` or `valid_confirm`."""
    if split not in ("tune", "valid_confirm"):
        raise ValueError(f"Refusing to run on disallowed split: {split!r}")

    t0 = time.perf_counter()
    manifest = json.loads((work_root / "splits" / f"{split}_manifest.json").read_text(encoding="utf-8"))
    store = _load_split_feature_store(work_root, split)
    dense_fdata = (
        _load_dense128_frame_data(work_root, split, 128)
        if (use_dense128 or int(coarse_to_fine_top_k) > 0)
        else {}
    )
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)

    s1 = _compute_stage1_calibrated_rankings(manifest, store, qb, hp, top_k_cand=20)
    fdata, tmap, tvecs = store["frame_data"], store["text_str_to_idx"], store["text_vecs"]
    cap_queries = list(s1["ctx"]["cap_queries"])
    ranked_by_qid = s1["ranked_by_qid"]

    all_dirs = [model_dir, *list(extra_model_dirs)]
    grounder = JointVPGTransformerGrounder.from_dirs(
        all_dirs, device=device, apply_order_projection=apply_order_projection
    )
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    per_q_cands: dict[str, list[dict[str, Any]]] = {}
    latencies_ms: list[float] = []

    for q in cap_queries:
        qid = str(q["query_id"])
        ranked = ranked_by_qid.get(qid)
        if not ranked:
            continue
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        if not all(t in tmap for t in etxts):
            continue
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: tvecs[b][t_idxs].astype(np.float32) for b in BACKBONE_DIMS_3BB}

        c_entries: list[dict[str, Any]] = []
        t_q0 = time.perf_counter()
        if not eval_hybrid_dp and hasattr(grounder, "localize_batch_with_signals"):
            batch_items: list[dict[str, Any]] = []
            batch_meta: list[tuple[int, str, float]] = []
            tail_entries: list[tuple[int, str, float]] = []
            for rank_idx, (vid, s1_sc) in enumerate(ranked[:20]):
                fkey = f"full::{vid}"
                fd = dense_fdata.get(fkey) if (use_dense128 and rank_idx < top_k_rerank and fkey in dense_fdata) else fdata.get(fkey)
                if fd is None:
                    continue
                if rank_idx < top_k_rerank:
                    ts_np = fd["pts_sec"].astype(np.float64)
                    dur_v = max(float(fd.get("duration", 0.0)), float(ts_np[-1]))
                    batch_items.append({
                        "timestamps_sec": ts_np,
                        "duration_sec": dur_v,
                        "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONE_DIMS_3BB},
                        "frame_ordinals": fd["ordinals"].tolist(),
                    })
                    batch_meta.append((rank_idx, str(vid), float(s1_sc)))
                else:
                    tail_entries.append((rank_idx, str(vid), float(s1_sc)))
            batch_out = grounder.localize_batch_with_signals(
                batch_items,
                cl_embs,
                clause_ids=cids,
                clause_texts=etxts,
                relations_to_prev=rels,
            )
            for (_r, vid_s, s1_sc), (res, vid_match, span_align) in zip(batch_meta, batch_out):
                c_entries.append({
                    "video_id": vid_s,
                    "s1_score": s1_sc,
                    "vid_match": float(vid_match),
                    "span_align": float(span_align),
                    "event_spans": [dict(sp.to_dict()) for sp in res.spans],
                })
            if int(coarse_to_fine_top_k) > 0 and dense_fdata and c_entries:
                c2f_n = min(len(c_entries), int(coarse_to_fine_top_k))
                c2f_items: list[dict[str, Any]] = []
                c2f_idxs: list[int] = []
                for idx_e, ce in enumerate(c_entries[:c2f_n]):
                    fd128 = dense_fdata.get(f"full::{ce['video_id']}")
                    if fd128 is None:
                        continue
                    ts128 = fd128["pts_sec"].astype(np.float64)
                    dur128 = max(float(fd128.get("duration", 0.0)), float(ts128[-1]))
                    c2f_items.append({
                        "timestamps_sec": ts128,
                        "duration_sec": dur128,
                        "frame_embeddings_by_backbone": {b: fd128[b] for b in BACKBONE_DIMS_3BB},
                        "frame_ordinals": fd128["ordinals"].tolist(),
                    })
                    c2f_idxs.append(idx_e)
                if c2f_items:
                    c2f_out = grounder.localize_batch_with_signals(
                        c2f_items,
                        cl_embs,
                        clause_ids=cids,
                        clause_texts=etxts,
                        relations_to_prev=rels,
                    )
                    for idx_e, (res_f, vm_f, sa_f) in zip(c2f_idxs, c2f_out):
                        c_entries[idx_e]["vid_match"] = float(vm_f)
                        c_entries[idx_e]["span_align"] = float(sa_f)
                        c_entries[idx_e]["event_spans"] = [dict(sp.to_dict()) for sp in res_f.spans]
            for _r, vid_s, s1_sc in tail_entries:
                c_entries.append({
                    "video_id": vid_s,
                    "s1_score": s1_sc,
                    "vid_match": 0.0,
                    "span_align": 0.0,
                    "event_spans": [],
                })
        else:
            for rank_idx, (vid, s1_sc) in enumerate(ranked[:20]):
                fkey = f"full::{vid}"
                fd = dense_fdata.get(fkey) if (use_dense128 and rank_idx < top_k_rerank and fkey in dense_fdata) else fdata.get(fkey)
                if fd is None:
                    continue
                if rank_idx < top_k_rerank:
                    ts_np = fd["pts_sec"].astype(np.float64)
                    dur_v = max(float(fd.get("duration", 0.0)), float(ts_np[-1]))
                    f_dict = {b: fd[b] for b in BACKBONE_DIMS_3BB}
                    res, vid_match, span_align = grounder.localize_with_signals(
                        ts_np,
                        dur_v,
                        f_dict,
                        cl_embs,
                        clause_ids=cids,
                        clause_texts=etxts,
                        relations_to_prev=rels,
                        frame_ordinals=fd["ordinals"].tolist(),
                    )
                    if eval_hybrid_dp:
                        spans_dicts = _hybrid_dp_localize(grounder, ts_np, dur_v, f_dict, cl_embs, cids)
                    else:
                        spans_dicts = [dict(sp.to_dict()) for sp in res.spans]
                else:
                    vid_match = 0.0
                    span_align = 0.0
                    spans_dicts = []
                c_entries.append({
                    "video_id": str(vid),
                    "s1_score": float(s1_sc),
                    "vid_match": float(vid_match),
                    "span_align": float(span_align),
                    "event_spans": spans_dicts,
                })
        latencies_ms.append((time.perf_counter() - t_q0) * 1000.0)
        per_q_cands[qid] = c_entries

    results_by_cfg: dict[str, Any] = {}
    best_cfg_key = "a0.00_b0.00"
    best_alpha = 0.0
    best_beta = 0.0
    best_fc1 = -1.0
    best_preds: dict[str, Any] = {}
    best_hits: list[int] = []

    for alpha in rerank_alphas:
        for beta in rerank_betas:
            cfg_key = f"a{alpha:.2f}_b{beta:.2f}"
            preds_by_qid: dict[str, Any] = {}
            gv_preds_by_qid: dict[str, Any] = {}
            for q in cap_queries:
                qid = str(q["query_id"])
                gt_vid = str(q["video_id"])
                entries = list(per_q_cands.get(qid, []))
                if not entries:
                    continue
                if (alpha != 0.0 or beta != 0.0) and len(entries) >= 2:
                    top_m = [e["vid_match"] for e in entries[:top_k_rerank]]
                    mu_m, sd_m = float(np.mean(top_m)), max(1e-4, float(np.std(top_m)))
                    top_a = [e["span_align"] for e in entries[:top_k_rerank]]
                    mu_a, sd_a = float(np.mean(top_a)), max(1e-4, float(np.std(top_a)))
                    head = sorted(
                        entries[:top_k_rerank],
                        key=lambda e: -(
                            e["s1_score"]
                            + float(alpha) * ((e["vid_match"] - mu_m) / sd_m)
                            + float(beta) * ((e["span_align"] - mu_a) / sd_a)
                        ),
                    )
                    ordered = head + entries[top_k_rerank:]
                else:
                    ordered = entries

                preds_by_qid[qid] = {
                    "ranked_video_ids": [e["video_id"] for e in ordered],
                    "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
                }
                gt_match = next((e for e in ordered if e["video_id"] == gt_vid and e["event_spans"]), None)
                if gt_match is not None:
                    gv_preds_by_qid[qid] = {
                        "ranked_video_ids": [gt_vid],
                        "top_k_results": [{"video_id": gt_vid, "event_spans": gt_match["event_spans"]}],
                    }

            ev_res = evaluate_activitynet_full_chain(
                cap_queries, preds_by_qid, given_video_predictions_by_qid=gv_preds_by_qid
            )
            v_hit1 = sum(
                1
                for q in cap_queries
                if preds_by_qid.get(str(q["query_id"]), {}).get("ranked_video_ids", [""])[0] == str(q["video_id"])
            ) / max(1, len(cap_queries))

            d_rats = []
            for q in cap_queries:
                qid = str(q["query_id"])
                top_r = (preds_by_qid.get(qid, {}).get("top_k_results") or [None])[0]
                if top_r and top_r["video_id"] == str(q["video_id"]) and len(top_r["event_spans"]) == len(q["events"]):
                    for sp, gev in zip(top_r["event_spans"], q["events"]):
                        gd = max(0.1, float(gev["end_sec"]) - float(gev["start_sec"]))
                        pd = max(0.1, float(sp["end_sec"]) - float(sp["start_sec"]))
                        d_rats.append(pd / gd)

            summary = {k: v for k, v in ev_res.items() if k != "per_query_hits"}
            summary["video_hit_at_1"] = round(v_hit1, 4)
            summary["dur_ratio_median"] = round(float(np.median(d_rats)) if d_rats else 0.0, 4)
            results_by_cfg[cfg_key] = summary
            if float(summary["full_chain_hit_at_1"]) > best_fc1:
                best_fc1 = float(summary["full_chain_hit_at_1"])
                best_cfg_key = cfg_key
                best_alpha = float(alpha)
                best_beta = float(beta)
                best_preds = preds_by_qid
                best_hits = list(ev_res["per_query_hits"])

    peak_vram = (
        round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "split": split,
        "use_dense128": bool(use_dense128),
        "eval_hybrid_dp": bool(eval_hybrid_dp),
        "apply_order_projection": bool(apply_order_projection),
        "top_k_rerank": int(top_k_rerank),
        "model_dirs": [str(d) for d in all_dirs],
        "best_alpha": best_alpha,
        "best_beta": best_beta,
        "best_metrics": results_by_cfg[best_cfg_key],
        "alpha_beta_sweep": results_by_cfg,
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "median_latency_ms": round(float(np.median(latencies_ms)) if latencies_ms else 0.0, 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 2),
        "p99_latency_ms": round(float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0, 2),
        "peak_vram_allocated_mib": peak_vram,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "query_ids": [str(q["query_id"]) for q in cap_queries],
        "source_group_ids": [str(q.get("source_group_id") or q["video_id"]) for q in cap_queries],
        "best_per_query_hits": best_hits,
        "best_preds_by_qid": best_preds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Axial CrossModalVPGTransformer")
    parser.add_argument("--work-root", default="work/activitynet_videocomp_20261124")
    parser.add_argument("--train-splits", default="train_clean", help="Comma-separated splits for training; first split supplies 300 internal val.")
    parser.add_argument("--cpu-buckets", action="store_true", help="Keep packed float16 buckets in pinned CPU RAM to fit 9.2K+ videos.")
    parser.add_argument("--out-dir", default="work/activitynet_videocomp_20261124/vpg_axial_v1")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bk-cap", type=int, default=192)
    parser.add_argument("--neg-every", type=int, default=2)
    parser.add_argument("--seeds", default="42,102,202")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--d-grid", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-enc-layers", type=int, default=2)
    parser.add_argument("--n-dec-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.22)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--min-span-dur", type=float, default=0.015)
    parser.add_argument("--adapter-bottleneck", type=int, default=0)
    parser.add_argument("--peak-window-radius", type=int, default=0)
    parser.add_argument("--init-from-dir", type=Path, default=None)
    parser.add_argument("--override-peak-radius", type=int, default=None)
    parser.add_argument("--dur-loss-weight", type=float, default=0.0)
    parser.add_argument("--dur-w-over", type=float, default=1.0)
    parser.add_argument("--dur-w-under", type=float, default=0.25)
    parser.add_argument("--center-loss-weight", type=float, default=0.0)
    parser.add_argument("--short-iou-weight", type=float, default=0.0)
    parser.add_argument("--strict-order-weight", type=float, default=0.0)
    parser.add_argument("--boundary-focal-weight", type=float, default=0.0)
    parser.add_argument("--k4-chain-boost", type=float, default=1.0)
    parser.add_argument("--sharp-targets", action="store_true")
    parser.add_argument("--use-relation-prior", action="store_true")
    parser.add_argument("--use-motion-tokens", action="store_true")
    parser.add_argument("--multi-res-128", action="store_true")
    parser.add_argument("--use-ccl", action="store_true")
    parser.add_argument("--ccl-weight", type=float, default=0.35)
    parser.add_argument("--use-2d-aux", action="store_true")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rl-posttrain", action="store_true")
    parser.add_argument("--rl-epochs", type=int, default=8)
    parser.add_argument("--w1-reward-weight", type=float, default=1.0, help="Multiplier on TimeLens2 W1 RL reward.")
    parser.add_argument("--train-span2d-only", action="store_true", help="Freeze axial VPG and train only span2d_head from --init-from-dir.")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--extra-model-dirs", default="")
    parser.add_argument("--eval-split", default="tune", choices=("tune", "valid_confirm"))
    parser.add_argument("--eval-tag", default="")
    parser.add_argument("--use-dense128", action="store_true")
    parser.add_argument("--coarse-to-fine-top-k", type=int, default=0)
    parser.add_argument("--eval-hybrid-dp", action="store_true")
    parser.add_argument("--no-order-proj", action="store_true")
    parser.add_argument("--top-k-rerank", type=int, default=12)
    parser.add_argument("--alpha-list", default="0.0,0.25,0.5,0.75,1.0,1.5,2.0")
    parser.add_argument("--beta-list", default="0.0,0.5,1.0")
    args = parser.parse_args()

    work_root = Path(args.work_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    alphas = [float(a.strip()) for a in args.alpha_list.split(",") if a.strip()]
    betas = [float(b.strip()) for b in args.beta_list.split(",") if b.strip()]
    extra_dirs = [Path(p.strip()) for p in args.extra_model_dirs.split(",") if p.strip()]
    train_splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]

    if not args.skip_train:
        t_load = time.perf_counter()
        base_split = train_splits[0]
        tr_manifest = json.loads((work_root / "splits" / f"{base_split}_manifest.json").read_text(encoding="utf-8"))
        tr_sub_m, va_sub_m = _split_train_clean_internal(tr_manifest, val_count=300, seed=DEFAULT_UPGRADE_SEED)
        tr_store = _load_split_feature_store(work_root, base_split)
        tr_recs = _build_query_records(tr_sub_m, tr_store)
        va_recs = _build_query_records(va_sub_m, tr_store)
        del tr_store
        gc.collect()

        for extra_sp in train_splits[1:]:
            ext_m = json.loads((work_root / "splits" / f"{extra_sp}_manifest.json").read_text(encoding="utf-8"))
            ext_store = _load_split_feature_store(work_root, extra_sp)
            ext_recs = _build_query_records(ext_m, ext_store)
            tr_recs.extend(ext_recs)
            del ext_store
            gc.collect()

        use_cpu_store = bool(args.cpu_buckets or len(tr_recs) > 4000)
        tr_buckets = _pack_gpu_buckets(tr_recs, device=device, store_on_cpu=use_cpu_store)
        va_buckets = _pack_gpu_buckets(va_recs, device=device, store_on_cpu=False)
        print(
            f"[vpg-axial] Packed buckets ({'CPU-float16' if use_cpu_store else 'GPU'}) "
            f"train={len(tr_recs)}, val={len(va_recs)} in {time.perf_counter()-t_load:.1f}s",
            flush=True,
        )

        if torch.cuda.is_available():
            torch.cuda.init()
            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats(0)

        seed_reports = []
        if args.train_span2d_only:
            if args.init_from_dir is None:
                raise ValueError("--train-span2d-only requires --init-from-dir pointing to existing checkpoints")
            init_dir = Path(args.init_from_dir)
            if init_dir.resolve() == out_dir.resolve():
                raise ValueError("--out-dir must differ from --init-from-dir so source checkpoints are never overwritten")
            for s in seeds:
                src_ckpt = init_dir / f"vpg_transformer_s{s}.pt"
                dst_ckpt = out_dir / f"vpg_transformer_s{s}.pt"
                rep = _train_span2d_head_seed(
                    src_ckpt,
                    dst_ckpt,
                    tr_buckets,
                    va_buckets,
                    seed=s,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    bk_cap=args.bk_cap,
                    lr=args.lr,
                    device=device,
                )
                seed_reports.append(rep)
                _free_cuda()
        else:
            for s in seeds:
                rep = _train_single_seed(
                    s,
                    tr_buckets,
                    va_buckets,
                    out_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    d_model=args.d_model,
                    d_grid=args.d_grid,
                    n_heads=args.n_heads,
                    n_enc_layers=args.n_enc_layers,
                    n_dec_layers=args.n_dec_layers,
                    dropout=args.dropout,
                    weight_decay=args.weight_decay,
                    min_span_dur=args.min_span_dur,
                    adapter_bottleneck=args.adapter_bottleneck,
                    peak_window_radius=args.peak_window_radius,
                    use_relation_prior=args.use_relation_prior,
                    use_motion_tokens=args.use_motion_tokens,
                    multi_res_128=args.multi_res_128,
                    use_ccl=args.use_ccl,
                    ccl_weight=args.ccl_weight,
                    use_2d_aux=args.use_2d_aux,
                    bk_cap=args.bk_cap,
                    neg_every=args.neg_every,
                    lr=args.lr,
                    device=device,
                    init_from_dir=args.init_from_dir,
                    override_peak_radius=args.override_peak_radius,
                    dur_loss_weight=args.dur_loss_weight,
                    dur_w_over=args.dur_w_over,
                    dur_w_under=args.dur_w_under,
                    sharp_targets=args.sharp_targets,
                    center_loss_weight=args.center_loss_weight,
                    short_iou_weight=args.short_iou_weight,
                    strict_order_weight=args.strict_order_weight,
                    boundary_focal_weight=args.boundary_focal_weight,
                    k4_chain_boost=args.k4_chain_boost,
                )
                seed_reports.append(rep)
                _free_cuda()

        if args.rl_posttrain:
            rl_dir = out_dir / "rl"
            rl_dir.mkdir(parents=True, exist_ok=True)
            rl_reports = []
            for s in seeds:
                r_rep = _rl_posttrain_seed(
                    out_dir / f"vpg_transformer_s{s}.pt",
                    rl_dir / f"vpg_transformer_s{s}.pt",
                    tr_buckets,
                    va_buckets,
                    rl_epochs=args.rl_epochs,
                    batch_size=args.batch_size,
                    bk_cap=args.bk_cap,
                    w1_reward_weight=float(args.w1_reward_weight),
                    device=device,
                )
                rl_reports.append(r_rep)
                _free_cuda()
            (rl_dir / "rl_train_receipt.json").write_text(json.dumps(rl_reports, indent=2), encoding="utf-8")

        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
        (out_dir / "train_receipt.json").write_text(
            json.dumps({"seed_reports": seed_reports, "peak_vram_allocated_mib": peak_vram}, indent=2),
            encoding="utf-8",
        )
        del tr_buckets, va_buckets, tr_recs, va_recs
        _free_cuda()

    eval_dirs = [out_dir]
    if args.rl_posttrain and (out_dir / "rl").is_dir():
        eval_dirs.append(out_dir / "rl")
    for eval_dir in eval_dirs:
        res = evaluate_split(
            work_root,
            args.eval_split,
            eval_dir,
            extra_model_dirs=extra_dirs,
            use_dense128=args.use_dense128,
            coarse_to_fine_top_k=args.coarse_to_fine_top_k,
            eval_hybrid_dp=args.eval_hybrid_dp,
            apply_order_projection=not args.no_order_proj,
            top_k_rerank=args.top_k_rerank,
            rerank_alphas=alphas,
            rerank_betas=betas,
            device=device,
        )
        out_report = {k: v for k, v in res.items() if k != "best_preds_by_qid"}
        mode_tag = "hybrid_dp" if args.eval_hybrid_dp else ("no_proj" if args.no_order_proj else "direct")
        suffix = f"_{args.eval_tag.strip()}" if args.eval_tag.strip() else ""
        tag = f"eval_{args.eval_split}_{'128f' if args.use_dense128 else '48f'}_{mode_tag}{suffix}.json"
        (eval_dir / tag).write_text(json.dumps(out_report, indent=2), encoding="utf-8")
        print(f"=== EVAL ({eval_dir.name} | {mode_tag}) ===", flush=True)
        print(json.dumps(out_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
