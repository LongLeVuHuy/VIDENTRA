"""Modular Grounder v4 trainer & split-isolated Tune/Valid-Confirm runner.

Supports `--channel-mode {3bb, 1bb_sig400}` and differentiable chain ranking loss
targeting B1 (emission ranking) and D (wrong-chain preference), with strict
CLI separation between `--mode train`, `--mode sweep-tune`, and `--mode confirm-valid`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.run_activitynet_grounder_upgrade import (
    DEFAULT_UPGRADE_SEED,
    DEFAULT_WEIGHTS,
    _build_or_load_tune_query_bank,
    _load_dense128_frame_data,
    _load_locked_stage1_hparams,
    _precompute_candidate_emissions,
    _score_decoded_cache,
    _split_train_clean_internal,
    _voronoi_frame_edges,
)
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from scripts.train_grounder_v3_local import _decode_cache_spans_v3
from videntra.evaluation.multievent_evaluator import paired_source_group_bootstrap_ci
from videntra.localization.span_grounder import (
    CrossEventSpanNet,
    JointMultiEventGrounder,
    SpanGrounderLGBM,
    extract_multievent_frame_features,
    extract_multievent_span_features,
    save_span_net_checkpoint,
)
from videntra.retrieval.alignment import _solve_pairwise_soft_dp


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _build_channel_mode_tensors(
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
    *,
    channel_mode: str,
    build_lgb_spans: bool = True,
    rng_seed: int = DEFAULT_UPGRADE_SEED,
    max_pos_per_ev: int = 60,
    max_neg_per_ev: int = 120,
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build `(seq_x, y_iou, y_frame, ...)` & LGBM spans under `3bb` or `1bb_sig400`."""
    if channel_mode not in ("3bb", "1bb_sig400"):
        raise ValueError(f"Unsupported channel_mode: {channel_mode!r}")

    fdata, tmap, tvecs = store["frame_data"], store["text_str_to_idx"], store["text_vecs"]
    ta48, tb48 = np.triu_indices(48)
    rng = np.random.default_rng(rng_seed)

    seq_list, iou_list, fr_list = [], [], []
    offsets = [0]
    pts_list, durs_list, gts_list, gte_list, gta_list, gtb_list = [], [], [], [], [], []
    lgb_x_chunks, lgb_y_chunks = [], []

    backbones = ("pe_bigg", "pe_l", "sig400") if channel_mode == "3bb" else ("sig400",)
    for r in manifest["activitynet"]["records"]:
        if r.get("task_kind") != "captions" or r.get("annotation_source") == "val_2":
            continue
        vid = str(r["video_id"])
        fkey = f"full::{vid}"
        if fkey not in fdata:
            continue
        fd = fdata[fkey]
        ts = fd["pts_sec"].astype(np.float64)
        if len(ts) != 48:
            continue
        dur = max(float(r["duration_sec"]), float(fd.get("duration", 0.0)))
        le, re_e = _voronoi_frame_edges(ts.tolist(), dur)
        le_a, re_a = np.asarray(le, dtype=np.float64), np.asarray(re_e, dtype=np.float64)
        evs = list(r["events"])
        k_ev = len(evs)
        if not all(str(ev["text"]).strip() in tmap for ev in evs):
            continue

        curves: dict[str, np.ndarray] = {}
        embs: dict[str, np.ndarray] = {}
        for b in backbones:
            mat = np.zeros((k_ev, 48), dtype=np.float32)
            for i, ev in enumerate(evs):
                mat[i] = fd[b] @ tvecs[b][tmap[str(ev["text"]).strip()]]
            curves[b] = mat
            embs[b] = fd[b]

        fctx = extract_multievent_frame_features(ts, dur, curves, frame_embeddings_by_backbone=embs, weights=DEFAULT_WEIGHTS)
        seq_list.append(fctx["seq_x"].astype(np.float16))

        y_iou = np.zeros((k_ev, len(ta48)), dtype=np.float32)
        y_fr = np.zeros((k_ev, 48, 3), dtype=np.float32)
        for i, ev in enumerate(evs):
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            inter = np.maximum(0.0, np.minimum(re_a[tb48], ge) - np.maximum(le_a[ta48], gs))
            union = np.maximum(re_a[tb48], ge) - np.minimum(le_a[ta48], gs)
            y_iou[i] = np.where(union > 0.0, inter / union, 0.0).astype(np.float32)

            inside = ((re_a > gs) & (le_a < ge)).astype(np.float32)
            step_t = dur / 48.0
            sig_g = max(step_t * 1.2, 2.0)
            y_fr[i, :, 0] = inside
            y_fr[i, :, 1] = np.exp(-0.5 * ((ts - gs) / sig_g) ** 2).astype(np.float32)
            y_fr[i, :, 2] = np.exp(-0.5 * ((ts - ge) / sig_g) ** 2).astype(np.float32)

            a_gt = int(np.argmin(np.abs(ts - gs)))
            b_gt = int(np.argmin(np.abs(ts - ge)))
            gts_list.append(gs)
            gte_list.append(ge)
            gta_list.append(a_gt)
            gtb_list.append(max(a_gt, b_gt))

        iou_list.append(y_iou.astype(np.float16))
        fr_list.append(y_fr.astype(np.float16))
        pts_list.append(ts.astype(np.float32))
        durs_list.append(float(dur))
        offsets.append(offsets[-1] + k_ev)

        if build_lgb_spans:
            x_sp, _, _, _, _ = extract_multievent_span_features(ts, dur, fctx)
            for i in range(k_ev):
                yy = y_iou[i]
                pos = np.where(yy >= 0.5)[0]
                hard_n = np.where((yy >= 0.20) & (yy < 0.5))[0]
                easy_n = np.where(yy < 0.20)[0]
                sel_p = pos if len(pos) <= max_pos_per_ev else rng.choice(pos, max_pos_per_ev, replace=False)
                n_h = min(len(hard_n), max_neg_per_ev // 2)
                n_e = min(len(easy_n), max_neg_per_ev - n_h)
                sel_hn = hard_n if len(hard_n) <= n_h else rng.choice(hard_n, n_h, replace=False)
                sel_en = easy_n if len(easy_n) <= n_e else rng.choice(easy_n, n_e, replace=False)
                sel = np.concatenate([sel_p, sel_hn, sel_en])
                lgb_x_chunks.append(x_sp[i, sel])
                lgb_y_chunks.append(yy[sel])

    packed = {
        "seq_x": np.concatenate(seq_list, axis=0),
        "y_iou": np.concatenate(iou_list, axis=0),
        "y_frame": np.concatenate(fr_list, axis=0),
        "query_offsets": np.asarray(offsets, dtype=np.int32),
        "pts_sec": np.stack(pts_list, axis=0),
        "durations": np.asarray(durs_list, dtype=np.float32),
        "gt_starts": np.asarray(gts_list, dtype=np.float32),
        "gt_ends": np.asarray(gte_list, dtype=np.float32),
        "gt_a_idx": np.asarray(gta_list, dtype=np.int32),
        "gt_b_idx": np.asarray(gtb_list, dtype=np.int32),
    }
    return packed, (np.vstack(lgb_x_chunks), np.concatenate(lgb_y_chunks))


def _train_span_net_v4(
    train_npz: Path,
    val_npz: Path,
    out_dir: Path,
    *,
    epochs: int = 35,
    seeds: Sequence[int] = (42, 102, 202),
    d_hid: int = 96,
    d_sp: int = 64,
    use_span_2d_conv: bool = True,
    rank_loss_weight: float = 0.0,
    rank_margin: float = 0.25,
    channel_mode: str = "3bb",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    tr_d = np.load(train_npz, allow_pickle=False)
    va_d = np.load(val_npz, allow_pickle=False)
    ta48, tb48 = np.triu_indices(48)
    ta48_t = torch.from_numpy(ta48).long().to(dev)
    tb48_t = torch.from_numpy(tb48).long().to(dev)

    def _unpack_split(d: Any, compute_rank_pairs: bool) -> tuple[list[dict[str, Any]], int]:
        seq_x = d["seq_x"].astype(np.float32)
        y_iou = d["y_iou"].astype(np.float32)
        y_fr = d["y_frame"].astype(np.float32)
        offs = d["query_offsets"].astype(np.int64)
        pts = d["pts_sec"].astype(np.float64)
        durs = d["durations"].astype(np.float64)
        gt_s = d["gt_starts"].astype(np.float64)
        gt_e = d["gt_ends"].astype(np.float64)
        gt_a = d["gt_a_idx"].astype(np.int64)
        gt_b = d["gt_b_idx"].astype(np.int64)
        items = []
        usable_rank = 0
        for qi in range(len(offs) - 1):
            st, en = int(offs[qi]), int(offs[qi + 1])
            k_ev = en - st
            m_v = seq_x.shape[1]
            idx_1d = np.arange(m_v, dtype=np.float32)
            tr_tgt = None
            if k_ev > 1:
                tr_tgt_arr = np.zeros((k_ev - 1, m_v, m_v), dtype=np.float32)
                for k_i in range(k_ev - 1):
                    d_bp = (idx_1d[:, None] - float(gt_b[st + k_i])) ** 2
                    d_ac = (idx_1d[None, :] - float(gt_a[st + k_i + 1])) ** 2
                    tr_tgt_arr[k_i] = np.exp(-0.5 * (d_bp + d_ac) / 4.0)
                tr_tgt = torch.from_numpy(tr_tgt_arr).to(dev)
            le, re_e = _voronoi_frame_edges(pts[qi].tolist(), float(durs[qi]))
            yi_q = y_iou[st:en]
            pos_flat = None
            inv_mask = None
            if compute_rank_pairs:
                best_pos = np.argmax(yi_q, axis=1)
                best_vals = yi_q[np.arange(k_ev), best_pos]
                wrong_mask_np = yi_q >= 0.45
                if np.all(best_vals >= 0.5) and np.all(np.any(~wrong_mask_np, axis=1)):
                    pos_flat = torch.from_numpy(best_pos.astype(np.int64)).to(dev)
                    inv_mask = torch.from_numpy(wrong_mask_np).to(dev)
                    usable_rank += 1
            items.append({
                "x": torch.from_numpy(seq_x[st:en]).to(dev),
                "y_iou": torch.from_numpy(yi_q).to(dev),
                "y_p05": torch.from_numpy((yi_q >= 0.5).astype(np.float32)).to(dev),
                "y_fr": torch.from_numpy(y_fr[st:en]).to(dev),
                "tr_tgt": tr_tgt,
                "pos_flat": pos_flat,
                "inv_mask": inv_mask,
                "le": np.asarray(le, dtype=np.float64),
                "re": np.asarray(re_e, dtype=np.float64),
                "gt_s": gt_s[st:en],
                "gt_e": gt_e[st:en],
                "k_ev": k_ev,
            })
        return items, usable_rank

    tr_items, n_rank_usable = _unpack_split(tr_d, compute_rank_pairs=True)
    va_items, _ = _unpack_split(va_d, compute_rank_pairs=False)
    tr_d.close()
    va_d.close()
    print(f"[v4-train:{channel_mode}] usable rank-pair queries={n_rank_usable}/{len(tr_items)} (w_rank={rank_loss_weight})", flush=True)

    pos_w = torch.tensor(4.0, device=dev)
    tr_buckets: dict[int, list[dict[str, Any]]] = {}
    for it in tr_items:
        tr_buckets.setdefault(int(it["k_ev"]), []).append(it)
    va_buckets: dict[int, list[dict[str, Any]]] = {}
    for it in va_items:
        va_buckets.setdefault(int(it["k_ev"]), []).append(it)

    def _eval_val_metrics(mdl: CrossEventSpanNet) -> tuple[float, float, float]:
        mdl.eval()
        chain_hits = 0
        ev_hits = 0
        ev_tot = 0
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for bk_items in va_buckets.values():
                for st in range(0, len(bk_items), 32):
                    chunk = bk_items[st : st + 32]
                    bx = torch.stack([c["x"] for c in chunk], dim=0)
                    by_iou = torch.stack([c["y_iou"] for c in chunk], dim=0)
                    iou_l, p05_l, _, pb = mdl.forward_batch(bx)
                    val_loss_sum += float(F.mse_loss(torch.sigmoid(iou_l), by_iou).item()) * len(chunk)
                    val_n += len(chunk)
                    p_iou_b = torch.sigmoid(iou_l).cpu().numpy()
                    p_05_b = np.clip(torch.sigmoid(p05_l).cpu().numpy(), 1e-5, 1.0 - 1e-5)
                    pb_b = pb.cpu().numpy().astype(np.float64) * 0.08 if pb is not None else None
                    for idx, it in enumerate(chunk):
                        k_ev = it["k_ev"]
                        emit = np.full((k_ev, 48, 48), -np.inf, dtype=np.float64)
                        emit[:, ta48, tb48] = 0.75 * p_iou_b[idx] + 0.15 * np.log(p_05_b[idx])
                        pb_np = pb_b[idx] if pb_b is not None else None
                        sol_res = _solve_pairwise_soft_dp(
                            emit, pair_transition_bonus=pb_np, w_gap=1.0, w_ov=0.8, w_edge=0.25,
                            max_ov_ratio=0.35, enforce_end_order=True, k_scale_overlap=True,
                        )
                        if sol_res is None:
                            ev_tot += k_ev
                            continue
                        _, spans_idx = sol_res
                        all_ok = True
                        for i, (a, b) in enumerate(spans_idx):
                            ps, pe = float(it["le"][a]), float(it["re"][b])
                            gs, ge = float(it["gt_s"][i]), float(it["gt_e"][i])
                            inter = max(0.0, min(pe, ge) - max(ps, gs))
                            union = max(pe, ge) - min(ps, gs)
                            tiou = inter / union if union > 0.0 else 0.0
                            ev_tot += 1
                            if tiou >= 0.5:
                                ev_hits += 1
                            else:
                                all_ok = False
                        if all_ok:
                            chain_hits += 1
        return chain_hits / max(1, len(va_items)), ev_hits / max(1, ev_tot), val_loss_sum / max(1, val_n)

    def _compute_batch_chain_rank_loss(
        iou_l: torch.Tensor,
        p05_l: torch.Tensor,
        pb: torch.Tensor | None,
        chunk: Sequence[dict[str, Any]],
    ) -> torch.Tensor:
        # Vectorized differentiable margin loss replacing worst event k* with hardest negative (tIoU < 0.45)
        valid_idx = [i for i, c in enumerate(chunk) if c["pos_flat"] is not None and c["inv_mask"] is not None]
        if not valid_idx:
            return torch.zeros((), device=dev)

        e_score = 0.45 * torch.sigmoid(iou_l) + 0.10 * F.logsigmoid(p05_l)  # (B, K, 1176)
        ek = e_score[valid_idx]  # (Bv, K, 1176)
        bv_sz, k_ev, _ = ek.shape
        pos_flat = torch.stack([chunk[i]["pos_flat"] for i in valid_idx], dim=0)  # (Bv, K)
        inv_mask = torch.stack([chunk[i]["inv_mask"] for i in valid_idx], dim=0)  # (Bv, K, 1176)

        pos_emits = ek.gather(2, pos_flat.unsqueeze(2)).squeeze(2)  # (Bv, K)
        neg_flat = torch.argmax(ek.detach().masked_fill(inv_mask, -1e9), dim=2)  # (Bv, K)
        neg_emits = ek.gather(2, neg_flat.unsqueeze(2)).squeeze(2)  # (Bv, K)

        k_star = torch.argmin((pos_emits - neg_emits).detach(), dim=1)  # (Bv,)
        b_ar = torch.arange(bv_sz, device=dev)

        s_pos = pos_emits[b_ar, k_star]
        s_neg = neg_emits[b_ar, k_star]

        a_pos = ta48_t[pos_flat]  # (Bv, K)
        b_pos = tb48_t[pos_flat]  # (Bv, K)
        a_pos_k = a_pos[b_ar, k_star]
        b_pos_k = b_pos[b_ar, k_star]
        neg_k_flat = neg_flat[b_ar, k_star]
        a_neg_k = ta48_t[neg_k_flat]
        b_neg_k = tb48_t[neg_k_flat]

        if k_ev >= 2:
            m_first = (k_star == 0).float()
            m_last = (k_star == (k_ev - 1)).float()
            s_pos = s_pos - m_first * 0.25 * (a_pos_k.float() / 48.0) - m_last * 0.25 * ((47.0 - b_pos_k.float()) / 48.0)
            s_neg = s_neg - m_first * 0.25 * (a_neg_k.float() / 48.0) - m_last * 0.25 * ((47.0 - b_neg_k.float()) / 48.0)

            eff_wg = 1.0 / (1.0 + 0.08 * max(0, k_ev - 4))
            eff_wo = 0.8 * (1.0 + 0.15 * max(0, k_ev - 4))
            pb_v = pb[valid_idx] if pb is not None else None

            def _pair_sc_vec(kp: torch.Tensor, bp_t: torch.Tensor, ac_t: torch.Tensor) -> torch.Tensor:
                gap_f = torch.clamp(ac_t - bp_t - 1, min=0).float() / 48.0
                ov_f = torch.clamp(bp_t - ac_t + 1, min=0).float() / 48.0
                val = -eff_wg * gap_f - eff_wo * ov_f
                if pb_v is not None and pb_v.shape[1] > 0:
                    val = val + 0.08 * pb_v[b_ar, kp, bp_t, ac_t]
                return val

            m_left = (k_star > 0).float()
            kp_l = (k_star - 1).clamp(min=0)
            bp_l = b_pos[b_ar, kp_l]
            s_pos = s_pos + m_left * _pair_sc_vec(kp_l, bp_l, a_pos_k)
            s_neg = s_neg + m_left * _pair_sc_vec(kp_l, bp_l, a_neg_k)

            m_right = (k_star < (k_ev - 1)).float()
            kp_r = k_star.clamp(max=k_ev - 2)
            ac_r = a_pos[b_ar, (k_star + 1).clamp(max=k_ev - 1)]
            s_pos = s_pos + m_right * _pair_sc_vec(kp_r, b_pos_k, ac_r)
            s_neg = s_neg + m_right * _pair_sc_vec(kp_r, b_neg_k, ac_r)

        return F.relu(float(rank_margin) - (s_pos - s_neg)).mean()

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_reports: list[dict[str, Any]] = []
    ckpt_names: list[str] = []
    for seed in [int(s) for s in seeds]:
        t_s0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = CrossEventSpanNet(
            d_in=24, d_hid=int(d_hid), d_sp=int(d_sp), base_m=48, dropout=0.12, use_span_2d_conv=use_span_2d_conv
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=1e-4)

        best_score = -1e9
        best_metrics: dict[str, Any] = {}
        ckpt_p = out_dir / f"cross_event_span_net_s{seed}.pt"

        for ep in range(int(epochs)):
            model.train()
            batches: list[list[dict[str, Any]]] = []
            for bk_items in tr_buckets.values():
                perm = rng.permutation(len(bk_items))
                for st in range(0, len(perm), 32):
                    batches.append([bk_items[int(idx)] for idx in perm[st : st + 32]])
            b_order = rng.permutation(len(batches))

            ep_loss_sum = torch.zeros((), device=dev)
            n_batches = max(1, len(b_order))
            for bi in b_order:
                chunk = batches[int(bi)]
                opt.zero_grad(set_to_none=True)
                bx = torch.stack([c["x"] for c in chunk], dim=0)
                by_iou = torch.stack([c["y_iou"] for c in chunk], dim=0)
                by_p05 = torch.stack([c["y_p05"] for c in chunk], dim=0)
                by_fr = torch.stack([c["y_fr"] for c in chunk], dim=0)
                iou_l, p05_l, fr_l, pb = model.forward_batch(bx)
                p_iou = torch.sigmoid(iou_l)
                l_iou = F.binary_cross_entropy_with_logits(iou_l, by_iou) + 3.0 * F.smooth_l1_loss(p_iou, by_iou, beta=0.08)
                l_p05 = F.binary_cross_entropy_with_logits(p05_l, by_p05, pos_weight=pos_w)
                l_fr = F.binary_cross_entropy_with_logits(fr_l, by_fr)
                loss_mean = l_iou + 0.40 * l_p05 + 0.50 * l_fr
                if pb is not None and chunk[0]["tr_tgt"] is not None:
                    b_tr_tgt = torch.stack([c["tr_tgt"] for c in chunk], dim=0)
                    loss_mean = loss_mean + 0.18 * F.binary_cross_entropy_with_logits(pb * 3.0, b_tr_tgt)
                if float(rank_loss_weight) > 0.0:
                    l_rank = _compute_batch_chain_rank_loss(iou_l, p05_l, pb, chunk)
                    loss_mean = loss_mean + float(rank_loss_weight) * l_rank
                if not torch.isfinite(loss_mean):
                    raise FloatingPointError(f"Non-finite training loss at seed={seed}, ep={ep+1}: {loss_mean.item()}")
                loss_mean.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss_sum = ep_loss_sum + loss_mean.detach()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == int(epochs) - 1):
                tr_loss_val = float((ep_loss_sum / float(n_batches)).item())
                c_hit, e_hit, v_loss = _eval_val_metrics(model)
                sel_sc = c_hit + 0.40 * e_hit - 0.10 * v_loss
                print(
                    f"[v4-train:{channel_mode}:w{rank_loss_weight}] seed={seed} ep={ep+1}/{epochs} "
                    f"loss={tr_loss_val:.4f} chain={c_hit:.4f} ev={e_hit:.4f} ({time.perf_counter()-t_s0:.1f}s)",
                    flush=True,
                )
                if sel_sc > best_score:
                    best_score = sel_sc
                    best_metrics = {
                        "seed": seed,
                        "best_epoch": ep + 1,
                        "val_chain_hit_at_1": round(c_hit, 6),
                        "val_per_event_tiou_05": round(e_hit, 6),
                        "val_mse": round(v_loss, 6),
                    }
                    save_span_net_checkpoint(model, ckpt_p)

        seed_reports.append(best_metrics)
        ckpt_names.append(ckpt_p.name)
        print(f"[v4-train-best] {best_metrics} elapsed={time.perf_counter()-t_s0:.1f}s", flush=True)

    peak_alloc = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(0)) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    _free_cuda()

    receipt = {
        "status": "validated",
        "backend": "local",
        "device": dev,
        "channel_mode": channel_mode,
        "rank_loss_weight": float(rank_loss_weight),
        "rank_margin": float(rank_margin),
        "usable_rank_queries": n_rank_usable,
        "use_span_2d_conv": bool(use_span_2d_conv),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "val_source": "train_clean_internal_val",
        "train_queries": len(tr_items),
        "val_queries": len(va_items),
        "epochs": int(epochs),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seed_reports": seed_reports,
        "ckpt_files": ckpt_names,
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def _cmd_train(args: argparse.Namespace) -> None:
    work_root = args.work_root
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_exists and (out_dir / "train_receipt.json").is_file() and (out_dir / "lgbm_iou_reg.txt").is_file():
        print(f"[v4-train] Reusing existing model in {out_dir}", flush=True)
        return

    tr_full = json.loads((work_root / "splits" / "train_clean_manifest.json").read_text(encoding="utf-8"))
    tr_sub, va_int = _split_train_clean_internal(tr_full, val_count=300, seed=DEFAULT_UPGRADE_SEED)
    tr_store = _load_split_feature_store(work_root, "train_clean")
    print(f"[v4-train] Building {args.channel_mode} train_clean (2100/300) tensors...", flush=True)
    tr_packed, tr_lgb = _build_channel_mode_tensors(tr_sub, tr_store, channel_mode=args.channel_mode, build_lgb_spans=True)
    va_packed, va_lgb = _build_channel_mode_tensors(
        va_int, tr_store, channel_mode=args.channel_mode, build_lgb_spans=True, max_pos_per_ev=60, max_neg_per_ev=120
    )
    tr_npz = out_dir / "train_sub_48f_packed.npz"
    va_npz = out_dir / "internal_val_48f_packed.npz"
    np.savez_compressed(tr_npz, **tr_packed)
    np.savez_compressed(va_npz, **va_packed)
    del tr_packed, va_packed, tr_store
    gc.collect()

    _train_span_net_v4(
        tr_npz,
        va_npz,
        out_dir,
        epochs=int(args.epochs),
        seeds=(42, 102, 202),
        use_span_2d_conv=True,
        rank_loss_weight=float(args.rank_loss_weight),
        rank_margin=float(args.rank_margin),
        channel_mode=args.channel_mode,
    )
    print(f"[v4-train] Fitting SpanGrounderLGBM ({args.channel_mode})...", flush=True)
    lgb_model = SpanGrounderLGBM.fit(
        tr_lgb[0],
        tr_lgb[1],
        X_val=va_lgb[0],
        y_val_iou=va_lgb[1],
        num_boost_round=500,
        num_leaves=63,
        learning_rate=0.05,
        seed=DEFAULT_UPGRADE_SEED,
        num_threads=4,
    )
    lgb_model.save(out_dir)
    tr_npz.unlink(missing_ok=True)
    va_npz.unlink(missing_ok=True)


def _cmd_sweep_tune(args: argparse.Namespace) -> None:
    work_root = args.work_root
    gdir = args.out_dir
    rdir = args.receipt_dir if args.receipt_dir is not None else gdir
    rdir.mkdir(parents=True, exist_ok=True)
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    grounder = JointMultiEventGrounder.from_dir(gdir, device=dev)
    tune_cache = _precompute_candidate_emissions(
        "tune", work_root, grounder, hp, qb, use_dense128=bool(args.dense128), direct_high_res=bool(args.direct_high_res)
    )
    del grounder
    _free_cuda()

    rows: list[dict[str, Any]] = []
    weights = [(0.45, 0.10, 0.55, 0.10), (0.55, 0.12, 0.45, 0.08), (0.65, 0.15, 0.35, 0.06)]
    dps = [(0.6, 0.5, 0.15), (0.8, 0.6, 0.2), (1.0, 0.8, 0.25), (0.5, 0.7, 0.15)]
    for w_ni, w_np, w_li, w_lp in weights:
        for wg, wo, we in dps:
            for max_ov in (0.35, 0.50):
                cfg = {
                    "w_net_iou": w_ni,
                    "w_net_logp": w_np,
                    "w_lgb_iou": w_li,
                    "w_lgb_logp": w_lp,
                    "w_pair_net": 0.08,
                    "w_gap": wg,
                    "w_ov": wo,
                    "w_edge": we,
                    "max_ov_ratio": max_ov,
                    "enforce_end_order": True,
                    "k_scale_overlap": True,
                }
                dec = _decode_cache_spans_v3(tune_cache, cfg)
                for w_dp_r in (0.75, 1.5, 2.5):
                    ev = _score_decoded_cache(tune_cache, dec, w_dp_r)
                    m = ev["metrics"]
                    k_ge4 = float(m["by_chain_length"][">=4"]["full_chain_hit_at_1"])
                    obj = float(m["full_chain_hit_at_1"]) + 0.15 * k_ge4 + 0.05 * float(m["per_event_tiou_05_rate"])
                    rows.append({
                        "obj": round(obj, 6),
                        "cfg": {
                            **cfg,
                            "w_dp_rank": w_dp_r,
                            "use_dense128": bool(args.dense128),
                            "direct_high_res": bool(args.direct_high_res),
                        },
                        "metrics": m,
                    })
    rows.sort(key=lambda r: -r["obj"])
    receipt = {"grounder_dir": str(gdir), "best_cfg": rows[0]["cfg"], "best_tune_metrics": rows[0]["metrics"], "top5": rows[:5]}
    out_p = rdir / "tune_sweep_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sweep-tune] Best on Tune 400q: {rows[0]['metrics']['full_chain_hit_at_1']} (ge4={rows[0]['metrics']['by_chain_length']['>=4']['full_chain_hit_at_1']}) -> {out_p}", flush=True)


def _cmd_confirm_valid(args: argparse.Namespace) -> None:
    work_root = args.work_root
    gdir = args.out_dir
    rdir = args.receipt_dir if args.receipt_dir is not None else gdir
    rdir.mkdir(parents=True, exist_ok=True)
    cfg_doc = json.loads(Path(args.cfg_json).read_text(encoding="utf-8"))
    best_cfg = dict(cfg_doc["best_cfg"])
    use_dense = bool(best_cfg.get("use_dense128", False))
    direct_hr = bool(best_cfg.get("direct_high_res", False))

    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    g_cand = JointMultiEventGrounder.from_dir(gdir, device=dev)
    vc_cand_cache = _precompute_candidate_emissions(
        "valid_confirm", work_root, g_cand, hp, qb, use_dense128=use_dense, direct_high_res=direct_hr
    )
    del g_cand
    _free_cuda()

    g_v3 = JointMultiEventGrounder.from_dir(work_root / "grounder_v3", device=dev)
    vc_v3_cache = _precompute_candidate_emissions("valid_confirm", work_root, g_v3, hp, qb, use_dense128=False)
    del g_v3
    _free_cuda()

    v3_cfg = {
        "w_net_iou": 0.45,
        "w_net_logp": 0.10,
        "w_lgb_iou": 0.55,
        "w_lgb_logp": 0.10,
        "w_pair_net": 0.08,
        "w_gap": 1.0,
        "w_ov": 0.8,
        "w_edge": 0.25,
        "max_ov_ratio": 0.35,
        "enforce_end_order": True,
        "k_scale_overlap": True,
        "w_dp_rank": 1.5,
    }
    vc_cand_ev = _score_decoded_cache(vc_cand_cache, _decode_cache_spans_v3(vc_cand_cache, best_cfg), float(best_cfg["w_dp_rank"]))
    vc_v3_ev = _score_decoded_cache(vc_v3_cache, _decode_cache_spans_v3(vc_v3_cache, v3_cfg), float(v3_cfg["w_dp_rank"]))

    gids = [str(q["source_group_id"]) for q in vc_cand_cache["queries"]]
    ci_vs_v3 = paired_source_group_bootstrap_ci(vc_cand_ev["per_query_hits"], vc_v3_ev["per_query_hits"], gids, seed=20261128)
    cand_ge4 = float(vc_cand_ev["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"])
    v3_ge4 = float(vc_v3_ev["metrics"]["by_chain_length"][">=4"]["full_chain_hit_at_1"])
    overall_imp = bool(vc_cand_ev["metrics"]["full_chain_hit_at_1"] > vc_v3_ev["metrics"]["full_chain_hit_at_1"])
    ge4_imp = bool(cand_ge4 > v3_ge4)
    out = {
        "candidate_dir": str(gdir),
        "frozen_cfg": best_cfg,
        "valid_confirm_candidate": vc_cand_ev["metrics"],
        "valid_confirm_v3_champion": vc_v3_ev["metrics"],
        "ci95_candidate_vs_v3": ci_vs_v3,
        "cand_overall_improved": overall_imp,
        "cand_ge4_improved": ge4_imp,
        "promote": bool(overall_imp and ge4_imp),
    }
    out_p = rdir / "valid_confirm_receipt.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[confirm-valid]", json.dumps(out, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounder v4 modular trainer & split-isolated evaluator")
    parser.add_argument("--mode", choices=["train", "sweep-tune", "confirm-valid"], required=True)
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--receipt-dir", type=Path, default=None)
    parser.add_argument("--channel-mode", choices=["3bb", "1bb_sig400"], default="3bb")
    parser.add_argument("--rank-loss-weight", type=float, default=0.0)
    parser.add_argument("--rank-margin", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--skip-if-exists", action="store_true", default=False)
    parser.add_argument("--dense128", action="store_true", default=False)
    parser.add_argument("--direct-high-res", action="store_true", default=False)
    parser.add_argument("--cfg-json", type=Path, default=None)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.mode == "train":
        _cmd_train(args)
    elif args.mode == "sweep-tune":
        _cmd_sweep_tune(args)
    else:
        if args.cfg_json is None:
            raise ValueError("--cfg-json required for --mode confirm-valid")
        _cmd_confirm_valid(args)


if __name__ == "__main__":
    main()
