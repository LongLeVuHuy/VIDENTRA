"""Grounder v5 Trainer: 32d Inter-Clause/Multi-Scale Features, ListNet, Over-Length Penalty, Multi-Res & Serving-Aligned Checkpoint Selection."""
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
    _split_train_clean_internal,
    _voronoi_frame_edges,
)
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.localization.span_grounder import (
    NUM_FRAME_FEATURES_V5,
    CrossEventSpanNet,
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


def _build_v5_tensors(
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
    *,
    channel_mode: str,
    rng_seed: int = DEFAULT_UPGRADE_SEED,
    max_pos_per_ev: int = 60,
    max_neg_per_ev: int = 120,
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build `(32d seq_x, y_iou, overlen_mask, ...)` & chain-weighted LGBM spans for `3bb` or `1bb_sig400`."""
    if channel_mode not in ("3bb", "1bb_sig400"):
        raise ValueError(f"Unsupported channel_mode: {channel_mode!r}")

    fdata, tmap, tvecs = store["frame_data"], store["text_str_to_idx"], store["text_vecs"]
    ta48, tb48 = np.triu_indices(48)
    rng = np.random.default_rng(rng_seed)

    seq_list, iou_list, fr_list, ovl_list = [], [], [], []
    offsets = [0]
    pts_list, durs_list, gts_list, gte_list, gta_list, gtb_list = [], [], [], [], [], []
    lgb_x_chunks, lgb_y_chunks, lgb_w_chunks = [], [], []
    val_lgb_meta: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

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

        t_idxs = [int(tmap[str(ev["text"]).strip()]) for ev in evs]
        cl_txts = [str(ev["text"]).strip() for ev in evs]
        cl_rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        cl_embs = tvecs["sig400"][t_idxs].astype(np.float32)

        curves: dict[str, np.ndarray] = {}
        embs: dict[str, np.ndarray] = {}
        for b in backbones:
            curves[b] = (tvecs[b][t_idxs] @ fd[b].T).astype(np.float32)
            embs[b] = fd[b]

        fctx = extract_multievent_frame_features(
            ts, dur, curves,
            frame_embeddings_by_backbone=embs,
            weights=DEFAULT_WEIGHTS,
            clause_embeddings=cl_embs,
            clause_texts=cl_txts,
            relations_to_prev=cl_rels,
            use_v5_features=True,
        )
        seq_list.append(fctx["seq_x"].astype(np.float16))

        y_iou = np.zeros((k_ev, len(ta48)), dtype=np.float32)
        ovl_m = np.zeros((k_ev, len(ta48)), dtype=np.float32)
        y_fr = np.zeros((k_ev, 48, 3), dtype=np.float32)
        sp_durs = np.maximum(0.05, re_a[tb48] - le_a[ta48])
        for i, ev in enumerate(evs):
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            gdur = max(0.05, ge - gs)
            inter = np.maximum(0.0, np.minimum(re_a[tb48], ge) - np.maximum(le_a[ta48], gs))
            union = np.maximum(re_a[tb48], ge) - np.minimum(le_a[ta48], gs)
            yy = np.where(union > 0.0, inter / union, 0.0).astype(np.float32)
            y_iou[i] = yy
            ovl_m[i] = ((sp_durs > 1.5 * gdur) & (yy >= 0.15) & (yy < 0.50)).astype(np.float32)

            inside = ((re_a > gs) & (le_a < ge)).astype(np.float32)
            sig_g = max((dur / 48.0) * 1.2, 2.0)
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
        ovl_list.append(ovl_m.astype(np.float16))
        fr_list.append(y_fr.astype(np.float16))
        pts_list.append(ts.astype(np.float32))
        durs_list.append(float(dur))
        offsets.append(offsets[-1] + k_ev)

        x_sp, _, _, _, _ = extract_multievent_span_features(ts, dur, fctx)
        w_q = float(np.sqrt(float(k_ev) / 3.0))
        val_lgb_meta.append((x_sp.astype(np.float32), ta48, tb48, k_ev))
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
            lgb_w_chunks.append(np.full(len(sel), w_q, dtype=np.float32))

    packed = {
        "seq_x": np.concatenate(seq_list, axis=0),
        "y_iou": np.concatenate(iou_list, axis=0),
        "overlen_mask": np.concatenate(ovl_list, axis=0),
        "y_frame": np.concatenate(fr_list, axis=0),
        "query_offsets": np.asarray(offsets, dtype=np.int32),
        "pts_sec": np.stack(pts_list, axis=0),
        "durations": np.asarray(durs_list, dtype=np.float32),
        "gt_starts": np.asarray(gts_list, dtype=np.float32),
        "gt_ends": np.asarray(gte_list, dtype=np.float32),
        "gt_a_idx": np.asarray(gta_list, dtype=np.int32),
        "gt_b_idx": np.asarray(gtb_list, dtype=np.int32),
    }
    return packed, (np.vstack(lgb_x_chunks), np.concatenate(lgb_y_chunks), np.concatenate(lgb_w_chunks)), val_lgb_meta


def _compute_targets_at_resolution(
    pts_b: np.ndarray,
    durs_b: np.ndarray,
    gt_s_b: list[np.ndarray],
    gt_e_b: list[np.ndarray],
    m_tgt: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Voronoi `y_iou`, `overlen_mask`, `y_frame` at resampled resolution `m_tgt`."""
    ta, tb = np.triu_indices(m_tgt)
    y_iou_l, ovl_l, y_fr_l = [], [], []
    for qi in range(len(gt_s_b)):
        pts0, pts1 = float(pts_b[qi, 0]), float(pts_b[qi, -1])
        dur = float(durs_b[qi])
        ts_m = np.linspace(pts0, pts1, m_tgt, dtype=np.float64)
        le, re_e = _voronoi_frame_edges(ts_m.tolist(), dur)
        le_a, re_a = np.asarray(le, dtype=np.float64), np.asarray(re_e, dtype=np.float64)
        sp_durs = np.maximum(0.05, re_a[tb] - le_a[ta])
        k_ev = len(gt_s_b[qi])
        yi = np.zeros((k_ev, len(ta)), dtype=np.float32)
        om = np.zeros((k_ev, len(ta)), dtype=np.float32)
        yf = np.zeros((k_ev, m_tgt, 3), dtype=np.float32)
        sig_g = max((dur / float(m_tgt)) * 1.2, 2.0)
        for i in range(k_ev):
            gs, ge = float(gt_s_b[qi][i]), float(gt_e_b[qi][i])
            gdur = max(0.05, ge - gs)
            inter = np.maximum(0.0, np.minimum(re_a[tb], ge) - np.maximum(le_a[ta], gs))
            union = np.maximum(re_a[tb], ge) - np.minimum(le_a[ta], gs)
            yy = np.where(union > 0.0, inter / union, 0.0).astype(np.float32)
            yi[i] = yy
            om[i] = ((sp_durs > 1.5 * gdur) & (yy >= 0.15) & (yy < 0.50)).astype(np.float32)
            yf[i, :, 0] = ((re_a > gs) & (le_a < ge)).astype(np.float32)
            yf[i, :, 1] = np.exp(-0.5 * ((ts_m - gs) / sig_g) ** 2).astype(np.float32)
            yf[i, :, 2] = np.exp(-0.5 * ((ts_m - ge) / sig_g) ** 2).astype(np.float32)
        y_iou_l.append(yi)
        ovl_l.append(om)
        y_fr_l.append(yf)
    return np.stack(y_iou_l, axis=0), (np.stack(y_iou_l, axis=0) >= 0.5).astype(np.float32), np.stack(ovl_l, axis=0), np.stack(y_fr_l, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Grounder v5 (32d, ListNet, OverLen, MultiRes, Serving-Aligned Val)")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--channel-mode", choices=["3bb", "1bb_sig400"], default="3bb")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--w-listnet", type=float, default=0.15)
    parser.add_argument("--w-overlen", type=float, default=0.50)
    parser.add_argument("--w-rank", type=float, default=0.15)
    parser.add_argument("--rank-margin", type=float, default=0.12)
    parser.add_argument("--multires-prob", type=float, default=0.35)
    parser.add_argument("--skip-if-exists", action="store_true", default=False)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_exists and (out_dir / "train_receipt.json").is_file() and (out_dir / "lgbm_iou_reg.txt").is_file():
        print(f"[v5-train] Reusing existing {out_dir}", flush=True)
        return

    t_all = time.perf_counter()
    tr_full = json.loads((args.work_root / "splits" / "train_clean_manifest.json").read_text(encoding="utf-8"))
    tr_sub, va_int = _split_train_clean_internal(tr_full, val_count=300, seed=DEFAULT_UPGRADE_SEED)
    tr_store = _load_split_feature_store(args.work_root, "train_clean")

    print(f"[v5-train:{args.channel_mode}] Building 32d train_clean (2100/300) tensors...", flush=True)
    tr_packed, (tr_x_lgb, tr_y_lgb, tr_w_lgb), _ = _build_v5_tensors(tr_sub, tr_store, channel_mode=args.channel_mode)
    va_packed, (va_x_lgb, va_y_lgb, _), va_lgb_meta = _build_v5_tensors(
        va_int, tr_store, channel_mode=args.channel_mode, max_pos_per_ev=60, max_neg_per_ev=120
    )
    del tr_store
    gc.collect()

    # Step 1: Fit chain-weighted SpanGrounderLGBM first so epoch selection uses real serving score (Net + LGBM + PTS-DP)
    print(f"[v5-train:{args.channel_mode}] Fitting chain-weighted SpanGrounderLGBM...", flush=True)
    lgb_model = SpanGrounderLGBM.fit(
        tr_x_lgb, tr_y_lgb,
        sample_weight=tr_w_lgb,
        X_val=va_x_lgb, y_val_iou=va_y_lgb,
        num_boost_round=500, num_leaves=63, learning_rate=0.05,
        seed=DEFAULT_UPGRADE_SEED, num_threads=4,
    )
    lgb_model.save(out_dir)

    # Precompute LGBM validation score grids once per internal_val query
    va_lgb_emits: list[np.ndarray] = []
    for x_sp, ta_v, tb_v, _ in va_lgb_meta:
        li, lp = lgb_model.predict_span_scores(x_sp, ta_v, tb_v, 48, num_threads=4)
        va_lgb_emits.append(0.55 * li[:, ta_v, tb_v] + 0.10 * np.log(np.clip(lp[:, ta_v, tb_v], 1e-5, 1.0 - 1e-5)))
    del tr_x_lgb, tr_y_lgb, tr_w_lgb, va_x_lgb, va_y_lgb, va_lgb_meta
    gc.collect()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    ta48, tb48 = np.triu_indices(48)
    ta48_t = torch.from_numpy(ta48).long().to(dev)
    tb48_t = torch.from_numpy(tb48).long().to(dev)

    def _unpack(p: dict[str, np.ndarray], compute_rank: bool) -> list[dict[str, Any]]:
        sx = p["seq_x"].astype(np.float32)
        yi = p["y_iou"].astype(np.float32)
        om = p["overlen_mask"].astype(np.float32)
        yf = p["y_frame"].astype(np.float32)
        offs = p["query_offsets"].astype(np.int64)
        pts = p["pts_sec"].astype(np.float64)
        durs = p["durations"].astype(np.float64)
        gs = p["gt_starts"].astype(np.float64)
        ge = p["gt_ends"].astype(np.float64)
        ga = p["gt_a_idx"].astype(np.int64)
        gb = p["gt_b_idx"].astype(np.int64)
        items = []
        for qi in range(len(offs) - 1):
            st, en = int(offs[qi]), int(offs[qi + 1])
            k_ev = en - st
            idx_1d = np.arange(48, dtype=np.float32)
            tr_tgt = None
            if k_ev > 1:
                tr_arr = np.zeros((k_ev - 1, 48, 48), dtype=np.float32)
                for k_i in range(k_ev - 1):
                    d_bp = (idx_1d[:, None] - float(gb[st + k_i])) ** 2
                    d_ac = (idx_1d[None, :] - float(ga[st + k_i + 1])) ** 2
                    tr_arr[k_i] = np.exp(-0.5 * (d_bp + d_ac) / 4.0)
                tr_tgt = torch.from_numpy(tr_arr).to(dev)
            yi_q = yi[st:en]
            pos_flat, inv_mask = None, None
            if compute_rank:
                bp = np.argmax(yi_q, axis=1)
                bv = yi_q[np.arange(k_ev), bp]
                wm = yi_q >= 0.45
                if np.all(bv >= 0.5) and np.all(np.any(~wm, axis=1)):
                    pos_flat = torch.from_numpy(bp.astype(np.int64)).to(dev)
                    inv_mask = torch.from_numpy(wm).to(dev)
            le, re_e = _voronoi_frame_edges(pts[qi].tolist(), float(durs[qi]))
            items.append({
                "x": torch.from_numpy(sx[st:en]).to(dev),
                "y_iou": torch.from_numpy(yi_q).to(dev),
                "y_p05": torch.from_numpy((yi_q >= 0.5).astype(np.float32)).to(dev),
                "ovl": torch.from_numpy(om[st:en]).to(dev),
                "y_fr": torch.from_numpy(yf[st:en]).to(dev),
                "tr_tgt": tr_tgt,
                "pos_flat": pos_flat,
                "inv_mask": inv_mask,
                "pts": pts[qi],
                "dur": float(durs[qi]),
                "le": np.asarray(le, dtype=np.float64),
                "re": np.asarray(re_e, dtype=np.float64),
                "gt_s": gs[st:en],
                "gt_e": ge[st:en],
                "k_ev": k_ev,
                "w_q": float(np.sqrt(float(k_ev) / 3.0)),
                "qi": qi,
            })
        return items

    tr_items = _unpack(tr_packed, compute_rank=True)
    va_items = _unpack(va_packed, compute_rank=False)
    del tr_packed, va_packed
    gc.collect()

    pos_w = torch.tensor(4.0, device=dev)
    tr_buckets: dict[int, list[dict[str, Any]]] = {}
    for it in tr_items:
        tr_buckets.setdefault(int(it["k_ev"]), []).append(it)
    va_buckets: dict[int, list[dict[str, Any]]] = {}
    for it in va_items:
        va_buckets.setdefault(int(it["k_ev"]), []).append(it)

    def _compute_rank_loss(iou_l: torch.Tensor, p05_l: torch.Tensor, pb: torch.Tensor | None, chunk: Sequence[dict[str, Any]]) -> torch.Tensor:
        valid_idx = [i for i, c in enumerate(chunk) if c["pos_flat"] is not None and c["inv_mask"] is not None]
        if not valid_idx:
            return torch.zeros((), device=dev)
        ek = (0.45 * torch.sigmoid(iou_l) + 0.10 * F.logsigmoid(p05_l))[valid_idx]
        bv_sz, k_ev, _ = ek.shape
        pos_flat = torch.stack([chunk[i]["pos_flat"] for i in valid_idx], dim=0)
        inv_mask = torch.stack([chunk[i]["inv_mask"] for i in valid_idx], dim=0)
        pos_emits = ek.gather(2, pos_flat.unsqueeze(2)).squeeze(2)
        neg_flat = torch.argmax(ek.detach().masked_fill(inv_mask, -1e9), dim=2)
        neg_emits = ek.gather(2, neg_flat.unsqueeze(2)).squeeze(2)
        k_star = torch.argmin((pos_emits - neg_emits).detach(), dim=1)
        b_ar = torch.arange(bv_sz, device=dev)
        s_pos = pos_emits[b_ar, k_star]
        s_neg = neg_emits[b_ar, k_star]
        a_pos, b_pos = ta48_t[pos_flat], tb48_t[pos_flat]
        a_pos_k, b_pos_k = a_pos[b_ar, k_star], b_pos[b_ar, k_star]
        neg_k = neg_flat[b_ar, k_star]
        a_neg_k, b_neg_k = ta48_t[neg_k], tb48_t[neg_k]
        if k_ev >= 2:
            # Parity with _solve_pairwise_soft_dp (uses max(0, k_ev - 3))
            eff_wg = 1.0 / (1.0 + 0.08 * max(0, k_ev - 3))
            eff_wo = 0.8 * (1.0 + 0.15 * max(0, k_ev - 3))
            pb_v = pb[valid_idx] if pb is not None else None

            def _psc(kp: torch.Tensor, bp_t: torch.Tensor, ac_t: torch.Tensor) -> torch.Tensor:
                gap_f = torch.clamp(ac_t - bp_t - 1, min=0).float() / 48.0
                ov_f = torch.clamp(bp_t - ac_t + 1, min=0).float() / 48.0
                val = -eff_wg * gap_f - eff_wo * ov_f
                if pb_v is not None and pb_v.shape[1] > 0:
                    val = val + 0.08 * pb_v[b_ar, kp, bp_t, ac_t]
                return val

            m_l = (k_star > 0).float()
            kp_l = (k_star - 1).clamp(min=0)
            bp_l = b_pos[b_ar, kp_l]
            s_pos = s_pos + m_l * _psc(kp_l, bp_l, a_pos_k)
            s_neg = s_neg + m_l * _psc(kp_l, bp_l, a_neg_k)

            m_r = (k_star < (k_ev - 1)).float()
            kp_r = k_star.clamp(max=k_ev - 2)
            ac_r = a_pos[b_ar, (k_star + 1).clamp(max=k_ev - 1)]
            s_pos = s_pos + m_r * _psc(kp_r, b_pos_k, ac_r)
            s_neg = s_neg + m_r * _psc(kp_r, b_neg_k, ac_r)
        return F.relu(float(args.rank_margin) - (s_pos - s_neg)).mean()

    def _eval_serving_aligned(mdl: CrossEventSpanNet) -> tuple[float, float, float, float]:
        mdl.eval()
        chain_hits, kge4_hits, kge4_tot, ev_hits, ev_tot = 0, 0, 0, 0, 0
        val_mse_sum, val_n = 0.0, 0
        with torch.no_grad():
            for bk_items in va_buckets.values():
                for st in range(0, len(bk_items), 32):
                    chunk = bk_items[st : st + 32]
                    bx = torch.stack([c["x"] for c in chunk], dim=0)
                    by_iou = torch.stack([c["y_iou"] for c in chunk], dim=0)
                    iou_l, p05_l, fr_l, pb = mdl.forward_batch(bx)
                    val_mse_sum += float(F.mse_loss(torch.sigmoid(iou_l), by_iou).item()) * len(chunk)
                    val_n += len(chunk)
                    p_iou_b = torch.sigmoid(iou_l).cpu().numpy()
                    p_05_b = np.clip(torch.sigmoid(p05_l).cpu().numpy(), 1e-5, 1.0 - 1e-5)
                    fr_b = torch.sigmoid(fr_l).cpu().numpy()
                    pb_b = pb.cpu().numpy().astype(np.float64) * 0.08 if pb is not None else None
                    for idx, it in enumerate(chunk):
                        k_ev = it["k_ev"]
                        emit = np.full((k_ev, 48, 48), -np.inf, dtype=np.float64)
                        fr_st = np.clip(fr_b[idx][:, ta48, 1], 1e-4, 1.0 - 1e-4)
                        fr_en = np.clip(fr_b[idx][:, tb48, 2], 1e-4, 1.0 - 1e-4)
                        emit[:, ta48, tb48] = (
                            0.45 * p_iou_b[idx]
                            + 0.10 * np.log(p_05_b[idx])
                            + va_lgb_emits[it["qi"]]
                            + 0.05 * (np.log(fr_st) + np.log(fr_en))
                        )
                        pb_np = pb_b[idx] if pb_b is not None else None
                        sol = _solve_pairwise_soft_dp(
                            emit,
                            timestamps_sec=it["pts"],
                            v_dur_sec=it["dur"],
                            use_pts_space=True,
                            local_max_ov_ratio=0.55,
                            pair_transition_bonus=pb_np,
                            w_gap=0.35, w_ov=0.8, w_edge=0.0,
                            max_ov_ratio=0.50, enforce_end_order=True, k_scale_overlap=False,
                        )
                        if k_ev >= 4:
                            kge4_tot += 1
                        if sol is None:
                            ev_tot += k_ev
                            continue
                        _, spans_idx = sol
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
                            if k_ev >= 4:
                                kge4_hits += 1
        return (
            chain_hits / max(1, len(va_items)),
            kge4_hits / max(1, kge4_tot),
            ev_hits / max(1, ev_tot),
            val_mse_sum / max(1, val_n),
        )

    seed_reports: list[dict[str, Any]] = []
    ckpt_names: list[str] = []
    for seed in (42, 102, 202):
        t_s0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = CrossEventSpanNet(
            d_in=NUM_FRAME_FEATURES_V5, d_hid=96, d_sp=64, base_m=48, dropout=0.12, use_span_2d_conv=True
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(args.epochs), eta_min=1e-4)

        best_key = (-1.0, -1.0, -1.0)
        best_metrics: dict[str, Any] = {}
        ckpt_p = out_dir / f"cross_event_span_net_s{seed}.pt"

        for ep in range(int(args.epochs)):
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
                b_sz, k_ev, _, d_in = bx.shape
                w_q = torch.tensor([c["w_q"] for c in chunk], device=dev, dtype=torch.float32).view(b_sz, 1, 1)

                use_mr = float(args.multires_prob) > 0.0 and rng.random() < float(args.multires_prob)
                if use_mr:
                    m_tgt = int(rng.choice([32, 64]))
                    bx_in = (
                        F.interpolate(bx.reshape(b_sz * k_ev, 48, d_in).transpose(1, 2), size=m_tgt, mode="linear", align_corners=True)
                        .transpose(1, 2)
                        .reshape(b_sz, k_ev, m_tgt, d_in)
                    )
                    yi_np, yp_np, om_np, yf_np = _compute_targets_at_resolution(
                        np.stack([c["pts"] for c in chunk], axis=0),
                        np.asarray([c["dur"] for c in chunk], dtype=np.float64),
                        [c["gt_s"] for c in chunk],
                        [c["gt_e"] for c in chunk],
                        m_tgt,
                    )
                    by_iou = torch.from_numpy(yi_np).to(dev)
                    by_p05 = torch.from_numpy(yp_np).to(dev)
                    by_ovl = torch.from_numpy(om_np).to(dev)
                    by_fr = torch.from_numpy(yf_np).to(dev)
                    iou_l, p05_l, fr_l, pb = model.forward_batch(bx_in)
                else:
                    by_iou = torch.stack([c["y_iou"] for c in chunk], dim=0)
                    by_p05 = torch.stack([c["y_p05"] for c in chunk], dim=0)
                    by_ovl = torch.stack([c["ovl"] for c in chunk], dim=0)
                    by_fr = torch.stack([c["y_fr"] for c in chunk], dim=0)
                    iou_l, p05_l, fr_l, pb = model.forward_batch(bx)

                p_iou = torch.sigmoid(iou_l)
                l_iou_k = (
                    F.binary_cross_entropy_with_logits(iou_l, by_iou, reduction="none").mean(dim=-1)
                    + 3.0 * F.smooth_l1_loss(p_iou, by_iou, beta=0.08, reduction="none").mean(dim=-1)
                )
                l_p05_k = F.binary_cross_entropy_with_logits(p05_l, by_p05, pos_weight=pos_w, reduction="none").mean(dim=-1)
                l_fr_k = F.binary_cross_entropy_with_logits(fr_l, by_fr, reduction="none").mean(dim=(-1, -2))

                loss_mat = l_iou_k + 0.40 * l_p05_k + 0.50 * l_fr_k
                if float(args.w_listnet) > 0.0:
                    p_gt = F.softmax(by_iou / 0.10, dim=-1)
                    lp_pr = F.log_softmax(iou_l, dim=-1)
                    loss_mat = loss_mat + float(args.w_listnet) * F.kl_div(lp_pr, p_gt, reduction="none").sum(dim=-1)
                if float(args.w_overlen) > 0.0:
                    ovl_pen = ((F.relu(p_iou - by_iou) ** 2) * by_ovl).sum(dim=-1) / torch.clamp(by_ovl.sum(dim=-1), min=1.0)
                    loss_mat = loss_mat + float(args.w_overlen) * ovl_pen

                loss_mean = (loss_mat * w_q.squeeze(-1)).mean()
                if (not use_mr) and pb is not None and chunk[0]["tr_tgt"] is not None:
                    b_tr_tgt = torch.stack([c["tr_tgt"] for c in chunk], dim=0)
                    loss_mean = loss_mean + 0.18 * F.binary_cross_entropy_with_logits(pb * 3.0, b_tr_tgt)
                if (not use_mr) and float(args.w_rank) > 0.0:
                    loss_mean = loss_mean + float(args.w_rank) * _compute_rank_loss(iou_l, p05_l, pb, chunk)
                if not torch.isfinite(loss_mean):
                    raise FloatingPointError(f"Non-finite training loss seed={seed}, ep={ep+1}: {loss_mean.item()}")
                loss_mean.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss_sum = ep_loss_sum + loss_mean.detach()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == int(args.epochs) - 1):
                tr_loss_v = float((ep_loss_sum / float(n_batches)).item())
                c_hit, g4_hit, e_hit, v_mse = _eval_serving_aligned(model)
                cand_key = (round(c_hit, 6), round(g4_hit, 6), round(e_hit, 6))
                print(
                    f"[v5-train:{args.channel_mode}] seed={seed} ep={ep+1}/{args.epochs} "
                    f"loss={tr_loss_v:.4f} chain={c_hit:.4f} k>=4={g4_hit:.4f} ev={e_hit:.4f} ({time.perf_counter()-t_s0:.1f}s)",
                    flush=True,
                )
                if cand_key > best_key:
                    best_key = cand_key
                    best_metrics = {
                        "seed": seed,
                        "best_epoch": ep + 1,
                        "val_chain_hit_at_1": round(c_hit, 6),
                        "val_k_ge4_hit_at_1": round(g4_hit, 6),
                        "val_per_event_tiou_05": round(e_hit, 6),
                        "val_mse": round(v_mse, 6),
                    }
                    save_span_net_checkpoint(model, ckpt_p)

        seed_reports.append(best_metrics)
        ckpt_names.append(ckpt_p.name)
        print(f"[v5-train-best] {best_metrics} elapsed={time.perf_counter()-t_s0:.1f}s", flush=True)

    peak_alloc = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(0)) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    _free_cuda()

    receipt = {
        "status": "validated",
        "backend": "local",
        "device": dev,
        "d_in": NUM_FRAME_FEATURES_V5,
        "channel_mode": args.channel_mode,
        "w_listnet": float(args.w_listnet),
        "w_overlen": float(args.w_overlen),
        "w_rank": float(args.w_rank),
        "rank_margin": float(args.rank_margin),
        "multires_prob": float(args.multires_prob),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "val_source": "train_clean_internal_val_serving_aligned",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "seed_reports": seed_reports,
        "ckpt_files": ckpt_names,
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("[v5-train DONE]", out_dir / "train_receipt.json", flush=True)


if __name__ == "__main__":
    main()
