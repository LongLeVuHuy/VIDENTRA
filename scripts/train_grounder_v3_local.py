"""Train Grounder v3 (`CrossEventSpanNet` w/ 2D Span Conv + LGBM) strictly on `train_clean`, sweep `Tune`, and confirm ONCE on `Valid-Confirm`."""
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
    _build_or_load_tune_query_bank,
    _build_split_training_tensors,
    _load_locked_stage1_hparams,
    _precompute_candidate_emissions,
    _score_decoded_cache,
    _split_train_clean_internal,
    _voronoi_frame_edges,
)
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.evaluation.multievent_evaluator import paired_source_group_bootstrap_ci
from videntra.localization.span_grounder import (
    CrossEventSpanNet,
    JointMultiEventGrounder,
    SpanGrounderLGBM,
    save_span_net_checkpoint,
)
from videntra.retrieval.alignment import _solve_pairwise_soft_dp, localize_soft_overlap_segment_dp


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _train_span_net_v3_local(
    train_npz: Path,
    val_npz: Path,
    out_dir: Path,
    *,
    epochs: int = 35,
    seeds: Sequence[int] = (42, 102, 202),
    d_hid: int = 96,
    d_sp: int = 64,
    use_span_2d_conv: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    tr_d = np.load(train_npz, allow_pickle=False)
    va_d = np.load(val_npz, allow_pickle=False)

    def _unpack_split(d: Any) -> list[dict[str, Any]]:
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
            le, re = _voronoi_frame_edges(pts[qi].tolist(), float(durs[qi]))
            items.append({
                "x": torch.from_numpy(seq_x[st:en]).to(dev),
                "y_iou": torch.from_numpy(y_iou[st:en]).to(dev),
                "y_p05": torch.from_numpy((y_iou[st:en] >= 0.5).astype(np.float32)).to(dev),
                "y_fr": torch.from_numpy(y_fr[st:en]).to(dev),
                "tr_tgt": tr_tgt,
                "le": np.asarray(le, dtype=np.float64),
                "re": np.asarray(re, dtype=np.float64),
                "gt_s": gt_s[st:en],
                "gt_e": gt_e[st:en],
                "k_ev": k_ev,
            })
        return items

    tr_items = _unpack_split(tr_d)
    va_items = _unpack_split(va_d)
    tr_d.close()
    va_d.close()

    ta48, tb48 = np.triu_indices(48)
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
                            emit,
                            pair_transition_bonus=pb_np,
                            w_gap=0.5,
                            w_ov=0.5,
                            w_edge=0.15,
                            max_ov_ratio=0.5,
                            enforce_end_order=True,
                            k_scale_overlap=True,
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
                    f"[v3-train] seed={seed} ep={ep+1}/{epochs} tr_loss={tr_loss_val:.4f} "
                    f"chain_hit1={c_hit:.4f} ev_tiou05={e_hit:.4f} mse={v_loss:.5f} ({time.perf_counter()-t_s0:.1f}s)",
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
        print(f"[v3-train-best] {best_metrics} elapsed={time.perf_counter()-t_s0:.1f}s", flush=True)

    peak_alloc = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(0)) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    _free_cuda()

    receipt = {
        "status": "validated",
        "backend": "local",
        "device": dev,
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


def _decode_cache_spans_v3(eval_pack: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    w_ni = float(cfg["w_net_iou"])
    w_np = float(cfg["w_net_logp"])
    w_li = float(cfg["w_lgb_iou"])
    w_lp = float(cfg["w_lgb_logp"])
    w_pn = float(cfg["w_pair_net"])
    w_gap = float(cfg["w_gap"])
    w_ov = float(cfg["w_ov"])
    w_edge = float(cfg["w_edge"])
    max_ov_ratio = float(cfg["max_ov_ratio"])
    enforce_end_order = bool(cfg["enforce_end_order"])
    k_scale = bool(cfg.get("k_scale_overlap", False))

    decoded: list[dict[str, Any]] = []
    for qc in eval_pack["query_caches"]:
        qid = qc["query_id"]
        gt_vid = qc["gt_vid"]
        cids = qc["cids"]
        etxts = qc["etxts"]
        cands_out: list[tuple[float, float, str, list[dict[str, Any]]]] = []
        gv_cand: list[dict[str, Any]] = []
        for ce in qc["cand_entries"]:
            m_v = ce["m_v"]
            k_ev = len(cids)
            emit = np.full((k_ev, m_v, m_v), -np.inf, dtype=np.float64)
            ta, tb = ce["ta"], ce["tb"]
            emit[:, ta, tb] = (
                w_ni * ce["net_iou"]
                + w_np * ce["net_logp"]
                + w_li * ce["lgb_iou"]
                + w_lp * ce["lgb_logp"]
            )
            pb = (w_pn * ce["pair_bonus"]) if (ce["pair_bonus"] is not None and w_pn != 0.0) else None
            dp_res = localize_soft_overlap_segment_dp(
                ce["ts"],
                emit,
                clause_ids=cids,
                clause_texts=etxts,
                frame_ordinals=ce["ordinals"],
                v_dur_sec=ce["dur"],
                pair_transition_bonus=pb,
                w_gap=w_gap,
                w_ov=w_ov,
                w_edge=w_edge,
                max_ov_ratio=max_ov_ratio,
                enforce_end_order=enforce_end_order,
                k_scale_overlap=k_scale,
                phi_curves=ce["z_t"],
                compute_reverse=False,
            )
            if dp_res is None:
                continue
            spans = [
                {"clause_id": sp.clause_id, "start_sec": sp.start_sec, "end_sec": sp.end_sec, "status": sp.status}
                for sp in dp_res.spans
            ]
            cands_out.append((float(ce["s1_score"]), float(dp_res.avg_score), ce["video_id"], spans))
            if ce["video_id"] == gt_vid:
                gv_cand = [{"video_id": gt_vid, "event_spans": spans}]
        decoded.append({
            "qid": qid,
            "gt_vid": gt_vid,
            "top20_vids": qc["top20_vids"],
            "cands": cands_out,
            "gv_cand": gv_cand,
        })
    return decoded


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Grounder v3 on train_clean, sweep Tune, confirm ONCE on Valid-Confirm")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--skip-train-if-exists", action="store_true", default=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    work_root = args.work_root
    g3_dir = work_root / "grounder_v3"
    g3_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_train_if_exists and (g3_dir / "train_receipt.json").is_file() and (g3_dir / "lgbm_iou_reg.txt").is_file():
        print("[Grounder v3] Reusing existing grounder_v3 checkpoints...", flush=True)
        train_receipt = json.loads((g3_dir / "train_receipt.json").read_text(encoding="utf-8"))
    else:
        tr_full = json.loads((work_root / "splits" / "train_clean_manifest.json").read_text(encoding="utf-8"))
        tr_sub, va_int = _split_train_clean_internal(tr_full, val_count=300, seed=DEFAULT_UPGRADE_SEED)
        tr_store = _load_split_feature_store(work_root, "train_clean")
        print("[Grounder v3] Building train_clean (2100 train / 300 internal_val) tensors...", flush=True)
        tr_packed, tr_lgb = _build_split_training_tensors(tr_sub, tr_store, build_lgb_spans=True)
        va_packed, va_lgb = _build_split_training_tensors(
            va_int, tr_store, build_lgb_spans=True, max_pos_per_ev=60, max_neg_per_ev=120
        )
        tr_npz = g3_dir / "train_sub_48f_packed.npz"
        va_npz = g3_dir / "internal_val_48f_packed.npz"
        np.savez_compressed(tr_npz, **tr_packed)
        np.savez_compressed(va_npz, **va_packed)
        del tr_packed, va_packed, tr_store
        gc.collect()

        train_receipt = _train_span_net_v3_local(tr_npz, va_npz, g3_dir, epochs=int(args.epochs), seeds=(42, 102, 202))
        print("[Grounder v3] Training SpanGrounderLGBM...", flush=True)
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
        lgb_model.save(g3_dir)
        tr_npz.unlink(missing_ok=True)
        va_npz.unlink(missing_ok=True)

    # Tune Sweep (strictly on Tune split!)
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    g3 = JointMultiEventGrounder.from_dir(g3_dir, device=dev)
    tune_cache_v3_48 = _precompute_candidate_emissions("tune", work_root, g3, hp, qb, use_dense128=False)
    del g3
    _free_cuda()

    g2 = JointMultiEventGrounder.from_dir(work_root / "grounder_v2", device=dev)
    tune_cache_v2_48 = _precompute_candidate_emissions("tune", work_root, g2, hp, qb, use_dense128=False)
    del g2
    _free_cuda()

    v2_base_cfg = {
        "w_net_iou": 0.45,
        "w_net_logp": 0.10,
        "w_lgb_iou": 0.55,
        "w_lgb_logp": 0.10,
        "w_pair_net": 0.08,
        "w_gap": 0.40,
        "w_ov": 0.30,
        "w_edge": 0.10,
        "max_ov_ratio": 0.65,
        "enforce_end_order": True,
        "k_scale_overlap": False,
        "w_dp_rank": 1.5,
    }

    def _sweep(cache_obj: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        weights = [
            (0.45, 0.10, 0.55, 0.10),
            (0.55, 0.12, 0.45, 0.08),
            (0.65, 0.15, 0.35, 0.06),
        ]
        dps = [(0.4, 0.3, 0.1), (0.6, 0.5, 0.15), (0.8, 0.6, 0.2), (1.0, 0.8, 0.25), (0.5, 0.7, 0.15)]
        for w_ni, w_np, w_li, w_lp in weights:
            for wg, wo, we in dps:
                for max_ov in (0.35, 0.50, 0.65):
                    for k_sc in (False, True):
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
                            "k_scale_overlap": k_sc,
                        }
                        dec = _decode_cache_spans_v3(cache_obj, cfg)
                        for w_dp_r in (0.0, 0.75, 1.5, 2.5):
                            ev = _score_decoded_cache(cache_obj, dec, w_dp_r)
                            m = ev["metrics"]
                            obj = float(m["full_chain_hit_at_1"]) + 0.10 * float(m["per_event_tiou_05_rate"]) + 0.05 * float(m["full_chain_hit_at_5"])
                            rows.append({
                                "model": label,
                                "obj": round(obj, 6),
                                "cfg": {**cfg, "w_dp_rank": w_dp_r},
                                "metrics": m,
                            })
        rows.sort(key=lambda r: -r["obj"])
        return rows

    print("[Tune Sweep] Sweeping DP + k_scale_overlap on Grounder v3 and v2...", flush=True)
    v3_sweep = _sweep(tune_cache_v3_48, "grounder_v3")
    v2_sweep = _sweep(tune_cache_v2_48, "grounder_v2_kscaled")
    v2_locked_tune = _score_decoded_cache(tune_cache_v2_48, _decode_cache_spans_v3(tune_cache_v2_48, v2_base_cfg), 1.5)

    best_v3_cfg = v3_sweep[0]["cfg"]
    best_v2_dp_cfg = v2_sweep[0]["cfg"]

    print("[Tune Best v3]", v3_sweep[0]["metrics"]["full_chain_hit_at_1"], "gv:", v3_sweep[0]["metrics"]["given_video_full_chain_hit_at_1"], best_v3_cfg, flush=True)
    print("[Tune Best v2+kscale]", v2_sweep[0]["metrics"]["full_chain_hit_at_1"], "gv:", v2_sweep[0]["metrics"]["given_video_full_chain_hit_at_1"], best_v2_dp_cfg, flush=True)
    print("[Tune Locked v2]", v2_locked_tune["metrics"]["full_chain_hit_at_1"], "gv:", v2_locked_tune["metrics"]["given_video_full_chain_hit_at_1"], flush=True)

    # ONE-SHOT Confirmation on Valid-Confirm (400q) — Test stays sealed!
    print("[Valid-Confirm] Running ONE-SHOT confirmation (400q)...", flush=True)
    g3 = JointMultiEventGrounder.from_dir(g3_dir, device=dev)
    vc_cache_v3 = _precompute_candidate_emissions("valid_confirm", work_root, g3, hp, qb, use_dense128=False)
    del g3
    _free_cuda()

    g2 = JointMultiEventGrounder.from_dir(work_root / "grounder_v2", device=dev)
    vc_cache_v2 = _precompute_candidate_emissions("valid_confirm", work_root, g2, hp, qb, use_dense128=False)
    del g2
    _free_cuda()

    vc_v2_locked = _score_decoded_cache(
        vc_cache_v2, _decode_cache_spans_v3(vc_cache_v2, v2_base_cfg), float(v2_base_cfg["w_dp_rank"])
    )
    vc_v2_kscale = _score_decoded_cache(
        vc_cache_v2, _decode_cache_spans_v3(vc_cache_v2, best_v2_dp_cfg), float(best_v2_dp_cfg["w_dp_rank"])
    )
    vc_v3_best = _score_decoded_cache(
        vc_cache_v3, _decode_cache_spans_v3(vc_cache_v3, best_v3_cfg), float(best_v3_cfg["w_dp_rank"])
    )

    gids = [str(q["source_group_id"]) for q in vc_cache_v2["queries"]]
    ci_v3_vs_v2 = paired_source_group_bootstrap_ci(
        vc_v3_best["per_query_hits"], vc_v2_locked["per_query_hits"], gids, seed=20261128
    )
    ci_v2ks_vs_v2 = paired_source_group_bootstrap_ci(
        vc_v2_kscale["per_query_hits"], vc_v2_locked["per_query_hits"], gids, seed=20261128
    )

    promote_v3 = (
        v3_sweep[0]["metrics"]["full_chain_hit_at_1"] > v2_locked_tune["metrics"]["full_chain_hit_at_1"]
        and vc_v3_best["metrics"]["full_chain_hit_at_1"] > vc_v2_locked["metrics"]["full_chain_hit_at_1"]
    )
    promote_v2_kscale = (
        v2_sweep[0]["metrics"]["full_chain_hit_at_1"] > v2_locked_tune["metrics"]["full_chain_hit_at_1"]
        and vc_v2_kscale["metrics"]["full_chain_hit_at_1"] > vc_v2_locked["metrics"]["full_chain_hit_at_1"]
    )

    out_doc = {
        "train_receipt": train_receipt,
        "tune": {
            "v2_locked": v2_locked_tune["metrics"],
            "v2_kscale_best": {"cfg": best_v2_dp_cfg, "metrics": v2_sweep[0]["metrics"]},
            "v3_best": {"cfg": best_v3_cfg, "metrics": v3_sweep[0]["metrics"]},
        },
        "valid_confirm": {
            "v2_locked": vc_v2_locked["metrics"],
            "v2_kscale_best": {"cfg": best_v2_dp_cfg, "metrics": vc_v2_kscale["metrics"]},
            "v3_best": {"cfg": best_v3_cfg, "metrics": vc_v3_best["metrics"]},
            "ci95_v3_vs_v2_locked": ci_v3_vs_v2,
            "ci95_v2_kscale_vs_v2_locked": ci_v2ks_vs_v2,
        },
        "promotion_decision": {
            "promote_grounder_v3": promote_v3,
            "promote_v2_kscale_dp": promote_v2_kscale,
        },
    }
    out_p = work_root / "grounder_v3_eval_receipt.json"
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Valid-Confirm COMPLETE]", json.dumps(out_doc["valid_confirm"], indent=2), flush=True)
    print("Promotion decision:", out_doc["promotion_decision"], flush=True)


if __name__ == "__main__":
    main()
