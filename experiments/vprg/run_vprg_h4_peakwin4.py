"""Wave 3 VPRG H-VPRG-4: Single-Variable Training-Time `peak_window_radius=4`.

Single variable changed vs `work/external_benchmarks/vprg_dev/train_vpg_pel_1bb.py`:
  - `peak_window_radius`: `0 -> 4` (local peak-anchored boundary expectation in `CrossModalVPGTransformer`).

Zero Leakage & Safety:
  - Trains ONLY on `train_clean` (`val_count=300`, `seed=DEFAULT_UPGRADE_SEED`) + `train_clean_ext`.
  - Calls `assert_not_locked_val2_manifest` BEFORE reading `dev_4885_manifest.json`.
  - Never modifies `work/external_benchmarks/vprg_dev/`, pinned eval scripts, or existing `src/`.
  - Atomic checkpoint & artifact writes, NaN/Inf abort guard, thermal cooldown guard.
  - Sequential single-model/single-seed GPU usage (`< 1.5 GiB` VRAM) with full CUDA cleanup.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import eval_vprg_benchmark as _pinned  # noqa: E402
from videntra.benchmarks.activitynet_stage1 import (  # noqa: E402
    DEFAULT_UPGRADE_SEED,
    split_train_clean_internal as _split_train_clean_internal,
)
from videntra.localization.vpg_training_utils import (  # noqa: E402
    build_vpg_query_records as _build_query_records,
    pack_vpg_gpu_buckets as _pack_gpu_buckets,
    slice_vpg_gpu_batch as _slice_gpu_batch,
)
from videntra.runtime.telemetry import free_cuda as _free_cuda  # noqa: E402
from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
from videntra.benchmarks.vprg_cache import (  # noqa: E402
    VPRG_RECEIPT_SCHEMA_VERSION,
    assert_not_locked_val2_manifest,
    compute_checkpoints_sha256,
    compute_combined_code_sha256,
    write_json_atomic,
)
from videntra.evaluation.multievent_evaluator import (  # noqa: E402
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
)
from videntra.evaluation.vprg_evaluator import (  # noqa: E402
    compute_bounding_iou,
    evaluate_vprg,
    paired_bootstrap_vprg,
)
from videntra.localization.vpg_transformer import (  # noqa: E402
    JointVPGTransformerGrounder,
    compute_asymmetric_duration_loss,
    compute_attention_alignment_loss,
    compute_boundary_focal_distribution_loss,
    compute_order_margin_loss,
    compute_short_event_boundary_iou_loss,
    compute_strict_disjoint_order_loss,
    compute_worst_clause_chain_loss,
    enforce_monotonic_start_order,
    load_vpg_checkpoint,
    save_vpg_checkpoint,
)
from videntra.runtime.checkpointing import atomic_write_text  # noqa: E402

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_WORK_ROOT = REPO_ROOT / "work/activitynet_videocomp_20261124"
DEFAULT_INIT_DIR = REPO_ROOT / "work/experiments/phase6_vpg_v5_20261214/vpg_v5_strict_focal"
DEFAULT_OUT_DIR = REPO_ROOT / "work/experiments/wave3_vprg_peakwin4_20261221"
DEFAULT_DEV_MANIFEST = REPO_ROOT / "work/external_benchmarks/vprg_dev/dev_4885_manifest.json"
DEFAULT_TUNE_FEAT_DIR = _pinned.DEFAULT_TUNE_FEAT_DIR
DEFAULT_BASELINE_MODEL_DIR = REPO_ROOT / "work/external_benchmarks/vprg_dev/vpg_v5_pel_1bb"
DEFAULT_BASELINE_EVAL_DIR = REPO_ROOT / "work/external_benchmarks/vprg_dev/baselines/vpg_v5_pel_1bb_ft"
DEFAULT_WAVE2_RESULTS = REPO_ROOT / "work/experiments/wave2_vprg_dev_20261221/results.json"

EVALUATOR_VERSION = f"vprg_strict_1p_t2v_{VPRG_RECEIPT_SCHEMA_VERSION}"
OFFICIAL_CELLS: tuple[str, ...] = (
    "R@10_IoU0.3",
    "R@10_IoU0.5",
    "R@10_IoU0.7",
    "R@100_IoU0.3",
    "R@100_IoU0.5",
    "R@100_IoU0.7",
)
VR_CELLS: tuple[str, ...] = ("VR_R@1", "VR_R@5", "VR_R@10", "VR_R@100")
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261214
PEAK_WINDOW_RADIUS = 4
SEEDS: tuple[int, ...] = (42, 102, 202)
THERMAL_COOLDOWN_C = 85
THERMAL_RESUME_C = 81
THERMAL_ABORT_C = 92


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        return proc.stdout if proc.returncode == 0 else ""

    head_sha = _run(["git", "rev-parse", "HEAD"]).strip()
    diff_text = _run(["git", "diff", "HEAD"])
    diff_sha = hashlib.sha256(diff_text.encode("utf-8", errors="replace")).hexdigest()
    return {
        "git_sha": head_sha,
        "git_diff_sha256": diff_sha,
        "git_dirty": bool(diff_text.strip()),
    }


def _query_nvidia_smi() -> dict[str, float | None]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"memory_used_mib": None, "memory_total_mib": None, "temp_c": None, "util_pct": None}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "memory_used_mib": float(parts[0]) if len(parts) > 0 else None,
            "memory_total_mib": float(parts[1]) if len(parts) > 1 else None,
            "temp_c": float(parts[2]) if len(parts) > 2 else None,
            "util_pct": float(parts[3]) if len(parts) > 3 else None,
        }
    except (OSError, ValueError):
        return {"memory_used_mib": None, "memory_total_mib": None, "temp_c": None, "util_pct": None}


def _thermal_guard(peak_temp_holder: list[float], tag: str) -> float | None:
    smi = _query_nvidia_smi()
    temp = smi["temp_c"]
    if temp is not None:
        if temp > peak_temp_holder[0]:
            peak_temp_holder[0] = temp
        if temp >= THERMAL_ABORT_C:
            raise RuntimeError(f"[THERMAL ABORT] {tag}: GPU temp {temp:.1f}C >= {THERMAL_ABORT_C}C")
        if temp >= THERMAL_COOLDOWN_C:
            print(f"[THERMAL COOLDOWN] {tag}: GPU temp {temp:.1f}C >= {THERMAL_COOLDOWN_C}C, waiting...", flush=True)
            for _ in range(18):
                time.sleep(5.0)
                t2 = _query_nvidia_smi()["temp_c"]
                if t2 is not None and t2 > peak_temp_holder[0]:
                    peak_temp_holder[0] = t2
                if t2 is not None and t2 <= THERMAL_RESUME_C:
                    print(f"[THERMAL OK] {tag}: cooled to {t2:.1f}C", flush=True)
                    return t2
    return temp


def _save_vpg_checkpoint_atomic(model: torch.nn.Module, path: Path, extra_meta: Mapping[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    save_vpg_checkpoint(model, tmp_path, extra_meta=extra_meta)
    os.replace(tmp_path, path)
    return path


def _free_all(device: torch.device | str) -> None:
    gc.collect()
    _free_cuda()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@torch.no_grad()
def _eval_pel_only(model: torch.nn.Module, buckets: dict[int, Any], device: torch.device) -> dict[str, float]:
    """Exact copy of `train_vpg_pel_1bb.py::_eval_pel_only`."""
    model.eval()
    chain_hits = 0
    total_q = 0
    ev_hits = 0
    ev_tot = 0
    dur_ratios: list[float] = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for k_ev, bk in buckets.items():
        n_bk = int(bk["count"])
        for st in range(0, n_bk, 64):
            en = min(n_bk, st + 64)
            idx = torch.arange(st, en, dtype=torch.long)
            batch = _slice_gpu_batch(bk, idx, augment=False, target_device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    frame_embs={"pe_l": batch["frame_embs"]["pe_l"]},
                    clause_embs={"pe_l": batch["clause_embs"]["pe_l"]},
                    pts_sec=batch["pts_sec"],
                    duration_sec=batch["duration_sec"],
                    word_shares=batch["word_shares"],
                    rel_ids=batch["rel_ids"],
                )
            preds_np = out["pred_spans"].float().cpu().numpy().astype(np.float64)
            for i in range(en - st):
                it = bk["items"][st + i]
                dur = float(it["duration_sec"])
                sp_sec = enforce_monotonic_start_order(preds_np[i] * dur, dur)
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
                chain_hits += int(ok)
                ev_hits += int(m_cnt)
                ev_tot += k_ev
                for k in range(k_ev):
                    g_d = max(0.25, float(gt_evs[k]["end_sec"]) - float(gt_evs[k]["start_sec"]))
                    dur_ratios.append(max(0.0, float(sp_sec[k, 1] - sp_sec[k, 0])) / g_d)
    return {
        "val_chain_hit_at_1": round(chain_hits / max(1, total_q), 6),
        "val_per_event_tiou_05": round(ev_hits / max(1, ev_tot), 6),
        "val_dur_ratio_median": round(float(np.median(dur_ratios)) if dur_ratios else 1.0, 4),
    }


def _train_h4_seeds(
    *,
    work_root: Path,
    init_dir: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    bk_cap: int,
    lr: float,
    seeds: Sequence[int],
    peak_window_radius: int,
    device: torch.device,
) -> dict[str, Any]:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    models_root = out_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    tr_m_path = work_root / "splits/train_clean_manifest.json"
    ext_m_path = work_root / "splits/train_clean_ext_manifest.json"
    tr_m = json.loads(tr_m_path.read_text(encoding="utf-8"))
    tr_sub_m, va_sub_m = _split_train_clean_internal(tr_m, val_count=300, seed=DEFAULT_UPGRADE_SEED)
    tr_store = _load_split_feature_store(work_root, "train_clean")
    tr_recs = _build_query_records(tr_sub_m, tr_store)
    va_recs = _build_query_records(va_sub_m, tr_store)
    del tr_store
    gc.collect()

    ext_m = json.loads(ext_m_path.read_text(encoding="utf-8"))
    ext_store = _load_split_feature_store(work_root, "train_clean_ext")
    tr_recs.extend(_build_query_records(ext_m, ext_store))
    del ext_store
    gc.collect()

    tr_buckets = _pack_gpu_buckets(tr_recs, device=device, store_on_cpu=True)
    va_buckets = _pack_gpu_buckets(va_recs, device=device, store_on_cpu=False)
    n_train, n_val = len(tr_recs), len(va_recs)
    print(
        f"[H-VPRG-4 train] peak_window_radius={peak_window_radius} train={n_train} val={n_val} "
        f"epochs={epochs} bs={batch_size} bk_cap={bk_cap} lr={lr} seeds={list(seeds)} bf16={use_bf16}",
        flush=True,
    )

    seed_reports: list[dict[str, Any]] = []
    t_train_all = time.perf_counter()

    for seed in seeds:
        t0 = time.perf_counter()
        peak_temp = [0.0]
        peak_smi_mib = [0.0]
        _thermal_guard(peak_temp, f"seed={seed}_start")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(0)

        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        init_ckpt = init_dir / f"vpg_transformer_s{seed}.pt"
        model = load_vpg_checkpoint(init_ckpt, device=device)
        orig_pwr = int(model.peak_window_radius)
        assert orig_pwr == 0, f"Expected init checkpoint peak_window_radius=0, got {orig_pwr}"
        model.peak_window_radius = int(peak_window_radius)
        assert int(model.peak_window_radius) == int(peak_window_radius)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

        best_score = -1e9
        best_rep: dict[str, Any] = {}
        ckpt_out = models_root / f"s{seed}" / f"vpg_transformer_s{seed}.pt"
        epoch_history: list[dict[str, Any]] = []

        init_m = _eval_pel_only(model, va_buckets, device)
        print(
            f"[seed={seed} ep=00] init_pe_l(pwr={model.peak_window_radius}) val_chain={init_m['val_chain_hit_at_1']:.4f} "
            f"val_ev={init_m['val_per_event_tiou_05']:.4f} dur_r={init_m['val_dur_ratio_median']:.3f}",
            flush=True,
        )

        for ep in range(epochs):
            model.train()
            batches: list[tuple[int, torch.Tensor]] = []
            for k_ev, bk in tr_buckets.items():
                eff_bs = max(8, min(batch_size, int(bk_cap) // max(1, k_ev)))
                perm = rng.permutation(int(bk["count"]))
                for st in range(0, len(perm), eff_bs):
                    batches.append((k_ev, torch.from_numpy(perm[st : st + eff_bs]).to(dtype=torch.long)))
            b_ord = rng.permutation(len(batches))
            ep_loss = 0.0

            for step_i, bi in enumerate(b_ord):
                k_ev, idx = batches[int(bi)]
                batch = _slice_gpu_batch(tr_buckets[k_ev], idx, rng=rng, augment=True, target_device=device)
                fe_pel = {"pe_l": batch["frame_embs"]["pe_l"]}
                ce_pel = {"pe_l": batch["clause_embs"]["pe_l"]}

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        frame_embs=fe_pel,
                        clause_embs=ce_pel,
                        pts_sec=batch["pts_sec"],
                        duration_sec=batch["duration_sec"],
                        word_shares=batch["word_shares"],
                        rel_ids=batch["rel_ids"],
                    )
                    pred = out["pred_spans"].float()
                    gt = batch["gt_spans"].float()
                    tau_f = out["tau"].float()

                    gt_durs = torch.clamp(gt[..., 1] - gt[..., 0], min=1e-4)
                    ev_w = torch.where(gt_durs < 0.12, 1.6, 1.0)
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
                        sharp_targets=True,
                    )
                    l_dur = compute_asymmetric_duration_loss(pred, gt, w_over=1.5, w_under=0.25)
                    l_short = compute_short_event_boundary_iou_loss(pred, gt)
                    l_strict = compute_strict_disjoint_order_loss(pred, gt, rel_ids=batch["rel_ids"])
                    l_focal = compute_boundary_focal_distribution_loss(
                        out.get("p_start_global", out["p_start"]).float(),
                        out.get("p_end_global", out["p_end"]).float(),
                        gt,
                        tau_f,
                    )
                    loss = (
                        1.2 * l_l1
                        + 2.0 * l_giou
                        + 1.5 * l_chain
                        + 0.8 * l_ord
                        + 0.5 * l_att
                        + 0.35 * l_dur
                        + 0.45 * l_short
                        + 0.25 * l_strict
                        + 0.30 * l_focal
                    )

                    pos_ml = out["video_match_logit"].float()
                    loss = loss + 0.30 * F.binary_cross_entropy_with_logits(pos_ml, torch.ones_like(pos_ml))
                    if (step_i % 2 == 0) and int(gt.shape[0]) >= 2:
                        with torch.no_grad():
                            qm = F.normalize(ce_pel["pe_l"].mean(dim=1), dim=-1)
                            vm = F.normalize(fe_pel["pe_l"].mean(dim=1), dim=-1)
                            gs = qm @ vm.T
                            gs.fill_diagonal_(-1e4)
                            h_idx = gs.argmax(dim=-1)
                        out_neg = model(
                            frame_embs={"pe_l": fe_pel["pe_l"][h_idx]},
                            clause_embs=ce_pel,
                            pts_sec=batch["pts_sec"][h_idx],
                            duration_sec=batch["duration_sec"][h_idx],
                            word_shares=batch["word_shares"],
                            rel_ids=batch["rel_ids"],
                        )
                        loss = loss + 0.30 * F.binary_cross_entropy_with_logits(
                            out_neg["video_match_logit"].float(), torch.zeros_like(pos_ml)
                        )
                    loss = loss * batch["k_weight"]

                if not torch.isfinite(loss):
                    raise RuntimeError(f"[NaN/Inf ABORT] seed={seed} ep={ep+1} step={step_i} loss={loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.detach().item())

            sched.step()
            smi = _query_nvidia_smi()
            if smi["memory_used_mib"] is not None and smi["memory_used_mib"] > peak_smi_mib[0]:
                peak_smi_mib[0] = smi["memory_used_mib"]
            _thermal_guard(peak_temp, f"seed={seed}_ep={ep+1}")

            if ep == 0 or ep % 2 == 1 or ep == epochs - 1:
                val_m = _eval_pel_only(model, va_buckets, device)
                sel = val_m["val_chain_hit_at_1"] + 0.35 * val_m["val_per_event_tiou_05"]
                avg_loss = ep_loss / max(1, len(b_ord))
                epoch_history.append({"epoch": ep + 1, "loss": round(avg_loss, 4), "sel_score": round(sel, 6), **val_m})
                print(
                    f"[seed={seed} ep={ep+1:02d}/{epochs}] loss={avg_loss:.4f} "
                    f"val_chain={val_m['val_chain_hit_at_1']:.4f} val_ev={val_m['val_per_event_tiou_05']:.4f} "
                    f"dur_r={val_m['val_dur_ratio_median']:.3f} temp={smi['temp_c']}C "
                    f"vram_smi={smi['memory_used_mib']}MiB ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                if sel > best_score:
                    best_score = sel
                    best_rep = {
                        "seed": int(seed),
                        "best_epoch": int(ep + 1),
                        "peak_window_radius": int(peak_window_radius),
                        "init_checkpoint": str(init_ckpt.relative_to(REPO_ROOT).as_posix()),
                        "init_checkpoint_sha256": _sha256_file(init_ckpt),
                        **val_m,
                    }
                    _save_vpg_checkpoint_atomic(model, ckpt_out, extra_meta=best_rep)

        # Round-trip check on saved checkpoint metadata
        chk_payload = torch.load(ckpt_out, map_location="cpu", weights_only=False)
        assert int(chk_payload.get("peak_window_radius", -1)) == int(peak_window_radius), (
            f"Saved checkpoint {ckpt_out} missing peak_window_radius={peak_window_radius}!"
        )
        del chk_payload

        elapsed_seed = round(time.perf_counter() - t0, 2)
        peak_alloc = round(torch.cuda.max_memory_allocated(0) / (2**20), 2) if device.type == "cuda" else 0.0
        peak_res = round(torch.cuda.max_memory_reserved(0) / (2**20), 2) if device.type == "cuda" else 0.0
        seed_rep_full = {
            **best_rep,
            "checkpoint_path": str(ckpt_out.relative_to(REPO_ROOT).as_posix()),
            "checkpoint_sha256": _sha256_file(ckpt_out),
            "elapsed_sec": elapsed_seed,
            "peak_vram_allocated_mib": peak_alloc,
            "peak_vram_reserved_mib": peak_res,
            "peak_nvidia_smi_used_mib": round(peak_smi_mib[0], 2),
            "peak_temp_c": round(peak_temp[0], 1),
            "epoch_history": epoch_history,
        }
        seed_reports.append(seed_rep_full)

        del model, opt, sched
        _free_all(device)

    del tr_buckets, va_buckets, tr_recs, va_recs
    _free_all(device)

    summary = {
        "peak_window_radius": int(peak_window_radius),
        "train_count": n_train,
        "val_count": n_val,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "bk_cap": int(bk_cap),
        "lr": float(lr),
        "weight_decay": 0.05,
        "eta_min": 1e-5,
        "bf16_autocast": bool(use_bf16),
        "train_clean_manifest_sha256": _sha256_file(tr_m_path),
        "train_clean_ext_manifest_sha256": _sha256_file(ext_m_path),
        "total_elapsed_sec": round(time.perf_counter() - t_train_all, 2),
        "seed_reports": seed_reports,
        "post_train_nvidia_smi": _query_nvidia_smi(),
    }
    write_json_atomic(out_dir / "train_receipt.json", summary, indent=2)
    return summary


def _ground_dirs_pel(
    model_dirs: Sequence[Path],
    blinded_queries: Sequence[Mapping[str, Any]],
    topk_gallery_by_q: Sequence[Sequence[str]],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    *,
    device: str,
    expected_pwr: int,
    label: str,
    batch_videos: int = 50,
) -> tuple[
    list[dict[str, list[tuple[float, float]]]],
    list[list[tuple[str, float]]],
    dict[str, int],
    dict[str, Any],
]:
    """Run `JointVPGTransformerGrounder.from_dirs` and verify `peak_window_radius` on every seed."""
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    peak_temp = [0.0]
    _thermal_guard(peak_temp, f"eval_{label}_start")

    grounder = JointVPGTransformerGrounder.from_dirs(model_dirs, device=device)
    loaded_pwrs = [int(m.peak_window_radius) for m in grounder.models]
    assert len(grounder.models) == 3, f"Expected 3 ensemble seeds for {label}, got {len(grounder.models)}"
    assert all(p == int(expected_pwr) for p in loaded_pwrs), (
        f"Expected peak_window_radius={expected_pwr} for {label}, got {loaded_pwrs}"
    )

    preds_by_q: list[dict[str, list[tuple[float, float]]]] = []
    match_scores_by_q: list[list[tuple[str, float]]] = []
    valid_counts = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
    backbones = ("pe_l",)

    for qi, q in enumerate(blinded_queries):
        sents = [str(s).strip() for s in q["sentences"]]
        k_ev = len(sents)
        c_embs = {b: np.stack([text_embs[b][s] for s in sents], axis=0) for b in backbones}
        cids = [f"e{i}" for i in range(k_ev)]
        rels = ["start"] + ["before"] * max(0, k_ev - 1)
        cands = list(topk_gallery_by_q[qi])

        q_map: dict[str, list[tuple[float, float]]] = {}
        q_scores: list[tuple[str, float]] = []
        for st in range(0, len(cands), batch_videos):
            sub_vids = cands[st : st + batch_videos]
            items = [
                {
                    "timestamps_sec": gallery_feats[vid]["pts_sec"],
                    "duration_sec": gallery_feats[vid]["duration_sec"],
                    "frame_embeddings_by_backbone": {"pe_l": gallery_feats[vid]["pe_l"]},
                    "frame_ordinals": gallery_feats[vid]["ordinals"].tolist(),
                }
                for vid in sub_vids
            ]
            batch_out = grounder.localize_batch_with_signals(
                items,
                c_embs,
                clause_ids=cids,
                clause_texts=sents,
                relations_to_prev=rels,
            )
            for local_i, (vid, (res, vid_match, _)) in enumerate(zip(sub_vids, batch_out)):
                r_idx = st + local_i
                dur = float(gallery_feats[vid]["duration_sec"])
                spans = [(float(sp.start_sec), float(sp.end_sec)) for sp in res.spans]
                q_map[vid] = spans
                q_scores.append((vid, float(vid_match)))
                for st_s, en_s in spans:
                    is_ok = int(0.0 <= st_s < en_s <= dur + 1e-2 and np.isfinite(st_s) and np.isfinite(en_s))
                    valid_counts["K100_total"] += 1
                    valid_counts["K100_valid"] += is_ok
                    if r_idx < 10:
                        valid_counts["K10_total"] += 1
                        valid_counts["K10_valid"] += is_ok

        preds_by_q.append(q_map)
        match_scores_by_q.append(q_scores)
        if (qi + 1) % 100 == 0 or (qi + 1) == len(blinded_queries):
            smi_now = _query_nvidia_smi()
            if smi_now["temp_c"] is not None and smi_now["temp_c"] > peak_temp[0]:
                peak_temp[0] = smi_now["temp_c"]
            print(f"  [Eval {label}] localized {qi+1}/{len(blinded_queries)} queries (temp={smi_now['temp_c']}C)", flush=True)

    if is_cuda:
        torch.cuda.synchronize()
    elapsed_sec = round(time.perf_counter() - t0, 3)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (2**20), 2) if is_cuda else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0

    del grounder
    _free_all(device)
    smi_after = _query_nvidia_smi()
    telemetry = {
        "label": label,
        "loaded_peak_window_radius": loaded_pwrs,
        "elapsed_sec": elapsed_sec,
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "peak_temp_c": round(peak_temp[0], 1),
        "post_unload_nvidia_smi_used_mib": smi_after["memory_used_mib"],
    }
    return preds_by_q, match_scores_by_q, valid_counts, telemetry


def _eval_ranked_arm(
    *,
    arm_id: str,
    gt_records: Sequence[Mapping[str, Any]],
    q_true_vids: Sequence[str],
    opaque_qids: Sequence[str],
    ranked_by_opaque_qid: Mapping[str, Sequence[tuple[str, float]]],
    preds_by_q: Sequence[Mapping[str, Sequence[tuple[float, float]]]],
    gallery_ids: Sequence[str],
    sim_matrix: np.ndarray | None = None,
    rerank_weight: float = 0.0,
    rerank_passes: int = 0,
    check_perm_invariance: bool = False,
) -> dict[str, Any]:
    ranked_videos_by_q = {qv: list(ranked_by_opaque_qid[oq]) for oq, qv in zip(opaque_qids, q_true_vids)}
    proposals_by_query = {
        qv: [(round(float(s), 4), round(float(e), 4)) for s, e in preds_by_q[qi].get(qv, ())]
        for qi, qv in enumerate(q_true_vids)
    }
    if sim_matrix is not None:
        ev = evaluate_vprg(
            gt_records,
            similarity_matrix=sim_matrix,
            query_video_ids=q_true_vids,
            gallery_video_ids=gallery_ids,
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        vr = _pinned._compute_vr_metrics(sim_matrix, q_true_vids, gallery_ids)
    else:
        ev = evaluate_vprg(
            gt_records,
            ranked_videos_by_query=ranked_videos_by_q,
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        n_q = max(1, len(q_true_vids))
        vr = {
            f"VR_R@{k}": round(
                100.0 * sum(1 for qv in q_true_vids if any(v == qv for v, _ in ranked_videos_by_q[qv][:k])) / n_q,
                4,
            )
            for k in (1, 5, 10, 100)
        }

    perm_exact = None
    if check_perm_invariance and sim_matrix is not None:
        rng = random.Random(BOOTSTRAP_SEED)
        q_perm = list(range(len(q_true_vids)))
        g_perm = list(range(len(gallery_ids)))
        rng.shuffle(q_perm)
        rng.shuffle(g_perm)
        ev_perm = evaluate_vprg(
            [gt_records[i] for i in q_perm],
            similarity_matrix=sim_matrix[np.ix_(q_perm, g_perm)],
            query_video_ids=[q_true_vids[i] for i in q_perm],
            gallery_video_ids=[gallery_ids[j] for j in g_perm],
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        perm_exact = bool(ev_perm["metrics"] == ev["metrics"])
        assert perm_exact, f"Permutation invariance failed for {arm_id}"

    return {
        "arm_id": arm_id,
        "dual_softmax": False,
        "rerank_weight": float(rerank_weight),
        "rerank_passes": int(rerank_passes),
        "metrics": ev["metrics"],
        "official_6": {k: ev["metrics"][k] for k in OFFICIAL_CELLS},
        "vr": vr,
        "total_sentences": ev["total_sentences"],
        "permutation_invariance_passed": perm_exact,
        "per_sentence_hits": ev["per_sentence_hits"],
        "sentence_video_ids": ev["sentence_video_ids"],
    }


def _compute_boundary_diagnostic(
    manifest: Mapping[str, Any],
    props_by_vid: Mapping[str, Sequence[Sequence[float]]],
    label: str,
) -> dict[str, Any]:
    ds, de, ds_norm, de_norm, ratios, ious = [], [], [], [], [], []
    over_exp = under_exp = exact_len = missing = 0
    near_03_05_over = near_03_05_under = nm_03_05 = 0
    near_05_07_over = near_05_07_under = nm_05_07 = 0

    for q in manifest["queries"]:
        vid = str(q["video_id"])
        spans = props_by_vid.get(vid, ())
        for si, (gs, ge) in enumerate(q["timestamps"]):
            gs_f, ge_f = float(gs), float(ge)
            gl = max(1e-6, ge_f - gs_f)
            if si >= len(spans):
                missing += 1
                continue
            ps_f, pe_f = float(spans[si][0]), float(spans[si][1])
            pl = max(1e-6, pe_f - ps_f)
            ds.append(ps_f - gs_f)
            de.append(pe_f - ge_f)
            ds_norm.append((ps_f - gs_f) / gl)
            de_norm.append((pe_f - ge_f) / gl)
            r = pl / gl
            ratios.append(r)
            iou = compute_bounding_iou((ps_f, pe_f), (gs_f, ge_f))
            ious.append(iou)
            if pl > gl:
                over_exp += 1
            elif pl < gl:
                under_exp += 1
            else:
                exact_len += 1

            if 0.3 <= iou < 0.5:
                nm_03_05 += 1
                if r > 1.0:
                    near_03_05_over += 1
                elif r < 1.0:
                    near_03_05_under += 1
            elif 0.5 <= iou < 0.7:
                nm_05_07 += 1
                if r > 1.0:
                    near_05_07_over += 1
                elif r < 1.0:
                    near_05_07_under += 1

    n = max(1, len(ious))
    return {
        "label": label,
        "n_evaluated": len(ious),
        "n_missing": missing,
        "ds_med_sec": round(float(np.median(ds)), 4),
        "ds_mean_sec": round(float(np.mean(ds)), 4),
        "de_med_sec": round(float(np.median(de)), 4),
        "de_mean_sec": round(float(np.mean(de)), 4),
        "ds_norm_med": round(float(np.median(ds_norm)), 4),
        "de_norm_med": round(float(np.median(de_norm)), 4),
        "len_ratio_med": round(float(np.median(ratios)), 4),
        "len_ratio_mean": round(float(np.mean(ratios)), 4),
        "over_expansion_pct": round(100.0 * over_exp / n, 2),
        "over_expansion_count": over_exp,
        "under_expansion_count": under_exp,
        "exact_len_count": exact_len,
        "mean_iou": round(float(np.mean(ious)), 4),
        "near_miss_0.3_le_IoU_lt_0.5": {
            "count": nm_03_05,
            "over": near_03_05_over,
            "under": near_03_05_under,
        },
        "near_miss_0.5_le_IoU_lt_0.7": {
            "count": nm_05_07,
            "over": near_05_07_over,
            "under": near_05_07_under,
        },
    }


def _bootstrap_compare(cand_ev: Mapping[str, Any], ref_ev: Mapping[str, Any]) -> dict[str, Any]:
    sv = cand_ev["sentence_video_ids"]
    out: dict[str, Any] = {}
    for key in ("R@10_IoU0.3", "R@10_IoU0.5", "R@10_IoU0.7", "R@100_IoU0.5", "R@1_IoU0.5"):
        out[key] = paired_bootstrap_vprg(
            cand_ev["per_sentence_hits"][key],
            ref_ev["per_sentence_hits"][key],
            sv,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
    return out


def _kill_gate(
    cand_ev: Mapping[str, Any],
    ref_ev: Mapping[str, Any],
    boot: Mapping[str, Any],
    bdiag: Mapping[str, Any],
) -> dict[str, Any]:
    ci_lo = float(boot["R@10_IoU0.5"]["ci95_low"])
    d_r10_07 = round(float(cand_ev["metrics"]["R@10_IoU0.7"] - ref_ev["metrics"]["R@10_IoU0.7"]), 4)
    d_r100_05 = round(float(cand_ev["metrics"]["R@100_IoU0.5"] - ref_ev["metrics"]["R@100_IoU0.5"]), 4)
    de_med = float(bdiag["de_med_sec"])
    checks = {
        "ci95_low_R@10_IoU0.5_gt_0": bool(ci_lo > 0.0),
        "R@10_IoU0.7_non_regressing": bool(d_r10_07 >= 0.0),
        "R@100_IoU0.5_drop_le_0.30pp": bool(d_r100_05 >= -0.30),
        "abs_de_med_lt_0.30s": bool(abs(de_med) < 0.30),
    }
    return {
        "decision": "PASS_KEEP" if all(checks.values()) else "FAIL_REJECT_OR_NEUTRAL",
        "ci95_low_R@10_IoU0.5": round(ci_lo, 4),
        "delta_R@10_IoU0.7_pp": d_r10_07,
        "delta_R@100_IoU0.5_pp": d_r100_05,
        "de_med_sec": round(de_med, 4),
        "checks": checks,
    }


def _strip_hits(ev: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k not in ("per_sentence_hits", "sentence_video_ids")}


def _fmt_boot(b: Mapping[str, Any]) -> str:
    return (
        f"{b['delta_mean']:+.2f} [{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}] "
        f"(+{b['rescued']}/-{b['broken']})"
    )


def _props_from_preds_json(manifest: Mapping[str, Any], preds_doc: Mapping[str, Any]) -> dict[str, list[list[float]]]:
    if "proposals_on_gt_video_when_in_top100" in preds_doc:
        gt_props = preds_doc["proposals_on_gt_video_when_in_top100"]
        return {str(q["video_id"]): list(gt_props.get(str(q["video_id"]), ())) for q in manifest["queries"]}
    top_props = preds_doc["top100_proposals_by_qid"]
    out: dict[str, list[list[float]]] = {}
    for qi, q in enumerate(manifest["queries"]):
        oq = f"q_{qi:04d}"
        vid = str(q["video_id"])
        out[vid] = list(top_props.get(oq, {}).get(vid, ()))
    return out


def _valid_counts_from_preds_json(
    manifest: Mapping[str, Any],
    preds_doc: Mapping[str, Any],
    gallery_feats: Mapping[str, Mapping[str, Any]],
) -> dict[str, int]:
    vc = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
    ranked_map = preds_doc["variants"]["h1_primary"]["top100_ranked_videos_by_qid"]
    top_props = preds_doc["top100_proposals_by_qid"]
    for qi in range(len(manifest["queries"])):
        oq = f"q_{qi:04d}"
        for r_idx, (vid, _) in enumerate(ranked_map.get(oq, ())):
            dur = float(gallery_feats[vid]["duration_sec"])
            for st_s, en_s in top_props.get(oq, {}).get(vid, ()):
                is_ok = int(0.0 <= float(st_s) < float(en_s) <= dur + 1e-2 and np.isfinite(float(st_s)) and np.isfinite(float(en_s)))
                vc["K100_total"] += 1
                vc["K100_valid"] += is_ok
                if r_idx < 10:
                    vc["K10_total"] += 1
                    vc["K10_valid"] += is_ok
    return vc


def _props_from_by_q(manifest: Mapping[str, Any], preds_by_q: Sequence[Mapping[str, Sequence[tuple[float, float]]]]) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    for qi, q in enumerate(manifest["queries"]):
        vid = str(q["video_id"])
        out[vid] = [[round(float(s), 4), round(float(e), 4)] for s, e in preds_by_q[qi].get(vid, ())]
    return out


def _build_report_md(results: Mapping[str, Any]) -> str:
    rec = results["receipt"]
    tr = results["training"]
    lines: list[str] = [
        "# Wave 3 — VPRG `H-VPRG-4` (`peak_window_radius=4`, Single-Variable Training)",
        "",
        f"- **Generated (UTC):** `{rec['created_utc']}`",
        f"- **Single variable:** `peak_window_radius: 0 -> {PEAK_WINDOW_RADIUS}` (identical `train_clean + train_clean_ext`, losses, LR, epochs, seeds `42/102/202`)",
        f"- **Split:** `dev_4885_manifest.json` (`400q / 1,644 sents / 4,885 gallery`), `sha256={rec['manifest_sha256'][:16]}...` (`val_2` hard-blocked)",
        f"- **Protocol:** `strict_1p_t2v` | Paired bootstrap `{BOOTSTRAP_RESAMPLES}` resamples clustered by `video_id` (`seed={BOOTSTRAP_SEED}`)",
        f"- **Git:** `{rec['git_sha'][:12]}` (`dirty={rec['git_dirty']}`, `diff_sha256={rec['git_diff_sha256'][:16]}...`)",
        f"- **GPU:** `{rec['gpu_name']}` | Final `nvidia-smi`: `{rec['final_nvidia_smi']['memory_used_mib']} MiB`",
        "",
        "## 1. Training Telemetry (`train_clean + train_clean_ext`, 3 seeds)",
        "",
        "| Seed | Best Ep | Val Chain@1 | Val Ev@0.5 | Val Dur Ratio Med | Elapsed (s) | Peak VRAM Alloc/Res (MiB) | Peak SMI (MiB) | Peak Temp (C) |",
        "| :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for sr in tr["seed_reports"]:
        lines.append(
            f"| `s{sr['seed']}` | {sr['best_epoch']} | {sr['val_chain_hit_at_1']:.4f} | "
            f"{sr['val_per_event_tiou_05']:.4f} | {sr['val_dur_ratio_median']:.4f} | "
            f"{sr['elapsed_sec']:.1f} | {sr['peak_vram_allocated_mib']:.1f}/{sr['peak_vram_reserved_mib']:.1f} | "
            f"{sr['peak_nvidia_smi_used_mib']:.1f} | {sr['peak_temp_c']:.1f} |"
        )
    lines.extend([
        "",
        f"Total training time: `{tr['total_elapsed_sec']:.1f}s`",
        "",
        "## 2. Official 6 VPRG Cells (`dev_4885_manifest.json`, `strict_1p_t2v`)",
        "",
        "| Arm | DS | RR | R@10@0.3 | R@10@0.5 | R@10@0.7 | R@100@0.3 | R@100@0.5 | R@100@0.7 | VR R@1/5/10/100 |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for row_id, arm in [
        ("baseline `vpg_v5_pel_1bb_ft` (ctrl)", results["baselines"]["control"]),
        ("baseline `h2_rr_only_0.70`", results["baselines"]["h2_rr_only_0.70"]),
        ("`h4_control` (`pwr=4, rr=0.0`)", results["arms"]["h4_control"]),
        ("`h4_rr070` (`pwr=4, rr=0.70, 1x`)", results["arms"]["h4_rr070"]),
    ]:
        m = arm["official_6"]
        vr = arm["vr"]
        vr_s = f"{vr['VR_R@1']:.2f}/{vr['VR_R@5']:.2f}/{vr['VR_R@10']:.2f}/{vr['VR_R@100']:.2f}"
        lines.append(
            f"| {row_id} | {arm['dual_softmax']} | {arm['rerank_weight']:.2f} ({arm['rerank_passes']}x) | "
            f"{m['R@10_IoU0.3']:.2f} | **{m['R@10_IoU0.5']:.2f}** | {m['R@10_IoU0.7']:.2f} | "
            f"{m['R@100_IoU0.3']:.2f} | {m['R@100_IoU0.5']:.2f} | {m['R@100_IoU0.7']:.2f} | {vr_s} |"
        )

    lines.extend([
        "",
        "## 3. Paired Bootstrap (`10,000`, `video_id`, `seed=20261214`)",
        "",
        "| Comparison | Δ R@10@0.5 [CI95] (+res/-lost) | Δ R@10@0.7 [CI95] | Δ R@100@0.5 [CI95] | Δ R@1@0.5 [CI95] |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for cname, bdict in results["bootstrap"].items():
        lines.append(
            f"| `{cname}` | {_fmt_boot(bdict['R@10_IoU0.5'])} | {_fmt_boot(bdict['R@10_IoU0.7'])} | "
            f"{_fmt_boot(bdict['R@100_IoU0.5'])} | {_fmt_boot(bdict['R@1_IoU0.5'])} |"
        )

    lines.extend([
        "",
        "## 4. Boundary Signed Error Diagnostic (`GT in top-100`)",
        "",
        "| Model | N | `ds_med` (s) | `de_med` (s) | `len_ratio` med (mean) | Over-exp % | `0.3<=IoU<0.5` (over/under) | `0.5<=IoU<0.7` (over/under) | mean IoU |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: |",
    ])
    for bd in results["boundary_diagnostics"].values():
        nm35 = bd["near_miss_0.3_le_IoU_lt_0.5"]
        nm57 = bd["near_miss_0.5_le_IoU_lt_0.7"]
        lines.append(
            f"| `{bd['label']}` | {bd['n_evaluated']} | {bd['ds_med_sec']:+.3f} | {bd['de_med_sec']:+.3f} | "
            f"{bd['len_ratio_med']:.3f} ({bd['len_ratio_mean']:.3f}) | {bd['over_expansion_pct']:.2f}% | "
            f"{nm35['count']} ({nm35['over']}/{nm35['under']}) | {nm57['count']} ({nm57['over']}/{nm57['under']}) | {bd['mean_iou']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Pre-Registered Kill Gate",
        "",
        "| Gate Check Target | Decision | `CI95_lo(Δ R@10@0.5)>0` | `Δ R@10@0.7>=0` | `Δ R@100@0.5>=-0.30` | `|de_med|<0.30s` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gname, g in results["kill_gate"].items():
        c = g["checks"]
        lines.append(
            f"| `{gname}` | **`{g['decision']}`** | {c['ci95_low_R@10_IoU0.5_gt_0']} ({g['ci95_low_R@10_IoU0.5']:+.2f}) | "
            f"{c['R@10_IoU0.7_non_regressing']} ({g['delta_R@10_IoU0.7_pp']:+.2f}) | "
            f"{c['R@100_IoU0.5_drop_le_0.30pp']} ({g['delta_R@100_IoU0.5_pp']:+.2f}) | "
            f"{c['abs_de_med_lt_0.30s']} ({g['de_med_sec']:+.3f}s) |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 VPRG H-VPRG-4 (peak_window_radius=4) train + Dev eval.")
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--init-dir", type=Path, default=DEFAULT_INIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DEV_MANIFEST)
    parser.add_argument("--tune-feat-dir", type=Path, default=DEFAULT_TUNE_FEAT_DIR)
    parser.add_argument("--baseline-model-dir", type=Path, default=DEFAULT_BASELINE_MODEL_DIR)
    parser.add_argument("--baseline-eval-dir", type=Path, default=DEFAULT_BASELINE_EVAL_DIR)
    parser.add_argument("--wave2-results", type=Path, default=DEFAULT_WAVE2_RESULTS)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bk-cap", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seeds", default="42,102,202")
    parser.add_argument("--peak-window-radius", type=int, default=PEAK_WINDOW_RADIUS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--finalize-only", action="store_true", help="Reuse trained checkpoints & saved H4 evals.")
    args = parser.parse_args()

    # Hard-block locked val_2 manifest BEFORE touching anything!
    manifest_sha = assert_not_locked_val2_manifest(args.manifest)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    assert args.peak_window_radius == 4, f"H-VPRG-4 requires peak_window_radius=4, got {args.peak_window_radius}"

    # 1. Train 3 seeds sequentially with peak_window_radius=4 (or reuse on --finalize-only)
    if args.finalize_only:
        train_summary = json.loads((out_dir / "train_receipt.json").read_text(encoding="utf-8"))
        assert int(train_summary["peak_window_radius"]) == int(args.peak_window_radius)
    else:
        train_summary = _train_h4_seeds(
            work_root=args.work_root,
            init_dir=args.init_dir,
            out_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            bk_cap=args.bk_cap,
            lr=args.lr,
            seeds=seeds,
            peak_window_radius=args.peak_window_radius,
            device=device,
        )

    # 2. Load Dev manifest & PE-Core-L features (only after val_2 hard block check)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gallery_feats, text_embs = _pinned.load_gallery_features_and_texts(
        manifest, args.tune_feat_dir, ("pe_l",)
    )
    queries_raw = manifest["queries"]
    gallery_ids = [str(g["video_id"]) for g in manifest["gallery_items"]]
    blinded_queries = [
        {"opaque_qid": f"q_{i:04d}", "sentences": list(q["sentences"])}
        for i, q in enumerate(queries_raw)
    ]
    opaque_qids = [str(bq["opaque_qid"]) for bq in blinded_queries]
    gt_records = [
        {"video_id": str(q["video_id"]), "sentences": list(q["sentences"]), "timestamps": q["timestamps"]}
        for q in queries_raw
    ]
    q_true_vids = [str(q["video_id"]) for q in queries_raw]

    sim_base = _pinned.compute_paragraph_similarity_matrix(
        blinded_queries, gallery_ids, gallery_feats, text_embs, ("pe_l",), retrieval_mode="calibrated"
    )
    ranked_base: dict[str, list[tuple[str, float]]] = {}
    topk_base: list[list[str]] = []
    for qi, oq in enumerate(opaque_qids):
        order = sorted(range(len(gallery_ids)), key=lambda gi: (-float(sim_base[qi, gi]), gallery_ids[gi]))
        ranked_base[oq] = [(gallery_ids[gi], float(sim_base[qi, gi])) for gi in order]
        topk_base.append([gallery_ids[gi] for gi in order[:100]])

    # 3. Ground H4 3-seed ensemble (or reuse saved evals/preds on --finalize-only)
    if args.finalize_only:
        h4_ctrl_ev = json.loads((out_dir / "evals/h4_control/eval.json").read_text(encoding="utf-8"))
        h4_rr070_ev = json.loads((out_dir / "evals/h4_rr070/eval.json").read_text(encoding="utf-8"))
        h4_ctrl_preds_doc = json.loads((out_dir / "evals/h4_control/preds.json").read_text(encoding="utf-8"))
        h4_props = _props_from_preds_json(manifest, h4_ctrl_preds_doc)
        h4_valid_counts = _valid_counts_from_preds_json(manifest, h4_ctrl_preds_doc, gallery_feats)
        h4_eval_tel = {"reused_from_saved_evals": True, "expected_peak_window_radius": int(args.peak_window_radius)}
    else:
        h4_model_dirs = [out_dir / "models" / f"s{s}" for s in seeds]
        h4_preds_by_q, h4_match_by_q, h4_valid_counts, h4_eval_tel = _ground_dirs_pel(
            h4_model_dirs,
            blinded_queries,
            topk_base,
            gallery_feats,
            text_embs,
            device=args.device,
            expected_pwr=args.peak_window_radius,
            label="h4_peakwin4",
        )

        h4_ctrl_ev = _eval_ranked_arm(
            arm_id="h4_control",
            gt_records=gt_records,
            q_true_vids=q_true_vids,
            opaque_qids=opaque_qids,
            ranked_by_opaque_qid=ranked_base,
            preds_by_q=h4_preds_by_q,
            gallery_ids=gallery_ids,
            sim_matrix=sim_base,
            rerank_weight=0.0,
            rerank_passes=0,
            check_perm_invariance=True,
        )
        ranked_h4_rr070 = _pinned._apply_match_score_rerank(
            ranked_base, opaque_qids, h4_match_by_q, top_k=100, rerank_weight=0.70
        )
        h4_rr070_ev = _eval_ranked_arm(
            arm_id="h4_rr070",
            gt_records=gt_records,
            q_true_vids=q_true_vids,
            opaque_qids=opaque_qids,
            ranked_by_opaque_qid=ranked_h4_rr070,
            preds_by_q=h4_preds_by_q,
            gallery_ids=gallery_ids,
            sim_matrix=None,
            rerank_weight=0.70,
            rerank_passes=1,
        )

        # Save per-arm preds/evals atomically
        def _save_arm_artifacts(arm_name: str, ranked_map: Mapping[str, Sequence[tuple[str, float]]], arm_ev: Mapping[str, Any]) -> None:
            adir = out_dir / "evals" / arm_name
            adir.mkdir(parents=True, exist_ok=True)
            top100_props = {
                oq: {
                    vid: [[round(float(s), 4), round(float(e), 4)] for s, e in h4_preds_by_q[qi].get(vid, ())]
                    for vid, _ in ranked_map[oq][:100]
                }
                for qi, oq in enumerate(opaque_qids)
            }
            preds_payload = {
                "mode": arm_name,
                "backbones": ["pe_l"],
                "peak_window_radius": args.peak_window_radius,
                "top_k_grounded": 100,
                "query_key_scheme": "opaque_qid_zero_gt_leakage",
                "top100_proposals_by_qid": top100_props,
                "variants": {
                    "h1_primary": {
                        "dual_softmax": False,
                        "rerank_weight": arm_ev["rerank_weight"],
                        "rerank_passes": arm_ev["rerank_passes"],
                        "top100_ranked_videos_by_qid": {oq: list(ranked_map[oq][:100]) for oq in opaque_qids},
                    }
                },
            }
            write_json_atomic(adir / "preds.json", preds_payload, indent=2)
            write_json_atomic(adir / "eval.json", dict(arm_ev), indent=2)

        _save_arm_artifacts("h4_control", ranked_base, h4_ctrl_ev)
        _save_arm_artifacts("h4_rr070", ranked_h4_rr070, h4_rr070_ev)
        h4_props = _props_from_by_q(manifest, h4_preds_by_q)

    # 4. Load baseline control eval/preds from pinned baseline dir
    base_ctrl_eval_doc = json.loads((args.baseline_eval_dir / "eval.json").read_text(encoding="utf-8"))
    base_ctrl_preds_doc = json.loads((args.baseline_eval_dir / "preds.json").read_text(encoding="utf-8"))
    base_ctrl_ev = {
        "arm_id": "vpg_v5_pel_1bb_ft",
        "dual_softmax": False,
        "rerank_weight": 0.0,
        "rerank_passes": 0,
        "metrics": base_ctrl_eval_doc["vprg_metrics_strict_1p_t2v"],
        "official_6": {k: base_ctrl_eval_doc["vprg_metrics_strict_1p_t2v"][k] for k in OFFICIAL_CELLS},
        "vr": base_ctrl_eval_doc["vr_metrics"],
        "per_sentence_hits": base_ctrl_eval_doc["per_sentence_hits"],
        "sentence_video_ids": base_ctrl_eval_doc["sentence_video_ids"],
    }

    # 5. Recompute baseline h2_rr_only_0.70 per_sentence_hits (exact parity check against wave2 results.json)
    base_preds_by_q, base_match_by_q, _, base_eval_tel = _ground_dirs_pel(
        [args.baseline_model_dir],
        blinded_queries,
        topk_base,
        gallery_feats,
        text_embs,
        device=args.device,
        expected_pwr=0,
        label="baseline_pel_1bb_ft",
    )
    ranked_base_rr070 = _pinned._apply_match_score_rerank(
        ranked_base, opaque_qids, base_match_by_q, top_k=100, rerank_weight=0.70
    )
    base_rr070_ev = _eval_ranked_arm(
        arm_id="h2_rr_only_0.70",
        gt_records=gt_records,
        q_true_vids=q_true_vids,
        opaque_qids=opaque_qids,
        ranked_by_opaque_qid=ranked_base_rr070,
        preds_by_q=base_preds_by_q,
        gallery_ids=gallery_ids,
        sim_matrix=None,
        rerank_weight=0.70,
        rerank_passes=1,
    )
    # Parity check vs wave2_vprg_dev_20261221/results.json
    w2_doc = json.loads(args.wave2_results.read_text(encoding="utf-8"))
    w2_rr070 = w2_doc["anchors"]["vpg_v5_pel_1bb_ft"]["arms"]["h2_rr_only_0.70"]
    parity_diffs = {
        k: round(float(base_rr070_ev["metrics"][k] - w2_rr070["metrics"][k]), 6)
        for k in OFFICIAL_CELLS
    }
    parity_ok = all(abs(v) < 1e-3 for v in parity_diffs.values())
    print(f"[Parity check h2_rr_only_0.70] ok={parity_ok} diffs={parity_diffs}", flush=True)

    # 6. Paired bootstrap (10,000 resamples clustered by video_id, seed=20261214)
    bootstrap_results = {
        "h4_control_vs_baseline_control": _bootstrap_compare(h4_ctrl_ev, base_ctrl_ev),
        "h4_rr070_vs_baseline_control": _bootstrap_compare(h4_rr070_ev, base_ctrl_ev),
        "h4_rr070_vs_h2_rr_only_0.70": _bootstrap_compare(h4_rr070_ev, base_rr070_ev),
        "h4_control_vs_h2_rr_only_0.70": _bootstrap_compare(h4_ctrl_ev, base_rr070_ev),
    }

    # 7. Boundary signed error diagnostic
    base_props = _props_from_preds_json(manifest, base_ctrl_preds_doc)
    bdiag = {
        "baseline_vpg_v5_pel_1bb_ft": _compute_boundary_diagnostic(manifest, base_props, "baseline_vpg_v5_pel_1bb_ft"),
        "h4_peakwin4": _compute_boundary_diagnostic(manifest, h4_props, "h4_peakwin4"),
    }

    # 8. Kill Gate evaluations
    kill_gate = {
        "h4_control_vs_baseline_control": _kill_gate(
            h4_ctrl_ev, base_ctrl_ev, bootstrap_results["h4_control_vs_baseline_control"], bdiag["h4_peakwin4"]
        ),
        "h4_rr070_vs_h2_rr_only_0.70": _kill_gate(
            h4_rr070_ev, base_rr070_ev, bootstrap_results["h4_rr070_vs_h2_rr_only_0.70"], bdiag["h4_peakwin4"]
        ),
        "h4_rr070_vs_baseline_control": _kill_gate(
            h4_rr070_ev, base_ctrl_ev, bootstrap_results["h4_rr070_vs_baseline_control"], bdiag["h4_peakwin4"]
        ),
    }

    # Final GPU cleanup & telemetry
    del gallery_feats, text_embs
    _free_all(device)
    final_smi = _query_nvidia_smi()
    git_prov = _git_provenance()
    created_utc = datetime.now(timezone.utc).isoformat()

    h4_ckpts_sha = {
        f"s{sr['seed']}": sr["checkpoint_sha256"] for sr in train_summary["seed_reports"]
    }
    results_payload: dict[str, Any] = {
        "receipt": {
            "schema_version": VPRG_RECEIPT_SCHEMA_VERSION,
            "created_utc": created_utc,
            "experiment": "H-VPRG-4_peak_window_radius_4",
            "evaluator_version": EVALUATOR_VERSION,
            "split_kind": "dev",
            "manifest_path": str(args.manifest.resolve().relative_to(REPO_ROOT).as_posix()),
            "manifest_sha256": manifest_sha,
            "code_sha256": compute_combined_code_sha256(SCRIPT_PATH, REPO_ROOT / "scripts/eval_vprg_benchmark.py"),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "final_nvidia_smi": final_smi,
            "h4_checkpoints_sha256": h4_ckpts_sha,
            "baseline_checkpoints_sha256": compute_checkpoints_sha256(args.baseline_model_dir),
            **git_prov,
        },
        "training": train_summary,
        "eval_telemetry": {
            "h4_peakwin4": h4_eval_tel,
            "baseline_pel_1bb_ft": base_eval_tel,
            "h4_valid_span_counts": h4_valid_counts,
            "h2_rr070_parity_ok": parity_ok,
            "h2_rr070_parity_diffs_pp": parity_diffs,
        },
        "baselines": {
            "control": _strip_hits(base_ctrl_ev),
            "h2_rr_only_0.70": _strip_hits(base_rr070_ev),
        },
        "arms": {
            "h4_control": _strip_hits(h4_ctrl_ev),
            "h4_rr070": _strip_hits(h4_rr070_ev),
        },
        "bootstrap": bootstrap_results,
        "boundary_diagnostics": bdiag,
        "kill_gate": kill_gate,
    }

    results_path = out_dir / "results.json"
    report_path = out_dir / "report.md"
    receipt_path = out_dir / "receipt.json"
    write_json_atomic(results_path, results_payload, indent=2)
    atomic_write_text(_build_report_md(results_payload), report_path)

    receipt_payload = {
        **results_payload["receipt"],
        "outputs": {
            "results.json": _sha256_file(results_path),
            "report.md": _sha256_file(report_path),
            "train_receipt.json": _sha256_file(out_dir / "train_receipt.json"),
            "evals/h4_control/preds.json": _sha256_file(out_dir / "evals/h4_control/preds.json"),
            "evals/h4_control/eval.json": _sha256_file(out_dir / "evals/h4_control/eval.json"),
            "evals/h4_rr070/preds.json": _sha256_file(out_dir / "evals/h4_rr070/preds.json"),
            "evals/h4_rr070/eval.json": _sha256_file(out_dir / "evals/h4_rr070/eval.json"),
            **{f"models/s{sr['seed']}/vpg_transformer_s{sr['seed']}.pt": sr["checkpoint_sha256"] for sr in train_summary["seed_reports"]},
        },
        "kill_gate_summary": {k: v["decision"] for k, v in kill_gate.items()},
    }
    write_json_atomic(receipt_path, receipt_payload, indent=2)

    print("\n=== H-VPRG-4 COMPLETE ===", flush=True)
    print(_build_report_md(results_payload), flush=True)


if __name__ == "__main__":
    main()
