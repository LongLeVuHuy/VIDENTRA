"""Train & Evaluate R3-H1: VIDENTRA-VCMR-TVR v4 on tvr_train_sub -> tvr_dev.

Strictly follows Zero-Leakage rules:
- Defaults to `tvr_train_sub.jsonl` -> `tvr_dev.jsonl`
- Refuses `tvr_train_release` unless `--allow-full-train` is explicitly set
- Refuses `tvr_val` unless `--allow-locked-val` + canonical Track 2 lock + 64-char hex `--lock-sha256` are set
- Enforces P0-1 content-hash split isolation via `videntra.benchmarks.protocol_guard`
- Uses atomic checkpointing (`src/videntra/runtime/checkpointing.py`) & strict full-state `--resume-ckpt` guard
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import faulthandler
from functools import partial
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.protocol_guard import (  # noqa: E402
    RunMode,
    TrustedSplitRegistry,
    VerifiedRunContract,
    validate_tvr_run_contract,
    verify_hex_sha256,
)
from videntra.benchmarks.tvr.common import sha256_file  # noqa: E402
from videntra.benchmarks.tvr.dataset import (  # noqa: E402
    DEFAULT_TVR_DEV_DIR,
    DEFAULT_TVR_FEATURE_ROOT,
    LengthBucketBatchSampler,
    TVRFeatureBank,
)
from videntra.benchmarks.tvr.model_vcmr_v4 import (  # noqa: E402
    VIDENTRAVCMRStage2V4,
    compute_vcmr_losses_v4,
    decode_vcmr_v4_spans,
)
from videntra.benchmarks.tvr.model_vr_v3 import compute_nonzero_sub_mask  # noqa: E402
from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms  # noqa: E402
from videntra.evaluation.tvr_vcmr_evaluator import (  # noqa: E402
    evaluate_tvr_svmr,
    evaluate_tvr_vcmr,
    serialize_tvr_predictions,
)
from videntra.runtime.checkpointing import (  # noqa: E402
    atomic_torch_save,
    atomic_write_text,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
    restore_rng_state,
    validate_full_state_resume_payload,
)
from videntra.runtime.hardware_profiles import (  # noqa: E402
    ThermalAndReliabilityGuard,
    apply_runtime_profile,
    build_adamw_kwargs,
    resolve_runtime_profile,
)
from videntra.runtime.prefetcher import WindowsPinnedPrefetcher  # noqa: E402
from scripts.train_tvr_vcmr_v3 import (  # noqa: E402
    TVRVCMRTrainDatasetV3,
    collate_vcmr_v3_batch,
)


def _last_valid_lengths_cpu(mask: torch.Tensor) -> torch.Tensor:
    bs, m_cand, t_len = mask.shape
    t_pos = torch.arange(1, t_len + 1, dtype=torch.long).view(1, 1, t_len)
    return (mask.long() * t_pos).max(dim=-1).values.clamp(min=1).reshape(bs * m_cand)


def collate_vcmr_v4_batch(
    batch: Sequence[Mapping[str, Any]],
    max_q_len: int = 30,
    max_v_len: int = 100,
) -> dict[str, Any]:
    """Collate v3 fields plus precomputed CPU sequence lengths to eliminate CUDA->CPU stalls."""
    out: dict[str, Any] = collate_vcmr_v3_batch(batch, max_q_len=max_q_len, max_v_len=max_v_len)
    vm = out["v_mask"]
    sm = out["s_mask"]
    out["lengths_cpu"] = {
        "vis": _last_valid_lengths_cpu(vm),
        "sub": _last_valid_lengths_cpu(sm),
        "fus": _last_valid_lengths_cpu(vm | sm),
    }
    return out


def compute_accum_window_len(step_idx: int, total_batches: int, grad_accum: int) -> int:
    """Return actual number of micro-batches in the accumulation window containing `step_idx`."""
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if total_batches < 1:
        raise ValueError(f"total_batches must be >= 1, got {total_batches}")
    if step_idx < 0 or step_idx >= total_batches:
        raise ValueError(f"step_idx={step_idx} out of range [0, {total_batches})")
    group_start = (step_idx // grad_accum) * grad_accum
    return min(grad_accum, total_batches - group_start)


def _detect_amp_overflow(scaler: Any, opt: torch.optim.Optimizer) -> bool:
    if not scaler.is_enabled():
        return False
    found_inf_fn = getattr(scaler, "_found_inf_per_device", None)
    if callable(found_inf_fn):
        try:
            per_dev = found_inf_fn(opt)
            if per_dev:
                return any(bool(v.item() != 0.0) for v in per_dev.values())
        except Exception:
            pass
    return False


def step_optimizer_and_scheduler(
    *,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: Any,
    scaler: Any,
    max_norm: float = 1.0,
) -> tuple[bool, bool]:
    """Unscale, clip, step optimizer, update scaler, and advance scheduler iff step succeeded.

    Returns `(stepped, overflowed)`.
    """
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    overflowed = _detect_amp_overflow(scaler, opt)
    old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
    scaler.step(opt)
    scaler.update()
    if scaler.is_enabled() and not overflowed and scaler.get_scale() < old_scale:
        overflowed = True
    opt.zero_grad(set_to_none=True)
    if overflowed:
        return False, True
    if sched is not None:
        sched.step()
    return True, False


def validate_v4_run_paths(
    *,
    train_jsonl: Path | None,
    eval_jsonl: Path | None,
    vr_top100_path: Path | None,
    train_only: bool = False,
    is_eval_only: bool = False,
    allow_full_train: bool = False,
    allow_locked_val: bool = False,
    lock_sha256: str | None = None,
    lock_file: Path | None = None,
    registry: TrustedSplitRegistry | None = None,
) -> VerifiedRunContract:
    """Enforce strict P0-1 content-hash split isolation before reading any JSONL labels."""
    if lock_sha256 is not None:
        verify_hex_sha256(lock_sha256, field_name="--lock-sha256")
    if is_eval_only:
        mode: RunMode = "eval_final_val" if allow_locked_val else "eval_dev"
    elif train_only:
        mode = "train_only"
    else:
        mode = "train_dev"
    return validate_tvr_run_contract(
        mode=mode,
        train_jsonl=train_jsonl,
        eval_jsonl=eval_jsonl,
        vr_top100_path=vr_top100_path,
        allow_full_train=allow_full_train,
        allow_locked_val=allow_locked_val,
        lock_sha256=lock_sha256,
        lock_file=lock_file,
        registry=registry,
    )


@torch.inference_mode()
def evaluate_vcmr_dev_v4(
    model: VIDENTRAVCMRStage2V4,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vid2dur_idx: Mapping[str, Mapping[str, Any]],
    vr_top100: Mapping[str, Sequence[Sequence[Any]]],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    k_list: Sequence[int] = (10, 30, 50),
    alpha_vr: float = 2.0,
    tau_vr: float = 1.0,
    query_bs: int = 8,
    cand_chunk: int = 10,
    collect_raw_cache: bool = False,
) -> tuple[dict[int, Any], dict[int, Any], dict[str, Any] | None]:
    """Evaluate VCMR v4 with batched CPU->GPU staging, @inference_mode, and R2-H2 NMS."""
    model.eval()
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    k_max = max(k_list)
    vmap = dev_vid2dur_idx["val"] if ("val" in dev_vid2dur_idx and isinstance(dev_vid2dur_idx["val"], Mapping)) else dev_vid2dur_idx
    dev_vid2dur = {vn: float(info[0] if isinstance(info, (list, tuple)) else info["duration"]) for vn, info in vmap.items()}

    sub_nz_by_vid = {
        vn: ((np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3) if sa.shape[0] > 0 else np.zeros((0,), dtype=bool))
        for vn, sa in bank.sub_feats.items()
    }

    q_max_t = sorted(
        (min(100, max((int(bank.vis_feats[str(x[0])].shape[0]) for x in vr_top100[str(r["desc_id"])][:k_max]), default=1)), qi)
        for qi, r in enumerate(dev_rows)
    )
    sorted_indices = [qi for _, qi in q_max_t]

    preds_by_k: dict[int, dict[int, list[tuple[str, float, float, float]]]] = {int(k): {} for k in k_list}
    raw_cache: dict[str, Any] | None = {} if collect_raw_cache else None

    for b_st in range(0, len(sorted_indices), query_bs):
        sub_rows = [dev_rows[i] for i in sorted_indices[b_st : b_st + query_bs]]
        bs = len(sub_rows)

        cand_vnames: list[list[str]] = []
        cand_vr = np.zeros((bs, k_max), dtype=np.float32)
        t_max, q_max = 1, 1
        for bi, r in enumerate(sub_rows):
            did_s = str(r["desc_id"])
            q_max = max(q_max, int(bank.query_feats[int(r["desc_id"])].shape[0]))
            top_list = vr_top100[did_s][:k_max]
            vns = [str(x[0]) for x in top_list]
            scs = [float(x[1]) for x in top_list]
            cand_vnames.append(vns)
            cand_vr[bi, : len(scs)] = scs
            for vn in vns:
                t_max = max(t_max, int(bank.vis_feats[vn].shape[0]))
        t_max = min(100, t_max)
        q_max = min(30, q_max)

        qf_cpu = torch.zeros((bs, q_max, 768), dtype=in_dtype)
        qm_cpu = torch.zeros((bs, q_max), dtype=torch.bool)
        for bi, r in enumerate(sub_rows):
            qa = bank.query_feats[int(r["desc_id"])]
            nq = min(int(qa.shape[0]), q_max)
            if nq > 0:
                qf_cpu[bi, :nq] = torch.from_numpy(qa[:nq]).to(dtype=in_dtype)
                qm_cpu[bi, :nq] = True
        qf = qf_cpu.to(device, non_blocking=is_cuda)
        qm = qm_cpu.to(device, non_blocking=is_cuda)

        bst_c, bed_c, dst_c, ded_c, fmask_c = [], [], [], [], []
        for m_st in range(0, k_max, cand_chunk):
            m_ed = min(k_max, m_st + cand_chunk)
            cur_m = m_ed - m_st
            vf_cpu = torch.zeros((bs, cur_m, t_max, 4352), dtype=in_dtype)
            vm_cpu = torch.zeros((bs, cur_m, t_max), dtype=torch.bool)
            sf_cpu = torch.zeros((bs, cur_m, t_max, 768), dtype=in_dtype)
            sm_cpu = torch.zeros((bs, cur_m, t_max), dtype=torch.bool)
            for bi in range(bs):
                for lmi in range(cur_m):
                    gmi = m_st + lmi
                    if gmi >= len(cand_vnames[bi]):
                        continue
                    vn = cand_vnames[bi][gmi]
                    va = bank.vis_feats[vn]
                    nv = min(int(va.shape[0]), t_max)
                    if nv > 0:
                        vf_cpu[bi, lmi, :nv] = torch.from_numpy(va[:nv]).to(dtype=in_dtype)
                        vm_cpu[bi, lmi, :nv] = True
                    sa = bank.sub_feats[vn]
                    ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
                    if ns > 0:
                        sf_cpu[bi, lmi, :ns] = torch.from_numpy(sa[:ns]).to(dtype=in_dtype)
                        sm_cpu[bi, lmi, :ns] = torch.from_numpy(sub_nz_by_vid[vn][:ns])

            lengths_cpu = {"fus": _last_valid_lengths_cpu(vm_cpu | sm_cpu)}
            vf = vf_cpu.to(device, non_blocking=is_cuda)
            vm = vm_cpu.to(device, non_blocking=is_cuda)
            sf = sf_cpu.to(device, non_blocking=is_cuda)
            sm = sm_cpu.to(device, non_blocking=is_cuda)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                out = model(qf, qm, vf, vm, sf, sm, lengths_cpu=lengths_cpu, eval_only=True)
            fus = out["fus"]
            bst_c.append(fus["b_st"].reshape(bs, cur_m, t_max))
            bed_c.append(fus["b_ed"].reshape(bs, cur_m, t_max))
            dst_c.append(fus["delta_st"].reshape(bs, cur_m, t_max))
            ded_c.append(fus["delta_ed"].reshape(bs, cur_m, t_max))
            fmask_c.append(out["fus_mask"].reshape(bs, cur_m, t_max))
            del vf, vm, sf, sm, out, fus

        b_st_all = torch.cat(bst_c, dim=1)
        b_ed_all = torch.cat(bed_c, dim=1)
        dst_all = torch.cat(dst_c, dim=1)
        ded_all = torch.cat(ded_c, dim=1)
        fmask_all = torch.cat(fmask_c, dim=1)

        for bi, r in enumerate(sub_rows):
            did_int = int(r["desc_id"])
            for kv in k_list:
                k_int = int(kv)
                n_av = min(k_int, len(cand_vnames[bi]))
                vnames = cand_vnames[bi][:n_av]
                vdurs = [dev_vid2dur[vn] for vn in vnames]
                cands = decode_vcmr_v4_spans(
                    b_st=b_st_all[bi, :n_av],
                    b_ed=b_ed_all[bi, :n_av],
                    delta_st=dst_all[bi, :n_av],
                    delta_ed=ded_all[bi, :n_av],
                    valid_mask=fmask_all[bi, :n_av],
                    vr_scores=cand_vr[bi, :n_av],
                    vid_names=vnames,
                    vid_durs=vdurs,
                    alpha_vr=alpha_vr,
                    tau_vr=tau_vr,
                    max_pred_l=model.max_pred_l,
                    per_video_top_m=40,
                )
                preds_by_k[k_int][did_int] = zero_starvation_per_video_nms(
                    cands, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100
                )
                if raw_cache is not None and k_int == k_max:
                    raw_cache[str(did_int)] = cands

    metrics_by_k = {
        int(kv): evaluate_tvr_vcmr(list(dev_rows), preds_by_k[int(kv)], use_upstream_if_available=True)
        for kv in k_list
    }
    return metrics_by_k, preds_by_k, raw_cache


@torch.inference_mode()
def evaluate_svmr_dev_v4(
    model: VIDENTRAVCMRStage2V4,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vid2dur_idx: Mapping[str, Mapping[str, Any]],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate Single-Video Moment Retrieval (SVMR) + v/t/vt breakdown on GT videos."""
    model.eval()
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    vmap = dev_vid2dur_idx["val"] if ("val" in dev_vid2dur_idx and isinstance(dev_vid2dur_idx["val"], Mapping)) else dev_vid2dur_idx
    dev_vid2idx = {vn: int(info[1] if isinstance(info, (list, tuple)) else info["idx"]) for vn, info in vmap.items()}
    dev_vid2dur = {vn: float(info[0] if isinstance(info, (list, tuple)) else info["duration"]) for vn, info in vmap.items()}
    sub_nz_by_vid = {
        vn: ((np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3) if sa.shape[0] > 0 else np.zeros((0,), dtype=bool))
        for vn, sa in bank.sub_feats.items()
    }

    q_order = sorted((min(100, int(bank.vis_feats[str(r["vid_name"])].shape[0])), i) for i, r in enumerate(dev_rows))
    preds_map: dict[int, dict[str, Any]] = {}
    for st in range(0, len(q_order), batch_size):
        sub_rows = [dev_rows[i] for _, i in q_order[st : st + batch_size]]
        bs = len(sub_rows)
        q_max = min(30, max(1, max(int(bank.query_feats[int(r["desc_id"])].shape[0]) for r in sub_rows)))
        t_max = min(100, max(1, max(int(bank.vis_feats[str(r["vid_name"])].shape[0]) for r in sub_rows)))

        qf_cpu = torch.zeros((bs, q_max, 768), dtype=in_dtype)
        qm_cpu = torch.zeros((bs, q_max), dtype=torch.bool)
        vf_cpu = torch.zeros((bs, 1, t_max, 4352), dtype=in_dtype)
        vm_cpu = torch.zeros((bs, 1, t_max), dtype=torch.bool)
        sf_cpu = torch.zeros((bs, 1, t_max, 768), dtype=in_dtype)
        sm_cpu = torch.zeros((bs, 1, t_max), dtype=torch.bool)

        for bi, r in enumerate(sub_rows):
            qa = bank.query_feats[int(r["desc_id"])]
            nq = min(int(qa.shape[0]), q_max)
            if nq > 0:
                qf_cpu[bi, :nq] = torch.from_numpy(qa[:nq]).to(dtype=in_dtype)
                qm_cpu[bi, :nq] = True
            vn = str(r["vid_name"])
            va = bank.vis_feats[vn]
            nv = min(int(va.shape[0]), t_max)
            if nv > 0:
                vf_cpu[bi, 0, :nv] = torch.from_numpy(va[:nv]).to(dtype=in_dtype)
                vm_cpu[bi, 0, :nv] = True
            sa = bank.sub_feats[vn]
            ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
            if ns > 0:
                sf_cpu[bi, 0, :ns] = torch.from_numpy(sa[:ns]).to(dtype=in_dtype)
                sm_cpu[bi, 0, :ns] = torch.from_numpy(sub_nz_by_vid[vn][:ns])

        lengths_cpu = {"fus": _last_valid_lengths_cpu(vm_cpu | sm_cpu)}
        qf = qf_cpu.to(device, non_blocking=is_cuda)
        qm = qm_cpu.to(device, non_blocking=is_cuda)
        vf = vf_cpu.to(device, non_blocking=is_cuda)
        vm = vm_cpu.to(device, non_blocking=is_cuda)
        sf = sf_cpu.to(device, non_blocking=is_cuda)
        sm = sm_cpu.to(device, non_blocking=is_cuda)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
            out = model(qf, qm, vf, vm, sf, sm, lengths_cpu=lengths_cpu, eval_only=True)
        fus = out["fus"]
        fmask = out["fus_mask"].reshape(bs, 1, t_max)
        for bi, r in enumerate(sub_rows):
            vn = str(r["vid_name"])
            cands = decode_vcmr_v4_spans(
                b_st=fus["b_st"][bi : bi + 1],
                b_ed=fus["b_ed"][bi : bi + 1],
                delta_st=fus["delta_st"][bi : bi + 1],
                delta_ed=fus["delta_ed"][bi : bi + 1],
                valid_mask=fmask[bi],
                vr_scores=np.array([1.0], dtype=np.float32),
                vid_names=[vn],
                vid_durs=[dev_vid2dur[vn]],
                alpha_vr=0.0,
                max_pred_l=model.max_pred_l,
                per_video_top_m=100,
            )
            nms_kept = zero_starvation_per_video_nms(cands, iou_thr=0.7, per_video_top_m=100, per_video_max_keep=100, max_after_nms=100)
            did_int = int(r["desc_id"])
            preds_map[did_int] = {
                "desc_id": did_int,
                "desc": str(r["desc"]),
                "predictions": [[dev_vid2idx[p[0]], round(p[1], 3), round(p[2], 3), round(p[3], 5)] for p in nms_kept],
            }

    ordered = [preds_map[int(r["desc_id"])] for r in dev_rows]
    return evaluate_tvr_svmr({"video2idx": dev_vid2idx, "SVMR": ordered}, list(dev_rows), iou_thds=(0.5, 0.7), verbose=False)


def _save_mid_epoch_checkpoint(
    *,
    ckpt_path: Path,
    epoch: int,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: Any,
    scaler: Any,
    is_cuda: bool,
    best_score: float,
    best_ep: int,
    global_step: int,
    history: list[dict[str, Any]],
    serialized_args: Mapping[str, Any],
    code_hashes: Mapping[str, str],
    next_batch_idx: int,
    total_batches: int,
    run_status: str,
    train_ds: Any,
    sampler: Any,
    seed: int,
    loss_sums_t: Mapping[str, torch.Tensor],
    n_steps: int,
    skipped_overflow_steps: int,
    warm_start_from: str | None,
    warm_start_sha256: str | None,
) -> None:
    """Atomically save a full-state mid-epoch checkpoint and flush a `[CKPT_SAVED]` marker."""
    partial_loss_sums = {k: float(v.item()) for k, v in loss_sums_t.items()}
    atomic_torch_save(
        build_checkpoint_payload(
            epoch=epoch,
            model_state_dict=model.state_dict(),
            opt_state_dict=opt.state_dict(),
            sched_state_dict=sched.state_dict(),
            scaler_state_dict=scaler.state_dict() if is_cuda else None,
            best_score=best_score,
            best_ep=best_ep,
            global_step=global_step,
            history=history,
            args=serialized_args,
            hashes=code_hashes,
            rng_state=capture_rng_state(),
            epoch_completed=False,
            next_batch_idx=next_batch_idx,
            run_status=run_status,
            dataset_rng_state=train_ds.rng.getstate(),
            sampler_state={
                "epoch": epoch,
                "seed": seed,
                "batches_sha256": sampler.batches_sha256,
                "next_batch_idx": next_batch_idx,
            },
            partial_loss_sums=partial_loss_sums,
            partial_n_steps=n_steps,
            skipped_overflow_steps=skipped_overflow_steps,
            warm_start_from=warm_start_from,
            warm_start_sha256=warm_start_sha256,
        ),
        ckpt_path,
    )
    print(
        f"[CKPT_SAVED] type=mid_epoch ep={epoch:02d} next_batch={next_batch_idx}/{total_batches} "
        f"global_step={global_step} status={run_status} path={ckpt_path.name}",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    faulthandler.enable()
    parser = argparse.ArgumentParser(description="Train R3-H1 VIDENTRA-VCMR-TVR v4 on tvr_train_sub -> tvr_dev.")
    parser.add_argument("--dev-dir", type=Path, default=DEFAULT_TVR_DEV_DIR)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--v2d-json", type=Path, default=None)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_TVR_FEATURE_ROOT)
    parser.add_argument("--vr-top100-path", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_ens_bm25_top100.json")
    parser.add_argument("--vr-source", default="ens_bm25")
    parser.add_argument("--train-negs-path", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_train_sub_vr_v3_bm25_negs.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vcmr_stage2_v4")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--long-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--n-neg", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--win-size", type=int, default=5)
    parser.add_argument("--vlad-clusters", type=int, default=16)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--max-v-len", type=int, default=100)
    parser.add_argument("--max-pred-l", type=int, default=36)
    parser.add_argument("--offset-weight", type=float, default=0.35)
    parser.add_argument("--alpha-vr", type=float, default=1.5)
    parser.add_argument("--tau-vr", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--init-weights-from", type=Path, default=None)
    parser.add_argument("--allow-trainer-hash-mismatch", action="store_true")
    parser.add_argument("--eval-only-ckpt", type=Path, default=None)
    parser.add_argument("--train-only", action="store_true", help="Skip dev/val evaluation during full-train.")
    parser.add_argument("--allow-full-train", action="store_true")
    parser.add_argument("--allow-locked-val", action="store_true")
    parser.add_argument("--lock-sha256", default=None)
    parser.add_argument("--runtime-profile", choices=["eco", "balanced", "performance"], default=None)
    parser.add_argument("--ckpt-every-sec", type=float, default=600.0, help="Periodic atomic mid-epoch checkpoint interval in seconds (0 disables).")
    parser.add_argument("--log-every", type=int, default=None, help="Step logging interval (default: 10 if --max-steps set, else 200).")
    parser.add_argument("--prefetch-timeout-sec", type=float, default=120.0, help="Per-batch timeout for WindowsPinnedPrefetcher (seconds).")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    if args.resume_ckpt is not None and args.init_weights_from is not None:
        raise ValueError("--resume-ckpt and --init-weights-from are mutually exclusive.")

    profile = resolve_runtime_profile(args.runtime_profile)
    prof_receipt = apply_runtime_profile(profile)

    is_eval_only = args.eval_only_ckpt is not None
    train_only = bool(args.train_only or (args.allow_full_train and args.eval_jsonl is None and not is_eval_only))
    train_path = None if is_eval_only else (args.train_jsonl or (args.dev_dir / "tvr_train_sub.jsonl"))
    eval_path = args.eval_jsonl or (args.dev_dir / "tvr_dev.jsonl")
    v2d_path = args.v2d_json or (args.dev_dir / "tvr_dev_video2dur_idx.json")
    validate_v4_run_paths(
        train_jsonl=train_path,
        eval_jsonl=args.eval_jsonl if train_only else eval_path,
        vr_top100_path=None if train_only else args.vr_top100_path,
        train_only=train_only,
        is_eval_only=is_eval_only,
        allow_full_train=args.allow_full_train,
        allow_locked_val=args.allow_locked_val,
        lock_sha256=args.lock_sha256,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    resume_ck = load_resume_checkpoint(args.resume_ckpt, map_location=device) if (not is_eval_only and args.resume_ckpt is not None) else None
    warm_start_ck = load_resume_checkpoint(args.init_weights_from, map_location=device) if (not is_eval_only and args.init_weights_from is not None) else None
    warm_start_from = str(args.init_weights_from) if warm_start_ck is not None else None
    warm_start_sha256 = sha256_file(args.init_weights_from) if (warm_start_ck is not None and args.init_weights_from is not None) else None

    code_hashes: dict[str, str] = {}
    if not is_eval_only:
        assert train_path is not None
        code_hashes = {
            "train_tvr_vcmr_v4.py": sha256_file(Path(__file__)),
            "train_jsonl": sha256_file(train_path),
            "train_negs_path": sha256_file(args.train_negs_path),
        }
        if not train_only:
            code_hashes["eval_jsonl"] = sha256_file(eval_path)
            code_hashes["vr_top100_path"] = sha256_file(args.vr_top100_path)

    if resume_ck is not None:
        resume_expected_args = {
            "batch_size": args.batch_size,
            "long_batch_size": args.long_batch_size,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
            "n_neg": args.n_neg,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "win_size": args.win_size,
            "vlad_clusters": args.vlad_clusters,
            "gru_layers": args.gru_layers,
            "max_v_len": args.max_v_len,
            "max_pred_l": args.max_pred_l,
        }
        allow_hash_keys = ("train_tvr_vcmr_v4.py",) if args.allow_trainer_hash_mismatch else ()
        validate_full_state_resume_payload(
            resume_ck,
            require_scaler=is_cuda,
            expected_args=resume_expected_args,
            expected_hashes=code_hashes,
            allow_hash_mismatch_keys=allow_hash_keys,
            ckpt_label=f"--resume-ckpt ({args.resume_ckpt})",
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    raw_v2d = json.loads(v2d_path.read_text(encoding="utf-8"))
    dev_v2d = raw_v2d["val"] if "val" in raw_v2d else raw_v2d
    if train_only:
        dev_rows = []
        vr_dev_all = {}
        val_vids_check = set(dev_v2d.keys())
    else:
        dev_rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        vr_raw = json.loads(args.vr_top100_path.read_text(encoding="utf-8"))
        vr_dev_all = vr_raw[args.vr_source] if args.vr_source in vr_raw else vr_raw
        val_vids_check = {str(r["vid_name"]) for r in dev_rows}

    dev_vids = sorted({str(r["vid_name"]) for r in dev_rows})
    if is_eval_only:
        train_rows: list[dict[str, Any]] = []
        train_vids: list[str] = []
        train_hard_negs: dict[str, Any] = {}
        all_vids = dev_vids
        all_dids = [int(r["desc_id"]) for r in dev_rows]
    else:
        assert train_path is not None
        train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        train_hard_negs = json.loads(args.train_negs_path.read_text(encoding="utf-8"))
        train_vids = sorted({str(r["vid_name"]) for r in train_rows})
        if not set(train_vids).isdisjoint(val_vids_check):
            raise RuntimeError("Zero-leakage violation: train_vids and eval/val vids overlap!")
        all_vids = sorted(set(train_vids) | set(dev_vids))
        all_dids = [int(r["desc_id"]) for r in train_rows] + [int(r["desc_id"]) for r in dev_rows]
    bank = TVRFeatureBank(feature_root=args.feature_root, video_names=all_vids, desc_ids=all_dids)

    if is_cuda:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    model = VIDENTRAVCMRStage2V4(
        d_model=args.d_model,
        nhead=args.nhead,
        win_size=args.win_size,
        max_ctx_len=args.max_v_len,
        max_desc_len=30,
        max_pred_l=args.max_pred_l,
        vlad_clusters=args.vlad_clusters,
        gru_layers=args.gru_layers,
        dropout=0.1,
        drop_path=0.1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[VIDENTRAVCMRStage2V4] params={n_params:,} n_neg={args.n_neg} bs={args.batch_size}/{args.long_batch_size} ga={args.grad_accum}", flush=True)

    eval_rows = dev_rows[:200] if args.max_steps is not None else dev_rows
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt is not None:
        ck = load_resume_checkpoint(args.eval_only_ckpt, map_location=device)
        assert ck is not None
        model.load_state_dict(ck["model_state_dict"])
        metrics_by_k, _, _ = evaluate_vcmr_dev_v4(
            model, eval_rows, dev_v2d, vr_dev_all, bank, device, k_list=(10, 30, 50), alpha_vr=args.alpha_vr, tau_vr=args.tau_vr
        )
        svmr_m = evaluate_svmr_dev_v4(model, eval_rows, dev_v2d, bank, device)
        atomic_write_text(
            json.dumps({"svmr": svmr_m, "vcmr": {k: v["metrics"] for k, v in metrics_by_k.items()}}, indent=2) + "\n",
            args.out_dir / "tvr_dev_v4_eval.json",
        )
        return

    train_ds = TVRVCMRTrainDatasetV3(train_rows, train_vids, train_hard_negs, bank, n_neg=args.n_neg, seed=args.seed)
    sampler = LengthBucketBatchSampler(
        train_rows, bank, batch_size=args.batch_size, long_batch_size=args.long_batch_size, max_v_len=args.max_v_len, jitter=8.0, seed=args.seed
    )
    collate_fn = partial(collate_vcmr_v4_batch, max_q_len=30, max_v_len=args.max_v_len)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate_fn, pin_memory=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, **build_adamw_kwargs(profile, is_cuda=is_cuda))
    steps_per_ep = max(1, math.ceil(len(loader) / max(1, args.grad_accum)))
    total_steps = max(1, args.epochs * steps_per_ep)
    warmup_steps = min(steps_per_ep, max(1, total_steps // 12))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(max(1, warmup_steps))
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    start_ep, best_score, best_ep, global_step = 1, -1.0, 0, 0
    skipped_overflow_steps = 0
    history: list[dict[str, Any]] = []
    resume_mid_epoch = False
    resume_next_batch_idx = 0
    resume_sampler_sha: str | None = None
    resume_sampler_epoch: int | None = None
    resume_sampler_seed: int | None = None
    resume_dataset_rng: Any | None = None
    resume_global_rng: Any | None = None
    resume_partial_loss_sums: dict[str, float] | None = None
    resume_partial_n_steps = 0
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"], strict=True)
        opt.load_state_dict(resume_ck["opt_state_dict"])
        sched.load_state_dict(resume_ck["sched_state_dict"])
        if resume_ck.get("scaler_state_dict") is not None and is_cuda:
            scaler.load_state_dict(resume_ck["scaler_state_dict"])
        best_score = float(resume_ck.get("best_metric", resume_ck.get("best_score", -1.0)))
        best_ep = int(resume_ck.get("best_ep", 0))
        global_step = int(resume_ck.get("global_step", 0))
        skipped_overflow_steps = int(resume_ck.get("skipped_overflow_steps", 0))
        history = list(resume_ck.get("history", []))
        if resume_ck.get("epoch_completed", True):
            start_ep = int(resume_ck["epoch"]) + 1
        else:
            start_ep = int(resume_ck["epoch"])
            resume_mid_epoch = True
            resume_next_batch_idx = int(resume_ck["next_batch_idx"])
            s_state = resume_ck["sampler_state"]
            resume_sampler_sha = str(s_state["batches_sha256"])
            resume_sampler_epoch = int(s_state.get("epoch", start_ep))
            resume_sampler_seed = int(s_state.get("seed", args.seed))
            resume_dataset_rng = resume_ck["dataset_rng_state"]
            resume_global_rng = resume_ck.get("rng_state")
            resume_partial_loss_sums = dict(resume_ck.get("partial_loss_sums") or {})
            resume_partial_n_steps = int(resume_ck.get("partial_n_steps") or 0)
        restore_rng_state(resume_ck.get("rng_state"))
        del resume_ck
    elif warm_start_ck is not None:
        model.load_state_dict(warm_start_ck["model_state_dict"], strict=True)
        del warm_start_ck

    serialized_args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    guard = ThermalAndReliabilityGuard(profile)
    stop_early = False
    stopped_mid_epoch = False
    t0 = perf_counter()
    for ep in range(start_ep, args.epochs + 1):
        t_ep = perf_counter()
        train_ds.set_epoch(ep)
        sampler.set_epoch(ep, start_batch_idx=0)
        total_batches = sampler.total_batches
        epoch_start_batch_idx = 0
        loss_sums_t: dict[str, torch.Tensor] = {}
        n_steps = 0
        pending_mid_epoch_rng: Any | None = None
        if resume_mid_epoch and ep == start_ep:
            if resume_sampler_epoch != ep or resume_sampler_seed != args.seed:
                raise ValueError(
                    f"Mid-epoch sampler metadata mismatch: ckpt=(ep={resume_sampler_epoch}, seed={resume_sampler_seed}) "
                    f"!= current=(ep={ep}, seed={args.seed})"
                )
            if sampler.batches_sha256 != resume_sampler_sha:
                raise ValueError(
                    f"Mid-epoch sampler batches_sha256 mismatch at ep={ep}: "
                    f"ckpt={resume_sampler_sha} != current={sampler.batches_sha256}"
                )
            sampler.start_batch_idx = resume_next_batch_idx
            epoch_start_batch_idx = resume_next_batch_idx
            train_ds.rng.setstate(resume_dataset_rng)
            if resume_partial_loss_sums:
                loss_sums_t = {
                    k: torch.tensor(float(v), dtype=torch.float32, device=device)
                    for k, v in resume_partial_loss_sums.items()
                }
            n_steps = resume_partial_n_steps
            pending_mid_epoch_rng = resume_global_rng
            resume_mid_epoch = False
            resume_dataset_rng = None
            resume_global_rng = None
            resume_partial_loss_sums = None

        model.train()
        opt.zero_grad(set_to_none=True)
        win_info_sums: dict[str, torch.Tensor] = {}
        win_n = 0
        saved_next_batch_idx = epoch_start_batch_idx
        log_every = int(args.log_every) if args.log_every is not None else (10 if args.max_steps is not None else 200)
        next_log_step = ((n_steps // log_every) + 1) * log_every
        last_ckpt_t = perf_counter()

        batch_iter: Any = (
            WindowsPinnedPrefetcher(
                loader,
                device=device,
                prefetch_depth=profile.prefetch_depth,
                use_copy_stream=profile.use_copy_stream,
                get_timeout_sec=args.prefetch_timeout_sec,
            )
            if is_cuda
            else loader
        )
        for local_i, batch in enumerate(batch_iter):
            # Restore global RNG after DataLoader.__iter__ consumes its internal _base_seed draw.
            if pending_mid_epoch_rng is not None:
                restore_rng_state(pending_mid_epoch_rng)
                pending_mid_epoch_rng = None
            global_batch_idx = epoch_start_batch_idx + local_i
            win_len = compute_accum_window_len(global_batch_idx, total_batches, args.grad_accum)
            group_start = (global_batch_idx // args.grad_accum) * args.grad_accum
            is_window_end = ((global_batch_idx + 1) % args.grad_accum == 0) or (global_batch_idx + 1 == total_batches)
            lengths_cpu = batch.get("lengths_cpu")
            batch_dev = (
                batch
                if is_cuda
                else {
                    k: (v.to(device, dtype=torch.float32) if v.dtype == torch.float16 else v.to(device))
                    for k, v in batch.items()
                    if k != "lengths_cpu"
                }
            )
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                out = model(
                    batch_dev["q_feat"], batch_dev["q_mask"],
                    batch_dev["v_feat"], batch_dev["v_mask"],
                    batch_dev["s_feat"], batch_dev["s_mask"],
                    lengths_cpu=lengths_cpu,
                    eval_only=False,
                )
                loss, info = compute_vcmr_losses_v4(model, out, batch_dev, offset_weight=args.offset_weight, sync_scalars=False)
            scaler.scale(loss / float(win_len)).backward()
            for k, v in info.items():
                vd = v.detach()
                win_info_sums[k] = vd if k not in win_info_sums else (win_info_sums[k] + vd)
            win_n += 1

            if is_window_end:
                win_total_val = float(win_info_sums["total"].item()) / float(win_n)
                if not math.isfinite(win_total_val):
                    act = guard.check_step(step=global_step, loss_value=win_total_val)
                    print(f"[ThermalGuard] Early safe stop before step ({act.status}): {act.warnings}", flush=True)
                    opt.zero_grad(set_to_none=True)
                    stop_early = True
                    stopped_mid_epoch = True
                    saved_next_batch_idx = group_start
                    break

                did_step, overflowed = step_optimizer_and_scheduler(
                    model=model, opt=opt, sched=sched, scaler=scaler, max_norm=1.0
                )
                if overflowed:
                    skipped_overflow_steps += 1
                if did_step:
                    global_step += 1

                for k, v in win_info_sums.items():
                    loss_sums_t[k] = v if k not in loss_sums_t else (loss_sums_t[k] + v)
                n_steps += win_n
                win_info_sums = {}
                win_n = 0
                saved_next_batch_idx = global_batch_idx + 1

                if n_steps >= next_log_step or saved_next_batch_idx == total_batches:
                    elapsed = perf_counter() - t_ep
                    tot_avg = float(loss_sums_t["total"].item()) / max(1, n_steps)
                    step_vals = {k: float(v.item()) for k, v in info.items()}
                    print(
                        f"  [ep {ep:02d} step {n_steps}/{total_batches}] total={tot_avg:.4f} "
                        f"bnd_fus={step_vals['bnd_fus']:.4f} bnd_vis={step_vals['bnd_vis']:.4f} bnd_sub={step_vals['bnd_sub']:.4f} "
                        f"off={step_vals['off']:.4f} sec/step={elapsed/max(1, n_steps):.3f}s",
                        flush=True,
                    )
                    next_log_step = ((n_steps // log_every) + 1) * log_every

                if did_step:
                    act = guard.check_step(step=global_step, loss_value=win_total_val)
                    if act.status == "paced_thermal":
                        t_c = act.gpu_metrics.get("temp_c") if act.gpu_metrics else None
                        print(
                            f"[ThermalGuard] paced_thermal temp={t_c}C cooldown={act.cooldown_sec:.1f}s step={global_step}",
                            flush=True,
                        )
                    elif act.status in ("abort_nan", "stop_thermal", "stop_stall"):
                        print(f"[ThermalGuard] Early safe stop ({act.status}): {act.warnings}", flush=True)
                        stop_early = True
                        stopped_mid_epoch = True
                        break

                if args.max_steps is not None and n_steps >= int(args.max_steps):
                    if saved_next_batch_idx < total_batches:
                        stopped_mid_epoch = True
                    break

                if (
                    float(args.ckpt_every_sec) > 0.0
                    and saved_next_batch_idx < total_batches
                    and (perf_counter() - last_ckpt_t) >= float(args.ckpt_every_sec)
                ):
                    _save_mid_epoch_checkpoint(
                        ckpt_path=args.out_dir / "latest_vcmr_v4.pt",
                        epoch=ep,
                        model=model,
                        opt=opt,
                        sched=sched,
                        scaler=scaler,
                        is_cuda=is_cuda,
                        best_score=best_score,
                        best_ep=best_ep,
                        global_step=global_step,
                        history=history,
                        serialized_args=serialized_args,
                        code_hashes=code_hashes,
                        next_batch_idx=saved_next_batch_idx,
                        total_batches=total_batches,
                        run_status="in_progress",
                        train_ds=train_ds,
                        sampler=sampler,
                        seed=args.seed,
                        loss_sums_t=loss_sums_t,
                        n_steps=n_steps,
                        skipped_overflow_steps=skipped_overflow_steps,
                        warm_start_from=warm_start_from,
                        warm_start_sha256=warm_start_sha256,
                    )
                    last_ckpt_t = perf_counter()

        if stopped_mid_epoch:
            _save_mid_epoch_checkpoint(
                ckpt_path=args.out_dir / "latest_vcmr_v4.pt",
                epoch=ep,
                model=model,
                opt=opt,
                sched=sched,
                scaler=scaler,
                is_cuda=is_cuda,
                best_score=best_score,
                best_ep=best_ep,
                global_step=global_step,
                history=history,
                serialized_args=serialized_args,
                code_hashes=code_hashes,
                next_batch_idx=saved_next_batch_idx,
                total_batches=total_batches,
                run_status="stopped_mid_epoch",
                train_ds=train_ds,
                sampler=sampler,
                seed=args.seed,
                loss_sums_t=loss_sums_t,
                n_steps=n_steps,
                skipped_overflow_steps=skipped_overflow_steps,
                warm_start_from=warm_start_from,
                warm_start_sha256=warm_start_sha256,
            )
            del model, bank
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()
            return

        avg_info = {k: round(float(v.item()) / max(1, n_steps), 4) for k, v in loss_sums_t.items()}
        vram_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0
        should_eval = (not train_only) and ((ep % max(1, int(args.eval_every)) == 0) or (ep == args.epochs))
        if should_eval:
            m_by_k, _, _ = evaluate_vcmr_dev_v4(model, eval_rows, dev_v2d, vr_dev_all, bank, device, k_list=(30,), alpha_vr=args.alpha_vr, tau_vr=args.tau_vr)
            svmr_ep = evaluate_svmr_dev_v4(model, eval_rows, dev_v2d, bank, device)
            m30 = m_by_k[30]["metrics"]
            sel = float(m30["0.7-r1"])
            history.append({"epoch": ep, "global_step": global_step, "train_sec": round(perf_counter() - t_ep, 2), "vram_res_mib": vram_res, "losses": avg_info, "k30": m30, "svmr": svmr_ep["SVMR"]})
            print(
                f"[ep {ep:02d}/{args.epochs}] loss={avg_info['total']:.4f} vram={vram_res:.0f}MiB "
                f"SVMR 0.5/0.7-r1={svmr_ep['SVMR']['0.5-r1']:.2f}/{svmr_ep['SVMR']['0.7-r1']:.2f} "
                f"VCMR-K30 0.5/0.7-r1={m30['0.5-r1']:.2f}/{sel:.2f}",
                flush=True,
            )
            if sel > best_score:
                best_score = sel
                best_ep = ep
                atomic_torch_save(
                    build_checkpoint_payload(
                        epoch=ep, model_state_dict=model.state_dict(), best_score=best_score, best_ep=best_ep,
                        global_step=global_step, history=history, args=serialized_args, hashes=code_hashes,
                        epoch_completed=True, next_batch_idx=0, run_status="completed" if ep == args.epochs else "in_progress",
                        skipped_overflow_steps=skipped_overflow_steps,
                        warm_start_from=warm_start_from, warm_start_sha256=warm_start_sha256,
                    ),
                    args.out_dir / "best_vcmr_v4.pt",
                )
        else:
            history.append({"epoch": ep, "global_step": global_step, "train_sec": round(perf_counter() - t_ep, 2), "vram_res_mib": vram_res, "losses": avg_info})
            print(f"[ep {ep:02d}/{args.epochs}] loss={avg_info['total']:.4f} vram={vram_res:.0f}MiB (eval skipped)", flush=True)

        atomic_torch_save(
            build_checkpoint_payload(
                epoch=ep, model_state_dict=model.state_dict(), opt_state_dict=opt.state_dict(),
                sched_state_dict=sched.state_dict(), scaler_state_dict=scaler.state_dict() if is_cuda else None,
                best_score=best_score, best_ep=best_ep, global_step=global_step, history=history,
                args=serialized_args, hashes=code_hashes, rng_state=capture_rng_state(),
                epoch_completed=True, next_batch_idx=0, run_status="completed" if ep == args.epochs else "in_progress",
                skipped_overflow_steps=skipped_overflow_steps,
                warm_start_from=warm_start_from, warm_start_sha256=warm_start_sha256,
            ),
            args.out_dir / "latest_vcmr_v4.pt",
        )
        print(
            f"[CKPT_SAVED] type=epoch ep={ep:02d} global_step={global_step} "
            f"status={'completed' if ep == args.epochs else 'in_progress'} path=latest_vcmr_v4.pt",
            flush=True,
        )
        if stop_early:
            break

    if train_only:
        atomic_torch_save(
            build_checkpoint_payload(
                epoch=args.epochs, model_state_dict=model.state_dict(), best_score=best_score, best_ep=args.epochs,
                global_step=global_step, history=history, args=serialized_args, hashes=code_hashes,
                epoch_completed=True, next_batch_idx=0, run_status="completed",
                skipped_overflow_steps=skipped_overflow_steps,
                warm_start_from=warm_start_from, warm_start_sha256=warm_start_sha256,
            ),
            args.out_dir / "final_vcmr_v4.pt",
        )
        atomic_write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "train_only": True,
                    "epochs_completed": len(history),
                    "history": history,
                    "runtime_profile": prof_receipt,
                    "guard_summary": guard.summary(),
                    "total_train_sec": round(perf_counter() - t0, 2),
                    "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0,
                },
                indent=2,
            )
            + "\n",
            args.out_dir / "tvr_train_v4_metrics.json",
        )
        del model, bank
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        return

    best_ck = load_resume_checkpoint(
        args.out_dir / "best_vcmr_v4.pt" if (args.out_dir / "best_vcmr_v4.pt").exists() else args.out_dir / "latest_vcmr_v4.pt",
        map_location=device,
    )
    assert best_ck is not None
    model.load_state_dict(best_ck["model_state_dict"])
    metrics_by_k, preds_by_k, _ = evaluate_vcmr_dev_v4(
        model, eval_rows, dev_v2d, vr_dev_all, bank, device, k_list=(10, 30, 50), alpha_vr=args.alpha_vr, tau_vr=args.tau_vr
    )
    svmr_final = evaluate_svmr_dev_v4(model, eval_rows, dev_v2d, bank, device)
    atomic_write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "best_epoch": best_ep,
                "best_metric": best_score,
                "svmr": svmr_final,
                "metrics_by_k": {k: v["metrics"] for k, v in metrics_by_k.items()},
                "metrics_by_type_k50": metrics_by_k[50]["metrics_by_type"],
                "history": history,
                "runtime_profile": prof_receipt,
                "guard_summary": guard.summary(),
                "total_train_sec": round(perf_counter() - t0, 2),
                "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0,
            },
            indent=2,
        )
        + "\n",
        args.out_dir / "tvr_dev_v4_metrics.json",
    )
    if args.max_steps is None:
        vmap = dev_v2d["val"] if ("val" in dev_v2d and isinstance(dev_v2d["val"], Mapping)) else dev_v2d
        dev_vid2idx = {vn: int(info[1] if isinstance(info, (list, tuple)) else info["idx"]) for vn, info in vmap.items()}
        payload_preds = serialize_tvr_predictions(
            eval_rows,
            preds_by_k[50],
            dev_vid2idx,
            max_pred_per_query=100,
        )
        atomic_write_text(json.dumps(payload_preds) + "\n", args.out_dir / "tvr_dev_v4_preds_top100.json")

    del model, bank
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
