"""Standalone Post-task-604 Hardware Performance Micro-Benchmark Runner.

Measures fixed-seed 150-step (+20 warmup) throughput, phase breakdown, CPU/RAM/VRAM/temp/power/energy,
and strict numerical parity against saved baseline receipts. Safe to run synthetic CPU smoke checks
anytime without touching CUDA or active training jobs.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.runtime.hardware_profiles import (  # noqa: E402
    apply_runtime_profile,
    build_adamw_kwargs,
    resolve_runtime_profile,
)
from videntra.runtime.prefetcher import WindowsPinnedPrefetcher  # noqa: E402
from videntra.runtime.telemetry_profiler import (  # noqa: E402
    HardwareTelemetrySampler,
    PhaseTimer,
    ThermalAndReliabilityGuard,
    compare_benchmark_receipts,
    write_benchmark_receipt,
)


def _synthetic_batches(n_batches: int, *, bs: int = 8, t_len: int = 24, seed: int = 20261215):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_batches):
        yield {
            "x": torch.randn((bs, t_len, 128), generator=g, dtype=torch.float32),
            "y": torch.randint(0, t_len, (bs,), generator=g, dtype=torch.long),
        }


def _run_synthetic_trial(
    args: argparse.Namespace,
    profile: Any,
    device: torch.device,
    trial_i: int,
) -> dict[str, Any]:
    is_cuda = device.type == "cuda"
    total_steps = int(args.warmup_steps) + int(args.measure_steps)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 1)).to(device)
    opt_kwargs = build_adamw_kwargs(profile, is_cuda=is_cuda) if args.mode == "profiled" else {}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, **opt_kwargs)
    timer = PhaseTimer(use_cuda=is_cuda, warmup_steps=args.warmup_steps)
    no_gpu = (lambda: {}) if not is_cuda else None
    guard = ThermalAndReliabilityGuard(profile, gpu_probe=no_gpu)

    raw_iter = _synthetic_batches(total_steps, seed=args.seed)
    loader: Any = (
        WindowsPinnedPrefetcher(
            raw_iter,
            device=device,
            prefetch_depth=profile.prefetch_depth,
            use_copy_stream=profile.use_copy_stream,
        )
        if args.mode == "profiled"
        else raw_iter
    )

    last_loss = 0.0
    t_measure_0 = 0.0
    measured_done = 0
    with HardwareTelemetrySampler(interval_sec=0.25, gpu_probe=no_gpu) as sampler:
        it = iter(loader)
        for step in range(total_steps):
            if step == args.warmup_steps:
                if is_cuda:
                    torch.cuda.synchronize()
                t_measure_0 = perf_counter()

            with timer.phase("data_wait", step=step):
                batch = next(it)

            with timer.phase("h2d", step=step):
                if args.mode != "profiled":
                    batch = {k: v.to(device) for k, v in batch.items()}

            with timer.phase("fwd_loss", step=step):
                opt.zero_grad(set_to_none=True)
                logits = model(batch["x"]).squeeze(-1)
                loss = F.cross_entropy(logits, batch["y"])

            with timer.phase("bwd", step=step):
                loss.backward()

            with timer.phase("opt", step=step):
                opt.step()

            if step >= args.warmup_steps:
                measured_done += 1

            if args.mode == "baseline" or (step + 1) % 25 == 0 or step + 1 == total_steps:
                last_loss = float(loss.detach().item())
                act = guard.check_step(step=step, loss_value=last_loss)
                if act.status in ("abort_nan", "stop_thermal", "stop_stall"):
                    break

        if is_cuda:
            torch.cuda.synchronize()
        elapsed = perf_counter() - t_measure_0

    hw_sum = sampler.summary(measured_steps=max(1, measured_done), elapsed_sec=elapsed)
    hw_sum["final_loss"] = round(last_loss, 6)
    hw_sum["phases"] = timer.summary()
    hw_sum["guard"] = guard.summary()
    hw_sum["trial"] = trial_i
    return hw_sum


def _load_vcmr_v4_resources(args: argparse.Namespace) -> dict[str, Any]:
    from videntra.benchmarks.tvr_training import TVRVCMRTrainDatasetV3
    from videntra.benchmarks.tvr.dataset import (
        DEFAULT_TVR_DEV_DIR,
        DEFAULT_TVR_FEATURE_ROOT,
        TVRFeatureBank,
    )

    dev_dir = args.dev_dir or DEFAULT_TVR_DEV_DIR
    feat_root = args.feature_root or DEFAULT_TVR_FEATURE_ROOT
    train_path = dev_dir / "tvr_train_sub.jsonl"
    negs_path = args.train_negs_path or (
        REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_train_sub_vr_v3_bm25_negs.json"
    )
    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_hard_negs = json.loads(negs_path.read_text(encoding="utf-8"))
    train_vids = sorted({str(r["vid_name"]) for r in train_rows})
    train_dids = [int(r["desc_id"]) for r in train_rows]
    bank = TVRFeatureBank(feature_root=feat_root, video_names=train_vids, desc_ids=train_dids)
    train_ds = TVRVCMRTrainDatasetV3(train_rows, train_vids, train_hard_negs, bank, n_neg=args.n_neg, seed=args.seed)
    return {"train_rows": train_rows, "bank": bank, "train_ds": train_ds}


def _run_vcmr_v4_trial(
    args: argparse.Namespace,
    profile: Any,
    device: torch.device,
    trial_i: int,
    resources: dict[str, Any],
) -> dict[str, Any]:
    from videntra.benchmarks.tvr_training import collate_vcmr_v4_batch
    from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4, compute_vcmr_losses_v4
    from videntra.benchmarks.tvr.dataset import LengthBucketBatchSampler

    is_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (is_cuda and args.amp_dtype == "bf16") else torch.float16
    total_steps = int(args.warmup_steps) + int(args.measure_steps)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if is_cuda:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    train_rows = resources["train_rows"]
    bank = resources["bank"]
    train_ds = resources["train_ds"]
    train_ds.set_epoch(1)

    sampler = LengthBucketBatchSampler(
        train_rows,
        bank,
        batch_size=args.batch_size,
        long_batch_size=args.long_batch_size,
        max_v_len=100,
        jitter=8.0,
        seed=args.seed,
    )
    sampler.set_epoch(1)
    collate_fn = partial(collate_vcmr_v4_batch, max_q_len=30, max_v_len=100)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate_fn, pin_memory=False)

    model = VIDENTRAVCMRStage2V4(
        d_model=384,
        nhead=8,
        win_size=5,
        max_ctx_len=100,
        max_desc_len=30,
        max_pred_l=36,
        vlad_clusters=16,
        gru_layers=1,
        dropout=0.1,
        drop_path=0.1,
    ).to(device)

    opt_kwargs = build_adamw_kwargs(profile, is_cuda=is_cuda) if args.mode == "profiled" else {}
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01, **opt_kwargs)
    steps_per_ep = max(1, math.ceil(len(loader) / max(1, args.grad_accum)))
    total_sched_steps = max(1, 10 * steps_per_ep)
    warmup_sched = min(steps_per_ep, max(1, total_sched_steps // 12))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(max(1, warmup_sched))
        if s < warmup_sched
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_sched) / float(max(1, total_sched_steps - warmup_sched))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda and amp_dtype == torch.float16)

    timer = PhaseTimer(use_cuda=is_cuda, warmup_steps=args.warmup_steps)
    guard = ThermalAndReliabilityGuard(profile)
    batch_iter: Any = (
        WindowsPinnedPrefetcher(
            loader, device=device, prefetch_depth=profile.prefetch_depth, use_copy_stream=profile.use_copy_stream
        )
        if (args.mode == "profiled" and is_cuda)
        else loader
    )

    model.train()
    opt.zero_grad(set_to_none=True)
    loss_tensors: list[torch.Tensor] = []
    grad_norm_step51_t: torch.Tensor | None = None
    t_measure_0 = 0.0
    measured_done = 0

    with HardwareTelemetrySampler(interval_sec=0.25) as hw_sampler:
        it = iter(batch_iter)
        for step in range(total_steps):
            if step == args.warmup_steps:
                if is_cuda:
                    torch.cuda.synchronize()
                t_measure_0 = perf_counter()

            with timer.phase("data_wait", step=step):
                batch = next(it)

            with timer.phase("h2d", step=step):
                if args.mode == "profiled" and is_cuda:
                    lengths_cpu = batch.get("lengths_cpu")
                    batch_dev = batch
                else:
                    lengths_cpu = batch.get("lengths_cpu") if args.mode == "profiled" else None
                    batch_dev = {
                        k: (
                            v.to(device)
                            if is_cuda
                            else (v.to(device, dtype=torch.float32) if v.dtype == torch.float16 else v.to(device))
                        )
                        for k, v in batch.items()
                        if k != "lengths_cpu"
                    }

            with timer.phase("fwd_loss", step=step):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=is_cuda):
                    out = model(
                        batch_dev["q_feat"],
                        batch_dev["q_mask"],
                        batch_dev["v_feat"],
                        batch_dev["v_mask"],
                        batch_dev["s_feat"],
                        batch_dev["s_mask"],
                        lengths_cpu=lengths_cpu,
                        eval_only=False,
                    )
                    loss, _ = compute_vcmr_losses_v4(
                        model,
                        out,
                        batch_dev,
                        offset_weight=0.35,
                        sync_scalars=(args.mode == "baseline"),
                    )

            with timer.phase("bwd", step=step):
                if scaler.is_enabled():
                    scaler.scale(loss / float(args.grad_accum)).backward()
                else:
                    (loss / float(args.grad_accum)).backward()

            with timer.phase("opt", step=step):
                if (step + 1) % args.grad_accum == 0:
                    if scaler.is_enabled():
                        scaler.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if step == 50:
                        grad_norm_step51_t = gn.detach()
                    if scaler.is_enabled():
                        old_scale = scaler.get_scale()
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                        if scaler.get_scale() >= old_scale:
                            sched.step()
                    else:
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        sched.step()

            loss_tensors.append(loss.detach())
            if step >= args.warmup_steps:
                measured_done += 1

            if args.mode == "baseline" or (step + 1) % 25 == 0 or step + 1 == total_steps:
                cur_loss = float(loss_tensors[-1].item())
                act = guard.check_step(step=step, loss_value=cur_loss)
                if act.status in ("abort_nan", "stop_thermal", "stop_stall"):
                    break

        if is_cuda:
            torch.cuda.synchronize()
        elapsed = perf_counter() - t_measure_0

    losses_np = np.asarray([float(t.item()) for t in loss_tensors], dtype=np.float64)
    hw_sum = hw_sampler.summary(measured_steps=max(1, measured_done), elapsed_sec=elapsed)
    if losses_np.size >= 50:
        hw_sum["step_50_loss"] = round(float(losses_np[49]), 6)
        hw_sum["mean_loss_50"] = round(float(np.mean(losses_np[:50])), 6)
    hw_sum["mean_loss_150"] = round(float(np.mean(losses_np[: min(150, losses_np.size)])), 6) if losses_np.size else 0.0
    hw_sum["final_loss"] = round(float(losses_np[-1]), 6) if losses_np.size else 0.0
    if grad_norm_step51_t is not None:
        hw_sum["grad_norm_step51"] = round(float(grad_norm_step51_t.item()), 6)
    hw_sum["torch_max_vram_reserved_mib"] = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0
    hw_sum["phases"] = timer.summary()
    hw_sum["guard"] = guard.summary()
    hw_sum["trial"] = trial_i
    return hw_sum


def run_microbenchmark(args: argparse.Namespace) -> dict[str, Any]:
    profile = resolve_runtime_profile(args.profile)
    prof_receipt = apply_runtime_profile(profile) if args.mode == "profiled" else {"mode": "baseline_unprofiled"}
    device = torch.device("cpu" if args.synthetic_cpu or not torch.cuda.is_available() else args.device)

    workload = getattr(args, "workload", "synthetic")
    resources = _load_vcmr_v4_resources(args) if workload == "vcmr_v4" else None

    trial_summaries: list[dict[str, Any]] = []
    for trial_i in range(int(args.trials)):
        if workload == "vcmr_v4":
            assert resources is not None
            trial_summaries.append(_run_vcmr_v4_trial(args, profile, device, trial_i, resources))
        else:
            trial_summaries.append(_run_synthetic_trial(args, profile, device, trial_i))

    agg = dict(trial_summaries[-1])
    agg["sec_per_step_mean"] = round(float(np.mean([t["sec_per_step"] for t in trial_summaries])), 6)
    agg["sec_per_step_std"] = round(float(np.std([t["sec_per_step"] for t in trial_summaries])), 6)
    payload: dict[str, Any] = {
        "workload": workload,
        "mode": args.mode,
        "device": str(device),
        "seed": int(args.seed),
        "runtime_profile": prof_receipt,
        "summary": agg,
        "trials": trial_summaries,
    }
    if workload == "vcmr_v4":
        payload["config"] = {
            "bs": int(args.batch_size),
            "long_bs": int(args.long_batch_size),
            "ga": int(args.grad_accum),
            "n_neg": int(args.n_neg),
            "amp_dtype": str(args.amp_dtype),
            "warmup_steps": int(args.warmup_steps),
            "measure_steps": int(args.measure_steps),
        }
    if args.compare_against is not None and args.compare_against.exists():
        base_doc = json.loads(args.compare_against.read_text(encoding="utf-8"))
        base_sum = base_doc.get("summary", base_doc)
        comp = compare_benchmark_receipts(base_sum, agg)
        for k in ("step_50_loss", "mean_loss_50", "mean_loss_150", "grad_norm_step51"):
            if k in base_sum and k in agg:
                comp[f"{k}_delta"] = round(abs(float(agg[k]) - float(base_sum[k])), 6)
        payload["comparison"] = comp

    if args.out_receipt is not None:
        write_benchmark_receipt(args.out_receipt, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="VIDENTRA Hardware Performance Micro-Benchmark.")
    parser.add_argument("--workload", choices=["synthetic", "vcmr_v4"], default="synthetic")
    parser.add_argument("--mode", choices=["baseline", "profiled"], default="profiled")
    parser.add_argument("--profile", choices=["eco", "balanced", "performance"], default="balanced")
    parser.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measure-steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--long-batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=3)
    parser.add_argument("--n-neg", type=int, default=8)
    parser.add_argument("--dev-dir", type=Path, default=None)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--train-negs-path", type=Path, default=None)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--synthetic-cpu", action="store_true", help="Force CPU-only synthetic microbenchmark.")
    parser.add_argument("--compare-against", type=Path, default=None)
    parser.add_argument("--out-receipt", type=Path, default=None)
    args = parser.parse_args()

    res = run_microbenchmark(args)
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
