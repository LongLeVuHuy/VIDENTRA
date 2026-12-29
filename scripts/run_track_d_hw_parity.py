"""Track D — RTX 3060 6 GiB Real-Workload Hardware & FP16 Parity Benchmark.

Runs the pre-registered single-variable ladder (D0 -> D1 -> D2 -> D3, plus D4 geometry arm)
in ONE orchestrator invocation, spawning one clean worker subprocess per arm so PyTorch
`interop_threads`, OpenMP/MKL env vars, and the CUDA allocator are strictly isolated per arm.

Strict safety & zero-leakage guarantees:
- Validates `tvr_train_sub.jsonl` via `validate_tvr_run_contract(mode="train_only", ...)`
  BEFORE reading any annotation text or labels. Never touches `tvr_val` or `tvr_dev`.
- Verifies `nvidia-smi` has 0 active CUDA compute processes before starting the suite
  and 0 MiB used / 0 processes upon exit.
- Uses P1-5-fixed `VIDENTRAVCMRStage2V4`, `TVRFeatureBank`, `LengthBucketBatchSampler`,
  `collate_vcmr_v4_batch`, `compute_vcmr_losses_v4`, `compute_accum_window_len`,
  `step_optimizer_and_scheduler`, `WindowsPinnedPrefetcher`, and `PhaseTimer`.
- Never modifies historical `work/experiments/hw_opt_20261215/` or
  `benchmark/hardware_optimization_results.md`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import perf_counter, sleep
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_OUT_DIR = REPO_ROOT / "work/experiments/wave2_hw_parity_20261221"
DEFAULT_TRAIN_NEGS = (
    REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_train_sub_vr_v3_bm25_negs.json"
)
DEFAULT_SEED = 20261215
DEFAULT_WARMUP_STEPS = 20
DEFAULT_MEASURE_STEPS = 150
DEFAULT_TRIALS = 3
MAX_TRIAL_SEC_FOR_3_TRIALS = 90.0
COOLDOWN_TARGET_C = 58.0
COOLDOWN_MAX_WAIT_SEC = 45.0

PARITY_LIMITS = {
    "abs_step_50_loss_max": 1e-3,
    "abs_mean_loss_20_170_max": 1e-3,
    "rel_grad_norm_step51_max": 1e-2,
    "nan_inf_max": 0,
    "peak_vram_mib_max": 3800.0,
    "temp_max_c_max": 80.0,
}


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    description: str
    batch_size: int
    long_batch_size: int
    grad_accum: int
    n_neg: int
    use_prefetcher: bool
    prefetch_depth: int
    use_copy_stream: bool
    cpu_threads: int | None
    interop_threads: int | None
    fused_adamw: bool
    allow_tf32: bool
    is_geometry_arm: bool = False


ARM_SPECS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="D0",
        description="Baseline FP16 (bs=12/6, ga=3, no prefetcher, non-fused AdamW, default threads, TF32 off)",
        batch_size=12,
        long_batch_size=6,
        grad_accum=3,
        n_neg=8,
        use_prefetcher=False,
        prefetch_depth=1,
        use_copy_stream=False,
        cpu_threads=None,
        interop_threads=None,
        fused_adamw=False,
        allow_tf32=False,
    ),
    ArmSpec(
        arm_id="D1",
        description="D0 + WindowsPinnedPrefetcher (depth=1) + async H2D copy stream (non_blocking=True)",
        batch_size=12,
        long_batch_size=6,
        grad_accum=3,
        n_neg=8,
        use_prefetcher=True,
        prefetch_depth=1,
        use_copy_stream=True,
        cpu_threads=None,
        interop_threads=None,
        fused_adamw=False,
        allow_tf32=False,
    ),
    ArmSpec(
        arm_id="D2",
        description="D1 + eco CPU thread cap (cpu_threads=2, interop=1, OMP/MKL/OPENBLAS/NUMEXPR=2)",
        batch_size=12,
        long_batch_size=6,
        grad_accum=3,
        n_neg=8,
        use_prefetcher=True,
        prefetch_depth=1,
        use_copy_stream=True,
        cpu_threads=2,
        interop_threads=1,
        fused_adamw=False,
        allow_tf32=False,
    ),
    ArmSpec(
        arm_id="D3",
        description="D2 + AdamW(fused=True) + Ampere TF32 (full eco FP16 profile)",
        batch_size=12,
        long_batch_size=6,
        grad_accum=3,
        n_neg=8,
        use_prefetcher=True,
        prefetch_depth=1,
        use_copy_stream=True,
        cpu_threads=2,
        interop_threads=1,
        fused_adamw=True,
        allow_tf32=True,
    ),
    ArmSpec(
        arm_id="D4",
        description="D3 + geometry bs=16, long_bs=8, grad_accum=2 (VRAM headroom & stability check)",
        batch_size=16,
        long_batch_size=8,
        grad_accum=2,
        n_neg=8,
        use_prefetcher=True,
        prefetch_depth=1,
        use_copy_stream=True,
        cpu_threads=2,
        interop_threads=1,
        fused_adamw=True,
        allow_tf32=True,
        is_geometry_arm=True,
    ),
)
ARM_BY_ID: dict[str, ArmSpec] = {spec.arm_id: spec for spec in ARM_SPECS}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _query_gpu_snapshot() -> dict[str, Any]:
    gpu_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5.0,
    ).strip()
    parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
    apps_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5.0,
    ).strip()
    apps: list[dict[str, Any]] = []
    for line in apps_out.splitlines():
        line = line.strip()
        if not line:
            continue
        ap = [x.strip() for x in line.split(",")]
        mem_raw = ap[2] if len(ap) > 2 else ""
        mem_val = float(mem_raw) if mem_raw not in ("[N/A]", "N/A", "") else None
        apps.append({"pid": int(ap[0]), "process_name": ap[1], "used_memory_mib": mem_val})
    return {
        "name": parts[0],
        "memory_used_mib": float(parts[1]),
        "memory_total_mib": float(parts[2]),
        "temp_c": float(parts[3]),
        "power_w": float(parts[4]) if parts[4] not in ("[N/A]", "N/A", "") else 0.0,
        "gpu_util_pct": float(parts[5]),
        "active_compute_apps": apps,
    }


def _wait_for_cooldown(
    target_c: float = COOLDOWN_TARGET_C,
    max_wait_sec: float = COOLDOWN_MAX_WAIT_SEC,
) -> dict[str, Any]:
    t0 = perf_counter()
    snap = _query_gpu_snapshot()
    initial_c = float(snap["temp_c"])
    while snap["temp_c"] > target_c and (perf_counter() - t0) < max_wait_sec:
        sleep(2.0)
        snap = _query_gpu_snapshot()
    waited = round(perf_counter() - t0, 2)
    reason = "already_cool" if initial_c <= target_c else ("reached_target" if snap["temp_c"] <= target_c else "max_wait_reached")
    return {
        "initial_temp_c": initial_c,
        "start_temp_c": float(snap["temp_c"]),
        "target_temp_c": float(target_c),
        "waited_sec": waited,
        "reason": reason,
    }


def _run_git_info() -> dict[str, Any]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=10.0).strip()
    diff_bytes = subprocess.check_output(["git", "diff"], cwd=str(REPO_ROOT), timeout=15.0)
    diff_sha = hashlib.sha256(diff_bytes).hexdigest()
    status_short = subprocess.check_output(["git", "status", "--short"], cwd=str(REPO_ROOT), text=True, timeout=10.0)
    return {
        "git_sha": sha,
        "git_diff_sha256": diff_sha,
        "git_diff_bytes": len(diff_bytes),
        "git_status_dirty": bool(status_short.strip()),
    }


def _step_opt_with_grad_norm(
    *,
    model: Any,
    opt: Any,
    sched: Any,
    scaler: Any,
    step_optimizer_fn: Any,
    max_norm: float = 1.0,
) -> tuple[bool, bool, Any]:
    """Call P1-5 `step_optimizer_and_scheduler` directly while capturing clipped grad norm."""
    import torch

    orig_clip = torch.nn.utils.clip_grad_norm_
    captured: list[Any] = []

    def _wrapped_clip(*args: Any, **kwargs: Any) -> Any:
        gn = orig_clip(*args, **kwargs)
        captured.append(gn.detach())
        return gn

    torch.nn.utils.clip_grad_norm_ = _wrapped_clip
    try:
        did_step, overflowed = step_optimizer_fn(
            model=model,
            opt=opt,
            sched=sched,
            scaler=scaler,
            max_norm=max_norm,
        )
    finally:
        torch.nn.utils.clip_grad_norm_ = orig_clip
    return did_step, overflowed, (captured[0] if captured else None)


def _run_worker(args: argparse.Namespace) -> None:
    """Execute one or more arms sharing the same (cpu_threads, interop_threads) inside one clean subprocess."""
    arm_ids = [a.strip() for a in str(args.worker_arms).split(",") if a.strip()]
    specs = [ARM_BY_ID[aid] for aid in arm_ids]
    first_spec = specs[0]

    import torch
    from torch.utils.data import DataLoader

    from scripts.train_tvr_vcmr_v3 import TVRVCMRTrainDatasetV3
    from scripts.train_tvr_vcmr_v4 import (
        collate_vcmr_v4_batch,
        compute_accum_window_len,
        step_optimizer_and_scheduler,
    )
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract
    from videntra.benchmarks.tvr.dataset import (
        DEFAULT_TVR_DEV_DIR,
        LengthBucketBatchSampler,
        TVRFeatureBank,
    )
    from videntra.benchmarks.tvr.model_vcmr_v4 import (
        VIDENTRAVCMRStage2V4,
        compute_vcmr_losses_v4,
    )
    from videntra.runtime.hardware_profiles import resolve_runtime_profile
    from videntra.runtime.prefetcher import WindowsPinnedPrefetcher
    from videntra.runtime.telemetry_profiler import (
        HardwareTelemetrySampler,
        PhaseTimer,
        ThermalAndReliabilityGuard,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Track D RTX 3060 benchmark.")

    initial_cpu_threads = int(torch.get_num_threads())
    initial_interop_threads = int(torch.get_num_interop_threads())
    interop_applied: bool | None = None
    if first_spec.cpu_threads is not None:
        torch.set_num_threads(int(first_spec.cpu_threads))
    if first_spec.interop_threads is not None:
        try:
            torch.set_num_interop_threads(int(first_spec.interop_threads))
            interop_applied = True
        except RuntimeError:
            interop_applied = False

    env_applied = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }

    # ZERO-LEAKAGE CONTRACT VALIDATION BEFORE READING ANY JSONL LABELS.
    train_path = (args.dev_dir or DEFAULT_TVR_DEV_DIR) / "tvr_train_sub.jsonl"
    contract = validate_tvr_run_contract(mode="train_only", train_jsonl=train_path)
    if contract.train_split != "tvr_train_sub":
        raise RuntimeError(f"Expected tvr_train_sub split, got {contract.train_split!r}")

    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_hard_negs = json.loads(args.train_negs_path.read_text(encoding="utf-8"))
    train_vids = sorted({str(r["vid_name"]) for r in train_rows})
    train_dids = [int(r["desc_id"]) for r in train_rows]

    bank = TVRFeatureBank(video_names=train_vids, desc_ids=train_dids)
    train_ds = TVRVCMRTrainDatasetV3(
        train_rows,
        train_vids,
        train_hard_negs,
        bank,
        n_neg=first_spec.n_neg,
        seed=args.seed,
    )

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    guard_profile = resolve_runtime_profile(
        "eco",
        overrides={
            "vram_cap_mib": 3800,
            "temp_soft_c": 78.0,
            "temp_hard_c": 84.0,
            "temp_resume_c": 74.0,
        },
    )

    total_steps = int(args.warmup_steps) + int(args.measure_steps)
    planned_trials = int(args.trials)
    worker_results: dict[str, Any] = {}

    try:
        for spec in specs:
            if (spec.cpu_threads, spec.interop_threads) != (first_spec.cpu_threads, first_spec.interop_threads):
                raise RuntimeError(f"Worker thread profile mismatch for arm {spec.arm_id}")
            torch.backends.cuda.matmul.allow_tf32 = bool(spec.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(spec.allow_tf32)
            torch.set_float32_matmul_precision("high" if spec.allow_tf32 else "highest")
            print(f"\n--- [{spec.arm_id}] {spec.description} ---", flush=True)

            trial_results: list[dict[str, Any]] = []
            trial_count_reason = f"completed_planned_{planned_trials}"
            arm_wall_t0 = perf_counter()

            for trial_i in range(planned_trials):
                if trial_i >= 2 and trial_results and trial_results[0]["total_trial_wall_sec"] > MAX_TRIAL_SEC_FOR_3_TRIALS:
                    trial_count_reason = (
                        f"capped_at_2_trials_because_trial0_sec={trial_results[0]['total_trial_wall_sec']:.2f}>"
                        f"{MAX_TRIAL_SEC_FOR_3_TRIALS:.1f}"
                    )
                    break

                cooldown_info = _wait_for_cooldown(target_c=args.cooldown_target_c, max_wait_sec=args.cooldown_max_wait_sec)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                torch.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
                np.random.seed(args.seed)
                random.seed(args.seed)

                train_ds.set_epoch(1)
                sampler = LengthBucketBatchSampler(
                    train_rows,
                    bank,
                    batch_size=spec.batch_size,
                    long_batch_size=spec.long_batch_size,
                    max_v_len=100,
                    jitter=8.0,
                    seed=args.seed,
                )
                sampler.set_epoch(1)
                total_batches = sampler.total_batches
                collate_fn = partial(collate_vcmr_v4_batch, max_q_len=30, max_v_len=100)
                loader = DataLoader(
                    train_ds,
                    batch_sampler=sampler,
                    num_workers=0,
                    collate_fn=collate_fn,
                    pin_memory=False,
                )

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

                opt_kwargs: dict[str, Any] = {"fused": True} if spec.fused_adamw else {}
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01, **opt_kwargs)
                steps_per_ep = max(1, math.ceil(len(loader) / max(1, spec.grad_accum)))
                total_sched_steps = max(1, 10 * steps_per_ep)
                warmup_sched = min(steps_per_ep, max(1, total_sched_steps // 12))
                sched = torch.optim.lr_scheduler.LambdaLR(
                    opt,
                    lambda s: float(s + 1) / float(max(1, warmup_sched))
                    if s < warmup_sched
                    else max(
                        0.05,
                        0.5
                        * (
                            1.0
                            + math.cos(
                                math.pi
                                * float(s - warmup_sched)
                                / float(max(1, total_sched_steps - warmup_sched))
                            )
                        ),
                    ),
                )
                scaler = torch.amp.GradScaler("cuda", enabled=True)
                timer = PhaseTimer(use_cuda=True, warmup_steps=args.warmup_steps)
                guard = ThermalAndReliabilityGuard(guard_profile)

                batch_iter: Any = (
                    WindowsPinnedPrefetcher(
                        loader,
                        device=device,
                        prefetch_depth=spec.prefetch_depth,
                        use_copy_stream=spec.use_copy_stream,
                    )
                    if spec.use_prefetcher
                    else loader
                )

                model.train()
                opt.zero_grad(set_to_none=True)
                loss_tensors: list[torch.Tensor] = []
                grad_norms_by_step: dict[int, torch.Tensor] = {}
                skipped_overflow_steps = 0
                measured_done = 0
                measured_samples = 0
                t_trial_wall_0 = perf_counter()
                t_measure_0 = 0.0
                start_snap = _query_gpu_snapshot()
                capture_steps = {49, 50, 51}

                with HardwareTelemetrySampler(interval_sec=0.25) as hw_sampler:
                    it = iter(batch_iter)
                    try:
                        for step in range(total_steps):
                            if step == args.warmup_steps:
                                torch.cuda.synchronize()
                                t_measure_0 = perf_counter()

                            with timer.phase("data_wait", step=step):
                                batch = next(it)

                            if step >= args.warmup_steps:
                                measured_samples += int(batch["q_feat"].shape[0])

                            with timer.phase("h2d", step=step):
                                if spec.use_prefetcher:
                                    lengths_cpu = batch.get("lengths_cpu")
                                    batch_dev = batch
                                else:
                                    lengths_cpu = batch.get("lengths_cpu")
                                    batch_dev = {
                                        k: v.to(device, non_blocking=False)
                                        for k, v in batch.items()
                                        if k != "lengths_cpu"
                                    }

                            with timer.phase("fwd_loss", step=step):
                                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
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
                                        sync_scalars=False,
                                    )

                            win_len = compute_accum_window_len(step, total_batches, spec.grad_accum)
                            is_window_end = ((step + 1) % spec.grad_accum == 0) or (step + 1 == total_batches)
                            with timer.phase("bwd", step=step):
                                scaler.scale(loss / float(win_len)).backward()

                            with timer.phase("opt", step=step):
                                if is_window_end:
                                    if step in capture_steps:
                                        _, overflowed, gn_t = _step_opt_with_grad_norm(
                                            model=model,
                                            opt=opt,
                                            sched=sched,
                                            scaler=scaler,
                                            step_optimizer_fn=step_optimizer_and_scheduler,
                                            max_norm=1.0,
                                        )
                                        if gn_t is not None:
                                            grad_norms_by_step[step] = gn_t
                                    else:
                                        _, overflowed = step_optimizer_and_scheduler(
                                            model=model,
                                            opt=opt,
                                            sched=sched,
                                            scaler=scaler,
                                            max_norm=1.0,
                                        )
                                    if overflowed:
                                        skipped_overflow_steps += 1

                            loss_tensors.append(loss.detach())
                            if step >= args.warmup_steps:
                                measured_done += 1

                            if (step + 1) % 25 == 0 or (step + 1) == total_steps:
                                cur_loss = float(loss_tensors[-1].item())
                                act = guard.check_step(step=step, loss_value=cur_loss)
                                if act.status in ("abort_nan", "stop_thermal", "stop_stall"):
                                    break

                        torch.cuda.synchronize()
                        elapsed = perf_counter() - t_measure_0
                    finally:
                        if spec.use_prefetcher and hasattr(batch_iter, "close"):
                            batch_iter.close()

                total_trial_wall_sec = perf_counter() - t_trial_wall_0
                end_snap = _query_gpu_snapshot()
                hw_sum = hw_sampler.summary(measured_steps=max(1, measured_done), elapsed_sec=elapsed)

                losses_np = np.asarray([float(t.item()) for t in loss_tensors], dtype=np.float64)
                gn_vals = {s: float(t.item()) for s, t in grad_norms_by_step.items()}
                nan_inf_losses = int(np.sum(~np.isfinite(losses_np)))
                nan_inf_gn = int(sum(1 for v in gn_vals.values() if not math.isfinite(v)))
                nan_inf_count = nan_inf_losses + nan_inf_gn

                win_st = int(args.warmup_steps)
                win_ed = int(args.warmup_steps) + int(args.measure_steps)
                mean_loss_win = float(np.mean(losses_np[win_st:win_ed])) if losses_np.size >= win_ed else float("nan")
                step_50_loss = float(losses_np[49]) if losses_np.size >= 50 else float("nan")
                mean_loss_50 = float(np.mean(losses_np[:50])) if losses_np.size >= 50 else float("nan")
                final_loss = float(losses_np[-1]) if losses_np.size else float("nan")
                grad_norm_step51 = gn_vals.get(50)

                samples_per_sec = float(measured_samples) / max(1e-9, elapsed)
                avg_power_w = float(hw_sum["gpu_power_avg_w"])
                energy_j_per_sample = (avg_power_w * elapsed) / max(1, measured_samples)
                peak_temp_c = max(
                    float(hw_sum["gpu_temp_max_c"]),
                    float(start_snap["temp_c"]),
                    float(end_snap["temp_c"]),
                )
                torch_alloc_mib = round(torch.cuda.max_memory_allocated() / (2**20), 2)
                torch_resv_mib = round(torch.cuda.max_memory_reserved() / (2**20), 2)
                phase_sum = timer.summary()

                trial_rec = {
                    "trial": trial_i,
                    "cooldown": cooldown_info,
                    "start_temp_c": round(float(start_snap["temp_c"]), 2),
                    "end_temp_c": round(float(end_snap["temp_c"]), 2),
                    "peak_temp_c": round(peak_temp_c, 2),
                    "avg_temp_c": hw_sum["gpu_temp_avg_c"],
                    "total_trial_wall_sec": round(total_trial_wall_sec, 4),
                    "elapsed_sec": hw_sum["elapsed_sec"],
                    "measured_steps": measured_done,
                    "measured_samples": measured_samples,
                    "sec_per_step": hw_sum["sec_per_step"],
                    "steps_per_sec": hw_sum["steps_per_sec"],
                    "samples_per_sec": round(samples_per_sec, 4),
                    "gpu_util_avg_pct": hw_sum["gpu_util_avg_pct"],
                    "gpu_util_p95_pct": hw_sum["gpu_util_p95_pct"],
                    "gpu_power_avg_w": avg_power_w,
                    "energy_joules_per_step": hw_sum["energy_joules_per_step"],
                    "energy_joules_per_sample": round(energy_j_per_sample, 4),
                    "torch_max_vram_allocated_mib": torch_alloc_mib,
                    "torch_max_vram_reserved_mib": torch_resv_mib,
                    "nvidia_smi_vram_peak_mib": hw_sum["vram_peak_mib"],
                    "proc_cpu_avg_pct": hw_sum["proc_cpu_avg_pct"],
                    "sys_cpu_avg_pct": hw_sum["sys_cpu_avg_pct"],
                    "sys_ram_peak_gib": hw_sum["sys_ram_peak_gib"],
                    "proc_rss_peak_gib": hw_sum["proc_rss_peak_gib"],
                    "step_50_loss": round(step_50_loss, 6) if math.isfinite(step_50_loss) else None,
                    "mean_loss_20_170": round(mean_loss_win, 6) if math.isfinite(mean_loss_win) else None,
                    "mean_loss_50": round(mean_loss_50, 6) if math.isfinite(mean_loss_50) else None,
                    "final_loss": round(final_loss, 6) if math.isfinite(final_loss) else None,
                    "grad_norm_step51": round(grad_norm_step51, 6) if (grad_norm_step51 is not None and math.isfinite(grad_norm_step51)) else None,
                    "grad_norms_by_0idx_step": {str(k): round(v, 6) for k, v in sorted(gn_vals.items())},
                    "skipped_overflow_steps": int(skipped_overflow_steps),
                    "nan_inf_count": int(nan_inf_count),
                    "nan_inf_losses": int(nan_inf_losses),
                    "nan_inf_grad_norms": int(nan_inf_gn),
                    "phases": phase_sum,
                    "guard": guard.summary(),
                }
                trial_results.append(trial_rec)
                print(
                    f"[{spec.arm_id} t{trial_i}] sec/step={trial_rec['sec_per_step']:.4f} "
                    f"samples/s={trial_rec['samples_per_sec']:.2f} "
                    f"vram_alloc={torch_alloc_mib:.0f}M resv={torch_resv_mib:.0f}M smi={hw_sum['vram_peak_mib']:.0f}M "
                    f"temp={trial_rec['start_temp_c']:.0f}->{peak_temp_c:.0f}C "
                    f"loss[20:170]={trial_rec['mean_loss_20_170']} step50={trial_rec['step_50_loss']} "
                    f"gn51={trial_rec['grad_norm_step51']} ovf={skipped_overflow_steps} nan={nan_inf_count}",
                    flush=True,
                )

                del batch_iter, loader, sampler, model, opt, sched, scaler, timer, guard
                del loss_tensors, grad_norms_by_step
                gc.collect()
                torch.cuda.empty_cache()

            torch.cuda.synchronize()
            post_snap = _query_gpu_snapshot()
            worker_results[spec.arm_id] = {
                "arm": asdict(spec),
                "runtime_applied": {
                    "initial_cpu_threads": initial_cpu_threads,
                    "initial_interop_threads": initial_interop_threads,
                    "applied_cpu_threads": int(torch.get_num_threads()),
                    "applied_interop_threads": int(torch.get_num_interop_threads()),
                    "interop_applied": interop_applied,
                    "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                    "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                    "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
                    "fused_adamw": bool(spec.fused_adamw),
                    "env_vars": env_applied,
                },
                "contract": asdict(contract),
                "planned_trials": planned_trials,
                "executed_trials": len(trial_results),
                "trial_count_reason": trial_count_reason,
                "arm_wall_sec": round(perf_counter() - arm_wall_t0, 2),
                "post_arm_gpu_snapshot": post_snap,
                "trials": trial_results,
            }
    finally:
        del train_ds, bank, train_rows, train_hard_negs
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(worker_results, indent=2) + "\n", encoding="utf-8")


def _aggregate_arm(arm_payload: dict[str, Any]) -> dict[str, Any]:
    trials = arm_payload["trials"]

    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else float("nan")

    def _std(vals: list[float]) -> float:
        return float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0

    sec_steps = [float(t["sec_per_step"]) for t in trials]
    samp_secs = [float(t["samples_per_sec"]) for t in trials]
    powers = [float(t["gpu_power_avg_w"]) for t in trials]
    j_steps = [float(t["energy_joules_per_step"]) for t in trials]
    j_samps = [float(t["energy_joules_per_sample"]) for t in trials]
    gpu_utils = [float(t["gpu_util_avg_pct"]) for t in trials]
    sys_cpus = [float(t["sys_cpu_avg_pct"]) for t in trials]
    proc_cpus = [float(t["proc_cpu_avg_pct"]) for t in trials]

    phase_means: dict[str, float] = {}
    phase_names = ("data_wait", "h2d", "fwd_loss", "bwd", "opt")
    for pn in phase_names:
        vals = [
            float(t["phases"]["phases"][pn]["mean_ms"])
            for t in trials
            if pn in t["phases"]["phases"]
        ]
        phase_means[pn] = round(_mean(vals), 4) if vals else 0.0

    s50_vals = [float(t["step_50_loss"]) for t in trials if t["step_50_loss"] is not None]
    mwin_vals = [float(t["mean_loss_20_170"]) for t in trials if t["mean_loss_20_170"] is not None]
    m50_vals = [float(t["mean_loss_50"]) for t in trials if t["mean_loss_50"] is not None]
    fin_vals = [float(t["final_loss"]) for t in trials if t["final_loss"] is not None]
    gn51_vals = [float(t["grad_norm_step51"]) for t in trials if t["grad_norm_step51"] is not None]

    return {
        "arm_id": arm_payload["arm"]["arm_id"],
        "executed_trials": arm_payload["executed_trials"],
        "trial_count_reason": arm_payload["trial_count_reason"],
        "sec_per_step_mean": round(_mean(sec_steps), 6),
        "sec_per_step_std": round(_std(sec_steps), 6),
        "steps_per_sec_mean": round(1.0 / max(1e-9, _mean(sec_steps)), 4),
        "samples_per_sec_mean": round(_mean(samp_secs), 4),
        "samples_per_sec_std": round(_std(samp_secs), 4),
        "phases_mean_ms": phase_means,
        "torch_max_vram_allocated_mib": round(max(float(t["torch_max_vram_allocated_mib"]) for t in trials), 2),
        "torch_max_vram_reserved_mib": round(max(float(t["torch_max_vram_reserved_mib"]) for t in trials), 2),
        "nvidia_smi_vram_peak_mib": round(max(float(t["nvidia_smi_vram_peak_mib"]) for t in trials), 2),
        "start_temp_min_c": round(min(float(t["start_temp_c"]) for t in trials), 2),
        "start_temp_max_c": round(max(float(t["start_temp_c"]) for t in trials), 2),
        "avg_temp_mean_c": round(_mean([float(t["avg_temp_c"]) for t in trials]), 2),
        "peak_temp_max_c": round(max(float(t["peak_temp_c"]) for t in trials), 2),
        "gpu_util_avg_pct": round(_mean(gpu_utils), 2),
        "gpu_power_avg_w": round(_mean(powers), 2),
        "energy_joules_per_step_mean": round(_mean(j_steps), 4),
        "energy_joules_per_sample_mean": round(_mean(j_samps), 4),
        "sys_cpu_avg_pct": round(_mean(sys_cpus), 2),
        "proc_cpu_avg_pct": round(_mean(proc_cpus), 2),
        "sys_ram_peak_gib": round(max(float(t["sys_ram_peak_gib"]) for t in trials), 3),
        "proc_rss_peak_gib": round(max(float(t["proc_rss_peak_gib"]) for t in trials), 3),
        "step_50_loss_mean": round(_mean(s50_vals), 6) if s50_vals else None,
        "step_50_loss_max_trial_spread": round(max(s50_vals) - min(s50_vals), 6) if s50_vals else None,
        "mean_loss_20_170_mean": round(_mean(mwin_vals), 6) if mwin_vals else None,
        "mean_loss_20_170_max_trial_spread": round(max(mwin_vals) - min(mwin_vals), 6) if mwin_vals else None,
        "mean_loss_50_mean": round(_mean(m50_vals), 6) if m50_vals else None,
        "final_loss_mean": round(_mean(fin_vals), 6) if fin_vals else None,
        "grad_norm_step51_mean": round(_mean(gn51_vals), 6) if gn51_vals else None,
        "skipped_overflow_steps_total": int(sum(int(t["skipped_overflow_steps"]) for t in trials)),
        "skipped_overflow_steps_per_trial": [int(t["skipped_overflow_steps"]) for t in trials],
        "nan_inf_count_total": int(sum(int(t["nan_inf_count"]) for t in trials)),
    }


def _evaluate_parity_gate(d0_agg: dict[str, Any], arm_agg: dict[str, Any], spec: ArmSpec) -> dict[str, Any]:
    peak_vram = max(
        float(arm_agg["nvidia_smi_vram_peak_mib"]),
        float(arm_agg["torch_max_vram_reserved_mib"]),
    )
    vram_ok = peak_vram <= PARITY_LIMITS["peak_vram_mib_max"]
    temp_ok = float(arm_agg["peak_temp_max_c"]) <= PARITY_LIMITS["temp_max_c_max"]
    nan_ok = int(arm_agg["nan_inf_count_total"]) == PARITY_LIMITS["nan_inf_max"]

    speedup_step = float(d0_agg["sec_per_step_mean"]) / max(1e-9, float(arm_agg["sec_per_step_mean"]))
    speedup_samp = float(arm_agg["samples_per_sec_mean"]) / max(1e-9, float(d0_agg["samples_per_sec_mean"]))
    d_energy_step_pct = (
        (float(arm_agg["energy_joules_per_step_mean"]) - float(d0_agg["energy_joules_per_step_mean"]))
        / max(1e-9, float(d0_agg["energy_joules_per_step_mean"]))
        * 100.0
    )
    d_energy_samp_pct = (
        (float(arm_agg["energy_joules_per_sample_mean"]) - float(d0_agg["energy_joules_per_sample_mean"]))
        / max(1e-9, float(d0_agg["energy_joules_per_sample_mean"]))
        * 100.0
    )

    delta_s50 = (
        abs(float(arm_agg["step_50_loss_mean"]) - float(d0_agg["step_50_loss_mean"]))
        if (arm_agg["step_50_loss_mean"] is not None and d0_agg["step_50_loss_mean"] is not None)
        else None
    )
    delta_mwin = (
        abs(float(arm_agg["mean_loss_20_170_mean"]) - float(d0_agg["mean_loss_20_170_mean"]))
        if (arm_agg["mean_loss_20_170_mean"] is not None and d0_agg["mean_loss_20_170_mean"] is not None)
        else None
    )
    rel_gn51 = (
        abs(float(arm_agg["grad_norm_step51_mean"]) - float(d0_agg["grad_norm_step51_mean"]))
        / max(1e-12, abs(float(d0_agg["grad_norm_step51_mean"])))
        if (arm_agg["grad_norm_step51_mean"] is not None and d0_agg["grad_norm_step51_mean"] is not None)
        else None
    )

    if spec.arm_id == "D0":
        verdict = "BASELINE" if (nan_ok and vram_ok and temp_ok) else "FAIL_BASELINE_SAFETY"
        s50_ok = mwin_ok = gn_ok = True
    elif spec.is_geometry_arm:
        s50_ok = None
        mwin_ok = None
        gn_ok = None
        verdict = "PASS_GEOMETRY" if (nan_ok and vram_ok and temp_ok) else "FAIL_SAFETY"
    else:
        s50_ok = (delta_s50 is not None) and (delta_s50 <= PARITY_LIMITS["abs_step_50_loss_max"])
        mwin_ok = (delta_mwin is not None) and (delta_mwin <= PARITY_LIMITS["abs_mean_loss_20_170_max"])
        gn_ok = (rel_gn51 is not None) and (rel_gn51 <= PARITY_LIMITS["rel_grad_norm_step51_max"])
        verdict = "PASS" if (s50_ok and mwin_ok and gn_ok and nan_ok and vram_ok and temp_ok) else "FAIL"

    return {
        "speedup_step_vs_d0": round(speedup_step, 4),
        "speedup_samples_vs_d0": round(speedup_samp, 4),
        "delta_energy_per_step_pct": round(d_energy_step_pct, 2),
        "delta_energy_per_sample_pct": round(d_energy_samp_pct, 2),
        "abs_delta_step_50_loss": round(delta_s50, 6) if delta_s50 is not None else None,
        "abs_delta_mean_loss_20_170": round(delta_mwin, 6) if delta_mwin is not None else None,
        "rel_delta_grad_norm_step51": round(rel_gn51, 6) if rel_gn51 is not None else None,
        "step_50_loss_ok": s50_ok,
        "mean_loss_20_170_ok": mwin_ok,
        "grad_norm_step51_ok": gn_ok,
        "nan_inf_ok": nan_ok,
        "peak_vram_check_mib": round(peak_vram, 2),
        "vram_ok": vram_ok,
        "temp_ok": temp_ok,
        "verdict": verdict,
    }


def _render_report(results: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = results["metadata"]
    lines.append("# Track D — RTX 3060 6 GiB Real-Workload Hardware & FP16 Parity Report")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`")
    lines.append(f"- **GPU:** `{meta['initial_gpu_snapshot']['name']}` (`{meta['initial_gpu_snapshot']['memory_total_mib']:.0f} MiB` VRAM)")
    lines.append(f"- **Git SHA:** `{meta['git']['git_sha']}` (diff SHA-256: `{meta['git']['git_diff_sha256'][:16]}...`)")
    lines.append(f"- **Workload:** `VIDENTRAVCMRStage2V4` + `TVRFeatureBank` on `tvr_train_sub.jsonl` (`train_only` contract `{meta['train_jsonl_sha256'][:16]}...`)")
    lines.append(f"- **Protocol:** `seed={meta['seed']}`, `warmup={meta['warmup_steps']}`, `measured={meta['measure_steps']}` (strictly aligned `[20:170]` loss window), cooldown target `<= {meta['cooldown_target_c']:.0f}°C` (max `{meta['cooldown_max_wait_sec']:.0f}s` wait), isolated subprocess per thread profile (`D0/D1` default vs `D2/D3/D4` eco `cpu_threads=2, interop=1`).")
    lines.append(f"- **GPU Exit Check:** `{meta['final_gpu_snapshot']['memory_used_mib']:.0f} / {meta['final_gpu_snapshot']['memory_total_mib']:.0f} MiB`, active compute apps = `{len(meta['final_gpu_snapshot']['active_compute_apps'])}`")
    lines.append("")
    lines.append("> **Lưu ý phạm vi:** Báo cáo chỉ phản ánh tốc độ đo thực tế trên 150 micro-batch (`[20:170]`). Không ngoại suy thời lượng full epoch từ 150-step smoke.")
    lines.append("")
    lines.append("## 1. Throughput, VRAM, Thermal & Energy (D0–D4)")
    lines.append("")
    lines.append("| Phương pháp | Trials | `sec/step` (mean ± std) | `samples/s` | Speedup (step / samp) | `VRAM` alloc / resv / smi (MiB) | Temp start→peak (°C) | Power (W) | `J/step` (Δ%) | `J/samp` (Δ%) | `sys_cpu` (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm_id in [s.arm_id for s in ARM_SPECS]:
        if arm_id not in results["summary_by_arm"]:
            continue
        agg = results["summary_by_arm"][arm_id]
        par = results["parity_vs_d0"][arm_id]
        lines.append(
            f"| **{arm_id}**: {results['arms'][arm_id]['arm']['description']} "
            f"| `{agg['executed_trials']}` "
            f"| `{agg['sec_per_step_mean']:.4f} ± {agg['sec_per_step_std']:.4f}` "
            f"| `{agg['samples_per_sec_mean']:.2f}` "
            f"| `{par['speedup_step_vs_d0']:.3f}× / {par['speedup_samples_vs_d0']:.3f}×` "
            f"| `{agg['torch_max_vram_allocated_mib']:.0f} / {agg['torch_max_vram_reserved_mib']:.0f} / {agg['nvidia_smi_vram_peak_mib']:.0f}` "
            f"| `{agg['start_temp_min_c']:.0f}–{agg['start_temp_max_c']:.0f} → {agg['peak_temp_max_c']:.0f}` "
            f"| `{agg['gpu_power_avg_w']:.2f}` "
            f"| `{agg['energy_joules_per_step_mean']:.2f} ({par['delta_energy_per_step_pct']:+.2f}%)` "
            f"| `{agg['energy_joules_per_sample_mean']:.3f} ({par['delta_energy_per_sample_pct']:+.2f}%)` "
            f"| `{agg['sys_cpu_avg_pct']:.1f}` |"
        )
    lines.append("")
    lines.append("## 2. Phân rã Thời gian Pha (`PhaseTimer`, mean ms/step)")
    lines.append("")
    lines.append("| Arm | `data_wait` (ms) | `h2d` (ms) | `fwd_loss` (ms) | `bwd` (ms) | `opt` (ms) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for arm_id in [s.arm_id for s in ARM_SPECS]:
        if arm_id not in results["summary_by_arm"]:
            continue
        pm = results["summary_by_arm"][arm_id]["phases_mean_ms"]
        lines.append(
            f"| **{arm_id}** | `{pm['data_wait']:.3f}` | `{pm['h2d']:.3f}` | `{pm['fwd_loss']:.3f}` | `{pm['bwd']:.3f}` | `{pm['opt']:.3f}` |"
        )
    lines.append("")
    lines.append("## 3. Parity Gate vs D0")
    lines.append("")
    lines.append(
        "Ngưỡng: `|Δ step_50_loss| <= 1e-3`, `|Δ mean_loss_[20:170]| <= 1e-3`, "
        "`rel Δ grad_norm_step51 <= 1e-2`, `NaN/Inf = 0`, `peak_vram <= 3800 MiB`, `temp_max <= 80°C`."
    )
    lines.append("")
    lines.append("| Arm | `step_50_loss` (`|Δ|`) | `mean_loss_[20:170]` (`|Δ|`) | `grad_norm_step51` (`rel Δ`) | `overflow` | `NaN/Inf` | Verdict |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm_id in [s.arm_id for s in ARM_SPECS]:
        if arm_id not in results["summary_by_arm"]:
            continue
        agg = results["summary_by_arm"][arm_id]
        par = results["parity_vs_d0"][arm_id]
        s50_s = f"`{agg['step_50_loss_mean']:.6f}` (`{par['abs_delta_step_50_loss']:.2e}`)" if par["abs_delta_step_50_loss"] is not None else f"`{agg['step_50_loss_mean']:.6f}` (N/A)"
        mw_s = f"`{agg['mean_loss_20_170_mean']:.6f}` (`{par['abs_delta_mean_loss_20_170']:.2e}`)" if par["abs_delta_mean_loss_20_170"] is not None else f"`{agg['mean_loss_20_170_mean']:.6f}` (N/A)"
        if agg["grad_norm_step51_mean"] is not None and par["rel_delta_grad_norm_step51"] is not None:
            gn_s = f"`{agg['grad_norm_step51_mean']:.6f}` (`{par['rel_delta_grad_norm_step51']:.2e}`)"
        else:
            gn_s = "`N/A (ga=2)`"
        lines.append(
            f"| **{arm_id}** | {s50_s} | {mw_s} | {gn_s} | `{agg['skipped_overflow_steps_total']}` | `{agg['nan_inf_count_total']}` | **{par['verdict']}** |"
        )
    lines.append("")
    lines.append("## 4. Ghi chú Runtime Isolation & Trial Count")
    lines.append("")
    for arm_id in [s.arm_id for s in ARM_SPECS]:
        if arm_id not in results["arms"]:
            continue
        ap = results["arms"][arm_id]
        ra = ap["runtime_applied"]
        lines.append(
            f"- **{arm_id}**: `trials={ap['executed_trials']}/{ap['planned_trials']}` (`{ap['trial_count_reason']}`), "
            f"`cpu_threads={ra['applied_cpu_threads']}` (init `{ra['initial_cpu_threads']}`), "
            f"`interop={ra['applied_interop_threads']}` (applied=`{ra['interop_applied']}`), "
            f"`tf32={ra['matmul_allow_tf32']}/{ra['cudnn_allow_tf32']}`, `fused_adamw={ra['fused_adamw']}`, "
            f"`post_arm_vram={ap['post_arm_gpu_snapshot']['memory_used_mib']:.0f} MiB`."
        )
    lines.append("")
    return "\n".join(lines)


def _run_orchestrator(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    initial_gpu = _query_gpu_snapshot()
    if initial_gpu["active_compute_apps"]:
        raise RuntimeError(f"Refusing to benchmark with active CUDA processes: {initial_gpu['active_compute_apps']}")

    train_path = (args.dev_dir or (REPO_ROOT / "work/external_benchmarks/tvr_dev")) / "tvr_train_sub.jsonl"
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract

    contract = validate_tvr_run_contract(mode="train_only", train_jsonl=train_path)
    if contract.train_split != "tvr_train_sub":
        raise RuntimeError(f"Expected tvr_train_sub, got {contract.train_split}")

    selected_arms = [ARM_BY_ID[a] for a in args.arms]
    arms_data: dict[str, dict[str, Any]] = {}

    # Group arms by (cpu_threads, interop_threads) to preserve exact thread/interop/env isolation
    # while loading the 9.2 GiB TVRFeatureBank only once per thread profile (saves ~6 min).
    groups: list[tuple[tuple[int | None, int | None], list[ArmSpec]]] = []
    group_map: dict[tuple[int | None, int | None], list[ArmSpec]] = {}
    for spec in selected_arms:
        key = (spec.cpu_threads, spec.interop_threads)
        if key not in group_map:
            group_map[key] = []
            groups.append((key, group_map[key]))
        group_map[key].append(spec)

    with tempfile.TemporaryDirectory(prefix="track_d_workers_") as tmp_dir_s:
        tmp_dir = Path(tmp_dir_s)
        for (cpu_t, interop_t), group_specs in groups:
            g_ids = [s.arm_id for s in group_specs]
            worker_out = tmp_dir / f"group_{'_'.join(g_ids)}.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{SRC_DIR}"
            if cpu_t is not None:
                t_str = str(cpu_t)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[k] = t_str
            else:
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env.pop(k, None)

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--worker-arms",
                ",".join(g_ids),
                "--worker-out",
                str(worker_out),
                "--seed",
                str(args.seed),
                "--warmup-steps",
                str(args.warmup_steps),
                "--measure-steps",
                str(args.measure_steps),
                "--trials",
                str(args.trials),
                "--cooldown-target-c",
                str(args.cooldown_target_c),
                "--cooldown-max-wait-sec",
                str(args.cooldown_max_wait_sec),
                "--train-negs-path",
                str(args.train_negs_path),
                "--device",
                str(args.device),
            ]
            if args.dev_dir is not None:
                cmd.extend(["--dev-dir", str(args.dev_dir)])

            print(
                f"\n=== Worker Group {g_ids} (cpu_threads={cpu_t or 'default'}, interop={interop_t or 'default'}) ===",
                flush=True,
            )
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Worker group {g_ids} failed with exit code {proc.returncode}")
            group_payload = json.loads(worker_out.read_text(encoding="utf-8"))
            for aid, ap in group_payload.items():
                arms_data[aid] = ap

    final_gpu = _query_gpu_snapshot()
    summary_by_arm = {aid: _aggregate_arm(payload) for aid, payload in arms_data.items()}
    d0_agg = summary_by_arm["D0"]
    parity_vs_d0 = {
        aid: _evaluate_parity_gate(d0_agg, summary_by_arm[aid], ARM_BY_ID[aid])
        for aid in summary_by_arm
    }

    git_info = _run_git_info()
    now_utc = datetime.now(timezone.utc).isoformat()
    results = {
        "metadata": {
            "timestamp_utc": now_utc,
            "seed": int(args.seed),
            "warmup_steps": int(args.warmup_steps),
            "measure_steps": int(args.measure_steps),
            "loss_window": [int(args.warmup_steps), int(args.warmup_steps) + int(args.measure_steps)],
            "planned_trials": int(args.trials),
            "cooldown_target_c": float(args.cooldown_target_c),
            "cooldown_max_wait_sec": float(args.cooldown_max_wait_sec),
            "max_trial_sec_for_3_trials": MAX_TRIAL_SEC_FOR_3_TRIALS,
            "parity_limits": PARITY_LIMITS,
            "train_split": contract.train_split,
            "train_jsonl_sha256": contract.train_sha256,
            "train_negs_path": str(args.train_negs_path),
            "train_negs_sha256": _sha256_file(args.train_negs_path),
            "git": git_info,
            "initial_gpu_snapshot": initial_gpu,
            "final_gpu_snapshot": final_gpu,
            "python_executable": sys.executable,
            "python_version": sys.version,
        },
        "summary_by_arm": summary_by_arm,
        "parity_vs_d0": parity_vs_d0,
        "arms": arms_data,
    }

    results_path = out_dir / "track_d_results.json"
    report_path = out_dir / "track_d_report.md"
    receipt_path = out_dir / "receipt.json"

    from videntra.runtime.checkpointing import atomic_write_text

    atomic_write_text(json.dumps(results, indent=2) + "\n", results_path)
    atomic_write_text(_render_report(results) + "\n", report_path)

    tracked_files = [
        Path(__file__).resolve(),
        REPO_ROOT / "scripts/train_tvr_vcmr_v4.py",
        REPO_ROOT / "src/videntra/benchmarks/tvr/model_vcmr_v4.py",
        REPO_ROOT / "src/videntra/benchmarks/tvr/dataset.py",
        REPO_ROOT / "src/videntra/benchmarks/protocol_guard.py",
        REPO_ROOT / "src/videntra/runtime/hardware_profiles.py",
        REPO_ROOT / "src/videntra/runtime/prefetcher.py",
        REPO_ROOT / "src/videntra/runtime/telemetry_profiler.py",
        train_path.resolve(),
        args.train_negs_path.resolve(),
        results_path.resolve(),
        report_path.resolve(),
    ]
    receipt = {
        "schema_version": "track_d_hw_parity_receipt_1",
        "timestamp_utc": now_utc,
        "git": git_info,
        "contract": asdict(contract),
        "gpu_initial": initial_gpu,
        "gpu_final": final_gpu,
        "gpu_exit_clean": (final_gpu["memory_used_mib"] == 0.0 and len(final_gpu["active_compute_apps"]) == 0),
        "arms_executed": list(arms_data.keys()),
        "verdicts": {aid: parity_vs_d0[aid]["verdict"] for aid in parity_vs_d0},
        "file_sha256": {
            str(p.relative_to(REPO_ROOT)).replace("\\", "/") if p.is_relative_to(REPO_ROOT) else str(p): _sha256_file(p)
            for p in tracked_files
            if p.is_file()
        },
    }
    atomic_write_text(json.dumps(receipt, indent=2) + "\n", receipt_path)

    print("\n=== Track D Complete ===", flush=True)
    for aid in summary_by_arm:
        agg = summary_by_arm[aid]
        par = parity_vs_d0[aid]
        print(
            f"  {aid}: {agg['sec_per_step_mean']:.4f}±{agg['sec_per_step_std']:.4f} s/step | "
            f"{agg['samples_per_sec_mean']:.2f} samp/s | "
            f"VRAM {agg['torch_max_vram_allocated_mib']:.0f}/{agg['torch_max_vram_reserved_mib']:.0f}/{agg['nvidia_smi_vram_peak_mib']:.0f} MiB | "
            f"Temp {agg['peak_temp_max_c']:.0f}C | verdict={par['verdict']}",
            flush=True,
        )
    print(f"Final GPU: {final_gpu['memory_used_mib']:.0f} / {final_gpu['memory_total_mib']:.0f} MiB, apps={len(final_gpu['active_compute_apps'])}", flush=True)
    print(f"Outputs: {results_path}, {report_path}, {receipt_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track D RTX 3060 Hardware & FP16 Parity Benchmark.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-arms", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--arms", nargs="+", choices=list(ARM_BY_ID.keys()), default=[s.arm_id for s in ARM_SPECS])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dev-dir", type=Path, default=None)
    parser.add_argument("--train-negs-path", type=Path, default=DEFAULT_TRAIN_NEGS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--measure-steps", type=int, default=DEFAULT_MEASURE_STEPS)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--cooldown-target-c", type=float, default=COOLDOWN_TARGET_C)
    parser.add_argument("--cooldown-max-wait-sec", type=float, default=COOLDOWN_MAX_WAIT_SEC)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.worker:
        if not args.worker_arms or args.worker_out is None:
            raise ValueError("--worker requires --worker-arms and --worker-out")
        _run_worker(args)
    else:
        if "D0" not in args.arms:
            raise ValueError("Orchestrator requires D0 to evaluate parity gate.")
        _run_orchestrator(args)


if __name__ == "__main__":
    main()
