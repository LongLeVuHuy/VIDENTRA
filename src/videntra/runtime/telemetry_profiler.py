"""CUDA-Event & CPU-fallback phase timing, background hardware telemetry, and receipt comparison."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Mapping

import numpy as np
import torch

from videntra.runtime.checkpointing import atomic_write_text
from videntra.runtime.hardware_profiles import (
    GuardAction,
    ThermalAndReliabilityGuard,
    default_gpu_probe,
    default_ram_probe,
)

__all__ = [
    "GuardAction",
    "HardwareTelemetrySampler",
    "PhaseTimer",
    "ThermalAndReliabilityGuard",
    "compare_benchmark_receipts",
    "write_benchmark_receipt",
]


class PhaseTimer:
    """Measure per-phase latency (`data_wait`, `h2d`, `fwd_loss`, `bwd`, `opt`) excluding warmup."""

    def __init__(self, *, use_cuda: bool = False, warmup_steps: int = 20) -> None:
        self.use_cuda = bool(use_cuda) and torch.cuda.is_available()
        self.warmup_steps = int(warmup_steps)
        self._records: dict[str, list[float]] = {}
        self._cuda_pending: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def _flush_cuda(self) -> None:
        if not self._cuda_pending:
            return
        torch.cuda.synchronize()
        for name, ev_st, ev_ed in self._cuda_pending:
            self._records.setdefault(name, []).append(float(ev_st.elapsed_time(ev_ed)))
        self._cuda_pending.clear()

    @contextmanager
    def phase(self, name: str, *, step: int) -> Iterator[None]:
        if int(step) < self.warmup_steps:
            yield
            return
        if self.use_cuda and name != "data_wait":
            ev_st = torch.cuda.Event(enable_timing=True)
            ev_ed = torch.cuda.Event(enable_timing=True)
            ev_st.record()
            try:
                yield
            finally:
                ev_ed.record()
                self._cuda_pending.append((name, ev_st, ev_ed))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self._records.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)

    def summary(self) -> dict[str, Any]:
        self._flush_cuda()
        totals = {k: float(np.sum(v)) for k, v in self._records.items()}
        grand_total = max(1e-9, sum(totals.values()))
        phases: dict[str, dict[str, float | int]] = {}
        for name, vals in self._records.items():
            arr = np.asarray(vals, dtype=np.float64)
            phases[name] = {
                "count": int(arr.size),
                "mean_ms": round(float(np.mean(arr)), 4),
                "std_ms": round(float(np.std(arr)), 4),
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "total_ms": round(float(np.sum(arr)), 4),
                "share_pct": round(100.0 * float(np.sum(arr)) / grand_total, 2),
            }
        return {
            "warmup_steps": self.warmup_steps,
            "total_measured_ms": round(sum(totals.values()), 4),
            "phases": phases,
        }


class HardwareTelemetrySampler:
    """Lightweight background sampler capturing CPU, RAM, VRAM, GPU util, temp, and power."""

    def __init__(
        self,
        *,
        interval_sec: float = 0.5,
        gpu_probe: Callable[[], dict[str, float] | None] | None = None,
        ram_probe: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        self.interval_sec = max(0.01, float(interval_sec))
        self.gpu_probe = default_gpu_probe if gpu_probe is None else gpu_probe
        self.ram_probe = default_ram_probe if ram_probe is None else ram_probe
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, float]] = []

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            rec: dict[str, float] = {}
            ram_m = self.ram_probe()
            if ram_m:
                rec.update(ram_m)
            gpu_m = self.gpu_probe()
            if gpu_m:
                rec.update(gpu_m)
            if rec:
                self._samples.append(rec)
            self._stop_ev.wait(self.interval_sec)

    def __enter__(self) -> "HardwareTelemetrySampler":
        self._stop_ev.clear()
        # Prime psutil CPU% delta baseline before background sampling starts
        try:
            self.ram_probe()
        except Exception:
            pass
        self._thread = threading.Thread(target=self._run, name="videntra-telemetry-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def summary(self, *, measured_steps: int, elapsed_sec: float) -> dict[str, Any]:
        sec = max(1e-9, float(elapsed_sec))
        steps = max(1, int(measured_steps))
        sec_per_step = sec / float(steps)
        steps_per_sec = float(steps) / sec

        def _col(key: str) -> np.ndarray:
            vals = [s[key] for s in self._samples if key in s]
            return np.asarray(vals, dtype=np.float64)

        gpu_u = _col("gpu_util_pct")
        gpu_t = _col("temp_c")
        gpu_p = _col("power_w")
        vram = _col("vram_used_mib")
        p_cpu = _col("proc_cpu_pct")
        s_cpu = _col("sys_cpu_pct")
        s_ram = _col("sys_ram_gib")
        p_rss = _col("proc_rss_gib")

        avg_power = float(np.mean(gpu_p)) if gpu_p.size else 0.0
        return {
            "n_samples": len(self._samples),
            "measured_steps": int(measured_steps),
            "elapsed_sec": round(sec, 4),
            "sec_per_step": round(sec_per_step, 6),
            "steps_per_sec": round(steps_per_sec, 4),
            "gpu_util_avg_pct": round(float(np.mean(gpu_u)), 2) if gpu_u.size else 0.0,
            "gpu_util_p95_pct": round(float(np.percentile(gpu_u, 95)), 2) if gpu_u.size else 0.0,
            "gpu_temp_avg_c": round(float(np.mean(gpu_t)), 2) if gpu_t.size else 0.0,
            "gpu_temp_max_c": round(float(np.max(gpu_t)), 2) if gpu_t.size else 0.0,
            "gpu_power_avg_w": round(avg_power, 2),
            "energy_joules_per_step": round(avg_power * sec_per_step, 4),
            "vram_peak_mib": round(float(np.max(vram)), 2) if vram.size else 0.0,
            "proc_cpu_avg_pct": round(float(np.mean(p_cpu)), 2) if p_cpu.size else 0.0,
            "sys_cpu_avg_pct": round(float(np.mean(s_cpu)), 2) if s_cpu.size else 0.0,
            "sys_ram_peak_gib": round(float(np.max(s_ram)), 3) if s_ram.size else 0.0,
            "proc_rss_peak_gib": round(float(np.max(p_rss)), 3) if p_rss.size else 0.0,
        }


def compare_benchmark_receipts(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    max_loss_delta: float = 1e-3,
    min_speedup_for_pass: float = 0.98,
) -> dict[str, Any]:
    """Compare candidate microbenchmark receipt vs baseline with strict numerical parity gate."""
    base_sps = max(1e-9, float(baseline["sec_per_step"]))
    cand_sps = max(1e-9, float(candidate["sec_per_step"]))
    speedup_x = base_sps / cand_sps

    base_e = float(baseline.get("energy_joules_per_step", 0.0))
    cand_e = float(candidate.get("energy_joules_per_step", 0.0))
    delta_energy_pct = ((cand_e - base_e) / base_e * 100.0) if base_e > 0 else 0.0

    loss_delta = None
    loss_parity_ok = True
    if "final_loss" in baseline and "final_loss" in candidate:
        loss_delta = abs(float(candidate["final_loss"]) - float(baseline["final_loss"]))
        loss_parity_ok = loss_delta <= float(max_loss_delta)

    if not loss_parity_ok:
        verdict = "FAIL_PARITY"
    elif speedup_x < float(min_speedup_for_pass):
        verdict = "REGRESSION"
    else:
        verdict = "PASS"

    return {
        "speedup_x": round(speedup_x, 4),
        "delta_cpu_pct": round(float(candidate.get("proc_cpu_avg_pct", 0.0)) - float(baseline.get("proc_cpu_avg_pct", 0.0)), 2),
        "delta_gpu_util_pct": round(float(candidate.get("gpu_util_avg_pct", 0.0)) - float(baseline.get("gpu_util_avg_pct", 0.0)), 2),
        "delta_temp_max_c": round(float(candidate.get("gpu_temp_max_c", 0.0)) - float(baseline.get("gpu_temp_max_c", 0.0)), 2),
        "delta_vram_mib": round(float(candidate.get("vram_peak_mib", 0.0)) - float(baseline.get("vram_peak_mib", 0.0)), 2),
        "delta_energy_pct": round(delta_energy_pct, 2),
        "loss_delta": round(loss_delta, 6) if loss_delta is not None else None,
        "loss_parity_ok": loss_parity_ok,
        "verdict": verdict,
    }


def write_benchmark_receipt(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write a JSON microbenchmark receipt."""
    return atomic_write_text(json.dumps(payload, indent=2) + "\n", Path(path))
