"""Project-wide Sustainable Runtime Profiles (`ECO`, `BALANCED`, `PERFORMANCE`) & pure-software Thermal Guard.

Strictly software-only configuration (PyTorch thread caps, TF32/fused AdamW flags,
application-level thermal sleep pacing, and RAM/VRAM/NaN/stall watchdog). Never modifies
BIOS, GPU drivers, clocks, power limits, or OS power plans.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
import math
import os
import subprocess
import time
from typing import Any, Callable, Mapping

import psutil
import torch


@dataclass(frozen=True)
class RuntimeProfile:
    """Resolved immutable runtime profile for sustained training, eval, and extraction."""

    name: str
    cpu_threads: int
    interop_threads: int
    decode_workers: int
    prefetch_depth: int
    use_copy_stream: bool
    allow_tf32: bool
    fused_adamw: bool
    amp_dtype: str
    vram_cap_mib: int
    ram_cap_gib: float
    temp_poll_sec: float
    temp_soft_c: float
    temp_hard_c: float
    temp_resume_c: float
    soft_cooldown_sec: float
    hard_cooldown_sec: float
    max_hard_thermal_hits: int
    max_step_stall_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_PRESETS: dict[str, dict[str, Any]] = {
    "eco": {
        "name": "eco",
        "cpu_threads": 2,
        "interop_threads": 1,
        "decode_workers": 2,
        "prefetch_depth": 1,
        "use_copy_stream": True,
        "allow_tf32": True,
        "fused_adamw": True,
        "amp_dtype": "fp16",
        "vram_cap_mib": 3800,
        "ram_cap_gib": 18.0,
        "temp_poll_sec": 15.0,
        "temp_soft_c": 77.0,
        "temp_hard_c": 83.0,
        "temp_resume_c": 74.0,
        "soft_cooldown_sec": 2.5,
        "hard_cooldown_sec": 30.0,
        "max_hard_thermal_hits": 3,
        "max_step_stall_sec": 180.0,
    },
    "balanced": {
        "name": "balanced",
        "cpu_threads": 4,
        "interop_threads": 1,
        "decode_workers": 4,
        "prefetch_depth": 2,
        "use_copy_stream": True,
        "allow_tf32": True,
        "fused_adamw": True,
        "amp_dtype": "fp16",
        "vram_cap_mib": 4096,
        "ram_cap_gib": 20.0,
        "temp_poll_sec": 25.0,
        "temp_soft_c": 82.0,
        "temp_hard_c": 87.0,
        "temp_resume_c": 78.0,
        "soft_cooldown_sec": 1.5,
        "hard_cooldown_sec": 30.0,
        "max_hard_thermal_hits": 3,
        "max_step_stall_sec": 180.0,
    },
    "performance": {
        "name": "performance",
        "cpu_threads": 6,
        "interop_threads": 2,
        "decode_workers": 6,
        "prefetch_depth": 2,
        "use_copy_stream": True,
        "allow_tf32": True,
        "fused_adamw": True,
        "amp_dtype": "fp16",
        "vram_cap_mib": 5120,
        "ram_cap_gib": 24.0,
        "temp_poll_sec": 30.0,
        "temp_soft_c": 86.0,
        "temp_hard_c": 90.0,
        "temp_resume_c": 82.0,
        "soft_cooldown_sec": 0.5,
        "hard_cooldown_sec": 20.0,
        "max_hard_thermal_hits": 4,
        "max_step_stall_sec": 180.0,
    },
}

_ENV_MAP: tuple[tuple[str, str, type], ...] = (
    ("VIDENTRA_CPU_THREADS", "cpu_threads", int),
    ("VIDENTRA_INTEROP_THREADS", "interop_threads", int),
    ("VIDENTRA_DECODE_WORKERS", "decode_workers", int),
    ("VIDENTRA_PREFETCH_DEPTH", "prefetch_depth", int),
    ("VIDENTRA_USE_COPY_STREAM", "use_copy_stream", bool),
    ("VIDENTRA_ALLOW_TF32", "allow_tf32", bool),
    ("VIDENTRA_FUSED_ADAMW", "fused_adamw", bool),
    ("VIDENTRA_AMP_DTYPE", "amp_dtype", str),
    ("VIDENTRA_VRAM_CAP_MIB", "vram_cap_mib", int),
    ("VIDENTRA_RAM_CAP_GIB", "ram_cap_gib", float),
    ("VIDENTRA_TEMP_POLL_SEC", "temp_poll_sec", float),
    ("VIDENTRA_TEMP_SOFT_C", "temp_soft_c", float),
    ("VIDENTRA_TEMP_HARD_C", "temp_hard_c", float),
    ("VIDENTRA_TEMP_RESUME_C", "temp_resume_c", float),
    ("VIDENTRA_SOFT_COOLDOWN_SEC", "soft_cooldown_sec", float),
    ("VIDENTRA_HARD_COOLDOWN_SEC", "hard_cooldown_sec", float),
    ("VIDENTRA_MAX_HARD_THERMAL_HITS", "max_hard_thermal_hits", int),
    ("VIDENTRA_MAX_STEP_STALL_SEC", "max_step_stall_sec", float),
)


def _parse_bool(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean env value: {raw!r}")


def resolve_runtime_profile(
    profile_name: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> RuntimeProfile:
    """Resolve `RuntimeProfile` with priority: explicit overrides > VIDENTRA_* env > preset."""
    src_env = os.environ if env is None else env
    chosen = (profile_name or src_env.get("VIDENTRA_RUNTIME_PROFILE") or "balanced").strip().lower()
    if chosen not in _PRESETS:
        raise ValueError(f"Unknown runtime profile {chosen!r}; expected one of {sorted(_PRESETS)}")

    cfg = dict(_PRESETS[chosen])
    for env_key, field_name, caster in _ENV_MAP:
        raw_val = src_env.get(env_key)
        if raw_val is None or not str(raw_val).strip():
            continue
        if caster is bool:
            cfg[field_name] = _parse_bool(str(raw_val))
        elif caster is str:
            cfg[field_name] = str(raw_val).strip().lower()
        else:
            cfg[field_name] = caster(str(raw_val).strip())

    if overrides:
        for k, v in overrides.items():
            if v is None or k not in cfg:
                continue
            cfg[k] = v

    prof = RuntimeProfile(**cfg)
    if prof.cpu_threads < 1 or prof.interop_threads < 1 or prof.decode_workers < 1 or prof.prefetch_depth < 1:
        raise ValueError("Thread/worker/prefetch counts must be >= 1")
    if prof.amp_dtype not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"Unsupported amp_dtype {prof.amp_dtype!r}")
    if prof.vram_cap_mib <= 0 or prof.ram_cap_gib <= 0 or prof.temp_poll_sec <= 0 or prof.max_step_stall_sec <= 0:
        raise ValueError("VRAM, RAM, poll, and stall limits must be > 0")
    if not (prof.temp_resume_c < prof.temp_soft_c < prof.temp_hard_c):
        raise ValueError(
            f"Thermal bounds must satisfy temp_resume_c < temp_soft_c < temp_hard_c, got "
            f"{prof.temp_resume_c}, {prof.temp_soft_c}, {prof.temp_hard_c}"
        )
    if prof.max_hard_thermal_hits < 1:
        raise ValueError("max_hard_thermal_hits must be >= 1")
    return prof


def apply_runtime_profile(profile: RuntimeProfile, *, set_env_vars: bool = True) -> dict[str, Any]:
    """Apply CPU thread caps and Ampere TF32 flags cleanly without touching OS/driver state."""
    env_applied: dict[str, str] = {}
    if set_env_vars:
        t_str = str(profile.cpu_threads)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = t_str
            env_applied[k] = t_str

    torch.set_num_threads(profile.cpu_threads)
    interop_applied = True
    try:
        torch.set_num_interop_threads(profile.interop_threads)
    except RuntimeError:
        interop_applied = False

    tf32_applied = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(profile.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(profile.allow_tf32)
        torch.set_float32_matmul_precision("high" if profile.allow_tf32 else "highest")
        tf32_applied = True

    return {
        "profile": profile.to_dict(),
        "cpu_threads": int(torch.get_num_threads()),
        "interop_applied": interop_applied,
        "tf32_applied": tf32_applied,
        "env_vars": env_applied,
    }


def build_adamw_kwargs(profile: RuntimeProfile, *, is_cuda: bool) -> dict[str, Any]:
    """Return `{'fused': True}` only when running on CUDA and supported by AdamW."""
    if not (is_cuda and profile.fused_adamw):
        return {}
    sig = inspect.signature(torch.optim.AdamW)
    return {"fused": True} if "fused" in sig.parameters else {}


def default_gpu_probe() -> dict[str, float] | None:
    """Lightweight single-shot `nvidia-smi` telemetry read (returns None if unavailable)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_util_pct": float(parts[0]),
            "vram_used_mib": float(parts[1]),
            "temp_c": float(parts[2]),
            "power_w": float(parts[3]) if parts[3] not in ("[N/A]", "N/A", "") else 0.0,
        }
    except Exception:
        return None


_SELF_PROC = psutil.Process(os.getpid())


def default_ram_probe() -> dict[str, float]:
    """Read current system CPU/RAM and process CPU/RSS telemetry via psutil."""
    vm = psutil.virtual_memory()
    return {
        "sys_cpu_pct": float(psutil.cpu_percent(interval=None)),
        "proc_cpu_pct": float(_SELF_PROC.cpu_percent(interval=None)),
        "sys_ram_gib": float(vm.used / (1024.0 ** 3)),
        "proc_rss_gib": float(_SELF_PROC.memory_info().rss / (1024.0 ** 3)),
    }


@dataclass(frozen=True)
class GuardAction:
    status: str
    should_checkpoint: bool
    memory_pressure: bool
    warnings: tuple[str, ...]
    cooldown_sec: float
    gpu_metrics: dict[str, float] | None
    ram_metrics: dict[str, float] | None


class ThermalAndReliabilityGuard:
    """Application-level thermal pacing and NaN/stall/RAM/VRAM reliability watchdog."""

    def __init__(
        self,
        profile: RuntimeProfile,
        *,
        gpu_probe: Callable[[], dict[str, float] | None] | None = None,
        ram_probe: Callable[[], dict[str, float]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.profile = profile
        self.gpu_probe = default_gpu_probe if gpu_probe is None else gpu_probe
        self.ram_probe = default_ram_probe if ram_probe is None else ram_probe
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn

        self._last_poll_t: float | None = None
        self._last_step_t: float | None = None
        self._last_step: int | None = None
        self.poll_count: int = 0
        self.consecutive_hard_hits: int = 0
        self.soft_pace_count: int = 0
        self.hard_pause_count: int = 0
        self.total_cooldown_sec: float = 0.0
        self.max_temp_c: float = 0.0
        self.max_power_w: float = 0.0
        self.max_vram_mib: float = 0.0
        self.max_ram_gib: float = 0.0
        self.warnings: list[str] = []

    def check_step(self, *, step: int, loss_value: float | None = None) -> GuardAction:
        now = float(self.clock_fn())
        if loss_value is not None and not math.isfinite(float(loss_value)):
            msg = f"Non-finite loss {loss_value!r} at step {step}"
            self.warnings.append(msg)
            return GuardAction("abort_nan", True, False, (msg,), 0.0, None, None)

        if self._last_step_t is not None and (now - self._last_step_t) > self.profile.max_step_stall_sec:
            msg = f"Step stall detected at step {step} ({now - self._last_step_t:.1f}s)"
            self.warnings.append(msg)
            return GuardAction("stop_stall", True, False, (msg,), 0.0, None, None)

        self._last_step = int(step)
        self._last_step_t = now

        if self._last_poll_t is not None and (now - self._last_poll_t) < self.profile.temp_poll_sec:
            return GuardAction("ok", False, False, (), 0.0, None, None)

        self._last_poll_t = now
        self.poll_count += 1
        gpu_m = self.gpu_probe()
        ram_m = self.ram_probe()

        step_warnings: list[str] = []
        mem_pressure = False
        if ram_m:
            sys_ram = float(ram_m.get("sys_ram_gib", 0.0))
            self.max_ram_gib = max(self.max_ram_gib, sys_ram)
            if sys_ram > self.profile.ram_cap_gib:
                mem_pressure = True
                step_warnings.append(f"RAM {sys_ram:.2f} GiB > cap {self.profile.ram_cap_gib:.1f} GiB")

        status = "ok"
        should_ckpt = False
        cooldown = 0.0

        if gpu_m:
            temp_c = float(gpu_m.get("temp_c", 0.0))
            power_w = float(gpu_m.get("power_w", 0.0))
            vram_mib = float(gpu_m.get("vram_used_mib", 0.0))
            self.max_temp_c = max(self.max_temp_c, temp_c)
            self.max_power_w = max(self.max_power_w, power_w)
            self.max_vram_mib = max(self.max_vram_mib, vram_mib)

            if vram_mib > float(self.profile.vram_cap_mib):
                mem_pressure = True
                step_warnings.append(f"VRAM {vram_mib:.0f} MiB > cap {self.profile.vram_cap_mib} MiB")

            if temp_c >= self.profile.temp_hard_c:
                self.consecutive_hard_hits += 1
                self.hard_pause_count += 1
                cooldown = float(self.profile.hard_cooldown_sec)
                self.total_cooldown_sec += cooldown
                self.sleep_fn(cooldown)
                step_warnings.append(
                    f"Hard thermal hit {self.consecutive_hard_hits}/{self.profile.max_hard_thermal_hits} "
                    f"({temp_c:.1f}C >= {self.profile.temp_hard_c:.1f}C)"
                )
                if self.consecutive_hard_hits >= self.profile.max_hard_thermal_hits:
                    status = "stop_thermal"
                    should_ckpt = True
                else:
                    status = "paced_thermal"
            elif temp_c >= self.profile.temp_soft_c:
                self.consecutive_hard_hits = 0
                self.soft_pace_count += 1
                cooldown = float(self.profile.soft_cooldown_sec)
                self.total_cooldown_sec += cooldown
                self.sleep_fn(cooldown)
                status = "paced_thermal"
            else:
                self.consecutive_hard_hits = 0

        if cooldown > 0.0:
            self._last_step_t = float(self.clock_fn())
        self.warnings.extend(step_warnings)
        return GuardAction(status, should_ckpt, mem_pressure, tuple(step_warnings), cooldown, gpu_m, ram_m)

    def summary(self) -> dict[str, Any]:
        return {
            "profile": self.profile.name,
            "poll_count": self.poll_count,
            "max_temp_c": round(self.max_temp_c, 2),
            "max_power_w": round(self.max_power_w, 2),
            "max_vram_mib": round(self.max_vram_mib, 2),
            "max_ram_gib": round(self.max_ram_gib, 2),
            "soft_pace_count": self.soft_pace_count,
            "hard_pause_count": self.hard_pause_count,
            "total_cooldown_sec": round(self.total_cooldown_sec, 2),
            "warnings": list(self.warnings),
        }
