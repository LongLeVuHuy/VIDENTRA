"""Reusable subprocess progress-aware stall watchdog with diagnostics and clean termination.

Explicitly distinguishes process liveness / heartbeat chatter from real training
progress (step increments, epoch completions, checkpoint saves, or milestone loads).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence, TextIO

import psutil

from videntra.runtime.checkpointing import atomic_write_text

_STEP_RE = re.compile(r"\[ep\s+(\d+)\s+step\s+(\d+)/(\d+)\]", re.IGNORECASE)
_EPOCH_RE = re.compile(r"^\[ep\s+(\d+)/(\d+)\]", re.IGNORECASE)
_CKPT_RE = re.compile(
    r"\[CKPT_SAVED\]\s+type=(\S+)\s+ep=(\d+)(?:\s+next_batch=(\d+)/(\d+))?(?:\s+global_step=(\d+))?",
    re.IGNORECASE,
)
_BANK_LOADED_RE = re.compile(r"\[TVRFeatureBank\]\s+loaded\b", re.IGNORECASE)


@dataclass(frozen=True)
class ProgressEvent:
    """Structured real-progress event parsed from child stdout."""

    kind: str  # "step" | "epoch" | "checkpoint" | "milestone"
    epoch: int | None = None
    step: int | None = None
    total_steps: int | None = None
    raw_line: str = ""


def parse_progress_event(line: str) -> ProgressEvent | None:
    """Parse a real training progress event; return None for heartbeat/noise lines."""
    text = line.strip()
    if not text:
        return None

    m_ckpt = _CKPT_RE.search(text)
    if m_ckpt:
        return ProgressEvent(
            kind="checkpoint",
            epoch=int(m_ckpt.group(2)),
            step=int(m_ckpt.group(3)) if m_ckpt.group(3) is not None else None,
            total_steps=int(m_ckpt.group(4)) if m_ckpt.group(4) is not None else None,
            raw_line=text,
        )

    m_step = _STEP_RE.search(text)
    if m_step:
        return ProgressEvent(
            kind="step",
            epoch=int(m_step.group(1)),
            step=int(m_step.group(2)),
            total_steps=int(m_step.group(3)),
            raw_line=text,
        )

    m_ep = _EPOCH_RE.search(text)
    if m_ep:
        return ProgressEvent(
            kind="epoch",
            epoch=int(m_ep.group(1)),
            step=None,
            total_steps=None,
            raw_line=text,
        )

    if _BANK_LOADED_RE.search(text):
        return ProgressEvent(kind="milestone", raw_line=text)

    return None


@dataclass
class SubprocessProgressState:
    """Tracks actual step/checkpoint progress separately from raw output liveness."""

    started_monotonic: float = field(default_factory=time.monotonic)
    last_progress_monotonic: float = field(default_factory=time.monotonic)
    last_progress_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_line_monotonic: float = field(default_factory=time.monotonic)
    last_ckpt_monotonic: float | None = None
    last_ckpt_utc: str | None = None
    last_epoch: int | None = None
    last_step: int | None = None
    total_steps: int | None = None
    last_progress_label: str = "starting"
    last_output_line: str = ""
    heartbeat_lines_since_progress: int = 0
    lines_seen: int = 0

    def record_line(self, line: str, *, now: float | None = None) -> ProgressEvent | None:
        ts = time.monotonic() if now is None else float(now)
        self.lines_seen += 1
        self.last_line_monotonic = ts
        stripped = line.strip()
        if stripped:
            self.last_output_line = stripped[:500]
        ev = parse_progress_event(line)
        if ev is None:
            if stripped:
                self.heartbeat_lines_since_progress += 1
            return None

        now_utc = datetime.now(timezone.utc).isoformat()
        self.last_progress_monotonic = ts
        self.last_progress_utc = now_utc
        self.heartbeat_lines_since_progress = 0
        if ev.epoch is not None:
            self.last_epoch = ev.epoch
        if ev.step is not None:
            self.last_step = ev.step
        if ev.total_steps is not None:
            self.total_steps = ev.total_steps
        if ev.kind == "checkpoint":
            self.last_ckpt_monotonic = ts
            self.last_ckpt_utc = now_utc
        self.last_progress_label = stripped[:240]
        return ev


@dataclass
class WatchdogResult:
    """Outcome of running a subprocess under `run_command_with_watchdog`."""

    returncode: int
    timed_out_stall: bool
    early_stopped: bool
    stall_diagnostics: dict[str, Any] | None
    progress: SubprocessProgressState


def inspect_process_state(pid: int) -> dict[str, Any]:
    """Capture process/thread diagnostics for a running or hung PID via psutil."""
    try:
        p = psutil.Process(pid)
        with p.oneshot():
            info: dict[str, Any] = {
                "pid": int(pid),
                "status": str(p.status()),
                "name": str(p.name()),
                "cpu_percent": float(p.cpu_percent(interval=None)),
                "rss_mib": round(float(p.memory_info().rss) / (1024.0 * 1024.0), 2),
                "num_threads": int(p.num_threads()),
                "child_pids": [int(c.pid) for c in p.children(recursive=True)],
            }
            try:
                threads = p.threads()
                info["thread_count_sampled"] = len(threads)
                info["thread_cpu_times_sample"] = [
                    {"id": int(t.id), "user_s": round(float(t.user_time), 3), "sys_s": round(float(t.system_time), 3)}
                    for t in threads[:16]
                ]
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass
            return info
    except (psutil.NoSuchProcess, psutil.AccessDenied, Exception) as exc:
        return {"pid": int(pid), "error": str(exc)}


def terminate_process_tree(proc: subprocess.Popen[str], *, grace_sec: float = 10.0) -> int:
    """Cleanly terminate `proc` and any descendant child processes."""
    children: list[psutil.Process] = []
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except Exception:
        children = []

    if proc.poll() is None:
        proc.terminate()
    for ch in children:
        try:
            if ch.is_running():
                ch.terminate()
        except Exception:
            pass

    try:
        rc = proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        for ch in children:
            try:
                if ch.is_running():
                    ch.kill()
            except Exception:
                pass
        rc = proc.wait(timeout=max(5.0, grace_sec))
    return int(rc)


def _stdout_reader(stream: TextIO, out_q: queue.Queue[str | None]) -> None:
    try:
        for line in stream:
            out_q.put(line)
    except Exception:
        pass
    finally:
        out_q.put(None)


def run_command_with_watchdog(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    log_path: Path | None = None,
    log_mode: str = "w",
    stall_timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
    terminate_grace_sec: float = 15.0,
    gpu_probe_fn: Callable[[], dict[str, Any]] | None = None,
    gpu_release_fn: Callable[[float], dict[str, Any]] | None = None,
    stall_status_path: Path | None = None,
    resume_command: Sequence[str] | None = None,
    echo_stdout: bool = True,
    on_line: Callable[[str, ProgressEvent | None, SubprocessProgressState, subprocess.Popen[str]], bool] | None = None,
    progress_state: SubprocessProgressState | None = None,
) -> WatchdogResult:
    """Run a command with real-progress stall detection, diagnostics, and clean GPU release.

    `on_line` returns True to signal a clean intentional early stop.
    """
    progress = progress_state if progress_state is not None else SubprocessProgressState()
    now_init = time.monotonic()
    progress.started_monotonic = now_init
    progress.last_progress_monotonic = now_init
    progress.last_line_monotonic = now_init

    run_env = os.environ.copy() if env is None else dict(env)
    run_env.setdefault("PYTHONUNBUFFERED", "1")

    lf: TextIO | None = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lf = log_path.open(log_mode, encoding="utf-8")
        lf.write(f"CMD: {' '.join(cmd)}\n")
        lf.flush()

    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        cwd=cwd,
        env=run_env,
    )
    assert proc.stdout is not None
    out_q: queue.Queue[str | None] = queue.Queue()
    reader = threading.Thread(target=_stdout_reader, args=(proc.stdout, out_q), name="videntra-watchdog-stdout", daemon=True)
    reader.start()

    timed_out_stall = False
    early_stopped = False
    stall_diagnostics: dict[str, Any] | None = None
    eof = False
    poll_s = max(0.05, float(poll_interval_sec))

    try:
        while not eof:
            try:
                item = out_q.get(timeout=poll_s)
            except queue.Empty:
                item = ""
                if proc.poll() is not None and not reader.is_alive():
                    eof = True
            else:
                if item is None:
                    eof = True
                else:
                    if echo_stdout:
                        sys.stdout.write(item)
                        sys.stdout.flush()
                    if lf is not None:
                        lf.write(item)
                        lf.flush()
                    ev = progress.record_line(item)
                    if on_line is not None and on_line(item, ev, progress, proc):
                        early_stopped = True
                        break

            if eof:
                break

            if stall_timeout_sec > 0.0:
                stall_elapsed = time.monotonic() - progress.last_progress_monotonic
                if stall_elapsed >= float(stall_timeout_sec):
                    timed_out_stall = True
                    proc_state = inspect_process_state(proc.pid)
                    gpu_snap = gpu_probe_fn() if gpu_probe_fn is not None else {}
                    banner = (
                        f"[WATCHDOG] STALL DETECTED after {stall_elapsed:.1f}s without progress "
                        f"(timeout={stall_timeout_sec:.1f}s, pid={proc.pid}, "
                        f"last_ep={progress.last_epoch}, last_step={progress.last_step}, "
                        f"heartbeats_since_progress={progress.heartbeat_lines_since_progress}). "
                        f"Terminating child cleanly...\n"
                    )
                    if echo_stdout:
                        sys.stdout.write(banner)
                        sys.stdout.flush()
                    if lf is not None:
                        lf.write(banner)
                        lf.flush()

                    rc_kill = terminate_process_tree(proc, grace_sec=terminate_grace_sec)
                    gpu_after = gpu_release_fn(30.0) if gpu_release_fn is not None else {}
                    gpu_clean = bool(
                        gpu_after
                        and float(gpu_after.get("memory_used_mib", -1.0)) == 0.0
                        and not gpu_after.get("active_compute_apps")
                    )

                    stall_diagnostics = {
                        "status": "STALLED_KILLED",
                        "reason": "stall_timeout",
                        "detected_at_utc": datetime.now(timezone.utc).isoformat(),
                        "pid": int(proc.pid),
                        "kill_returncode": int(rc_kill),
                        "stall_timeout_sec": float(stall_timeout_sec),
                        "stall_elapsed_sec": round(stall_elapsed, 2),
                        "last_epoch": progress.last_epoch,
                        "last_step": progress.last_step,
                        "total_steps": progress.total_steps,
                        "last_progress_utc": progress.last_progress_utc,
                        "last_progress_label": progress.last_progress_label,
                        "last_ckpt_utc": progress.last_ckpt_utc,
                        "last_output_line": progress.last_output_line,
                        "heartbeat_lines_since_progress": progress.heartbeat_lines_since_progress,
                        "lines_seen": progress.lines_seen,
                        "process_state": proc_state,
                        "gpu_snapshot": gpu_snap,
                        "gpu_after_kill": gpu_after,
                        "gpu_exit_clean": gpu_clean,
                        "command": list(cmd),
                        "resume_command": list(resume_command) if resume_command is not None else list(cmd),
                    }
                    if stall_status_path is not None:
                        atomic_write_text(json.dumps(stall_diagnostics, indent=2) + "\n", stall_status_path)
                    msg2 = (
                        f"[WATCHDOG] Child terminated (rc={rc_kill}), "
                        f"gpu_after_kill={gpu_after.get('memory_used_mib')} MiB, clean={gpu_clean}.\n"
                    )
                    if echo_stdout:
                        sys.stdout.write(msg2)
                        sys.stdout.flush()
                    if lf is not None:
                        lf.write(msg2)
                        lf.flush()
                    break

        if early_stopped:
            rc = terminate_process_tree(proc, grace_sec=terminate_grace_sec)
        elif timed_out_stall:
            rc = int(stall_diagnostics["kill_returncode"]) if stall_diagnostics is not None else -1
        else:
            rc = int(proc.wait())
    finally:
        if proc.poll() is None:
            try:
                terminate_process_tree(proc, grace_sec=5.0)
            except Exception:
                pass
        reader.join(timeout=2.0)
        if lf is not None:
            lf.close()

    return WatchdogResult(
        returncode=rc,
        timed_out_stall=timed_out_stall,
        early_stopped=early_stopped,
        stall_diagnostics=stall_diagnostics,
        progress=progress,
    )
