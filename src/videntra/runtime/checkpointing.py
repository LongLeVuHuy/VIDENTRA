"""Atomic checkpointing, RNG state capture/restore, and strict resume validation."""

from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import torch

VALID_RUN_STATUSES = ("in_progress", "stopped_mid_epoch", "completed")


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, Torch CPU, and Torch CUDA (if available) RNG states."""
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(rng_state: Mapping[str, Any] | None) -> bool:
    """Restore RNG states when present; return False cleanly for legacy checkpoints."""
    if not rng_state:
        return False
    if "python" in rng_state and rng_state["python"] is not None:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state and rng_state["numpy"] is not None:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
        cpu_state = torch.as_tensor(rng_state["torch_cpu"], dtype=torch.uint8).cpu()
        torch.set_rng_state(cpu_state)
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        cpu_cuda = [torch.as_tensor(s, dtype=torch.uint8).cpu() for s in cuda_states]
        if len(cpu_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cpu_cuda)
        elif cpu_cuda:
            torch.cuda.set_rng_state(cpu_cuda[0])
    return True


def atomic_torch_save(payload: Any, dst_path: Path) -> Path:
    """Atomically save a PyTorch checkpoint via temp file in the same directory + os.replace."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def atomic_write_text(text: str, dst_path: Path, *, encoding: str = "utf-8") -> Path:
    """Atomically write text via temp file in the same directory + os.replace."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def load_resume_checkpoint(
    resume_ckpt: Path | None,
    *,
    map_location: Any = "cpu",
) -> dict[str, Any] | None:
    """Load and validate a resume checkpoint; fail hard if missing, corrupt, or incomplete."""
    if resume_ckpt is None:
        return None
    path = Path(resume_ckpt)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    try:
        ck = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Corrupt or unreadable resume checkpoint {path}: {exc}") from exc

    if not isinstance(ck, Mapping):
        raise ValueError(f"Invalid checkpoint payload in {path}: expected mapping, got {type(ck).__name__}")
    if "model_state_dict" not in ck or "epoch" not in ck:
        raise ValueError(f"Resume checkpoint {path} missing required key(s): model_state_dict/epoch")
    if not isinstance(ck["model_state_dict"], Mapping) or len(ck["model_state_dict"]) == 0:
        raise ValueError(f"Resume checkpoint {path} has empty or invalid model_state_dict")
    if not isinstance(ck["epoch"], int) or ck["epoch"] < 0:
        raise ValueError(f"Resume checkpoint {path} has invalid epoch: {ck['epoch']!r}")
    return dict(ck)


def build_checkpoint_payload(
    *,
    epoch: int,
    model_state_dict: Mapping[str, Any],
    opt_state_dict: Mapping[str, Any] | None = None,
    sched_state_dict: Mapping[str, Any] | None = None,
    scaler_state_dict: Mapping[str, Any] | None = None,
    best_score: float = -1.0,
    best_ep: int = 0,
    history: list[dict[str, Any]] | None = None,
    global_step: int = 0,
    args: Mapping[str, Any] | None = None,
    hashes: Mapping[str, str] | None = None,
    rng_state: Mapping[str, Any] | None = None,
    epoch_completed: bool = True,
    next_batch_idx: int = 0,
    run_status: str = "completed",
    dataset_rng_state: Any | None = None,
    sampler_state: Mapping[str, Any] | None = None,
    partial_loss_sums: Mapping[str, float] | None = None,
    partial_n_steps: int | None = None,
    skipped_overflow_steps: int | None = None,
    warm_start_from: str | None = None,
    warm_start_sha256: str | None = None,
) -> dict[str, Any]:
    """Construct a complete resumable checkpoint payload with backward-compatible keys."""
    if run_status not in VALID_RUN_STATUSES:
        raise ValueError(
            f"Invalid run_status={run_status!r}; expected one of {VALID_RUN_STATUSES}"
        )
    if isinstance(next_batch_idx, bool) or int(next_batch_idx) < 0:
        raise ValueError(f"Invalid next_batch_idx={next_batch_idx!r}; expected non-negative integer")
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": dict(model_state_dict),
        "best_score": float(best_score),
        "best_metric": float(best_score),
        "best_ep": int(best_ep),
        "global_step": int(global_step),
        "history": list(history or []),
        "epoch_completed": bool(epoch_completed),
        "next_batch_idx": int(next_batch_idx),
        "run_status": str(run_status),
    }
    if opt_state_dict is not None:
        payload["opt_state_dict"] = dict(opt_state_dict)
    if sched_state_dict is not None:
        payload["sched_state_dict"] = dict(sched_state_dict)
    if scaler_state_dict is not None:
        payload["scaler_state_dict"] = dict(scaler_state_dict)
    if args is not None:
        payload["args"] = dict(args)
    if hashes is not None:
        payload["hashes"] = dict(hashes)
    if rng_state is not None:
        payload["rng_state"] = dict(rng_state)
    if dataset_rng_state is not None:
        payload["dataset_rng_state"] = dataset_rng_state
    if sampler_state is not None:
        payload["sampler_state"] = dict(sampler_state)
    if partial_loss_sums is not None:
        payload["partial_loss_sums"] = {str(k): float(v) for k, v in partial_loss_sums.items()}
    if partial_n_steps is not None:
        payload["partial_n_steps"] = int(partial_n_steps)
    if skipped_overflow_steps is not None:
        payload["skipped_overflow_steps"] = int(skipped_overflow_steps)
    if warm_start_from is not None:
        payload["warm_start_from"] = str(warm_start_from)
    if warm_start_sha256 is not None:
        payload["warm_start_sha256"] = str(warm_start_sha256)
    return payload


def validate_full_state_resume_payload(
    ck: Mapping[str, Any],
    *,
    require_scaler: bool = False,
    expected_args: Mapping[str, Any] | None = None,
    expected_hashes: Mapping[str, str] | None = None,
    allow_hash_mismatch_keys: Sequence[str] = (),
    ckpt_label: str = "resume checkpoint",
) -> None:
    """Strictly validate that a checkpoint contains full resumable state and matches config/hashes."""
    missing: list[str] = []
    for key in ("opt_state_dict", "sched_state_dict", "rng_state"):
        val = ck.get(key)
        if not isinstance(val, Mapping):
            missing.append(key)
    if require_scaler and not isinstance(ck.get("scaler_state_dict"), Mapping):
        missing.append("scaler_state_dict")
    if missing:
        raise ValueError(
            f"{ckpt_label} is missing required full-state key(s): {', '.join(missing)}. "
            "Weights-only checkpoints cannot be passed to --resume-ckpt; use --init-weights-from instead."
        )

    if "run_status" in ck and ck["run_status"] not in VALID_RUN_STATUSES:
        raise ValueError(
            f"{ckpt_label} has invalid run_status={ck['run_status']!r}; expected one of {VALID_RUN_STATUSES}"
        )
    if "epoch_completed" in ck and not isinstance(ck["epoch_completed"], bool):
        raise ValueError(f"{ckpt_label} has non-bool epoch_completed={ck['epoch_completed']!r}")
    if "next_batch_idx" in ck:
        nbi = ck["next_batch_idx"]
        if isinstance(nbi, bool) or not isinstance(nbi, int) or nbi < 0:
            raise ValueError(f"{ckpt_label} has invalid next_batch_idx={nbi!r}")

    if not ck.get("epoch_completed", True):
        mid_missing: list[str] = []
        if ck.get("dataset_rng_state") is None:
            mid_missing.append("dataset_rng_state")
        s_state = ck.get("sampler_state")
        if not isinstance(s_state, Mapping):
            mid_missing.append("sampler_state")
        else:
            if not s_state.get("batches_sha256"):
                mid_missing.append("sampler_state.batches_sha256")
            if "next_batch_idx" not in s_state:
                mid_missing.append("sampler_state.next_batch_idx")
        if mid_missing:
            raise ValueError(
                f"{ckpt_label} is marked epoch_completed=False but missing mid-epoch state: "
                f"{', '.join(mid_missing)}"
            )

    if expected_args:
        ck_args = ck.get("args")
        if not isinstance(ck_args, Mapping):
            raise ValueError(f"{ckpt_label} is missing 'args' metadata required for config verification")
        mismatches: list[str] = []
        for key, exp_val in expected_args.items():
            if key not in ck_args:
                mismatches.append(f"{key}: missing in checkpoint (expected {exp_val!r})")
                continue
            got_val = ck_args[key]
            if (isinstance(got_val, bool) != isinstance(exp_val, bool)) or (got_val != exp_val):
                mismatches.append(f"{key}: ckpt={got_val!r} != current={exp_val!r}")
        if mismatches:
            raise ValueError(f"{ckpt_label} config mismatch: {'; '.join(mismatches)}")

    if expected_hashes:
        allow_set = set(allow_hash_mismatch_keys)
        ck_hashes = ck.get("hashes")
        if not isinstance(ck_hashes, Mapping):
            raise ValueError(f"{ckpt_label} is missing 'hashes' metadata required for provenance verification")
        h_mismatches: list[str] = []
        for key, exp_hash in expected_hashes.items():
            if key in allow_set:
                continue
            if key not in ck_hashes:
                h_mismatches.append(f"{key}: missing in checkpoint (expected {exp_hash})")
                continue
            got_hash = str(ck_hashes[key]).strip().lower()
            if got_hash != str(exp_hash).strip().lower():
                h_mismatches.append(f"{key}: ckpt={got_hash[:12]} != current={str(exp_hash).strip().lower()[:12]}")
        if h_mismatches:
            raise ValueError(f"{ckpt_label} hash mismatch: {'; '.join(h_mismatches)}")
