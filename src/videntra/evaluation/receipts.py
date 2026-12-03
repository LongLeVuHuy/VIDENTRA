"""Unique non-overwriting receipt writers and benchmark provenance helpers."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping
import uuid

import torch


def default_unique_receipt_path(stem: str, base_dir: str | Path = "work/experiments") -> Path:
    """Return a unique run-stamped receipt path so consecutive runs never overwrite prior files."""
    clean_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(stem).strip()) or "receipt"
    ts = time.strftime("%Y%m%dT%H%M%S")
    uid = uuid.uuid4().hex[:10]
    return Path(base_dir) / f"run_{ts}_{uid}" / f"{clean_stem}.json"


def assert_receipt_path_available(path: str | Path) -> Path:
    """Fail fast before model load or benchmark execution if the target receipt path already exists."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"Refusing to overwrite existing receipt: {p}")
    return p


def write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write JSON via exclusive file creation (`O_CREAT | O_EXCL` / mode `'x'`)."""
    p = assert_receipt_path_available(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with p.open("x", encoding="utf-8") as fh:
        fh.write(text)
    return p


def _git_state(repo_root: Path) -> tuple[str, bool]:
    commit = "unknown"
    dirty = False
    try:
        res_c = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res_c.returncode == 0 and res_c.stdout.strip():
            commit = res_c.stdout.strip()
        res_s = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res_s.returncode == 0 and bool(res_s.stdout.strip()):
            dirty = True
    except Exception:
        pass
    return commit, dirty


def collect_provenance(
    *,
    harness_version: str,
    workload: Mapping[str, Any],
    queue_config: Mapping[str, Any] | None = None,
    cache_policy: Mapping[str, Any] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Capture reproducible benchmark provenance metadata."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    commit, dirty = _git_state(root)
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": commit,
        "git_dirty": dirty,
        "harness_version": str(harness_version),
        "hardware": hw,
        "queue_config": dict(queue_config) if queue_config is not None else None,
        "cache_policy": dict(cache_policy) if cache_policy is not None else None,
        "workload": dict(workload),
    }
