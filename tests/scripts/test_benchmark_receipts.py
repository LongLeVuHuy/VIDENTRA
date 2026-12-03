"""Tests for unique non-overwriting benchmark receipts and provenance helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest


def test_default_unique_receipt_path_returns_distinct_paths(tmp_path: Path) -> None:
    from videntra.evaluation.receipts import default_unique_receipt_path

    p1 = default_unique_receipt_path("sse_queued", base_dir=tmp_path)
    p2 = default_unique_receipt_path("sse_queued", base_dir=tmp_path)
    assert p1 != p2
    assert p1.parent != p2.parent
    assert p1.parent.parent == p2.parent.parent == tmp_path
    assert p1.suffix == ".json"
    assert "sse_queued" in p1.name


def test_scripts_refuse_existing_out_json_before_model_load(tmp_path: Path) -> None:
    import subprocess, sys

    target = tmp_path / "locked_receipt.json"
    orig_bytes = b'{"locked": true}\n'
    target.write_bytes(orig_bytes)
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    for script_path in (
        "scripts/benchmark_sse_concurrency.py",
        "scripts/eval_live_query_gap.py",
        "scripts/ablate_single_event_boundary_refine.py",
    ):
        flag = "--out" if "ablate_" in script_path else "--out-json"
        proc = subprocess.run(
            [sys.executable, "-B", script_path, flag, str(target)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode != 0, f"{script_path} must fail when {target} already exists"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == orig_sha


def test_assert_and_write_json_exclusive_refuses_existing_target_without_modification(tmp_path: Path) -> None:
    from videntra.evaluation.receipts import assert_receipt_path_available, write_json_exclusive

    existing = tmp_path / "existing.json"
    existing_bytes = b'{"keep": "original"}\n'
    existing.write_bytes(existing_bytes)
    orig_sha = hashlib.sha256(existing_bytes).hexdigest()

    with pytest.raises(FileExistsError):
        assert_receipt_path_available(existing)
    with pytest.raises(FileExistsError):
        write_json_exclusive(existing, {"overwrite": True})

    assert hashlib.sha256(existing.read_bytes()).hexdigest() == orig_sha

    fresh = tmp_path / "nested" / "fresh.json"
    out = write_json_exclusive(fresh, {"status": "ok", "n": 8})
    assert out == fresh
    assert json.loads(fresh.read_text(encoding="utf-8")) == {"status": "ok", "n": 8}


def test_collect_provenance_populates_required_fields() -> None:
    from videntra.evaluation.receipts import collect_provenance

    prov = collect_provenance(
        harness_version="sse_v2",
        workload={"query_ids": ["q1", "q2"], "sample_size": 2},
        queue_config={"max_concurrency": 1, "max_pending": 8},
        cache_policy={"clear_between_tiers": True},
    )
    assert "git_commit" in prov and isinstance(prov["git_commit"], str) and len(prov["git_commit"]) >= 7
    assert isinstance(prov["git_dirty"], bool)
    assert prov["harness_version"] == "sse_v2"
    assert isinstance(prov["timestamp"], str) and len(prov["timestamp"]) >= 10
    assert isinstance(prov["hardware"], str) and len(prov["hardware"]) >= 1
    assert prov["queue_config"]["max_pending"] == 8
    assert prov["cache_policy"]["clear_between_tiers"] is True
    assert prov["workload"]["sample_size"] == 2
