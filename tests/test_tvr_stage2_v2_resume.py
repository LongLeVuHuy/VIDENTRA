"""TDD tests for TVR Stage 2 v2 resume validation and atomic checkpointing."""

from __future__ import annotations

import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from videntra.runtime.checkpointing import (
    atomic_torch_save,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
    restore_rng_state,
)


def test_missing_resume_ckpt_raises_hard_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
        load_resume_checkpoint(missing)


def test_corrupt_resume_ckpt_raises_hard_error(tmp_path: Path) -> None:
    corrupt_bytes = tmp_path / "corrupt.pt"
    corrupt_bytes.write_bytes(b"not a valid torch zip or pickle payload")
    with pytest.raises(RuntimeError, match="Corrupt or unreadable"):
        load_resume_checkpoint(corrupt_bytes)

    empty_file = tmp_path / "empty.pt"
    empty_file.write_bytes(b"")
    with pytest.raises(RuntimeError, match="Corrupt or unreadable"):
        load_resume_checkpoint(empty_file)

    incomplete_dict = tmp_path / "incomplete.pt"
    torch.save({"epoch": 1}, incomplete_dict)
    with pytest.raises(ValueError, match="missing required key"):
        load_resume_checkpoint(incomplete_dict)


def test_atomic_torch_save_preserves_previous_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dst = tmp_path / "latest_vcmr_v2.pt"
    original_payload = {"epoch": 1, "model_state_dict": {"w": torch.tensor([1.0])}}
    atomic_torch_save(original_payload, dst)
    original_bytes = dst.read_bytes()

    def _failing_save(obj: object, f: object, *args: object, **kwargs: object) -> None:
        Path(str(f)).write_bytes(b"partial-corrupt-write")
        raise OSError("simulated disk full")

    monkeypatch.setattr(torch, "save", _failing_save)
    with pytest.raises(OSError, match="simulated disk full"):
        atomic_torch_save({"epoch": 2, "model_state_dict": {"w": torch.tensor([2.0])}}, dst)

    assert dst.read_bytes() == original_bytes
    leftover_tmps = [p for p in tmp_path.iterdir() if p.name != dst.name]
    assert leftover_tmps == []


def test_checkpoint_roundtrip_restores_rng_args_step_best_and_hashes(tmp_path: Path) -> None:
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(12345)

    # Advance RNGs once before snapshotting
    _ = random.random()
    _ = np.random.rand(3)
    _ = torch.rand(3)

    payload = build_checkpoint_payload(
        epoch=2,
        model_state_dict={"w": torch.tensor([3.5])},
        opt_state_dict={"state": {}, "param_groups": []},
        sched_state_dict={"last_epoch": 3866},
        scaler_state_dict=None,
        best_score=9.25,
        best_ep=2,
        history=[{"epoch": 2}],
        global_step=3866,
        args={"epochs": 8, "lr": 2e-4, "vr_source": "dual_softmax"},
        hashes={"train_vcmr_stage2_v2.py": "abc123"},
        rng_state=capture_rng_state(),
    )

    expected_py = [random.random() for _ in range(4)]
    expected_np = np.random.rand(4)
    expected_torch = torch.rand(4)
    expected_cuda = torch.randn(4, device="cuda") if torch.cuda.is_available() else None

    ck_path = tmp_path / "latest_vcmr_v2.pt"
    atomic_torch_save(payload, ck_path)

    # Mutate RNGs to different state
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(999)

    loaded = load_resume_checkpoint(ck_path, map_location="cpu")
    assert loaded is not None
    assert loaded["epoch"] == 2
    assert loaded["global_step"] == 3866
    assert loaded["best_ep"] == 2
    assert loaded["best_metric"] == pytest.approx(9.25)
    assert loaded["best_score"] == pytest.approx(9.25)
    assert loaded["args"]["vr_source"] == "dual_softmax"
    assert loaded["hashes"]["train_vcmr_stage2_v2.py"] == "abc123"
    assert restore_rng_state(loaded.get("rng_state")) is True

    assert [random.random() for _ in range(4)] == expected_py
    np.testing.assert_allclose(np.random.rand(4), expected_np)
    assert torch.allclose(torch.rand(4), expected_torch)
    if expected_cuda is not None:
        assert torch.allclose(torch.randn(4, device="cuda"), expected_cuda)


def test_backward_compatible_with_legacy_epoch1_checkpoint(tmp_path: Path) -> None:
    legacy = {
        "epoch": 1,
        "model_state_dict": {"proj.weight": torch.ones((2, 2))},
        "opt_state_dict": {"state": {}, "param_groups": []},
        "sched_state_dict": {"last_epoch": 1933},
        "scaler_state_dict": {"scale": 65536.0},
        "best_score": -1.0,
        "best_ep": 0,
        "history": [{"epoch": 1}],
    }
    legacy_path = tmp_path / "legacy_latest_vcmr_v2.pt"
    torch.save(legacy, legacy_path)

    loaded = load_resume_checkpoint(legacy_path, map_location="cpu")
    assert loaded is not None
    assert loaded["epoch"] == 1
    assert loaded["best_ep"] == 0
    assert float(loaded.get("best_metric", loaded.get("best_score", -1.0))) == -1.0
    assert "args" not in loaded
    assert restore_rng_state(loaded.get("rng_state")) is False


def test_trainer_cli_rejects_missing_and_corrupt_resume_ckpt(tmp_path: Path) -> None:
    trainer_path = Path("work/external_benchmarks/tvr_videntra/train_vcmr_stage2_v2.py")
    if not trainer_path.exists():
        pytest.skip("work/external_benchmarks/tvr_videntra/train_vcmr_stage2_v2.py not present")

    missing = tmp_path / "missing_ckpt.pt"
    res_missing = subprocess.run(
        [sys.executable, "-B", str(trainer_path), "--resume-ckpt", str(missing), "--out-dir", str(tmp_path / "out1")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_missing.returncode != 0
    assert "Resume checkpoint not found" in (res_missing.stderr + res_missing.stdout)

    corrupt = tmp_path / "corrupt_ckpt.pt"
    corrupt.write_bytes(b"corrupted-checkpoint")
    res_corrupt = subprocess.run(
        [sys.executable, "-B", str(trainer_path), "--resume-ckpt", str(corrupt), "--out-dir", str(tmp_path / "out2")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_corrupt.returncode != 0
    assert "Corrupt or unreadable" in (res_corrupt.stderr + res_corrupt.stdout)
