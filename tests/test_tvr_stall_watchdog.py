"""TDD tests for H-TVR-6 stall watchdog, prefetcher timeout, and mid-epoch checkpointing/resume."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
import torch

from scripts import run_tvr_h6_continuation as h6
from scripts import train_tvr_vcmr_v4 as v4
from videntra.benchmarks.tvr.dataset import LengthBucketBatchSampler
from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4
from videntra.runtime.checkpointing import (
    atomic_torch_save,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
)
from videntra.runtime.hardware_profiles import ThermalAndReliabilityGuard, resolve_runtime_profile
from videntra.runtime.prefetcher import WindowsPinnedPrefetcher


def test_parse_progress_distinguishes_steps_from_heartbeat() -> None:
    from videntra.runtime.stall_watchdog import parse_progress_event

    # Real training step advances progress
    ev_step = parse_progress_event("  [ep 01 step 500/6494] total=12.1000 sec/step=0.250s")
    assert ev_step is not None
    assert ev_step.kind == "step"
    assert ev_step.epoch == 1
    assert ev_step.step == 500
    assert ev_step.total_steps == 6494

    # Epoch completion / eval lines advance progress
    ev_ep = parse_progress_event("[ep 01/6] loss=11.9 vram=3300MiB (eval skipped)")
    assert ev_ep is not None
    assert ev_ep.kind == "epoch"
    assert ev_ep.epoch == 1

    # Periodic mid-epoch checkpoint save counts as real progress
    ev_ckpt = parse_progress_event(
        "[CKPT_SAVED] type=mid_epoch ep=01 next_batch=2400/6494 global_step=800 path=latest_vcmr_v4.pt"
    )
    assert ev_ckpt is not None
    assert ev_ckpt.kind == "checkpoint"
    assert ev_ckpt.epoch == 1
    assert ev_ckpt.step == 2400
    assert ev_ckpt.total_steps == 6494

    # Bank load completion counts as milestone progress
    ev_bank = parse_progress_event("[TVRFeatureBank] loaded 17435 videos + 87175 queries in 150.3s")
    assert ev_bank is not None
    assert ev_bank.kind == "milestone"

    # Generic heartbeat / thermal / polling chatter must NOT count as progress
    assert parse_progress_event("[HEARTBEAT] alive=true gpu_util=0%") is None
    assert parse_progress_event("[ThermalGuard] paced_thermal 79.0C") is None
    assert parse_progress_event("still alive...") is None


def test_watchdog_kills_silent_hung_subprocess_and_writes_diagnostics(tmp_path: Path) -> None:
    from videntra.runtime.stall_watchdog import run_command_with_watchdog

    stall_json = tmp_path / "stall_status.json"
    log_file = tmp_path / "train.log"
    gpu_released = []

    def _fake_gpu_probe() -> dict[str, Any]:
        return {"memory_used_mib": 3381.0, "memory_total_mib": 6144.0, "gpu_util_pct": 0.0, "temp_c": 41.0}

    def _fake_gpu_release(timeout_sec: float = 10.0) -> dict[str, Any]:
        gpu_released.append(timeout_sec)
        return {"memory_used_mib": 0.0, "memory_total_mib": 6144.0, "active_compute_apps": []}

    child_code = (
        "import time\n"
        "print('  [ep 01 step 12/100] total=10.5000 sec/step=0.100s', flush=True)\n"
        "time.sleep(30)\n"
    )
    t0 = time.monotonic()
    res = run_command_with_watchdog(
        [sys.executable, "-u", "-c", child_code],
        cwd=tmp_path,
        log_path=log_file,
        stall_timeout_sec=1.0,
        poll_interval_sec=0.1,
        gpu_probe_fn=_fake_gpu_probe,
        gpu_release_fn=_fake_gpu_release,
        stall_status_path=stall_json,
    )
    elapsed = time.monotonic() - t0

    assert res.timed_out_stall is True
    assert res.early_stopped is False
    assert elapsed < 10.0
    assert gpu_released, "expected GPU release check after killing stalled child"
    assert stall_json.is_file()

    diag = json.loads(stall_json.read_text(encoding="utf-8"))
    assert diag["status"] == "STALLED_KILLED"
    assert diag["last_epoch"] == 1
    assert diag["last_step"] == 12
    assert diag["stall_elapsed_sec"] >= 1.0
    assert diag["gpu_snapshot"]["memory_used_mib"] == 3381.0
    assert diag["gpu_after_kill"]["memory_used_mib"] == 0.0
    assert diag["gpu_exit_clean"] is True
    assert "process_state" in diag


def test_watchdog_detects_heartbeat_without_step_progress(tmp_path: Path) -> None:
    from videntra.runtime.stall_watchdog import run_command_with_watchdog

    stall_json = tmp_path / "stall_hb.json"
    # Child emits heartbeats every 0.1s forever, never advancing step!
    child_code = (
        "import time\n"
        "print('  [ep 01 step 5/100] total=9.0000 sec/step=0.100s', flush=True)\n"
        "for i in range(200):\n"
        "    print(f'[HEARTBEAT] tick={i} alive=true', flush=True)\n"
        "    time.sleep(0.1)\n"
    )
    t0 = time.monotonic()
    res = run_command_with_watchdog(
        [sys.executable, "-u", "-c", child_code],
        cwd=tmp_path,
        stall_timeout_sec=1.0,
        poll_interval_sec=0.1,
        gpu_probe_fn=lambda: {"memory_used_mib": 100.0, "gpu_util_pct": 0.0, "temp_c": 40.0},
        gpu_release_fn=lambda timeout_sec=10.0: {"memory_used_mib": 0.0, "active_compute_apps": []},
        stall_status_path=stall_json,
    )
    elapsed = time.monotonic() - t0

    assert res.timed_out_stall is True
    assert elapsed < 10.0
    diag = json.loads(stall_json.read_text(encoding="utf-8"))
    assert diag["last_step"] == 5
    assert diag["heartbeat_lines_since_progress"] >= 3
    assert "tick=" in diag["last_output_line"]


def test_watchdog_passes_healthy_progressing_subprocess(tmp_path: Path) -> None:
    from videntra.runtime.stall_watchdog import run_command_with_watchdog

    child_code = (
        "import time\n"
        "for s in (1, 2, 3):\n"
        "    print(f'  [ep 01 step {s}/3] total=5.0000 sec/step=0.150s', flush=True)\n"
        "    time.sleep(0.15)\n"
        "print('[ep 01/1] loss=5.0000 vram=0MiB (eval skipped)', flush=True)\n"
    )
    res = run_command_with_watchdog(
        [sys.executable, "-u", "-c", child_code],
        cwd=tmp_path,
        stall_timeout_sec=2.0,
        poll_interval_sec=0.1,
        gpu_probe_fn=lambda: {"memory_used_mib": 0.0, "gpu_util_pct": 0.0, "temp_c": 40.0},
        gpu_release_fn=lambda timeout_sec=10.0: {"memory_used_mib": 0.0, "active_compute_apps": []},
    )
    assert res.timed_out_stall is False
    assert res.returncode == 0
    assert res.progress.last_step == 3
    assert res.progress.last_epoch == 1


def test_prefetcher_raises_timeout_on_stalled_source_instead_of_hanging() -> None:
    block_ev = threading.Event()

    def _hung_iter():
        yield {"id": 0, "x": torch.zeros(2)}
        block_ev.wait(timeout=10.0)

    pre = WindowsPinnedPrefetcher(
        _hung_iter(),
        device=torch.device("cpu"),
        prefetch_depth=1,
        get_timeout_sec=0.4,
    )
    t0 = time.monotonic()
    it = iter(pre)
    first = next(it)
    assert first["id"] == 0
    with pytest.raises(TimeoutError, match="timed out waiting for batch"):
        next(it)
    elapsed = time.monotonic() - t0
    block_ev.set()
    pre.close()
    assert elapsed < 5.0


def test_prefetcher_does_not_hang_when_worker_exception_hits_full_queue() -> None:
    def _error_after_two():
        yield {"id": 0}
        yield {"id": 1}
        raise ValueError("worker-boom-full-queue")

    pre = WindowsPinnedPrefetcher(
        _error_after_two(),
        device=torch.device("cpu"),
        prefetch_depth=1,
        get_timeout_sec=1.0,
    )
    with pytest.raises(ValueError, match="worker-boom-full-queue"):
        list(pre)


def test_thermal_guard_detects_stall_even_when_step_index_advances() -> None:
    prof = resolve_runtime_profile("eco", env={})
    now_t = [0.0]
    guard = ThermalAndReliabilityGuard(
        prof,
        gpu_probe=lambda: {"temp_c": 60.0, "power_w": 50.0, "vram_used_mib": 2000.0, "gpu_util_pct": 80.0},
        ram_probe=lambda: {"sys_ram_gib": 10.0, "proc_rss_gib": 2.0},
        sleep_fn=lambda _: None,
        clock_fn=lambda: now_t[0],
    )
    a1 = guard.check_step(step=1, loss_value=10.0)
    assert a1.status == "ok"

    # Simulate step 2 completing after 250s (> eco max_step_stall_sec=180s)
    now_t[0] = 250.0
    a2 = guard.check_step(step=2, loss_value=9.9)
    assert a2.status == "stop_stall"
    assert a2.should_checkpoint is True


def test_build_train_cmd_auto_resumes_incomplete_mid_epoch_ckpt(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    ckpt_path = out_dir / "latest_vcmr_v4.pt"

    # No checkpoint yet -> warm start from --init-weights-from
    cmd_init = h6.build_train_cmd(
        out_dir=out_dir,
        init_weights_ckpt=tmp_path / "base.pt",
        stall_timeout_sec=600.0,
        ckpt_every_sec=600.0,
        prefetch_timeout_sec=120.0,
        auto_resume=True,
    )
    assert "--init-weights-from" in cmd_init
    assert "--resume-ckpt" not in cmd_init
    assert "--ckpt-every-sec" in cmd_init
    assert "--prefetch-timeout-sec" in cmd_init

    # Save an in-progress mid-epoch checkpoint with full state -> MUST switch to --resume-ckpt
    payload = build_checkpoint_payload(
        epoch=1,
        model_state_dict={"w": torch.tensor([1.0])},
        opt_state_dict={"state": {}, "param_groups": []},
        sched_state_dict={"last_epoch": 5},
        scaler_state_dict=None,
        rng_state=capture_rng_state(),
        epoch_completed=False,
        next_batch_idx=12,
        run_status="in_progress",
        dataset_rng_state=random.Random(1).getstate(),
        sampler_state={"epoch": 1, "seed": 20261215, "batches_sha256": "deadbeef", "next_batch_idx": 12},
    )
    atomic_torch_save(payload, ckpt_path)

    cmd_resume = h6.build_train_cmd(
        out_dir=out_dir,
        init_weights_ckpt=tmp_path / "base.pt",
        stall_timeout_sec=600.0,
        ckpt_every_sec=300.0,
        prefetch_timeout_sec=90.0,
        auto_resume=True,
    )
    assert "--resume-ckpt" in cmd_resume
    assert "--init-weights-from" not in cmd_resume
    assert str(ckpt_path) in cmd_resume

    # Explicit --no-auto-resume forces warm start even if checkpoint exists
    cmd_no_res = h6.build_train_cmd(
        out_dir=out_dir,
        init_weights_ckpt=tmp_path / "base.pt",
        stall_timeout_sec=600.0,
        ckpt_every_sec=300.0,
        prefetch_timeout_sec=90.0,
        auto_resume=False,
    )
    assert "--init-weights-from" in cmd_no_res
    assert "--resume-ckpt" not in cmd_no_res


def _build_synthetic_tvr_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create tiny CPU-safe synthetic TVR data + mocks matching v4 train schema."""
    import json as _json

    rng = np.random.default_rng(7)
    train_rows = []
    for i in range(12):
        train_rows.append(
            {
                "desc_id": 100 + i,
                "vid_name": f"show_tr_{i:02d}",
                "desc": f"train query {i}",
                "ts": [0.0, 3.0],
                "duration": 12.0,
                "type": "vt" if i % 2 == 0 else "v",
            }
        )
    eval_rows = [
        {
            "desc_id": 900 + i,
            "vid_name": f"show_dv_{i:02d}",
            "desc": f"dev query {i}",
            "ts": [0.0, 3.0],
            "duration": 12.0,
            "type": "v",
        }
        for i in range(2)
    ]
    tr_jsonl = tmp_path / "tvr_train_sub.jsonl"
    dv_jsonl = tmp_path / "tvr_dev.jsonl"
    tr_jsonl.write_text("\n".join(_json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    dv_jsonl.write_text("\n".join(_json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    v2d = {
        "val": {
            r["vid_name"]: [12.0, idx]
            for idx, r in enumerate(eval_rows)
        }
    }
    v2d_path = tmp_path / "tvr_dev_video2dur_idx.json"
    v2d_path.write_text(_json.dumps(v2d), encoding="utf-8")

    negs = {
        str(r["desc_id"]): [f"show_tr_{j:02d}" for j in range(12) if j != i]
        for i, r in enumerate(train_rows)
    }
    negs_path = tmp_path / "tvr_train_sub_negs.json"
    negs_path.write_text(_json.dumps(negs), encoding="utf-8")

    vr_top = {
        "ens_bm25": {
            str(r["desc_id"]): [[r2["vid_name"], 1.0 - 0.1 * j] for j, r2 in enumerate(eval_rows)]
            for r in eval_rows
        }
    }
    vr_path = tmp_path / "tvr_dev_vr_top100.json"
    vr_path.write_text(_json.dumps(vr_top), encoding="utf-8")

    return tr_jsonl, dv_jsonl, v2d_path, negs_path


def test_train_v4_periodic_mid_epoch_ckpt_and_resume_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --ckpt-every-sec writes atomic mid-epoch ckpt and --resume-ckpt matches continuous run."""
    tr_jsonl, dv_jsonl, v2d_path, negs_path = _build_synthetic_tvr_workspace(tmp_path)
    vr_path = tmp_path / "tvr_dev_vr_top100.json"

    # Patch split guard & lightweight in-memory TVRFeatureBank (CPU-only, tiny dims)
    monkeypatch.setattr(v4, "validate_v4_run_paths", lambda **kwargs: None)

    class _FakeBank:
        def __init__(self, *, feature_root: Any, video_names: Any, desc_ids: Any, **kwargs: Any) -> None:
            r = np.random.default_rng(123)
            self.vis_feats = {vn: r.standard_normal((6, 4352)).astype(np.float16) * 0.05 for vn in video_names}
            self.sub_feats = {vn: r.standard_normal((6, 768)).astype(np.float16) * 0.05 for vn in video_names}
            self.query_feats = {int(did): r.standard_normal((5, 768)).astype(np.float16) * 0.05 for did in desc_ids}

    monkeypatch.setattr(v4, "TVRFeatureBank", _FakeBank)

    common_args = [
        "--train-jsonl", str(tr_jsonl),
        "--eval-jsonl", str(dv_jsonl),
        "--v2d-json", str(v2d_path),
        "--vr-top100-path", str(vr_path),
        "--train-negs-path", str(negs_path),
        "--epochs", "1",
        "--eval-every", "1",
        "--batch-size", "2",
        "--long-batch-size", "2",
        "--grad-accum", "2",
        "--n-neg", "1",
        "--d-model", "32",
        "--nhead", "4",
        "--win-size", "3",
        "--vlad-clusters", "2",
        "--gru-layers", "1",
        "--max-v-len", "6",
        "--max-pred-l", "4",
        "--lr", "1e-3",
        "--seed", "42",
        "--device", "cpu",
        "--runtime-profile", "eco",
    ]

    # 1) Continuous baseline (1 epoch = 6 batches = 3 optimizer steps)
    out_full = tmp_path / "out_full"
    v4.main(common_args + ["--out-dir", str(out_full), "--ckpt-every-sec", "0"])
    ck_full = load_resume_checkpoint(out_full / "latest_vcmr_v4.pt", map_location="cpu")
    assert ck_full is not None
    assert ck_full["epoch_completed"] is True
    assert ck_full["global_step"] == 3

    # 2) Run with tiny --ckpt-every-sec to force atomic mid-epoch checkpoint saving during epoch 1
    out_periodic = tmp_path / "out_periodic"
    v4.main(
        common_args + ["--out-dir", str(out_periodic), "--ckpt-every-sec", "0.001", "--max-steps", "4"]
    )
    mid_ckpt_path = out_periodic / "latest_vcmr_v4.pt"
    ck_mid = load_resume_checkpoint(mid_ckpt_path, map_location="cpu")
    assert ck_mid is not None
    assert ck_mid["epoch_completed"] is False
    assert ck_mid["next_batch_idx"] == 4
    assert ck_mid["run_status"] in ("in_progress", "stopped_mid_epoch")
    assert "dataset_rng_state" in ck_mid
    assert "sampler_state" in ck_mid

    # 3) Resume from mid-epoch checkpoint to finish epoch 1 -> weights must match continuous run!
    out_resumed = tmp_path / "out_resumed"
    v4.main(
        common_args
        + [
            "--out-dir", str(out_resumed),
            "--resume-ckpt", str(mid_ckpt_path),
            "--ckpt-every-sec", "0",
        ]
    )
    ck_resumed = load_resume_checkpoint(out_resumed / "latest_vcmr_v4.pt", map_location="cpu")
    assert ck_resumed is not None
    assert ck_resumed["epoch_completed"] is True
    assert ck_resumed["global_step"] == ck_full["global_step"]

    for name, t_full in ck_full["model_state_dict"].items():
        t_res = ck_resumed["model_state_dict"][name]
        assert torch.allclose(t_full.float(), t_res.float(), atol=1e-4, rtol=1e-4), f"mismatch on {name}"
