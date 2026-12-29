"""CPU-safe unit tests for Sustainable Runtime Profiles, Telemetry Profiler, and Windows Prefetcher."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import pytest
import torch
import torch.nn.functional as F


def test_resolve_runtime_profiles_defaults_and_env_overrides() -> None:
    from videntra.runtime.hardware_profiles import resolve_runtime_profile

    p_def = resolve_runtime_profile(env={})
    assert p_def.name == "balanced"
    assert p_def.cpu_threads == 4
    assert p_def.temp_soft_c == 82.0
    assert p_def.temp_hard_c == 87.0

    p_eco = resolve_runtime_profile("eco", env={})
    assert p_eco.name == "eco"
    assert p_eco.cpu_threads == 2
    assert p_eco.temp_soft_c == 77.0
    assert p_eco.temp_hard_c == 83.0
    assert p_eco.vram_cap_mib == 3800

    p_perf = resolve_runtime_profile("performance", env={})
    assert p_perf.name == "performance"
    assert p_perf.cpu_threads == 6
    assert p_perf.interop_threads == 2

    # Env vars override preset; explicit overrides beat env vars
    p_ovr = resolve_runtime_profile(
        env={
            "VIDENTRA_RUNTIME_PROFILE": "eco",
            "VIDENTRA_CPU_THREADS": "3",
            "VIDENTRA_TEMP_SOFT_C": "78",
        },
        overrides={"cpu_threads": 5, "allow_tf32": False},
    )
    assert p_ovr.name == "eco"
    assert p_ovr.cpu_threads == 5
    assert p_ovr.temp_soft_c == 78.0
    assert p_ovr.allow_tf32 is False

    # Validation errors on bad profile or invalid thermal bounds
    with pytest.raises(ValueError, match="Unknown runtime profile"):
        resolve_runtime_profile("turbo", env={})
    with pytest.raises(ValueError, match="temp_resume_c < temp_soft_c < temp_hard_c"):
        resolve_runtime_profile("eco", env={"VIDENTRA_TEMP_SOFT_C": "85", "VIDENTRA_TEMP_HARD_C": "83"})


def test_apply_runtime_profile_sets_threads_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from videntra.runtime.hardware_profiles import apply_runtime_profile, build_adamw_kwargs, resolve_runtime_profile

    orig_threads = torch.get_num_threads()
    try:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            monkeypatch.delenv(k, raising=False)

        prof = resolve_runtime_profile("eco", env={})
        receipt1 = apply_runtime_profile(prof, set_env_vars=True)
        # Calling repeatedly must not crash even if PyTorch rejects interop re-set
        receipt2 = apply_runtime_profile(prof, set_env_vars=True)

        assert torch.get_num_threads() == 2
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "2"
        assert receipt1["cpu_threads"] == 2
        assert receipt2["profile"]["name"] == "eco"

        assert build_adamw_kwargs(prof, is_cuda=False) == {}
    finally:
        torch.set_num_threads(orig_threads)


def test_thermal_guard_soft_pacing_and_hard_stop() -> None:
    from videntra.runtime.hardware_profiles import ThermalAndReliabilityGuard, resolve_runtime_profile

    prof = resolve_runtime_profile("eco", env={})  # poll=15s, soft=77, hard=83, max_hits=3
    now_t = [0.0]
    sleeps: list[float] = []
    probes = [
        {"temp_c": 70.0, "power_w": 75.0, "vram_used_mib": 2500.0, "gpu_util_pct": 60.0},
        {"temp_c": 79.0, "power_w": 82.0, "vram_used_mib": 2600.0, "gpu_util_pct": 65.0},
        {"temp_c": 84.0, "power_w": 85.0, "vram_used_mib": 3900.0, "gpu_util_pct": 70.0},  # hit 1 + vram warn
        {"temp_c": 84.5, "power_w": 86.0, "vram_used_mib": 2800.0, "gpu_util_pct": 70.0},  # hit 2
        {"temp_c": 85.0, "power_w": 86.0, "vram_used_mib": 2800.0, "gpu_util_pct": 70.0},  # hit 3 -> stop_thermal
    ]
    probe_idx = [0]

    def fake_gpu() -> dict[str, float]:
        item = probes[min(probe_idx[0], len(probes) - 1)]
        probe_idx[0] += 1
        return item

    def fake_ram() -> dict[str, float]:
        return {"sys_ram_gib": 12.0, "proc_rss_gib": 4.0}

    guard = ThermalAndReliabilityGuard(
        prof,
        gpu_probe=fake_gpu,
        ram_probe=fake_ram,
        sleep_fn=lambda s: sleeps.append(float(s)),
        clock_fn=lambda: now_t[0],
    )

    # Step 1 at t=0 -> polls probe[0] (70C -> ok)
    a1 = guard.check_step(step=1, loss_value=10.5)
    assert a1.status == "ok" and probe_idx[0] == 1

    # Step 2 at t=5 (< poll=15s) -> must NOT poll GPU!
    now_t[0] = 5.0
    a2 = guard.check_step(step=2, loss_value=10.4)
    assert a2.status == "ok" and probe_idx[0] == 1

    # Step 3 at t=16 -> polls probe[1] (79C >= 77C soft) -> soft cooldown
    now_t[0] = 16.0
    a3 = guard.check_step(step=3, loss_value=10.3)
    assert a3.status == "paced_thermal"
    assert sleeps[-1] == pytest.approx(prof.soft_cooldown_sec)

    # Hard hits 1, 2, 3
    now_t[0] = 32.0
    a4 = guard.check_step(step=4, loss_value=10.2)
    assert a4.status == "paced_thermal"
    assert a4.memory_pressure is True  # 3900 > 3800 eco cap

    now_t[0] = 48.0
    a5 = guard.check_step(step=5, loss_value=10.1)
    assert a5.status == "paced_thermal"

    now_t[0] = 64.0
    a6 = guard.check_step(step=6, loss_value=10.0)
    assert a6.status == "stop_thermal"
    assert a6.should_checkpoint is True

    # NaN loss triggers immediate abort_nan regardless of poll interval
    now_t[0] = 65.0
    a_nan = guard.check_step(step=7, loss_value=float("nan"))
    assert a_nan.status == "abort_nan"
    assert a_nan.should_checkpoint is True

    summary = guard.summary()
    assert summary["poll_count"] == 5
    assert summary["soft_pace_count"] == 1
    assert summary["hard_pause_count"] == 3
    assert summary["max_temp_c"] == 85.0


def test_phase_timer_excludes_warmup_and_computes_percentiles() -> None:
    from videntra.runtime.telemetry_profiler import PhaseTimer

    timer = PhaseTimer(use_cuda=False, warmup_steps=2)
    for step in range(6):
        sleep_s = 0.05 if step < 2 else 0.005  # huge spike during warmup must be excluded!
        with timer.phase("fwd_loss", step=step):
            time.sleep(sleep_s)
        with timer.phase("opt", step=step):
            time.sleep(0.002)

    summary = timer.summary()
    assert summary["warmup_steps"] == 2
    assert summary["phases"]["fwd_loss"]["count"] == 4
    assert summary["phases"]["opt"]["count"] == 4
    assert summary["phases"]["fwd_loss"]["p50_ms"] < 25.0
    assert summary["phases"]["fwd_loss"]["p95_ms"] >= summary["phases"]["fwd_loss"]["p50_ms"]
    total_share = summary["phases"]["fwd_loss"]["share_pct"] + summary["phases"]["opt"]["share_pct"]
    assert total_share == pytest.approx(100.0, abs=0.2)


def test_telemetry_sampler_and_receipt_comparator(tmp_path: Path) -> None:
    from videntra.runtime.telemetry_profiler import (
        HardwareTelemetrySampler,
        compare_benchmark_receipts,
        write_benchmark_receipt,
    )

    with HardwareTelemetrySampler(
        interval_sec=0.02,
        gpu_probe=lambda: {"gpu_util_pct": 80.0, "vram_used_mib": 3000.0, "temp_c": 78.0, "power_w": 80.0},
        ram_probe=lambda: {"sys_cpu_pct": 30.0, "proc_cpu_pct": 20.0, "sys_ram_gib": 14.0, "proc_rss_gib": 6.0},
    ) as sampler:
        time.sleep(0.09)

    base = sampler.summary(measured_steps=100, elapsed_sec=40.0)
    assert base["n_samples"] >= 2
    assert base["sec_per_step"] == pytest.approx(0.4, abs=1e-4)
    assert base["energy_joules_per_step"] == pytest.approx(32.0, abs=0.5)
    assert base["vram_peak_mib"] == pytest.approx(3000.0)

    cand_good = dict(base, sec_per_step=0.2, steps_per_sec=5.0, energy_joules_per_step=16.0, final_loss=10.0005)
    base_loss = dict(base, final_loss=10.0000)
    cmp_pass = compare_benchmark_receipts(base_loss, cand_good, max_loss_delta=1e-3)
    assert cmp_pass["speedup_x"] == pytest.approx(2.0)
    assert cmp_pass["loss_parity_ok"] is True
    assert cmp_pass["verdict"] == "PASS"

    cand_bad_loss = dict(cand_good, final_loss=10.05)
    cmp_fail = compare_benchmark_receipts(base_loss, cand_bad_loss, max_loss_delta=1e-3)
    assert cmp_fail["loss_parity_ok"] is False
    assert cmp_fail["verdict"] == "FAIL_PARITY"

    out_json = write_benchmark_receipt(tmp_path / "receipt.json", {"summary": base, "cmp": cmp_pass})
    assert out_json.exists()


def test_windows_pinned_prefetcher_order_early_break_and_exception() -> None:
    from videntra.runtime.prefetcher import WindowsPinnedPrefetcher

    batches = [{"id": i, "x": torch.full((2, 3), float(i))} for i in range(10)]
    pre = WindowsPinnedPrefetcher(batches, device=torch.device("cpu"), prefetch_depth=2)
    out_ids = [b["id"] for b in pre]
    assert out_ids == list(range(10))

    # Early break must cleanly terminate background thread (no thread leak)
    before_threads = threading.active_count()
    pre_early = WindowsPinnedPrefetcher(batches, device=torch.device("cpu"), prefetch_depth=2)
    for b in pre_early:
        if b["id"] == 2:
            break
    pre_early.close()
    time.sleep(0.05)
    assert threading.active_count() <= before_threads

    # Exception propagation from underlying iterator
    def _failing_iter():
        yield {"x": torch.ones(2)}
        raise RuntimeError("boom-in-loader")

    pre_err = WindowsPinnedPrefetcher(_failing_iter(), device=torch.device("cpu"), prefetch_depth=2)
    with pytest.raises(RuntimeError, match="boom-in-loader"):
        list(pre_err)


def test_branchless_shared_norm_ce_parity_spec() -> None:
    """Verify P0-1 branchless masked CE matches legacy `eff_rows` branching within < 1e-6."""
    torch.manual_seed(9)
    bs, n_cls = 6, 30
    logits = torch.randn((bs, n_cls), dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, n_cls, (bs,), dtype=torch.long)

    def _legacy_ce(lg: torch.Tensor, tgt: torch.Tensor, eff_rows: torch.Tensor) -> torch.Tensor:
        if not bool(eff_rows.any()):
            return lg.sum() * 0.0
        return F.cross_entropy(lg[eff_rows], tgt[eff_rows])

    def _branchless_ce(lg: torch.Tensor, tgt: torch.Tensor, eff_rows: torch.Tensor) -> torch.Tensor:
        per_row = F.cross_entropy(lg, tgt, reduction="none")
        mask_f = eff_rows.to(dtype=per_row.dtype)
        denom = mask_f.sum().clamp(min=1.0)
        return (per_row * mask_f).sum() / denom

    cases = [
        torch.ones((bs,), dtype=torch.bool),
        torch.tensor([True, False, False, False, False, False], dtype=torch.bool),
        torch.tensor([False, True, False, True, True, False], dtype=torch.bool),
        torch.zeros((bs,), dtype=torch.bool),
    ]
    for mask in cases:
        l_ref = _legacy_ce(logits, targets, mask)
        l_new = _branchless_ce(logits, targets, mask)
        assert float((l_ref - l_new).abs().item()) < 1e-6

        g_ref = torch.autograd.grad(l_ref, logits, retain_graph=True)[0]
        g_new = torch.autograd.grad(l_new, logits, retain_graph=True)[0]
        assert float((g_ref - g_new).abs().max().item()) < 1e-6


def test_default_ram_probe_tracks_process_cpu_and_benchmark_runner_synthetic(tmp_path: Path) -> None:
    import argparse
    import json
    from scripts.benchmark_hardware_optimizations import run_microbenchmark
    from videntra.runtime.hardware_profiles import default_ram_probe

    # Prime + exercise cached psutil.Process probe
    _ = default_ram_probe()
    _ = sum(i * i for i in range(50_000))
    m2 = default_ram_probe()
    assert m2["proc_rss_gib"] > 0.0
    assert m2["proc_cpu_pct"] >= 0.0

    base_receipt = tmp_path / "base.json"
    prof_receipt = tmp_path / "prof.json"
    base_args = argparse.Namespace(
        workload="synthetic",
        mode="baseline",
        profile="eco",
        amp_dtype="fp16",
        warmup_steps=2,
        measure_steps=6,
        batch_size=12,
        long_batch_size=6,
        grad_accum=3,
        n_neg=8,
        dev_dir=None,
        feature_root=None,
        train_negs_path=None,
        trials=1,
        seed=20261215,
        device="cpu",
        synthetic_cpu=True,
        compare_against=None,
        out_receipt=base_receipt,
    )
    base_out = run_microbenchmark(base_args)
    assert base_out["workload"] == "synthetic"
    assert base_receipt.exists()

    prof_args = argparse.Namespace(**vars(base_args))
    prof_args.mode = "profiled"
    prof_args.compare_against = base_receipt
    prof_args.out_receipt = prof_receipt
    prof_out = run_microbenchmark(prof_args)
    assert prof_receipt.exists()
    loaded = json.loads(prof_receipt.read_text(encoding="utf-8"))
    assert loaded["comparison"]["loss_parity_ok"] is True
    assert loaded["summary"]["measured_steps"] == 6
