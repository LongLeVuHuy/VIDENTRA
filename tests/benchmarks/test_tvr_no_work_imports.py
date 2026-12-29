"""TDD tests for TVR core migration (zero `work` imports in src/videntra/) and mid-epoch checkpointing."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from videntra.runtime.checkpointing import (
    build_checkpoint_payload,
    capture_rng_state,
    validate_full_state_resume_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_VIDENTRA = REPO_ROOT / "src" / "videntra"


def _find_work_imports(root: Path) -> list[str]:
    offenders: list[str] = []
    for py_file in sorted(root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "work" or alias.name.startswith("work."):
                        offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "work" or mod.startswith("work."):
                    offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: from {mod} import ...")
    return offenders


def test_no_work_imports_in_src_videntra() -> None:
    offenders = _find_work_imports(SRC_VIDENTRA)
    assert offenders == [], f"Forbidden `work` imports found in src/videntra/: {offenders}"


def test_smoke_import_tvr_modules_with_work_blocked(tmp_path: Path) -> None:
    code = f"""
import importlib
import importlib.abc
import sys

class _BlockWorkFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "work" or fullname.startswith("work."):
            raise ImportError(f"Blocked import of {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockWorkFinder())
sys.path = [p for p in sys.path if "work" not in p.replace("\\\\", "/").lower()]
sys.path.insert(0, r"{REPO_ROOT / 'src'}")

for mod_name in (
    "videntra.benchmarks.tvr.common",
    "videntra.benchmarks.tvr.dataset",
    "videntra.benchmarks.tvr.model_vcmr_v3",
    "videntra.benchmarks.tvr.postprocess_vcmr",
):
    mod = importlib.import_module(mod_name)
    assert mod is not None
print("IMPORT_OK")
"""
    res = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "IMPORT_OK" in res.stdout


def test_tvr_common_and_dataset_parity_with_originals(tmp_path: Path) -> None:
    work_dir = REPO_ROOT / "work" / "external_benchmarks" / "tvr_videntra"
    if not work_dir.exists():
        pytest.skip("Original work/external_benchmarks/tvr_videntra/ not present")

    from videntra.benchmarks.tvr import common as new_common
    from videntra.benchmarks.tvr import dataset as new_ds
    from work.external_benchmarks.tvr_videntra import dataset as old_ds
    from work.external_benchmarks.tvr_videntra import model_vcmr as old_m2
    from work.external_benchmarks.tvr_videntra import train_vcmr_stage2 as old_s2
    from work.external_benchmarks.tvr_videntra import train_vcmr_stage2_v2 as old_s2v2
    from work.external_benchmarks.tvr_videntra import train_vr_stage1 as old_vr1

    # Default paths must resolve identically
    assert new_ds.DEFAULT_TVR_FEATURE_ROOT == old_ds.DEFAULT_TVR_FEATURE_ROOT
    assert new_ds.DEFAULT_TVR_DEV_DIR == old_ds.DEFAULT_TVR_DEV_DIR

    # sha256_file parity
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"videntra-tvr-parity-check" * 100)
    expected_sha = hashlib.sha256(sample_file.read_bytes()).hexdigest()
    assert new_common.sha256_file(sample_file) == expected_sha == old_s2.sha256_file(sample_file)

    # _l2_normalize_fp16 and _pad_seq_fp16 parity
    rng = np.random.default_rng(7)
    arr = rng.normal(size=(5, 8)).astype(np.float32)
    np.testing.assert_array_equal(new_ds._l2_normalize_fp16(arr), old_ds._l2_normalize_fp16(arr))
    empty = np.zeros((0, 8), dtype=np.float32)
    np.testing.assert_array_equal(new_ds._l2_normalize_fp16(empty), old_ds._l2_normalize_fp16(empty))

    p_new, m_new = new_ds._pad_seq_fp16(arr.astype(np.float16), max_len=10, dim=8)
    p_old, m_old = old_ds._pad_seq_fp16(arr.astype(np.float16), max_len=10, dim=8)
    assert torch.equal(p_new, p_old)
    assert torch.equal(m_new, m_old)

    # _AttentivePool parity (including all-False mask safety)
    torch.manual_seed(11)
    ap_old = old_m2._AttentivePool(16)
    ap_new = new_common._AttentivePool(16)
    ap_new.load_state_dict(ap_old.state_dict())
    x = torch.randn(3, 7, 16)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
            [False, False, False, False, False, False, False],
        ]
    )
    assert torch.allclose(ap_new(x, mask), ap_old(x, mask), atol=1e-6)
    assert torch.isfinite(ap_new(x, mask)).all()

    # _ConvSEBlock parity
    torch.manual_seed(17)
    cs_old = old_m2._ConvSEBlock(16, kernel_size=5, dropout=0.0).eval()
    cs_new = new_common._ConvSEBlock(16, kernel_size=5, dropout=0.0).eval()
    cs_new.load_state_dict(cs_old.state_dict())
    assert torch.allclose(cs_new(x, mask), cs_old(x, mask), atol=1e-6)

    # _build_soft_gaussian_targets parity (soft=True and soft=False)
    idx_pos = torch.tensor([0, 3, 6], dtype=torch.long)
    pos_mask = torch.ones((3, 10), dtype=torch.bool)
    pos_mask[2, 8:] = False
    for soft in (True, False):
        t_new = new_common._build_soft_gaussian_targets(idx_pos, pos_mask, m_cand=3, sigma=0.5, soft=soft)
        t_old = old_s2._build_soft_gaussian_targets(idx_pos, pos_mask, m_cand=3, sigma=0.5, soft=soft)
        assert torch.allclose(t_new, t_old, atol=1e-7)

    # Dual-softmax, QB-norm, VR metrics parity
    sim = rng.normal(size=(12, 6))
    sim_qb = rng.normal(size=(20, 6))
    np.testing.assert_allclose(
        new_common.apply_dual_softmax_np(sim, tau_col=0.07),
        old_vr1.apply_dual_softmax_np(sim, tau_col=0.07),
        rtol=0,
        atol=1e-12,
    )
    for k_qb in (1, 5):
        np.testing.assert_allclose(
            new_common.apply_train_qbnorm_np(sim, sim_qb, k_qb=k_qb, beta=15.0),
            old_vr1.apply_train_qbnorm_np(sim, sim_qb, k_qb=k_qb, beta=15.0),
            rtol=0,
            atol=1e-12,
        )
    vids = [f"v{i}" for i in range(6)]
    qtypes = ["v", "t", "vt"]
    rows = [{"vid_name": vids[i % 6], "type": qtypes[i % 3]} for i in range(12)]
    assert new_common.compute_vr_metrics(sim, rows, vids) == old_vr1.compute_vr_metrics(sim, rows, vids)

    # UniqueVideoBatchSampler parity
    uv_rows = [
        {"vid_name": f"friends_s01e01_seg0{i // 2}"} if i % 3 else {"vid_name": f"s04e0{i % 5}_seg01"}
        for i in range(180)
    ]
    u_new = new_ds.UniqueVideoBatchSampler(uv_rows, batch_size=32, seed=42, same_show_prob=0.5)
    u_old = old_ds.UniqueVideoBatchSampler(uv_rows, batch_size=32, seed=42, same_show_prob=0.5)
    u_new.set_epoch(2)
    u_old.set_epoch(2)
    assert list(u_new) == list(u_old)

    # LengthBucketBatchSampler exact full-epoch parity vs original
    class _StubBank:
        def __init__(self) -> None:
            self.vis_feats = {f"v{i}": np.empty((10 + (i * 7) % 85, 4), dtype=np.float16) for i in range(60)}

    lb_rows = [{"vid_name": f"v{i}"} for i in range(60)]
    bank = _StubBank()
    lb_new = new_ds.LengthBucketBatchSampler(lb_rows, bank, batch_size=8, long_batch_size=4, seed=123)
    lb_old = old_s2v2.LengthBucketBatchSampler(lb_rows, bank, batch_size=8, long_batch_size=4, seed=123)
    for ep in (0, 1, 3):
        lb_new.set_epoch(ep)
        lb_old.set_epoch(ep)
        assert list(lb_new) == list(lb_old)
        assert lb_new.total_batches == len(lb_old)


def test_length_bucket_sampler_start_batch_idx_and_sha256() -> None:
    from videntra.benchmarks.tvr.dataset import LengthBucketBatchSampler

    class _StubBank:
        def __init__(self) -> None:
            self.vis_feats = {f"v{i}": np.empty((8 + (i * 5) % 90, 2), dtype=np.float16) for i in range(53)}

    rows = [{"vid_name": f"v{i}"} for i in range(53)]
    bank = _StubBank()

    full = LengthBucketBatchSampler(rows, bank, batch_size=7, long_batch_size=3, seed=99)
    full.set_epoch(2)
    full_batches = list(full)
    expected_sha = hashlib.sha256(json.dumps(full_batches, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert full.total_batches == len(full_batches)
    assert full.batches_sha256 == expected_sha
    assert len(full) == len(full_batches)

    # Deterministic across instances
    other = LengthBucketBatchSampler(rows, bank, batch_size=7, long_batch_size=3, seed=99)
    other.set_epoch(2)
    assert other.batches_sha256 == full.batches_sha256

    # Resume slice parity at k=0, k=3, k=last
    for k in (0, 3, len(full_batches)):
        resumed = LengthBucketBatchSampler(rows, bank, batch_size=7, long_batch_size=3, seed=99)
        resumed.set_epoch(2)
        resumed.start_batch_idx = k
        assert resumed.total_batches == len(full_batches)
        assert resumed.batches_sha256 == full.batches_sha256
        assert list(resumed) == full_batches[k:]
        assert len(resumed) == len(full_batches) - k

    # Out-of-range start_batch_idx rejected
    with pytest.raises(ValueError, match="start_batch_idx"):
        full.start_batch_idx = -1
    with pytest.raises(ValueError, match="start_batch_idx"):
        full.start_batch_idx = len(full_batches) + 1

    # __init__ start_batch_idx parameter works for epoch 0
    ep0_full = list(LengthBucketBatchSampler(rows, bank, batch_size=7, long_batch_size=3, seed=99))
    ep0_slice = LengthBucketBatchSampler(rows, bank, batch_size=7, long_batch_size=3, seed=99, start_batch_idx=2)
    assert ep0_slice.total_batches == len(ep0_full)
    assert list(ep0_slice) == ep0_full[2:]


def test_checkpoint_mid_epoch_fields_and_full_state_validation() -> None:
    ds_rng = random.Random(777)
    _ = ds_rng.random()
    ds_state = ds_rng.getstate()

    base_kwargs = dict(
        epoch=3,
        model_state_dict={"w": torch.tensor([1.0])},
        opt_state_dict={"state": {}, "param_groups": []},
        sched_state_dict={"last_epoch": 100},
        scaler_state_dict={"scale": 65536.0},
        global_step=100,
        args={"batch_size": 12, "long_batch_size": 6, "grad_accum": 3, "seed": 42},
        hashes={"trainer": "a" * 64, "train_jsonl": "b" * 64},
        rng_state=capture_rng_state(),
    )

    # Completed default payload
    done_ck = build_checkpoint_payload(**base_kwargs)
    assert done_ck["epoch_completed"] is True
    assert done_ck["next_batch_idx"] == 0
    assert done_ck["run_status"] == "completed"
    validate_full_state_resume_payload(
        done_ck,
        require_scaler=True,
        expected_args={"batch_size": 12, "long_batch_size": 6, "grad_accum": 3, "seed": 42},
        expected_hashes={"trainer": "a" * 64, "train_jsonl": "b" * 64},
    )

    # Mid-epoch payload
    mid_ck = build_checkpoint_payload(
        **base_kwargs,
        epoch_completed=False,
        next_batch_idx=15,
        run_status="stopped_mid_epoch",
        dataset_rng_state=ds_state,
        sampler_state={"epoch": 3, "seed": 42, "batches_sha256": "c" * 64, "next_batch_idx": 15},
        partial_loss_sums={"total": 12.5, "bnd": 8.0},
        partial_n_steps=15,
        skipped_overflow_steps=2,
        warm_start_from="prev_best.pt",
        warm_start_sha256="d" * 64,
    )
    assert mid_ck["epoch_completed"] is False
    assert mid_ck["next_batch_idx"] == 15
    assert mid_ck["run_status"] == "stopped_mid_epoch"
    assert mid_ck["dataset_rng_state"] == ds_state
    assert mid_ck["sampler_state"]["batches_sha256"] == "c" * 64
    assert mid_ck["partial_loss_sums"] == {"total": 12.5, "bnd": 8.0}
    assert mid_ck["partial_n_steps"] == 15
    assert mid_ck["skipped_overflow_steps"] == 2
    assert mid_ck["warm_start_from"] == "prev_best.pt"
    assert mid_ck["warm_start_sha256"] == "d" * 64
    validate_full_state_resume_payload(mid_ck, require_scaler=True)

    # Reject invalid run_status
    with pytest.raises(ValueError, match="run_status"):
        build_checkpoint_payload(**base_kwargs, run_status="bogus")

    # Reject weights-only checkpoint missing opt/sched/rng
    weights_only = {"epoch": 5, "model_state_dict": {"w": torch.tensor([1.0])}}
    with pytest.raises(ValueError, match="opt_state_dict"):
        validate_full_state_resume_payload(weights_only)

    # Reject missing scaler when require_scaler=True
    no_scaler = dict(done_ck)
    no_scaler.pop("scaler_state_dict")
    validate_full_state_resume_payload(no_scaler, require_scaler=False)
    with pytest.raises(ValueError, match="scaler_state_dict"):
        validate_full_state_resume_payload(no_scaler, require_scaler=True)

    # Reject mid-epoch checkpoint missing dataset_rng_state or sampler_state
    mid_no_ds = dict(mid_ck)
    mid_no_ds.pop("dataset_rng_state")
    with pytest.raises(ValueError, match="dataset_rng_state"):
        validate_full_state_resume_payload(mid_no_ds)

    mid_no_sampler = dict(mid_ck)
    mid_no_sampler.pop("sampler_state")
    with pytest.raises(ValueError, match="sampler_state"):
        validate_full_state_resume_payload(mid_no_sampler)

    # Reject config mismatch
    with pytest.raises(ValueError, match="grad_accum"):
        validate_full_state_resume_payload(done_ck, expected_args={"batch_size": 12, "grad_accum": 2})

    # Reject hash mismatch unless explicitly allowed
    with pytest.raises(ValueError, match="trainer"):
        validate_full_state_resume_payload(
            done_ck, expected_hashes={"trainer": "f" * 64, "train_jsonl": "b" * 64}
        )
    validate_full_state_resume_payload(
        done_ck,
        expected_hashes={"trainer": "f" * 64, "train_jsonl": "b" * 64},
        allow_hash_mismatch_keys=("trainer",),
    )
    # Still rejects non-allowed hash mismatch
    with pytest.raises(ValueError, match="train_jsonl"):
        validate_full_state_resume_payload(
            done_ck,
            expected_hashes={"trainer": "f" * 64, "train_jsonl": "e" * 64},
            allow_hash_mismatch_keys=("trainer",),
        )
