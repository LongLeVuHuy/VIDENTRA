"""TDD tests for P0-1 (split isolation) and P0-2 (final-eval-once guard).

All tests use temporary fixtures in `tmp_path` and never touch real `tvr_val`
or write final guard state files outside `tmp_path`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pytest


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_fixture_registry(tmp_path: Path) -> tuple[dict[str, Path], Any]:
    """Create synthetic split files + trusted SHA256SUMS/split_receipt inside tmp_path."""
    from videntra.benchmarks.protocol_guard import load_trusted_split_registry

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    # Deliberately unparseable content for label-isolation spy tests:
    # if anything tries json.loads() on these files, it will explode immediately.
    raw_contents = {
        "tvr_train_sub": b'{"desc_id": 1, "vid_name": "sub_v1"}\n',
        "tvr_train_release": b'{"desc_id": 2, "vid_name": "tr_v1"}\n',
        "tvr_dev": b'{"desc_id": 3, "vid_name": "dev_v1"}\n',
        "tvr_val_release": b'{"desc_id": 4, "vid_name": "val_v1"}\n',
        "tvr_test_public_release": b'{"desc_id": 5, "vid_name": "test_v1"}\n',
    }
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for name, body in raw_contents.items():
        p = splits_dir / f"{name}.jsonl"
        p.write_bytes(body)
        paths[name] = p
        hashes[name] = _sha256_bytes(body)

    lock_file = lock_dir / "track2_vcmr_tvr_val.lock.json"
    lock_bytes = b'{"track_id":"track2_vcmr_tvr_val","expected_queries":10895}\n'
    lock_file.write_bytes(lock_bytes)
    lock_sha = _sha256_bytes(lock_bytes)
    paths["lock_file"] = lock_file

    sha256sums_path = lock_dir / "SHA256SUMS.json"
    sha256sums_path.write_text(
        json.dumps(
            {
                "protocol_locks": {
                    "track2_vcmr_tvr_val.lock.json": {
                        "path": str(lock_file),
                        "sha256": lock_sha,
                    }
                },
                "track2_tvr_annotations": {
                    "tvr_train_release.jsonl": {
                        "path": str(paths["tvr_train_release"]),
                        "sha256": hashes["tvr_train_release"],
                    },
                    "tvr_val_release.jsonl": {
                        "path": str(paths["tvr_val_release"]),
                        "sha256": hashes["tvr_val_release"],
                    },
                    "tvr_test_public_release.jsonl": {
                        "path": str(paths["tvr_test_public_release"]),
                        "sha256": hashes["tvr_test_public_release"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    receipt_path = lock_dir / "split_receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "outputs": {
                    "tvr_train_sub.jsonl": {
                        "path": str(paths["tvr_train_sub"]),
                        "sha256": hashes["tvr_train_sub"],
                    },
                    "tvr_dev.jsonl": {
                        "path": str(paths["tvr_dev"]),
                        "sha256": hashes["tvr_dev"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    paths["sha256sums"] = sha256sums_path
    paths["receipt"] = receipt_path
    registry = load_trusted_split_registry(
        sha256sums_path=sha256sums_path,
        tvr_dev_receipt_path=receipt_path,
    )
    return paths, registry


def _concurrent_acquire_worker(
    state_dir_str: str,
    out_dir_str: str,
    lock_sha: str,
    ckpt_sha: str,
) -> str:
    """Module-level worker for real multiprocessing lock-contention test."""
    from videntra.benchmarks.protocol_guard import (
        FinalEvalAlreadyRunningError,
        FinalEvalOnceGuard,
    )

    guard = FinalEvalOnceGuard(
        state_dir=Path(state_dir_str),
        protocol_id="track2_vcmr",
        dataset_id="tvr",
        split_id="val_release",
        mode_id="v4_final",
    )
    try:
        guard.acquire(
            out_dir=Path(out_dir_str),
            lock_sha256=lock_sha,
            config_digest="a" * 64,
            ckpts_sha256=[ckpt_sha],
        )
        return "ACQUIRED"
    except FinalEvalAlreadyRunningError:
        return "BLOCKED_RUNNING"


def test_p0_1_rejects_val_as_train_jsonl(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract

    paths, reg = _build_fixture_registry(tmp_path)
    with pytest.raises(ValueError, match="tvr_val_release"):
        validate_tvr_run_contract(
            mode="train_dev",
            train_jsonl=paths["tvr_val_release"],
            eval_jsonl=paths["tvr_dev"],
            registry=reg,
        )
    with pytest.raises(ValueError, match="tvr_val_release"):
        validate_tvr_run_contract(
            mode="train_dev",
            train_jsonl=paths["tvr_val_release"],
            eval_jsonl=paths["tvr_dev"],
            allow_full_train=True,
            registry=reg,
        )


def test_p0_1_rejects_renamed_val_bytes_as_train_and_eval(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import (
        classify_tvr_split_by_hash,
        validate_tvr_run_contract,
    )

    paths, reg = _build_fixture_registry(tmp_path)
    disguised_train = tmp_path / "completely_innocent_train.jsonl"
    disguised_train.write_bytes(paths["tvr_val_release"].read_bytes())
    disguised_eval = tmp_path / "tvr_dev.jsonl"
    disguised_eval.write_bytes(paths["tvr_val_release"].read_bytes())

    assert classify_tvr_split_by_hash(disguised_train, reg) == "tvr_val_release"
    assert classify_tvr_split_by_hash(disguised_eval, reg) == "tvr_val_release"

    with pytest.raises(ValueError, match="tvr_val_release"):
        validate_tvr_run_contract(
            mode="train_dev",
            train_jsonl=disguised_train,
            eval_jsonl=paths["tvr_dev"],
            registry=reg,
        )
    with pytest.raises(ValueError, match="tvr_val_release"):
        validate_tvr_run_contract(
            mode="eval_dev",
            eval_jsonl=disguised_eval,
            registry=reg,
        )


def test_p0_1_train_only_rejects_val_and_unregistered_split(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract

    paths, reg = _build_fixture_registry(tmp_path)
    unregistered = tmp_path / "mystery_split.jsonl"
    unregistered.write_bytes(b'{"desc_id": 999, "vid_name": "mystery"}\n')

    # Valid default train_only uses tvr_train_sub
    ok = validate_tvr_run_contract(
        mode="train_only",
        train_jsonl=paths["tvr_train_sub"],
        registry=reg,
    )
    assert ok.train_split == "tvr_train_sub"

    with pytest.raises(ValueError, match="tvr_val_release"):
        validate_tvr_run_contract(
            mode="train_only",
            train_jsonl=paths["tvr_val_release"],
            registry=reg,
        )
    with pytest.raises(ValueError, match="tvr_test_public_release"):
        validate_tvr_run_contract(
            mode="train_only",
            train_jsonl=paths["tvr_test_public_release"],
            allow_full_train=True,
            registry=reg,
        )
    with pytest.raises(ValueError, match="unknown"):
        validate_tvr_run_contract(
            mode="train_only",
            train_jsonl=unregistered,
            allow_full_train=True,
            registry=reg,
        )


def test_p0_1_rejects_non_hex_z64_and_mismatched_lock_sha256(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import (
        validate_tvr_run_contract,
        verify_hex_sha256,
    )
    from videntra.benchmarks.tvr.postprocess_vcmr import validate_vr_shortlist_path

    for bad in (None, "", "Z" * 64, "g" * 64, "a" * 63, "a" * 65):
        with pytest.raises(ValueError):
            verify_hex_sha256(bad)
        with pytest.raises(ValueError):
            validate_vr_shortlist_path(
                tmp_path / "tvr_val_top100.json",
                allow_locked_val=True,
                lock_sha256=bad,
            )

    paths, reg = _build_fixture_registry(tmp_path)
    with pytest.raises(ValueError):
        validate_tvr_run_contract(
            mode="eval_final_val",
            eval_jsonl=paths["tvr_val_release"],
            allow_locked_val=True,
            lock_sha256="Z" * 64,
            lock_file=paths["lock_file"],
            registry=reg,
        )
    with pytest.raises(ValueError, match="lock-sha256|mismatch"):
        validate_tvr_run_contract(
            mode="eval_final_val",
            eval_jsonl=paths["tvr_val_release"],
            allow_locked_val=True,
            lock_sha256="0" * 64,
            lock_file=paths["lock_file"],
            registry=reg,
        )


def test_p0_1_rejects_full_train_without_flag_and_full_train_with_dev_eval(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract

    paths, reg = _build_fixture_registry(tmp_path)

    with pytest.raises(ValueError, match="allow-full-train"):
        validate_tvr_run_contract(
            mode="train_only",
            train_jsonl=paths["tvr_train_release"],
            allow_full_train=False,
            registry=reg,
        )
    with pytest.raises(ValueError, match="overlap|tvr_dev"):
        validate_tvr_run_contract(
            mode="train_dev",
            train_jsonl=paths["tvr_train_release"],
            eval_jsonl=paths["tvr_dev"],
            allow_full_train=True,
            registry=reg,
        )
    with pytest.raises(ValueError, match="overlap|tvr_dev"):
        validate_tvr_run_contract(
            mode="train_only",
            train_jsonl=paths["tvr_train_release"],
            eval_jsonl=paths["tvr_dev"],
            allow_full_train=True,
            registry=reg,
        )

    ok_full = validate_tvr_run_contract(
        mode="train_only",
        train_jsonl=paths["tvr_train_release"],
        allow_full_train=True,
        registry=reg,
    )
    assert ok_full.train_split == "tvr_train_release"


def test_p0_1_fails_before_reading_label_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract

    paths, reg = _build_fixture_registry(tmp_path)
    # Poison body is NOT valid JSONL; guard must classify strictly by binary SHA-256
    # and never invoke json.loads on label file contents.
    poison_jsonl = tmp_path / "not_valid_json.jsonl"
    poison_jsonl.write_bytes(b"<<<NOT JSON AT ALL>>>\n")

    orig_loads = json.loads
    seen_poison: list[str] = []

    def spy_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(s, (str, bytes)) and "NOT JSON" in str(s):
            seen_poison.append(str(s))
        return orig_loads(s, *args, **kwargs)

    monkeypatch.setattr(json, "loads", spy_loads)
    with pytest.raises(ValueError, match="unknown"):
        validate_tvr_run_contract(
            mode="eval_dev",
            eval_jsonl=poison_jsonl,
            registry=reg,
        )
    assert seen_poison == []

    # Even valid registered split check must never call json.loads on the JSONL file.
    ok_dev = validate_tvr_run_contract(
        mode="eval_dev",
        eval_jsonl=paths["tvr_dev"],
        registry=reg,
    )
    assert ok_dev.eval_split == "tvr_dev"


def test_p0_2_rejects_fake_empty_lock_file_with_self_hash(tmp_path: Path) -> None:
    from scripts.eval_tvr_vcmr_v4_final import verify_locked_val_guard
    from videntra.benchmarks.protocol_guard import validate_tvr_run_contract

    paths, reg = _build_fixture_registry(tmp_path)
    fake_lock = tmp_path / "fake_lock.json"
    fake_lock.write_text("{}", encoding="utf-8")
    fake_self_sha = _sha256_bytes(fake_lock.read_bytes())

    with pytest.raises(ValueError, match="lock|untrusted|mismatch"):
        validate_tvr_run_contract(
            mode="eval_final_val",
            eval_jsonl=paths["tvr_val_release"],
            allow_locked_val=True,
            lock_sha256=fake_self_sha,
            lock_file=fake_lock,
            registry=reg,
        )

    # Also verify eval_tvr_vcmr_v4_final.verify_locked_val_guard rejects `{}` + self-hash!
    with pytest.raises(ValueError, match="lock|untrusted|mismatch"):
        verify_locked_val_guard(
            allow_locked_val=True,
            lock_sha256=fake_self_sha,
            lock_file=fake_lock,
            registry=reg,
        )

    # Real trusted lock in fixture succeeds in validate_tvr_run_contract & verify_locked_val_guard
    real_lock_sha = _sha256_bytes(paths["lock_file"].read_bytes())
    assert (
        verify_locked_val_guard(
            allow_locked_val=True,
            lock_sha256=real_lock_sha,
            lock_file=paths["lock_file"],
            registry=reg,
        )
        == real_lock_sha
    )


def test_p0_2_blocks_second_final_run_with_different_out_dir(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import (
        FinalEvalAlreadyExecutedError,
        FinalEvalOnceGuard,
    )

    state_dir = tmp_path / "guards"
    out_dir_1 = tmp_path / "run_1"
    out_dir_2 = tmp_path / "run_2"
    guard_1 = FinalEvalOnceGuard(state_dir, "track2_vcmr", "tvr", "val_release", "v4_final")
    guard_1.acquire(
        out_dir=out_dir_1,
        lock_sha256="1" * 64,
        config_digest="2" * 64,
        ckpts_sha256=["3" * 64],
    )
    guard_1.mark_completed({"tvr_val_final_metrics.json": "4" * 64})

    guard_2 = FinalEvalOnceGuard(state_dir, "track2_vcmr", "tvr", "val_release", "v4_final")
    with pytest.raises(FinalEvalAlreadyExecutedError):
        guard_2.acquire(
            out_dir=out_dir_2,
            lock_sha256="1" * 64,
            config_digest="2" * 64,
            ckpts_sha256=["3" * 64],
        )


def test_p0_2_blocks_preexisting_final_outputs_in_out_dir(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import (
        FinalEvalAlreadyExecutedError,
        FinalEvalOnceGuard,
    )

    for fname in ("tvr_val_final_metrics.json", "preds_top100_own_vr.json"):
        state_dir = tmp_path / f"guards_{fname}"
        out_dir = tmp_path / f"out_{fname}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / fname).write_text("{}", encoding="utf-8")

        guard = FinalEvalOnceGuard(state_dir, "track2_vcmr", "tvr", "val_release", "v4_final")
        with pytest.raises(FinalEvalAlreadyExecutedError):
            guard.acquire(
                out_dir=out_dir,
                lock_sha256="1" * 64,
                config_digest="2" * 64,
                ckpts_sha256=["3" * 64],
            )
        assert not guard.lock_path.exists()


def test_p0_2_concurrent_lock_race_allows_only_one_process(tmp_path: Path) -> None:
    state_dir = tmp_path / "guards_race"
    out_1 = tmp_path / "race_out_1"
    out_2 = tmp_path / "race_out_2"
    lock_sha = "a" * 64
    ckpt_sha = "b" * 64

    # Avoid inheriting native thread pools initialized by earlier model tests.
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        f1 = pool.submit(_concurrent_acquire_worker, str(state_dir), str(out_1), lock_sha, ckpt_sha)
        f2 = pool.submit(_concurrent_acquire_worker, str(state_dir), str(out_2), lock_sha, ckpt_sha)
        results = sorted([f1.result(timeout=30), f2.result(timeout=30)])

    assert results == ["ACQUIRED", "BLOCKED_RUNNING"]


def test_p0_2_crash_sets_failed_partial_and_blocks_silent_rerun(tmp_path: Path) -> None:
    from videntra.benchmarks.protocol_guard import (
        FinalEvalOnceGuard,
        FinalEvalReconciliationRequiredError,
    )

    state_dir = tmp_path / "guards_crash"
    out_dir = tmp_path / "crash_out"
    guard = FinalEvalOnceGuard(state_dir, "track2_vcmr", "tvr", "val_release", "v4_final")
    guard.acquire(
        out_dir=out_dir,
        lock_sha256="1" * 64,
        config_digest="2" * 64,
        ckpts_sha256=["3" * 64],
    )
    guard.mark_failed(RuntimeError("simulated OOM crash"))

    state = json.loads(guard.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "FAILED_PARTIAL"
    assert "simulated OOM crash" in state["error"]
    assert not guard.lock_path.exists()

    retry_guard = FinalEvalOnceGuard(state_dir, "track2_vcmr", "tvr", "val_release", "v4_final")
    with pytest.raises(FinalEvalReconciliationRequiredError):
        retry_guard.acquire(
            out_dir=tmp_path / "crash_out_retry",
            lock_sha256="1" * 64,
            config_digest="2" * 64,
            ckpts_sha256=["3" * 64],
        )
