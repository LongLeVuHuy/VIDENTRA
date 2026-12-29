"""TDD tests for P0-1 wiring and P1-5 training/resume correctness in `scripts/train_tvr_vcmr_v4.py`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from videntra.benchmarks.protocol_guard import TrustedSplitRegistry
from videntra.benchmarks.tvr.common import sha256_file
from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4
from videntra.runtime.checkpointing import atomic_torch_save, build_checkpoint_payload
from videntra.runtime.hardware_profiles import GuardAction


def _make_fake_registry(tmp_path: Path) -> tuple[TrustedSplitRegistry, dict[str, Path]]:
    files = {
        "tvr_train_sub": tmp_path / "tvr_train_sub.jsonl",
        "tvr_train_release": tmp_path / "tvr_train_release.jsonl",
        "tvr_dev": tmp_path / "tvr_dev.jsonl",
        "tvr_val_release": tmp_path / "tvr_val_release.jsonl",
        "tvr_test_public_release": tmp_path / "tvr_test_public_release.jsonl",
    }
    split_hashes: dict[str, str] = {}
    for name, path in files.items():
        path.write_text(f'{{"split":"{name}","desc_id":1}}\n', encoding="utf-8")
        split_hashes[name] = sha256_file(path)

    lock_path = tmp_path / "track2_vcmr_tvr_val.lock.json"
    lock_path.write_text('{"track":"track2_tvr_val"}\n', encoding="utf-8")
    lock_sha = sha256_file(lock_path)

    registry = TrustedSplitRegistry(
        split_hashes=split_hashes,
        hash_to_split={h: n for n, h in split_hashes.items()},
        track2_lock_path=lock_path.resolve(),
        track2_lock_sha256=lock_sha,
    )
    return registry, files


def _make_synthetic_tvr_fixture(tmp_path: Path, n_train: int = 10, n_dev: int = 2) -> dict[str, Any]:
    """Create tiny deterministic TVR JSONLs, negs, v2d, shortlist, and in-memory feature bank."""
    rng = np.random.default_rng(12345)
    dev_dir = tmp_path / "dev_dir"
    dev_dir.mkdir(parents=True, exist_ok=True)
    feat_root = tmp_path / "feats"
    feat_root.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, Any]] = []
    train_vids: list[str] = []
    vis_feats: dict[str, np.ndarray] = {}
    sub_feats: dict[str, np.ndarray] = {}
    query_feats: dict[int, np.ndarray] = {}
    v2d: dict[str, list[Any]] = {}

    for i in range(n_train):
        vn = f"friends_s01e01_seg00_clip_{i:02d}"
        train_vids.append(vn)
        t_len = 8 + (i % 3)
        vis_feats[vn] = rng.normal(size=(t_len, 4352)).astype(np.float16)
        sub_feats[vn] = rng.normal(size=(t_len, 768)).astype(np.float16)
        did = 100 + i
        query_feats[did] = rng.normal(size=(4, 768)).astype(np.float16)
        train_rows.append(
            {
                "desc_id": did,
                "desc": f"train query {i}",
                "vid_name": vn,
                "ts": [1.5, min(t_len * 1.5 - 1.5, 6.0)],
                "duration": float(t_len * 1.5),
                "type": ("v", "t", "vt")[i % 3],
            }
        )

    dev_rows: list[dict[str, Any]] = []
    dev_vids: list[str] = []
    for j in range(n_dev):
        vn = f"castle_s02e01_seg00_clip_{j:02d}"
        dev_vids.append(vn)
        t_len = 8
        vis_feats[vn] = rng.normal(size=(t_len, 4352)).astype(np.float16)
        sub_feats[vn] = rng.normal(size=(t_len, 768)).astype(np.float16)
        v2d[vn] = [float(t_len * 1.5), j]
        did = 900 + j
        query_feats[did] = rng.normal(size=(4, 768)).astype(np.float16)
        dev_rows.append(
            {
                "desc_id": did,
                "desc": f"dev query {j}",
                "vid_name": vn,
                "ts": [1.5, 6.0],
                "duration": float(t_len * 1.5),
                "type": "vt" if j == 0 else "v",
            }
        )

    train_jsonl = dev_dir / "tvr_train_sub.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    eval_jsonl = dev_dir / "tvr_dev.jsonl"
    eval_jsonl.write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8")
    v2d_json = dev_dir / "tvr_dev_video2dur_idx.json"
    v2d_json.write_text(json.dumps(v2d) + "\n", encoding="utf-8")

    hard_negs = {
        str(r["desc_id"]): [v for v in train_vids if v != r["vid_name"]]
        for r in train_rows
    }
    negs_path = tmp_path / "train_negs.json"
    negs_path.write_text(json.dumps(hard_negs) + "\n", encoding="utf-8")

    vr_top100 = {
        str(r["desc_id"]): [[vn, 10.0 - k] for k, vn in enumerate(dev_vids)]
        for r in dev_rows
    }
    vr_path = tmp_path / "tvr_dev_vr_ens_bm25_top100.json"
    vr_path.write_text(json.dumps({"ens_bm25": vr_top100}) + "\n", encoding="utf-8")

    class _FakeBank:
        def __init__(self, feature_root: Path, video_names: list[str], desc_ids: list[int]) -> None:
            self.vis_feats = {v: vis_feats[v] for v in video_names}
            self.sub_feats = {v: sub_feats[v] for v in video_names}
            self.query_feats = {d: query_feats[d] for d in desc_ids}

    return {
        "dev_dir": dev_dir,
        "feat_root": feat_root,
        "train_jsonl": train_jsonl,
        "eval_jsonl": eval_jsonl,
        "v2d_json": v2d_json,
        "negs_path": negs_path,
        "vr_path": vr_path,
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "train_vids": train_vids,
        "bank_cls": _FakeBank,
    }


def _common_cli_args(fix: dict[str, Any], out_dir: Path, *, extra: list[str] | None = None) -> list[str]:
    argv = [
        "--dev-dir", str(fix["dev_dir"]),
        "--train-jsonl", str(fix["train_jsonl"]),
        "--eval-jsonl", str(fix["eval_jsonl"]),
        "--v2d-json", str(fix["v2d_json"]),
        "--feature-root", str(fix["feat_root"]),
        "--vr-top100-path", str(fix["vr_path"]),
        "--train-negs-path", str(fix["negs_path"]),
        "--out-dir", str(out_dir),
        "--epochs", "2",
        "--batch-size", "2",
        "--long-batch-size", "2",
        "--grad-accum", "2",
        "--n-neg", "2",
        "--d-model", "64",
        "--nhead", "4",
        "--win-size", "3",
        "--vlad-clusters", "4",
        "--gru-layers", "1",
        "--max-v-len", "16",
        "--max-pred-l", "8",
        "--lr", "1e-3",
        "--seed", "20261221",
        "--eval-every", "1",
        "--device", "cpu",
    ]
    if extra:
        argv.extend(extra)
    return argv


def test_validate_v4_run_paths_p0_1_train_only_and_bad_hashes(tmp_path: Path) -> None:
    from scripts.train_tvr_vcmr_v4 import validate_v4_run_paths

    registry, files = _make_fake_registry(tmp_path)
    renamed_val = tmp_path / "looks_like_train_sub.jsonl"
    renamed_val.write_bytes(files["tvr_val_release"].read_bytes())
    unknown_file = tmp_path / "unregistered.jsonl"
    unknown_file.write_text('{"desc_id":999,"vid_name":"x"}\n', encoding="utf-8")

    # train_only must reject val, renamed val, dev, and unknown splits by content hash
    for bad in (files["tvr_val_release"], renamed_val, files["tvr_dev"], unknown_file):
        with pytest.raises(ValueError):
            validate_v4_run_paths(
                train_jsonl=bad,
                eval_jsonl=None,
                vr_top100_path=None,
                train_only=True,
                registry=registry,
            )

    # fake "Z"*64 hash must be rejected in train_only and train_dev
    with pytest.raises(ValueError):
        validate_v4_run_paths(
            train_jsonl=files["tvr_train_sub"],
            eval_jsonl=None,
            vr_top100_path=None,
            train_only=True,
            lock_sha256="Z" * 64,
            registry=registry,
        )

    # train_only rejects val as eval_jsonl and rejects full_train + dev overlap
    with pytest.raises(ValueError):
        validate_v4_run_paths(
            train_jsonl=files["tvr_train_sub"],
            eval_jsonl=renamed_val,
            vr_top100_path=None,
            train_only=True,
            registry=registry,
        )
    with pytest.raises(ValueError):
        validate_v4_run_paths(
            train_jsonl=files["tvr_train_release"],
            eval_jsonl=files["tvr_dev"],
            vr_top100_path=None,
            train_only=True,
            allow_full_train=True,
            registry=registry,
        )

    # eval_only without lock rejects renamed val bytes
    with pytest.raises(ValueError):
        validate_v4_run_paths(
            train_jsonl=None,
            eval_jsonl=renamed_val,
            vr_top100_path=tmp_path / "vr.json",
            is_eval_only=True,
            registry=registry,
        )

    # Valid train_only and train_dev pass
    contract_to = validate_v4_run_paths(
        train_jsonl=files["tvr_train_sub"],
        eval_jsonl=None,
        vr_top100_path=None,
        train_only=True,
        registry=registry,
    )
    assert contract_to.mode == "train_only" and contract_to.train_split == "tvr_train_sub"
    contract_td = validate_v4_run_paths(
        train_jsonl=files["tvr_train_sub"],
        eval_jsonl=files["tvr_dev"],
        vr_top100_path=tmp_path / "tvr_dev_vr_ens_bm25_top100.json",
        train_only=False,
        registry=registry,
    )
    assert contract_td.mode == "train_dev" and contract_td.eval_split == "tvr_dev"


def test_partial_grad_accum_1_of_3_and_2_of_3_matches_exact_mean_grad() -> None:
    from scripts.train_tvr_vcmr_v4 import compute_accum_window_len

    # Total batches = 4 (trailing 1/3) and 5 (trailing 2/3) with grad_accum=3
    assert [compute_accum_window_len(i, 4, 3) for i in range(4)] == [3, 3, 3, 1]
    assert [compute_accum_window_len(i, 5, 3) for i in range(5)] == [3, 3, 3, 2, 2]
    assert [compute_accum_window_len(i, 6, 3) for i in range(6)] == [3, 3, 3, 3, 3, 3]

    with pytest.raises(ValueError):
        compute_accum_window_len(0, 4, 0)
    with pytest.raises(ValueError):
        compute_accum_window_len(4, 4, 3)

    for total_batches in (4, 5):
        rng = torch.Generator().manual_seed(77 + total_batches)
        xs = [torch.randn(1, 5, generator=rng) for _ in range(total_batches)]
        ys = [torch.randn(1, 1, generator=rng) for _ in range(total_batches)]

        w_init = torch.randn(5, 1, generator=rng)
        m_accum = torch.nn.Linear(5, 1, bias=False)
        m_exact = torch.nn.Linear(5, 1, bias=False)
        with torch.no_grad():
            m_accum.weight.copy_(w_init.T)
            m_exact.weight.copy_(w_init.T)

        grad_accum = 3
        for idx in range(total_batches):
            win_len = compute_accum_window_len(idx, total_batches, grad_accum)
            loss = (m_accum(xs[idx]) - ys[idx]).pow(2).mean()
            (loss / float(win_len)).backward()
            if ((idx + 1) % grad_accum == 0) or (idx + 1 == total_batches):
                grp_start = (idx // grad_accum) * grad_accum
                m_exact.zero_grad(set_to_none=True)
                exact_loss = sum(
                    (m_exact(xs[j]) - ys[j]).pow(2).mean() for j in range(grp_start, idx + 1)
                ) / float(idx + 1 - grp_start)
                exact_loss.backward()
                torch.testing.assert_close(m_accum.weight.grad, m_exact.weight.grad, rtol=1e-6, atol=1e-6)
                m_accum.zero_grad(set_to_none=True)


def test_amp_overflow_skips_sched_step_and_global_step() -> None:
    from scripts.train_tvr_vcmr_v4 import step_optimizer_and_scheduler

    param = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    model = torch.nn.Module()
    model.p = param  # type: ignore[attr-defined]
    opt = torch.optim.SGD([param], lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 + 0.5 * s)

    class _FakeScaler:
        def __init__(self, overflow_seq: list[bool]) -> None:
            self._seq = list(overflow_seq)
            self._idx = 0
            self._scale = 1024.0
            self._cur_overflow = False

        def is_enabled(self) -> bool:
            return True

        def get_scale(self) -> float:
            return self._scale

        def unscale_(self, optimizer: Any) -> None:
            self._cur_overflow = self._seq[self._idx]

        def _found_inf_per_device(self, optimizer: Any) -> dict[str, torch.Tensor]:
            return {"fake:0": torch.tensor(1.0 if self._cur_overflow else 0.0)}

        def step(self, optimizer: Any) -> None:
            if not self._cur_overflow:
                optimizer.step()

        def update(self) -> None:
            if self._cur_overflow:
                self._scale *= 0.5
            self._idx += 1

    # Step 1: overflow -> must NOT step optimizer or scheduler
    param.grad = torch.tensor([float("inf"), 1.0])
    scaler = _FakeScaler([True, False, True])
    orig_w = param.detach().clone()
    global_step = 0
    skipped = 0

    did_step, overflowed = step_optimizer_and_scheduler(model=model, opt=opt, sched=sched, scaler=scaler)
    if overflowed:
        skipped += 1
    if did_step:
        global_step += 1
    assert (did_step, overflowed, global_step, skipped) == (False, True, 0, 1)
    assert sched.last_epoch == 0
    assert param.grad is None
    torch.testing.assert_close(param.detach(), orig_w)

    # Step 2: valid -> MUST step optimizer and scheduler
    param.grad = torch.tensor([1.0, -1.0])
    did_step, overflowed = step_optimizer_and_scheduler(model=model, opt=opt, sched=sched, scaler=scaler)
    if overflowed:
        skipped += 1
    if did_step:
        global_step += 1
    assert (did_step, overflowed, global_step, skipped) == (True, False, 1, 1)
    assert sched.last_epoch == 1
    assert not torch.allclose(param.detach(), orig_w)

    # Step 3: overflow again even if scale already hit floor (caught by _found_inf_per_device)
    scaler._scale = 1.0
    w_before = param.detach().clone()
    param.grad = torch.tensor([2.0, 2.0])
    did_step, overflowed = step_optimizer_and_scheduler(model=model, opt=opt, sched=sched, scaler=scaler)
    if overflowed:
        skipped += 1
    if did_step:
        global_step += 1
    assert (did_step, overflowed, global_step, skipped) == (False, True, 1, 2)
    assert sched.last_epoch == 1
    torch.testing.assert_close(param.detach(), w_before)


@pytest.mark.parametrize("train_only", [False, True])
def test_mid_epoch_stop_skips_eval_best_and_final_export(tmp_path: Path, train_only: bool) -> None:
    import scripts.train_tvr_vcmr_v4 as mod

    fix = _make_synthetic_tvr_fixture(tmp_path, n_train=10, n_dev=2)
    out_dir = tmp_path / ("out_train_only" if train_only else "out_train_dev")
    eval_calls = {"vcmr": 0, "svmr": 0}

    def _spy_vcmr(*args: Any, **kwargs: Any) -> Any:
        eval_calls["vcmr"] += 1
        raise AssertionError("Mid-epoch stop must NOT call evaluate_vcmr_dev_v4")

    def _spy_svmr(*args: Any, **kwargs: Any) -> Any:
        eval_calls["svmr"] += 1
        raise AssertionError("Mid-epoch stop must NOT call evaluate_svmr_dev_v4")

    # Test thermal stop via guard AND incomplete max_steps
    for tag, use_thermal_stop in (("max_steps", False), ("thermal_stop", True)):
        cur_out = out_dir / tag
        extra = ["--max-steps", "2"]
        if train_only:
            extra.append("--train-only")

        class _StopGuard:
            def __init__(self, profile: Any) -> None:
                self.calls = 0

            def check_step(self, *, step: int, loss_value: float | None = None) -> GuardAction:
                self.calls += 1
                if use_thermal_stop and self.calls >= 1:
                    return GuardAction("stop_thermal", True, False, ("hot",), 0.0, None, None)
                return GuardAction("ok", False, False, (), 0.0, None, None)

            def summary(self) -> dict[str, Any]:
                return {"stopped": use_thermal_stop}

        with (
            patch.object(mod, "validate_v4_run_paths", return_value=None),
            patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
            patch.object(mod, "evaluate_vcmr_dev_v4", side_effect=_spy_vcmr),
            patch.object(mod, "evaluate_svmr_dev_v4", side_effect=_spy_svmr),
            patch.object(mod, "ThermalAndReliabilityGuard", _StopGuard),
        ):
            mod.main(_common_cli_args(fix, cur_out, extra=extra))

        assert eval_calls == {"vcmr": 0, "svmr": 0}
        latest_p = cur_out / "latest_vcmr_v4.pt"
        assert latest_p.is_file()
        assert not (cur_out / "best_vcmr_v4.pt").exists()
        assert not (cur_out / "final_vcmr_v4.pt").exists()
        assert not (cur_out / "tvr_dev_v4_metrics.json").exists()
        assert not (cur_out / "tvr_dev_v4_preds_top100.json").exists()
        assert not (cur_out / "tvr_train_v4_metrics.json").exists()

        ck = torch.load(latest_p, map_location="cpu", weights_only=False)
        assert ck["epoch"] == 1
        assert ck["epoch_completed"] is False
        assert ck["run_status"] == "stopped_mid_epoch"
        assert ck["next_batch_idx"] == 2
        assert ck["history"] == []
        assert ck["dataset_rng_state"] is not None
        assert ck["sampler_state"]["epoch"] == 1
        assert ck["sampler_state"]["seed"] == 20261221
        assert ck["sampler_state"]["next_batch_idx"] == 2
        assert len(ck["sampler_state"]["batches_sha256"]) == 64
        assert ck["partial_n_steps"] == 2
        assert "total" in ck["partial_loss_sums"]
        assert ck["skipped_overflow_steps"] == 0


def test_mid_epoch_stop_and_resume_in_fresh_dir_exact_parity_vs_continuous(tmp_path: Path) -> None:
    import scripts.train_tvr_vcmr_v4 as mod
    from scripts.train_tvr_vcmr_v3 import TVRVCMRTrainDatasetV3

    fix = _make_synthetic_tvr_fixture(tmp_path, n_train=10, n_dev=2)
    out_cont = tmp_path / "continuous"
    out_stop = tmp_path / "stopped_part1"
    out_resume = tmp_path / "resumed_fresh_dir"

    def _capture_negs_wrapper(sink: list[tuple[int, list[str]]]):
        orig_sample = TVRVCMRTrainDatasetV3._sample_negs

        def _wrapped(self: Any, idx: int, pos_vn: str) -> list[str]:
            out = orig_sample(self, idx, pos_vn)
            sink.append((idx, list(out)))
            return out

        return _wrapped

    negs_cont: list[tuple[int, list[str]]] = []
    negs_stop: list[tuple[int, list[str]]] = []
    negs_resume: list[tuple[int, list[str]]] = []

    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
        patch.object(TVRVCMRTrainDatasetV3, "_sample_negs", _capture_negs_wrapper(negs_cont)),
    ):
        mod.main(_common_cli_args(fix, out_cont, extra=["--train-only", "--epochs", "2"]))

    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
        patch.object(TVRVCMRTrainDatasetV3, "_sample_negs", _capture_negs_wrapper(negs_stop)),
    ):
        mod.main(_common_cli_args(fix, out_stop, extra=["--train-only", "--epochs", "2", "--max-steps", "2"]))

    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
        patch.object(TVRVCMRTrainDatasetV3, "_sample_negs", _capture_negs_wrapper(negs_resume)),
    ):
        mod.main(
            _common_cli_args(
                fix,
                out_resume,
                extra=["--train-only", "--epochs", "2", "--resume-ckpt", str(out_stop / "latest_vcmr_v4.pt")],
            )
        )

    # Exact negative sample sequence parity across the split point!
    assert negs_stop + negs_resume == negs_cont

    ck_cont = torch.load(out_cont / "latest_vcmr_v4.pt", map_location="cpu", weights_only=False)
    ck_res = torch.load(out_resume / "latest_vcmr_v4.pt", map_location="cpu", weights_only=False)

    assert ck_res["epoch_completed"] is True
    assert ck_res["run_status"] == "completed"
    assert ck_res["global_step"] == ck_cont["global_step"]
    assert ck_res["sched_state_dict"]["_last_lr"] == pytest.approx(ck_cont["sched_state_dict"]["_last_lr"], abs=0.0)
    assert len(ck_res["history"]) == len(ck_cont["history"]) == 2
    assert ck_res["history"][0]["losses"]["total"] == pytest.approx(ck_cont["history"][0]["losses"]["total"], abs=1e-4)
    assert ck_res["history"][1]["losses"]["total"] == pytest.approx(ck_cont["history"][1]["losses"]["total"], abs=1e-4)

    for k, v_cont in ck_cont["model_state_dict"].items():
        torch.testing.assert_close(ck_res["model_state_dict"][k], v_cont, rtol=1e-5, atol=1e-5)


def test_resume_ckpt_rejects_weights_only_and_config_mismatch_and_separates_warm_start(tmp_path: Path) -> None:
    import scripts.train_tvr_vcmr_v4 as mod

    fix = _make_synthetic_tvr_fixture(tmp_path, n_train=6, n_dev=2)
    out_seed = tmp_path / "seed_run"
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        mod.main(_common_cli_args(fix, out_seed, extra=["--train-only", "--epochs", "1"]))

    full_ckpt = out_seed / "latest_vcmr_v4.pt"
    weights_only_ckpt = out_seed / "final_vcmr_v4.pt"
    assert full_ckpt.is_file() and weights_only_ckpt.is_file()

    # 1. Mutual exclusivity between --resume-ckpt and --init-weights-from
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        with pytest.raises(ValueError, match="mutually exclusive"):
            mod.main(
                _common_cli_args(
                    fix,
                    tmp_path / "out_both",
                    extra=[
                        "--train-only",
                        "--resume-ckpt", str(full_ckpt),
                        "--init-weights-from", str(weights_only_ckpt),
                    ],
                )
            )

    # 2. --resume-ckpt rejects weights-only checkpoint
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        with pytest.raises(ValueError, match="opt_state_dict"):
            mod.main(
                _common_cli_args(
                    fix,
                    tmp_path / "out_wo",
                    extra=["--train-only", "--resume-ckpt", str(weights_only_ckpt)],
                )
            )

    # 3. --resume-ckpt rejects config mismatch (grad_accum / batch_size / seed)
    bad_cfg = _common_cli_args(
        fix,
        tmp_path / "out_cfg_bad",
        extra=["--train-only", "--resume-ckpt", str(full_ckpt)],
    )
    bad_cfg[bad_cfg.index("--grad-accum") + 1] = "3"
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        with pytest.raises(ValueError, match="config mismatch.*grad_accum"):
            mod.main(bad_cfg)

    # 4. --resume-ckpt rejects trainer hash mismatch unless --allow-trainer-hash-mismatch
    tampered_ck = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    tampered_ck["hashes"]["train_tvr_vcmr_v4.py"] = "0" * 64
    tampered_path = tmp_path / "tampered_trainer_hash.pt"
    atomic_torch_save(tampered_ck, tampered_path)
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        with pytest.raises(ValueError, match="hash mismatch.*train_tvr_vcmr_v4.py"):
            mod.main(
                _common_cli_args(
                    fix,
                    tmp_path / "out_hash_bad",
                    extra=["--train-only", "--resume-ckpt", str(tampered_path)],
                )
            )
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        mod.main(
            _common_cli_args(
                fix,
                tmp_path / "out_hash_ok",
                extra=[
                    "--train-only",
                    "--epochs", "2",
                    "--resume-ckpt", str(tampered_path),
                    "--allow-trainer-hash-mismatch",
                ],
            )
        )

    # 5. --init-weights-from accepts weights-only checkpoint, starts fresh at epoch 1 / global_step 0
    out_warm = tmp_path / "out_warm"
    with (
        patch.object(mod, "validate_v4_run_paths", return_value=None),
        patch.object(mod, "TVRFeatureBank", fix["bank_cls"]),
    ):
        mod.main(
            _common_cli_args(
                fix,
                out_warm,
                extra=[
                    "--train-only",
                    "--epochs", "1",
                    "--init-weights-from", str(weights_only_ckpt),
                ],
            )
        )
    warm_ck = torch.load(out_warm / "latest_vcmr_v4.pt", map_location="cpu", weights_only=False)
    seed_ck = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    assert warm_ck["epoch"] == 1
    assert warm_ck["global_step"] == seed_ck["global_step"]  # fresh epoch 1 from step 0!
    assert warm_ck["warm_start_from"] == str(weights_only_ckpt)
    assert warm_ck["warm_start_sha256"] == sha256_file(weights_only_ckpt)
