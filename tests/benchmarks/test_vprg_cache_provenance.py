"""TDD tests for P0-4 VPRG cache integrity, provenance, and read-only reconciliation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videntra.benchmarks.vprg_cache import (  # noqa: E402
    DEFAULT_VAL2_LOCK_PATH,
    FinalEvidenceReconciliationError,
    LOCKED_VAL2_ANNOTATION_SHA256,
    LOCKED_VAL2_EXTRACTED_MANIFEST_SHA256,
    VPRG_RECEIPT_SCHEMA_VERSION,
    assert_not_locked_val2_manifest,
    parse_utc_iso_timestamp,
    reconcile_vprg_final_dir,
    verify_vprg_cached_run,
    write_vprg_run_artifacts_atomic,
)
from videntra.registry.store import sha256_file  # noqa: E402


def _make_provenance(**overrides) -> dict:
    prov = {
        "mode": "zeroshot_pel",
        "split_kind": "dev",
        "manifest_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "evaluator_version": "vprg_strict_1p_t2v_2.0.0",
        "config": {
            "backbones": ["pe_l"],
            "retrieval_mode": "mean_max",
            "top_k": 100,
            "h3_t1": {"enabled": False, "window_radius": 0, "temp": 0.5, "local_alpha": 0.0},
            "grounder_dir": "zeroshot_soft_dp",
            "checkpoints_sha256": {},
        },
    }
    for k, v in overrides.items():
        if k == "config" and isinstance(v, dict):
            prov["config"] = {**prov["config"], **v}
        else:
            prov[k] = v
    return prov


def _make_preds_payload(mode: str = "zeroshot_pel") -> dict:
    return {
        "mode": mode,
        "backbones": ["pe_l"],
        "top_k_grounded": 100,
        "query_key_scheme": "opaque_qid_zero_gt_leakage",
        "top100_proposals_by_qid": {},
        "variants": {"h1_primary": {"top100_ranked_videos_by_qid": {}}},
    }


def _make_eval_payload(mode: str = "zeroshot_pel", r10: float = 12.34) -> dict:
    return {
        "mode": mode,
        "backbones": ["pe_l"],
        "vprg_metrics_strict_1p_t2v": {
            "R@10_IoU0.5": r10,
            "R@100_IoU0.5": 40.0,
            "R@10_IoU0.7": 7.0,
        },
        "vr_metrics": {"VR_R@10": 50.0, "VR_R@100": 80.0},
        "vprg_match_reranked_top100": None,
        "vr_match_reranked_top100": None,
        "valid_span_counts_by_k": {"K10_total": 10, "K10_valid": 10, "K100_total": 100, "K100_valid": 100},
        "random_query_baseline": {"vprg": {"R@10_IoU0.5": 0.1}, "vr": {"VR_R@10": 0.2}},
        "per_sentence_hits": {"R@10_IoU0.5": [1], "R@100_IoU0.5": [1], "R@10_IoU0.7": [0]},
        "sentence_video_ids": ["v_0"],
    }


def _write_valid_run(run_dir: Path, prov: dict, *, r10: float = 12.34) -> dict:
    return write_vprg_run_artifacts_atomic(
        run_dir,
        preds_payload=_make_preds_payload(prov["mode"]),
        eval_payload=_make_eval_payload(prov["mode"], r10=r10),
        receipt_fields={
            "mode": prov["mode"],
            "split_kind": prov["split_kind"],
            "manifest_path": "synthetic/dev_manifest.json",
            "manifest_sha256": prov["manifest_sha256"],
            "code_sha256": prov["code_sha256"],
            "evaluator_version": prov["evaluator_version"],
            "config": prov["config"],
            "device": "cpu",
            "gpu_name": "cpu",
            "num_queries": 1,
            "num_sentences": 1,
            "num_gallery": 1,
            "elapsed_sec": 0.123,
            "peak_vram_allocated_mib": 0.0,
            "peak_vram_reserved_mib": 0.0,
            "valid_span_counts_by_k": {"K10_total": 10, "K10_valid": 10, "K100_total": 100, "K100_valid": 100},
            "permutation_invariance_passed": True,
        },
    )


def test_pinned_vprg_scripts_sha256_untouched():
    """Verify hash-pinned VPRG scripts match work/external_benchmarks/vprg_val2/final_val2_lock.json."""
    # Public fingerprint subset of the final lock. CI has no private run directory.
    scripts_sha = {
        "eval_vprg_benchmark.py": "a849b5b8e000b26abf585d80081f074609ca175722ac9d43ec43f572578c0972",
        "extract_vprg_pel_features.py": "bfcf324c24753137f66edc1d87d5ed3246a88037bf8c450907aa96e9034bbdb7",
    }
    if DEFAULT_VAL2_LOCK_PATH.is_file():
        lock = json.loads(DEFAULT_VAL2_LOCK_PATH.read_text(encoding="utf-8"))
        assert lock["scripts_sha256"] == scripts_sha
    for name, expected_sha in scripts_sha.items():
        script_path = REPO_ROOT / "scripts" / name
        assert script_path.is_file(), f"Missing pinned script: {script_path}"
        assert sha256_file(script_path) == expected_sha, f"Pinned script hash changed: {name}"


def test_rejects_missing_preds_when_eval_and_receipt_present(tmp_path: Path):
    """Exact audit bug repro: missing preds.json must invalidate cache even if eval+receipt exist."""
    prov = _make_provenance()
    run_dir = tmp_path / prov["mode"]
    _write_valid_run(run_dir, prov)
    (run_dir / "preds.json").unlink()

    res = verify_vprg_cached_run(run_dir, expected_provenance=prov, is_final_locked=False)
    assert not res.ok
    assert any("preds.json" in r for r in res.reasons)


def test_rejects_mismatched_sha256_for_preds_or_eval(tmp_path: Path):
    """Tampering with either preds.json or eval.json must invalidate cached run."""
    prov = _make_provenance()

    run_preds = tmp_path / "tampered_preds"
    _write_valid_run(run_preds, prov)
    preds_p = run_preds / "preds.json"
    preds_p.write_text(preds_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    res_p = verify_vprg_cached_run(run_preds, expected_provenance=prov, is_final_locked=False)
    assert not res_p.ok
    assert any("preds.json" in r and "sha256" in r.lower() for r in res_p.reasons)

    run_eval = tmp_path / "tampered_eval"
    _write_valid_run(run_eval, prov)
    eval_p = run_eval / "eval.json"
    ev_doc = json.loads(eval_p.read_text(encoding="utf-8"))
    ev_doc["vprg_metrics_strict_1p_t2v"]["R@10_IoU0.5"] = 99.99
    eval_p.write_text(json.dumps(ev_doc, indent=2) + "\n", encoding="utf-8")
    res_e = verify_vprg_cached_run(run_eval, expected_provenance=prov, is_final_locked=False)
    assert not res_e.ok
    assert any("eval.json" in r and "sha256" in r.lower() for r in res_e.reasons)


@pytest.mark.parametrize(
    "field,override",
    [
        ("manifest_sha256", "f" * 64),
        ("config", {"top_k": 50}),
        ("config", {"h3_t1": {"enabled": True, "window_radius": 2, "temp": 0.5, "local_alpha": 0.65}}),
        ("mode", "zeroshot_2bb"),
        ("code_sha256", "c" * 64),
        ("evaluator_version", "vprg_strict_1p_t2v_1.0.0"),
        ("split_kind", "final_locked"),
    ],
)
def test_rejects_provenance_mismatch(tmp_path: Path, field: str, override):
    """Any provenance field mismatch must invalidate the cache."""
    cached_prov = _make_provenance()
    run_dir = tmp_path / "run"
    _write_valid_run(run_dir, cached_prov)

    expected = _make_provenance(**{field: override})
    res = verify_vprg_cached_run(run_dir, expected_provenance=expected, is_final_locked=False)
    assert not res.ok
    assert any(field in r for r in res.reasons)


def test_new_receipt_writes_real_utc_iso_timestamp(tmp_path: Path):
    """New v2.0.0 receipts must record a real UTC ISO-8601 timestamp, never hardcoded '2026-12-14'."""
    prov = _make_provenance()
    run_dir = tmp_path / "run"
    before = datetime.now(timezone.utc)
    receipt = _write_valid_run(run_dir, prov)
    after = datetime.now(timezone.utc)

    assert receipt["schema_version"] == VPRG_RECEIPT_SCHEMA_VERSION
    assert receipt.get("generated_at") != "2026-12-14"
    ts = parse_utc_iso_timestamp(receipt["generated_at_utc"])
    assert ts is not None
    assert ts.utcoffset() == timezone.utc.utcoffset(ts)
    assert before <= ts <= after

    # Legacy bare date '2026-12-14' must be rejected in dev verification
    receipt_path = run_dir / "receipt.json"
    bad_receipt = dict(receipt)
    bad_receipt.pop("generated_at_utc", None)
    bad_receipt["generated_at"] = "2026-12-14"
    receipt_path.write_text(json.dumps(bad_receipt, indent=2) + "\n", encoding="utf-8")
    res = verify_vprg_cached_run(run_dir, expected_provenance=prov, is_final_locked=False)
    assert not res.ok
    assert any("timestamp" in r.lower() for r in res.reasons)


def test_final_locked_missing_or_corrupt_halts_without_rerun(tmp_path: Path):
    """Locked final runs must raise FinalEvidenceReconciliationError and never auto-rerun."""
    prov = _make_provenance(split_kind="final_locked")
    compute_mock = MagicMock()

    # Case 1: missing run_dir
    missing_dir = tmp_path / "missing_final"
    with pytest.raises(FinalEvidenceReconciliationError):
        try:
            verify_vprg_cached_run(missing_dir, expected_provenance=prov, is_final_locked=True)
            compute_mock()
        except FinalEvidenceReconciliationError:
            raise
    assert compute_mock.call_count == 0

    # Case 2: corrupt preds.json hash
    corrupt_dir = tmp_path / "corrupt_final"
    _write_valid_run(corrupt_dir, prov)
    (corrupt_dir / "preds.json").write_text('{"corrupt": true}\n', encoding="utf-8")
    with pytest.raises(FinalEvidenceReconciliationError):
        verify_vprg_cached_run(corrupt_dir, expected_provenance=prov, is_final_locked=True)
        compute_mock()
    assert compute_mock.call_count == 0


def test_dev_runner_reuses_only_fully_verified_cache_else_recomputes_atomically(tmp_path: Path):
    """scripts/eval_vprg_dev.py must reuse only verified caches and recompute atomically otherwise."""
    from scripts.eval_vprg_dev import run_or_reuse_dev_mode

    prov = _make_provenance()
    out_dir = tmp_path / "out"
    run_dir = out_dir / prov["mode"]

    # Hard-block locked val_2 annotation hash on dev manifest guard
    val2_path = REPO_ROOT / "data/datasets/activitynet/annotations/val_2.json"
    if val2_path.is_file() and sha256_file(val2_path) == LOCKED_VAL2_ANNOTATION_SHA256:
        with pytest.raises(PermissionError):
            assert_not_locked_val2_manifest(val2_path)

    # First run: cache missing -> computes and writes atomically
    def _fake_compute(mode_name: str):
        return (
            _make_preds_payload(mode_name),
            _make_eval_payload(mode_name, r10=15.5),
            {
                "device": "cpu",
                "gpu_name": "cpu",
                "num_queries": 1,
                "num_sentences": 1,
                "num_gallery": 1,
                "elapsed_sec": 0.25,
                "peak_vram_allocated_mib": 0.0,
                "peak_vram_reserved_mib": 0.0,
                "valid_span_counts_by_k": {"K10_total": 10, "K10_valid": 10, "K100_total": 100, "K100_valid": 100},
                "permutation_invariance_passed": True,
            },
        )

    compute_spy = MagicMock(side_effect=_fake_compute)
    res1 = run_or_reuse_dev_mode(
        prov["mode"],
        out_dir=out_dir,
        expected_provenance=prov,
        manifest_path="synthetic/dev_manifest.json",
        skip_existing=True,
        compute_fn=compute_spy,
    )
    assert compute_spy.call_count == 1
    assert res1["vprg"]["R@10_IoU0.5"] == 15.5
    assert not list(run_dir.glob("*.tmp"))

    # Second run: valid cache -> reused without calling compute_fn
    res2 = run_or_reuse_dev_mode(
        prov["mode"],
        out_dir=out_dir,
        expected_provenance=prov,
        manifest_path="synthetic/dev_manifest.json",
        skip_existing=True,
        compute_fn=compute_spy,
    )
    assert compute_spy.call_count == 1
    assert res2["vprg"]["R@10_IoU0.5"] == 15.5

    # Delete preds.json -> cache invalid -> recomputes atomically
    (run_dir / "preds.json").unlink()
    res3 = run_or_reuse_dev_mode(
        prov["mode"],
        out_dir=out_dir,
        expected_provenance=prov,
        manifest_path="synthetic/dev_manifest.json",
        skip_existing=True,
        compute_fn=compute_spy,
    )
    assert compute_spy.call_count == 2
    assert (run_dir / "preds.json").is_file()
    assert res3["vprg"]["R@10_IoU0.5"] == 15.5

    # Changed provenance -> cache invalid -> recomputes atomically
    changed_prov = _make_provenance(manifest_sha256="9" * 64)
    run_or_reuse_dev_mode(
        changed_prov["mode"],
        out_dir=out_dir,
        expected_provenance=changed_prov,
        manifest_path="synthetic/dev_manifest_v2.json",
        skip_existing=True,
        compute_fn=compute_spy,
    )
    assert compute_spy.call_count == 3
    new_rcpt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    assert new_rcpt["manifest_sha256"] == "9" * 64


def test_reconcile_vprg_final_dir_read_only_status_report(tmp_path: Path):
    """reconcile_vprg_final_dir reports per-mode status read-only without mutating files."""
    final_dir = tmp_path / "final_eval"
    final_dir.mkdir()
    lock_file = tmp_path / "lock.json"
    lock_payload = {
        "scripts_sha256": {},
        "locked_config": {
            "modes": ["mode_ok", "mode_incomplete", "mode_missing"],
        },
    }
    lock_file.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")

    # mode_ok: valid preds + eval + receipt (even with legacy bare date timestamp)
    ok_dir = final_dir / "mode_ok"
    ok_dir.mkdir()
    preds_ok = ok_dir / "preds.json"
    eval_ok = ok_dir / "eval.json"
    preds_ok.write_text(json.dumps(_make_preds_payload("mode_ok")), encoding="utf-8")
    eval_ok.write_text(json.dumps(_make_eval_payload("mode_ok")), encoding="utf-8")
    (ok_dir / "receipt.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-14",
                "mode": "mode_ok",
                "sha256": {
                    "preds.json": sha256_file(preds_ok),
                    "eval.json": sha256_file(eval_ok),
                },
            }
        ),
        encoding="utf-8",
    )

    # mode_incomplete: eval + receipt present, preds missing
    inc_dir = final_dir / "mode_incomplete"
    inc_dir.mkdir()
    eval_inc = inc_dir / "eval.json"
    eval_inc.write_text(json.dumps(_make_eval_payload("mode_incomplete")), encoding="utf-8")
    (inc_dir / "receipt.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-14",
                "mode": "mode_incomplete",
                "sha256": {"preds.json": "0" * 64, "eval.json": sha256_file(eval_inc)},
            }
        ),
        encoding="utf-8",
    )

    def _snapshot(root: Path) -> dict[str, str]:
        return {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before_snap = _snapshot(tmp_path)
    report = reconcile_vprg_final_dir(final_dir, lock_file)
    after_snap = _snapshot(tmp_path)

    assert before_snap == after_snap, "reconcile_vprg_final_dir must be strictly read-only!"
    assert report["read_only"] is True
    assert report["overall_status"] == "NEEDS_RECONCILIATION"
    assert report["modes_status"]["mode_ok"]["status"] == "COMPLETE_VERIFIED"
    assert "legacy_date_only_timestamp" in report["modes_status"]["mode_ok"]["warnings"]
    assert report["modes_status"]["mode_incomplete"]["status"] == "INCOMPLETE_NEEDS_RECONCILIATION"
    assert report["modes_status"]["mode_missing"]["status"] == "MISSING_NEEDS_RECONCILIATION"


def test_blocks_locked_val2_extracted_manifest_and_renamed_copy(tmp_path: Path, monkeypatch):
    """Hard-block post-extraction val_2 manifest, renamed byte copies, and vprg_val2 paths before JSON parse."""
    extracted = REPO_ROOT / "work/external_benchmarks/vprg_val2/features_pel/extracted_manifest.json"
    if extracted.is_file():
        assert sha256_file(extracted) == LOCKED_VAL2_EXTRACTED_MANIFEST_SHA256
    else:
        extracted = tmp_path / "vprg_val2" / "features_pel" / "extracted_manifest.json"
        extracted.parent.mkdir(parents=True)
        extracted.write_bytes(b'{"synthetic_locked_manifest": true}')
        monkeypatch.setattr("videntra.benchmarks.vprg_cache.LOCKED_VAL2_EXTRACTED_MANIFEST_SHA256",
                            sha256_file(extracted))

    # Spy: ensure json.loads is NEVER called when checking manifest with lock_file=None
    loads_spy = MagicMock(side_effect=AssertionError("json.loads must not be called on locked manifest"))
    monkeypatch.setattr(json, "loads", loads_spy)

    # 1. Direct path blocked
    with pytest.raises(PermissionError):
        assert_not_locked_val2_manifest(extracted, lock_file=None)
    assert loads_spy.call_count == 0

    # 2. Renamed copy of exact bytes blocked by SHA-256 before reading JSON labels
    renamed = tmp_path / "harmless_dev_manifest.json"
    renamed.write_bytes(extracted.read_bytes())
    with pytest.raises(PermissionError):
        assert_not_locked_val2_manifest(renamed, lock_file=None)
    assert loads_spy.call_count == 0

    # 3. Any file inside a vprg_val2 directory blocked by path guard
    fake_val2_dir = tmp_path / "vprg_val2"
    fake_val2_dir.mkdir(exist_ok=True)
    fake_manifest = fake_val2_dir / "other.json"
    fake_manifest.write_text('{"synthetic": true}\n', encoding="utf-8")
    with pytest.raises(PermissionError):
        assert_not_locked_val2_manifest(fake_manifest, lock_file=None)
    assert loads_spy.call_count == 0

    # 4. Also verify dynamic sibling features_pel/extracted_manifest.json discovery
    monkeypatch.undo()
    dyn_lock_dir = tmp_path / "custom_lock_root"
    (dyn_lock_dir / "features_pel").mkdir(parents=True)
    dyn_lock = dyn_lock_dir / "final_val2_lock.json"
    dyn_lock.write_text("{}\n", encoding="utf-8")
    dyn_extracted = dyn_lock_dir / "features_pel" / "extracted_manifest.json"
    dyn_extracted.write_text('{"dummy_locked": 123}\n', encoding="utf-8")
    renamed_dyn = tmp_path / "renamed_dummy.json"
    renamed_dyn.write_bytes(dyn_extracted.read_bytes())
    with pytest.raises(PermissionError):
        assert_not_locked_val2_manifest(renamed_dyn, lock_file=dyn_lock)


@pytest.mark.parametrize(
    "cfg_override,expected_reason_key",
    [
        ({"dual_softmax": True}, "dual_softmax"),
        ({"rerank_weight": 0.70}, "rerank_weight"),
        ({"rerank_passes": 1}, "rerank_passes"),
    ],
)
def test_rejects_cache_when_rerank_or_dual_softmax_provenance_changes(
    tmp_path: Path, cfg_override: dict, expected_reason_key: str
):
    """Cache must be invalidated whenever dual_softmax, rerank_weight, or rerank_passes changes."""
    cached_prov = _make_provenance(
        config={
            "dual_softmax": False,
            "rerank_weight": 0.0,
            "rerank_passes": 0,
        }
    )
    run_dir = tmp_path / "run_rerank_cfg"
    receipt = _write_valid_run(run_dir, cached_prov)
    assert receipt["config"]["dual_softmax"] is False
    assert receipt["config"]["rerank_weight"] == 0.0
    assert receipt["config"]["rerank_passes"] == 0

    expected = _make_provenance(
        config={
            "dual_softmax": False,
            "rerank_weight": 0.0,
            "rerank_passes": 0,
            **cfg_override,
        }
    )
    res = verify_vprg_cached_run(run_dir, expected_provenance=expected, is_final_locked=False)
    assert not res.ok
    assert any(expected_reason_key in r for r in res.reasons)


def test_rejects_cache_missing_rerank_or_dual_softmax_keys_or_bool_int_mismatch(tmp_path: Path):
    """Receipt missing dual_softmax/rerank_weight/rerank_passes or confusing bool/int must fail."""
    prov = _make_provenance(
        config={
            "dual_softmax": True,
            "rerank_weight": 0.70,
            "rerank_passes": 1,
        }
    )
    run_dir = tmp_path / "run_missing_keys"
    receipt = _write_valid_run(run_dir, prov)

    # Drop rerank_passes from receipt.json -> must invalidate
    missing_rcpt = dict(receipt)
    missing_rcpt["config"] = {k: v for k, v in receipt["config"].items() if k != "rerank_passes"}
    (run_dir / "receipt.json").write_text(json.dumps(missing_rcpt, indent=2) + "\n", encoding="utf-8")
    res_missing = verify_vprg_cached_run(run_dir, expected_provenance=prov, is_final_locked=False)
    assert not res_missing.ok
    assert any("rerank_passes" in r for r in res_missing.reasons)

    # Replace bool True with int 1 in dual_softmax -> must invalidate
    type_rcpt = dict(receipt)
    type_rcpt["config"] = {**receipt["config"], "dual_softmax": 1}
    (run_dir / "receipt.json").write_text(json.dumps(type_rcpt, indent=2) + "\n", encoding="utf-8")
    res_type = verify_vprg_cached_run(run_dir, expected_provenance=prov, is_final_locked=False)
    assert not res_type.ok
    assert any("dual_softmax" in r for r in res_type.reasons)


def test_dev_mode_specs_register_four_verified_modes_and_keep_existing_defaults():
    """Verify the 4 new Dev modes are registered in DEV_MODE_SPECS and existing defaults stay unchanged."""
    from scripts import eval_vprg_benchmark as pinned
    from scripts.eval_vprg_dev import DEV_MODE_SPECS, build_dev_expected_provenance, resolve_dev_mode_spec

    expected_new = {
        "vpg_v5_3bb_rr070": (("pe_bigg", "pe_l", "sig400"), False, 0.70, pinned.DEFAULT_V5_DIR),
        "vpg_v5_3bb_ds_rr070": (("pe_bigg", "pe_l", "sig400"), True, 0.70, pinned.DEFAULT_V5_DIR),
        "vpg_v5_pel_1bb_ft_rr050": (("pe_l",), False, 0.50, pinned.DEFAULT_V5_PEL_1BB_DIR),
        "vpg_v5_pel_1bb_ft_rr070": (("pe_l",), False, 0.70, pinned.DEFAULT_V5_PEL_1BB_DIR),
    }
    assert set(expected_new.keys()).issubset(set(DEV_MODE_SPECS.keys()))

    for mode_name, (backbones, ds, rr, gdir) in expected_new.items():
        spec = resolve_dev_mode_spec(mode_name)
        assert tuple(spec["backbones"]) == backbones
        assert spec["use_dual_softmax"] is ds
        assert spec["rerank_weight"] == pytest.approx(rr)
        assert spec["grounder_dir"] == gdir
        prov = build_dev_expected_provenance(mode_name, manifest_sha256="a" * 64, code_sha256="b" * 64)
        assert prov["config"]["dual_softmax"] is ds
        assert prov["config"]["use_dual_softmax"] is ds
        assert prov["config"]["rerank_weight"] == pytest.approx(rr)
        assert prov["config"]["rerank_passes"] == 1

    # Existing mode defaults must stay 100% unchanged
    for existing in ("vpg_v5_3bb", "vpg_v5_3bb_h1", "vpg_v5_pel_1bb_ft", "vpg_v5_pel_1bb_ft_h1"):
        base_spec = pinned.resolve_mode_spec(existing)
        dev_spec = resolve_dev_mode_spec(existing)
        assert dev_spec == base_spec


def test_dev_runner_cli_overrides_dual_softmax_and_single_pass_rerank(tmp_path: Path, monkeypatch):
    """Verify --dual-softmax and --rerank-weight CLI flags override provenance and enforce 1-pass rerank."""
    import numpy as np
    from scripts import eval_vprg_benchmark as pinned
    from scripts import eval_vprg_dev as dev

    # Build minimal synthetic dev manifest (2 queries, 2 videos)
    manifest_path = tmp_path / "dev_synth.json"
    manifest_doc = {
        "queries": [
            {"video_id": "v1", "sentences": ["a person walks"], "timestamps": [[0.0, 2.0]]},
            {"video_id": "v2", "sentences": ["a dog runs"], "timestamps": [[1.0, 3.0]]},
        ],
        "gallery_items": [
            {"video_id": "v1", "feature_item_id": "v1", "npz_shard": "unused.npz"},
            {"video_id": "v2", "feature_item_id": "v2", "npz_shard": "unused.npz"},
        ],
    }
    manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")

    # Mock pure pinned helpers so no GPU/features are needed
    monkeypatch.setattr(pinned, "load_gallery_features_and_texts", lambda m, d, b: (
        {"v1": {"duration_sec": 4.0}, "v2": {"duration_sec": 4.0}},
        {},
    ))
    monkeypatch.setattr(
        pinned,
        "compute_paragraph_similarity_matrix",
        lambda *a, **kw: np.array([[0.9, 0.2], [0.1, 0.8]], dtype=np.float32),
    )
    ds_spy = MagicMock(side_effect=lambda mat: mat)
    monkeypatch.setattr(pinned, "apply_dual_softmax_and_qbnorm", ds_spy)
    monkeypatch.setattr(
        pinned,
        "_ground_vpg_model",
        lambda *a, **kw: (
            [{"v1": [(0.0, 2.0)], "v2": [(0.0, 2.0)]}, {"v1": [(1.0, 3.0)], "v2": [(1.0, 3.0)]}],
            [[("v1", 0.9), ("v2", 0.1)], [("v2", 0.8), ("v1", 0.2)]],
            {"K10_total": 4, "K10_valid": 4, "K100_total": 4, "K100_valid": 4},
        ),
    )
    rr_spy = MagicMock(side_effect=lambda ranked, *a, **kw: ranked)
    monkeypatch.setattr(pinned, "_apply_match_score_rerank", rr_spy)

    # 1. Explicit --dual-softmax on --rerank-weight 0.70 -> DS called once, rerank called STRICTLY 1 time
    out1 = tmp_path / "out1"
    dev.main(
        [
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out1),
            "--modes",
            "vpg_v5_3bb",
            "--device",
            "cpu",
            "--dual-softmax",
            "on",
            "--rerank-weight",
            "0.70",
        ]
    )
    assert ds_spy.call_count == 1
    assert rr_spy.call_count == 1
    assert rr_spy.call_args.kwargs["rerank_weight"] == pytest.approx(0.70)
    rcpt1 = json.loads((out1 / "vpg_v5_3bb" / "receipt.json").read_text(encoding="utf-8"))
    ev1 = json.loads((out1 / "vpg_v5_3bb" / "eval.json").read_text(encoding="utf-8"))
    assert rcpt1["config"]["dual_softmax"] is True
    assert rcpt1["config"]["use_dual_softmax"] is True
    assert rcpt1["config"]["rerank_weight"] == pytest.approx(0.70)
    assert rcpt1["config"]["rerank_passes"] == 1
    assert ev1["h1_primary"]["rerank_passes"] == 1
    assert ev1["h1_extra_rerank"] is None

    # 2. Explicit --dual-softmax off --rerank-weight 0.0 on DS+rr mode -> DS called 0 times, rerank 0 times
    ds_spy.reset_mock()
    rr_spy.reset_mock()
    out2 = tmp_path / "out2"
    dev.main(
        [
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out2),
            "--modes",
            "vpg_v5_3bb_ds_rr070",
            "--device",
            "cpu",
            "--dual-softmax",
            "off",
            "--rerank-weight",
            "0.0",
        ]
    )
    assert ds_spy.call_count == 0
    assert rr_spy.call_count == 0
    rcpt2 = json.loads((out2 / "vpg_v5_3bb_ds_rr070" / "receipt.json").read_text(encoding="utf-8"))
    assert rcpt2["config"]["dual_softmax"] is False
    assert rcpt2["config"]["use_dual_softmax"] is False
    assert rcpt2["config"]["rerank_weight"] == pytest.approx(0.0)
    assert rcpt2["config"]["rerank_passes"] == 0

    # 3. Registered DEV_MODE_SPECS mode with auto flags -> strictly 1 pass, no silent extra_rerank
    ds_spy.reset_mock()
    rr_spy.reset_mock()
    out3 = tmp_path / "out3"
    dev.main(
        [
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out3),
            "--modes",
            "vpg_v5_3bb_ds_rr070",
            "--device",
            "cpu",
        ]
    )
    assert ds_spy.call_count == 1
    assert rr_spy.call_count == 1
    assert rr_spy.call_args.kwargs["rerank_weight"] == pytest.approx(0.70)
    ev3 = json.loads((out3 / "vpg_v5_3bb_ds_rr070" / "eval.json").read_text(encoding="utf-8"))
    assert ev3["h1_extra_rerank"] is None

    # 4. Negative or non-finite rerank-weight must raise ValueError
    with pytest.raises(ValueError):
        dev.build_dev_expected_provenance(
            "vpg_v5_3bb", manifest_sha256="a" * 64, code_sha256="b" * 64, rerank_weight=-0.1
        )
    with pytest.raises(ValueError):
        dev.build_dev_expected_provenance(
            "vpg_v5_3bb", manifest_sha256="a" * 64, code_sha256="b" * 64, rerank_weight=float("nan")
        )
