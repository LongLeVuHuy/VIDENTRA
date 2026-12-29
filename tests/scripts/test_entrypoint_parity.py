"""Entry point and data-path parity tests after P5 reorganization."""
from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys

import pytest

from videntra.config.paths import (
    resolve_env_db_path,
    resolve_env_faiss_path,
    resolve_processed_root,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("legacy_mod", "canonical_mod"),
    [
        ("scripts.run_activitynet_videocomp_pipeline", "experiments.activitynet.run_activitynet_videocomp_pipeline"),
        ("scripts.run_activitynet_grounder_upgrade", "experiments.activitynet.run_activitynet_grounder_upgrade"),
        ("scripts.diagnose_core_bottlenecks", "experiments.diagnostics.diagnose_core_bottlenecks"),
        ("scripts.ablate_h1_multiscale_fusion", "experiments.ablations.ablate_h1_multiscale_fusion"),
        ("scripts.benchmark_local_unified", "scripts.benchmark.benchmark_local_unified"),
        ("scripts.run_validation_benchmark", "scripts.benchmark.run_validation_benchmark"),
        ("scripts.verify_asset_roots", "scripts.maintenance.verify_asset_roots"),
        ("scripts.extract_all_keyframes", "scripts.prepare.extract_all_keyframes"),
        ("scripts.train_vpg_transformer", "scripts.train.train_vpg_transformer"),
    ],
)
def test_legacy_shim_and_canonical_module_resolve_identically(legacy_mod: str, canonical_mod: str) -> None:
    m_legacy = importlib.import_module(legacy_mod)
    m_canon = importlib.import_module(canonical_mod)
    assert m_legacy is m_canon
    for attr in ("_REPO_ROOT", "REPO_ROOT", "PROJECT_ROOT"):
        if hasattr(m_canon, attr):
            val = Path(getattr(m_canon, attr))
            assert (val / "pyproject.toml").is_file(), f"{canonical_mod}.{attr}={val} is not repo root!"


def test_evaluate_package_reexports_standalone_main() -> None:
    m_pkg = importlib.import_module("scripts.evaluate")
    m_mod = importlib.import_module("scripts.evaluate.evaluate")
    assert m_pkg.main is m_mod.main
    assert (_REPO_ROOT / "scripts" / "evaluate.py").is_file()


def test_env_path_overrides_use_tmp_fixture_without_touching_real_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = tmp_path / "catalog" / "corpus_metadata.db"
    fake_faiss = tmp_path / "visual_keyframes" / "frames.index"
    fake_db.parent.mkdir(parents=True, exist_ok=True)
    fake_faiss.parent.mkdir(parents=True, exist_ok=True)
    fake_db.write_bytes(b"")
    fake_faiss.write_bytes(b"")

    monkeypatch.setenv("VIDENTRA_DB_PATH", str(fake_db))
    monkeypatch.setenv("VIDENTRA_FAISS_PATH", str(fake_faiss))
    monkeypatch.setenv("VIDENTRA_MODEL_DIR", str(tmp_path / "models"))

    assert Path(resolve_env_db_path(None)) == fake_db
    assert Path(resolve_env_faiss_path(None)) == fake_faiss
    assert resolve_processed_root(fake_db) == tmp_path


def test_cli_module_entrypoints_succeed() -> None:
    for args in (["-m", "videntra", "--help"], ["-m", "videntra", "doctor"]):
        proc = subprocess.run([sys.executable, *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{args} failed:\n{proc.stderr}\n{proc.stdout}"
