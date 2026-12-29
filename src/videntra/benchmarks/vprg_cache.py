"""VPRG cache integrity verification, v2.0.0 provenance receipts, and read-only final audit.

Design invariants:
- Never imports `videntra.evaluation` (preserves runtime/evaluator isolation).
- Reuses `sha256_file` and `atomic_write_text` from existing runtime/registry helpers.
- Locked final runs (`is_final_locked=True`) NEVER reuse unverified cache and NEVER auto-rerun:
  any missing/corrupt/mismatched file raises `FinalEvidenceReconciliationError`.
- `reconcile_vprg_final_dir` is strictly read-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from videntra.registry.store import sha256_file
from videntra.runtime.checkpointing import atomic_write_text

REPO_ROOT = Path(__file__).resolve().parents[3]
VPRG_RECEIPT_SCHEMA_VERSION = "2.0.0"
VPRG_REQUIRED_FILES: tuple[str, ...] = ("preds.json", "eval.json")
VPRG_RERANK_CONFIG_KEYS: tuple[str, ...] = ("dual_softmax", "rerank_weight", "rerank_passes")
LOCKED_VAL2_ANNOTATION_SHA256 = "08fe56568bc92dd02a6150fe1094457a5f2ac72975b8778a922bc9a65aa7f0e9"
LOCKED_VAL2_EXTRACT_MANIFEST_SHA256 = "e302970366622ed852db6490f326b09bb4568eaaa9bee18806eeea213f39f6ad"
LOCKED_VAL2_EXTRACTED_MANIFEST_SHA256 = "8ba1a885c61dcaadc355a02d4bfd7a6413162fa16817b37e6f6c1a6fa4d7eea0"
DEFAULT_VAL2_LOCK_PATH = REPO_ROOT / "work/external_benchmarks/vprg_val2/final_val2_lock.json"


class FinalEvidenceReconciliationError(RuntimeError):
    """Raised when a locked final VPRG run is missing, incomplete, or fails integrity checks."""


@dataclass(frozen=True)
class CacheCheckResult:
    """Result of verifying a cached VPRG run directory."""

    ok: bool
    reasons: tuple[str, ...] = ()
    receipt: dict[str, Any] | None = None
    status: str = "VERIFIED"


def _normalize_json(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


def _json_values_equal(left: Any, right: Any) -> bool:
    """Strict structural JSON equality that rejects bool-vs-int collisions (e.g. True vs 1)."""
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_values_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left.keys()) == set(right.keys()) and all(
            _json_values_equal(left[k], right[k]) for k in left
        )
    return left == right


def _load_json_mapping(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{path.name}: invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, f"{path.name}: expected JSON object, got {type(data).__name__}"
    return data, None


def parse_utc_iso_timestamp(raw: Any) -> datetime | None:
    """Parse a strict ISO-8601 UTC timestamp (rejects bare dates like '2026-12-14')."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or ("T" not in text and "t" not in text and " " not in text):
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        return None
    return dt


def compute_checkpoints_sha256(grounder_dir: Path | None) -> dict[str, str]:
    """Compute sorted filename -> SHA-256 map for all `.pt` checkpoints in `grounder_dir`."""
    if grounder_dir is None:
        return {}
    g_dir = Path(grounder_dir)
    if not g_dir.is_dir():
        return {}
    return {p.name: sha256_file(p) for p in sorted(g_dir.glob("*.pt")) if p.is_file()}


def compute_combined_code_sha256(*paths: Path) -> str:
    """Compute deterministic combined SHA-256 across one or more source files."""
    h = hashlib.sha256()
    for path in sorted((Path(p).resolve() for p in paths), key=lambda p: p.as_posix()):
        h.update(path.name.encode("utf-8"))
        h.update(b":")
        h.update(sha256_file(path).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def assert_not_locked_val2_manifest(
    manifest_path: Path,
    *,
    lock_file: Path | None = DEFAULT_VAL2_LOCK_PATH,
) -> str:
    """Hash `manifest_path` BEFORE reading its contents and hard-block locked val_2 paths/hashes."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {m_path}")

    resolved_parts = {part.lower() for part in m_path.resolve().parts}
    if "vprg_val2" in resolved_parts or m_path.name.lower() == "val_2.json":
        raise PermissionError(
            f"Refusing to run dev runner on locked val_2 path {m_path}."
        )

    actual_sha = sha256_file(m_path).lower()

    forbidden: set[str] = {
        LOCKED_VAL2_ANNOTATION_SHA256,
        LOCKED_VAL2_EXTRACT_MANIFEST_SHA256,
        LOCKED_VAL2_EXTRACTED_MANIFEST_SHA256,
    }
    if lock_file is not None and Path(lock_file).is_file():
        lock_p = Path(lock_file)
        lock_doc, _ = _load_json_mapping(lock_p)
        if lock_doc:
            for key in ("val2_annotation_sha256", "extract_manifest_sha256"):
                val = lock_doc.get(key)
                if isinstance(val, str) and len(val.strip()) == 64:
                    forbidden.add(val.strip().lower())
        sibling_extracted = lock_p.parent / "features_pel" / "extracted_manifest.json"
        if sibling_extracted.is_file():
            forbidden.add(sha256_file(sibling_extracted).lower())

    if actual_sha in forbidden:
        raise PermissionError(
            f"Refusing to run dev runner on locked val_2 manifest {m_path} "
            f"(sha256={actual_sha})."
        )
    return actual_sha


def write_json_atomic(path: Path, payload: Any, *, indent: int | None = 2) -> str:
    """Atomically write JSON (temp -> flush -> fsync -> os.replace) and return its SHA-256."""
    text = json.dumps(payload, indent=indent) + "\n"
    dst = atomic_write_text(text, Path(path), encoding="utf-8")
    return sha256_file(dst)


def build_vprg_receipt(
    *,
    preds_sha256: str,
    eval_sha256: str,
    receipt_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct a v2.0.0 VPRG receipt with real UTC ISO-8601 timestamp and full provenance."""
    now_utc = datetime.now(timezone.utc).isoformat()
    norm_cfg = _normalize_json(dict(receipt_fields["config"]))
    norm_cfg.setdefault("dual_softmax", bool(norm_cfg.get("use_dual_softmax", False)))
    norm_cfg.setdefault("rerank_weight", 0.0)
    norm_cfg.setdefault("rerank_passes", 0)
    payload: dict[str, Any] = {
        "schema_version": VPRG_RECEIPT_SCHEMA_VERSION,
        "generated_at_utc": now_utc,
        "mode": str(receipt_fields["mode"]),
        "split_kind": str(receipt_fields["split_kind"]),
        "manifest_path": str(receipt_fields["manifest_path"]),
        "manifest_sha256": str(receipt_fields["manifest_sha256"]).lower(),
        "code_sha256": str(receipt_fields["code_sha256"]).lower(),
        "evaluator_version": str(receipt_fields["evaluator_version"]),
        "config": norm_cfg,
        "required_files": list(VPRG_REQUIRED_FILES),
        "sha256": {
            "preds.json": str(preds_sha256).lower(),
            "eval.json": str(eval_sha256).lower(),
        },
    }
    passthrough_keys = (
        "device",
        "gpu_name",
        "num_queries",
        "num_sentences",
        "num_gallery",
        "elapsed_sec",
        "peak_vram_allocated_mib",
        "peak_vram_reserved_mib",
        "valid_span_counts_by_k",
        "permutation_invariance_passed",
    )
    for key in passthrough_keys:
        if key in receipt_fields:
            payload[key] = _normalize_json(receipt_fields[key])
    return payload


def write_vprg_run_artifacts_atomic(
    run_dir: Path,
    *,
    preds_payload: Mapping[str, Any],
    eval_payload: Mapping[str, Any],
    receipt_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Write `preds.json`, `eval.json`, and v2.0.0 `receipt.json` atomically with verified hashes."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    preds_sha = write_json_atomic(target_dir / "preds.json", preds_payload, indent=None)
    eval_sha = write_json_atomic(target_dir / "eval.json", eval_payload, indent=2)
    receipt = build_vprg_receipt(
        preds_sha256=preds_sha,
        eval_sha256=eval_sha,
        receipt_fields=receipt_fields,
    )
    write_json_atomic(target_dir / "receipt.json", receipt, indent=2)
    return receipt


def verify_vprg_cached_run(
    run_dir: Path,
    *,
    expected_provenance: Mapping[str, Any],
    is_final_locked: bool = False,
    allow_legacy_timestamp_for_audit: bool = False,
) -> CacheCheckResult:
    """Verify cache completeness, SHA-256 integrity, timestamp, and provenance match."""
    target_dir = Path(run_dir)
    reasons: list[str] = []

    receipt_path = target_dir / "receipt.json"
    eval_path = target_dir / "eval.json"
    preds_path = target_dir / "preds.json"

    for p in (receipt_path, eval_path, preds_path):
        if not p.is_file():
            reasons.append(f"missing required file: {p.name}")

    receipt_data: dict[str, Any] | None = None
    if receipt_path.is_file():
        receipt_data, err = _load_json_mapping(receipt_path)
        if err:
            reasons.append(err)
    if eval_path.is_file():
        _, err = _load_json_mapping(eval_path)
        if err:
            reasons.append(err)
    if preds_path.is_file():
        _, err = _load_json_mapping(preds_path)
        if err:
            reasons.append(err)

    if receipt_data is not None:
        # 1. Verify SHA-256 of ALL required files (preds.json & eval.json)
        sha_map = receipt_data.get("sha256")
        if not isinstance(sha_map, dict):
            reasons.append("receipt.json: missing or invalid 'sha256' mapping")
        else:
            for req_name in VPRG_REQUIRED_FILES:
                req_path = target_dir / req_name
                recorded = sha_map.get(req_name)
                if not isinstance(recorded, str) or not recorded.strip():
                    reasons.append(f"receipt.json: missing sha256 entry for {req_name}")
                    continue
                if req_path.is_file():
                    actual = sha256_file(req_path).lower()
                    if actual != recorded.strip().lower():
                        reasons.append(
                            f"{req_name}: sha256 mismatch (recorded={recorded.strip().lower()}, actual={actual})"
                        )

        # 2. Verify required_files declaration when schema 2.0.0 is present
        req_declared = receipt_data.get("required_files")
        if req_declared is not None:
            if not isinstance(req_declared, list) or not set(VPRG_REQUIRED_FILES).issubset(set(req_declared)):
                reasons.append(f"receipt.json: required_files incomplete ({req_declared!r})")

        # 3. Verify real ISO-8601 UTC timestamp
        ts_utc = parse_utc_iso_timestamp(receipt_data.get("generated_at_utc"))
        if ts_utc is None:
            legacy_ts = receipt_data.get("generated_at")
            if not (allow_legacy_timestamp_for_audit and isinstance(legacy_ts, str) and legacy_ts.strip()):
                reasons.append(
                    "receipt.json: missing or invalid UTC ISO-8601 timestamp in 'generated_at_utc'"
                )

        # 4. Verify exact provenance match
        for field in ("mode", "split_kind", "manifest_sha256", "code_sha256", "evaluator_version"):
            if field in expected_provenance:
                exp_val = expected_provenance[field]
                got_val = receipt_data.get(field)
                if isinstance(exp_val, str) and isinstance(got_val, str):
                    if field.endswith("_sha256"):
                        ok_match = exp_val.lower() == got_val.lower()
                    else:
                        ok_match = exp_val == got_val
                else:
                    ok_match = exp_val == got_val
                if not ok_match:
                    reasons.append(f"{field}: provenance mismatch (expected={exp_val!r}, got={got_val!r})")

        # 5. Verify config fields (explicitly checking rerank/dual_softmax keys and bool-vs-int types)
        exp_cfg = expected_provenance.get("config")
        if isinstance(exp_cfg, Mapping):
            got_cfg = receipt_data.get("config")
            if not isinstance(got_cfg, Mapping):
                reasons.append("config: missing or invalid mapping in receipt.json")
            else:
                norm_exp = _normalize_json(dict(exp_cfg))
                norm_got = _normalize_json(dict(got_cfg))
                for cfg_key in VPRG_RERANK_CONFIG_KEYS:
                    if cfg_key in norm_exp:
                        exp_val = norm_exp[cfg_key]
                        if cfg_key not in norm_got or not _json_values_equal(norm_got[cfg_key], exp_val):
                            reasons.append(
                                f"config.{cfg_key}: mismatch (expected={exp_val!r}, got={norm_got.get(cfg_key)!r})"
                            )
                for cfg_key, exp_val in norm_exp.items():
                    if cfg_key in VPRG_RERANK_CONFIG_KEYS:
                        continue
                    if cfg_key not in norm_got or not _json_values_equal(norm_got[cfg_key], exp_val):
                        reasons.append(
                            f"config.{cfg_key}: mismatch (expected={exp_val!r}, got={norm_got.get(cfg_key)!r})"
                        )

    if reasons:
        if is_final_locked:
            raise FinalEvidenceReconciliationError(
                f"Locked final VPRG run at {target_dir} failed verification — "
                f"HALTED for reconciliation (no reuse, no auto-rerun): {'; '.join(reasons)}"
            )
        return CacheCheckResult(
            ok=False,
            reasons=tuple(reasons),
            receipt=receipt_data,
            status="INVALID_CACHE",
        )

    return CacheCheckResult(ok=True, reasons=(), receipt=receipt_data, status="VERIFIED")


def reconcile_vprg_final_dir(
    final_dir: Path,
    lock_file: Path = DEFAULT_VAL2_LOCK_PATH,
) -> dict[str, Any]:
    """Read-only auditor comparing `final_dir` against `final_val2_lock.json`."""
    f_dir = Path(final_dir)
    l_path = Path(lock_file)
    if not l_path.is_file():
        raise FileNotFoundError(f"Lock file not found: {l_path}")
    lock_sha = sha256_file(l_path)
    lock_doc, lock_err = _load_json_mapping(l_path)
    if lock_err or lock_doc is None:
        raise ValueError(f"Invalid lock file {l_path}: {lock_err}")

    scripts_integrity: dict[str, dict[str, Any]] = {}
    all_scripts_ok = True
    for script_name, expected_sha in sorted((lock_doc.get("scripts_sha256") or {}).items()):
        sp = REPO_ROOT / "scripts" / script_name
        if not sp.is_file():
            scripts_integrity[script_name] = {
                "ok": False,
                "expected_sha256": expected_sha,
                "actual_sha256": None,
                "reason": "missing",
            }
            all_scripts_ok = False
        else:
            actual_sha = sha256_file(sp)
            matched = actual_sha.lower() == str(expected_sha).lower()
            scripts_integrity[script_name] = {
                "ok": matched,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
            }
            if not matched:
                all_scripts_ok = False

    locked_cfg = lock_doc.get("locked_config") or {}
    expected_modes: list[str] = [str(m) for m in locked_cfg.get("modes", [])]

    modes_status: dict[str, dict[str, Any]] = {}
    all_modes_ok = True
    for mode in expected_modes:
        mode_dir = f_dir / mode
        present_files = {
            name: (mode_dir / name).is_file()
            for name in ("preds.json", "eval.json", "receipt.json")
        }
        if not mode_dir.is_dir() or not any(present_files.values()):
            modes_status[mode] = {
                "status": "MISSING_NEEDS_RECONCILIATION",
                "present_files": present_files,
                "reasons": ["mode directory or all required files missing"],
                "warnings": [],
                "receipt_schema": None,
                "sha256_verified": {},
            }
            all_modes_ok = False
            continue

        reasons: list[str] = []
        warnings: list[str] = []
        sha_verified: dict[str, bool] = {}

        for name, exists in present_files.items():
            if not exists:
                reasons.append(f"missing required file: {name}")

        receipt_doc: dict[str, Any] | None = None
        if present_files["receipt.json"]:
            receipt_doc, err = _load_json_mapping(mode_dir / "receipt.json")
            if err:
                reasons.append(err)
        if present_files["eval.json"]:
            eval_doc, err = _load_json_mapping(mode_dir / "eval.json")
            if err:
                reasons.append(err)
            elif eval_doc and eval_doc.get("mode") not in (None, mode):
                reasons.append(f"eval.json mode mismatch: {eval_doc.get('mode')!r} != {mode!r}")
        if present_files["preds.json"]:
            preds_doc, err = _load_json_mapping(mode_dir / "preds.json")
            if err:
                reasons.append(err)
            elif preds_doc and preds_doc.get("mode") not in (None, mode):
                reasons.append(f"preds.json mode mismatch: {preds_doc.get('mode')!r} != {mode!r}")

        receipt_schema: str | None = None
        if receipt_doc is not None:
            if receipt_doc.get("mode") != mode:
                reasons.append(f"receipt.json mode mismatch: {receipt_doc.get('mode')!r} != {mode!r}")
            receipt_schema = str(receipt_doc.get("schema_version") or "legacy_1.0")
            if parse_utc_iso_timestamp(receipt_doc.get("generated_at_utc")) is None:
                if isinstance(receipt_doc.get("generated_at"), str) and receipt_doc["generated_at"].strip():
                    warnings.append("legacy_date_only_timestamp")
                else:
                    warnings.append("missing_utc_timestamp")
            if receipt_schema != VPRG_RECEIPT_SCHEMA_VERSION:
                warnings.append(f"legacy_receipt_schema:{receipt_schema}")

            sha_map = receipt_doc.get("sha256")
            if not isinstance(sha_map, dict):
                reasons.append("receipt.json: missing or invalid 'sha256' mapping")
            else:
                for req_name in VPRG_REQUIRED_FILES:
                    recorded = sha_map.get(req_name)
                    if not isinstance(recorded, str) or not recorded.strip():
                        reasons.append(f"receipt.json: missing sha256 entry for {req_name}")
                        sha_verified[req_name] = False
                    elif present_files[req_name]:
                        actual = sha256_file(mode_dir / req_name).lower()
                        ok_hash = actual == recorded.strip().lower()
                        sha_verified[req_name] = ok_hash
                        if not ok_hash:
                            reasons.append(
                                f"{req_name}: sha256 mismatch (recorded={recorded.strip().lower()}, actual={actual})"
                            )
                    else:
                        sha_verified[req_name] = False

        if reasons:
            status = "INCOMPLETE_NEEDS_RECONCILIATION"
            all_modes_ok = False
        else:
            status = "COMPLETE_VERIFIED"

        modes_status[mode] = {
            "status": status,
            "present_files": present_files,
            "reasons": reasons,
            "warnings": warnings,
            "receipt_schema": receipt_schema,
            "timestamp": (
                receipt_doc.get("generated_at_utc") or receipt_doc.get("generated_at")
                if receipt_doc
                else None
            ),
            "sha256_verified": sha_verified,
            "elapsed_sec": receipt_doc.get("elapsed_sec") if receipt_doc else None,
            "num_queries": receipt_doc.get("num_queries") if receipt_doc else None,
            "num_sentences": receipt_doc.get("num_sentences") if receipt_doc else None,
        }

    unexpected_dirs: list[str] = []
    if f_dir.is_dir():
        unexpected_dirs = sorted(
            p.name for p in f_dir.iterdir() if p.is_dir() and p.name not in set(expected_modes)
        )

    return {
        "read_only": True,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_dir": str(f_dir.as_posix()),
        "lock_file": str(l_path.as_posix()),
        "lock_sha256": lock_sha,
        "scripts_integrity": scripts_integrity,
        "overall_status": "COMPLETE_VERIFIED" if (all_modes_ok and all_scripts_ok) else "NEEDS_RECONCILIATION",
        "modes_expected": expected_modes,
        "modes_status": modes_status,
        "unexpected_dirs": unexpected_dirs,
    }
