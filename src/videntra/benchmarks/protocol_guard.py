"""Fail-closed split isolation (P0-1) and final-eval-once guard (P0-2) for TVR benchmarks.

This module MUST stay independent of `videntra.evaluation` and `work.*` packages.
All split classifications operate on raw binary SHA-256 digests before any JSONL
annotation text or labels are read or parsed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Literal, Mapping, Sequence

from videntra.registry.store import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SHA256SUMS_PATH = REPO_ROOT / "benchmark/protocol_locks/SHA256SUMS.json"
DEFAULT_TVR_DEV_RECEIPT_PATH = REPO_ROOT / "work/external_benchmarks/tvr_dev/split_receipt.json"
DEFAULT_FINAL_GUARD_ROOT = REPO_ROOT / "work/checkpoints/final_eval_guards"

_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_BANNED_SHORTLIST_SUBSTRINGS = ("train_select100_top2000", "tvr_train_select100")
_FINAL_OUTPUT_PATTERNS = ("tvr_val_final_metrics.json", "preds_top100_*.json")

RunMode = Literal["train_dev", "train_only", "eval_dev", "eval_final_val"]
_VALID_MODES = ("train_dev", "train_only", "eval_dev", "eval_final_val")


class FinalEvalGuardError(RuntimeError):
    """Base error raised by `FinalEvalOnceGuard`."""


class FinalEvalAlreadyRunningError(FinalEvalGuardError):
    """Raised when another process currently holds the final-eval atomic lock."""


class FinalEvalAlreadyExecutedError(FinalEvalGuardError):
    """Raised when the final evaluation has already completed or final outputs exist."""


class FinalEvalReconciliationRequiredError(FinalEvalGuardError):
    """Raised when a prior final evaluation stopped mid-run or failed partially."""


@dataclass(frozen=True)
class TrustedSplitRegistry:
    """Canonical SHA-256 map for TVR splits and the pinned Track 2 protocol lock."""

    split_hashes: dict[str, str]
    hash_to_split: dict[str, str]
    track2_lock_path: Path
    track2_lock_sha256: str


@dataclass(frozen=True)
class VerifiedRunContract:
    """Immutable receipt returned after pre-read split & lock contract validation."""

    mode: RunMode
    train_split: str | None
    train_sha256: str | None
    eval_split: str | None
    eval_sha256: str | None
    vr_top100_path: Path | None
    lock_sha256: str | None
    lock_file: Path | None


def _atomic_write_json(payload: Mapping[str, Any], dst_path: Path) -> Path:
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    text = json.dumps(dict(payload), indent=2) + "\n"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def verify_hex_sha256(digest: str | None, *, field_name: str = "sha256") -> str:
    """Validate and normalize a strict 64-character lowercase hexadecimal SHA-256 digest."""
    if not isinstance(digest, str):
        raise ValueError(f"Invalid {field_name}: expected 64-char hex SHA-256 string, got {type(digest).__name__}.")
    norm = digest.strip().lower()
    if not _HEX_SHA256_RE.match(norm):
        raise ValueError(f"Invalid {field_name}: must match ^[0-9a-f]{{64}}$ (got length {len(norm)}).")
    return norm


def _resolve_registry_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_trusted_split_registry(
    sha256sums_path: Path = DEFAULT_SHA256SUMS_PATH,
    tvr_dev_receipt_path: Path = DEFAULT_TVR_DEV_RECEIPT_PATH,
) -> TrustedSplitRegistry:
    """Load canonical trusted TVR split hashes and Track 2 lock hash from receipt files."""
    sums_p = Path(sha256sums_path)
    receipt_p = Path(tvr_dev_receipt_path)
    if not sums_p.is_file():
        raise FileNotFoundError(f"Trusted SHA256SUMS file not found: {sums_p}")
    if not receipt_p.is_file():
        raise FileNotFoundError(f"Trusted TVR dev split receipt not found: {receipt_p}")

    sums_doc = json.loads(sums_p.read_text(encoding="utf-8"))
    receipt_doc = json.loads(receipt_p.read_text(encoding="utf-8"))

    lock_entry = sums_doc["protocol_locks"]["track2_vcmr_tvr_val.lock.json"]
    track2_lock_path = _resolve_registry_path(str(lock_entry["path"]))
    track2_lock_sha256 = verify_hex_sha256(
        str(lock_entry["sha256"]),
        field_name="protocol_locks.track2_vcmr_tvr_val.lock.json.sha256",
    )

    ann = sums_doc["track2_tvr_annotations"]
    dev_out = receipt_doc["outputs"]
    split_hashes = {
        "tvr_train_release": verify_hex_sha256(ann["tvr_train_release.jsonl"]["sha256"], field_name="tvr_train_release.sha256"),
        "tvr_val_release": verify_hex_sha256(ann["tvr_val_release.jsonl"]["sha256"], field_name="tvr_val_release.sha256"),
        "tvr_test_public_release": verify_hex_sha256(
            ann["tvr_test_public_release.jsonl"]["sha256"],
            field_name="tvr_test_public_release.sha256",
        ),
        "tvr_train_sub": verify_hex_sha256(dev_out["tvr_train_sub.jsonl"]["sha256"], field_name="tvr_train_sub.sha256"),
        "tvr_dev": verify_hex_sha256(dev_out["tvr_dev.jsonl"]["sha256"], field_name="tvr_dev.sha256"),
    }

    hash_to_split: dict[str, str] = {}
    for split_name, digest in split_hashes.items():
        if digest in hash_to_split:
            raise ValueError(
                f"Trusted split registry hash collision between `{hash_to_split[digest]}` and `{split_name}`."
            )
        hash_to_split[digest] = split_name

    return TrustedSplitRegistry(
        split_hashes=split_hashes,
        hash_to_split=hash_to_split,
        track2_lock_path=track2_lock_path,
        track2_lock_sha256=track2_lock_sha256,
    )


def classify_tvr_split_by_hash(path: Path | str, registry: TrustedSplitRegistry) -> str:
    """Classify a TVR JSONL file strictly by binary SHA-256 without parsing label contents."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"TVR split file not found: {p}")
    digest = sha256_file(p)
    return registry.hash_to_split.get(digest, "unknown")


def verify_shortlist_path_contract(
    path: Path | str,
    *,
    allow_locked_val: bool = False,
    lock_sha256: str | None = None,
) -> Path:
    """Validate a VR shortlist path against known leaked and unauthorized locked paths."""
    p = Path(path)
    norm = str(p).replace("\\", "/").lower()
    if any(tok in norm for tok in _BANNED_SHORTLIST_SUBSTRINGS):
        raise ValueError(
            f"Refusing leaked CONQUER shortlist `{p}`: train_select100_top2000 has Train->Dev leakage."
        )
    if "tvr_val" in norm and not allow_locked_val:
        raise ValueError(
            f"Refusing locked validation path `{p}` without explicit --allow-locked-val and lock SHA-256."
        )
    if allow_locked_val:
        verify_hex_sha256(lock_sha256, field_name="lock_sha256")
    return p


def validate_tvr_run_contract(
    *,
    mode: RunMode,
    train_jsonl: Path | str | None = None,
    eval_jsonl: Path | str | None = None,
    vr_top100_path: Path | str | None = None,
    allow_full_train: bool = False,
    allow_locked_val: bool = False,
    lock_sha256: str | None = None,
    lock_file: Path | str | None = None,
    registry: TrustedSplitRegistry | None = None,
) -> VerifiedRunContract:
    """Enforce split isolation and lock verification BEFORE opening any JSONL label file."""
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported TVR run mode `{mode}`: expected one of {_VALID_MODES}.")

    reg = load_trusted_split_registry() if registry is None else registry

    # 1. Verify shortlist path before touching any split file.
    verified_vr_path: Path | None = None
    if vr_top100_path is not None:
        allow_val_shortlist = mode == "eval_final_val" and bool(allow_locked_val)
        verified_vr_path = verify_shortlist_path_contract(
            vr_top100_path,
            allow_locked_val=allow_val_shortlist,
            lock_sha256=lock_sha256 if allow_val_shortlist else None,
        )

    train_split: str | None = None
    train_sha: str | None = None
    eval_split: str | None = None
    eval_sha: str | None = None
    verified_lock_sha: str | None = None
    verified_lock_file: Path | None = None

    # 2. All training modes (including `train_only`) strictly validate `train_jsonl` by hash.
    if mode in ("train_dev", "train_only"):
        if train_jsonl is None:
            raise ValueError(f"`train_jsonl` is required for mode `{mode}`.")
        train_p = Path(train_jsonl)
        if not train_p.is_file():
            raise FileNotFoundError(f"TVR train split file not found: {train_p}")
        train_sha = sha256_file(train_p)
        train_split = reg.hash_to_split.get(train_sha, "unknown")

        if train_split == "tvr_train_release":
            if not allow_full_train:
                raise ValueError(
                    f"Refusing full `tvr_train_release` (`{train_p}`) without explicit --allow-full-train."
                )
        elif train_split != "tvr_train_sub":
            raise ValueError(
                f"Refusing `train_jsonl` `{train_p}`: classified split `{train_split}` (sha256={train_sha}). "
                "Only `tvr_train_sub` (or `tvr_train_release` with --allow-full-train) is allowed."
            )

    # 3. Validate `eval_jsonl` according to mode (strict content-hash matching).
    if mode in ("train_dev", "eval_dev"):
        if eval_jsonl is None:
            raise ValueError(f"`eval_jsonl` is required for mode `{mode}`.")
        eval_p = Path(eval_jsonl)
        if not eval_p.is_file():
            raise FileNotFoundError(f"TVR eval split file not found: {eval_p}")
        eval_sha = sha256_file(eval_p)
        eval_split = reg.hash_to_split.get(eval_sha, "unknown")
        if allow_full_train and eval_split == "tvr_dev":
            raise ValueError(
                "Refusing train-dev overlap: full `tvr_train_release` (--allow-full-train) cannot be evaluated on `tvr_dev`."
            )
        if eval_split != "tvr_dev":
            raise ValueError(
                f"Refusing `eval_jsonl` `{eval_p}` in `{mode}` mode: classified split `{eval_split}`, "
                f"expected `tvr_dev` (sha256={eval_sha})."
            )
    elif mode == "train_only" and eval_jsonl is not None:
        eval_p = Path(eval_jsonl)
        if eval_p.is_file():
            eval_sha = sha256_file(eval_p)
            eval_split = reg.hash_to_split.get(eval_sha, "unknown")
            if eval_split in ("tvr_val_release", "tvr_test_public_release"):
                raise ValueError(
                    f"Refusing locked/test `eval_jsonl` `{eval_p}` in `train_only` mode: classified split `{eval_split}`."
                )
            if allow_full_train and eval_split == "tvr_dev":
                raise ValueError(
                    "Refusing train-dev overlap: full `tvr_train_release` (--allow-full-train) cannot be paired with `tvr_dev`."
                )
    elif mode == "eval_final_val":
        if not allow_locked_val:
            raise ValueError("Refusing locked `tvr_val` evaluation without explicit --allow-locked-val.")
        verified_lock_sha = verify_hex_sha256(lock_sha256, field_name="--lock-sha256")
        if lock_file is None:
            raise ValueError("`lock_file` is required for mode `eval_final_val`.")
        lock_p = Path(lock_file)
        if not lock_p.is_file():
            raise FileNotFoundError(f"Track 2 lock file not found: {lock_p}")
        if lock_p.resolve() != reg.track2_lock_path.resolve():
            raise ValueError(
                f"Untrusted lock file `{lock_p}`: expected canonical lock `{reg.track2_lock_path}`."
            )
        actual_lock_sha = sha256_file(lock_p)
        if verified_lock_sha != actual_lock_sha or actual_lock_sha != reg.track2_lock_sha256:
            raise ValueError(
                f"Invalid --lock-sha256 mismatch for `{lock_p}` "
                f"(expected {reg.track2_lock_sha256}, actual={actual_lock_sha})."
            )
        verified_lock_file = lock_p.resolve()

        if eval_jsonl is None:
            raise ValueError("`eval_jsonl` is required for mode `eval_final_val`.")
        eval_p = Path(eval_jsonl)
        if not eval_p.is_file():
            raise FileNotFoundError(f"TVR final val split file not found: {eval_p}")
        eval_sha = sha256_file(eval_p)
        eval_split = reg.hash_to_split.get(eval_sha, "unknown")
        if eval_split != "tvr_val_release":
            raise ValueError(
                f"Refusing `eval_jsonl` `{eval_p}` in `eval_final_val` mode: classified split `{eval_split}`, "
                f"expected `tvr_val_release` (sha256={eval_sha})."
            )

    return VerifiedRunContract(
        mode=mode,
        train_split=train_split,
        train_sha256=train_sha,
        eval_split=eval_split,
        eval_sha256=eval_sha,
        vr_top100_path=verified_vr_path,
        lock_sha256=verified_lock_sha,
        lock_file=verified_lock_file,
    )


def _validate_key_segment(name: str, value: str) -> str:
    if not value or not _SAFE_KEY_RE.match(value):
        raise ValueError(f"Invalid guard key segment `{name}={value!r}`.")
    return value


class FinalEvalOnceGuard:
    """Atomic single-shot guard keyed by protocol/dataset/split/mode (independent of `--out-dir`)."""

    def __init__(
        self,
        state_dir: Path | str | None,
        protocol_id: str,
        dataset_id: str,
        split_id: str,
        mode_id: str,
    ) -> None:
        if state_dir is None:
            env_root = os.environ.get("VIDENTRA_FINAL_GUARD_ROOT")
            resolved_dir = Path(env_root) if env_root else DEFAULT_FINAL_GUARD_ROOT
        else:
            resolved_dir = Path(state_dir)
        self.state_dir = resolved_dir
        self.protocol_id = _validate_key_segment("protocol_id", protocol_id)
        self.dataset_id = _validate_key_segment("dataset_id", dataset_id)
        self.split_id = _validate_key_segment("split_id", split_id)
        self.mode_id = _validate_key_segment("mode_id", mode_id)
        key = f"{self.protocol_id}__{self.dataset_id}__{self.split_id}__{self.mode_id}"
        self.state_path = self.state_dir / f"{key}.state.json"
        self.lock_path = self.state_dir / f"{key}.lock"

    def _find_preexisting_final_outputs(self, out_dir: Path) -> list[str]:
        if not out_dir.exists():
            return []
        found: list[str] = []
        for pattern in _FINAL_OUTPUT_PATTERNS:
            found.extend(sorted(p.name for p in out_dir.glob(pattern) if p.is_file()))
        return found

    def _release_lock(self) -> None:
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FinalEvalReconciliationRequiredError(
                f"Corrupt final-eval guard state `{self.state_path}`: {exc}. Manual reconciliation required."
            ) from exc
        if not isinstance(raw, dict):
            raise FinalEvalReconciliationRequiredError(
                f"Invalid final-eval guard state `{self.state_path}`: expected JSON object."
            )
        return raw

    def acquire(
        self,
        *,
        out_dir: Path | str,
        lock_sha256: str,
        config_digest: str,
        ckpts_sha256: Sequence[str],
    ) -> dict[str, Any]:
        """Acquire exclusive single-shot execution right before reading locked evaluation data."""
        out_p = Path(out_dir)
        norm_lock_sha = verify_hex_sha256(lock_sha256, field_name="lock_sha256")
        norm_ckpts = [verify_hex_sha256(h, field_name="ckpts_sha256") for h in ckpts_sha256]

        preexisting = self._find_preexisting_final_outputs(out_p)
        if preexisting:
            raise FinalEvalAlreadyExecutedError(
                f"Refusing final eval: output directory `{out_p}` already contains final output(s): {preexisting}."
            )

        self.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise FinalEvalAlreadyRunningError(
                f"Final eval lock `{self.lock_path}` is already held by another process or stale crash."
            ) from exc

        try:
            started_at = datetime.now(timezone.utc).isoformat()
            os.write(fd, f"{os.getpid()} {started_at}\n".encode("utf-8"))
            os.close(fd)

            if self.state_path.exists():
                state = self._load_state()
                status = str(state.get("status", "UNKNOWN"))
                if status == "COMPLETED":
                    raise FinalEvalAlreadyExecutedError(
                        f"Final eval `{self.state_path.name}` already COMPLETED at {state.get('completed_at_utc')} "
                        f"(out_dir={state.get('out_dir')})."
                    )
                raise FinalEvalReconciliationRequiredError(
                    f"Final eval `{self.state_path.name}` has status `{status}` (error={state.get('error')!r}). "
                    "Silent rerun is blocked; manual reconciliation required."
                )

            payload: dict[str, Any] = {
                "status": "IN_PROGRESS",
                "protocol_id": self.protocol_id,
                "dataset_id": self.dataset_id,
                "split_id": self.split_id,
                "mode_id": self.mode_id,
                "pid": os.getpid(),
                "started_at_utc": started_at,
                "out_dir": str(out_p.resolve()),
                "lock_sha256": norm_lock_sha,
                "config_digest": str(config_digest),
                "ckpts_sha256": norm_ckpts,
            }
            _atomic_write_json(payload, self.state_path)
            return payload
        except BaseException:
            self._release_lock()
            raise

    def mark_completed(self, output_hashes: Mapping[str, str]) -> dict[str, Any]:
        """Persist COMPLETED state with verified output SHA-256 digests and release `.lock`."""
        state = self._load_state() if self.state_path.exists() else {}
        state.update(
            {
                "status": "COMPLETED",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "output_hashes": {
                    str(k): verify_hex_sha256(str(v), field_name=f"output_hashes[{k}]")
                    for k, v in output_hashes.items()
                },
            }
        )
        _atomic_write_json(state, self.state_path)
        self._release_lock()
        return state

    def mark_failed(self, error: BaseException | str) -> dict[str, Any]:
        """Persist FAILED_PARTIAL state to block silent reruns and release `.lock`."""
        state = self._load_state() if self.state_path.exists() else {}
        state.update(
            {
                "status": "FAILED_PARTIAL",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": str(error),
            }
        )
        _atomic_write_json(state, self.state_path)
        self._release_lock()
        return state
