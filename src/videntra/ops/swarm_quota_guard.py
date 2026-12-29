"""Quota governance state machine and atomic state lock for VIDENTRA Swarm.

Implements the exact priority and boundary rules from
``docs/plans/swarm_resume_20261215.md``:
- Missing, error, or cached quota values are NEVER coerced to 0% and NEVER trigger shutdown.
- Termination criterion (highest priority): both tracks independently verified won,
  OR live verified weekly quota remaining < 3.0%.
- Standby criterion (when RUNNING): 5-hour quota remaining < 10.0% (and weekly >= 3.0%).
- Resume criterion (when STANDBY): 5-hour quota remaining >= 100.0% AND weekly >= 3.0%.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

FIVE_HOUR_STANDBY_THRESHOLD_PCT = 10.0
FIVE_HOUR_RESUME_FULL_PCT = 100.0
WEEKLY_TERMINATE_THRESHOLD_PCT = 3.0
SHUTDOWN_COMMAND = (
    'shutdown.exe /s /t 60 /c '
    '"VIDENTRA Swarm da dung. Luu cong viec ngay. Huy bang shutdown.exe /a"'
)


class SwarmRunState(str, Enum):
    """Lifecycle states for quota-governed Swarm execution."""

    RUNNING = "RUNNING"
    STANDBY = "STANDBY"
    TERMINATE_SHUTDOWN = "TERMINATE_SHUTDOWN"


class QuotaAction(str, Enum):
    """Action returned by the quota state machine."""

    CONTINUE = "CONTINUE"
    ENTER_STANDBY = "ENTER_STANDBY"
    STAY_STANDBY = "STAY_STANDBY"
    RESUME_RUNNING = "RESUME_RUNNING"
    TERMINATE_SHUTDOWN = "TERMINATE_SHUTDOWN"
    HOLD_MISSING_DATA = "HOLD_MISSING_DATA"


@dataclass(frozen=True)
class QuotaSnapshot:
    """Normalized quota reading distinguishing 5h and weekly windows."""

    five_hour_remaining_pct: float | None
    weekly_remaining_pct: float | None
    five_hour_reset_at: str | None
    weekly_reset_at: str | None
    captured_at: str | None
    source: str
    is_error: bool = False
    error_reason: str | None = None


@dataclass(frozen=True)
class QuotaDecision:
    """Deterministic decision produced by evaluating a QuotaSnapshot."""

    prev_state: SwarmRunState
    next_state: SwarmRunState
    action: QuotaAction
    state_changed: bool
    reason: str
    missing_fields: tuple[str, ...] = ()
    shutdown_command: str | None = None
    shutdown_executed: bool = False


def atomic_write_json(path: Path | str, payload: Any) -> None:
    """Write JSON atomically using a same-directory temp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _valid_pct(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0 or num > 100.0:
        return None
    return num


def _fraction_to_pct(fraction: Any) -> float | None:
    if fraction is None or isinstance(fraction, bool):
        return None
    try:
        num = float(fraction)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        return None
    return num * 100.0


def parse_agy_usage_json(
    raw_text: str,
    *,
    group_name: str = "Gemini Models",
    captured_at: str | None = None,
    source: str = "agy_usage_json",
) -> QuotaSnapshot:
    """Parse ``agy usage --json`` output without coercing missing fields to 0%."""
    ts = captured_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        doc = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError) as exc:
        return QuotaSnapshot(
            five_hour_remaining_pct=None,
            weekly_remaining_pct=None,
            five_hour_reset_at=None,
            weekly_reset_at=None,
            captured_at=ts,
            source=source,
            is_error=True,
            error_reason=f"invalid_json: {exc}",
        )

    if not isinstance(doc, dict) or doc.get("status") != "SUCCESS":
        err = doc.get("error") if isinstance(doc, dict) else "unexpected_payload"
        return QuotaSnapshot(
            five_hour_remaining_pct=None,
            weekly_remaining_pct=None,
            five_hour_reset_at=None,
            weekly_reset_at=None,
            captured_at=ts,
            source=source,
            is_error=True,
            error_reason=str(err or f"status={doc.get('status') if isinstance(doc, dict) else 'unknown'}"),
        )

    groups = ((doc.get("command") or {}).get("data") or {}).get("groups") or []
    target_group = next(
        (g for g in groups if isinstance(g, dict) and g.get("name") == group_name),
        None,
    )
    if target_group is None:
        return QuotaSnapshot(
            five_hour_remaining_pct=None,
            weekly_remaining_pct=None,
            five_hour_reset_at=None,
            weekly_reset_at=None,
            captured_at=ts,
            source=source,
            is_error=True,
            error_reason=f"missing_group:{group_name}",
        )

    five_h_pct: float | None = None
    weekly_pct: float | None = None
    five_h_reset: str | None = None
    weekly_reset: str | None = None

    for bucket in target_group.get("buckets") or []:
        if not isinstance(bucket, dict):
            continue
        window = bucket.get("window")
        pct = _fraction_to_pct(bucket.get("remaining_fraction"))
        reset_time = bucket.get("reset_time")
        reset_str = str(reset_time) if reset_time else None
        if window == "5h":
            five_h_pct = pct
            five_h_reset = reset_str
        elif window == "weekly":
            weekly_pct = pct
            weekly_reset = reset_str

    return QuotaSnapshot(
        five_hour_remaining_pct=five_h_pct,
        weekly_remaining_pct=weekly_pct,
        five_hour_reset_at=five_h_reset,
        weekly_reset_at=weekly_reset,
        captured_at=ts,
        source=source,
        is_error=False,
        error_reason=None,
    )


def evaluate_quota_policy(
    current_state: SwarmRunState,
    snapshot: QuotaSnapshot,
    *,
    both_tracks_verified_won: bool = False,
) -> QuotaDecision:
    """Evaluate quota state transitions strictly per swarm_resume_20261215.md."""
    if both_tracks_verified_won:
        return QuotaDecision(
            prev_state=current_state,
            next_state=SwarmRunState.TERMINATE_SHUTDOWN,
            action=QuotaAction.TERMINATE_SHUTDOWN,
            state_changed=current_state != SwarmRunState.TERMINATE_SHUTDOWN,
            reason="Both tracks independently verified winning.",
            shutdown_command=SHUTDOWN_COMMAND,
        )

    five_h = None if snapshot.is_error else _valid_pct(snapshot.five_hour_remaining_pct)
    weekly = None if snapshot.is_error else _valid_pct(snapshot.weekly_remaining_pct)

    # Live verified weekly quota < 3% has highest quota priority (over 5h standby).
    if weekly is not None and weekly < WEEKLY_TERMINATE_THRESHOLD_PCT:
        return QuotaDecision(
            prev_state=current_state,
            next_state=SwarmRunState.TERMINATE_SHUTDOWN,
            action=QuotaAction.TERMINATE_SHUTDOWN,
            state_changed=current_state != SwarmRunState.TERMINATE_SHUTDOWN,
            reason=f"Live verified weekly quota {weekly:.2f}% < {WEEKLY_TERMINATE_THRESHOLD_PCT:.1f}%.",
            shutdown_command=SHUTDOWN_COMMAND,
        )

    missing: list[str] = []
    if five_h is None:
        missing.append("five_hour_remaining_pct")
    if weekly is None:
        missing.append("weekly_remaining_pct")
    if snapshot.is_error or missing:
        detail = snapshot.error_reason or ",".join(missing)
        return QuotaDecision(
            prev_state=current_state,
            next_state=current_state,
            action=QuotaAction.HOLD_MISSING_DATA,
            state_changed=False,
            reason=f"Quota data missing/error ({detail}); holding state without coercing to 0%.",
            missing_fields=tuple(missing),
        )

    if current_state == SwarmRunState.TERMINATE_SHUTDOWN:
        return QuotaDecision(
            prev_state=current_state,
            next_state=SwarmRunState.TERMINATE_SHUTDOWN,
            action=QuotaAction.TERMINATE_SHUTDOWN,
            state_changed=False,
            reason="Already in TERMINATE_SHUTDOWN state.",
            shutdown_command=SHUTDOWN_COMMAND,
        )

    if current_state == SwarmRunState.STANDBY:
        if five_h >= FIVE_HOUR_RESUME_FULL_PCT and weekly >= WEEKLY_TERMINATE_THRESHOLD_PCT:
            return QuotaDecision(
                prev_state=current_state,
                next_state=SwarmRunState.RUNNING,
                action=QuotaAction.RESUME_RUNNING,
                state_changed=True,
                reason=f"5h quota restored to {five_h:.2f}% (100%) and weekly {weekly:.2f}% >= 3.0%.",
            )
        return QuotaDecision(
            prev_state=current_state,
            next_state=SwarmRunState.STANDBY,
            action=QuotaAction.STAY_STANDBY,
            state_changed=False,
            reason=f"5h quota {five_h:.2f}% < 100.0% while in STANDBY; remaining in STANDBY.",
        )

    # current_state == SwarmRunState.RUNNING
    if five_h < FIVE_HOUR_STANDBY_THRESHOLD_PCT:
        return QuotaDecision(
            prev_state=current_state,
            next_state=SwarmRunState.STANDBY,
            action=QuotaAction.ENTER_STANDBY,
            state_changed=True,
            reason=f"5h quota {five_h:.2f}% < {FIVE_HOUR_STANDBY_THRESHOLD_PCT:.1f}%; entering STANDBY.",
        )

    return QuotaDecision(
        prev_state=current_state,
        next_state=SwarmRunState.RUNNING,
        action=QuotaAction.CONTINUE,
        state_changed=False,
        reason=f"Quota healthy (5h={five_h:.2f}%, weekly={weekly:.2f}%).",
    )


class SwarmQuotaGuard:
    """Single-lock stateful quota guard with atomic JSON persistence."""

    def __init__(
        self,
        state_file: Path | str,
        *,
        shutdown_runner: Callable[[str], Any] | None = None,
    ) -> None:
        self.state_file = Path(state_file)
        self._lock = threading.Lock()
        self._shutdown_runner = shutdown_runner
        self.state = SwarmRunState.RUNNING
        self.active_standby_timer_id: str | None = None
        self.last_snapshot: dict[str, Any] | None = None
        self.last_decision: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.state_file.exists():
            return
        raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.state = SwarmRunState(raw.get("state", SwarmRunState.RUNNING.value))
        self.active_standby_timer_id = raw.get("active_standby_timer_id")
        self.last_snapshot = raw.get("last_snapshot")
        self.last_decision = raw.get("last_decision")
        self.history = list(raw.get("history") or [])

    def _persist(self) -> None:
        atomic_write_json(
            self.state_file,
            {
                "state": self.state.value,
                "active_standby_timer_id": self.active_standby_timer_id,
                "last_snapshot": self.last_snapshot,
                "last_decision": self.last_decision,
                "history": self.history[-50:],
            },
        )

    def process_snapshot(
        self,
        snapshot: QuotaSnapshot,
        *,
        worker_id: str,
        both_tracks_verified_won: bool = False,
        standby_timer_id: str | None = None,
        coordinator_confirmed: bool = False,
        dry_run: bool = True,
    ) -> QuotaDecision:
        """Apply policy under a single lock, preserving idempotency across workers."""
        with self._lock:
            decision = evaluate_quota_policy(
                self.state,
                snapshot,
                both_tracks_verified_won=both_tracks_verified_won,
            )

            shutdown_executed = False
            if (
                decision.action == QuotaAction.TERMINATE_SHUTDOWN
                and coordinator_confirmed
                and not dry_run
                and self._shutdown_runner is not None
                and decision.shutdown_command is not None
            ):
                self._shutdown_runner(decision.shutdown_command)
                shutdown_executed = True

            final_decision = QuotaDecision(
                prev_state=decision.prev_state,
                next_state=decision.next_state,
                action=decision.action,
                state_changed=decision.state_changed,
                reason=decision.reason,
                missing_fields=decision.missing_fields,
                shutdown_command=decision.shutdown_command,
                shutdown_executed=shutdown_executed,
            )

            self.state = final_decision.next_state
            if final_decision.action == QuotaAction.ENTER_STANDBY:
                if self.active_standby_timer_id is None and standby_timer_id is not None:
                    self.active_standby_timer_id = standby_timer_id
            elif final_decision.action in (
                QuotaAction.RESUME_RUNNING,
                QuotaAction.TERMINATE_SHUTDOWN,
            ):
                self.active_standby_timer_id = None

            self.last_snapshot = asdict(snapshot)
            self.last_decision = {
                "prev_state": final_decision.prev_state.value,
                "next_state": final_decision.next_state.value,
                "action": final_decision.action.value,
                "state_changed": final_decision.state_changed,
                "reason": final_decision.reason,
                "worker_id": worker_id,
                "shutdown_executed": final_decision.shutdown_executed,
            }
            if final_decision.state_changed:
                self.history.append(self.last_decision)
            self._persist()
            return final_decision
