"""Synthetic policy, atomic checkpoint, and timer tests for Swarm upgrade loop.

Tests the governance rules in ``docs/plans/swarm_upgrade_loop.md`` WITHOUT
mutating ``src/`` or ``scripts/`` and WITHOUT ever invoking ``shutdown.exe``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from videntra.ops.swarm_quota_guard import (
    QuotaAction,
    QuotaSnapshot,
    SwarmQuotaGuard,
    SwarmRunState,
    evaluate_quota_policy,
    parse_agy_usage_json,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _atomic_write_verified_checkpoint(
    ckpt_dir: Path,
    checkpoint_name: str,
    payload: dict[str, Any],
    *,
    corrupt_after_temp_write: bool = False,
) -> tuple[Path, str]:
    """Write checkpoint atomically: temp -> read-back verify -> SHA-256 -> rename -> update latest."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / checkpoint_name
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    raw = serialized.encode("utf-8")
    expected_sha = _sha256_bytes(raw)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{checkpoint_name}.", suffix=".tmp", dir=str(ckpt_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            if corrupt_after_temp_write:
                fh.write(raw[: max(1, len(raw) // 2)])
            else:
                fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())

        read_back = tmp_path.read_bytes()
        if _sha256_bytes(read_back) != expected_sha:
            raise ValueError("checkpoint temp SHA-256 mismatch")
        parsed = json.loads(read_back.decode("utf-8"))
        if parsed.get("run_id") != payload.get("run_id"):
            raise ValueError("checkpoint run_id read-back mismatch")

        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    pointer_path = ckpt_dir / "latest.json"
    pointer_payload = {
        "run_id": payload["run_id"],
        "checkpoint_file": target.name,
        "sha256": expected_sha,
    }
    p_raw = (json.dumps(pointer_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    p_sha = _sha256_bytes(p_raw)
    pfd, ptmp_name = tempfile.mkstemp(prefix=".latest.json.", suffix=".tmp", dir=str(ckpt_dir))
    ptmp = Path(ptmp_name)
    try:
        with os.fdopen(pfd, "wb") as fh:
            fh.write(p_raw)
            fh.flush()
            os.fsync(fh.fileno())
        if _sha256_bytes(ptmp.read_bytes()) != p_sha:
            raise ValueError("latest pointer read-back SHA-256 mismatch")
        os.replace(ptmp, pointer_path)
    except Exception:
        if ptmp.exists():
            ptmp.unlink()
        raise

    return target, expected_sha


def _load_verified_latest(ckpt_dir: Path) -> dict[str, Any]:
    pointer = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8"))
    target = ckpt_dir / pointer["checkpoint_file"]
    raw = target.read_bytes()
    actual_sha = _sha256_bytes(raw)
    if actual_sha != pointer["sha256"]:
        raise ValueError(f"latest checkpoint hash mismatch: {actual_sha} != {pointer['sha256']}")
    return json.loads(raw.decode("utf-8"))


@dataclass
class UpgradeLoopDecision:
    state: SwarmRunState
    action: str
    reason: str
    shutdown_allowed: bool = False
    timer_accepted: bool = True


class UpgradeLoopCoordinator:
    """Synthetic coordinator modeling swarm_upgrade_loop.md rules."""

    def __init__(
        self,
        run_id: str,
        ckpt_dir: Path,
        *,
        max_quota_age_sec: int = 300,
    ) -> None:
        self.run_id = run_id
        self.ckpt_dir = ckpt_dir
        self.max_quota_age_sec = max_quota_age_sec
        self._lock = threading.Lock()
        self.state = SwarmRunState.RUNNING
        self.active_wait_id: str | None = None
        self.active_timer_id: str | None = None
        self.seen_timer_ids: set[str] = set()
        self.transitions: list[dict[str, Any]] = []
        self._load_if_present()

    def _load_if_present(self) -> None:
        latest_path = self.ckpt_dir / "latest.json"
        if not latest_path.exists():
            return
        data = _load_verified_latest(self.ckpt_dir)
        self.state = SwarmRunState(data["state"])
        self.active_wait_id = data.get("active_wait_id")
        self.active_timer_id = data.get("active_timer_id")
        self.seen_timer_ids = set(data.get("seen_timer_ids") or [])

    def _persist(self, seq: int) -> None:
        _atomic_write_verified_checkpoint(
            self.ckpt_dir,
            f"ckpt_{seq:04d}.json",
            {
                "run_id": self.run_id,
                "state": self.state.value,
                "active_wait_id": self.active_wait_id,
                "active_timer_id": self.active_timer_id,
                "seen_timer_ids": sorted(self.seen_timer_ids),
            },
        )

    def evaluate(
        self,
        snapshot: QuotaSnapshot,
        *,
        now_utc: datetime,
        worker_id: str,
        wait_id: str | None = None,
        timer_id: str | None = None,
        both_tracks_verified_won: bool = False,
        user_requested_stop: bool = False,
    ) -> UpgradeLoopDecision:
        with self._lock:
            # Ignore stale or duplicate timer callbacks.
            if timer_id is not None:
                if (
                    self.state != SwarmRunState.STANDBY
                    or self.active_timer_id is None
                    or timer_id != self.active_timer_id
                    or wait_id != self.active_wait_id
                    or timer_id in self.seen_timer_ids
                ):
                    return UpgradeLoopDecision(
                        state=self.state,
                        action="IGNORE_STALE_OR_DUPLICATE_TIMER",
                        reason=f"timer={timer_id} wait={wait_id} ignored",
                        shutdown_allowed=False,
                        timer_accepted=False,
                    )
                self.seen_timer_ids.add(timer_id)

            # Never shut down just because both tracks won (rule from swarm_upgrade_loop.md).
            _ = both_tracks_verified_won

            # Stale / missing / error check MUST pause without inferring 0% or 100% or shutdown.
            cap = _parse_utc(snapshot.captured_at)
            is_stale = cap is None or (now_utc - cap).total_seconds() > self.max_quota_age_sec
            if snapshot.is_error or is_stale or snapshot.weekly_remaining_pct is None or snapshot.five_hour_remaining_pct is None:
                return UpgradeLoopDecision(
                    state=self.state,
                    action="PAUSE_UNVERIFIED_QUOTA",
                    reason="missing/error/stale quota; never coerce to 0% or 100% or shut down",
                    shutdown_allowed=False,
                )

            # Weekly < 3.0% has absolute priority even during STANDBY or when 5h is low/high.
            if snapshot.weekly_remaining_pct < 3.0:
                if user_requested_stop:
                    return UpgradeLoopDecision(
                        state=self.state,
                        action="HALT_USER_STOP_NO_SHUTDOWN",
                        reason="user requested stop; shutdown forbidden",
                        shutdown_allowed=False,
                    )
                self.state = SwarmRunState.TERMINATE_SHUTDOWN
                self.active_wait_id = None
                self.active_timer_id = None
                self.transitions.append({"worker": worker_id, "to": self.state.value, "reason": "weekly<3"})
                self._persist(len(self.transitions))
                return UpgradeLoopDecision(
                    state=self.state,
                    action="TERMINATE_SHUTDOWN_READY",
                    reason=f"weekly {snapshot.weekly_remaining_pct:.2f}% < 3.0%",
                    shutdown_allowed=True,
                )

            if self.state == SwarmRunState.RUNNING:
                if snapshot.five_hour_remaining_pct < 10.0:
                    self.state = SwarmRunState.STANDBY
                    self.active_wait_id = wait_id or "wait-1"
                    self.active_timer_id = timer_id or "timer-1"
                    self.transitions.append({"worker": worker_id, "to": self.state.value, "reason": "5h<10"})
                    self._persist(len(self.transitions))
                    return UpgradeLoopDecision(
                        state=self.state,
                        action="ENTER_STANDBY",
                        reason=f"5h {snapshot.five_hour_remaining_pct:.2f}% < 10.0%",
                    )
                return UpgradeLoopDecision(state=self.state, action="CONTINUE", reason="within limits")

            if self.state == SwarmRunState.STANDBY:
                if snapshot.five_hour_remaining_pct >= 100.0 and snapshot.weekly_remaining_pct >= 3.0:
                    self.state = SwarmRunState.RUNNING
                    self.active_wait_id = None
                    self.active_timer_id = None
                    self.transitions.append({"worker": worker_id, "to": self.state.value, "reason": "5h==100"})
                    self._persist(len(self.transitions))
                    return UpgradeLoopDecision(state=self.state, action="RESUME_RUNNING", reason="5h full 100%")
                return UpgradeLoopDecision(
                    state=self.state,
                    action="STAY_STANDBY",
                    reason=f"5h {snapshot.five_hour_remaining_pct:.2f}% < 100.0%",
                )

            return UpgradeLoopDecision(state=self.state, action="TERMINATED", reason="already terminated")


def _snap(
    five_h: float | None,
    weekly: float | None,
    *,
    captured_at: str = "2026-12-20T17:30:00Z",
    is_error: bool = False,
    error_reason: str | None = None,
) -> QuotaSnapshot:
    return QuotaSnapshot(
        five_hour_remaining_pct=five_h,
        weekly_remaining_pct=weekly,
        five_hour_reset_at="2026-12-20T22:30:09Z",
        weekly_reset_at="2026-12-27T04:31:43Z",
        captured_at=captured_at,
        source="synthetic_test",
        is_error=is_error,
        error_reason=error_reason,
    )


NOW = datetime(2026, 12, 20, 17, 32, 0, tzinfo=timezone.utc)


def test_fraction_vs_percent_parsing_from_agy_usage_json() -> None:
    payload = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "window": "weekly",
                                    "remaining_fraction": 0.03,
                                    "reset_time": "2026-12-27T04:31:43Z",
                                },
                                {
                                    "id": "gemini-5h",
                                    "window": "5h",
                                    "remaining_fraction": 0.10,
                                    "reset_time": "2026-12-20T22:30:09Z",
                                },
                            ],
                        }
                    ]
                },
            },
        }
    )
    snap = parse_agy_usage_json(payload, captured_at="2026-12-20T17:32:00Z")
    assert not snap.is_error
    assert snap.weekly_remaining_pct == pytest.approx(3.0)
    assert snap.five_hour_remaining_pct == pytest.approx(10.0)


@pytest.mark.parametrize(
    "state,five_h,weekly,expected_action,expected_state",
    [
        # Exact 3.0% weekly and exact 10.0% 5h MUST keep RUNNING.
        (SwarmRunState.RUNNING, 10.0, 3.0, QuotaAction.CONTINUE, SwarmRunState.RUNNING),
        # 5h just below 10.0% with weekly >= 3.0% -> STANDBY.
        (SwarmRunState.RUNNING, 9.99, 3.0, QuotaAction.ENTER_STANDBY, SwarmRunState.STANDBY),
        # Weekly < 3.0% takes priority over 5h < 10.0% AND over 5h == 100.0%.
        (SwarmRunState.RUNNING, 9.5, 2.99, QuotaAction.TERMINATE_SHUTDOWN, SwarmRunState.TERMINATE_SHUTDOWN),
        (SwarmRunState.STANDBY, 100.0, 2.99, QuotaAction.TERMINATE_SHUTDOWN, SwarmRunState.TERMINATE_SHUTDOWN),
        # 99% 5h is NOT enough to resume from STANDBY.
        (SwarmRunState.STANDBY, 99.0, 50.0, QuotaAction.STAY_STANDBY, SwarmRunState.STANDBY),
        (SwarmRunState.STANDBY, 99.99, 50.0, QuotaAction.STAY_STANDBY, SwarmRunState.STANDBY),
        # 100% 5h with weekly >= 3.0% resumes RUNNING.
        (SwarmRunState.STANDBY, 100.0, 3.0, QuotaAction.RESUME_RUNNING, SwarmRunState.RUNNING),
    ],
)
def test_threshold_boundaries_and_weekly_priority(
    state: SwarmRunState,
    five_h: float,
    weekly: float,
    expected_action: QuotaAction,
    expected_state: SwarmRunState,
) -> None:
    d = evaluate_quota_policy(state, _snap(five_h, weekly))
    assert d.action == expected_action
    assert d.next_state == expected_state


def test_missing_stale_or_error_quota_pauses_and_never_shuts_down(tmp_path: Path) -> None:
    coord = UpgradeLoopCoordinator("swarm_test", tmp_path / "ckpt", max_quota_age_sec=300)
    stale_ts = (NOW - timedelta(seconds=301)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cases = [
        _snap(None, 50.0),
        _snap(50.0, None),
        _snap(None, None),
        _snap(1.0, 1.0, is_error=True, error_reason="rate_limit"),
        _snap(1.0, 1.0, captured_at=stale_ts),
        _snap(100.0, 100.0, captured_at="not-a-timestamp"),
    ]
    for snap in cases:
        d = coord.evaluate(snap, now_utc=NOW, worker_id="w1")
        assert d.action == "PAUSE_UNVERIFIED_QUOTA"
        assert d.shutdown_allowed is False
        assert coord.state == SwarmRunState.RUNNING

    # Guard also refuses to coerce missing/error to 0% or 100%.
    guard = SwarmQuotaGuard(state_file=tmp_path / "guard.json", shutdown_runner=lambda _: pytest.fail("must not run"))
    for bad in (_snap(None, 50.0), _snap(50.0, None), _snap(2.0, 2.0, is_error=True, error_reason="auth_failed")):
        gd = guard.process_snapshot(bad, worker_id="w1", coordinator_confirmed=True, dry_run=False)
        assert gd.action == QuotaAction.HOLD_MISSING_DATA
        assert gd.shutdown_executed is False


def test_both_tracks_won_never_triggers_shutdown_in_upgrade_loop(tmp_path: Path) -> None:
    coord = UpgradeLoopCoordinator("swarm_test", tmp_path / "ckpt")
    d = coord.evaluate(
        _snap(90.0, 80.0),
        now_utc=NOW,
        worker_id="w1",
        both_tracks_verified_won=True,
    )
    assert d.action == "CONTINUE"
    assert d.shutdown_allowed is False
    assert coord.state == SwarmRunState.RUNNING


def test_weekly_low_with_user_stop_does_not_shutdown(tmp_path: Path) -> None:
    coord = UpgradeLoopCoordinator("swarm_test", tmp_path / "ckpt")
    d = coord.evaluate(
        _snap(90.0, 2.5),
        now_utc=NOW,
        worker_id="w1",
        user_requested_stop=True,
    )
    assert d.action == "HALT_USER_STOP_NO_SHUTDOWN"
    assert d.shutdown_allowed is False
    assert coord.state == SwarmRunState.RUNNING


def test_two_workers_simultaneous_lock_arbitration(tmp_path: Path) -> None:
    coord = UpgradeLoopCoordinator("swarm_test", tmp_path / "ckpt")
    barrier = threading.Barrier(2)

    def _report(worker_id: str) -> UpgradeLoopDecision:
        barrier.wait()
        return coord.evaluate(_snap(9.5, 50.0), now_utc=NOW, worker_id=worker_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_report, ["worker-a", "worker-b"]))

    entered = [r for r in results if r.action == "ENTER_STANDBY"]
    stayed = [r for r in results if r.action == "STAY_STANDBY"]
    assert len(entered) == 1
    assert len(stayed) == 1
    assert len(coord.transitions) == 1
    assert coord.state == SwarmRunState.STANDBY


def test_restart_after_reset_time_does_not_clear_standby_and_ignores_stale_or_duplicate_timers(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    coord = UpgradeLoopCoordinator("swarm_test", ckpt_dir)
    d_enter = coord.evaluate(_snap(9.0, 40.0), now_utc=NOW, worker_id="quota-guard", wait_id="wait-42")
    assert d_enter.action == "ENTER_STANDBY"
    assert coord.active_timer_id == "timer-1"

    # Restart hours after reset time passed -> MUST remain STANDBY.
    later = NOW + timedelta(hours=6)
    restarted = UpgradeLoopCoordinator("swarm_test", ckpt_dir)
    assert restarted.state == SwarmRunState.STANDBY
    assert restarted.active_wait_id == "wait-42"

    # Wrong timer ID ignored.
    d_wrong = restarted.evaluate(
        _snap(100.0, 40.0, captured_at=later.strftime("%Y-%m-%dT%H:%M:%SZ")),
        now_utc=later,
        worker_id="timer",
        wait_id="wait-42",
        timer_id="stale-timer-999",
    )
    assert d_wrong.action == "IGNORE_STALE_OR_DUPLICATE_TIMER"
    assert restarted.state == SwarmRunState.STANDBY

    # Wrong wait ID ignored.
    d_wrong_wait = restarted.evaluate(
        _snap(100.0, 40.0, captured_at=later.strftime("%Y-%m-%dT%H:%M:%SZ")),
        now_utc=later,
        worker_id="timer",
        wait_id="wrong-wait",
        timer_id="timer-1",
    )
    assert d_wrong_wait.action == "IGNORE_STALE_OR_DUPLICATE_TIMER"
    assert restarted.state == SwarmRunState.STANDBY

    # Valid timer at 99% keeps STANDBY and marks timer seen (duplicate blocked).
    d_99 = restarted.evaluate(
        _snap(99.0, 40.0, captured_at=later.strftime("%Y-%m-%dT%H:%M:%SZ")),
        now_utc=later,
        worker_id="timer",
        wait_id="wait-42",
        timer_id="timer-1",
    )
    assert d_99.action == "STAY_STANDBY"
    assert restarted.state == SwarmRunState.STANDBY

    # Duplicate delivery of the same timer ID ignored even if quota is now 100%.
    d_dup = restarted.evaluate(
        _snap(100.0, 40.0, captured_at=later.strftime("%Y-%m-%dT%H:%M:%SZ")),
        now_utc=later,
        worker_id="timer",
        wait_id="wait-42",
        timer_id="timer-1",
    )
    assert d_dup.action == "IGNORE_STALE_OR_DUPLICATE_TIMER"
    assert restarted.state == SwarmRunState.STANDBY

    # Direct live coordinator check (no timer_id) at 100% + weekly >= 3% resumes RUNNING.
    d_resume = restarted.evaluate(
        _snap(100.0, 40.0, captured_at=later.strftime("%Y-%m-%dT%H:%M:%SZ")),
        now_utc=later,
        worker_id="quota-guard",
    )
    assert d_resume.action == "RESUME_RUNNING"
    assert restarted.state == SwarmRunState.RUNNING


def test_corrupted_checkpoint_preserves_previous_good_checkpoint(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    good_payload = {"run_id": "swarm_test", "state": "RUNNING", "step": 1}
    good_path, good_sha = _atomic_write_verified_checkpoint(ckpt_dir, "ckpt_0001.json", good_payload)

    # Attempt corrupted write -> must raise and leave latest.json + ckpt_0001.json intact.
    bad_payload = {"run_id": "swarm_test", "state": "STANDBY", "step": 2}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _atomic_write_verified_checkpoint(
            ckpt_dir,
            "ckpt_0002.json",
            bad_payload,
            corrupt_after_temp_write=True,
        )

    assert not (ckpt_dir / "ckpt_0002.json").exists()
    assert list(ckpt_dir.glob("*.tmp")) == []
    pointer = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8"))
    assert pointer["checkpoint_file"] == good_path.name
    assert pointer["sha256"] == good_sha
    assert _load_verified_latest(ckpt_dir) == good_payload
