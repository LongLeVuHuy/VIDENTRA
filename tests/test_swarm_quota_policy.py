"""Unit tests for VIDENTRA Swarm quota guard and state machine policy."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from videntra.ops.swarm_quota_guard import (
    QuotaAction,
    QuotaSnapshot,
    SwarmQuotaGuard,
    SwarmRunState,
    evaluate_quota_policy,
    parse_agy_usage_json,
)


def _snap(
    five_h: float | None = 50.0,
    weekly: float | None = 50.0,
    *,
    is_error: bool = False,
    error_reason: str | None = None,
) -> QuotaSnapshot:
    return QuotaSnapshot(
        five_hour_remaining_pct=five_h,
        weekly_remaining_pct=weekly,
        five_hour_reset_at="2026-12-14T22:45:54Z",
        weekly_reset_at="2026-12-20T04:31:43Z",
        captured_at="2026-12-14T17:48:21Z",
        source="agy_usage_json",
        is_error=is_error,
        error_reason=error_reason,
    )


def test_running_exact_boundaries_stay_running() -> None:
    d_5h = evaluate_quota_policy(SwarmRunState.RUNNING, _snap(five_h=10.0, weekly=50.0))
    assert d_5h.next_state == SwarmRunState.RUNNING
    assert d_5h.action == QuotaAction.CONTINUE

    d_wk = evaluate_quota_policy(SwarmRunState.RUNNING, _snap(five_h=50.0, weekly=3.0))
    assert d_wk.next_state == SwarmRunState.RUNNING
    assert d_wk.action == QuotaAction.CONTINUE

    d_both = evaluate_quota_policy(SwarmRunState.RUNNING, _snap(five_h=10.0, weekly=3.0))
    assert d_both.next_state == SwarmRunState.RUNNING
    assert d_both.action == QuotaAction.CONTINUE


def test_running_below_thresholds_trigger_standby_or_terminate() -> None:
    d_standby = evaluate_quota_policy(SwarmRunState.RUNNING, _snap(five_h=9.9, weekly=3.0))
    assert d_standby.next_state == SwarmRunState.STANDBY
    assert d_standby.action == QuotaAction.ENTER_STANDBY

    d_term = evaluate_quota_policy(SwarmRunState.RUNNING, _snap(five_h=80.0, weekly=2.9))
    assert d_term.next_state == SwarmRunState.TERMINATE_SHUTDOWN
    assert d_term.action == QuotaAction.TERMINATE_SHUTDOWN


def test_both_low_weekly_takes_priority_over_5h_standby() -> None:
    decision = evaluate_quota_policy(SwarmRunState.RUNNING, _snap(five_h=9.9, weekly=2.9))
    assert decision.next_state == SwarmRunState.TERMINATE_SHUTDOWN
    assert decision.action == QuotaAction.TERMINATE_SHUTDOWN
    assert "weekly" in decision.reason.lower()


def test_both_tracks_verified_won_terminates_from_any_state() -> None:
    for state in (SwarmRunState.RUNNING, SwarmRunState.STANDBY):
        decision = evaluate_quota_policy(
            state,
            _snap(five_h=95.0, weekly=70.0),
            both_tracks_verified_won=True,
        )
        assert decision.next_state == SwarmRunState.TERMINATE_SHUTDOWN
        assert decision.action == QuotaAction.TERMINATE_SHUTDOWN


@pytest.mark.parametrize(
    "snapshot",
    [
        _snap(five_h=None, weekly=69.0),
        _snap(five_h=94.0, weekly=None),
        _snap(five_h=None, weekly=None),
        _snap(five_h=94.0, weekly=69.0, is_error=True, error_reason="cli_login_required"),
    ],
)
def test_missing_or_error_quota_never_shuts_down_or_coerces_zero(snapshot: QuotaSnapshot) -> None:
    decision = evaluate_quota_policy(SwarmRunState.RUNNING, snapshot)
    assert decision.next_state == SwarmRunState.RUNNING
    assert decision.action == QuotaAction.HOLD_MISSING_DATA
    assert decision.missing_fields or snapshot.is_error


def test_standby_resume_requires_100pct_5h_and_weekly_at_least_3pct() -> None:
    # 99% 5h is NOT enough to resume even though > 10%
    d_99 = evaluate_quota_policy(SwarmRunState.STANDBY, _snap(five_h=99.0, weekly=50.0))
    assert d_99.next_state == SwarmRunState.STANDBY
    assert d_99.action == QuotaAction.STAY_STANDBY

    # 100% 5h + weekly >= 3% resumes RUNNING
    d_100_ok = evaluate_quota_policy(SwarmRunState.STANDBY, _snap(five_h=100.0, weekly=3.0))
    assert d_100_ok.next_state == SwarmRunState.RUNNING
    assert d_100_ok.action == QuotaAction.RESUME_RUNNING

    # 100% 5h + weekly < 3% terminates instead of resuming
    d_100_low_wk = evaluate_quota_policy(SwarmRunState.STANDBY, _snap(five_h=100.0, weekly=2.9))
    assert d_100_low_wk.next_state == SwarmRunState.TERMINATE_SHUTDOWN
    assert d_100_low_wk.action == QuotaAction.TERMINATE_SHUTDOWN


def test_parse_agy_usage_json_converts_fraction_and_fails_safely() -> None:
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
                                    "remaining_fraction": 0.689055,
                                    "reset_time": "2026-12-20T04:31:43Z",
                                },
                                {
                                    "id": "gemini-5h",
                                    "window": "5h",
                                    "remaining_fraction": 0.936136,
                                    "reset_time": "2026-12-14T22:45:54Z",
                                },
                            ],
                        }
                    ]
                },
            },
        }
    )
    snap = parse_agy_usage_json(payload, captured_at="2026-12-14T17:48:21Z")
    assert not snap.is_error
    assert snap.five_hour_remaining_pct == pytest.approx(93.6136)
    assert snap.weekly_remaining_pct == pytest.approx(68.9055)
    assert snap.five_hour_reset_at == "2026-12-14T22:45:54Z"
    assert snap.weekly_reset_at == "2026-12-20T04:31:43Z"

    # Missing weekly bucket -> weekly_remaining_pct must remain None (NEVER 0.0!)
    partial_payload = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-5h",
                                    "window": "5h",
                                    "remaining_fraction": 0.5,
                                    "reset_time": "2026-12-14T22:45:54Z",
                                }
                            ],
                        }
                    ]
                }
            },
        }
    )
    partial_snap = parse_agy_usage_json(partial_payload)
    assert partial_snap.five_hour_remaining_pct == pytest.approx(50.0)
    assert partial_snap.weekly_remaining_pct is None

    err_snap = parse_agy_usage_json("{not json")
    assert err_snap.is_error
    assert err_snap.five_hour_remaining_pct is None
    assert err_snap.weekly_remaining_pct is None


def test_guard_restart_recovery_and_concurrent_single_lock_idempotency(tmp_path: Path) -> None:
    state_file = tmp_path / "quota_guard_state.json"
    shutdown_calls: list[str] = []

    guard = SwarmQuotaGuard(state_file=state_file, shutdown_runner=shutdown_calls.append)

    # 8 concurrent worker alerts reporting 9.9% 5h must yield exactly 1 transition to STANDBY
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda i: guard.process_snapshot(
                    _snap(five_h=9.9, weekly=50.0),
                    worker_id=f"worker-{i}",
                    standby_timer_id="timer-1",
                ),
                range(8),
            )
        )

    assert all(r.next_state == SwarmRunState.STANDBY for r in results)
    transitions = [r for r in results if r.state_changed]
    assert len(transitions) == 1
    assert shutdown_calls == []

    # Simulate process restart by instantiating a new guard from the same state_file
    restarted = SwarmQuotaGuard(state_file=state_file, shutdown_runner=shutdown_calls.append)
    assert restarted.state == SwarmRunState.STANDBY
    assert restarted.active_standby_timer_id == "timer-1"

    # 99% on restart keeps STANDBY
    r99 = restarted.process_snapshot(_snap(five_h=99.0, weekly=50.0), worker_id="ops-keeper")
    assert r99.next_state == SwarmRunState.STANDBY
    assert r99.action == QuotaAction.STAY_STANDBY
    assert not r99.state_changed

    # 100% + weekly >= 3% resumes RUNNING and clears standby timer
    r100 = restarted.process_snapshot(_snap(five_h=100.0, weekly=3.0), worker_id="ops-keeper")
    assert r100.next_state == SwarmRunState.RUNNING
    assert r100.action == QuotaAction.RESUME_RUNNING
    assert r100.state_changed
    assert restarted.active_standby_timer_id is None

    # Dry-run shutdown never calls shutdown_runner even when weekly < 3% & coordinator_confirmed=True
    r_dry = restarted.process_snapshot(
        _snap(five_h=50.0, weekly=2.9),
        worker_id="ops-keeper",
        coordinator_confirmed=True,
        dry_run=True,
    )
    assert r_dry.next_state == SwarmRunState.TERMINATE_SHUTDOWN
    assert r_dry.action == QuotaAction.TERMINATE_SHUTDOWN
    assert r_dry.shutdown_executed is False
    assert r_dry.shutdown_command is not None
    assert shutdown_calls == []


def test_shutdown_blocked_without_coordinator_confirmation(tmp_path: Path) -> None:
    shutdown_calls: list[str] = []
    guard = SwarmQuotaGuard(
        state_file=tmp_path / "quota_guard_confirm.json",
        shutdown_runner=shutdown_calls.append,
    )
    decision = guard.process_snapshot(
        _snap(five_h=50.0, weekly=2.9),
        worker_id="ops-keeper",
        coordinator_confirmed=False,
        dry_run=False,
    )
    assert decision.action == QuotaAction.TERMINATE_SHUTDOWN
    assert decision.shutdown_executed is False
    assert shutdown_calls == []


def test_parse_agy_usage_json_rejects_out_of_range_fraction() -> None:
    payload = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {"window": "5h", "remaining_fraction": -0.05},
                                {"window": "weekly", "remaining_fraction": 1.5},
                            ],
                        }
                    ]
                }
            },
        }
    )
    snap = parse_agy_usage_json(payload)
    assert snap.five_hour_remaining_pct is None
    assert snap.weekly_remaining_pct is None
