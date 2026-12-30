"""Static, shell-syntax, and synthetic-condition tests for `.github/workflows/ci.yml` (P11)."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CI_PATH = _REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_workflow() -> dict[str, Any]:
    data = yaml.safe_load(_CI_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _get_on_section(wf: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 parses bare `on:` as boolean True.
    return wf.get("on") or wf.get(True) or {}


def _find_bash() -> str | None:
    on_path = shutil.which("bash")
    if on_path:
        return on_path
    for candidate in (
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _eval_propose_if(ctx: dict[str, Any]) -> bool:
    return (
        ctx["event_name"] == "push"
        and not ctx.get("deleted", False)
        and ctx["ref"] != "refs/heads/main"
        and ctx["repository"] == "LongLeVuHuy/VIDENTRA"
        and ctx["actor_id"] == "151668526"
        and ctx["triggering_actor"] == ctx["repository_owner"]
    )


def _eval_test_if(ctx: dict[str, Any]) -> bool:
    if ctx["event_name"] == "push" and not ctx.get("deleted", False):
        return True
    if ctx["event_name"] == "pull_request":
        if ctx["actor"] == "github-actions[bot]":
            return False
        same_repo = ctx["pr_head_repo"] == ctx["repository"]
        return (not same_repo) or (ctx["action"] != "synchronize")
    return False


def _eval_merge_if(ctx: dict[str, Any], *, upstream_success: bool, pr_number: str, base_sha: str) -> bool:
    return (
        upstream_success
        and _eval_propose_if(ctx)
        and bool(pr_number)
        and bool(base_sha)
    )


def _eval_jq_merge_guard(pr: dict[str, Any], env: dict[str, str]) -> bool:
    """Exact mirror of the `jq -e` predicate in `.github/workflows/ci.yml` merge job."""
    return (
        pr.get("state") == "open"
        and pr.get("draft") is False
        and pr.get("head", {}).get("repo", {}).get("full_name") == env["GITHUB_REPOSITORY"]
        and pr.get("head", {}).get("ref") == env["GITHUB_REF_NAME"]
        and pr.get("head", {}).get("sha") == env["GITHUB_SHA"]
        and pr.get("base", {}).get("ref") == "main"
        and pr.get("base", {}).get("sha") == env["BASE"]
    )


def test_ci_workflow_structure_permissions_and_pinned_actions() -> None:
    wf = _load_workflow()
    on_sec = _get_on_section(wf)
    assert "pull_request_target" not in on_sec
    assert on_sec["push"]["branches"] == ["**"]
    assert on_sec["pull_request"]["branches"] == ["main"]
    assert on_sec["pull_request"]["types"] == ["opened", "synchronize", "reopened", "ready_for_review"]

    # Workflow-level read-only permissions; test job must NOT escalate permissions.
    assert wf["permissions"] == {"contents": "read"}
    jobs = wf["jobs"]
    assert "permissions" not in jobs["test"]

    # Concurrency keeps push and pull_request separate so PR cannot cancel push before merge.
    group = wf["concurrency"]["group"]
    assert "github.event_name" in group and "github.ref" in group
    assert wf["concurrency"]["cancel-in-progress"] is True

    # Verify non-comment YAML lines do not reference pull_request_target, PATs, or self-approval APIs.
    raw_code = "\n".join(
        line for line in _CI_PATH.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")
    )
    assert "pull_request_target" not in raw_code
    assert "PAT" not in raw_code
    assert "actions/runs/" not in raw_code or "/approve" not in raw_code

    # Every `uses:` action must be pinned to a full 40-hex commit SHA.
    sha_re = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
    uses_list = [
        step["uses"]
        for job in jobs.values()
        for step in job.get("steps", [])
        if "uses" in step
    ]
    assert len(uses_list) >= 2
    for uses in uses_list:
        assert sha_re.match(uses), f"Action not pinned to 40-hex SHA: {uses}"


def test_ci_workflow_yaml_if_clauses_match_tested_invariants() -> None:
    jobs = _load_workflow()["jobs"]
    test_if = " ".join(str(jobs["test"]["if"]).split())
    assert "github.actor != 'github-actions[bot]'" in test_if
    assert "github.event.pull_request.head.repo.full_name != github.repository" in test_if
    assert "github.event.action != 'synchronize'" in test_if

    merge_if = " ".join(str(jobs["merge"]["if"]).split())
    for needle in (
        "success()",
        "github.event_name == 'push'",
        "!github.event.deleted",
        "github.ref != 'refs/heads/main'",
        "github.repository == 'LongLeVuHuy/VIDENTRA'",
        "github.actor_id == '151668526'",
        "github.triggering_actor == github.repository_owner",
        "needs.propose.outputs.number != ''",
        "needs.test.outputs.base != ''",
    ):
        assert needle in merge_if, f"Missing guard in merge.if: {needle}"

    merge_run = "\n".join(str(step.get("run", "")) for step in jobs["merge"]["steps"])
    for jq_clause in (
        '.state == "open"',
        ".draft == false",
        ".head.repo.full_name == env.GITHUB_REPOSITORY",
        ".head.ref == env.GITHUB_REF_NAME",
        ".head.sha == env.GITHUB_SHA",
        '.base.ref == "main"',
        ".base.sha == env.BASE",
    ):
        assert jq_clause in merge_run


def test_ci_workflow_shell_scripts_pass_bash_syntax_check() -> None:
    bash = _find_bash()
    assert bash is not None, "Expected bash (PATH or Git Bash) to verify workflow shell syntax"
    jobs = _load_workflow()["jobs"]
    checked = 0
    for job_name, job in jobs.items():
        for idx, step in enumerate(job.get("steps", [])):
            script = step.get("run")
            if not script:
                continue
            proc = subprocess.run(
                [bash, "-n"],
                input=str(script),
                text=True,
                capture_output=True,
                check=False,
            )
            assert proc.returncode == 0, f"bash -n failed for {job_name}[{idx}]: {proc.stderr}"
            checked += 1
    assert checked >= 6


@pytest.mark.parametrize(
    ("name", "ctx", "upstream_ok", "pr_num", "base_sha", "pr_payload", "expect_propose", "expect_test", "expect_merge"),
    [
        (
            "valid_owner_push",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/feat/x",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "42",
            "base111",
            {
                "state": "open",
                "draft": False,
                "head": {"repo": {"full_name": "LongLeVuHuy/VIDENTRA"}, "ref": "feat/x", "sha": "head222"},
                "base": {"ref": "main", "sha": "base111"},
            },
            True,
            True,
            True,
        ),
        (
            "duplicate_same_repo_pr_synchronize",
            {
                "event_name": "pull_request",
                "deleted": False,
                "ref": "refs/pull/42/merge",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
                "pr_head_repo": "LongLeVuHuy/VIDENTRA",
                "action": "synchronize",
            },
            True,
            "42",
            "base111",
            None,
            False,
            False,
            False,
        ),
        (
            "bot_opened_pr_skipped",
            {
                "event_name": "pull_request",
                "deleted": False,
                "ref": "refs/pull/42/merge",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "github-actions[bot]",
                "actor_id": "41898282",
                "triggering_actor": "github-actions[bot]",
                "repository_owner": "LongLeVuHuy",
                "pr_head_repo": "LongLeVuHuy/VIDENTRA",
                "action": "opened",
            },
            True,
            "",
            "",
            None,
            False,
            False,
            False,
        ),
        (
            "manual_same_repo_pr_opened",
            {
                "event_name": "pull_request",
                "deleted": False,
                "ref": "refs/pull/43/merge",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
                "pr_head_repo": "LongLeVuHuy/VIDENTRA",
                "action": "opened",
            },
            True,
            "",
            "",
            None,
            False,
            True,
            False,
        ),
        (
            "fork_pr_synchronize_runs_test_only",
            {
                "event_name": "pull_request",
                "deleted": False,
                "ref": "refs/pull/44/merge",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "contributor",
                "actor_id": "999",
                "triggering_actor": "contributor",
                "repository_owner": "LongLeVuHuy",
                "pr_head_repo": "contributor/VIDENTRA",
                "action": "synchronize",
            },
            True,
            "",
            "",
            None,
            False,
            True,
            False,
        ),
        (
            "non_owner_push_no_automerge",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/feat/y",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "someone_else",
                "actor_id": "888",
                "triggering_actor": "someone_else",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "",
            "base111",
            None,
            False,
            True,
            False,
        ),
        (
            "draft_pr_blocked_by_jq_guard",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/feat/x",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "42",
            "base111",
            {
                "state": "open",
                "draft": True,
                "head": {"repo": {"full_name": "LongLeVuHuy/VIDENTRA"}, "ref": "feat/x", "sha": "head222"},
                "base": {"ref": "main", "sha": "base111"},
            },
            True,
            True,
            False,
        ),
        (
            "test_failure_blocks_merge",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/feat/x",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            False,
            "42",
            "base111",
            None,
            True,
            True,
            False,
        ),
        (
            "stale_head_sha_blocked_by_jq_guard",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/feat/x",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "42",
            "base111",
            {
                "state": "open",
                "draft": False,
                "head": {"repo": {"full_name": "LongLeVuHuy/VIDENTRA"}, "ref": "feat/x", "sha": "newer999"},
                "base": {"ref": "main", "sha": "base111"},
            },
            True,
            True,
            False,
        ),
        (
            "stale_base_sha_blocked_by_jq_guard",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/feat/x",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "42",
            "base111",
            {
                "state": "open",
                "draft": False,
                "head": {"repo": {"full_name": "LongLeVuHuy/VIDENTRA"}, "ref": "feat/x", "sha": "head222"},
                "base": {"ref": "main", "sha": "moved_main_333"},
            },
            True,
            True,
            False,
        ),
        (
            "direct_main_push_tests_without_automerge",
            {
                "event_name": "push",
                "deleted": False,
                "ref": "refs/heads/main",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "",
            "",
            None,
            False,
            True,
            False,
        ),
        (
            "deleted_branch_push_skips_everything",
            {
                "event_name": "push",
                "deleted": True,
                "ref": "refs/heads/feat/old",
                "repository": "LongLeVuHuy/VIDENTRA",
                "actor": "LongLeVuHuy",
                "actor_id": "151668526",
                "triggering_actor": "LongLeVuHuy",
                "repository_owner": "LongLeVuHuy",
            },
            True,
            "",
            "",
            None,
            False,
            False,
            False,
        ),
    ],
)
def test_ci_workflow_synthetic_scenarios(
    name: str,
    ctx: dict[str, Any],
    upstream_ok: bool,
    pr_num: str,
    base_sha: str,
    pr_payload: dict[str, Any] | None,
    expect_propose: bool,
    expect_test: bool,
    expect_merge: bool,
) -> None:
    env = {
        "GITHUB_REPOSITORY": "LongLeVuHuy/VIDENTRA",
        "GITHUB_REF_NAME": "feat/x",
        "GITHUB_SHA": "head222",
        "BASE": "base111",
    }
    assert _eval_propose_if(ctx) is expect_propose, name
    assert _eval_test_if(ctx) is expect_test, name
    merge_job_runs = _eval_merge_if(ctx, upstream_success=upstream_ok, pr_number=pr_num, base_sha=base_sha)
    if pr_payload is not None:
        actual_merge = merge_job_runs and _eval_jq_merge_guard(pr_payload, env)
    else:
        actual_merge = merge_job_runs
    assert actual_merge is expect_merge, name
