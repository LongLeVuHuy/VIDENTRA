# Contributing to VIDENTRA

Thank you for your interest in improving **VIDENTRA**! Please follow the engineering and research integrity standards below before submitting any pull request.

## 1. Non-Negotiable Scientific & Data Integrity Rules
1. **Zero Leakage (`40/40/20`):** Never tune hyperparameters, train rankers/grounders, or select models using `Valid-Confirm`, `Test`, or `fresh_test` splits.
2. **Ground Truth Isolation:** Runtime modules (`src/videntra/{retrieval,sampling,query,ranking,localization}/`) must never read ground-truth video IDs, timestamps, or evaluation annotations.
3. **Exact Timeline Contracts:** Frame indices must follow 0-based presentation order from PyAV decoding, and timestamps must use `PTS * time_base` rather than `frame_index / FPS` approximations.
4. **Honest Reporting:** Report exact split names, gallery sizes, query counts, hardware, cache conditions, and statistical uncertainty (`95%` paired bootstrap CI).

## 2. Development & Test-Driven Workflow
1. Create a clean Python 3.12 virtual environment and install dependencies (`pip install -r requirements.txt` and `pip install --no-build-isolation --no-deps -e .`).
2. Write failing unit/integration tests **first** (Red-Green-Refactor) under `tests/<module>/`.
3. Keep changes minimal, modular, and free of duplicated logic or personal hardcoded paths.
4. For a clean checkout, install `pip install -e ".[dev]"` and prepare the public TVR reference evaluator as in [CI](.github/workflows/ci.yml). The parity tests require the pinned file even without datasets. Run these commands at the repository root in PowerShell if you do not already have the evaluator.
   ```powershell
   $file = "work/external_benchmarks/upstream/TVRetrieval/standalone_eval/eval.py"
   if (!(Test-Path -LiteralPath $file)) {
       New-Item -ItemType Directory -Force -Path (Split-Path $file) | Out-Null
       curl.exe -fsSL --retry 3 https://raw.githubusercontent.com/jayleicn/TVRetrieval/7e819959a1213731c6bfa8857098885c7a474e88/standalone_eval/eval.py -o $file
   }
   if ((Get-FileHash $file).Hash -notin @("7ba192993f461e92235614f5033dc5700155ca2cf61d2d0b8f98cbc211786f3a", "1e284b9b3eb6d330b7fc733d7ea3b0866cc0e693a7707c2b96c7a4f5afc4212b")) { throw "Unexpected TVR evaluator (LF or CRLF expected)" }
   python -m videntra doctor
   python -m pytest -q
   ```
5. With the full local corpus and model weights, also run the serving checks.
   ```powershell
   .\.venv\Scripts\python.exe -B -m videntra doctor --strict
   .\.venv\Scripts\python.exe -B -m videntra dataset verify
   ```

## 3. Documentation & Checkpoints
- Update `docs/PROGRESS.md` and `docs/plans/master_upgrade_plan.md` when completing major milestones.
- Never commit raw media, `.db`, `.faiss`, `.npy`, `.npz`, `.pt`, `.env`, or large checkpoints (`.gitignore` enforces these exclusions).

## 4. GitHub Actions

Every owner push to a branch other than `main` opens or reuses a pull request into `main` if there are changes. The `test` job combines that branch with the current `main`, runs `python -m videntra doctor` and `python -m pytest -q`, and has read-only repository access. A separate `merge` job merges only on a successful owner `push` run to a non-`main` branch when the PR is open, non-draft, same-repo, and still matches both the tested head SHA and base SHA. If `main` moves during testing, update the branch and push again. Fork PRs and pushes from other contributors never invoke the automatic `merge` job.

To avoid duplicate runs, `pull_request` is limited to `[opened, synchronize, reopened, ready_for_review]`, and the `test` job skips `github-actions[bot]` PR events and same-repo `synchronize` events (already covered by the `push` trigger), while keeping `push` and `pull_request` in separate concurrency groups so a PR event cannot cancel an in-flight `push` run before `merge`. Direct pushes to `main`, manual same-repo PRs (`opened`/`reopened`/`ready_for_review`), and all fork PR events still run CI.

**Platform note (`GITHUB_TOKEN` PRs):** In GitHub Actions, a `pull_request` event emitted by `GITHUB_TOKEN` (such as run `52596646181` triggered by run `52596610764`) is gated by GitHub's anti-recursion policy in `action_required` before any job-level `if:` runs. We intentionally avoid `pull_request_target`, PATs, self-approval, and write permissions on `test`. If you ever want zero `action_required` bot runs in the Actions UI, configure a dedicated GitHub App scoped solely to `LongLeVuHuy/VIDENTRA` with `Contents: Read & write` and `Pull requests: Read & write`, and mint a short-lived token with `actions/create-github-app-token` **only** in the `propose` and `merge` jobs (never in `test`).
