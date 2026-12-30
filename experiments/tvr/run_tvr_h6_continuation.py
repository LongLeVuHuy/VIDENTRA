"""Orchestrate Wave 3 H-TVR-6: Stage-2 v4 warm-start continuation (ep 10 -> 16) on tvr_train_sub -> tvr_dev.

Strict invariants:
- Never overwrites `work/external_benchmarks/tvr_videntra/vcmr_stage2_v4_fixed/`.
- Never touches `tvr_val` or edits `src/*` / `scripts/train_tvr_vcmr_v4.py`.
- Uses verified Track D `D3` `eco` FP16 geometry: `--runtime-profile eco --batch-size 12 --long-batch-size 6 --grad-accum 3 --n-neg 8`.
- Explicit warm-start via `--init-weights-from` (NEVER `--resume-ckpt`).
- Pre-registered early-stop gate right after epoch 2 evaluation AND atomic `latest_vcmr_v4.pt` save:
  if `VCMR K30 0.7-r1 <= 10.04%` AND `SVMR 0.7-r1 <= 27.34%`, terminate cleanly.
- Final evaluation uses fixed P0-3 `evaluate_tvr_vcmr(..., use_upstream_if_available=True)` +
  `paired_bootstrap_tvr_vcmr(..., n_resamples=10000, seed=20261215)` against verified v4 ep10 baseline.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.protocol_guard import validate_tvr_run_contract
from videntra.benchmarks.tvr.common import sha256_file
from videntra.evaluation.tvr_vcmr_evaluator import (
    evaluate_tvr_vcmr,
    load_tvr_predictions_by_desc_id,
    paired_bootstrap_tvr_vcmr,
)
from videntra.runtime.checkpointing import atomic_write_text, load_resume_checkpoint
from videntra.runtime.stall_watchdog import (
    ProgressEvent,
    SubprocessProgressState,
    run_command_with_watchdog,
)

# Paths
TRAIN_SCRIPT = REPO_ROOT / "scripts/train_tvr_vcmr_v4.py"
DEV_DIR = REPO_ROOT / "work/external_benchmarks/tvr_dev"
TRAIN_JSONL = DEV_DIR / "tvr_train_sub.jsonl"
EVAL_JSONL = DEV_DIR / "tvr_dev.jsonl"
V2D_JSON = DEV_DIR / "tvr_dev_video2dur_idx.json"
VR_TOP100_PATH = REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_ens_bm25_top100.json"
TRAIN_NEGS_PATH = REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_train_sub_vr_v3_bm25_negs.json"

BASE_DIR = REPO_ROOT / "work/external_benchmarks/tvr_videntra/vcmr_stage2_v4_fixed"
INIT_WEIGHTS_CKPT = BASE_DIR / "best_vcmr_v4.pt"
BASE_PREDS_PATH = BASE_DIR / "tvr_dev_v4_preds_top100.json"
BASE_METRICS_PATH = BASE_DIR / "tvr_dev_v4_metrics.json"

OUT_DIR = REPO_ROOT / "work/experiments/wave3_tvr_v4_cont_20261221"
TRAIN_LOG_PATH = OUT_DIR / "train.log"
TELEMETRY_LATEST_PATH = OUT_DIR / "telemetry_latest.json"
STALL_STATUS_PATH = OUT_DIR / "stall_status.json"
CAND_METRICS_PATH = OUT_DIR / "tvr_dev_v4_metrics.json"
CAND_PREDS_PATH = OUT_DIR / "tvr_dev_v4_preds_top100.json"
RESULTS_PATH = OUT_DIR / "results.json"
REPORT_PATH = OUT_DIR / "report.md"
RECEIPT_PATH = OUT_DIR / "receipt.json"

# Pre-registered thresholds (H-TVR-6, board #48)
EARLY_STOP_VCMR_K30_07_R1 = 10.04
EARLY_STOP_SVMR_07_R1 = 27.34
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261215
EXPECTED_DEV_QUERIES = 10920
VCMR_CELLS = ("0.5-r1", "0.5-r5", "0.5-r10", "0.5-r100", "0.7-r1", "0.7-r5", "0.7-r10", "0.7-r100")

EP_EVAL_RE = re.compile(
    r"^\[ep\s+(\d+)/(\d+)\].*?SVMR\s+0\.5/0\.7-r1=([0-9.]+)/([0-9.]+)\s+VCMR-K30\s+0\.5/0\.7-r1=([0-9.]+)/([0-9.]+)"
)
EP_SKIP_RE = re.compile(r"^\[ep\s+(\d+)/(\d+)\].*?\(eval skipped\)")
STEP_RE = re.compile(r"\[ep\s+(\d+)\s+step\s+(\d+)/(\d+)\]\s+total=([0-9.]+).*?sec/step=([0-9.]+)s")


def query_gpu() -> dict[str, Any]:
    """Query RTX 3060 metrics and compute apps via nvidia-smi."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        apps_res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        apps = [ln.strip() for ln in apps_res.stdout.splitlines() if ln.strip()]
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "name": parts[0],
            "memory_used_mib": float(parts[1]),
            "memory_total_mib": float(parts[2]),
            "temp_c": float(parts[3]),
            "power_w": float(parts[4]),
            "gpu_util_pct": float(parts[5]),
            "active_compute_apps": apps,
        }
    except Exception as exc:
        return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "error": str(exc), "memory_used_mib": -1.0}


def wait_for_gpu_release(timeout_sec: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last = query_gpu()
    while time.monotonic() < deadline:
        if last.get("memory_used_mib", -1.0) == 0.0 and not last.get("active_compute_apps"):
            return last
        time.sleep(2.0)
        last = query_gpu()
    return last


def get_git_info() -> dict[str, Any]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    diff_bytes = subprocess.run(["git", "diff"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    status = subprocess.run(["git", "status", "-s"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return {
        "git_sha": sha,
        "git_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "git_diff_bytes": len(diff_bytes),
        "git_status_dirty": bool(status.strip()),
    }


class GpuMonitor(threading.Thread):
    def __init__(self, state_ref: dict[str, Any], interval_sec: float = 15.0) -> None:
        super().__init__(daemon=True)
        self.state_ref = state_ref
        self.interval_sec = interval_sec
        self.stop_event = threading.Event()
        self.peak_vram_mib = 0.0
        self.peak_temp_c = 0.0
        self.max_power_w = 0.0
        self.samples = 0

    def run(self) -> None:
        while not self.stop_event.is_set():
            g = query_gpu()
            if g.get("memory_used_mib", -1.0) >= 0.0:
                self.samples += 1
                self.peak_vram_mib = max(self.peak_vram_mib, float(g["memory_used_mib"]))
                self.peak_temp_c = max(self.peak_temp_c, float(g.get("temp_c", 0.0)))
                self.max_power_w = max(self.max_power_w, float(g.get("power_w", 0.0)))
                progress_obj: SubprocessProgressState | None = self.state_ref.get("progress")
                sec_since_prog = (
                    round(time.monotonic() - progress_obj.last_progress_monotonic, 1)
                    if progress_obj is not None
                    else 0.0
                )
                snap = {
                    **g,
                    "status": self.state_ref.get("status", "running"),
                    "peak_vram_smi_mib": self.peak_vram_mib,
                    "peak_temp_c": self.peak_temp_c,
                    "max_power_w": self.max_power_w,
                    "live_progress": self.state_ref.get("live_progress", ""),
                    "last_progress_at_utc": progress_obj.last_progress_utc if progress_obj is not None else None,
                    "sec_since_last_progress": sec_since_prog,
                    "last_ckpt_saved_at_utc": progress_obj.last_ckpt_utc if progress_obj is not None else None,
                    "elapsed_sec": round(time.monotonic() - self.state_ref["t_start"], 1),
                }
                try:
                    atomic_write_text(json.dumps(snap, indent=2) + "\n", TELEMETRY_LATEST_PATH)
                except Exception:
                    pass
            self.stop_event.wait(self.interval_sec)


def wait_for_atomic_ckpt_update(ckpt_path: Path, min_mtime: float, timeout_sec: float = 90.0) -> bool:
    """Wait until `ckpt_path` is atomically replaced (mtime > min_mtime) and no `.tmp` siblings remain."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        tmp_files = list(ckpt_path.parent.glob("*.tmp*"))
        if ckpt_path.exists() and not tmp_files:
            st = ckpt_path.stat()
            if st.st_mtime > min_mtime and st.st_size > 1_000_000:
                time.sleep(1.5)
                if not list(ckpt_path.parent.glob("*.tmp*")) and ckpt_path.stat().st_size == st.st_size:
                    return True
        time.sleep(1.0)
    return False


def should_resume_from_checkpoint(ckpt_path: Path, *, target_epochs: int = 6) -> bool:
    """Return True iff `ckpt_path` is a valid resumable incomplete checkpoint."""
    if not ckpt_path.is_file():
        return False
    ck = load_resume_checkpoint(ckpt_path, map_location="cpu")
    if ck is None:
        return False
    if ck.get("epoch_completed", True) and int(ck.get("epoch", 0)) >= int(target_epochs):
        return False
    return True


def build_train_cmd(
    *,
    out_dir: Path = OUT_DIR,
    init_weights_ckpt: Path = INIT_WEIGHTS_CKPT,
    epochs: int = 6,
    stall_timeout_sec: float = 600.0,
    ckpt_every_sec: float = 600.0,
    log_every: int | None = None,
    prefetch_timeout_sec: float = 120.0,
    auto_resume: bool = True,
) -> list[str]:
    """Build `train_tvr_vcmr_v4.py` CLI command, auto-selecting `--resume-ckpt` for incomplete mid-epoch runs."""
    del stall_timeout_sec  # enforced by parent watchdog
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--train-jsonl", str(TRAIN_JSONL),
        "--eval-jsonl", str(EVAL_JSONL),
        "--v2d-json", str(V2D_JSON),
        "--vr-top100-path", str(VR_TOP100_PATH),
        "--vr-source", "ens_bm25",
        "--train-negs-path", str(TRAIN_NEGS_PATH),
    ]
    latest_ckpt = out_dir / "latest_vcmr_v4.pt"
    if auto_resume and should_resume_from_checkpoint(latest_ckpt, target_epochs=epochs):
        cmd.extend(["--resume-ckpt", str(latest_ckpt)])
    else:
        cmd.extend(["--init-weights-from", str(init_weights_ckpt)])

    cmd.extend([
        "--lr", "7.5e-5",
        "--epochs", str(epochs),
        "--eval-every", "2",
        "--runtime-profile", "eco",
        "--batch-size", "12",
        "--long-batch-size", "6",
        "--grad-accum", "3",
        "--n-neg", "8",
        "--seed", str(BOOTSTRAP_SEED),
        "--ckpt-every-sec", str(ckpt_every_sec),
        "--prefetch-timeout-sec", str(prefetch_timeout_sec),
        "--out-dir", str(out_dir),
    ])
    if log_every is not None:
        cmd.extend(["--log-every", str(log_every)])
    return cmd


def run_eval_only_k50(*, stall_timeout_sec: float = 600.0) -> None:
    """Evaluate `best_vcmr_v4.pt` at K=(10,30,50) + SVMR and serialize `tvr_dev_v4_preds_top100.json`."""
    code = r"""
from datetime import datetime, timezone
import gc, json, sys
from pathlib import Path
from typing import Mapping
import torch

REPO_ROOT = Path(sys.argv[1])
OUT_DIR = Path(sys.argv[2])
EVAL_JSONL = Path(sys.argv[3])
V2D_JSON = Path(sys.argv[4])
VR_TOP100_PATH = Path(sys.argv[5])

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from videntra.benchmarks.tvr.dataset import DEFAULT_TVR_FEATURE_ROOT, TVRFeatureBank
from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4
from videntra.evaluation.tvr_vcmr_evaluator import serialize_tvr_predictions
from videntra.runtime.checkpointing import atomic_write_text, load_resume_checkpoint
from videntra.runtime.hardware_profiles import apply_runtime_profile, resolve_runtime_profile
from videntra.evaluation.tvr_vcmr_dev import evaluate_vcmr_dev_v4
from videntra.evaluation.tvr_vcmr_evaluator import evaluate_svmr_dev_v4

profile = resolve_runtime_profile("eco")
prof_receipt = apply_runtime_profile(profile)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ckpt_path = OUT_DIR / "best_vcmr_v4.pt"
if not ckpt_path.exists():
    ckpt_path = OUT_DIR / "latest_vcmr_v4.pt"
ck = load_resume_checkpoint(ckpt_path, map_location=device)
assert ck is not None

latest_ck_path = OUT_DIR / "latest_vcmr_v4.pt"
history = ck.get("history", [])
if latest_ck_path.exists():
    lck = load_resume_checkpoint(latest_ck_path, map_location="cpu")
    if lck is not None and len(lck.get("history", [])) >= len(history):
        history = lck.get("history", [])
    del lck

dev_rows = [json.loads(l) for l in EVAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
raw_v2d = json.loads(V2D_JSON.read_text(encoding="utf-8"))
dev_v2d = raw_v2d["val"] if "val" in raw_v2d else raw_v2d
vr_raw = json.loads(VR_TOP100_PATH.read_text(encoding="utf-8"))
vr_dev_all = vr_raw["ens_bm25"] if "ens_bm25" in vr_raw else vr_raw

dev_vids = sorted({str(r["vid_name"]) for r in dev_rows})
dev_dids = [int(r["desc_id"]) for r in dev_rows]
bank = TVRFeatureBank(feature_root=DEFAULT_TVR_FEATURE_ROOT, video_names=dev_vids, desc_ids=dev_dids)

model = VIDENTRAVCMRStage2V4(
    d_model=384, nhead=8, win_size=5, max_ctx_len=100, max_desc_len=30,
    max_pred_l=36, vlad_clusters=16, gru_layers=1, dropout=0.1, drop_path=0.1,
).to(device)
model.load_state_dict(ck["model_state_dict"], strict=True)
best_ep = int(ck.get("best_ep", ck.get("epoch", 0)))
best_score = float(ck.get("best_metric", ck.get("best_score", -1.0)))

metrics_by_k, preds_by_k, _ = evaluate_vcmr_dev_v4(
    model, dev_rows, dev_v2d, vr_dev_all, bank, device, k_list=(10, 30, 50), alpha_vr=1.5, tau_vr=1.0
)
svmr_final = evaluate_svmr_dev_v4(model, dev_rows, dev_v2d, bank, device)
vram_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if device.type == "cuda" else 0.0

atomic_write_text(
    json.dumps(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "best_epoch": best_ep,
            "best_metric": best_score,
            "early_stopped_at_ep2": True,
            "svmr": svmr_final,
            "metrics_by_k": {k: v["metrics"] for k, v in metrics_by_k.items()},
            "metrics_by_type_k50": metrics_by_k[50]["metrics_by_type"],
            "history": history,
            "runtime_profile": prof_receipt,
            "peak_vram_reserved_mib": vram_res,
        },
        indent=2,
    ) + "\n",
    OUT_DIR / "tvr_dev_v4_metrics.json",
)

vmap = dev_v2d["val"] if ("val" in dev_v2d and isinstance(dev_v2d["val"], Mapping)) else dev_v2d
dev_vid2idx = {vn: int(info[1] if isinstance(info, (list, tuple)) else info["idx"]) for vn, info in vmap.items()}
payload_preds = serialize_tvr_predictions(dev_rows, preds_by_k[50], dev_vid2idx, max_pred_per_query=100)
atomic_write_text(json.dumps(payload_preds) + "\n", OUT_DIR / "tvr_dev_v4_preds_top100.json")

del model, bank, ck
gc.collect()
if device.type == "cuda":
    torch.cuda.empty_cache()
print(f"[eval_only_k50] Done best_ep={best_ep} K50 0.5/0.7-r1={metrics_by_k[50]['metrics']['0.5-r1']:.2f}/{metrics_by_k[50]['metrics']['0.7-r1']:.2f}", flush=True)
"""
    print("[H-TVR-6] Running K=50 + SVMR evaluation on best_vcmr_v4.pt...", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with TRAIN_LOG_PATH.open("a", encoding="utf-8") as lf:
        lf.write("\n=== POST-EARLY-STOP K=50 EVAL ===\n")
    res = run_command_with_watchdog(
        [sys.executable, "-c", code, str(REPO_ROOT), str(OUT_DIR), str(EVAL_JSONL), str(V2D_JSON), str(VR_TOP100_PATH)],
        cwd=REPO_ROOT,
        env=env,
        log_path=TRAIN_LOG_PATH,
        log_mode="a",
        stall_timeout_sec=stall_timeout_sec,
        gpu_probe_fn=query_gpu,
        gpu_release_fn=wait_for_gpu_release,
        stall_status_path=STALL_STATUS_PATH,
    )
    if res.timed_out_stall:
        raise RuntimeError(f"eval_only_k50 stalled and was killed (see {STALL_STATUS_PATH})")
    if res.returncode != 0:
        raise RuntimeError(f"eval_only_k50 failed with exit code {res.returncode}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Orchestrate Wave 3 H-TVR-6 with progress watchdog & mid-epoch auto-resume.")
    parser.add_argument("--stall-timeout-sec", type=float, default=600.0)
    parser.add_argument("--ckpt-every-sec", type=float, default=600.0)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--prefetch-timeout-sec", type=float, default=120.0)
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for req in (TRAIN_SCRIPT, TRAIN_JSONL, EVAL_JSONL, V2D_JSON, VR_TOP100_PATH, TRAIN_NEGS_PATH, INIT_WEIGHTS_CKPT, BASE_PREDS_PATH, BASE_METRICS_PATH):
        if not req.is_file():
            raise FileNotFoundError(f"Required file missing: {req}")

    # P0-1 contract verification (train_dev, zero-leakage)
    contract = validate_tvr_run_contract(
        mode="train_dev",
        train_jsonl=TRAIN_JSONL,
        eval_jsonl=EVAL_JSONL,
        vr_top100_path=VR_TOP100_PATH,
    )

    dev_rows = [json.loads(l) for l in EVAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(dev_rows) != EXPECTED_DEV_QUERIES:
        raise RuntimeError(f"Expected {EXPECTED_DEV_QUERIES} tvr_dev queries, got {len(dev_rows)}")

    gpu_initial = query_gpu()
    print(f"[H-TVR-6] GPU initial: {gpu_initial.get('memory_used_mib')} / {gpu_initial.get('memory_total_mib')} MiB, {gpu_initial.get('temp_c')}C", flush=True)

    progress_state = SubprocessProgressState()
    state: dict[str, Any] = {
        "t_start": time.monotonic(),
        "live_progress": "starting",
        "status": "running",
        "progress": progress_state,
    }
    mon = GpuMonitor(state, interval_sec=15.0)
    mon.start()

    cmd = build_train_cmd(
        out_dir=OUT_DIR,
        init_weights_ckpt=INIT_WEIGHTS_CKPT,
        epochs=6,
        stall_timeout_sec=args.stall_timeout_sec,
        ckpt_every_sec=args.ckpt_every_sec,
        log_every=args.log_every,
        prefetch_timeout_sec=args.prefetch_timeout_sec,
        auto_resume=args.auto_resume,
    )
    print(f"[H-TVR-6] Launching (stall_timeout={args.stall_timeout_sec}s, ckpt_every={args.ckpt_every_sec}s, auto_resume={args.auto_resume}): {' '.join(cmd)}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    latest_ckpt = OUT_DIR / "latest_vcmr_v4.pt"
    latest_mtime_before_ep2 = latest_ckpt.stat().st_mtime if latest_ckpt.exists() else 0.0

    early_stopped_at_ep2 = False
    ep2_gate_metrics: dict[str, Any] | None = None
    epoch_wall_sec: dict[int, float] = {}
    t_last_ep_end = time.monotonic()

    def _handle_line(line: str, _ev: ProgressEvent | None, _prog: SubprocessProgressState, _proc: subprocess.Popen[str]) -> bool:
        nonlocal early_stopped_at_ep2, ep2_gate_metrics, latest_mtime_before_ep2, t_last_ep_end
        ms = STEP_RE.search(line)
        if ms:
            state["live_progress"] = f"ep{ms.group(1)} {ms.group(2)}/{ms.group(3)} loss={ms.group(4)} sec/step={ms.group(5)}"

        m_skip = EP_SKIP_RE.search(line)
        if m_skip:
            ep = int(m_skip.group(1))
            now = time.monotonic()
            epoch_wall_sec[ep] = round(now - t_last_ep_end, 2)
            t_last_ep_end = now
            state["live_progress"] = f"ep{ep} done (eval skipped)"
            if ep == 1 and latest_ckpt.exists():
                latest_mtime_before_ep2 = max(latest_mtime_before_ep2, latest_ckpt.stat().st_mtime)

        m_eval = EP_EVAL_RE.search(line)
        if m_eval:
            ep = int(m_eval.group(1))
            svmr_05 = float(m_eval.group(3))
            svmr_07 = float(m_eval.group(4))
            vcmr_k30_05 = float(m_eval.group(5))
            vcmr_k30_07 = float(m_eval.group(6))
            now = time.monotonic()
            epoch_wall_sec[ep] = round(now - t_last_ep_end, 2)
            t_last_ep_end = now
            state["live_progress"] = f"ep{ep} eval SVMR={svmr_07:.2f} VCMR-K30={vcmr_k30_07:.2f}"
            if ep == 2:
                should_stop = (vcmr_k30_07 <= EARLY_STOP_VCMR_K30_07_R1) and (svmr_07 <= EARLY_STOP_SVMR_07_R1)
                ep2_gate_metrics = {
                    "epoch": 2,
                    "svmr_05_r1": svmr_05,
                    "svmr_07_r1": svmr_07,
                    "vcmr_k30_05_r1": vcmr_k30_05,
                    "vcmr_k30_07_r1": vcmr_k30_07,
                    "threshold_vcmr_k30_07_r1": EARLY_STOP_VCMR_K30_07_R1,
                    "threshold_svmr_07_r1": EARLY_STOP_SVMR_07_R1,
                    "triggered_early_stop": should_stop,
                }
                if should_stop:
                    msg = (
                        f"[H-TVR-6] Ep-2 early-stop triggered "
                        f"(VCMR-K30 0.7-r1={vcmr_k30_07:.2f}% <= {EARLY_STOP_VCMR_K30_07_R1:.2f}% "
                        f"AND SVMR 0.7-r1={svmr_07:.2f}% <= {EARLY_STOP_SVMR_07_R1:.2f}%). "
                        f"Waiting for atomic latest_vcmr_v4.pt write...\n"
                    )
                    sys.stdout.write(msg)
                    sys.stdout.flush()
                    ckpt_ok = wait_for_atomic_ckpt_update(latest_ckpt, latest_mtime_before_ep2, timeout_sec=120.0)
                    ep2_gate_metrics["latest_ckpt_verified_updated"] = ckpt_ok
                    state["status"] = "early_stopped"
                    early_stopped_at_ep2 = True
                    return True
                else:
                    msg = (
                        f"[H-TVR-6] Ep-2 passed early-stop gate "
                        f"(VCMR-K30 0.7-r1={vcmr_k30_07:.2f}%, SVMR 0.7-r1={svmr_07:.2f}%). Continuing epochs 3..6.\n"
                    )
                    sys.stdout.write(msg)
                    sys.stdout.flush()
        return False

    resume_cmd_preview = build_train_cmd(
        out_dir=OUT_DIR,
        init_weights_ckpt=INIT_WEIGHTS_CKPT,
        epochs=6,
        stall_timeout_sec=args.stall_timeout_sec,
        ckpt_every_sec=args.ckpt_every_sec,
        log_every=args.log_every,
        prefetch_timeout_sec=args.prefetch_timeout_sec,
        auto_resume=True,
    )
    wd_res = run_command_with_watchdog(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        log_path=TRAIN_LOG_PATH,
        log_mode="a" if "--resume-ckpt" in cmd else "w",
        stall_timeout_sec=args.stall_timeout_sec,
        gpu_probe_fn=query_gpu,
        gpu_release_fn=wait_for_gpu_release,
        stall_status_path=STALL_STATUS_PATH,
        resume_command=resume_cmd_preview,
        on_line=_handle_line,
        progress_state=progress_state,
    )
    returncode = wd_res.returncode

    if wd_res.timed_out_stall:
        state["status"] = "stalled"
        mon.stop_event.set()
        mon.join(timeout=5)
        diag = wd_res.stall_diagnostics or {}
        raise RuntimeError(
            f"train_tvr_vcmr_v4.py stalled at ep={diag.get('last_epoch')} step={diag.get('last_step')} "
            f"after {diag.get('stall_elapsed_sec')}s; killed cleanly (gpu_clean={diag.get('gpu_exit_clean')}). "
            f"Diagnostics: {STALL_STATUS_PATH}"
        )

    if not early_stopped_at_ep2 and returncode != 0:
        state["status"] = "failed"
        mon.stop_event.set()
        mon.join(timeout=5)
        raise RuntimeError(f"train_tvr_vcmr_v4.py failed with exit code {returncode}")

    gpu_after_train = wait_for_gpu_release(timeout_sec=30.0)
    print(f"[H-TVR-6] GPU after train: {gpu_after_train.get('memory_used_mib')} MiB", flush=True)

    if early_stopped_at_ep2 or not CAND_PREDS_PATH.is_file():
        run_eval_only_k50(stall_timeout_sec=args.stall_timeout_sec)
        gpu_after_eval = wait_for_gpu_release(timeout_sec=30.0)
        print(f"[H-TVR-6] GPU after K=50 eval: {gpu_after_eval.get('memory_used_mib')} MiB", flush=True)

    state["status"] = "completed"
    mon.stop_event.set()
    mon.join(timeout=5)
    total_wall_sec = round(time.monotonic() - state["t_start"], 2)

    # Fixed P0-3 Evaluation & Paired Bootstrap (CPU)
    print("[H-TVR-6] Running fixed P0-3 evaluator + 10,000 paired bootstrap vs v4 ep10...", flush=True)
    base_doc = json.loads(BASE_PREDS_PATH.read_text(encoding="utf-8"))
    cand_doc = json.loads(CAND_PREDS_PATH.read_text(encoding="utf-8"))
    base_preds = load_tvr_predictions_by_desc_id(base_doc)
    cand_preds = load_tvr_predictions_by_desc_id(cand_doc)

    base_ev = evaluate_tvr_vcmr(dev_rows, base_preds, use_upstream_if_available=True)
    cand_ev = evaluate_tvr_vcmr(dev_rows, cand_preds, use_upstream_if_available=True)

    vids = base_ev["query_vid_names"]
    boot_cells: dict[str, Any] = {}
    for cell in VCMR_CELLS:
        boot_cells[cell] = paired_bootstrap_tvr_vcmr(
            cand_ev["per_query_hits"][cell],
            base_ev["per_query_hits"][cell],
            vids,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )

    qtypes = [str(r.get("type", "v")) for r in dev_rows]
    boot_subgroups: dict[str, dict[str, Any]] = {}
    for qt in ("v", "t", "vt"):
        idxs = [i for i, t in enumerate(qtypes) if t == qt]
        boot_subgroups[qt] = {}
        for cell in ("0.7-r1", "0.5-r1", "0.7-r100", "0.5-r100"):
            boot_subgroups[qt][cell] = paired_bootstrap_tvr_vcmr(
                [cand_ev["per_query_hits"][cell][i] for i in idxs],
                [base_ev["per_query_hits"][cell][i] for i in idxs],
                [vids[i] for i in idxs],
                n_resamples=BOOTSTRAP_RESAMPLES,
                seed=BOOTSTRAP_SEED,
            )

    base_meta = json.loads(BASE_METRICS_PATH.read_text(encoding="utf-8"))
    cand_meta = json.loads(CAND_METRICS_PATH.read_text(encoding="utf-8"))

    # Kill Gate (H-TVR-6, board #48)
    b07 = boot_cells["0.7-r1"]
    b05 = boot_cells["0.5-r1"]
    ci95_low_07_gt_0 = float(b07["ci95_low"]) > 0.0
    sub_deltas_07 = {
        qt: round(float(cand_ev["metrics_by_type"][f"{qt}-0.7-r1"]) - float(base_ev["metrics_by_type"][f"{qt}-0.7-r1"]), 4)
        for qt in ("v", "t", "vt")
    }
    no_subgroup_drop_gt_050 = all(d >= -0.50 for d in sub_deltas_07.values())
    r05_non_regressing = float(cand_ev["metrics"]["0.5-r1"]) >= float(base_ev["metrics"]["0.5-r1"])
    passed_keep = bool(ci95_low_07_gt_0 and no_subgroup_drop_gt_050 and r05_non_regressing)
    verdict = "KEEP" if passed_keep else ("EARLY_STOP_KILL" if early_stopped_at_ep2 else "KILL")

    gpu_final = wait_for_gpu_release(timeout_sec=30.0)
    gpu_exit_clean = bool(gpu_final.get("memory_used_mib", -1.0) == 0.0 and not gpu_final.get("active_compute_apps"))

    results = {
        "experiment": "H-TVR-6_vcmr_v4_continuation_ep10_to_16",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "early_stopped_at_ep2": early_stopped_at_ep2,
        "ep2_gate_metrics": ep2_gate_metrics,
        "train_returncode": returncode,
        "best_epoch": cand_meta.get("best_epoch"),
        "best_metric_k30_07_r1": cand_meta.get("best_metric"),
        "used_upstream_eval": {"base": base_ev["used_upstream"], "cand": cand_ev["used_upstream"]},
        "n_queries": len(dev_rows),
        "baseline_v4_ep10": {
            "vcmr_k50": base_ev["metrics"],
            "vcmr_by_type_k50": base_ev["metrics_by_type"],
            "svmr": base_meta.get("svmr", {}),
        },
        "candidate_h6": {
            "vcmr_k50": cand_ev["metrics"],
            "vcmr_by_type_k50": cand_ev["metrics_by_type"],
            "svmr": cand_meta.get("svmr", {}),
        },
        "paired_bootstrap_10000_vid_name_seed20261215": {
            "overall": boot_cells,
            "subgroups": boot_subgroups,
        },
        "kill_gate": {
            "ci95_low_07_r1_gt_0": ci95_low_07_gt_0,
            "sub_deltas_07_r1_pp": sub_deltas_07,
            "no_subgroup_drop_gt_050pp": no_subgroup_drop_gt_050,
            "r05_non_regressing": r05_non_regressing,
            "verdict": verdict,
        },
        "epoch_history": cand_meta.get("history", []),
        "epoch_wall_sec_observed": epoch_wall_sec,
        "telemetry": {
            "total_wall_sec": total_wall_sec,
            "peak_vram_reserved_mib": cand_meta.get("peak_vram_reserved_mib"),
            "peak_vram_smi_mib": mon.peak_vram_mib,
            "peak_temp_c": mon.peak_temp_c,
            "max_power_w": mon.max_power_w,
            "monitor_samples": mon.samples,
        },
        "gpu_initial": gpu_initial,
        "gpu_final": gpu_final,
        "gpu_exit_clean": gpu_exit_clean,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Markdown report
    lines = [
        "# Wave 3 `H-TVR-6`: Stage-2 v4 Warm-Start Continuation (`ep 10 → 16`)",
        "",
        f"- **Generated (UTC):** `{results['generated_at_utc']}`",
        f"- **Verdict:** **`{verdict}`** (`early_stopped_at_ep2={early_stopped_at_ep2}`, `best_epoch={results['best_epoch']}`)",
        f"- **Hardware:** `{gpu_final.get('name', 'RTX 3060 6GB')}` (`eco` FP16, `bs=12/long_bs=6/ga=3/n_neg=8`, `lr=7.5e-5`)",
        f"- **Telemetry:** wall `{total_wall_sec:.1f}s`, peak VRAM resv `{results['telemetry']['peak_vram_reserved_mib']} MiB` / smi `{mon.peak_vram_mib:.0f} MiB`, peak temp `{mon.peak_temp_c:.0f}°C`, max power `{mon.max_power_w:.1f}W`",
        f"- **GPU Exit Clean:** `{gpu_exit_clean}` (`{gpu_final.get('memory_used_mib')} / {gpu_final.get('memory_total_mib')} MiB`)",
        "",
        "## VCMR `K=50` on `tvr_dev` (`10,920q`, P0-3 Upstream Evaluator)",
        "",
        "| Metric | Baseline (`v4 ep10`) | Candidate (`H-TVR-6`) | Δ (pp) | CI95 | +Rescued / -Lost |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cell in VCMR_CELLS:
        bv = base_ev["metrics"][cell]
        cv = cand_ev["metrics"][cell]
        bc = boot_cells[cell]
        lines.append(
            f"| `{cell}` | {bv:.2f} | {cv:.2f} | {cv - bv:+.2f} | [{bc['ci95_low']:+.4f}, {bc['ci95_high']:+.4f}] | +{bc['rescued']}/-{bc['broken']} |"
        )
    lines.extend([
        "",
        "## Subgroups (`v / t / vt`, `K=50`)",
        "",
        "| Group | `0.7-r1` Base | Cand | Δ (pp) | CI95 | `0.5-r1` Base | Cand | Δ (pp) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for qt in ("v", "t", "vt"):
        b07q = base_ev["metrics_by_type"][f"{qt}-0.7-r1"]
        c07q = cand_ev["metrics_by_type"][f"{qt}-0.7-r1"]
        bs07 = boot_subgroups[qt]["0.7-r1"]
        b05q = base_ev["metrics_by_type"][f"{qt}-0.5-r1"]
        c05q = cand_ev["metrics_by_type"][f"{qt}-0.5-r1"]
        lines.append(
            f"| `{qt}` | {b07q:.2f} | {c07q:.2f} | {c07q - b07q:+.2f} | [{bs07['ci95_low']:+.4f}, {bs07['ci95_high']:+.4f}] | {b05q:.2f} | {c05q:.2f} | {c05q - b05q:+.2f} |"
        )
    b_svmr = base_meta.get("svmr", {}).get("SVMR", {})
    c_svmr = cand_meta.get("svmr", {}).get("SVMR", {})
    if b_svmr and c_svmr:
        lines.extend([
            "",
            "## SVMR (`10,920q`)",
            "",
            "| Metric | Base | Cand | Δ (pp) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for cell in VCMR_CELLS:
            bv, cv = b_svmr.get(cell, 0.0), c_svmr.get(cell, 0.0)
            lines.append(f"| `{cell}` | {bv:.2f} | {cv:.2f} | {cv - bv:+.2f} |")
    lines.extend([
        "",
        "## Epoch Curve",
        "",
        "| Ep | Loss | Train Sec | VRAM Resv (MiB) | SVMR 0.5/0.7-r1 | VCMR-K30 0.5/0.7-r1 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for h in cand_meta.get("history", []):
        sv = h.get("svmr", {})
        k30 = h.get("k30", {})
        sv_s = f"{sv['0.5-r1']:.2f}/{sv['0.7-r1']:.2f}" if sv else "—"
        k30_s = f"{k30['0.5-r1']:.2f}/{k30['0.7-r1']:.2f}" if k30 else "—"
        lines.append(f"| {h.get('epoch')} | {h.get('losses', {}).get('total', 0.0):.4f} | {h.get('train_sec', 0.0):.1f} | {h.get('vram_res_mib', 0.0):.0f} | {sv_s} | {k30_s} |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Receipt with SHA-256 provenance
    sha_paths = [
        Path(__file__),
        TRAIN_SCRIPT,
        TRAIN_JSONL,
        EVAL_JSONL,
        V2D_JSON,
        VR_TOP100_PATH,
        TRAIN_NEGS_PATH,
        INIT_WEIGHTS_CKPT,
        BASE_PREDS_PATH,
        BASE_METRICS_PATH,
        OUT_DIR / "best_vcmr_v4.pt",
        OUT_DIR / "latest_vcmr_v4.pt",
        CAND_METRICS_PATH,
        CAND_PREDS_PATH,
        RESULTS_PATH,
        REPORT_PATH,
        TRAIN_LOG_PATH,
    ]
    file_sha256: dict[str, str] = {}
    for p in sha_paths:
        if p.is_file():
            rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
            file_sha256[rel] = sha256_file(p)

    receipt = {
        "schema_version": "h_tvr_6_receipt_1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_info(),
        "contract": {
            "mode": str(contract.mode.value if hasattr(contract.mode, "value") else contract.mode),
            "train_split": str(getattr(contract, "train_split", "tvr_train_sub")),
            "train_sha256": file_sha256.get("work/external_benchmarks/tvr_dev/tvr_train_sub.jsonl"),
            "eval_split": str(getattr(contract, "eval_split", "tvr_dev")),
            "eval_sha256": file_sha256.get("work/external_benchmarks/tvr_dev/tvr_dev.jsonl"),
            "vr_top100_path": "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_ens_bm25_top100.json",
            "warm_start_from": "work/external_benchmarks/tvr_videntra/vcmr_stage2_v4_fixed/best_vcmr_v4.pt",
            "warm_start_sha256": file_sha256.get("work/external_benchmarks/tvr_videntra/vcmr_stage2_v4_fixed/best_vcmr_v4.pt"),
        },
        "command": cmd,
        "early_stopped_at_ep2": early_stopped_at_ep2,
        "verdict": verdict,
        "gpu_initial": gpu_initial,
        "gpu_final": gpu_final,
        "gpu_exit_clean": gpu_exit_clean,
        "file_sha256": file_sha256,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(
        f"[H-TVR-6 DONE] verdict={verdict} early_stop={early_stopped_at_ep2} "
        f"0.7-r1={cand_ev['metrics']['0.7-r1']:.2f}% (d={b07['delta_mean']:+.4f} CI95 [{b07['ci95_low']:+.4f},{b07['ci95_high']:+.4f}] +{b07['rescued']}/-{b07['broken']}) "
        f"0.5-r1={cand_ev['metrics']['0.5-r1']:.2f}% (d={b05['delta_mean']:+.4f}) "
        f"gpu_clean={gpu_exit_clean}",
        flush=True,
    )


if __name__ == "__main__":
    main()
