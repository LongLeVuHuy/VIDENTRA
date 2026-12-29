"""Controlled Phase 9 & 10 Ablations (A0-A9) on Frozen Tune 200q Lean VPG Cascade.

Zero leakage: uses ONLY the frozen 200-query Tune audit subset, clean train_clean
grounder / calibrator / LightGBM models, and paired source-group bootstrap (10,000 resamples).
Never touches Valid-Confirm, Test, fresh_test, or work/experiments/audit_20261213/.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter
from typing import Any

import numpy as np
import psutil
import torch

from videntra.evaluation.moment_selection import select_representative_moments_by_video
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import (
    compute_tiou,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.evaluation.provenance import (
    _safe_sha256_file as _sha256,
    can_resume_run,
    compute_run_fingerprint,
    evaluate_promotion_guardrails,
    hash_predictions,
)
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
MANIFEST = ROOT / "splits/tune_manifest.json"
IDS_FILE = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")
MODELS_DIR = Path("work/experiments/phase4_models_20261213")
A7_GROUNDER_DIR = Path("work/experiments/phase4_train_20261213/vpg_v4_center_short")
OUT_ROOT = Path("work/experiments/phase9_ablations_20261213")
REPORT_JSON = Path("benchmark/ablation_report_20261213.json")
REPORT_MD = Path("benchmark/ablation_report_20261213.md")
SEED = 20261213


def _git_provenance() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return {"git_commit": commit, "git_dirty": dirty}


def _hardware_info() -> dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_total_mib = (
        round(torch.cuda.get_device_properties(0).total_memory / (2**20), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu": platform.processor(),
        "ram_total_gib": round(psutil.virtual_memory().total / (2**30), 2),
        "gpu": gpu_name,
        "vram_total_mib": vram_total_mib,
    }


def _load_tune200_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    ids = set(json.loads(IDS_FILE.read_text(encoding="utf8"))["preds"])
    records = json.loads(MANIFEST.read_text(encoding="utf8"))["activitynet"]["records"]
    queries = [q for q in records if q["task_kind"] == "captions" and q["query_id"] in ids]
    assert len(queries) == 200 and {q["query_id"] for q in queries} == ids
    texts = {q["query_id"]: q["query_text"] for q in queries}
    return queries, texts


def _default_calibrator() -> dict[str, float]:
    summary = MODELS_DIR / "training_summary.json"
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf8"))
        unc = data.get("uncertainty") or {}
        if "platt_a" in unc and "platt_b" in unc:
            return {"platt_a": float(unc["platt_a"]), "platt_b": float(unc["platt_b"])}
        return dict(data.get("platt_calibrator", {"platt_a": 1.0, "platt_b": 0.0}))
    return {"platt_a": 1.0, "platt_b": 0.0}


def build_ablation_specs() -> dict[str, dict[str, Any]]:
    u_model = str(MODELS_DIR / "uncertainty_lgbm.txt")
    c_model = str(MODELS_DIR / "candidate_tiou_lgbm.txt")
    u_cal = _default_calibrator()

    base_reloc = {
        "enabled": True,
        "top_n_videos": 5,
        "uncertainty_model_path": u_model,
        "uncertainty_calibrator": u_cal,
        "candidate_model_path": c_model,
        "anchor_weight": 0.20,
    }
    return {
        "A0": {
            "method_name": "Chuỗi VPG 3-Backbone Chuẩn (Baseline Đông Cứng)",
            "hypothesis": "Frozen baseline reproduction on current verified codebase (zero-drift check).",
            "independent_variable": "None (frozen baseline configuration)",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": None,
        },
        "A1": {
            "method_name": "Hiệu chỉnh độ dài đơn thuần trên 3-Backbone VPG",
            "hypothesis": "Duration-only scaling around fixed centers has strict geometric ceiling (<=41.5%).",
            "independent_variable": "selective_reloc mode='duration_only', use_chain_dp=False",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": {
                **base_reloc,
                "mode": "duration_only",
                "uncertainty_mode": "rule_based",
                "scorer_mode": "training_free",
                "max_events_to_refine": 4,
                "uncertainty_thresh": 0.0,
                "delta_accept": 0.03,
                "use_chain_dp": False,
            },
        },
        "A2": {
            "method_name": "Tái định vị tâm sự kiện (Center Re-localization)",
            "hypothesis": "Center re-localization using multi-peak visual curves rescues center-displaced events.",
            "independent_variable": "selective_reloc mode='center_reloc', use_chain_dp=False",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": {
                **base_reloc,
                "mode": "center_reloc",
                "uncertainty_mode": "rule_based",
                "scorer_mode": "training_free",
                "max_events_to_refine": 2,
                "uncertainty_thresh": 0.30,
                "delta_accept": 0.04,
                "use_chain_dp": False,
            },
        },
        "A3": {
            "method_name": "Tinh chỉnh biên bất đối xứng (Asymmetric Boundary Refinement)",
            "hypothesis": "Asymmetric derivative/change-point boundary expansion tightens over-long spans.",
            "independent_variable": "selective_reloc mode='asymmetric_boundary', use_chain_dp=False",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": {
                **base_reloc,
                "mode": "asymmetric_boundary",
                "uncertainty_mode": "rule_based",
                "scorer_mode": "training_free",
                "max_events_to_refine": 2,
                "uncertainty_thresh": 0.30,
                "delta_accept": 0.04,
                "use_chain_dp": False,
            },
        },
        "A4": {
            "method_name": "Chọn lọc sự kiện theo độ bất định đã hiệu chuẩn",
            "hypothesis": "Calibrated LightGBM uncertainty selector outperforms rule-based selection under fixed budget (top-2).",
            "independent_variable": "uncertainty_mode='learned_lgbm_calibrated' with training_free scorer",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": {
                **base_reloc,
                "mode": "full_selective",
                "uncertainty_mode": "learned_lgbm_calibrated",
                "scorer_mode": "training_free",
                "max_events_to_refine": 2,
                "uncertainty_thresh": 0.35,
                "delta_accept": 0.04,
                "use_chain_dp": False,
            },
        },
        "A5": {
            "method_name": "Tái định vị chọn lọc với bộ chấm điểm tIoU (LightGBM)",
            "hypothesis": "Learned LightGBM candidate tIoU predictor suppresses false-positive span switches.",
            "independent_variable": "scorer_mode='learned_lgbm' + calibrated uncertainty selector",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": {
                **base_reloc,
                "mode": "full_selective",
                "uncertainty_mode": "learned_lgbm_calibrated",
                "scorer_mode": "learned_lgbm",
                "max_events_to_refine": 2,
                "uncertainty_thresh": 0.35,
                "delta_accept": 0.05,
                "use_chain_dp": False,
            },
        },
        "A6": {
            "method_name": "Giải mã chuỗi đa ứng viên DP (Multi-Candidate Chain DP)",
            "hypothesis": "Joint relation-preserving candidate DP optimizes chain-level order and overlap consistency.",
            "independent_variable": "use_chain_dp=True over top-K candidates per selected event",
            "online_only": False,
            "grounder_dir": str(ROOT / "vpg_sota_v4/rl"),
            "selective_reloc_config": {
                **base_reloc,
                "mode": "full_selective",
                "uncertainty_mode": "learned_lgbm_calibrated",
                "scorer_mode": "learned_lgbm",
                "max_events_to_refine": 2,
                "uncertainty_thresh": 0.35,
                "delta_accept": 0.05,
                "use_chain_dp": True,
            },
        },
        "A7": {
            "method_name": "VPG 3-Backbone huấn luyện bù tâm và sự kiện ngắn (train_clean)",
            "hypothesis": "Adding center regression + short-event boundary IoU loss improves long/short-event localization.",
            "independent_variable": "grounder_v2_dir=vpg_v4_center_short (no selective reloc)",
            "online_only": False,
            "grounder_dir": str(A7_GROUNDER_DIR),
            "selective_reloc_config": None,
        },
    }


def _score_predictions(raw_path: Path, queries: list[dict[str, Any]]) -> dict[str, Any]:
    raw = json.loads(raw_path.read_text(encoding="utf8"))
    preds = raw["preds"]
    telemetry = raw["telemetry"]
    gallery = set(raw["gallery"])
    scores = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids=gallery)
    per_query_hits = list(scores["per_query_hits"])
    per_video_hits = [
        int(preds[q["query_id"]]["top_k_results"][0]["video_id"] == q["video_id"])
        for q in queries
    ]
    strict_hits = list(scores["per_query_strict_hits"])
    assert sum(strict_hits) == int(scores["full_chain_hit_at_1_strict_order_count"]), (
        f"Strict hit sum mismatch: {sum(strict_hits)} != {scores['full_chain_hit_at_1_strict_order_count']}"
    )

    ms_list = [float(telemetry[q["query_id"]]["ms"]) for q in queries]
    p50, p95, p99 = np.percentile(ms_list, [50, 95, 99]).round(2).tolist()
    non_neural_list = [float(telemetry[q["query_id"]].get("t_non_neural_ms", 0.0)) for q in queries]
    vpg_list = [float(telemetry[q["query_id"]].get("t_vpg_ms", 0.0)) for q in queries]
    reloc_list = [float(telemetry[q["query_id"]].get("t_selective_reloc_ms", 0.0)) for q in queries]

    return {
        "metrics": {
            "video_hit_at_1": float(scores["retrieval"]["r_at_1"]),
            "video_hit_at_5": float(scores["retrieval"]["r_at_5"]),
            "full_chain_hit_at_1": float(scores["full_chain_hit_at_1"]),
            "full_chain_hit_at_1_monotonic": float(scores["full_chain_hit_at_1_monotonic"]),
            "full_chain_hit_at_1_strict_order": float(scores["full_chain_hit_at_1_strict_order"]),
            "full_chain_hit_at_5": float(scores["full_chain_hit_at_5"]),
            "given_video_full_chain_hit_at_1": float(scores["given_video_full_chain_hit_at_1"]),
            "per_event_tiou_05_rate": float(scores["per_event_tiou_05_rate"]),
            "e2e_per_event_recall": float(scores["e2e_per_event_recall"]),
            "e2e_mean_tiou": float(scores["e2e_mean_tiou"]),
            "by_exact_chain_length": scores["by_exact_chain_length"],
            "temporal_relations": scores["temporal_relations"],
        },
        "latency_ms": {
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "mean_non_neural_ms": round(float(np.mean(non_neural_list)), 2),
            "mean_vpg_ms": round(float(np.mean(vpg_list)), 2),
            "mean_selective_reloc_ms": round(float(np.mean(reloc_list)), 2),
        },
        "peak_vram_mib": raw["peak_mib"],
        "peak_ram_rss_mib": raw["peak_ram_rss_mib"],
        "reloc_totals": raw.get("reloc_totals", {}),
        "per_video_hits": per_video_hits,
        "per_chain_hits": per_query_hits,
        "per_strict_hits": strict_hits,
        "prediction_sha256": hash_predictions(preds),
        "receipt": raw["receipt"],
    }


def _run_single_config(
    cfg_id: str,
    spec: dict[str, Any],
    queries: list[dict[str, Any]],
    texts: dict[str, str],
    encoder: OnlineMultiBackboneTextEncoder,
    *,
    force: bool = False,
) -> dict[str, Any]:
    cfg_dir = OUT_ROOT / cfg_id
    raw_path = cfg_dir / "preds.json"
    eval_path = cfg_dir / "eval.json"
    reloc_cfg = spec.get("selective_reloc_config") or {}
    fp_info = compute_run_fingerprint(
        {
            "config_id": cfg_id,
            "seed": SEED,
            "online_only": bool(spec.get("online_only", False)),
            "grounder_dir": str(spec["grounder_dir"]),
            "selective_reloc_config": reloc_cfg,
            "query_ids": [q["query_id"] for q in queries],
        },
        {
            "manifest": MANIFEST,
            "ids_file": IDS_FILE,
            "uncertainty_model": reloc_cfg.get("uncertainty_model_path"),
            "candidate_model": reloc_cfg.get("candidate_model_path"),
            **{f"ckpt_{p.name}": p for p in sorted(Path(spec["grounder_dir"]).glob("*.pt"))},
        },
    )
    if can_resume_run(cfg_dir, fp_info["fingerprint_sha256"]) and not force:
        print(f"[phase9] Resuming verified fingerprint {cfg_id} at {eval_path}", flush=True)
        return json.loads(eval_path.read_text(encoding="utf-8"))
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "fingerprint.json").write_text(json.dumps(fp_info, indent=2), encoding="utf-8")

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    online = bool(spec.get("online_only", False))
    grounder_dir = Path(spec["grounder_dir"])
    reloc_cfg = spec.get("selective_reloc_config")

    proc = psutil.Process(os.getpid())
    peak_ram_mib = proc.memory_info().rss / (2**20)

    result: dict[str, Any] = {
        "config_id": cfg_id,
        "seed": SEED,
        "online_only": online,
        "preds": {},
        "telemetry": {},
    }
    reloc_totals = Counter()

    with UnifiedMultimodalSearchPipeline(
        db_path=resolve_env_db_path(),
        faiss_path=resolve_env_faiss_path(),
        device="cuda",
        text_encoder_device="cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_grid_m=128,
        grounder_v2_dir=grounder_dir,
        span2d_mode="off",
        multibackbone_features_dir=ROOT / "features/tune",
        multibackbone_dense128_dir=ROOT / "features/tune_dense128",
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=5,
        grounder_vpg_alpha=0.25,
        grounder_vpg_rerank_weight=0.35,
        online_mb_text_encoder=encoder,
        disable_mb_text_store_lookup=online,
        fast_reranker_mode="lgbm_lambdarank",
        selective_reloc_config=reloc_cfg,
    ) as pipe:
        result["gallery"] = sorted(pipe.video_durations)
        for text in list(texts.values())[:5]:
            pipe.search_with_metadata(
                snapshot_id="phase9", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        for i, (qid, text) in enumerate(texts.items(), 1):
            t0 = perf_counter()
            response = pipe.search_with_metadata(
                snapshot_id="phase9", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000.0
            peak_ram_mib = max(peak_ram_mib, proc.memory_info().rss / (2**20))

            diag = response["diagnostics"]
            tim = response["timings"]
            reloc_st = getattr(pipe, "_last_selective_reloc_stats", {}) or {}
            reloc_totals["videos_processed"] += int(reloc_st.get("videos_processed", 0))
            reloc_totals["videos_relocated"] += int(reloc_st.get("videos_relocated", 0))
            reloc_totals["events_relocated"] += int(reloc_st.get("events_relocated", 0))

            ranked = [str(m.video_id) for m in (response["ranked_videos"] or response["moments"])]
            reps, _ = select_representative_moments_by_video(response["moments"])
            result["preds"][qid] = {
                "ranked_video_ids": ranked,
                "top_k_results": [
                    {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                    for v in ranked
                ],
            }
            result["telemetry"][qid] = {
                "ms": round(ms, 3),
                "t_vpg_ms": round(float(tim.get("t_vpg_ms", 0.0)), 3),
                "t_selective_reloc_ms": round(float(tim.get("t_selective_reloc_ms", 0.0)), 3),
                "t_non_neural_ms": round(float(tim.get("t_non_neural_ms", 0.0)), 3),
                "k": len(diag.get("event_clauses", [])),
                "source": diag.get("embedding_source"),
            }
            if i == 1 or i % 50 == 0:
                print(f"[{cfg_id}] {i}/200 ms={ms:.1f} k={result['telemetry'][qid]['k']}", flush=True)

        if torch.cuda.is_available():
            result["peak_mib"] = {
                "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
                "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
            }
        else:
            result["peak_mib"] = {"allocated": 0.0, "reserved": 0.0}

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ckpt_hashes = {p.name: _sha256(p) for p in sorted(grounder_dir.glob("*.pt"))}
    result["peak_ram_rss_mib"] = round(peak_ram_mib, 2)
    result["reloc_totals"] = dict(reloc_totals)
    result["receipt"] = {
        "config_id": cfg_id,
        "method_name": spec["method_name"],
        "hypothesis": spec["hypothesis"],
        "independent_variable": spec["independent_variable"],
        "seed": SEED,
        "n_queries": len(queries),
        "gallery_size": 220,
        "manifest_path": MANIFEST.as_posix(),
        "manifest_sha256": _sha256(MANIFEST),
        "grounder_dir": grounder_dir.as_posix(),
        "grounder_ckpt_sha256": ckpt_hashes,
        "selective_reloc_config": reloc_cfg,
        "online_only": online,
        "hardware": _hardware_info(),
        **_git_provenance(),
    }
    raw_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    scored = _score_predictions(raw_path, queries)
    eval_path.write_text(json.dumps(scored, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        f"[{cfg_id}] DONE FC@1={scored['metrics']['full_chain_hit_at_1']*100:.2f}% "
        f"VH@1={scored['metrics']['video_hit_at_1']*100:.2f}% "
        f"PE@0.5={scored['metrics']['per_event_tiou_05_rate']*100:.2f}% "
        f"P50={scored['latency_ms']['p50']:.1f}ms",
        flush=True,
    )
    return scored


def _compare_vs_baseline(
    evals: dict[str, dict[str, Any]],
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    groups = [q["source_group_id"] for q in queries]
    base = evals["A0"]
    base_v = base["per_video_hits"]
    base_c = base["per_chain_hits"]
    base_s = base["per_strict_hits"]
    seen_pred_hashes: dict[str, str] = {base.get("prediction_sha256", ""): "A0"}

    comparisons: dict[str, Any] = {}
    for cfg_id, sc in evals.items():
        if cfg_id == "A0":
            continue
        ci_chain = paired_source_group_bootstrap_ci(
            sc["per_chain_hits"], base_c, groups, n_resamples=10000, seed=SEED
        )
        ci_strict = paired_source_group_bootstrap_ci(
            sc["per_strict_hits"], base_s, groups, n_resamples=10000, seed=SEED
        )
        ci_video = paired_source_group_bootstrap_ci(
            sc["per_video_hits"], base_v, groups, n_resamples=10000, seed=SEED
        )
        rescued = sum(1 for b, c in zip(base_c, sc["per_chain_hits"]) if b == 0 and c == 1)
        harmed = sum(1 for b, c in zip(base_c, sc["per_chain_hits"]) if b == 1 and c == 0)

        m = sc["metrics"]
        m0 = base["metrics"]
        promo_checks = evaluate_promotion_guardrails(
            n_total=len(queries),
            cand_video_hits=sum(sc["per_video_hits"]),
            base_video_hits=sum(base_v),
            cand_chain_hits=sum(sc["per_chain_hits"]),
            base_chain_hits=sum(base_c),
            cand_by_exact_len=m["by_exact_chain_length"],
            base_by_exact_len=m0["by_exact_chain_length"],
            peak_vram_allocated_mib=float(sc["peak_vram_mib"]["allocated"]),
            ci95_full_chain_low=float(ci_chain.get("ci95_low", 0.0)),
        )
        pred_hash = str(sc.get("prediction_sha256") or "")
        dup_of = seen_pred_hashes.get(pred_hash) if pred_hash else None
        if pred_hash and pred_hash not in seen_pred_hashes:
            seen_pred_hashes[pred_hash] = cfg_id
        comparisons[cfg_id] = {
            "delta_full_chain_hit_at_1": round(m["full_chain_hit_at_1"] - m0["full_chain_hit_at_1"], 6),
            "delta_strict_full_chain_hit_at_1": round(
                m["full_chain_hit_at_1_strict_order"] - m0["full_chain_hit_at_1_strict_order"], 6
            ),
            "delta_video_hit_at_1": round(m["video_hit_at_1"] - m0["video_hit_at_1"], 6),
            "ci95_full_chain": ci_chain,
            "ci95_strict_full_chain": ci_strict,
            "ci95_video": ci_video,
            "rescued_queries": rescued,
            "harmed_queries": harmed,
            "net_rescued": rescued - harmed,
            "duplicate_predictions_of": dup_of,
            "promotion_checks": promo_checks,
            "statistically_significant_gain": promo_checks["ci95_excludes_zero"],
        }
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 9/10 controlled ablations on Tune 200q.")
    parser.add_argument("--configs", default="A0,A1,A2,A3,A4,A5,A6,A7,A8,A9")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    queries, texts = _load_tune200_workload()
    specs = build_ablation_specs()
    requested = [c.strip() for c in args.configs.split(",") if c.strip()]

    evals: dict[str, dict[str, Any]] = {}
    for cid in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
        ep = OUT_ROOT / cid / "eval.json"
        if ep.exists():
            evals[cid] = json.loads(ep.read_text(encoding="utf8"))

    if not args.report_only:
        encoder = OnlineMultiBackboneTextEncoder(device="cpu")
        try:
            for cid in requested:
                if cid in specs:
                    evals[cid] = _run_single_config(cid, specs[cid], queries, texts, encoder, force=args.force)
                elif cid == "A8":
                    # Best validated combination from A0..A7 (computed automatically without PE)
                    best_grounder = str(A7_GROUNDER_DIR) if (
                        "A7" in evals and evals["A7"]["metrics"]["full_chain_hit_at_1"] >= evals["A0"]["metrics"]["full_chain_hit_at_1"]
                    ) else str(ROOT / "vpg_sota_v4/rl")
                    # Pick best reloc config among A1..A6 (prefer positive delta over A0, fallback A5/A6 if close)
                    reloc_candidates = [k for k in ("A1", "A2", "A3", "A4", "A5", "A6") if k in evals]
                    best_reloc_id = max(
                        reloc_candidates,
                        key=lambda k: (
                            evals[k]["metrics"]["full_chain_hit_at_1"],
                            evals[k]["metrics"]["per_event_tiou_05_rate"],
                        ),
                    ) if reloc_candidates else "A5"
                    a8_spec = {
                        "method_name": (
                            "Tổ hợp tốt nhất (Grounder bù tâm-ngắn + Tái định vị chọn lọc + DP)"
                            if best_grounder == str(A7_GROUNDER_DIR)
                            else f"Tổ hợp tốt nhất ({specs[best_reloc_id]['method_name']})"
                        ),
                        "hypothesis": f"Combined best grounder ({Path(best_grounder).name}) with best selective refinement ({best_reloc_id}).",
                        "independent_variable": f"grounder={Path(best_grounder).name} + reloc={best_reloc_id}",
                        "online_only": False,
                        "grounder_dir": best_grounder,
                        "selective_reloc_config": specs[best_reloc_id]["selective_reloc_config"],
                    }
                    specs["A8"] = a8_spec
                    evals["A8"] = _run_single_config("A8", a8_spec, queries, texts, encoder, force=args.force)
                elif cid == "A9":
                    ref_id = "A8" if "A8" in specs else "A6"
                    ref_eval = evals.get(ref_id) or evals.get("A7") or evals["A0"]
                    use_a8 = ref_eval["metrics"]["full_chain_hit_at_1"] >= evals["A0"]["metrics"]["full_chain_hit_at_1"]
                    chosen_spec = specs.get("A8", specs["A0"]) if use_a8 else specs["A0"]
                    a9_spec = {
                        "method_name": "Kiểm chứng mã hóa trực tuyến (Forced Online SigLIP2 + Tổ hợp tối ưu)",
                        "hypothesis": "Evaluates online open-vocabulary SigLIP2 encoding gap against Tune cached store.",
                        "independent_variable": f"disable_mb_text_store_lookup=True using {chosen_spec['method_name']}",
                        "online_only": True,
                        "grounder_dir": chosen_spec["grounder_dir"],
                        "selective_reloc_config": chosen_spec["selective_reloc_config"],
                    }
                    specs["A9"] = a9_spec
                    evals["A9"] = _run_single_config("A9", a9_spec, queries, texts, encoder, force=args.force)
        finally:
            encoder.unload()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if "A0" in evals:
        comps = _compare_vs_baseline(evals, queries)
        report = {
            "seed": SEED,
            "workload": "Tune 200q (frozen audit set, gallery=220)",
            "results": {
                k: {
                    "receipt": v["receipt"],
                    "metrics": v["metrics"],
                    "latency_ms": v["latency_ms"],
                    "peak_vram_mib": v["peak_vram_mib"],
                    "peak_ram_rss_mib": v["peak_ram_rss_mib"],
                    "reloc_totals": v["reloc_totals"],
                }
                for k, v in evals.items()
            },
            "comparisons_vs_baseline": comps,
        }
        REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")

        lines = [
            "# Báo cáo Thực nghiệm Kiểm soát (Phase 9 Ablations — Tune 200q)\n",
            f"- Seed: `{SEED}` | Bootstrap resamples: `10,000` (theo `source_group_id`)",
            "- Nguồn truy vấn: Tập `Tune` 200 queries, gallery 220 videos.\n",
            "| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | K>=6 Hit@1 | ΔFC@1 vs Baseline (CI95) | P50 (ms) | VRAM (MiB) |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for k, v in evals.items():
            m = v["metrics"]
            k6 = m["by_exact_chain_length"].get(">=6", {}).get("full_chain_hit_at_1", 0.0) * 100.0
            if k == "A0":
                delta_str = "Baseline"
            else:
                c = comps.get(k, {})
                ci = c.get("ci95_full_chain", {})
                delta_pp = c.get("delta_full_chain_hit_at_1", 0.0) * 100.0
                delta_str = f"{delta_pp:+.2f}pp [{ci.get('ci95_low', 0)*100:+.2f}, {ci.get('ci95_high', 0)*100:+.2f}]"
            lines.append(
                f"| {v['receipt']['method_name']} | {m['video_hit_at_1']*100:.2f}% | "
                f"{m['full_chain_hit_at_1']*100:.2f}% | {m['full_chain_hit_at_1_strict_order']*100:.2f}% | "
                f"{m['per_event_tiou_05_rate']*100:.2f}% | {k6:.2f}% | {delta_str} | "
                f"{v['latency_ms']['p50']:.1f} | {v['peak_vram_mib']['allocated']:.1f} |"
            )
        REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf8")
        print(f"Saved {REPORT_JSON} and {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
