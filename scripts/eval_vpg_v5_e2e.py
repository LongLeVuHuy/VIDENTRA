"""End-to-End Evaluation on Tune 200q for VPG v5 + Adaptive Grounding (Zero-Leakage).

Compares against frozen `R0_e2e`:
- `R0_e2e`: Frozen 3-backbone VPG-SOTA v4/rl baseline (`work/experiments/phase2_reablation_20261214/protocol_b_end_to_end/R0_e2e/eval.json` or re-run).
- `V5_e2e`: New `vpg_v5_strict_focal` (3-seed ensemble, C2F Top-5, dense128) alone.
- `V5_plus_G_e2e`: `vpg_v5_strict_focal` + Unbalanced Sinkhorn OT & adaptive uncertainty-mass selective relocalization (`debiased` LambdaRank).
- `V5_online_e2e`: `vpg_v5_strict_focal` on forced online SigLIP2 embeddings (`disable_mb_text_store_lookup=True`).

Writes receipts strictly to `work/experiments/phase6_vpg_v5_20261214/` and generates:
- `benchmark/adaptive_grounding_results.json`
- `benchmark/adaptive_grounding_results.md`
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import psutil
import torch

from videntra.benchmarks.tune_workloads import load_tune200_workload
from videntra.evaluation.moment_selection import select_representative_moments_by_video
from videntra.evaluation.relocalization_metrics import (
    compare_metrics_vs_base,
    score_and_decompose_predictions as _score_and_decompose,
)
from videntra.localization.selective_relocalization import (
    load_uncertainty_calibrator as _load_calibrator,
)
from videntra.runtime.telemetry import collect_hardware_info as _hardware_info

_TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
_TUNE_IDS = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")


def _load_tune200_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    return load_tune200_workload(_TUNE_MANIFEST, _TUNE_IDS, expected_count=200)


def _compare_vs_base(evals: dict[str, dict[str, Any]], base_id: str, queries: list[dict[str, Any]]) -> dict[str, Any]:
    return compare_metrics_vs_base(evals, base_id, queries, seed=20261213, n_resamples=10000)
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import paired_source_group_bootstrap_ci
from videntra.evaluation.provenance import (
    aggregate_k_ge_4,
    atomic_write_json,
    can_resume_run,
    compute_run_fingerprint,
    hash_predictions,
    mark_run_completed,
)
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
R0_DIR = ROOT / "vpg_sota_v4/rl"
V5_DEFAULT_DIR = Path("work/experiments/phase6_vpg_v5_20261214/vpg_v5_strict_focal")
PHASE2_MODELS_DIR = Path("work/experiments/phase2_models_20261214")
PHASE6_RANKER_PATH = Path("work/experiments/phase6_adaptive_grounding_20261214/models/candidate_ranker_lgbm.txt")
OUT_ROOT = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q")
ADAPTIVE_PROTO_A_JSON = Path("work/experiments/phase6_adaptive_grounding_20261214/adaptive_ablation_results.json")
REPORT_JSON = Path("benchmark/adaptive_grounding_results.json")
REPORT_MD = Path("benchmark/adaptive_grounding_results.md")
SEED = 20261213


def build_best_reloc_config(p2_cal: dict[str, Any]) -> dict[str, Any]:
    """Build Phase-6 adaptive Sinkhorn OT relocalization config with explicit OT feature vs proposal flags."""
    return {
        "enabled": True,
        "top_n_videos": 5,
        "uncertainty_mode": "learned_lgbm_calibrated",
        "uncertainty_model_path": str(PHASE2_MODELS_DIR / "uncertainty_lgbm.txt"),
        "uncertainty_calibrator": dict(p2_cal),
        "candidate_model_path": str(PHASE6_RANKER_PATH),
        "candidate_feature_schema": "debiased",
        "scorer_mode": "learned_lgbm",
        "mode": "vpg_multihyp",
        "budget_strategy": "uncertainty_mass",
        "uncertainty_mass_target": 2.0,
        "max_events_to_refine": 6,
        "uncertainty_thresh": 0.20,
        "delta_accept": 0.02,
        "anchor_weight": 0.05,
        "use_chain_dp": True,
        "use_ot_candidates": True,
        "use_ot_features": True,
    }


def _run_e2e_grounder(
    cfg_id: str,
    *,
    method_name: str,
    hypothesis: str,
    independent_var: str,
    grounder_dir: Path,
    reloc_cfg: dict[str, Any] | None,
    online_only: bool,
    queries: list[dict[str, Any]],
    texts: dict[str, str],
    encoder: OnlineMultiBackboneTextEncoder,
    out_dir: Path,
) -> dict[str, Any]:
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()
    fast_reranker_ckpt = ROOT / "fast_rerankers/lgbm_lambdarank.txt"
    expected_qids = [str(q["query_id"]) for q in queries]
    ckpt_files = {f"ckpt_{p.name}": p for p in sorted(grounder_dir.glob("*.pt"))}
    fp_files: dict[str, Path | str | None] = {
        "tune_manifest": ROOT / "splits/tune_manifest.json",
        "db_path": db_path,
        "faiss_path": faiss_path,
        "fast_reranker": fast_reranker_ckpt if fast_reranker_ckpt.is_file() else None,
        "uncertainty_model": (reloc_cfg or {}).get("uncertainty_model_path"),
        "candidate_model": (reloc_cfg or {}).get("candidate_model_path"),
        "uncertainty_summary": (PHASE2_MODELS_DIR / "training_summary.json") if reloc_cfg else None,
        **ckpt_files,
    }
    fp_info = compute_run_fingerprint(
        {
            "cfg_id": cfg_id,
            "grounder_dir": str(grounder_dir),
            "reloc_cfg": reloc_cfg,
            "online_only": online_only,
            "seed": SEED,
            "query_ids": expected_qids,
            "lean_vpg_cascade": True,
            "coarse_to_fine_top_k": 5,
            "fast_reranker_mode": "lgbm_lambdarank",
            "defer_768_encode_mode": "deferred",
        },
        file_paths=fp_files,
    )
    if can_resume_run(out_dir, fp_info["fingerprint_sha256"], expected_query_ids=expected_qids):
        print(f"[{cfg_id}] Resuming verified fingerprint at {out_dir}", flush=True)
        return json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    completed_marker = out_dir / "completed.json"
    if completed_marker.exists():
        completed_marker.unlink()
    atomic_write_json(out_dir / "fingerprint.json", fp_info)

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    proc = psutil.Process(os.getpid())
    peak_ram = proc.memory_info().rss / (2**20)
    preds: dict[str, Any] = {}
    telemetry: dict[str, Any] = {}

    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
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
        disable_mb_text_store_lookup=online_only,
        fast_reranker_mode="lgbm_lambdarank",
        selective_reloc_config=reloc_cfg,
    ) as pipe:
        gallery = set(pipe.video_durations)
        for text in list(texts.values())[:5]:
            pipe.search_with_metadata(snapshot_id="phase6_v5", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        ot_agg = {
            "ot_flag_true_calls": 0,
            "ot_generator_calls": 0,
            "ot_unique_proposals_added": 0,
            "ot_proposals_selected": 0,
            "queries_prediction_changed": 0,
            "queries_ot_changed": 0,
        }
        for i, (qid, text) in enumerate(texts.items(), 1):
            t0 = perf_counter()
            resp = pipe.search_with_metadata(snapshot_id="phase6_v5", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000.0
            peak_ram = max(peak_ram, proc.memory_info().rss / (2**20))
            ranked = [str(m.video_id) for m in (resp["ranked_videos"] or resp["moments"])]
            reps, _ = select_representative_moments_by_video(resp["moments"])
            reloc_q = dict(getattr(pipe, "_last_selective_reloc_stats", {}) or {})
            ot_agg["ot_flag_true_calls"] += int(reloc_q.get("ot_flag_true_calls", 0))
            ot_agg["ot_generator_calls"] += int(reloc_q.get("ot_generator_calls", 0))
            ot_agg["ot_unique_proposals_added"] += int(reloc_q.get("ot_unique_proposals_added", 0))
            ot_agg["ot_proposals_selected"] += int(reloc_q.get("ot_proposals_selected", 0))
            if int(reloc_q.get("videos_prediction_changed", 0)) > 0:
                ot_agg["queries_prediction_changed"] += 1
            if int(reloc_q.get("ot_videos_changed", 0)) > 0:
                ot_agg["queries_ot_changed"] += 1
            preds[qid] = {
                "ranked_video_ids": ranked,
                "top_k_results": [
                    {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                    for v in ranked
                ],
            }
            telemetry[qid] = {"ms": round(ms, 3), **({"selective_reloc": reloc_q} if reloc_q else {})}
            if i == 1 or i % 50 == 0:
                print(f"[{cfg_id}] {i}/200 ms={ms:.1f}", flush=True)

        peak_mib = {
            "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
            "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
        } if torch.cuda.is_available() else {"allocated": 0.0, "reserved": 0.0}

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    receipt = {
        "config_id": cfg_id,
        "method_name": method_name,
        "hypothesis": hypothesis,
        "independent_variable": independent_var,
        "seed": SEED,
        "fingerprint_sha256": fp_info["fingerprint_sha256"],
        "ot_telemetry": ot_agg,
        "hardware": _hardware_info(),
        **fp_info["components"]["git"],
    }
    atomic_write_json(out_dir / "preds.json", {"preds": preds, "gallery": sorted(gallery), "telemetry": telemetry}, indent=None)
    ev = _score_and_decompose(preds, queries, gallery, telemetry, peak_mib, round(peak_ram, 2), receipt)
    atomic_write_json(out_dir / "eval.json", ev)
    mark_run_completed(out_dir, fp_info["fingerprint_sha256"], n_queries=len(preds), preds_sha256=hash_predictions(preds))
    return ev


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VPG v5 + Adaptive Grounding E2E on Tune 200q.")
    parser.add_argument("--v5-dir", type=Path, default=V5_DEFAULT_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--ot-ablation", action="store_true", help="Compare VPG v5 with use_ot_candidates=False vs True.")
    args = parser.parse_args()

    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    is_custom_out = out_root.resolve() != OUT_ROOT.resolve()
    queries, texts = _load_tune200_workload()
    p2_cal = _load_calibrator(PHASE2_MODELS_DIR)

    # Best adaptive relocalization from Protocol A (G3_ot_multihyp)
    best_g_cfg = build_best_reloc_config(p2_cal)
    no_ot_cand_cfg = {**best_g_cfg, "use_ot_candidates": False, "use_ot_features": True}

    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    evals: dict[str, dict[str, Any]] = {}
    try:
        if args.ot_ablation:
            specs = [
                ("V5_e2e", "VPG v5 (Strict Disjoint Order + Boundary Focal + K>=4 Boost)", "VPG v5 baseline without selective reloc.", "vpg_v5_strict_focal", args.v5_dir, None, False),
                ("V5_no_ot_cand_e2e", "VPG v5 + Tái định vị (Tắt OT Proposals)", "Ablation isolating OT proposal removal.", "use_ot_candidates=False, use_ot_features=True", args.v5_dir, no_ot_cand_cfg, False),
                ("V5_plus_G_e2e", "VPG v5 + Tái định vị Đa giả thuyết Sinkhorn OT", "Combines VPG v5 neural decoder with adaptive uncertainty-mass OT relocalization.", "use_ot_candidates=True, use_ot_features=True", args.v5_dir, best_g_cfg, False),
            ]
        else:
            specs = [
                ("R0_e2e", "VPG 3-Backbone Chuẩn (Baseline Đông Cứng)", "Frozen vpg_sota_v4/rl baseline.", "None", R0_DIR, None, False),
                ("V5_e2e", "VPG v5 (Strict Disjoint Order + Boundary Focal + K>=4 Boost)", "End-to-end training with strict disjoint non-overlap + boundary focal KL + K>=4 emphasis on train_clean+ext.", "vpg_v5_strict_focal weights on train_clean+train_clean_ext", args.v5_dir, None, False),
                ("V5_plus_G_e2e", "VPG v5 + Tái định vị Đa giả thuyết Sinkhorn OT", "Combines VPG v5 neural decoder with adaptive uncertainty-mass OT relocalization.", "vpg_v5_strict_focal + G3_ot_multihyp", args.v5_dir, best_g_cfg, False),
                ("V5_online_e2e", "VPG v5 Mã hóa Trực tuyến (Online SigLIP2 CPU)", "Verifies VPG v5 under forced online text encoding.", "disable_mb_text_store_lookup=True", args.v5_dir, None, True),
            ]
        for cid, mname, hyp, ivar, gdir, rcfg, onl in specs:
            evals[cid] = _run_e2e_grounder(
                cid,
                method_name=mname,
                hypothesis=hyp,
                independent_var=ivar,
                grounder_dir=gdir,
                reloc_cfg=rcfg,
                online_only=onl,
                queries=queries,
                texts=texts,
                encoder=encoder,
                out_dir=out_root / cid,
            )
    finally:
        encoder.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_id = "V5_e2e" if args.ot_ablation else "R0_e2e"
    comps = _compare_vs_base(evals, base_id, queries)
    ot_pair_comp: dict[str, Any] = {}
    if "V5_no_ot_cand_e2e" in evals and "V5_plus_G_e2e" in evals:
        ev_off = evals["V5_no_ot_cand_e2e"]
        ev_on = evals["V5_plus_G_e2e"]
        groups = [str(q["source_group_id"]) for q in queries]
        ot_pair_comp = {
            "fc_ci95_ot_on_vs_off": paired_source_group_bootstrap_ci(ev_on["per_chain_hits"], ev_off["per_chain_hits"], groups, n_resamples=10000, seed=SEED),
            "strict_ci95_ot_on_vs_off": paired_source_group_bootstrap_ci(ev_on["per_strict_hits"], ev_off["per_strict_hits"], groups, n_resamples=10000, seed=SEED),
            "video_ci95_ot_on_vs_off": paired_source_group_bootstrap_ci(ev_on["per_video_hits"], ev_off["per_video_hits"], groups, n_resamples=10000, seed=SEED),
            "prediction_sha_match": ev_on["prediction_sha256"] == ev_off["prediction_sha256"],
            "ot_on_telemetry": ev_on["receipt"].get("ot_telemetry"),
            "ot_off_telemetry": ev_off["receipt"].get("ot_telemetry"),
        }

    proto_a_data = json.loads(ADAPTIVE_PROTO_A_JSON.read_text(encoding="utf-8")) if ADAPTIVE_PROTO_A_JSON.is_file() else {}
    report = {
        "seed": SEED,
        "workload": "Tune 200q (869 events, gallery=220)",
        "v5_dir": str(args.v5_dir),
        "protocol_a_adaptive_summary": proto_a_data.get("comparisons_vs_G0", {}),
        "e2e_results": evals,
        f"comparisons_vs_{base_id}": comps,
        **({"ot_on_vs_off_comparison": ot_pair_comp} if ot_pair_comp else {}),
    }
    report_json = (out_root / "e2e_ot_results.json") if is_custom_out else REPORT_JSON
    atomic_write_json(report_json, report)
    if is_custom_out:
        print(f"[eval_vpg_v5_e2e] Saved {report_json}", flush=True)
        return

    md = [
        "# Kết quả Nghiên cứu & Tối ưu Định vị Thời gian Thích nghi (Phase 6)\n",
        f"- **Seed:** `{SEED}` · **Bootstrap:** `10,000` lần theo `source_group_id` · **Workload:** `Tune 200q` (`869` sự kiện, `220` video)",
        f"- **VPG v5 Checkpoint:** `{args.v5_dir}` (huấn luyện hoàn toàn trên `train_clean + train_clean_ext`, 0 overlap với Tune/Valid-Confirm/Test).\n",
        "## Kết quả End-to-End trên Tune 200q\n",
        "| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | E2E mIoU | K=3 | K>=4 | K>=6 | ΔFC@1 vs Chuẩn (CI95) | Cứu / Phá | P50 (ms) | VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for cid, ev in evals.items():
        m = ev["metrics"]
        bylen = m["by_exact_chain_length"]
        k3 = bylen.get("3", {}).get("full_chain_hit_at_1", 0.0) * 100.0
        k4 = aggregate_k_ge_4(bylen)["full_chain_hit_at_1"] * 100.0
        k6 = bylen.get(">=6", {}).get("full_chain_hit_at_1", 0.0) * 100.0
        if cid == "R0_e2e":
            dstr, rh = "Baseline", "—"
        else:
            c = comps[cid]
            ci = c["ci95_full_chain"]
            dstr = f"{c['delta_fc1']*100:+.2f}pp [{ci['ci95_low']*100:+.2f}, {ci['ci95_high']*100:+.2f}]"
            rh = f"+{c['rescued_queries']} / -{c['harmed_queries']}"
        md.append(
            f"| {ev['receipt']['method_name']} | {m['video_hit_at_1']*100:.2f}% | "
            f"{m['full_chain_hit_at_1']*100:.2f}% | {m['full_chain_hit_at_1_strict_order']*100:.2f}% | "
            f"{m['per_event_tiou_05_rate']*100:.2f}% | {m['e2e_mean_tiou']*100:.2f}% | "
            f"{k3:.1f}% | {k4:.1f}% | {k6:.1f}% | {dstr} | {rh} | "
            f"{ev['latency_ms']['p50']:.1f} | {ev['peak_vram_mib']['allocated']:.1f} |"
        )
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[eval_vpg_v5_e2e] Saved {REPORT_JSON} & {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
