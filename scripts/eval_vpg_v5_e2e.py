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

from scripts.benchmark_local_unified import select_representative_moments_by_video
from scripts.run_corrected_relocalization_ablation import (
    _compare_vs_base,
    _load_calibrator,
    _score_and_decompose,
)
from scripts.run_phase9_ablations import _hardware_info, _load_tune200_workload
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.provenance import (
    aggregate_k_ge_4,
    can_resume_run,
    compute_run_fingerprint,
    hash_predictions,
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
    fp_info = compute_run_fingerprint(
        {
            "cfg_id": cfg_id,
            "grounder_dir": str(grounder_dir),
            "reloc_cfg": reloc_cfg,
            "online_only": online_only,
            "seed": SEED,
        },
        file_paths={
            "tune_manifest": ROOT / "splits/tune_manifest.json",
            "vpg_s42": grounder_dir / "vpg_transformer_s42.pt",
        },
    )
    if can_resume_run(out_dir, fp_info["fingerprint_sha256"]):
        print(f"[{cfg_id}] Resuming verified fingerprint at {out_dir}", flush=True)
        return json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fingerprint.json").write_text(json.dumps(fp_info, indent=2), encoding="utf-8")

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    proc = psutil.Process(os.getpid())
    peak_ram = proc.memory_info().rss / (2**20)
    preds: dict[str, Any] = {}
    telemetry: dict[str, Any] = {}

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

        for i, (qid, text) in enumerate(texts.items(), 1):
            t0 = perf_counter()
            resp = pipe.search_with_metadata(snapshot_id="phase6_v5", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000.0
            peak_ram = max(peak_ram, proc.memory_info().rss / (2**20))
            ranked = [str(m.video_id) for m in (resp["ranked_videos"] or resp["moments"])]
            reps, _ = select_representative_moments_by_video(resp["moments"])
            preds[qid] = {
                "ranked_video_ids": ranked,
                "top_k_results": [
                    {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                    for v in ranked
                ],
            }
            telemetry[qid] = {"ms": round(ms, 3)}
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
        "hardware": _hardware_info(),
        **fp_info["components"]["git"],
    }
    (out_dir / "preds.json").write_text(json.dumps({"preds": preds, "gallery": sorted(gallery), "telemetry": telemetry}, ensure_ascii=False), encoding="utf-8")
    ev = _score_and_decompose(preds, queries, gallery, telemetry, peak_mib, round(peak_ram, 2), receipt)
    (out_dir / "eval.json").write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
    return ev


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VPG v5 + Adaptive Grounding E2E on Tune 200q.")
    parser.add_argument("--v5-dir", type=Path, default=V5_DEFAULT_DIR)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    queries, texts = _load_tune200_workload()
    p2_cal = _load_calibrator(PHASE2_MODELS_DIR)

    # Best adaptive relocalization from Protocol A (G3_ot_multihyp)
    best_g_cfg = {
        "enabled": True,
        "top_n_videos": 5,
        "uncertainty_mode": "learned_lgbm_calibrated",
        "uncertainty_model_path": str(PHASE2_MODELS_DIR / "uncertainty_lgbm.txt"),
        "uncertainty_calibrator": p2_cal,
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
    }

    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    evals: dict[str, dict[str, Any]] = {}
    try:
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
                out_dir=OUT_ROOT / cid,
            )
    finally:
        encoder.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comps = _compare_vs_base(evals, "R0_e2e", queries)
    proto_a_data = json.loads(ADAPTIVE_PROTO_A_JSON.read_text(encoding="utf-8")) if ADAPTIVE_PROTO_A_JSON.is_file() else {}
    report = {
        "seed": SEED,
        "workload": "Tune 200q (869 events, gallery=220)",
        "v5_dir": str(args.v5_dir),
        "protocol_a_adaptive_summary": proto_a_data.get("comparisons_vs_G0", {}),
        "e2e_results": evals,
        "comparisons_vs_R0_e2e": comps,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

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
