"""Phase 10 Same-Commit A/B Profile: Deferred 768d Encode vs Always-Encode vs Conditional Fallback.

Measures exact behavior differences across 3 configurations on Tune 200q:
- `always`: Eagerly encode 768d+864d query vector -> enables `aug_index` recovery & 768d repr scores
- `deferred`: Skip 768d encoding when lean 3-BB cascade runs (current default)
- `conditional_fallback`: Defer by default, lazily encode 768d only on narrow-margin / small 3-BB shortlists
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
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
    score_and_decompose_predictions as _score_and_decompose,
)
from videntra.runtime.telemetry import collect_hardware_info as _hardware_info

_TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
_TUNE_IDS = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")


def _load_tune200_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    return load_tune200_workload(_TUNE_MANIFEST, _TUNE_IDS, expected_count=200)
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.provenance import aggregate_k_ge_4, compute_run_fingerprint
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
GROUNDER_DIR = ROOT / "vpg_sota_v4/rl"
OUT_DIR = Path("work/experiments/phase10_deferred768_20261214")
SEED = 20261213


def _run_mode(mode_name: str, queries: list[dict[str, Any]], texts: dict[str, str], encoder: OnlineMultiBackboneTextEncoder) -> tuple[dict[str, Any], dict[str, Any]]:
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    proc = psutil.Process(os.getpid())
    peak_ram = proc.memory_info().rss / (2**20)
    preds: dict[str, Any] = {}
    tel: dict[str, Any] = {}
    eager_768_cnt = 0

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
        grounder_v2_dir=GROUNDER_DIR,
        span2d_mode="off",
        multibackbone_features_dir=ROOT / "features/tune",
        multibackbone_dense128_dir=ROOT / "features/tune_dense128",
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=5,
        grounder_vpg_alpha=0.25,
        grounder_vpg_rerank_weight=0.35,
        online_mb_text_encoder=encoder,
        fast_reranker_mode="lgbm_lambdarank",
        defer_768_encode_mode=mode_name,
    ) as pipe:
        gallery = set(pipe.video_durations)
        for text in list(texts.values())[:5]:
            pipe.search_with_metadata(snapshot_id="phase10", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        for qid, text in texts.items():
            t0 = perf_counter()
            resp = pipe.search_with_metadata(snapshot_id="phase10", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000.0
            peak_ram = max(peak_ram, proc.memory_info().rss / (2**20))
            if pipe._last_primary_q_768 is not None:
                eager_768_cnt += 1
            ranked = [str(m.video_id) for m in (resp["ranked_videos"] or resp["moments"])]
            reps, _ = select_representative_moments_by_video(resp["moments"])
            preds[qid] = {
                "ranked_video_ids": ranked,
                "top_k_results": [
                    {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                    for v in ranked
                ],
            }
            tel[qid] = {"ms": round(ms, 3)}

        peak_mib = {
            "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
            "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
        } if torch.cuda.is_available() else {"allocated": 0.0, "reserved": 0.0}

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp = compute_run_fingerprint({"mode": mode_name, "seed": SEED}, file_paths={"tune_manifest": ROOT / "splits/tune_manifest.json"})
    ev = _score_and_decompose(preds, queries, gallery, tel, peak_mib, round(peak_ram, 2), {"mode": mode_name, "encoded_768_queries": eager_768_cnt, "fingerprint": fp["fingerprint_sha256"], "hardware": _hardware_info()})
    return ev, preds


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    queries, texts = _load_tune200_workload()
    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    evals: dict[str, Any] = {}
    preds_map: dict[str, Any] = {}
    try:
        for mode in ("always", "deferred", "conditional_fallback"):
            ev, pr = _run_mode(mode, queries, texts, encoder)
            evals[mode] = ev
            preds_map[mode] = pr
    finally:
        encoder.unload()

    base_p = preds_map["always"]
    comps: dict[str, Any] = {}
    for mode in ("deferred", "conditional_fallback"):
        mp = preds_map[mode]
        jaccards = []
        top1_changed = 0
        top20_order_or_set_changed = 0
        for qid in texts:
            v0 = base_p[qid]["ranked_video_ids"][:20]
            v1 = mp[qid]["ranked_video_ids"][:20]
            if v0[:1] != v1[:1]:
                top1_changed += 1
            if v0 != v1:
                top20_order_or_set_changed += 1
            s0, s1 = set(v0), set(v1)
            jaccards.append(len(s0 & s1) / max(1, len(s0 | s1)))
        m = evals[mode]["metrics"]
        m0 = evals["always"]["metrics"]
        comps[mode] = {
            "mean_top20_jaccard_vs_always": round(float(np.mean(jaccards)), 4),
            "top1_rank_changed_queries": top1_changed,
            "top20_order_or_set_changed_queries": top20_order_or_set_changed,
            "delta_vh1": round(m["video_hit_at_1"] - m0["video_hit_at_1"], 6),
            "delta_r20": round(m["video_recall_at_20"] - m0["video_recall_at_20"], 6),
            "delta_fc1": round(m["full_chain_hit_at_1"] - m0["full_chain_hit_at_1"], 6),
            "delta_p50_ms": round(evals[mode]["latency_ms"]["p50"] - evals["always"]["latency_ms"]["p50"], 2),
        }

    out = {"results": evals, "comparisons_vs_always": comps}
    (OUT_DIR / "deferred_768d_ab.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[phase10] Saved {OUT_DIR / 'deferred_768d_ab.json'} | comps={comps}", flush=True)


if __name__ == "__main__":
    main()
