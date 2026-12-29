"""Phase 8: Fine-grained Pipeline Latency, Memory & VRAM Stage Profiler.

Follows benchmark-profiling protocol: separates cold-start vs warm steady-state
inference under identical Tune sample workload, recording per-stage median/IQR/P50/P95/P99
latency, CUDA synchronized peak VRAM, and RSS peak RAM.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from time import perf_counter
from typing import Any

import numpy as np
import psutil
import torch

from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
MANIFEST = ROOT / "splits/tune_manifest.json"
IDS_FILE = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")
SEED = 20261213


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    q25, q50, q75, p95, p99 = np.percentile(arr, [25, 50, 75, 95, 99])
    return {
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "median": round(float(q50), 2),
        "iqr": round(float(q75 - q25), 2),
        "p95": round(float(p95), 2),
        "p99": round(float(p99), 2),
    }


def profile_mode(
    queries: list[str],
    *,
    online_only: bool,
    selective_reloc_config: dict[str, Any] | None = None,
    warmup_n: int = 5,
    measure_n: int = 30,
) -> dict[str, Any]:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (2**20)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t_init0 = perf_counter()
    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    pipe = UnifiedMultimodalSearchPipeline(
        db_path=resolve_env_db_path(),
        faiss_path=resolve_env_faiss_path(),
        device="cuda",
        text_encoder_device="cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_grid_m=128,
        grounder_v2_dir=ROOT / "vpg_sota_v4/rl",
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
        selective_reloc_config=selective_reloc_config,
    )
    t_init_ms = (perf_counter() - t_init0) * 1000.0

    # Cold start: first query right after init
    t_c0 = perf_counter()
    cold_resp = pipe.search_with_metadata(
        snapshot_id="prof_cold", query=queries[0], mode="accurate", ranking_mode="diverse_video", top_k=20
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cold_wall_ms = (perf_counter() - t_c0) * 1000.0

    for q in queries[1 : 1 + warmup_n]:
        pipe.search_with_metadata(
            snapshot_id="prof_warm", query=q, mode="accurate", ranking_mode="diverse_video", top_k=20
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    stage_keys = (
        "t_parse_ms",
        "t_encode_ms",
        "t_clause_encode_ms",
        "t_faiss_ms",
        "t_vpg_ms",
        "t_vpg_48f_ms",
        "t_c2f_128f_ms",
        "t_selective_reloc_ms",
        "t_fast_rerank_ms",
        "t_non_neural_ms",
        "t_total_ms",
    )
    stage_samples: dict[str, list[float]] = {k: [] for k in stage_keys}
    wall_samples: list[float] = []
    peak_ram_mib = rss_start

    eval_qs = queries[1 + warmup_n : 1 + warmup_n + measure_n]
    for q in eval_qs:
        t0 = perf_counter()
        resp = pipe.search_with_metadata(
            snapshot_id="prof_meas", query=q, mode="accurate", ranking_mode="diverse_video", top_k=20
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (perf_counter() - t0) * 1000.0
        wall_samples.append(wall_ms)
        peak_ram_mib = max(peak_ram_mib, proc.memory_info().rss / (2**20))
        tim = resp["timings"]
        for k in stage_keys:
            stage_samples[k].append(float(tim.get(k, 0.0)))

    peak_vram = (
        {
            "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
            "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
        }
        if torch.cuda.is_available()
        else {"allocated": 0.0, "reserved": 0.0}
    )
    pipe.close()
    encoder.unload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "online_only": online_only,
        "warmup_n": warmup_n,
        "measure_n": len(eval_qs),
        "init_ms": round(t_init_ms, 2),
        "cold_query_wall_ms": round(cold_wall_ms, 2),
        "cold_query_timings": {k: round(float(cold_resp["timings"].get(k, 0.0)), 2) for k in stage_keys},
        "warm_wall_ms": _stats(wall_samples),
        "throughput_qps": round(len(eval_qs) / max(1e-6, sum(wall_samples) / 1000.0), 3),
        "warm_stage_breakdown_ms": {k: _stats(v) for k, v in stage_samples.items()},
        "peak_vram_mib": peak_vram,
        "peak_ram_rss_mib": round(peak_ram_mib, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile VIDENTRA pipeline stages.")
    parser.add_argument("--out", default="benchmark/performance_profile_20261213.json")
    parser.add_argument("--measure-n", type=int, default=30)
    args = parser.parse_args()

    ids = set(json.loads(IDS_FILE.read_text(encoding="utf8"))["preds"])
    records = json.loads(MANIFEST.read_text(encoding="utf8"))["activitynet"]["records"]
    queries = [r["query_text"] for r in records if r["task_kind"] == "captions" and r["query_id"] in ids]
    res = {
        "seed": SEED,
        "gallery": 220,
        "auto_embedding": profile_mode(queries, online_only=False, measure_n=args.measure_n),
        "forced_online_siglip2": profile_mode(queries, online_only=True, measure_n=args.measure_n),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Saved stage profile to {args.out}", flush=True)


if __name__ == "__main__":
    main()
