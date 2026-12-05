"""Local End-to-End Retrieval, Query Chunking, Grounder v2 & VLM Reranker Benchmark on RTX 3060 6GB."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.evaluation.evaluator import compute_binary_ndcg_at_k, compute_bootstrap_ci
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain
from videntra.query.llm import AdaptiveQueryDecomposer, LocalSmallLLMBackend
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def select_representative_moments_by_video(moments: Sequence[Any]) -> tuple[dict[str, Any], int]:
    """Select one primary representative moment per `video_id` without secondary overwrites.

    When Soft-NMS appends secondary `+multi_window` entries (often with `event_spans=()`),
    a naive `{str(m.video_id): m for m in moments}` dict comprehension overwrites the
    primary moment and drops its `event_spans`. This selector always retains the primary
    moment (preferring non-`+multi_window`, non-empty `event_spans`, highest `ranking_score`)
    and returns `(moments_by_vid, naive_overwritten_count)`.
    """
    best_by_vid: dict[str, Any] = {}
    best_key_by_vid: dict[str, tuple[int, int, float, int]] = {}
    seen_vids: set[str] = set()
    naive_overwritten = 0
    for idx, m in enumerate(moments):
        vid = str(getattr(m, "video_id", ""))
        if not vid:
            continue
        is_primary = 1 if "+multi_window" not in str(getattr(m, "match_status", "")) else 0
        has_spans = 1 if bool(getattr(m, "event_spans", ())) else 0
        score = float(getattr(m, "ranking_score", 0.0))
        key = (is_primary, has_spans, score, -idx)
        if vid in seen_vids:
            prev_best = best_by_vid[vid]
            if bool(getattr(prev_best, "event_spans", ())) and (is_primary, has_spans, score) < best_key_by_vid[vid][:3]:
                naive_overwritten += 1
        seen_vids.add(vid)
        if vid not in best_key_by_vid or key > best_key_by_vid[vid]:
            best_by_vid[vid] = m
            best_key_by_vid[vid] = key
    return best_by_vid, naive_overwritten


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _ram_rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def _latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"count": 0, "mean_ms": 0.0, "std_ms": 0.0, "median_ms": 0.0, "iqr_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "median_ms": round(float(q50), 2),
        "iqr_ms": round(float(q75 - q25), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def _video_retrieval_metrics(ranks: list[int | None], n_boot: int = 1000) -> dict[str, Any]:
    n = len(ranks)
    if n == 0:
        return {"total_queries": 0}
    h1 = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
    h5 = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]
    h10 = [1.0 if (r is not None and r <= 10) else 0.0 for r in ranks]
    r20 = [1.0 if (r is not None and r <= 20) else 0.0 for r in ranks]
    mrr = [1.0 / float(r) if (r is not None and r <= 20) else 0.0 for r in ranks]
    ndcg10 = [
        compute_binary_ndcg_at_k(
            [f"v{i}" for i in range(1, 11)],
            {f"v{r}"} if (r is not None and r <= 10) else set(),
            10,
        )
        for r in ranks
    ]
    found_ranks = [float(r) for r in ranks if r is not None]
    medr = float(np.median(found_ranks)) if found_ranks else float("inf")
    h1_mean, h1_lo, h1_hi = compute_bootstrap_ci(h1, n_resamples=n_boot, seed=42)
    mrr_mean, mrr_lo, mrr_hi = compute_bootstrap_ci(mrr, n_resamples=n_boot, seed=42)
    return {
        "total_queries": n,
        "hit_at_1": round(h1_mean, 4),
        "hit_at_1_ci95": [round(h1_lo, 4), round(h1_hi, 4)],
        "hit_at_5": round(float(np.mean(h5)), 4),
        "hit_at_10": round(float(np.mean(h10)), 4),
        "recall_at_20": round(float(np.mean(r20)), 4),
        "mrr_at_20": round(mrr_mean, 4),
        "mrr_at_20_ci95": [round(mrr_lo, 4), round(mrr_hi, 4)],
        "ndcg_at_10": round(float(np.mean(ndcg10)), 4),
        "medr": round(medr, 2) if np.isfinite(medr) else None,
    }


def _load_tune_queries(split_manifest: Path, indexed_vids: set[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    doc = json.loads(split_manifest.read_text(encoding="utf-8"))
    an_captions: list[dict[str, Any]] = []
    for r in doc.get("activitynet", {}).get("records", []):
        if r.get("task_kind") == "captions" and (indexed_vids is None or str(r.get("video_id")) in indexed_vids):
            an_captions.append(r)

    yc2_seen: set[str] = set()
    yc2_queries: list[dict[str, Any]] = []
    for r in doc.get("youcook2", {}).get("records", []):
        vid = str(r.get("video_id"))
        if (indexed_vids is None or vid in indexed_vids) and vid not in yc2_seen and r.get("positive_text"):
            yc2_seen.add(vid)
            yc2_queries.append({
                "query_id": r["query_id"],
                "video_id": vid,
                "query_text": r["positive_text"],
                "source_group_id": r.get("source_group_id", vid),
            })
    return an_captions, yc2_queries


def _run_llm_query_chunking_phase(
    queries: list[dict[str, Any]],
    cache_path: Path,
    prompt_version: str = "event-chunk-aligned-v2",
    batch_size: int = 4,
) -> tuple[str, dict[str, Any]]:
    """Sequential Phase A: Batched chunking via Qwen2.5-1.5B-Instruct FP16 on CUDA, save JSONL, then unload."""
    print(f"[Phase A] Running Qwen2.5-1.5B-Instruct batched chunking ({len(queries)} queries, bs={batch_size}, prompt={prompt_version})...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    llm = LocalSmallLLMBackend(
        deadline_ms=15000,
        max_new_tokens=220,
        prompt_version=prompt_version,
    )
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=llm,
        cache_path=cache_path,
        enable_disk_cache=True,
        prompt_version=prompt_version,
    )
    rev = str(decomposer.model_revision)
    t0 = time.perf_counter()
    clause_counts: list[int] = []
    modes: dict[str, int] = {"llm_compact": 0, "fallback": 0, "other": 0}
    live_latencies_ms: list[float] = []
    gt_exact = 0
    gt_total = 0

    chunk_step = max(20, int(batch_size) * 10)
    for start_i in range(0, len(queries), chunk_step):
        sub_qs = queries[start_i : start_i + chunk_step]
        plans = decomposer.decompose_batch(
            [str(q["query_text"]) for q in sub_qs],
            mode="force_llm",
            batch_size=int(batch_size),
        )
        for q, plan in zip(sub_qs, plans):
            clause_counts.append(len(plan.visual_clauses))
            if plan.routing_mode == "llm_compact":
                modes["llm_compact"] += 1
            elif plan.routing_mode == "fallback":
                modes["fallback"] += 1
            else:
                modes["other"] += 1
            if not plan.cache_hit and plan.routing_mode == "llm_compact":
                live_latencies_ms.append(float(plan.decomposer_latency_ms))
            if "events" in q and q["events"]:
                gt_total += 1
                if len(plan.visual_clauses) == len(q["events"]):
                    gt_exact += 1
        done_n = min(len(queries), start_i + chunk_step)
        print(
            f"  [Phase A {done_n}/{len(queries)}] llm_compact={modes['llm_compact']} fallback={modes['fallback']} "
            f"mean_clauses={np.mean(clause_counts):.2f} gt_exact={gt_exact}/{gt_total}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    stats = decomposer.get_stats()
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else None
    peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else None
    decomposer.unload()
    llm.close()
    _free_cuda()

    report = {
        "model_revision": rev,
        "prompt_version": prompt_version,
        "batch_size": int(batch_size),
        "cache_path": str(cache_path),
        "total_queries": len(queries),
        "elapsed_sec": elapsed,
        "routing_modes": modes,
        "mean_clauses_per_query": round(float(np.mean(clause_counts)), 2) if clause_counts else 0.0,
        "clause_count_exact_match": {"exact": gt_exact, "total": gt_total, "rate": round(gt_exact / max(1, gt_total), 4)},
        "stats": stats,
        "live_latency": _latency_summary(live_latencies_ms),
        "resources": {
            "peak_ram_rss_mb": _ram_rss_mb(),
            "peak_vram_allocated_mb": peak_alloc,
            "peak_vram_reserved_mb": peak_res,
        },
    }
    return rev, report


def _evaluate_subset(
    pipe: UnifiedMultimodalSearchPipeline,
    queries: list[dict[str, Any]],
    *,
    indexed_vids: set[str],
    run_given_video: bool = False,
    warmup: int = 5,
    mode: str = "accurate",
    capture_vlm_inputs: int = 0,
) -> dict[str, Any]:
    for q in queries[: min(warmup, len(queries))]:
        pipe.search_with_metadata(
            snapshot_id="bench_warmup",
            query=q["query_text"],
            top_k=20,
            mode=mode,
            ranking_mode="diverse_video",
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    final_ranks: list[int | None] = []
    vis_ranks: list[int | None] = []
    pre_rerank_ranks: list[int | None] = []
    latencies_ms: list[float] = []
    non_neural_ms: list[float] = []
    preds_by_qid: dict[str, Any] = {}
    gv_preds_by_qid: dict[str, Any] = {}
    token_lengths: list[int] = []
    trunc_ranks: list[int | None] = []
    nontrunc_ranks: list[int | None] = []
    lex_hits = {"ocr": 0, "asr": 0, "any_lex": 0}
    plan_modes: dict[str, int] = {}
    captured_for_vlm: list[dict[str, Any]] = []
    naive_multi_window_overwritten_queries = 0
    slice_ref_preds: dict[str, Any] = {}

    pipe._ensure_text_encoder()

    for idx_q, q in enumerate(queries):
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        q_txt = str(q["query_text"])

        tok_len = len(pipe.tokenizer.encode(q_txt, truncation=False)) if pipe.tokenizer is not None else 0
        if pipe.tokenizer is not None:
            token_lengths.append(tok_len)

        _sync_cuda()
        t0 = time.perf_counter()
        res = pipe.search_with_metadata(
            snapshot_id="local_bench",
            query=q_txt,
            top_k=20,
            mode=mode,
            ranking_mode="diverse_video",
        )
        _sync_cuda()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        non_neural_ms.append(float(res["timings"].get("t_non_neural_ms", 0.0)))

        moments = res["moments"]
        ranked_vids = [str(m.video_id) for m in res["ranked_videos"]] or [str(m.video_id) for m in moments]
        rank_final = (ranked_vids.index(gt_vid) + 1) if gt_vid in ranked_vids else None
        final_ranks.append(rank_final)
        if tok_len > 64:
            trunc_ranks.append(rank_final)
        else:
            nontrunc_ranks.append(rank_final)

        diag = res["diagnostics"]
        pm = str(diag.get("query_plan_mode") or "unknown")
        plan_modes[pm] = plan_modes.get(pm, 0) + 1
        vis_ids = list(dict.fromkeys(str(v) for v in (diag.get("visual_candidate_ids") or [])))
        pre_ids = list(dict.fromkeys(str(v) for v in (diag.get("pre_rerank_video_ids") or [])))
        vis_ranks.append((vis_ids.index(gt_vid) + 1) if gt_vid in vis_ids else None)
        pre_rerank_ranks.append((pre_ids.index(gt_vid) + 1) if gt_vid in pre_ids else None)

        if gt_vid in set(diag.get("ocr_vids") or ()):
            lex_hits["ocr"] += 1
        if gt_vid in set(diag.get("asr_vids") or ()):
            lex_hits["asr"] += 1
        if gt_vid in set(diag.get("ocr_vids") or ()) or gt_vid in set(diag.get("asr_vids") or ()):
            lex_hits["any_lex"] += 1

        rep_by_vid, n_naive_overwritten = select_representative_moments_by_video(moments)
        if n_naive_overwritten > 0:
            naive_multi_window_overwritten_queries += 1

        preds_by_qid[qid] = {
            "top_k_results": [
                {
                    "video_id": str(v),
                    "event_spans": [dict(sp) for sp in rep_by_vid[str(v)].event_spans]
                    if str(v) in rep_by_vid
                    else [],
                }
                for v in ranked_vids[:20]
            ],
            "ranked_video_ids": ranked_vids[:20],
        }
        if idx_q < int(capture_vlm_inputs):
            slice_ref_preds[qid] = preds_by_qid[qid]
            ordered_scores = [
                (str(v), float(rep_by_vid[str(v)].ranking_score) if str(v) in rep_by_vid else 0.0)
                for v in ranked_vids[:20]
            ]
            focus_by_vid = {
                vid: [(float(sp["start_sec"]), float(sp["end_sec"])) for sp in m.event_spans]
                for vid, m in rep_by_vid.items()
                if m.event_spans
            }
            captured_for_vlm.append({
                "query": q,
                "ordered_vid_scores": ordered_scores,
                "focus_by_vid": focus_by_vid,
                "spans_by_vid": {vid: [dict(sp) for sp in m.event_spans] for vid, m in rep_by_vid.items()},
                "search_latency_ms": float(dt_ms),
                "naive_overwritten_count": int(n_naive_overwritten),
                "top1_moment_id": str(getattr(rep_by_vid[ranked_vids[0]], "moment_id", ""))
                if ranked_vids and ranked_vids[0] in rep_by_vid
                else "",
            })

        if run_given_video:
            top_gt = rep_by_vid.get(gt_vid)
            if top_gt is None:
                gv_res = pipe.search_with_metadata(
                    snapshot_id="local_bench_gv",
                    query=q_txt,
                    top_k=1,
                    mode=mode,
                    ranking_mode="diverse_video",
                    filters={"video_ids": [gt_vid]},
                )
                gv_rep, _ = select_representative_moments_by_video(gv_res["moments"])
                top_gt = gv_rep.get(gt_vid)
            if top_gt is not None:
                gv_preds_by_qid[qid] = {
                    "top_k_results": [
                        {"video_id": str(top_gt.video_id), "event_spans": [dict(sp) for sp in top_gt.event_spans]}
                    ],
                    "ranked_video_ids": [gt_vid],
                }
        if (idx_q + 1) % 25 == 0 or (idx_q + 1) == len(queries):
            h1_so_far = sum(1 for r in final_ranks if r == 1) / max(1, len(final_ranks))
            print(f"  [eval {idx_q+1}/{len(queries)}] Hit@1={h1_so_far*100:.2f}% | avg_lat={np.mean(latencies_ms):.1f}ms", flush=True)

    peak_vram_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else None
    peak_vram_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else None

    out: dict[str, Any] = {
        "video_retrieval": _video_retrieval_metrics(final_ranks),
        "stage1_visual_retrieval": _video_retrieval_metrics(vis_ranks),
        "pre_rerank_retrieval": _video_retrieval_metrics(pre_rerank_ranks),
        "stage1_recall_at_50": round(float(np.mean([1.0 if (r is not None and r <= 50) else 0.0 for r in vis_ranks])), 4) if vis_ranks else 0.0,
        "token_length_stats": {
            "mean_tokens": round(float(np.mean(token_lengths)), 2) if token_lengths else 0.0,
            "max_tokens": int(max(token_lengths)) if token_lengths else 0,
            "gt_64_tokens_count": len(trunc_ranks),
            "gt_64_tokens_rate": round(len(trunc_ranks) / max(1, len(token_lengths)), 4),
            "hit_at_1_le_64": round(float(np.mean([1.0 if r == 1 else 0.0 for r in nontrunc_ranks])), 4) if nontrunc_ranks else None,
            "hit_at_1_gt_64": round(float(np.mean([1.0 if r == 1 else 0.0 for r in trunc_ranks])), 4) if trunc_ranks else None,
        },
        "query_plan_modes": plan_modes,
        "lexical_gt_recall": {k: round(v / max(1, len(queries)), 4) for k, v in lex_hits.items()},
        "latency": _latency_summary(latencies_ms),
        "non_neural_latency": _latency_summary(non_neural_ms),
        "naive_multi_window_overwritten_queries": int(naive_multi_window_overwritten_queries),
        "resources": {
            "peak_ram_rss_mb": _ram_rss_mb(),
            "peak_vram_allocated_mb": peak_vram_alloc,
            "peak_vram_reserved_mb": peak_vram_res,
        },
    }

    if queries and "events" in queries[0]:
        chain_res = evaluate_activitynet_full_chain(
            queries,
            preds_by_qid,
            indexed_video_ids=indexed_vids,
            given_video_predictions_by_qid=gv_preds_by_qid if run_given_video else None,
            tiou_threshold=0.5,
        )
        chain_res.pop("per_query_hits", None)
        out["full_chain_localization"] = chain_res

    if captured_for_vlm:
        out["_captured_for_vlm"] = captured_for_vlm
        out["_slice_ref_preds"] = slice_ref_preds
    out["_raw_preds_by_qid"] = preds_by_qid
    if run_given_video:
        out["_raw_gv_preds_by_qid"] = gv_preds_by_qid

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark upgraded UnifiedMultimodalSearchPipeline locally on RTX 3060")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--llm-cache-path", type=Path, default=Path("data/cache/query_plans/qwen25_1_5b_tune_aligned_v2.jsonl"))
    parser.add_argument("--llm-prompt-version", type=str, default="event-chunk-aligned-v2")
    parser.add_argument("--llm-batch-size", type=int, default=4)
    parser.add_argument("--chunk-all-tune", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vlm-cache-path", type=Path, default=Path("data/cache/vlm_3b_nf4_tune_cache.jsonl"))
    parser.add_argument("--run-vlm-slice", type=int, default=30)
    parser.add_argument("--skip-llm-chunking", action="store_true", default=False)
    parser.add_argument("--rules-only-eval", action="store_true", default=False)
    parser.add_argument("--export-preds", type=Path, default=None)
    parser.add_argument("--export-vlm-preds", type=Path, default=None)
    parser.add_argument("--grounder-dir", type=Path, default=None)
    parser.add_argument("--grounder-grid-m", type=int, default=128)
    parser.add_argument("--grounder-direct-high-res", action="store_true", default=False)
    parser.add_argument("--grounder-pts-uniform-sampling", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--grounder-k-scale-overlap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grounder-max-ov-ratio", type=float, default=None)
    parser.add_argument("--grounder-w-net-iou", type=float, default=None)
    parser.add_argument("--grounder-w-net-logp", type=float, default=None)
    parser.add_argument("--grounder-w-lgb-iou", type=float, default=None)
    parser.add_argument("--grounder-w-lgb-logp", type=float, default=None)
    parser.add_argument("--grounder-w-ov", type=float, default=None)
    parser.add_argument("--grounder-w-edge", type=float, default=None)
    parser.add_argument("--grounder-w-gap", type=float, default=None)
    parser.add_argument("--multibackbone-features-dir", type=Path, default=None)
    parser.add_argument("--multibackbone-dense128-dir", type=Path, default=None)
    parser.add_argument("--lean-vpg-cascade", action="store_true", default=False)
    parser.add_argument("--coarse-to-fine-top-k", type=int, default=0)
    parser.add_argument("--c2f-multiscale-fusion", action="store_true", default=False)
    parser.add_argument("--c2f-fusion-temp", type=float, default=4.0)
    parser.add_argument("--c2f-base-fine-weight", type=float, default=0.5)
    parser.add_argument("--c2f-k4-fine-bonus", type=float, default=0.0)
    parser.add_argument("--span2d-mode", type=str, default="off", choices=("off", "gated", "dp"))
    parser.add_argument("--span2d-gain-thresh", type=float, default=0.10)
    parser.add_argument("--span2d-blend", type=float, default=1.0)
    parser.add_argument("--vlm-refine-weakest", action="store_true", default=False)
    parser.add_argument("--grounder-calibrate-overlength", action="store_true", default=False)
    parser.add_argument("--grounder-vpg-rerank-weight", type=float, default=0.0)
    parser.add_argument("--grounder-vpg-alpha", type=float, default=0.25)
    parser.add_argument("--grounder-dp-rerank-weight", type=float, default=0.08)
    parser.add_argument("--grounder-stage6-fallback-top-k", type=int, default=5)
    parser.add_argument("--vlm-margin-gate", type=float, default=None)
    parser.add_argument("--vlm-top-k", type=int, default=None)
    parser.add_argument("--vlm-batch-size", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=Path("benchmark/local_unified_benchmark_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("benchmark/local_unified_benchmark_results.md"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    # Collect DB paths, durations & pre-extracted keyframes once so Phase C runs VLM 3B NF4 strictly SOLO on RTX 3060
    vid_paths_all: dict[str, Path] = {}
    vid_durations_all: dict[str, float] = {}
    keyframes_all: dict[str, list[dict[str, Any]]] = {}
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        device="cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=False,
    ) as probe_pipe:
        indexed_vids = set(probe_pipe.video_durations.keys())
        vid_durations_all = {str(k): float(v) for k, v in probe_pipe.video_durations.items()}
        if probe_pipe.db_conn is not None:
            for r_vid, r_fp in probe_pipe.db_conn.execute("SELECT video_id, file_path FROM Videos;").fetchall():
                if r_fp:
                    vid_paths_all[str(r_vid)] = Path(str(r_fp))
        for vid_s, kfs in probe_pipe.video_keyframes.items():
            k_entries = []
            for kf in kfs:
                fid = int(kf["faiss_id"])
                kp = probe_pipe.keyframe_map.get(fid, {}).get("keyframe_path") or ""
                if kp:
                    k_entries.append({
                        "pts_time": kf.get("pts_time"),
                        "source_frame_index": kf.get("source_frame_index"),
                        "keyframe_path": kp,
                    })
            if k_entries:
                keyframes_all[str(vid_s)] = k_entries
    an_queries, yc2_queries = _load_tune_queries(args.split_manifest, indexed_vids)
    all_an_tune, all_yc2_tune = _load_tune_queries(args.split_manifest, None)
    print(
        f"Indexed videos: {len(indexed_vids)} | Eval AN: {len(an_queries)} | Eval YC2: {len(yc2_queries)} | "
        f"Full Tune queries available: {len(all_an_tune) + len(all_yc2_tune)}",
        flush=True,
    )

    # Phase A: Qwen2.5-1.5B-Instruct FP16 batched query chunking -> frozen JSONL plan cache -> unload
    if not args.skip_llm_chunking:
        phase_a_queries = (all_an_tune + all_yc2_tune) if args.chunk_all_tune else (an_queries + yc2_queries)
        llm_rev, phase_a_report = _run_llm_query_chunking_phase(
            phase_a_queries,
            args.llm_cache_path,
            prompt_version=args.llm_prompt_version,
            batch_size=args.llm_batch_size,
        )
    else:
        llm_rev = LocalSmallLLMBackend(enabled=False).model_revision
        phase_a_report = {"skipped": True, "cache_path": str(args.llm_cache_path), "model_revision": llm_rev}

    dp_overrides: dict[str, Any] = {}
    for key, val in (
        ("w_net_iou", args.grounder_w_net_iou),
        ("w_net_logp", args.grounder_w_net_logp),
        ("w_lgb_iou", args.grounder_w_lgb_iou),
        ("w_lgb_logp", args.grounder_w_lgb_logp),
        ("w_ov", args.grounder_w_ov),
    ):
        if val is not None:
            dp_overrides[key] = float(val)
    grounder_pipe_kw: dict[str, Any] = {
        "enable_grounder_v2": True,
        "grounder_v2_dir": args.grounder_dir,
        "grounder_v2_grid_m": int(args.grounder_grid_m),
        "grounder_direct_high_res": bool(args.grounder_direct_high_res),
        "grounder_pts_uniform_sampling": bool(args.grounder_pts_uniform_sampling),
        "grounder_k_scale_overlap": bool(args.grounder_k_scale_overlap),
        "grounder_max_ov_ratio_override": args.grounder_max_ov_ratio,
        "grounder_w_edge_override": args.grounder_w_edge,
        "grounder_w_gap_override": args.grounder_w_gap,
        "grounder_dp_cfg_overrides": dp_overrides or None,
        "multibackbone_features_dir": args.multibackbone_features_dir,
        "multibackbone_dense128_dir": args.multibackbone_dense128_dir,
        "lean_vpg_cascade": bool(args.lean_vpg_cascade),
        "coarse_to_fine_top_k": int(args.coarse_to_fine_top_k),
        "c2f_multiscale_fusion": bool(args.c2f_multiscale_fusion),
        "c2f_fusion_temp": float(args.c2f_fusion_temp),
        "c2f_base_fine_weight": float(args.c2f_base_fine_weight),
        "c2f_k4_fine_bonus": float(args.c2f_k4_fine_bonus),
        "span2d_mode": str(args.span2d_mode),
        "span2d_gain_thresh": float(args.span2d_gain_thresh),
        "span2d_blend": float(args.span2d_blend),
        "grounder_vpg_rerank_weight": float(args.grounder_vpg_rerank_weight),
        "grounder_vpg_alpha": float(args.grounder_vpg_alpha),
        "grounder_dp_rerank_weight": float(args.grounder_dp_rerank_weight),
        "grounder_stage6_fallback_top_k": int(args.grounder_stage6_fallback_top_k),
        "grounder_calibrate_overlength": bool(args.grounder_calibrate_overlength),
    }
    n_vlm_req = max(0, min(int(args.run_vlm_slice), len(an_queries)))

    # Phase B1: Rules-Only + Grounder v2/v3/v4 + Vectorized DP + Clause MaxSim
    print("[Phase B1] Rules-Only + Grounder + Vectorized DP + Clause MaxSim...", flush=True)
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        device=args.device,
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        **grounder_pipe_kw,
    ) as pipe_rules_gv2:
        an_rules_gv2 = _evaluate_subset(
            pipe_rules_gv2,
            an_queries,
            indexed_vids=indexed_vids,
            run_given_video=True,
            mode="accurate",
            capture_vlm_inputs=(n_vlm_req if args.rules_only_eval else 0),
        )
        raw_rules_preds = an_rules_gv2.pop("_raw_preds_by_qid", {})
        raw_rules_gv_preds = an_rules_gv2.pop("_raw_gv_preds_by_qid", {})
        if args.rules_only_eval:
            yc2_rules_gv2 = {}
            an_rules_gv2_slice50 = {}
            vlm_captured = an_rules_gv2.pop("_captured_for_vlm", [])
            vlm_slice_ref_preds = an_rules_gv2.pop("_slice_ref_preds", {})
        else:
            yc2_rules_gv2 = _evaluate_subset(pipe_rules_gv2, yc2_queries, indexed_vids=indexed_vids, run_given_video=False, mode="accurate") if yc2_queries else {}
            yc2_rules_gv2.pop("_raw_preds_by_qid", None)
            an_rules_gv2_slice50 = _evaluate_subset(pipe_rules_gv2, an_queries[:50], indexed_vids=indexed_vids, run_given_video=True, warmup=0, mode="accurate")
            an_rules_gv2_slice50.pop("_raw_preds_by_qid", None)
            an_rules_gv2_slice50.pop("_raw_gv_preds_by_qid", None)
    _free_cuda()

    if args.export_preds is not None:
        args.export_preds.parent.mkdir(parents=True, exist_ok=True)
        tmp_exp = args.export_preds.with_suffix(".json.tmp")
        tmp_exp.write_text(
            json.dumps({"preds": raw_rules_preds, "gv_preds": raw_rules_gv_preds}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_exp.replace(args.export_preds)

    if args.rules_only_eval:
        an_llm_gv2: dict[str, Any] = {}
        yc2_llm_gv2: dict[str, Any] = {}
        an_zs_dp_slice50: dict[str, Any] = {}
    else:
        # Phase B2: Qwen2.5-1.5B-Instruct Chunking (frozen Phase-A cache) + Grounder + Vectorized DP + Clause MaxSim
        print(f"[Phase B2] Qwen2.5-1.5B-Instruct Chunking ({args.llm_prompt_version}) + Grounder + Vectorized DP + Clause MaxSim...", flush=True)
        with UnifiedMultimodalSearchPipeline(
            db_path=db_path,
            faiss_path=faiss_path,
            device=args.device,
            use_disk_cache=False,
            query_plan_cache=args.llm_cache_path,
            query_plan_revision=llm_rev,
            query_plan_prompt_version=args.llm_prompt_version,
            vlm_rerank_enabled=False,
            **grounder_pipe_kw,
        ) as pipe_llm_gv2:
            an_llm_gv2 = _evaluate_subset(
                pipe_llm_gv2,
                an_queries,
                indexed_vids=indexed_vids,
                run_given_video=True,
                mode="accurate",
                capture_vlm_inputs=n_vlm_req,
            )
            an_llm_gv2.pop("_raw_preds_by_qid", None)
            an_llm_gv2.pop("_raw_gv_preds_by_qid", None)
            yc2_llm_gv2 = _evaluate_subset(pipe_llm_gv2, yc2_queries, indexed_vids=indexed_vids, run_given_video=False, mode="accurate") if yc2_queries else {}
            yc2_llm_gv2.pop("_raw_preds_by_qid", None)
        vlm_captured = an_llm_gv2.pop("_captured_for_vlm", [])
        vlm_slice_ref_preds = an_llm_gv2.pop("_slice_ref_preds", {})
        _free_cuda()

        # Phase B3: Zero-Shot Vectorized DP ablation on 50-query slice (measures Grounder v2 contribution + DP speedup)
        print("[Phase B3] Ablation (N=50): Rules-Only + Zero-Shot Vectorized DP (no Grounder v2)...", flush=True)
        with UnifiedMultimodalSearchPipeline(
            db_path=db_path,
            faiss_path=faiss_path,
            device=args.device,
            use_disk_cache=False,
            rules_only=True,
            vlm_rerank_enabled=False,
            enable_grounder_v2=False,
        ) as pipe_zs_dp:
            an_zs_dp_slice50 = _evaluate_subset(pipe_zs_dp, an_queries[:50], indexed_vids=indexed_vids, run_given_video=True, warmup=2, mode="accurate")
            an_zs_dp_slice50.pop("_raw_preds_by_qid", None)
            an_zs_dp_slice50.pop("_raw_gv_preds_by_qid", None)
        _free_cuda()

    # Phase C: Sequential 1-model-per-phase Qwen2.5-VL-3B-Instruct 4-bit NF4 VLM Reranker SOLO on RTX 3060 6GB
    vlm_report: dict[str, Any] = {"skipped": True}
    if vlm_captured:
        from videntra.ranking.vlm_reranker import Qwen25VLReranker, VLMFusionConfig

        base_fcfg = VLMFusionConfig()
        vlm_fcfg = VLMFusionConfig(
            margin_gate=float(args.vlm_margin_gate) if args.vlm_margin_gate is not None else base_fcfg.margin_gate,
            w_vlm=base_fcfg.w_vlm,
            top_k_rerank=int(args.vlm_top_k) if args.vlm_top_k is not None else base_fcfg.top_k_rerank,
            mode=base_fcfg.mode,
            debias_alpha=base_fcfg.debias_alpha,
            debias_shrink=base_fcfg.debias_shrink,
        )
        print(
            f"[Phase C] Qwen2.5-VL-3B-Instruct 4-bit NF4 SOLO Reranker (N={len(vlm_captured)}, "
            f"margin_gate={vlm_fcfg.margin_gate}, top_k={vlm_fcfg.top_k_rerank}, bs={args.vlm_batch_size})...",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        vlm = Qwen25VLReranker(
            enabled=True,
            quant="nf4_4bit",
            device="cuda" if torch.cuda.is_available() else "cpu",
            batch_size=int(args.vlm_batch_size),
            fusion_config=vlm_fcfg,
            score_cache_path=args.vlm_cache_path,
        )
        pre_ranks: list[int | None] = []
        post_ranks: list[int | None] = []
        pre_preds: dict[str, Any] = {}
        post_preds: dict[str, Any] = {}
        vlm_rerank_meta_by_qid: dict[str, Any] = {}
        ref_meta_by_qid: dict[str, Any] = {}
        refinement_summary: dict[str, int] = {"applied": 0, "all_events_confident": 0, "no_refined_span": 0}
        vlm_lats_ms: list[float] = []
        vlm_sub_queries = [c["query"] for c in vlm_captured]

        for idx_c, cap in enumerate(vlm_captured):
            q_rec = cap["query"]
            qid = str(q_rec["query_id"])
            gt_vid = str(q_rec["video_id"])
            ordered_scores = cap["ordered_vid_scores"]
            pre_order = [v for v, _ in ordered_scores]
            pre_ranks.append((pre_order.index(gt_vid) + 1) if gt_vid in pre_order else None)
            pre_preds[qid] = {
                "top_k_results": [
                    {"video_id": v, "event_spans": cap["spans_by_vid"].get(v, [])}
                    for v in pre_order
                ],
                "ranked_video_ids": pre_order,
            }

            top_k_cands = pre_order[: max(2, int(vlm.fusion_config.top_k_rerank))]
            focus_weights_by_id: dict[str, list[float]] = {}
            for v in top_k_cands:
                sps = cap["spans_by_vid"].get(v) or []
                if len(sps) > 1:
                    raw_w = [max(0.25, 1.0 - max(0.0, min(1.0, float(sp.get("score", 1.0))))) for sp in sps]
                    if max(raw_w) > min(raw_w) + 1e-4:
                        focus_weights_by_id[v] = raw_w
            _sync_cuda()
            t0_v = time.perf_counter()
            post_order, _vlm_st = vlm.rerank_video_scores(
                str(q_rec["query_text"]),
                ordered_scores,
                {v: vid_paths_all[v] for v in top_k_cands if v in vid_paths_all},
                query_id=qid,
                focus_intervals_by_id={v: cap["focus_by_vid"][v] for v in top_k_cands if v in cap["focus_by_vid"]} or None,
                focus_weights_by_id=focus_weights_by_id or None,
                keyframes_by_id={v: keyframes_all[v] for v in top_k_cands if v in keyframes_all} or None,
            )
            vlm_rerank_meta_by_qid[qid] = dict(_vlm_st) if isinstance(_vlm_st, dict) else {}
            post_spans_top1 = None
            if args.vlm_refine_weakest and post_order:
                top1_v = post_order[0]
                top1_spans = cap["spans_by_vid"].get(top1_v) or []
                if top1_spans:
                    ref_spans, ref_info = vlm.refine_event_chain_boundaries(
                        top1_spans,
                        video_path=vid_paths_all.get(top1_v),
                        duration_sec=float(vid_durations_all.get(top1_v, 60.0)),
                        keyframe_entries=keyframes_all.get(top1_v),
                    )
                    if ref_info.get("applied"):
                        refinement_summary["applied"] += 1
                        post_spans_top1 = ref_spans
                    elif ref_info.get("reason") == "all_events_confident":
                        refinement_summary["all_events_confident"] += 1
                    else:
                        refinement_summary["no_refined_span"] += 1
                    ref_meta_by_qid[qid] = {
                        "top1_video_id": top1_v,
                        "ref_info": dict(ref_info),
                        "pre_refine_spans": [dict(sp) for sp in top1_spans],
                        "post_refine_spans": [dict(sp) for sp in ref_spans] if ref_info.get("applied") else None,
                    }
            _sync_cuda()
            vlm_lats_ms.append((time.perf_counter() - t0_v) * 1000.0)
            post_ranks.append((post_order.index(gt_vid) + 1) if gt_vid in post_order else None)
            post_preds[qid] = {
                "top_k_results": [
                    {
                        "video_id": v,
                        "event_spans": (post_spans_top1 if (idx_p == 0 and post_spans_top1 is not None) else cap["spans_by_vid"].get(v, [])),
                    }
                    for idx_p, v in enumerate(post_order)
                ],
                "ranked_video_ids": post_order,
            }
            if (idx_c + 1) % 10 == 0 or (idx_c + 1) == len(vlm_captured):
                h_pre = sum(1 for r in pre_ranks if r == 1) / len(pre_ranks)
                h_post = sum(1 for r in post_ranks if r == 1) / len(post_ranks)
                print(f"  [Phase C {idx_c+1}/{len(vlm_captured)}] Hit@1 pre={h_pre*100:.2f}% -> post={h_post*100:.2f}% | avg_vlm_ms={np.mean(vlm_lats_ms):.1f}ms", flush=True)

        vlm_peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else None
        vlm_peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else None
        vlm.unload()
        _free_cuda()

        if args.export_vlm_preds is not None:
            args.export_vlm_preds.parent.mkdir(parents=True, exist_ok=True)
            tmp_vlm_exp = args.export_vlm_preds.with_suffix(".json.tmp")
            tmp_vlm_exp.write_text(
                json.dumps(
                    {
                        "pre_preds": pre_preds,
                        "post_preds": post_preds,
                        "vlm_rerank_meta": vlm_rerank_meta_by_qid,
                        "refinement_meta": ref_meta_by_qid,
                        "refinement_summary": refinement_summary,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp_vlm_exp.replace(args.export_vlm_preds)

        fc_pre = evaluate_activitynet_full_chain(vlm_sub_queries, pre_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_pre.pop("per_query_hits", None)
        fc_post = evaluate_activitynet_full_chain(vlm_sub_queries, post_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_post.pop("per_query_hits", None)
        fc_ref = evaluate_activitynet_full_chain(vlm_sub_queries, vlm_slice_ref_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_ref.pop("per_query_hits", None)
        search_lats_ms = [float(c.get("search_latency_ms", 0.0)) for c in vlm_captured]
        e2e_lats_ms = [s + v for s, v in zip(search_lats_ms, vlm_lats_ms)]
        naive_overwritten_slice = sum(1 for c in vlm_captured if int(c.get("naive_overwritten_count", 0)) > 0)
        parity_match = (
            abs(float(fc_pre["full_chain_hit_at_1"]) - float(fc_ref["full_chain_hit_at_1"])) < 1e-9
            and pre_preds == vlm_slice_ref_preds
        )
        vlm_report = {
            "slice_size": len(vlm_captured),
            "naive_multi_window_overwritten_queries": int(naive_overwritten_slice),
            "pre_vlm_parity_ok": bool(parity_match),
            "refinement_summary": dict(refinement_summary) if args.vlm_refine_weakest else None,
            "before_vlm": {
                "video_retrieval": _video_retrieval_metrics(pre_ranks),
                "full_chain_localization": fc_pre,
                "latency": _latency_summary(search_lats_ms),
                "search_latency": _latency_summary(search_lats_ms),
            },
            "after_vlm": {
                "video_retrieval": _video_retrieval_metrics(post_ranks),
                "full_chain_localization": fc_post,
                "latency": _latency_summary(vlm_lats_ms),
                "vlm_rerank_latency": _latency_summary(vlm_lats_ms),
                "end_to_end_latency": _latency_summary(e2e_lats_ms),
                "resources": {
                    "peak_ram_rss_mb": _ram_rss_mb(),
                    "peak_vram_allocated_mb": vlm_peak_alloc,
                    "peak_vram_reserved_mb": vlm_peak_res,
                },
            },
        }

    summary = {
        "corpus": {
            "total_indexed_videos": len(indexed_vids),
            "activitynet_queries": len(an_queries),
            "youcook2_queries": len(yc2_queries),
            "split_source": str(args.split_manifest),
        },
        "phase_a_llm_query_chunking": phase_a_report,
        "activitynet_rules_grounder_v2": an_rules_gv2,
        "youcook2_rules_grounder_v2": yc2_rules_gv2,
        "activitynet_qwen15b_chunking_grounder_v2": an_llm_gv2,
        "youcook2_qwen15b_chunking_grounder_v2": yc2_llm_gv2,
        "ablations": {
            "slice50_rules_grounder_v2": an_rules_gv2_slice50,
            "slice50_rules_zeroshot_vectorized_dp": an_zs_dp_slice50,
            "phase_c_vlm_3b_nf4": vlm_report,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def _row(label: str, block: dict[str, Any]) -> str:
        if not block or "video_retrieval" not in block:
            return ""
        vr = block["video_retrieval"]
        fc = block.get("full_chain_localization") or {}
        lat = block["latency"]
        fc_h1 = f"{fc['full_chain_hit_at_1']*100:.2f}%" if "full_chain_hit_at_1" in fc else "-"
        gv_h1 = f"{fc['given_video_full_chain_hit_at_1']*100:.2f}%" if "given_video_full_chain_hit_at_1" in fc else "-"
        pe = f"{fc['per_event_tiou_05_rate']*100:.2f}%" if "per_event_tiou_05_rate" in fc else "-"
        return (
            f"| {label} | {vr['hit_at_1']*100:.2f}% | {vr['hit_at_5']*100:.2f}% | "
            f"{vr['recall_at_20']*100:.2f}% | {vr['mrr_at_20']:.4f} | {fc_h1} | {gv_h1} | {pe} | {lat['median_ms']:.1f} ms |"
        )

    g_tag = (
        args.grounder_dir.name
        if args.grounder_dir is not None
        else "Grounder v4-3bb ChainRank"
    )
    g_label = f"{g_tag} + M={int(args.grounder_grid_m)} + K-Scaled DP + Stage-5/6 Rerank"
    md_lines = [
        "# Kết quả Benchmark Local Unified Pipeline Sau Nâng Cấp (RTX 3060 6GB)",
        "",
        f"- **Corpus (`Tune`, zero-leakage):** `{len(indexed_vids)}` videos đánh giá (`200` ActivityNet + `20` YouCook2 từ `{args.split_manifest}`)",
        f"- **Phase A (`Qwen2.5-1.5B-Instruct` FP16 `{args.llm_prompt_version}`, `batch_size={args.llm_batch_size}`):** `{phase_a_report.get('routing_modes')}` trên `{phase_a_report.get('total_queries')}` queries `Tune`, gt_exact `{phase_a_report.get('clause_count_exact_match')}`, mean clauses `{phase_a_report.get('mean_clauses_per_query')}`, peak VRAM `{phase_a_report.get('resources', {}).get('peak_vram_reserved_mb')} MiB`",
        "",
        "## 1. ActivityNet Captions (`200` queries)",
        "",
        "| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r_md in (
        _row(f"Unified + Rules Sentence-Aligned + {g_label} (`N=200`)", an_rules_gv2),
        _row(f"Unified + Qwen2.5-1.5B Aligned v2 + {g_label} (`N=200`)", an_llm_gv2),
        _row(f"Ablation (`N=50`): Unified + Rules Sentence-Aligned + {g_tag} M={int(args.grounder_grid_m)}", an_rules_gv2_slice50),
        _row("Ablation (`N=50`): Unified + Rules Sentence-Aligned + Zero-Shot Vectorized DP", an_zs_dp_slice50),
    ):
        if r_md:
            md_lines.append(r_md)
    if not vlm_report.get("skipped"):
        n_v = vlm_report["slice_size"]
        md_lines.extend([
            _row(f"Ablation (`N={n_v}`): Trước Qwen2.5-VL-3B NF4 Reranker", vlm_report["before_vlm"]),
            _row(f"Ablation (`N={n_v}`): Sau Qwen2.5-VL-3B NF4 Reranker", vlm_report["after_vlm"]),
        ])

    if yc2_rules_gv2 or yc2_llm_gv2:
        md_lines.extend([
            "",
            "## 2. YouCook2 (`20` queries, đa phương thức Visual + OCR + ASR)",
            "",
            "| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        if yc2_rules_gv2:
            md_lines.append(_row(f"Unified + Rules Chunking + {g_tag} M={int(args.grounder_grid_m)} (`YouCook2`)", yc2_rules_gv2))
        if yc2_llm_gv2:
            md_lines.append(_row(f"Unified + Qwen2.5-1.5B Chunking + {g_tag} M={int(args.grounder_grid_m)} (`YouCook2`)", yc2_llm_gv2))

    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Benchmark saved to:", args.out_json, "and", args.out_md, flush=True)


if __name__ == "__main__":
    main()
