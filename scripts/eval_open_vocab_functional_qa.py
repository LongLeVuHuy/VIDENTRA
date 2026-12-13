"""Phase 5: Live Open-Vocabulary & Vietnamese Functional QA Evaluation.

Evaluates 128 queries (16 categories) through real `pipeline_factory` + `FastAPI TestClient`
with live `opus_mt` VI->EN translation and online SigLIP2-SO400M encoding (`disable_mb_text_store_lookup=True`).
Outputs functional QA telemetry (NOT retrieval accuracy ground truth on unannotated queries).
"""
from __future__ import annotations

from argparse import Namespace
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from time import perf_counter
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import psutil
import torch

from videntra.api.app import create_app
from videntra.retrieval.pipeline_factory import build_unified_pipeline, resolve_unified_pipeline_config

FIXTURE_PATH = Path("tests/fixtures/open_vocab_robustness_120.json")
OUT_JSON = Path("benchmark/open_vocab_functional_qa_20261213.json")
SEED = 20261213


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb)) / float(len(sa | sb))


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    data = json.loads(FIXTURE_PATH.read_text(encoding="utf8"))
    queries: list[dict[str, Any]] = list(data["queries"])
    assert len(queries) >= 120

    args = Namespace(
        db_path=None,
        faiss_path=None,
        model_path=None,
        rules_only=True,
        vlm_rerank=False,
        translator="opus_mt",
        preload_all=True,
        disable_mb_text_store_lookup=True,
    )
    cfg = resolve_unified_pipeline_config(args, "cuda")
    pipe, encoder, lean_active = build_unified_pipeline(cfg, lazy_load=False)
    app = create_app(pipeline=pipe, snapshot_id="phase5_qa")

    proc = psutil.Process(os.getpid())
    peak_ram_mib = proc.memory_info().rss / (2**20)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    meta_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            for idx, item in enumerate(queries, 1):
                q_txt = item["query"]
                t0 = perf_counter()
                resp = client.post(
                    "/v1/search",
                    json={
                        "query": q_txt,
                        "top_k": 5,
                        "mode": "accurate",
                        "ranking_mode": "diverse_video",
                        "verify_relations": True,
                    },
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ms = (perf_counter() - t0) * 1000.0
                latencies_ms.append(ms)
                peak_ram_mib = max(peak_ram_mib, proc.memory_info().rss / (2**20))

                body = resp.json() if resp.status_code == 200 else {}
                diag = dict(pipe.last_diagnostics or {})
                tr_info = dict(pipe.last_translation_info or {})
                results = body.get("results", [])
                ev_assess = body.get("evidence_assessment") or {}
                clauses = list(diag.get("event_clauses") or [])
                top5_vids = [str(r.get("video_id", "")) for r in results[:5]]

                tr_body = diag.get("translation") or tr_info
                orig_ok = (tr_body.get("original_text") == q_txt) if tr_body else True
                tr_applied = bool(tr_info.get("applied"))
                lang_det = tr_info.get("source_lang") or "unknown"
                lit = item.get("expected_literal")
                lit_ok = (any(lit in c for c in clauses) if lit else True)
                k_ok = item["expected_k_min"] <= len(clauses) <= item["expected_k_max"]
                contract_ok = (
                    resp.status_code == 200
                    and isinstance(results, list)
                    and "evidence_assessment" in body
                    and orig_ok
                )
                rec = {
                    "id": item["id"],
                    "category": item["category"],
                    "expected_lang": item["lang"],
                    "detected_lang": lang_det,
                    "translation_applied": tr_applied,
                    "translated_text": tr_info.get("translated_text"),
                    "http_status": resp.status_code,
                    "contract_ok": contract_ok,
                    "original_query_preserved": orig_ok,
                    "k_clauses": len(clauses),
                    "k_bounds_ok": k_ok,
                    "literal_preserved": lit_ok,
                    "embedding_source": diag.get("embedding_source"),
                    "fallback_reason": diag.get("fallback_reason"),
                    "top5_vids": top5_vids,
                    "evidence_status": ev_assess.get("evidence_status"),
                    "insufficient_evidence": ev_assess.get("insufficient_evidence"),
                    "latency_ms": round(ms, 2),
                }
                rows.append(rec)
                by_category[item["category"]].append(rec)
                mg = item.get("metamorphic_group_id")
                if mg:
                    meta_groups[mg].append(rec)
                if idx == 1 or idx % 32 == 0:
                    print(
                        f"[phase5-qa] {idx}/{len(queries)} cat={item['category']} "
                        f"lang={lang_det} tr={tr_applied} k={len(clauses)} "
                        f"ev={rec['evidence_status']} ms={ms:.1f}",
                        flush=True,
                    )

        peak_vram = (
            {
                "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
                "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
            }
            if torch.cuda.is_available()
            else {"allocated": 0.0, "reserved": 0.0}
        )
    finally:
        pipe.close()
        if encoder is not None:
            encoder.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta_summary: dict[str, Any] = {}
    jaccards: list[float] = []
    for mg_id, grp in meta_groups.items():
        ks = [r["k_clauses"] for r in grp]
        pair_j = []
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                pair_j.append(_jaccard(grp[i]["top5_vids"], grp[j]["top5_vids"]))
        mean_j = float(np.mean(pair_j)) if pair_j else 1.0
        jaccards.append(mean_j)
        meta_summary[mg_id] = {
            "count": len(grp),
            "k_values": ks,
            "k_consistent": len(set(ks)) == 1,
            "mean_top5_jaccard": round(mean_j, 4),
        }

    cat_summary = {}
    for cat, items in sorted(by_category.items()):
        cat_summary[cat] = {
            "count": len(items),
            "contract_pass_rate": round(sum(r["contract_ok"] for r in items) / len(items), 4),
            "k_bounds_rate": round(sum(r["k_bounds_ok"] for r in items) / len(items), 4),
            "literal_pass_rate": round(sum(r["literal_preserved"] for r in items) / len(items), 4),
            "translation_rate": round(sum(r["translation_applied"] for r in items) / len(items), 4),
            "insufficient_evidence_rate": round(
                sum(bool(r["insufficient_evidence"]) for r in items) / len(items), 4
            ),
            "p50_ms": round(float(np.percentile([r["latency_ms"] for r in items], 50)), 2),
        }

    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99]).round(2).tolist()
    report = {
        "note": "Functional & Metamorphic QA ONLY (NOT human-annotated retrieval accuracy).",
        "seed": SEED,
        "total_queries": len(queries),
        "lean_vpg_cascade": lean_active,
        "translator_backend": cfg.translator_backend,
        "embedding_source_counts": {
            src: sum(1 for r in rows if r["embedding_source"] == src)
            for src in sorted({str(r["embedding_source"]) for r in rows})
        },
        "overall": {
            "api_contract_pass_rate": round(sum(r["contract_ok"] for r in rows) / len(rows), 4),
            "original_query_preserved_rate": round(sum(r["original_query_preserved"] for r in rows) / len(rows), 4),
            "k_bounds_rate": round(sum(r["k_bounds_ok"] for r in rows) / len(rows), 4),
            "literal_preserved_rate": round(sum(r["literal_preserved"] for r in rows) / len(rows), 4),
            "metamorphic_k_consistency_rate": round(
                sum(1 for m in meta_summary.values() if m["k_consistent"]) / max(1, len(meta_summary)), 4
            ),
            "metamorphic_mean_top5_jaccard": round(float(np.mean(jaccards)) if jaccards else 0.0, 4),
            "no_answer_insufficient_rate": round(
                sum(1 for r in by_category.get("no_answer", []) if r["insufficient_evidence"])
                / max(1, len(by_category.get("no_answer", []))),
                4,
            ),
            "fallback_rate": round(sum(1 for r in rows if r["fallback_reason"] is not None) / len(rows), 4),
        },
        "latency_ms": {"p50": p50, "p95": p95, "p99": p99},
        "peak_vram_mib": peak_vram,
        "peak_ram_rss_mib": round(peak_ram_mib, 2),
        "by_category": cat_summary,
        "metamorphic_groups": meta_summary,
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Saved Phase 5 Functional QA to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
