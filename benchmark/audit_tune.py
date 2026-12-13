"""Reproduce the local Tune audit. See docs/audit/system_review_20261213.md."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_local_unified import select_representative_moments_by_video
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import (
    compute_tiou, evaluate_activitynet_full_chain, paired_source_group_bootstrap_ci,
)
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
MANIFEST = ROOT / "splits/tune_manifest.json"
IDS = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")
SEED = 20261213


def search(pipe, text):
    return pipe.search_with_metadata(snapshot_id="audit", query=text, mode="accurate",
                                     ranking_mode="diverse_video", top_k=20)


def run(out, online):
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    ids = set(json.loads(IDS.read_text(encoding="utf8"))["preds"])
    records = json.loads(MANIFEST.read_text(encoding="utf8"))
    texts = {r["query_id"]: r["query_text"] for r in records["activitynet"]["records"]
             if r["task_kind"] == "captions" and r["query_id"] in ids}
    del records
    assert set(texts) == ids and len(texts) == 200
    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    result = {"seed": SEED, "online_only": online, "preds": {}, "telemetry": {}}
    with UnifiedMultimodalSearchPipeline(
        db_path=resolve_env_db_path(), faiss_path=resolve_env_faiss_path(),
        device="cuda", text_encoder_device="cpu", use_disk_cache=False, rules_only=True,
        vlm_rerank_enabled=False, enable_grounder_v2=True, grounder_v2_grid_m=128,
        grounder_v2_dir=ROOT / "vpg_sota_v4/rl", span2d_mode="off",
        multibackbone_features_dir=ROOT / "features/tune",
        multibackbone_dense128_dir=ROOT / "features/tune_dense128",
        lean_vpg_cascade=True, coarse_to_fine_top_k=5, grounder_vpg_alpha=0.25,
        grounder_vpg_rerank_weight=0.35, online_mb_text_encoder=encoder,
        disable_mb_text_store_lookup=online, fast_reranker_mode="lgbm_lambdarank",
    ) as pipe:
        result["gallery"] = sorted(pipe.video_durations)
        for text in list(texts.values())[:5]:
            search(pipe, text)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for i, (qid, text) in enumerate(texts.items(), 1):
            start = perf_counter()
            response = search(pipe, text)
            torch.cuda.synchronize()
            ms = (perf_counter() - start) * 1000
            diag = response["diagnostics"]
            ranked = [str(m.video_id) for m in response["ranked_videos"] or response["moments"]]
            reps, _ = select_representative_moments_by_video(response["moments"])
            result["preds"][qid] = {"ranked_video_ids": ranked, "top_k_results": [
                {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                for v in ranked]}
            result["telemetry"][qid] = dict(
                ms=ms, k=len(diag.get("event_clauses", [])), source=diag.get("embedding_source"),
                backbones=diag.get("active_mb_backbones"), c2f=diag.get("coarse_to_fine_applied"),
                lgbm=diag.get("fast_reranker", {}).get("applied"), reason=diag.get("fallback_reason"))
            if i == 1 or i % 25 == 0:
                print("online_only", online, i, result["telemetry"][qid], flush=True)
        result["peak_mib"] = [fn() / 2**20 for fn in (torch.cuda.max_memory_allocated,
                                                       torch.cuda.max_memory_reserved)]
    encoder.unload()
    torch.cuda.empty_cache()
    with out.open("x", encoding="utf8") as f:
        json.dump(result, f)


def smoke(folder):
    from argparse import Namespace

    from fastapi.testclient import TestClient

    from videntra.api.app import create_app
    from videntra.cli import _build_unified_serve_pipeline

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    pipe, encoder, _ = _build_unified_serve_pipeline(
        Namespace(db_path=None, faiss_path=None, model_path=None), "cuda",
        dict(enable_llm=False, enable_vlm=False, text_enc_device="cpu", sig400_device="cpu",
             translator_backend="off"),
    )
    queries = [
        "", "   ", "The runner crosses the line then the runner drinks water.",
        "Before the runner drinks water, the runner crosses the line.",
        "The runner drinks water after the runner crosses the line.",
        'A woman holds a sign reading "BEFORE AND AFTER" then she smiles.',
        "A woman cuts carrots while a man washes rice.",
        "A chef chops onions then he pours them into a glass bowl then he stirs the soup.",
        "A purple penguin plays a crystal violin on the surface of Neptune.",
        'The exact text "ZXQVIDENTRA82641" appears on a scoreboard.',
    ]
    rows = []
    app = create_app(pipeline=pipe, snapshot_id="audit")
    with TestClient(app, raise_server_exceptions=False) as client:
        for query in queries:
            response = client.post("/v1/search", json=dict(
                query=query, top_k=5, mode="accurate", ranking_mode="diverse_video",
                verify_relations=True))
            body = response.json() if response.status_code == 200 else {}
            results = body.get("results", [])
            first = results[0] if results else {}
            row = dict(query=query, http=response.status_code, count=len(results),
                       status=body.get("status"), match=first.get("match_status"),
                       relation=(first.get("relation_assessment") or {}).get("status"),
                       clauses=pipe.last_diagnostics.get("event_clauses") if results else [],
                       source=pipe.last_diagnostics.get("embedding_source") if results else None,
                       warnings=body.get("warnings"))
            print(row, flush=True)
            rows.append(row)
    if encoder is not None:
        encoder.unload()
    torch.cuda.empty_cache()
    with (folder / "smoke.json").open("x", encoding="utf8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(path, queries):
    raw = json.loads(path.read_text(encoding="utf8"))
    preds, stats = raw["preds"], raw["telemetry"]
    gallery = set(raw["gallery"])
    assert len(gallery) == 220 and len(preds) == 200
    assert set(preds) == {q["query_id"] for q in queries}
    scores = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids=gallery)
    chain = scores.pop("per_query_hits")
    videos, errors, event_errors = [], Counter(), Counter()
    k_mismatch = 0
    centers = Counter()
    for query, hit in zip(queries, chain, strict=True):
        qid = query["query_id"]
        row = preds[qid]
        assert set(row["ranked_video_ids"]) <= gallery
        assert row["ranked_video_ids"] == [r["video_id"] for r in row["top_k_results"]]
        first = row["top_k_results"][0]
        k_mismatch += int(stats[qid]["k"] != len(query["events"]))
        videos.append(int(first["video_id"] == query["video_id"]))
        if not videos[-1]:
            errors["wrong_video"] += 1
            continue
        if hit:
            errors["success"] += 1
            continue
        spans = {s["clause_id"]: s for s in first["event_spans"] if s.get("status") != "missing"}
        missed = 0
        impossible = False
        off_center = False
        too_long = False
        for event in query["events"]:
            span = spans.get(event["clause_id"])
            if span is None:
                missed += 1
                impossible = True
                event_errors["missing"] += 1
                continue
            a, b = span["start_sec"], span["end_sec"]
            c, d = event["start_sec"], event["end_sec"]
            if compute_tiou(a, b, c, d) < 0.5:
                missed += 1
                impossible |= not (c <= (a + b) / 2 <= d)
                ratio = (b - a) / (d - c)
                label = "longer_than_2x" if ratio > 2 else "shorter_than_half" if ratio < 0.5 else "other"
                event_errors[label] += 1
                if ratio > 2:
                    too_long = True
                    outside = not (c <= (a + b) / 2 <= d)
                    off_center |= outside
                    centers["outside" if outside else "inside_or_edge"] += 1
        if missed and not impossible:
            centers["missed_chains_all_centers_feasible"] += 1
        if missed == 1 and too_long:
            centers["one_miss_outside" if off_center else "one_miss_inside_or_edge"] += 1
        errors[("order_only", "one_miss", "multiple_misses")[min(missed, 2)]] += 1
    selected = {k: scores[k] for k in (
        "retrieval", "full_chain_hit_at_1", "full_chain_hit_at_1_strict_order",
        "full_chain_hit_at_5", "conditional_full_chain_hit_at_1_given_top1_video",
        "e2e_per_event_recall", "e2e_mean_tiou", "by_exact_chain_length", "diagnostics",
        "missing_predictions", "missing_from_index", "coverage") if k in scores}
    data = list(stats.values())
    selected.update(
        sha256=digest(path), errors_including_success=errors, event_errors_given_top1=event_errors,
        long_span_centers=centers, k_mismatch=k_mismatch, source=Counter(s["source"] for s in data),
        backbones=Counter("+".join(s["backbones"]) for s in data),
        c2f=sum(bool(s["c2f"]) for s in data), fast_rerank=sum(bool(s["lgbm"]) for s in data),
        p50_p95_p99_ms=np.percentile([s["ms"] for s in data], [50, 95, 99]).round(2).tolist(),
        peak_alloc_reserved_mib=raw["peak_mib"],
        all_span_status=Counter(s.get("status") for p in preds.values()
                                for c in p["top_k_results"] for s in c["event_spans"]),
    )
    return selected, videos, chain


def report(folder):
    ids = list(json.loads((folder / "auto.json").read_text(encoding="utf8"))["preds"])
    records = json.loads(MANIFEST.read_text(encoding="utf8"))["activitynet"]["records"]
    queries = [q for q in records if q["task_kind"] == "captions" and q["query_id"] in ids]
    groups = [q["source_group_id"] for q in queries]
    result = dict(seed=SEED, n_resamples=10000, n=len(queries), gallery=220,
                  events=sum(len(q["events"]) for q in queries), manifest_sha256=digest(MANIFEST),
                  ordered_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    result["auto"], av, ac = score(folder / "auto.json", queries)
    result["online"], bv, bc = score(folder / "online.json", queries)
    for label, a, b in [("video", av, bv), ("chain", ac, bc)]:
        result[label + "_auto_minus_online"] = paired_source_group_bootstrap_ci(
            a, b, groups, n_resamples=result["n_resamples"], seed=SEED)
    assets = [Path("src/videntra/evaluation/multievent_evaluator.py"),
              Path("src/videntra/retrieval/unified_pipeline.py"),
              ROOT / "features/tune/extract_summary.json",
              ROOT / "features/tune_dense128/extract_summary.json",
              *sorted((ROOT / "vpg_sota_v4/rl").glob("*.pt")),
              *sorted((ROOT / "fast_rerankers").glob("lgbm*.txt"))]
    result["sha256"] = {p.as_posix(): digest(p) for p in assets}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    task, dest = sys.argv[1:]
    folder = Path(dest)
    if task == "run":
        folder.mkdir(parents=True, exist_ok=False)
        run(folder / "auto.json", False)
        run(folder / "online.json", True)
    elif task == "smoke":
        smoke(folder)
    elif task == "score":
        report(folder)
    else:
        raise SystemExit("Usage: audit_tune.py {run|smoke|score} FOLDER")
