"""Benchmark Vietnamese->English query translation models on VI 18q (RTX 3060 6GB)."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.evaluation.chain_diagnostics import (
    PARAPHRASE_PAIRS,
    select_primary_by_video as _select_primary_by_vid,
)
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain
from videntra.evaluation.receipts import collect_provenance, default_unique_receipt_path, write_json_exclusive
from videntra.query.translator import VietnameseToEnglishTranslator
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _video_metrics(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = max(1, len(ranks))
    return {
        "hit_at_1": round(sum(1 for r in ranks if r == 1) / n, 4),
        "hit_at_1_count": sum(1 for r in ranks if r == 1),
        "hit_at_5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 4),
        "mrr_at_20": round(float(np.mean([1.0 / r if r is not None else 0.0 for r in ranks])), 4),
    }


def _eval_query_set(
    label: str,
    pipe: UnifiedMultimodalSearchPipeline,
    records: Sequence[Mapping[str, Any]],
    qmap: Mapping[str, str],
    *,
    en_top1_by_qid: Mapping[str, str] | None = None,
    extra_trans_lats_ms: Sequence[float] = (),
    trans_vram_mib: float = 0.0,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ranks: list[int | None] = []
    preds_by_qid: dict[str, list[dict[str, Any]]] = {}
    search_lats_ms: list[float] = []
    top1_by_qid: dict[str, str] = {}

    for rec in records:
        qid = str(rec["query_id"])
        gt_vid = str(rec["video_id"])
        qtxt = str(qmap[qid])

        t0 = time.perf_counter()
        res = pipe.search_with_metadata(
            snapshot_id="vi_translation_bench",
            query=qtxt,
            top_k=20,
            mode="accurate",
            lean_vpg=True,
            translate_vi=False,  # pre-translated sequentially to isolate 1 model/phase VRAM
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        search_lats_ms.append((time.perf_counter() - t0) * 1000.0)

        moments = res.get("moments") or []
        by_vid = _select_primary_by_vid(moments)
        ordered_vids: list[str] = []
        seen: set[str] = set()
        for m in moments:
            vid = str(getattr(m, "video_id", ""))
            if vid and vid not in seen:
                seen.add(vid)
                ordered_vids.append(vid)

        rk = (ordered_vids.index(gt_vid) + 1) if gt_vid in ordered_vids else None
        ranks.append(rk)
        top1_by_qid[qid] = ordered_vids[0] if ordered_vids else ""
        preds_by_qid[qid] = [
            {
                "video_id": v,
                "score": float(getattr(by_vid[v], "ranking_score", 0.0)),
                "event_spans": [dict(sp) for sp in (getattr(by_vid[v], "event_spans", None) or ())],
            }
            for v in ordered_vids[:20]
        ]

    ev = evaluate_activitynet_full_chain(
        locked_queries=list(records),
        predictions_by_qid=preds_by_qid,
        tiou_threshold=0.5,
    )
    same_en = None
    if en_top1_by_qid:
        same_en = sum(1 for qid, v in top1_by_qid.items() if v and v == en_top1_by_qid.get(qid))

    pipe_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    t_arr = np.asarray(list(extra_trans_lats_ms), dtype=np.float64)
    return {
        "label": label,
        "video": _video_metrics(ranks),
        "full_chain_hit_at_1": round(float(ev["full_chain_hit_at_1"]), 4),
        "full_chain_hit_at_1_count": int(ev["full_chain_hit_at_1_count"]),
        "per_event_tiou_05": round(float(ev["per_event_tiou_05_rate"]), 4),
        "same_top1_as_en": same_en,
        "trans_latency_ms": {
            "median": round(float(np.median(t_arr)), 2) if t_arr.size else 0.0,
            "p95": round(float(np.percentile(t_arr, 95)), 2) if t_arr.size else 0.0,
            "mean": round(float(np.mean(t_arr)), 2) if t_arr.size else 0.0,
        },
        "search_latency_ms": {
            "median": round(float(np.median(search_lats_ms)), 2),
            "p95": round(float(np.percentile(search_lats_ms, 95)), 2),
        },
        "trans_peak_vram_mib": round(float(trans_vram_mib), 2),
        "search_peak_vram_mib": pipe_vram,
        "top1_by_qid": top1_by_qid,
        "translated_examples": {qid: qmap[qid] for qid in list(qmap.keys())[:3]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VI->EN translation backends on VI 18q")
    parser.add_argument(
        "--grounder-dir",
        type=Path,
        default=Path("work/activitynet_videocomp_20261124/vpg_sota_v3_span2d"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    out_json = args.out_json or default_unique_receipt_path(
        Path("work/experiments/vlm_free_upgrade_20261205"), "vi_translation_benchmark"
    )
    manifest = json.loads(
        Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json").read_text(encoding="utf-8")
    )
    rec_by_qid = {str(r["query_id"]): r for r in manifest["activitynet"]["records"]}
    pair_records = [rec_by_qid[p["query_id"]] for p in PARAPHRASE_PAIRS if p["query_id"] in rec_by_qid]
    en_map = {p["query_id"]: p["en"] for p in PARAPHRASE_PAIRS if p["query_id"] in rec_by_qid}
    vi_map = {p["query_id"]: p["vi"] for p in PARAPHRASE_PAIRS if p["query_id"] in rec_by_qid}

    # Phase 1: Pre-translate sequentially (1 model/phase) and record exact latency & peak VRAM
    trans_outputs: dict[str, dict[str, Any]] = {
        "en_ref": {"qmap": en_map, "lats": [], "vram_mib": 0.0, "license": "N/A"},
        "vi_no_trans": {"qmap": vi_map, "lats": [], "vram_mib": 0.0, "license": "N/A"},
    }
    configs = (
        ("vi_opus_mt_cpu", "opus_mt", "cpu", "Apache-2.0"),
        ("vi_opus_mt_cuda", "opus_mt", "cuda", "Apache-2.0"),
        ("vi_vinai_v2_cuda", "vinai_v2", "cuda", "AGPL-3.0"),
        ("vi_qwen_15b_nf4", "qwen_llm", "cuda", "Apache-2.0"),
    )
    for name, bk, dev, lic in configs:
        print(f"[Translator Bench] Pre-translating 18q with {name} ({bk} on {dev})...", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        tr = VietnameseToEnglishTranslator(backend=bk, device=dev, cache_size=0)
        ok = tr.preload()
        if not ok:
            print(f"  [skip] {name} model unavailable", flush=True)
            continue
        # 1 warmup call
        _ = tr.translate_query("một người đàn ông đang đi bộ")
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        qmap_tr: dict[str, str] = {}
        lats: list[float] = []
        for qid, vtxt in vi_map.items():
            res = tr.translate_query(vtxt)
            qmap_tr[qid] = res.translated_text
            lats.append(res.latency_ms)
        vram_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if (dev == "cuda" and torch.cuda.is_available()) else 0.0
        trans_outputs[name] = {"qmap": qmap_tr, "lats": lats, "vram_mib": vram_mib, "license": lic}
        tr.unload()
        del tr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Phase 2: Evaluate all query sets through identical UnifiedMultimodalSearchPipeline (Sig400 online)
    online_enc = OnlineMultiBackboneTextEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
    with UnifiedMultimodalSearchPipeline(
        db_path=resolve_env_db_path(),
        faiss_path=resolve_env_faiss_path(),
        device="cuda" if torch.cuda.is_available() else "cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_dir=args.grounder_dir,
        multibackbone_features_dir=Path("work/activitynet_videocomp_20261124/features/tune"),
        multibackbone_dense128_dir=Path("work/activitynet_videocomp_20261124/features/tune_dense128"),
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=5,
        span2d_mode="gated",
        span2d_gain_thresh=0.2,
        span2d_blend=1.0,
        grounder_vpg_alpha=0.25,
        grounder_vpg_rerank_weight=0.35,
        online_mb_text_encoder=online_enc,
        disable_mb_text_store_lookup=True,
    ) as pipe:
        pipe._ensure_multibackbone_store()
        pipe._ensure_multibackbone_dense128_store()
        pipe._ensure_grounder_v2()

        results: list[dict[str, Any]] = []
        en_top1: dict[str, str] | None = None
        for cfg_name, info in trans_outputs.items():
            res = _eval_query_set(
                cfg_name,
                pipe,
                pair_records,
                info["qmap"],
                en_top1_by_qid=en_top1,
                extra_trans_lats_ms=info["lats"],
                trans_vram_mib=info["vram_mib"],
            )
            res["license"] = info["license"]
            if cfg_name == "en_ref":
                en_top1 = res["top1_by_qid"]
            res.pop("top1_by_qid", None)
            results.append(res)
            print(
                f"  [{cfg_name}] VH@1={res['video']['hit_at_1']*100:.2f}% "
                f"VH@5={res['video']['hit_at_5']*100:.2f}% MRR={res['video']['mrr_at_20']:.4f} "
                f"FC@1={res['full_chain_hit_at_1']*100:.2f}% SameEN={res['same_top1_as_en']} "
                f"TransMed={res['trans_latency_ms']['median']}ms VRAM={res['trans_peak_vram_mib']}MiB",
                flush=True,
            )

    payload = {
        "provenance": collect_provenance(
            harness_version="vi_translation_bench_v1",
            workload={
                "num_queries": len(pair_records),
                "grounder_dir": str(args.grounder_dir),
            },
            repo_root=_REPO_ROOT,
        ),
        "grounder_dir": str(args.grounder_dir),
        "num_queries": len(pair_records),
        "results": results,
    }
    write_json_exclusive(out_json, payload)
    print(f"[Translator Bench] Saved receipt: {out_json}", flush=True)


if __name__ == "__main__":
    main()
