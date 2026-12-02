"""Diagnostics 1-5 for Full-Chain Hit@1 Bottleneck & Upgrade Analysis (Zero-Leakage, Local RTX 3060 6GB)."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.benchmark_local_unified import (
    _free_cuda,
    _latency_summary,
    _load_tune_queries,
    _ram_rss_mb,
    _sync_cuda,
    _video_retrieval_metrics,
    select_representative_moments_by_video,
)
from scripts.run_activitynet_grounder_upgrade import _load_dense128_frame_data
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    evaluate_activitynet_full_chain,
)
from videntra.localization.span_grounder import JointMultiEventGrounder
from videntra.query.rules import decompose_query_event_chain
from videntra.ranking.vlm_reranker import Qwen25VLReranker
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _load_db_assets(db_path: Path, faiss_path: Path) -> tuple[set[str], dict[str, Path], dict[str, list[dict[str, Any]]]]:
    vid_paths: dict[str, Path] = {}
    kfs_by_vid: dict[str, list[dict[str, Any]]] = {}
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
        if probe_pipe.db_conn is not None:
            for r_vid, r_fp in probe_pipe.db_conn.execute("SELECT video_id, file_path FROM Videos;").fetchall():
                if r_fp:
                    vid_paths[str(r_vid)] = Path(str(r_fp))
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
                kfs_by_vid[str(vid_s)] = k_entries
    return indexed_vids, vid_paths, kfs_by_vid


def _norm_clause_text(text: str) -> str:
    s = re.sub(r"[\s.?!,;]+$", "", str(text).strip()).lower()
    s = re.sub(r"^(?:next|then|afterwards|afterward|finally)[,:\s]+", "", s).strip()
    return s


def _build_norm_vocab_lookup(tmap: Mapping[str, int]) -> tuple[dict[str, int], list[tuple[str, int]]]:
    exact_norm: dict[str, int] = {}
    pairs: list[tuple[str, int]] = []
    for k, idx in tmap.items():
        nk = _norm_clause_text(k)
        exact_norm.setdefault(nk, int(idx))
        pairs.append((nk, int(idx)))
    return exact_norm, pairs


def _resolve_vocab_idx(
    clause_text: str,
    tmap: Mapping[str, int],
    exact_norm: Mapping[str, int],
    pairs: Sequence[tuple[str, int]],
) -> int | None:
    raw = str(clause_text).strip()
    if raw in tmap:
        return int(tmap[raw])
    nrm = _norm_clause_text(raw)
    if nrm in exact_norm:
        return int(exact_norm[nrm])
    # Fallback strictly against public text vocabulary (no GT IDs/timestamps used)
    toks = set(re.findall(r"[a-z0-9']+", nrm))
    best_idx: int | None = None
    best_score = 0.0
    for k_nrm, idx in pairs:
        if nrm in k_nrm or k_nrm in nrm:
            sc = len(nrm) / max(1, len(k_nrm))
            if sc > best_score:
                best_score = sc
                best_idx = idx
    if best_idx is not None and best_score >= 0.5:
        return best_idx
    if toks:
        for k_nrm, idx in pairs:
            kt = set(re.findall(r"[a-z0-9']+", k_nrm))
            if not kt:
                continue
            jac = len(toks & kt) / max(1, len(toks | kt))
            if jac > best_score:
                best_score = jac
                best_idx = idx
        if best_score >= 0.65:
            return best_idx
    return None


def _run_pipeline_collect(
    pipe: UnifiedMultimodalSearchPipeline,
    queries: Sequence[dict[str, Any]],
    *,
    capture_vlm_slice: int = 0,
    collect_stage_traces: bool = False,
    run_given_video: bool = True,
) -> dict[str, Any]:
    for q in queries[: min(3, len(queries))]:
        pipe.search_with_metadata(
            snapshot_id="diag_warmup",
            query=str(q["query_text"]),
            top_k=20,
            mode="accurate",
            ranking_mode="diverse_video",
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pipe._ensure_text_encoder()

    preds_by_qid: dict[str, Any] = {}
    gv_preds_by_qid: dict[str, Any] = {}
    final_ranks: list[int | None] = []
    vis_ranks: list[int | None] = []
    pre_rerank_ranks: list[int | None] = []
    lats_ms: list[float] = []
    captured_vlm: list[dict[str, Any]] = []
    naive_overwritten_200 = 0
    naive_overwritten_slice = 0
    stage_logs: list[dict[str, Any]] = []
    stage1_cands_by_qid: dict[str, list[str]] = {}
    ranked_top20_by_qid: dict[str, list[str]] = {}

    for idx_q, q in enumerate(queries):
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        q_txt = str(q["query_text"])

        _sync_cuda()
        t0 = time.perf_counter()
        res = pipe.search_with_metadata(
            snapshot_id="diag_eval",
            query=q_txt,
            top_k=20,
            mode="accurate",
            ranking_mode="diverse_video",
        )
        _sync_cuda()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lats_ms.append(dt_ms)

        moments = res["moments"]
        rep_by_vid, n_over = select_representative_moments_by_video(moments)
        if n_over > 0:
            naive_overwritten_200 += 1
            if idx_q < int(capture_vlm_slice):
                naive_overwritten_slice += 1

        ranked_vids = [str(m.video_id) for m in res["ranked_videos"]] or list(rep_by_vid.keys())
        ranked_top20_by_qid[qid] = ranked_vids[:20]
        final_rank = (ranked_vids.index(gt_vid) + 1) if gt_vid in ranked_vids else None
        final_ranks.append(final_rank)

        diag = res["diagnostics"]
        vis_ids = list(dict.fromkeys(str(v) for v in (diag.get("visual_candidate_ids") or [])))
        pre_ids = list(dict.fromkeys(str(v) for v in (diag.get("pre_rerank_video_ids") or [])))
        stage1_cands_by_qid[qid] = vis_ids[:20]
        vis_rank = (vis_ids.index(gt_vid) + 1) if gt_vid in vis_ids else None
        pre_rank = (pre_ids.index(gt_vid) + 1) if gt_vid in pre_ids else None
        vis_ranks.append(vis_rank)
        pre_rerank_ranks.append(pre_rank)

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

        if idx_q < int(capture_vlm_slice):
            ordered_scores = [
                (str(v), float(rep_by_vid[str(v)].ranking_score) if str(v) in rep_by_vid else 0.0)
                for v in ranked_vids[:20]
            ]
            focus_by_vid = {
                vid: [(float(sp["start_sec"]), float(sp["end_sec"])) for sp in m.event_spans]
                for vid, m in rep_by_vid.items()
                if m.event_spans
            }
            captured_vlm.append({
                "query": q,
                "ordered_vid_scores": ordered_scores,
                "focus_by_vid": focus_by_vid,
                "spans_by_vid": {vid: [dict(sp) for sp in m.event_spans] for vid, m in rep_by_vid.items()},
                "search_latency_ms": float(dt_ms),
                "naive_overwritten_count": int(n_over),
            })

        if run_given_video:
            top_gt = rep_by_vid.get(gt_vid)
            if top_gt is None:
                gv_res = pipe.search_with_metadata(
                    snapshot_id="diag_gv",
                    query=q_txt,
                    top_k=1,
                    mode="accurate",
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

        if collect_stage_traces:
            st_traces = diag.get("stage_traces") or {}
            bf_vis = {str(r["video_id"]): r for r in st_traces.get("before_base_fusion", {}).get("visual_candidates", [])}
            br_rows = {str(r["video_id"]): r for r in st_traces.get("before_rerank", [])}
            ar_rows = {str(r["video_id"]): r for r in st_traces.get("after_rerank", [])}
            ltr_st = diag.get("ltr_stats") or {}
            cons_st = diag.get("clip_consensus_stats") or {}
            vp_st = diag.get("videoprism_stats") or {}
            stage_logs.append({
                "query_id": qid,
                "gt_vid": gt_vid,
                "vis_rank": vis_rank,
                "pre_rank": pre_rank,
                "final_rank": final_rank,
                "vis_top1": vis_ids[0] if vis_ids else None,
                "pre_top1": pre_ids[0] if pre_ids else None,
                "post_ltr_top1": ltr_st.get("post_ltr_top1"),
                "post_cons_top1": (cons_st.get("post_consensus_top_k") or [None])[0],
                "final_top1": ranked_vids[0] if ranked_vids else None,
                "gt_bf_vis": bf_vis.get(gt_vid),
                "gt_before_rerank": br_rows.get(gt_vid),
                "gt_after_rerank": ar_rows.get(gt_vid),
                "top1_before_rerank": st_traces.get("before_rerank", [None])[0],
                "top1_after_rerank": st_traces.get("after_rerank", [None])[0],
                "ltr_top1_flipped": bool(ltr_st.get("top1_flipped")),
                "cons_top1_changed": bool(cons_st.get("top1_changed")),
                "cons_boost": float(cons_st.get("boost") or 0.0),
                "vp_top1_flipped": bool(vp_st.get("top1_flipped")),
                "ltr_features_gt": (diag.get("candidate_ltr_features") or {}).get(gt_vid, {}),
                "ltr_features_pre_top1": (diag.get("candidate_ltr_features") or {}).get(pre_ids[0], {}) if pre_ids else {},
            })

        if (idx_q + 1) % 50 == 0 or (idx_q + 1) == len(queries):
            h1 = sum(1 for r in final_ranks if r == 1) / len(final_ranks)
            print(f"  [diag pass {idx_q+1}/{len(queries)}] Hit@1={h1*100:.2f}% | avg_lat={np.mean(lats_ms):.1f}ms", flush=True)

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    return {
        "preds_by_qid": preds_by_qid,
        "gv_preds_by_qid": gv_preds_by_qid,
        "final_ranks": final_ranks,
        "vis_ranks": vis_ranks,
        "pre_rerank_ranks": pre_rerank_ranks,
        "latency": _latency_summary(lats_ms),
        "resources": {
            "peak_ram_rss_mb": _ram_rss_mb(),
            "peak_vram_allocated_mb": peak_alloc,
            "peak_vram_reserved_mb": peak_res,
        },
        "naive_overwritten_200": int(naive_overwritten_200),
        "naive_overwritten_slice": int(naive_overwritten_slice),
        "captured_vlm": captured_vlm,
        "stage_logs": stage_logs,
        "stage1_cands_by_qid": stage1_cands_by_qid,
        "ranked_top20_by_qid": ranked_top20_by_qid,
    }


def _decompose_full_chain_errors(
    queries: Sequence[dict[str, Any]],
    preds_by_qid: Mapping[str, Any],
    stage1_cands_by_qid: Mapping[str, Sequence[str]],
    *,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    counts = {
        "full_chain_hit_top1": 0,
        "same_video_wrong_boundaries": 0,
        "wrong_top1_in_stage1_pool": 0,
        "candidate_miss_stage1": 0,
    }
    by_len_ge4 = {"total": 0, "hit1": 0, "same_vid_bad_bounds": 0, "wrong_top1": 0}
    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        gt_events = list(q.get("events") or [])
        op = _extract_gt_strict_order_pairs(gt_events, explicit_pairs=q.get("order_pairs"))
        cands = list((preds_by_qid.get(qid) or {}).get("top_k_results") or [])
        top1_vid = str(cands[0]["video_id"]) if cands else ""
        pool = list(stage1_cands_by_qid.get(qid) or [])
        is_ge4 = len(gt_events) >= 4
        if is_ge4:
            by_len_ge4["total"] += 1
        if top1_vid == gt_vid:
            ok, _, _ = _check_candidate_full_chain(
                gt_events, op, cands[0].get("event_spans") or (), tiou_threshold=tiou_threshold
            )
            if ok:
                counts["full_chain_hit_top1"] += 1
                if is_ge4:
                    by_len_ge4["hit1"] += 1
            else:
                counts["same_video_wrong_boundaries"] += 1
                if is_ge4:
                    by_len_ge4["same_vid_bad_bounds"] += 1
        elif gt_vid in pool:
            counts["wrong_top1_in_stage1_pool"] += 1
            if is_ge4:
                by_len_ge4["wrong_top1"] += 1
        else:
            counts["candidate_miss_stage1"] += 1
            if is_ge4:
                by_len_ge4["wrong_top1"] += 1
    return {"overall": counts, "ge4": by_len_ge4}


def _evaluate_3backbone_precomputed(
    an_queries: Sequence[dict[str, Any]],
    store_48: Mapping[str, Any],
    dense_128: Mapping[str, Any] | None,
    grounder: JointMultiEventGrounder,
    locked_cfg: Mapping[str, Any],
    candidate_pool_by_qid: Mapping[str, Sequence[str]],
    indexed_vids: set[str],
    *,
    rerank_by_dp_score: bool = False,
) -> dict[str, Any]:
    """Localize `Rules Sentence-Aligned` clauses using precomputed 3-backbone shards + Grounder v2."""
    fdata48 = store_48["frame_data"]
    tmap = store_48["text_str_to_idx"]
    tvecs = store_48["text_vecs"]
    exact_norm, pairs = _build_norm_vocab_lookup(tmap)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    preds_by_qid: dict[str, Any] = {}
    gv_preds_by_qid: dict[str, Any] = {}
    lats_ms: list[float] = []
    used_128 = 0
    fallback_48 = 0
    missing_clause_text = 0

    for q in an_queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        evs = decompose_query_event_chain(str(q["query_text"]))
        cids = [str(ev.clause_id) for ev in evs]
        etxts = [str(ev.text) for ev in evs]
        t_idxs: list[int] = []
        for et in etxts:
            ti = _resolve_vocab_idx(et, tmap, exact_norm, pairs)
            if ti is None:
                missing_clause_text += 1
                ti = 0
            t_idxs.append(ti)

        pool = list(candidate_pool_by_qid.get(qid) or [])
        cand_vids = list(dict.fromkeys([*pool[:5], gt_vid] if gt_vid not in pool[:5] else pool[:5]))

        _sync_cuda()
        t0 = time.perf_counter()
        localized_map: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        for vid in cand_vids:
            fkey = f"full::{vid}"
            fd = None
            if dense_128 is not None and fkey in dense_128:
                fd = dense_128[fkey]
                if vid == (pool[0] if pool else gt_vid):
                    used_128 += 1
            else:
                fd = fdata48.get(fkey)
                if dense_128 is not None and vid == (pool[0] if pool else gt_vid):
                    fallback_48 += 1
            if fd is None:
                continue
            ts = fd["pts_sec"].astype(np.float64)
            ords = fd["ordinals"].tolist()
            dur = max(float(fd.get("duration", 0.0)), float(ts[-1]) if len(ts) else 1.0)
            curves = {}
            embs = {}
            for b in ("pe_bigg", "pe_l", "sig400"):
                mat = np.zeros((len(t_idxs), len(ts)), dtype=np.float32)
                for i, ti in enumerate(t_idxs):
                    mat[i] = fd[b] @ tvecs[b][ti]
                curves[b] = mat
                embs[b] = fd[b]
            res = grounder.localize(
                ts,
                dur,
                curves,
                clause_ids=cids,
                clause_texts=etxts,
                frame_ordinals=ords,
                frame_embeddings_by_backbone=embs,
                **locked_cfg,
            )
            if res is not None:
                localized_map[vid] = (float(res.total_score), list(res.to_dict_list()))
            else:
                localized_map[vid] = (-1e9, [])
        _sync_cuda()
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

        ordered_pool = list(pool)
        if rerank_by_dp_score and len(pool) >= 2:
            head = sorted(pool[:5], key=lambda v: (-localized_map.get(v, (-1e9, []))[0], pool.index(v)))
            ordered_pool = head + pool[5:]

        preds_by_qid[qid] = {
            "top_k_results": [
                {"video_id": v, "event_spans": localized_map.get(v, (0.0, []))[1]}
                for v in ordered_pool[:20]
            ],
            "ranked_video_ids": ordered_pool[:20],
        }
        gv_preds_by_qid[qid] = {
            "top_k_results": [
                {"video_id": gt_vid, "event_spans": localized_map.get(gt_vid, (0.0, []))[1]}
            ],
            "ranked_video_ids": [gt_vid],
        }

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    ge4_queries = [q for q in an_queries if len(q.get("events", [])) >= 4]
    fc = evaluate_activitynet_full_chain(
        an_queries,
        preds_by_qid,
        indexed_video_ids=indexed_vids,
        given_video_predictions_by_qid=gv_preds_by_qid,
        tiou_threshold=0.5,
    )
    fc.pop("per_query_hits", None)
    fc_ge4 = evaluate_activitynet_full_chain(
        ge4_queries,
        preds_by_qid,
        indexed_video_ids=indexed_vids,
        given_video_predictions_by_qid=gv_preds_by_qid,
        tiou_threshold=0.5,
    )
    gv_ge4_rate = round(float(fc_ge4["given_video_full_chain_hit_at_1"]), 4)
    return {
        "full_chain_localization": fc,
        "given_video_ge4_hit_at_1": gv_ge4_rate,
        "latency": _latency_summary(lats_ms),
        "resources": {"peak_vram_allocated_mb": peak_alloc, "peak_vram_reserved_mb": peak_res},
        "used_dense128_top1": used_128,
        "fallback_48_top1": fallback_48,
        "missing_clause_text": missing_clause_text,
        "preds_by_qid": preds_by_qid,
    }


def _flip_summary(logs: Sequence[Mapping[str, Any]], k_from: str, k_to: str) -> dict[str, Any]:
    r2w = []
    w2r = []
    kept_r = 0
    for row in logs:
        a = row.get(k_from) == 1
        b = row.get(k_to) == 1
        if a and b:
            kept_r += 1
        elif a and not b:
            r2w.append({
                "query_id": row["query_id"],
                "gt_vid": row["gt_vid"],
                "from_rank": row.get(k_from),
                "to_rank": row.get(k_to),
                "from_top1": row.get("vis_top1") if k_from == "vis_rank" else row.get("pre_top1"),
                "to_top1": row.get("pre_top1") if k_to == "pre_rank" else row.get("final_top1"),
                "ltr_top1_flipped": row.get("ltr_top1_flipped"),
                "cons_top1_changed": row.get("cons_top1_changed"),
                "cons_boost": row.get("cons_boost"),
                "vp_top1_flipped": row.get("vp_top1_flipped"),
                "gt_bf_vis": row.get("gt_bf_vis"),
                "gt_before_rerank": row.get("gt_before_rerank"),
                "gt_after_rerank": row.get("gt_after_rerank"),
            })
        elif (not a) and b:
            w2r.append({
                "query_id": row["query_id"],
                "gt_vid": row["gt_vid"],
                "from_rank": row.get(k_from),
                "to_rank": row.get(k_to),
                "ltr_top1_flipped": row.get("ltr_top1_flipped"),
                "cons_top1_changed": row.get("cons_top1_changed"),
                "vp_top1_flipped": row.get("vp_top1_flipped"),
            })
    return {
        "from_hit1": sum(1 for r in logs if r.get(k_from) == 1),
        "to_hit1": sum(1 for r in logs if r.get(k_to) == 1),
        "right_to_wrong_count": len(r2w),
        "wrong_to_right_count": len(w2r),
        "right_to_wrong": r2w,
        "wrong_to_right": w2r,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostics 1-5 for Full-Chain Hit@1 upgrade")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--llm-cache-path", type=Path, default=Path("data/cache/query_plans/qwen25_1_5b_tune_aligned_v2.jsonl"))
    parser.add_argument("--vlm-cache-path", type=Path, default=Path("data/cache/vlm_3b_nf4_tune_cache.jsonl"))
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/full_chain_diag_20261128"))
    parser.add_argument("--vlm-slice", type=int, default=30)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    indexed_vids, vid_paths_all, keyframes_all = _load_db_assets(db_path, faiss_path)
    an_queries, _ = _load_tune_queries(args.split_manifest, indexed_vids=indexed_vids)
    print(f"[Diag] Loaded {len(an_queries)} ActivityNet Tune queries across {len(indexed_vids)} DB videos", flush=True)

    # ------------------------------------------------------------------
    # Pass 1: LLM Chunking + M=48 (for Diag 1 & Diag 5 & fixed Phase C)
    # ------------------------------------------------------------------
    p_llm_cache = args.out_dir / "preds_llm_m48.json"
    p_diag1 = args.out_dir / "diag1.json"
    if p_llm_cache.is_file() and p_diag1.is_file():
        print("[Pass 1 & Diag 1] Reusing existing preds_llm_m48.json & diag1.json...", flush=True)
        llm_blob = json.loads(p_llm_cache.read_text(encoding="utf-8"))
        llm_preds_by_qid = llm_blob["preds"]
        llm_gv_by_qid = llm_blob["gv"]
        llm_ranked_top20_by_qid = {
            str(q["query_id"]): list((llm_preds_by_qid.get(str(q["query_id"])) or {}).get("ranked_video_ids") or [])
            for q in an_queries
        }
        llm_final_ranks = [
            (llm_ranked_top20_by_qid[str(q["query_id"])].index(str(q["video_id"])) + 1)
            if str(q["video_id"]) in llm_ranked_top20_by_qid[str(q["query_id"])]
            else None
            for q in an_queries
        ]
        fc_llm_all = evaluate_activitynet_full_chain(
            an_queries,
            llm_preds_by_qid,
            indexed_video_ids=indexed_vids,
            given_video_predictions_by_qid=llm_gv_by_qid,
            tiou_threshold=0.5,
        )
        fc_llm_hits = fc_llm_all.pop("per_query_hits", [])
        diag1 = json.loads(p_diag1.read_text(encoding="utf-8"))
    else:
        print("[Pass 1] Qwen2.5-1.5B Aligned v2 (cached) + M=48...", flush=True)
        with UnifiedMultimodalSearchPipeline(
            db_path=db_path,
            faiss_path=faiss_path,
            device="auto",
            use_disk_cache=False,
            query_plan_cache=args.llm_cache_path,
            query_plan_revision="qwen2.5-1.5b-instruct",
            query_plan_prompt_version="event-chunk-aligned-v2",
            vlm_rerank_enabled=False,
            enable_grounder_v2=True,
        ) as pipe_llm:
            llm_res = _run_pipeline_collect(pipe_llm, an_queries, capture_vlm_slice=int(args.vlm_slice), run_given_video=True)
        _free_cuda()

        llm_preds_by_qid = llm_res["preds_by_qid"]
        llm_gv_by_qid = llm_res["gv_preds_by_qid"]
        llm_ranked_top20_by_qid = llm_res["ranked_top20_by_qid"]
        llm_final_ranks = llm_res["final_ranks"]
        p_llm_cache.write_text(json.dumps({"preds": llm_preds_by_qid, "gv": llm_gv_by_qid}), encoding="utf-8")
        fc_llm_all = evaluate_activitynet_full_chain(
            an_queries,
            llm_preds_by_qid,
            indexed_video_ids=indexed_vids,
            given_video_predictions_by_qid=llm_gv_by_qid,
            tiou_threshold=0.5,
        )
        fc_llm_hits = fc_llm_all.pop("per_query_hits", [])

        # Diag 1: Fixed Phase C VLM Reranker on 30q
        vlm_cap = llm_res["captured_vlm"]
        vlm_sub_qs = [c["query"] for c in vlm_cap]
        vlm_pre_preds = {
            str(c["query"]["query_id"]): {
                "top_k_results": [{"video_id": v, "event_spans": c["spans_by_vid"].get(v, [])} for v, _ in c["ordered_vid_scores"]],
                "ranked_video_ids": [v for v, _ in c["ordered_vid_scores"]],
            }
            for c in vlm_cap
        }
        vlm_slice_ref = {str(q["query_id"]): llm_preds_by_qid[str(q["query_id"])] for q in vlm_sub_qs}
        fc_vlm_pre = evaluate_activitynet_full_chain(vlm_sub_qs, vlm_pre_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_vlm_pre.pop("per_query_hits", None)
        fc_vlm_ref = evaluate_activitynet_full_chain(vlm_sub_qs, vlm_slice_ref, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_vlm_ref.pop("per_query_hits", None)
        pre_vlm_parity_ok = (abs(fc_vlm_pre["full_chain_hit_at_1"] - fc_vlm_ref["full_chain_hit_at_1"]) < 1e-9) and (
            vlm_pre_preds == vlm_slice_ref
        )

        print(f"[Diag 1] Running Qwen2.5-VL-3B NF4 SOLO on fixed N={len(vlm_cap)} (parity_ok={pre_vlm_parity_ok})...", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        vlm = Qwen25VLReranker(
            enabled=True,
            quant="nf4_4bit",
            device="cuda" if torch.cuda.is_available() else "cpu",
            batch_size=1,
            score_cache_path=args.vlm_cache_path,
            persist_pair_cache=False,
        )
        pre_ranks_30: list[int | None] = []
        post_ranks_30: list[int | None] = []
        vlm_post_preds: dict[str, Any] = {}
        vlm_lats_ms: list[float] = []
        search_lats_30 = [float(c["search_latency_ms"]) for c in vlm_cap]
        vlm_stats_acc = {"cache_hits": 0, "cache_misses": 0, "top1_flips": 0}
        for c in vlm_cap:
            q_rec = c["query"]
            qid = str(q_rec["query_id"])
            gt_vid = str(q_rec["video_id"])
            ord_sc = c["ordered_vid_scores"]
            pre_ord = [v for v, _ in ord_sc]
            pre_ranks_30.append((pre_ord.index(gt_vid) + 1) if gt_vid in pre_ord else None)
            tk_c = pre_ord[: max(2, int(vlm.fusion_config.top_k_rerank))]
            _sync_cuda()
            t0_v = time.perf_counter()
            post_ord, v_st = vlm.rerank_video_scores(
                str(q_rec["query_text"]),
                ord_sc,
                {v: vid_paths_all[v] for v in tk_c if v in vid_paths_all},
                query_id=qid,
                focus_intervals_by_id={v: c["focus_by_vid"][v] for v in tk_c if v in c["focus_by_vid"]} or None,
                keyframes_by_id={v: keyframes_all[v] for v in tk_c if v in keyframes_all} or None,
            )
            _sync_cuda()
            vlm_lats_ms.append((time.perf_counter() - t0_v) * 1000.0)
            vlm_stats_acc["cache_hits"] += int(v_st.get("cache_hits", 0))
            vlm_stats_acc["cache_misses"] += int(v_st.get("cache_misses", 0))
            if post_ord and pre_ord and post_ord[0] != pre_ord[0]:
                vlm_stats_acc["top1_flips"] += 1
            post_ranks_30.append((post_ord.index(gt_vid) + 1) if gt_vid in post_ord else None)
            vlm_post_preds[qid] = {
                "top_k_results": [{"video_id": v, "event_spans": c["spans_by_vid"].get(v, [])} for v in post_ord],
                "ranked_video_ids": post_ord,
            }
        vlm_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
        vlm_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
        vlm.unload()
        _free_cuda()

        fc_vlm_post = evaluate_activitynet_full_chain(vlm_sub_qs, vlm_post_preds, indexed_video_ids=indexed_vids, tiou_threshold=0.5)
        fc_vlm_post.pop("per_query_hits", None)
        diag1 = {
            "naive_multi_window_overwritten_200q": llm_res["naive_overwritten_200"],
            "naive_multi_window_overwritten_30q": llm_res["naive_overwritten_slice"],
            "pre_vlm_parity_ok": pre_vlm_parity_ok,
            "vlm_cache_stats": vlm_stats_acc,
            "before_vlm": {
                "video_retrieval": _video_retrieval_metrics(pre_ranks_30),
                "full_chain_localization": fc_vlm_pre,
                "search_latency": _latency_summary(search_lats_30),
            },
            "after_vlm": {
                "video_retrieval": _video_retrieval_metrics(post_ranks_30),
                "full_chain_localization": fc_vlm_post,
                "vlm_rerank_latency": _latency_summary(vlm_lats_ms),
                "end_to_end_latency": _latency_summary([a + b for a, b in zip(search_lats_30, vlm_lats_ms)]),
                "resources": {"peak_vram_allocated_mb": vlm_alloc, "peak_vram_reserved_mb": vlm_res},
            },
        }
        p_diag1.write_text(json.dumps(diag1, indent=2), encoding="utf-8")
        print("[Diag 1 DONE]", json.dumps({
            "overwritten_200q": diag1["naive_multi_window_overwritten_200q"],
            "overwritten_30q": diag1["naive_multi_window_overwritten_30q"],
            "parity": pre_vlm_parity_ok,
            "pre_vid_h1": diag1["before_vlm"]["video_retrieval"]["hit_at_1"],
            "post_vid_h1": diag1["after_vlm"]["video_retrieval"]["hit_at_1"],
            "pre_fc_h1": round(fc_vlm_pre["full_chain_hit_at_1"], 4),
            "post_fc_h1": round(fc_vlm_post["full_chain_hit_at_1"], 4),
        }), flush=True)

    # ------------------------------------------------------------------
    # Pass 2: Rules Sentence-Aligned + M=48 (for Diag 2, Diag 3, Diag 4, Diag 5)
    # ------------------------------------------------------------------
    print("[Pass 2] Rules Sentence-Aligned + M=48 (collect full stage traces)...", flush=True)
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        device="auto",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_grid_m=48,
    ) as pipe_rules_48:
        rules48_res = _run_pipeline_collect(
            pipe_rules_48, an_queries, capture_vlm_slice=0, collect_stage_traces=True, run_given_video=True
        )
    _free_cuda()

    (args.out_dir / "preds_rules_m48.json").write_text(
        json.dumps({"preds": rules48_res["preds_by_qid"], "gv": rules48_res["gv_preds_by_qid"]}), encoding="utf-8"
    )
    fc_rules_48 = evaluate_activitynet_full_chain(
        an_queries,
        rules48_res["preds_by_qid"],
        indexed_video_ids=indexed_vids,
        given_video_predictions_by_qid=rules48_res["gv_preds_by_qid"],
        tiou_threshold=0.5,
    )
    fc_rules_48_hits = fc_rules_48.pop("per_query_hits", [])
    ge4_queries = [q for q in an_queries if len(q.get("events", [])) >= 4]
    fc_rules_48_ge4 = evaluate_activitynet_full_chain(
        ge4_queries,
        rules48_res["preds_by_qid"],
        indexed_video_ids=indexed_vids,
        given_video_predictions_by_qid=rules48_res["gv_preds_by_qid"],
        tiou_threshold=0.5,
    )
    gv_ge4_rate_48 = float(fc_rules_48_ge4["given_video_full_chain_hit_at_1"])

    # Diag 5: Qwen2.5-1.5B Aligned v2 vs Rules Win/Loss
    fc_win_llm, fc_loss_llm, vid_win_llm, vid_loss_llm = [], [], [], []
    for q, l_hit, r_hit in zip(an_queries, fc_llm_hits, fc_rules_48_hits):
        qid = str(q["query_id"])
        if int(l_hit) > int(r_hit):
            fc_win_llm.append(qid)
        elif int(l_hit) < int(r_hit):
            fc_loss_llm.append(qid)
        l_v1 = 1 if (llm_ranked_top20_by_qid[qid] and llm_ranked_top20_by_qid[qid][0] == str(q["video_id"])) else 0
        r_v1 = 1 if (rules48_res["ranked_top20_by_qid"][qid] and rules48_res["ranked_top20_by_qid"][qid][0] == str(q["video_id"])) else 0
        if l_v1 > r_v1:
            vid_win_llm.append(qid)
        elif l_v1 < r_v1:
            vid_loss_llm.append(qid)
    diag5 = {
        "rules": {"video": _video_retrieval_metrics(rules48_res["final_ranks"]), "full_chain": fc_rules_48},
        "qwen15b_aligned_v2": {"video": _video_retrieval_metrics(llm_final_ranks), "full_chain": fc_llm_all},
        "video_hit1_llm_wins": len(vid_win_llm),
        "video_hit1_llm_losses": len(vid_loss_llm),
        "video_win_qids": vid_win_llm,
        "video_loss_qids": vid_loss_llm,
        "full_chain_llm_wins": len(fc_win_llm),
        "full_chain_llm_losses": len(fc_loss_llm),
        "full_chain_win_qids": fc_win_llm,
        "full_chain_loss_qids": fc_loss_llm,
    }
    (args.out_dir / "diag5.json").write_text(json.dumps(diag5, indent=2), encoding="utf-8")

    # Diag 4: Stage flip log + culprit ablations
    logs = rules48_res["stage_logs"]
    flips_s1_pre = _flip_summary(logs, "vis_rank", "pre_rank")
    flips_pre_fin = _flip_summary(logs, "pre_rank", "final_rank")
    flips_s1_fin = _flip_summary(logs, "vis_rank", "final_rank")

    print("[Diag 4] Running culprit branch ablations (LTR=0, ClipCons=False)...", flush=True)
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        device="auto",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        ltr_blend_weight=0.0,
        enable_clip_consensus_boost=False,
    ) as pipe_no_ltr_cons:
        abl_no_ltr_cons = _run_pipeline_collect(pipe_no_ltr_cons, an_queries, run_given_video=False)
    _free_cuda()
    fc_abl_no_ltr_cons = evaluate_activitynet_full_chain(
        an_queries, abl_no_ltr_cons["preds_by_qid"], indexed_video_ids=indexed_vids, tiou_threshold=0.5
    )
    fc_abl_no_ltr_cons.pop("per_query_hits", None)

    diag4 = {
        "baseline_rules": {
            "stage1_visual_hit1": flips_s1_pre["from_hit1"],
            "pre_rerank_hit1": flips_s1_pre["to_hit1"],
            "final_hit1": flips_pre_fin["to_hit1"],
            "full_chain_hit1": fc_rules_48["full_chain_hit_at_1"],
        },
        "flips_stage1_to_pre_rerank": flips_s1_pre,
        "flips_pre_rerank_to_final": flips_pre_fin,
        "flips_stage1_to_final": flips_s1_fin,
        "ablation_no_ltr_and_clip_consensus": {
            "stage1_visual_hit1": sum(1 for r in abl_no_ltr_cons["vis_ranks"] if r == 1),
            "pre_rerank_hit1": sum(1 for r in abl_no_ltr_cons["pre_rerank_ranks"] if r == 1),
            "final_video_retrieval": _video_retrieval_metrics(abl_no_ltr_cons["final_ranks"]),
            "full_chain_localization": fc_abl_no_ltr_cons,
        },
    }
    (args.out_dir / "diag4.json").write_text(json.dumps(diag4, indent=2), encoding="utf-8")
    print("[Diag 4 DONE]", {
        "s1_pre_fin": (flips_s1_pre["from_hit1"], flips_s1_pre["to_hit1"], flips_pre_fin["to_hit1"]),
        "r2w_s1_pre": flips_s1_pre["right_to_wrong_count"],
        "w2r_s1_pre": flips_s1_pre["wrong_to_right_count"],
        "r2w_pre_fin": flips_pre_fin["right_to_wrong_count"],
        "w2r_pre_fin": flips_pre_fin["wrong_to_right_count"],
        "no_ltr_cons_vid_h1": diag4["ablation_no_ltr_and_clip_consensus"]["final_video_retrieval"]["hit_at_1"],
        "no_ltr_cons_fc_h1": round(fc_abl_no_ltr_cons["full_chain_hit_at_1"], 4),
    }, flush=True)

    # ------------------------------------------------------------------
    # Diag 2 & Diag 3: Precomputed 3-Backbone (M=48 vs M=128) + Local M=128
    # ------------------------------------------------------------------
    print("[Diag 2 & 3] Evaluating precomputed 3-backbone M=48 vs dense128...", flush=True)
    store_48 = _load_split_feature_store(args.work_root, "tune")
    dense_128 = _load_dense128_frame_data(args.work_root, "tune", 128)
    g_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    grounder_v2 = JointMultiEventGrounder.from_dir(args.work_root / "grounder_v2", device=g_dev)
    locked_cfg = dict(UnifiedMultimodalSearchPipeline._GROUNDER_V2_LOCKED_CFG)

    # Same candidate pool (from rules48 ranked_top20 AND Stage-1 visual pool)
    pre_3bb_48 = _evaluate_3backbone_precomputed(
        an_queries, store_48, None, grounder_v2, locked_cfg, rules48_res["ranked_top20_by_qid"], indexed_vids
    )
    pre_3bb_48_s1pool = _evaluate_3backbone_precomputed(
        an_queries, store_48, None, grounder_v2, locked_cfg, rules48_res["stage1_cands_by_qid"], indexed_vids
    )
    pre_3bb_128 = _evaluate_3backbone_precomputed(
        an_queries, store_48, dense_128, grounder_v2, locked_cfg, rules48_res["ranked_top20_by_qid"], indexed_vids
    )

    err_1bb = _decompose_full_chain_errors(an_queries, rules48_res["preds_by_qid"], rules48_res["stage1_cands_by_qid"])
    err_3bb = _decompose_full_chain_errors(an_queries, pre_3bb_48["preds_by_qid"], rules48_res["stage1_cands_by_qid"])
    err_3bb_s1 = _decompose_full_chain_errors(an_queries, pre_3bb_48_s1pool["preds_by_qid"], rules48_res["stage1_cands_by_qid"])
    pre_3bb_48_s1pool.pop("preds_by_qid", None)
    print("[Diag 2 DONE]", {
        "1bb_fc": round(fc_rules_48["full_chain_hit_at_1"], 4),
        "1bb_gv": round(fc_rules_48["given_video_full_chain_hit_at_1"], 4),
        "1bb_gv_ge4": round(gv_ge4_rate_48, 4),
        "3bb_fc_final_pool": round(pre_3bb_48["full_chain_localization"]["full_chain_hit_at_1"], 4),
        "3bb_fc_s1_pool": round(pre_3bb_48_s1pool["full_chain_localization"]["full_chain_hit_at_1"], 4),
        "3bb_gv": round(pre_3bb_48["full_chain_localization"]["given_video_full_chain_hit_at_1"], 4),
        "3bb_gv_ge4": pre_3bb_48["given_video_ge4_hit_at_1"],
        "err_1bb": err_1bb["overall"],
        "err_3bb": err_3bb["overall"],
        "err_3bb_s1": err_3bb_s1["overall"],
    }, flush=True)

    del grounder_v2
    _free_cuda()

    # Local SQLite M=128
    print("[Diag 3] Running Local SQLite M=128 (Rules Sentence-Aligned)...", flush=True)
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        device="auto",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_grid_m=128,
    ) as pipe_rules_128:
        rules128_res = _run_pipeline_collect(pipe_rules_128, an_queries, run_given_video=True)
    _free_cuda()
    fc_rules_128 = evaluate_activitynet_full_chain(
        an_queries,
        rules128_res["preds_by_qid"],
        indexed_video_ids=indexed_vids,
        given_video_predictions_by_qid=rules128_res["gv_preds_by_qid"],
        tiou_threshold=0.5,
    )
    fc_rules_128.pop("per_query_hits", None)
    fc_rules_128_ge4 = evaluate_activitynet_full_chain(
        ge4_queries,
        rules128_res["preds_by_qid"],
        indexed_video_ids=indexed_vids,
        given_video_predictions_by_qid=rules128_res["gv_preds_by_qid"],
        tiou_threshold=0.5,
    )
    gv_ge4_rate_128 = float(fc_rules_128_ge4["given_video_full_chain_hit_at_1"])

    # Strip heavy per-query predictions before writing JSON
    pre_3bb_48.pop("preds_by_qid", None)
    pre_3bb_128.pop("preds_by_qid", None)

    diag2 = {
        "local_1bb_m48": {
            "full_chain_localization": fc_rules_48,
            "given_video_ge4_hit_at_1": round(gv_ge4_rate_48, 4),
            "error_decomposition": err_1bb,
        },
        "precomputed_3bb_m48_same_pool": {
            **pre_3bb_48,
            "error_decomposition": err_3bb,
        },
        "precomputed_3bb_m48_stage1_pool": {
            **pre_3bb_48_s1pool,
            "error_decomposition": err_3bb_s1,
        },
    }
    diag3 = {
        "local_1bb_m48": {
            "full_chain_localization": fc_rules_48,
            "given_video_ge4_hit_at_1": round(gv_ge4_rate_48, 4),
            "latency": rules48_res["latency"],
            "resources": rules48_res["resources"],
        },
        "local_1bb_m128": {
            "video_retrieval": _video_retrieval_metrics(rules128_res["final_ranks"]),
            "full_chain_localization": fc_rules_128,
            "given_video_ge4_hit_at_1": round(gv_ge4_rate_128, 4),
            "latency": rules128_res["latency"],
            "resources": rules128_res["resources"],
        },
        "precomputed_3bb_m48": pre_3bb_48,
        "precomputed_3bb_dense128": pre_3bb_128,
    }
    (args.out_dir / "diag2.json").write_text(json.dumps(diag2, indent=2), encoding="utf-8")
    (args.out_dir / "diag3.json").write_text(json.dumps(diag3, indent=2), encoding="utf-8")
    (args.out_dir / "diagnostics.json").write_text(
        json.dumps({"diag1": diag1, "diag2": diag2, "diag3": diag3, "diag4": diag4, "diag5": diag5}, indent=2),
        encoding="utf-8",
    )
    print("[ALL DIAGNOSTICS COMPLETE]", args.out_dir / "diagnostics.json", flush=True)


if __name__ == "__main__":
    main()
