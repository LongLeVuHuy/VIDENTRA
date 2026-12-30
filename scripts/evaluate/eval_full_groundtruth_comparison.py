"""Read-only Full Ground-Truth Evaluation & SOTA Comparison for VIDENTRA.

STRICT INVARIANTS:
- NEVER modifies any file in splits/, features/, or checkpoints/.
- Verifies SHA-256 of all split manifests before and after evaluation.
- Evaluates the frozen VLM-free Champion (vpg_sota_v4/rl + LightGBM LambdaRank + Query Bank hubness)
  across Tune (400q), Valid-Confirm (400q), Test (399q), and Merged All-Splits (1,199q / 4,877 events)
  on both GT-video galleries (200/400/1,000 videos) and full split stores (530/1,066/1,078/2,674 videos).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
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

from videntra.evaluation.chain_diagnostics import zscore_array as _zscore
from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
from videntra.ranking.fast_reranker_features import (
    BACKBONES,
    build_packed_gallery,
    extract_pool_candidate_features,
    verify_zero_overlap,
)
from videntra.evaluation.multievent_evaluator import (
    _normalize_query_prediction,
    compute_tiou,
    evaluate_activitynet_full_chain,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.ranking.fast_reranker import (
    LISTWISE_FEATURE_NAMES,
    LightGBMLambdaRankReranker,
)
from videntra.ranking.vedje_reranker import l2_normalize_np

SPLIT_FILES: tuple[str, ...] = (
    "train_clean_manifest.json",
    "tune_manifest.json",
    "valid_confirm_manifest.json",
    "test_manifest.json",
    "fresh_test_manifest.json",
)


def snapshot_split_hashes(work_root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for fn in SPLIT_FILES:
        p = work_root / "splits" / fn
        if p.exists():
            out[fn] = hashlib.sha256(p.read_bytes()).hexdigest().upper()
    return out


def _bootstrap_ci95(values: Sequence[float], seed: int = 42, n_boot: int = 2000) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def _merge_stores(work_root: Path, splits: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    merged_queries: list[dict[str, Any]] = []
    merged_fd: dict[str, Any] = {}
    tmap: dict[str, int] = {}
    tvec_chunks: dict[str, list[np.ndarray]] = {b: [] for b in BACKBONES}
    offset = 0

    for sp in splits:
        man = json.loads((work_root / "splits" / f"{sp}_manifest.json").read_text(encoding="utf-8"))
        for r in man.get("activitynet", {}).get("records", []):
            if r.get("task_kind") == "captions":
                merged_queries.append(r)
        st = _load_split_feature_store(work_root, sp)
        for k, v in st["frame_data"].items():
            vid = k[6:] if k.startswith("full::") else k
            if f"full::{vid}" not in merged_fd and vid not in merged_fd:
                merged_fd[vid] = v
        sp_tmap = st["text_str_to_idx"]
        sp_vecs = st["text_vecs"]
        n_txt = len(next(iter(sp_vecs.values())))
        for txt, idx in sp_tmap.items():
            if txt not in tmap:
                tmap[txt] = offset + int(idx)
        for b in BACKBONES:
            tvec_chunks[b].append(np.asarray(sp_vecs[b], dtype=np.float32))
        offset += n_txt

    merged_store = {
        "frame_data": merged_fd,
        "text_str_to_idx": tmap,
        "text_vecs": {b: np.vstack(tvec_chunks[b]) for b in BACKBONES},
    }
    return merged_queries, merged_store


def _evaluate_setting(
    name: str,
    queries: Sequence[dict[str, Any]],
    store: Mapping[str, Any],
    grounder: JointVPGTransformerGrounder,
    lgbm: LightGBMLambdaRankReranker,
    query_bank: Mapping[str, np.ndarray],
    *,
    gallery_filter_vids: set[str] | None = None,
    top_k_pool: int = 24,
) -> dict[str, Any]:
    if gallery_filter_vids is not None:
        fd_filtered = {
            k: v
            for k, v in store["frame_data"].items()
            if (k[6:] if k.startswith("full::") else k) in gallery_filter_vids
        }
        eff_store = {**store, "frame_data": fd_filtered}
    else:
        eff_store = dict(store)

    packed = build_packed_gallery(eff_store, query_bank, k_hub=20, dis_tau=0.05)
    tmap = eff_store["text_str_to_idx"]
    tvecs = eff_store["text_vecs"]
    vids_gal = packed["vids"]
    reduce_starts = packed["reduce_starts"]
    idx_map = {n: i for i, n in enumerate(LISTWISE_FEATURE_NAMES)}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    s1_ranks: list[int | None] = []
    champ_ranks: list[int | None] = []
    s1_lat_ms: list[float] = []
    champ_lat_ms: list[float] = []
    champ_preds: dict[str, Any] = {}
    gv_preds: dict[str, Any] = {}

    for qi, q in enumerate(queries, start=1):
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: l2_normalize_np(tvecs[b][t_idxs]) for b in BACKBONES}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Stage-1 3-BB dense similarity over full gallery
        n_rows = int(packed["frames"]["pe_bigg"].shape[0])
        s_sum = np.zeros((n_rows, len(etxts)), dtype=np.float32)
        for b in BACKBONES:
            s_sum += packed["frames"][b] @ cl_embs[b].T
        s_mean = s_sum / 3.0
        vid_cl_max = np.maximum.reduceat(s_mean, reduce_starts, axis=0)
        s1_scores = 0.70 * vid_cl_max.mean(axis=1) + 0.30 * vid_cl_max.min(axis=1)

        order_all = np.argsort(-s1_scores, kind="mergesort")
        top20_s1 = [vids_gal[int(i)] for i in order_all[:20]]
        s1_ranks.append(top20_s1.index(gt_vid) + 1 if gt_vid in top20_s1 else None)

        top_idx = order_all[: int(top_k_pool)]
        cand_vids = [vids_gal[int(i)] for i in top_idx]
        cand_scores = [float(s1_scores[int(i)]) for i in top_idx]
        t_s1_end = time.perf_counter()
        s1_lat_ms.append((t_s1_end - t0) * 1000.0)

        # VPG grounder batch on Top-24 candidates
        g_items: list[dict[str, Any]] = []
        for vid in cand_vids:
            fd = eff_store["frame_data"].get(f"full::{vid}") or eff_store["frame_data"].get(vid)
            ts_np = np.asarray(fd["pts_sec"], dtype=np.float64)
            dur_v = max(1.0, float(fd.get("duration", 0.0)), float(ts_np[-1]))
            g_items.append({
                "timestamps_sec": ts_np,
                "duration_sec": dur_v,
                "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONES if b in fd},
                "frame_ordinals": fd["ordinals"].tolist() if "ordinals" in fd else list(range(len(ts_np))),
            })
        extras: list[dict[str, float]] = []
        g_outs = grounder.localize_batch_with_signals(
            g_items,
            cl_embs,
            clause_ids=cids,
            clause_texts=etxts,
            relations_to_prev=rels,
            extra_signals_out=extras,
        )

        # Extract non-GT pool features + LightGBM LambdaRank score
        pool_mat = extract_pool_candidate_features(
            cand_vids=cand_vids,
            base_scores=cand_scores,
            clause_embs=cl_embs,
            rels=rels,
            packed=packed,
            store=eff_store,
            grounder=None,
            cids=cids,
            etxts=etxts,
            narration_scores=None,
        )
        vm_col = np.array([float(o[1]) for o in g_outs], dtype=np.float32)
        sa_col = np.array([float(o[2]) for o in g_outs], dtype=np.float32)
        pool_mat[:, idx_map["vpg_match_score"]] = vm_col
        pool_mat[:, idx_map["vpg_match_z"]] = _zscore(vm_col).astype(np.float32)
        pool_mat[:, idx_map["vpg_span_align"]] = sa_col
        pool_mat[:, idx_map["vpg_span_align_z"]] = _zscore(sa_col).astype(np.float32)
        for ri, ex in enumerate(extras):
            for k_ex in (
                "abrr_sharpness",
                "seed_consensus_mean",
                "seed_consensus_min",
                "clause_min_match",
                "clause_std_match",
            ):
                pool_mat[ri, idx_map[k_ex]] = float(ex.get(k_ex, 0.0))

        fr_scores = lgbm.predict_pool(pool_mat)
        order_pool = np.argsort(-fr_scores, kind="mergesort")
        reranked_vids = [cand_vids[int(i)] for i in order_pool]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        champ_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        champ_ranks.append(reranked_vids[:20].index(gt_vid) + 1 if gt_vid in reranked_vids[:20] else None)

        spans_by_vid = {
            vid: [dict(sp.to_dict()) for sp in res_v.spans]
            for vid, (res_v, _vm, _sa) in zip(cand_vids, g_outs)
        }
        champ_preds[qid] = {
            "ranked_video_ids": reranked_vids[:20],
            "top_k_results": [
                {
                    "video_id": v,
                    "ranking_score": float(fr_scores[cand_vids.index(v)]),
                    "event_spans": spans_by_vid[v],
                }
                for v in reranked_vids[:10]
            ],
        }

        if gt_vid in spans_by_vid:
            gv_sp = spans_by_vid[gt_vid]
        else:
            fd_gt = eff_store["frame_data"].get(f"full::{gt_vid}") or eff_store["frame_data"].get(gt_vid)
            ts_gt = np.asarray(fd_gt["pts_sec"], dtype=np.float64)
            dur_gt = max(1.0, float(fd_gt.get("duration", 0.0)), float(ts_gt[-1]))
            res_gt, _, _ = grounder.localize_with_signals(
                ts_gt,
                dur_gt,
                {b: fd_gt[b] for b in BACKBONES},
                cl_embs,
                clause_ids=cids,
                clause_texts=etxts,
                relations_to_prev=rels,
                frame_ordinals=fd_gt["ordinals"].tolist() if "ordinals" in fd_gt else None,
            )
            gv_sp = [dict(sp.to_dict()) for sp in res_gt.spans]
        gv_preds[qid] = {"ranked_video_ids": [gt_vid], "top_k_results": [{"video_id": gt_vid, "event_spans": gv_sp}]}

        if qi % 200 == 0 or qi == len(queries):
            print(f"  [{name}] {qi}/{len(queries)}", flush=True)

    peak_vram_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_vram_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0

    def _ret_summary(ranks: Sequence[int | None]) -> dict[str, Any]:
        h1 = [1.0 if r == 1 else 0.0 for r in ranks]
        h5 = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]
        h10 = [1.0 if (r is not None and r <= 10) else 0.0 for r in ranks]
        r20 = [1.0 if (r is not None and r <= 20) else 0.0 for r in ranks]
        mrr20 = [1.0 / r if (r is not None and r <= 20) else 0.0 for r in ranks]
        ndcg10 = [1.0 / math.log2(r + 1.0) if (r is not None and r <= 10) else 0.0 for r in ranks]
        finite_r = [float(r) for r in ranks if r is not None]
        return {
            "r_at_1": round(float(np.mean(h1)), 4),
            "r_at_1_ci95": _bootstrap_ci95(h1),
            "r_at_5": round(float(np.mean(h5)), 4),
            "r_at_10": round(float(np.mean(h10)), 4),
            "r_at_20": round(float(np.mean(r20)), 4),
            "mrr_at_20": round(float(np.mean(mrr20)), 4),
            "ndcg_at_10": round(float(np.mean(ndcg10)), 4),
            "medr": round(float(np.median(finite_r)), 2) if finite_r else None,
        }

    # Evaluate temporal grounding across thresholds + exact event mIoU
    eval_03 = evaluate_activitynet_full_chain(queries, champ_preds, given_video_predictions_by_qid=gv_preds, tiou_threshold=0.3)
    eval_05 = evaluate_activitynet_full_chain(queries, champ_preds, given_video_predictions_by_qid=gv_preds, tiou_threshold=0.5)
    eval_07 = evaluate_activitynet_full_chain(queries, champ_preds, given_video_predictions_by_qid=gv_preds, tiou_threshold=0.7)

    e2e_tious: list[float] = []
    e2e_hit1_tious: list[float] = []
    gv_tious: list[float] = []
    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        gt_evs = q.get("events", [])
        cands, _ = _normalize_query_prediction(champ_preds.get(qid))
        top1 = cands[0] if cands else {}
        is_hit1 = str(top1.get("video_id") or "") == gt_vid
        sp_map = {str(sp.get("clause_id") or ""): sp for sp in (top1.get("event_spans") or [])}
        for ev in gt_evs:
            cid = str(ev["clause_id"])
            if not is_hit1:
                e2e_tious.append(0.0)
            else:
                sp = sp_map.get(cid)
                tiou = 0.0 if (sp is None or sp.get("status") == "missing") else compute_tiou(sp["start_sec"], sp["end_sec"], ev["start_sec"], ev["end_sec"])
                e2e_tious.append(tiou)
                e2e_hit1_tious.append(tiou)

        gv_cands, _ = _normalize_query_prediction(gv_preds.get(qid))
        gv_top = gv_cands[0] if gv_cands else {}
        gv_map = {str(sp.get("clause_id") or ""): sp for sp in (gv_top.get("event_spans") or [])}
        for ev in gt_evs:
            cid = str(ev["clause_id"])
            sp = gv_map.get(cid)
            tiou = 0.0 if (sp is None or sp.get("status") == "missing") else compute_tiou(sp["start_sec"], sp["end_sec"], ev["start_sec"], ev["end_sec"])
            gv_tious.append(tiou)

    lat_arr = np.asarray(champ_lat_ms, dtype=np.float64)
    return {
        "name": name,
        "num_queries": len(queries),
        "num_events": len(e2e_tious),
        "gallery_videos": len(vids_gal),
        "stage1_baseline": _ret_summary(s1_ranks),
        "champion_retrieval": _ret_summary(champ_ranks),
        "grounding": {
            "e2e_mean_tiou": round(float(np.mean(e2e_tious)), 4),
            "e2e_mean_tiou_on_hit1": round(float(np.mean(e2e_hit1_tious)), 4) if e2e_hit1_tious else 0.0,
            "gv_mean_tiou": round(float(np.mean(gv_tious)), 4),
            "e2e_r1_03": round(float(eval_03["per_event_tiou_05_rate"]), 4),
            "e2e_r1_05": round(float(eval_05["per_event_tiou_05_rate"]), 4),
            "e2e_r1_07": round(float(eval_07["per_event_tiou_05_rate"]), 4),
            "gv_r1_03": round(float(np.mean([1.0 if x >= 0.3 else 0.0 for x in gv_tious])), 4),
            "gv_r1_05": round(float(np.mean([1.0 if x >= 0.5 else 0.0 for x in gv_tious])), 4),
            "gv_r1_07": round(float(np.mean([1.0 if x >= 0.7 else 0.0 for x in gv_tious])), 4),
            "e2e_full_chain_hit1_03": round(float(eval_03["full_chain_hit_at_1"]), 4),
            "e2e_full_chain_hit1_05": round(float(eval_05["full_chain_hit_at_1"]), 4),
            "e2e_full_chain_hit1_07": round(float(eval_07["full_chain_hit_at_1"]), 4),
            "gv_full_chain_hit1_05": round(float(eval_05["given_video_full_chain_hit_at_1"]), 4),
        },
        "latency": {
            "stage1_median_ms": round(float(np.median(s1_lat_ms)), 2),
            "median_ms": round(float(np.median(lat_arr)), 2),
            "mean_ms": round(float(np.mean(lat_arr)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "peak_vram_alloc_mib": peak_vram_alloc,
            "peak_vram_res_mib": peak_vram_res,
        },
    }


def _pct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only Full Ground-Truth & SOTA Comparison for VIDENTRA.")
    ap.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    ap.add_argument("--grounder-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/vpg_sota_v4/rl"))
    ap.add_argument("--lgbm-path", type=Path, default=Path("work/activitynet_videocomp_20261124/fast_rerankers/lgbm_lambdarank.txt"))
    ap.add_argument("--query-bank", type=Path, default=Path("work/activitynet_videocomp_20261124/query_bank_train_clean.npz"))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out-json", type=Path, default=Path("benchmark/full_groundtruth_and_sota_comparison_20261205.json"))
    ap.add_argument("--out-md", type=Path, default=Path("benchmark/full_groundtruth_and_sota_comparison_20261205.md"))
    args = ap.parse_args()

    work_root = args.work_root
    hashes_before = snapshot_split_hashes(work_root)
    verify_zero_overlap(work_root)

    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    qb_npz = np.load(str(args.query_bank), allow_pickle=False)
    query_bank = {k: qb_npz[k] for k in qb_npz.files}
    lgbm = LightGBMLambdaRankReranker.load(args.lgbm_path)
    grounder = JointVPGTransformerGrounder.from_dirs(
        [args.grounder_dir],
        device=dev,
        apply_order_projection=True,
        span2d_mode="off",
        span2d_blend=1.0,
    )

    results: dict[str, Any] = {}
    for sp in ("tune", "valid_confirm", "test"):
        man = json.loads((work_root / "splits" / f"{sp}_manifest.json").read_text(encoding="utf-8"))
        queries = [r for r in man.get("activitynet", {}).get("records", []) if r.get("task_kind") == "captions"]
        gt_vids = {str(q["video_id"]) for q in queries}
        store = _load_split_feature_store(work_root, sp)

        results[f"{sp}_gt_only"] = _evaluate_setting(f"{sp}_gt_only", queries, store, grounder, lgbm, query_bank, gallery_filter_vids=gt_vids)
        results[f"{sp}_full_store"] = _evaluate_setting(f"{sp}_full_store", queries, store, grounder, lgbm, query_bank, gallery_filter_vids=None)
        del store
        gc.collect()

    merged_queries, merged_store = _merge_stores(work_root, ("tune", "valid_confirm", "test"))
    merged_gt_vids = {str(q["video_id"]) for q in merged_queries}
    results["merged_all_gt_only"] = _evaluate_setting("merged_all_gt_only", merged_queries, merged_store, grounder, lgbm, query_bank, gallery_filter_vids=merged_gt_vids)
    results["merged_all_full_store"] = _evaluate_setting("merged_all_full_store", merged_queries, merged_store, grounder, lgbm, query_bank, gallery_filter_vids=None)

    hashes_after = snapshot_split_hashes(work_root)
    if hashes_before != hashes_after:
        raise RuntimeError("Split manifest integrity check FAILED: hashes changed!")

    payload = {
        "date": "2026-12-05",
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "champion_config": {
            "stage1": "SigLIP2-SO400M + PE-Core-bigG-448 + PE-Core-L-336 (48f)",
            "reranker": "LightGBM LambdaRank (31 listwise features, trained on train_clean 2,400 videos)",
            "grounder": "CrossModalVPGTransformer vpg_sota_v4/rl (span2d=off)",
            "vlm": "Off (VLM-Free)",
            "offline_narrations": "Off (uniform zero-leakage eval across Tune/Valid-Confirm/Test)",
        },
        "split_integrity_sha256_verified": True,
        "split_hashes": hashes_after,
        "videntra_splits": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build clean Markdown report with Vietnamese narrative + SOTA comparison tables
    md_lines = [
        "# Đánh Giá Toàn Bộ Ground Truth & Đối Chứng Với Các Hệ Thống Cùng Dataset (ActivityNet Captions)",
        "",
        f"- **Phần cứng đo thực tế:** `{payload['hardware']}`",
        "- **Cấu hình Champion mặc định:** `SigLIP2 + Multi-Backbone (3-BB) + LightGBM LambdaRank + Grounder v4 RL` (`span2d=off`, `VLM tắt`)",
        "- **Kiểm chứng toàn vẹn tệp chia dữ liệu (`SHA-256` trước và sau khi chạy khớp 100%):** Không chỉnh sửa bất kỳ tệp nào trong `train_clean`, `tune`, `valid_confirm`, `test`, `fresh_test`.",
        "",
        "## 1. Kết Quả VIDENTRA Trên Toàn Bộ Các Phân Vùng Ground Truth (1,199 Queries / 4,877 Events)",
        "",
        "| Phương pháp / Phân vùng đánh giá | Queries | Events | Gallery Videos | Stage-1 R@1 | Champion R@1 (95% CI) | R@5 | R@10 | MedR | E2E mIoU | Given-Video mIoU | GV R1@0.3 | GV R1@0.5 | GV R1@0.7 | Full-Chain@1 (0.5) | Latency Median |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    nice_names = {
        "tune_gt_only": "VIDENTRA Champion — Tune (400q / GT gallery)",
        "tune_full_store": "VIDENTRA Champion — Tune (400q / full store)",
        "valid_confirm_gt_only": "VIDENTRA Champion — Valid-Confirm Độc Lập (400q / GT gallery)",
        "valid_confirm_full_store": "VIDENTRA Champion — Valid-Confirm Độc Lập (400q / full store)",
        "test_gt_only": "VIDENTRA Champion — Test Niêm Phong (399q / GT gallery)",
        "test_full_store": "VIDENTRA Champion — Test Niêm Phong (399q / full store)",
        "merged_all_gt_only": "VIDENTRA Champion — Toàn Bộ 3 Tập Gộp (1,199q / 1,000 GT videos)",
        "merged_all_full_store": "VIDENTRA Champion — Toàn Bộ 3 Tập Gộp (1,199q / 2,674 videos)",
    }
    for key in (
        "tune_gt_only",
        "tune_full_store",
        "valid_confirm_gt_only",
        "valid_confirm_full_store",
        "test_gt_only",
        "test_full_store",
        "merged_all_gt_only",
        "merged_all_full_store",
    ):
        r = results[key]
        cr = r["champion_retrieval"]
        s1 = r["stage1_baseline"]
        gr = r["grounding"]
        lt = r["latency"]
        ci = cr["r_at_1_ci95"]
        md_lines.append(
            f"| {nice_names[key]} | {r['num_queries']} | {r['num_events']} | {r['gallery_videos']} | "
            f"{_pct(s1['r_at_1'])} | **{_pct(cr['r_at_1'])}** `[{_pct(ci[0])}, {_pct(ci[1])}]` | "
            f"{_pct(cr['r_at_5'])} | {_pct(cr['r_at_10'])} | {cr['medr']} | "
            f"{_pct(gr['e2e_mean_tiou'])} | **{_pct(gr['gv_mean_tiou'])}** | "
            f"{_pct(gr['gv_r1_03'])} | **{_pct(gr['gv_r1_05'])}** | **{_pct(gr['gv_r1_07'])}** | "
            f"{_pct(gr['e2e_full_chain_hit1_05'])} | {lt['median_ms']} ms |"
        )

    md_lines.extend([
        "",
        "## 2. So Sánh Với Các Hệ Thống Video Paragraph Grounding Trên ActivityNet Captions",
        "",
        "> Lưu ý phương pháp luận: Các bài báo chuẩn (`3D-TPN`, `DepNet`, `PRVG`, `SVPTR`, `HSCNet`, `DMR-JRG`) báo cáo **Given-Video** (đã cho sẵn đúng video) trên toàn bộ `val_2` (~4.885 video) dùng đặc trưng C3D/I3D hoặc ResNet/CLIP, còn `DMR-JRG` được nhóm tái hiện sạch trên cùng `train_clean+ext` (`9,207` video) và chấm trên `Valid-Confirm 400q`. VIDENTRA được huấn luyện trên `train_clean+ext` (`9,207` video) dùng bộ 3 backbone `SigLIP2 + PE-Core-bigG + PE-Core-L`.",
        "",
        "| Phương pháp | Thiết lập / Tập chấm | Đặc trưng hình ảnh | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | Nguồn |",
        "|---|---|---|---:|---:|---:|---:|---|",
        "| `3D-TPN` *(Baseline)* | Given-Video, `val_2` (FS) | C3D | 67.56% | 51.49% | 30.92% | — | HSCNet / arXiv |",
        "| `DepNet` *(AAAI 2021)* | Given-Video, `val_2` (FS) | C3D | 72.81% | 55.91% | 33.46% | — | HSCNet / arXiv |",
        "| `PRVG` *(CVPR 2022)* | Given-Video, `val_2` (FS) | C3D | 78.27% | 61.15% | 37.83% | 55.62% | arXiv:2204.03940 |",
        "| `SVPTR` *(CVPR 2023)* | Given-Video, `val_2` (FS) | C3D | 78.07% | 61.70% | 38.36% | 55.91% | CVPR 2023 |",
        "| `HSCNet` *(CVPR 2024 / arXiv)* | Given-Video, `val_2` (FS) | C3D + I3D / Multi-level | 81.89% | 66.57% | 44.03% | 59.71% | HSCNet paper |",
        "| `DMR-JRG` *(tái hiện sạch 9.207 video)* | Given-Video, `Valid-Confirm 400q` | C3D + GloVe | — | 12.46% | — | — | `benchmark/dmr_jrg_vs_videntra_comparison_20261202.md` |",
    ])
    vc_g = results["valid_confirm_gt_only"]["grounding"]
    ts_g = results["test_gt_only"]["grounding"]
    mg_g = results["merged_all_gt_only"]["grounding"]
    md_lines.extend([
        f"| **VIDENTRA Champion (`Valid-Confirm 400q`)** | Given-Video (400q / 1,702 events) | 3-BB (`SigLIP2+PE-bigG+PE-L`) | **{_pct(vc_g['gv_r1_03'])}** | **{_pct(vc_g['gv_r1_05'])}** | **{_pct(vc_g['gv_r1_07'])}** | **{_pct(vc_g['gv_mean_tiou'])}** | Đo trực tiếp |",
        f"| **VIDENTRA Champion (`Test 399q`)** | Given-Video (399q / 1,531 events) | 3-BB (`SigLIP2+PE-bigG+PE-L`) | **{_pct(ts_g['gv_r1_03'])}** | **{_pct(ts_g['gv_r1_05'])}** | **{_pct(ts_g['gv_r1_07'])}** | **{_pct(ts_g['gv_mean_tiou'])}** | Đo trực tiếp |",
        f"| **VIDENTRA Champion (`Full 1,199q` gộp)** | Given-Video (1,199q / 4,877 events) | 3-BB (`SigLIP2+PE-bigG+PE-L`) | **{_pct(mg_g['gv_r1_03'])}** | **{_pct(mg_g['gv_r1_05'])}** | **{_pct(mg_g['gv_r1_07'])}** | **{_pct(mg_g['gv_mean_tiou'])}** | Đo trực tiếp |",
        "",
        "## 3. So Sánh Với Các Hệ Thống Paragraph-to-Video Retrieval Trên ActivityNet Captions",
        "",
        "> Lưu ý kích thước kho (Gallery Size): Các bài báo công bố thường đo trên `val_1` (~4.917 video). VIDENTRA đo trên cả kho sạch từng phân vùng (`200`–`400` GT videos / `530`–`1,078` full store) và kho gộp toàn bộ 3 tập (`1,000` GT videos và `2,674` video mở rộng).",
        "",
        "| Phương pháp | Backbone / Quy mô | Tập / Gallery | R@1 | R@5 | R@10 | MedR |",
        "|---|---|---|---:|---:|---:|---:|",
        "| `CLIP4Clip` *(mean / seqTransf, Fine-tuned)* | CLIP ViT-B/32 | `val_1` (~4,917 videos) | 40.5% – 43.1% | 70.5% – 73.4% | 81.2% | 2.0 |",
        "| `UMT-B` *(Zero-shot 5M)* | ViT-B/16 | `val_1` (~4,917 videos) | 28.3% | — | — | — |",
        "| `UMT-L` *(Zero-shot 25M)* | ViT-L/16 | `val_1` (~4,917 videos) | 41.9% – 42.8% | — | — | — |",
        "| `UMT-L` *(Fine-tuned)* | ViT-L/16 | `val_1` (~4,917 videos) | 66.8% | — | — | — |",
        "| `InternVideo2-1B` *(Zero-shot)* | 1.0B Video Encoder | `val_1` (~4,917 videos) | 60.4% | 83.9% | 90.8% | — |",
        "| `InternVideo2-6B` *(Zero-shot)* | 6.0B Video Encoder | `val_1` (~4,917 videos) | 63.2% | 85.6% | 92.5% | — |",
        "| `DMR-JRG` *(tái hiện sạch 9.207 video)* | C3D + GloVe | `Valid-Confirm` (400 videos) | 0.50% | 2.00% | — | — |",
    ])
    for key, label in (
        ("valid_confirm_gt_only", "VIDENTRA Champion (`Valid-Confirm 400q`)"),
        ("test_gt_only", "VIDENTRA Champion (`Test 399q`)"),
        ("merged_all_gt_only", "VIDENTRA Champion (`Full 1,199q` / 1,000 GT videos)"),
        ("merged_all_full_store", "VIDENTRA Champion (`Full 1,199q` / 2,674 videos)"),
    ):
        r = results[key]
        cr = r["champion_retrieval"]
        md_lines.append(
            f"| **{label}** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | {r['gallery_videos']} videos | **{_pct(cr['r_at_1'])}** | **{_pct(cr['r_at_5'])}** | **{_pct(cr['r_at_10'])}** | **{cr['medr']}** |"
        )

    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved full evaluation report to {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
