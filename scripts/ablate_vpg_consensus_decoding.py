"""Controlled Zero-Leakage Ablation for Co-Activation-Gated Overlap Resolution + Seed Consensus."""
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.run_activitynet_grounder_upgrade import (
    _build_or_load_tune_query_bank,
    _compute_stage1_calibrated_rankings,
    _load_locked_stage1_hparams,
)
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.localization.vpg_transformer import (
    RELATION_TO_ID,
    EventSpanPrediction,
    JointVPGTransformerGrounder,
    enforce_monotonic_start_order,
    resolve_adjacent_span_overlaps,
)

BACKBONE_DIMS_3BB: dict[str, int] = {
    "pe_bigg": 1280,
    "pe_l": 1024,
    "sig400": 1152,
}


def _stats_ms(vals: Sequence[float], warmup: int = 5) -> dict[str, Any]:
    arr = np.asarray(list(vals[warmup:]) if len(vals) > warmup else list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "warmup_excluded": warmup, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "count": int(arr.size),
        "warmup_excluded": int(min(warmup, len(vals))),
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


GRID_CONFIGS: list[tuple[str, float, float]] = [
    (agg, alpha, coact)
    for agg in ("mean", "median")
    for (alpha, coact) in (
        (0.0, 0.55),
        (0.5, 0.45),
        (0.5, 0.55),
        (0.75, 0.45),
        (0.75, 0.55),
    )
]


def _adj_overlap_ratio(preds_by_qid: Mapping[str, Any], queries: Sequence[Mapping[str, Any]]) -> float:
    ratios: list[float] = []
    for q in queries:
        qid = str(q["query_id"])
        dur = max(1.0, float(q["duration_sec"]))
        pr = preds_by_qid.get(qid) or {}
        tkr = pr.get("top_k_results") or []
        spans = (tkr[0].get("event_spans") or []) if tkr else []
        ov = sum(max(0.0, float(spans[k]["end_sec"]) - float(spans[k + 1]["start_sec"])) for k in range(len(spans) - 1))
        ratios.append(ov / dur)
    return round(float(np.mean(ratios)) if ratios else 0.0, 6)


def _summarize_metrics(
    ev: Mapping[str, Any],
    preds_by_qid: Mapping[str, Any],
    queries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    bkt = ev.get("by_chain_length") or {}
    k3 = bkt.get("3") or {}
    k4 = bkt.get(">=4") or {}
    return {
        "full_chain_hit_at_1": round(float(ev["full_chain_hit_at_1"]), 6),
        "full_chain_hit_at_1_count": int(ev["full_chain_hit_at_1_count"]),
        "given_video_full_chain_hit_at_1": round(float(ev.get("given_video_full_chain_hit_at_1") or 0.0), 6),
        "per_event_tiou_05_rate": round(float(ev["per_event_tiou_05_rate"]), 6),
        "video_hit_at_1_rate": round(float(ev["video_hit_at_1_rate"]), 6) if "video_hit_at_1_rate" in ev else None,
        "k3_fc1": round(float(k3.get("full_chain_hit_at_1", 0.0)), 6),
        "k3_queries": int(k3.get("queries", 0)),
        "k4_fc1": round(float(k4.get("full_chain_hit_at_1", 0.0)), 6),
        "k4_queries": int(k4.get("queries", 0)),
        "adj_overlap_per_dur": _adj_overlap_ratio(preds_by_qid, queries),
    }


def _collect_cached_forward_outputs(
    *,
    model_dir: Path,
    cap_queries: Sequence[Mapping[str, Any]],
    ranked_by_qid: Mapping[str, Sequence[tuple[str, float]]],
    store: Mapping[str, Any],
    top_k_rerank: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run 1 GPU forward pass per query to cache seed spans, inside probs, and match scores."""
    fdata, tmap, tvecs = store["frame_data"], store["text_str_to_idx"], store["text_vecs"]
    grounder = JointVPGTransformerGrounder.from_dirs([model_dir], device=device)

    cached_e2e: dict[str, dict[str, Any]] = {}
    cached_gv: dict[str, dict[str, Any]] = {}

    def _forward_items(
        items: Sequence[Mapping[str, Any]],
        cl_embs: Mapping[str, np.ndarray],
        txts: Sequence[str],
        rels: Sequence[str],
    ) -> list[dict[str, Any]]:
        b_sz = len(items)
        k_ev = len(txts)
        word_counts = np.array([max(1.0, float(len(t.split()))) for t in txts], dtype=np.float32)
        ws_1 = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).to(device)
        rel_1 = torch.tensor([[RELATION_TO_ID.get(r, 1) for r in rels]], dtype=torch.long, device=device)
        c_tens = {
            b: torch.from_numpy(np.asarray(cl_embs[b], dtype=np.float32)).unsqueeze(0).expand(b_sz, -1, -1).contiguous().to(device)
            for b in BACKBONE_DIMS_3BB
        }
        ts_list = [np.asarray(it["timestamps_sec"], dtype=np.float64) for it in items]
        durs = [max(1.0, float(it["duration_sec"]), float(ts_list[bi][-1])) for bi, it in enumerate(items)]
        f_tens = {
            b: torch.from_numpy(np.stack([np.asarray(it["frame_embeddings_by_backbone"][b], dtype=np.float32) for it in items], axis=0)).to(device)
            for b in BACKBONE_DIMS_3BB
        }
        pts_t = torch.from_numpy(np.stack([t.astype(np.float32) for t in ts_list], axis=0)).to(device)
        dur_t = torch.tensor(durs, dtype=torch.float32, device=device)
        ws_b = ws_1.expand(b_sz, -1)
        rel_b = rel_1.expand(b_sz, -1)
        durs_arr = np.asarray(durs, dtype=np.float64)[:, None, None]

        seed_spans: list[np.ndarray] = []
        pin_acc = np.zeros((b_sz, k_ev, len(ts_list[0])), dtype=np.float64)
        vm_acc = np.zeros((b_sz,), dtype=np.float64)
        with torch.no_grad():
            for mdl in grounder.models:
                out = mdl(
                    frame_embs=f_tens,
                    clause_embs=c_tens,
                    pts_sec=pts_t,
                    duration_sec=dur_t,
                    word_shares=ws_b,
                    rel_ids=rel_b,
                )
                seed_spans.append(out["pred_spans"].detach().cpu().numpy().astype(np.float64) * durs_arr)
                pin_acc += torch.sigmoid(out["inside_logits"]).detach().cpu().numpy().astype(np.float64)
                vm_acc += torch.sigmoid(out["video_match_logit"]).detach().cpu().numpy().astype(np.float64)
        n_m = float(len(grounder.models))
        pin_mean = pin_acc / n_m
        vm_mean = vm_acc / n_m
        per_item: list[dict[str, Any]] = []
        for bi, it in enumerate(items):
            per_item.append({
                "video_id": it["video_id"],
                "s1_score": float(it.get("s1_score", 0.0)),
                "duration_sec": durs[bi],
                "ts": ts_list[bi],
                "frame_embs": it["frame_embeddings_by_backbone"],
                "seed_spans": [sp[bi] for sp in seed_spans],
                "inside_probs": pin_mean[bi],
                "vid_match": float(vm_mean[bi]),
            })
        return per_item

    for q in cap_queries:
        qid = str(q["query_id"])
        ranked = ranked_by_qid.get(qid) or []
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: tvecs[b][t_idxs].astype(np.float32) for b in BACKBONE_DIMS_3BB}

        e2e_items: list[dict[str, Any]] = []
        tail: list[tuple[str, float]] = []
        by_len_groups: dict[int, list[dict[str, Any]]] = {}
        for r_idx, (vid, s1_sc) in enumerate(ranked[:20]):
            fd = fdata.get(f"full::{vid}")
            if fd is None:
                continue
            if r_idx < top_k_rerank:
                ts_np = fd["pts_sec"].astype(np.float64)
                it = {
                    "video_id": str(vid),
                    "s1_score": float(s1_sc),
                    "timestamps_sec": ts_np,
                    "duration_sec": max(float(fd.get("duration", 0.0)), float(ts_np[-1])),
                    "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONE_DIMS_3BB},
                }
                by_len_groups.setdefault(len(ts_np), []).append(it)
                e2e_items.append(it)
            else:
                tail.append((str(vid), float(s1_sc)))

        out_by_vid: dict[str, dict[str, Any]] = {}
        for _m_len, grp in by_len_groups.items():
            for res_it in _forward_items(grp, cl_embs, etxts, rels):
                out_by_vid[res_it["video_id"]] = res_it

        cached_e2e[qid] = {
            "cids": cids,
            "rels": rels,
            "cl_embs": cl_embs,
            "head": [out_by_vid[it["video_id"]] for it in e2e_items if it["video_id"] in out_by_vid],
            "tail": tail,
        }

        ref_vid = str(q["video_id"])
        if ref_vid in out_by_vid:
            cached_gv[qid] = {"cids": cids, "rels": rels, "cl_embs": cl_embs, "item": out_by_vid[ref_vid]}
        else:
            fd_ref = fdata.get(f"full::{ref_vid}")
            if fd_ref is not None:
                ts_r = fd_ref["pts_sec"].astype(np.float64)
                it_r = {
                    "video_id": ref_vid,
                    "s1_score": 0.0,
                    "timestamps_sec": ts_r,
                    "duration_sec": max(float(fd_ref.get("duration", 0.0)), float(ts_r[-1])),
                    "frame_embeddings_by_backbone": {b: fd_ref[b] for b in BACKBONE_DIMS_3BB},
                }
                cached_gv[qid] = {"cids": cids, "rels": rels, "cl_embs": cl_embs, "item": _forward_items([it_r], cl_embs, etxts, rels)[0]}

    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"e2e": cached_e2e, "gv": cached_gv}


def _decode_from_cache(
    cached: Mapping[str, Any],
    cap_queries: Sequence[Mapping[str, Any]],
    *,
    span_agg: str,
    alpha_trim: float,
    coact_thresh: float,
    beta_rerank: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply seed aggregation, co-activation overlap resolution, and reranking from cached tensors."""
    def _build_entry_spans(it: Mapping[str, Any], cids: Sequence[str], rels: Sequence[str], cl_embs: Mapping[str, np.ndarray]) -> tuple[list[dict[str, Any]], float]:
        sp_raw = np.median(it["seed_spans"], axis=0) if span_agg == "median" else np.mean(it["seed_spans"], axis=0)
        if alpha_trim > 0.0:
            arr = resolve_adjacent_span_overlaps(
                sp_raw,
                it["inside_probs"],
                it["ts"],
                it["duration_sec"],
                relations_to_prev=rels,
                alpha=alpha_trim,
                coactive_thresh=coact_thresh,
            )
        else:
            arr = enforce_monotonic_start_order(sp_raw, it["duration_sec"])
        sp_objs = [
            EventSpanPrediction(
                clause_id=cids[k],
                clause_text="",
                relation_to_prev=rels[k],
                start_sec=round(float(arr[k, 0]), 4),
                end_sec=round(float(arr[k, 1]), 4),
                anchor_index=0,
                anchor_sec=0.0,
                start_frame_index=0,
                end_frame_index=0,
                score=1.0,
                status="supported",
            )
            for k in range(len(cids))
        ]
        sa = JointVPGTransformerGrounder._compute_span_align_score(
            it["ts"], sp_objs, it["frame_embs"], cl_embs, tuple(BACKBONE_DIMS_3BB.keys())
        )
        return [dict(sp.to_dict()) for sp in sp_objs], float(sa)

    e2e_preds: dict[str, Any] = {}
    gv_preds: dict[str, Any] = {}
    for q in cap_queries:
        qid = str(q["query_id"])
        ce = cached["e2e"].get(qid)
        if ce:
            head_entries = []
            for it in ce["head"]:
                sps, sa = _build_entry_spans(it, ce["cids"], ce["rels"], ce["cl_embs"])
                head_entries.append({"video_id": it["video_id"], "s1_score": it["s1_score"], "span_align": sa, "event_spans": sps})
            if len(head_entries) >= 2 and beta_rerank != 0.0:
                a_vals = [e["span_align"] for e in head_entries]
                mu_a, sd_a = float(np.mean(a_vals)), max(1e-4, float(np.std(a_vals)))
                head_entries.sort(key=lambda e: -(e["s1_score"] + beta_rerank * ((e["span_align"] - mu_a) / sd_a)))
            ordered = head_entries + [{"video_id": v, "event_spans": []} for v, _ in ce["tail"]]
            e2e_preds[qid] = {
                "ranked_video_ids": [e["video_id"] for e in ordered],
                "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
            }
        cg = cached["gv"].get(qid)
        if cg:
            sps, _ = _build_entry_spans(cg["item"], cg["cids"], cg["rels"], cg["cl_embs"])
            vid = cg["item"]["video_id"]
            gv_preds[qid] = {"ranked_video_ids": [vid], "top_k_results": [{"video_id": vid, "event_spans": sps}]}
    return e2e_preds, gv_preds


def _benchmark_real_grounder_on_split(
    *,
    split: str,
    model_dir: Path,
    work_root: Path,
    hp: Mapping[str, Any],
    qb: Mapping[str, np.ndarray] | None,
    span_agg: str,
    overlap_trim_alpha: float,
    overlap_coactive_thresh: float,
    top_k_rerank: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run actual JointVPGTransformerGrounder E2E + Given-Video pass measuring latency & VRAM."""
    manifest = json.loads((work_root / "splits" / f"{split}_manifest.json").read_text(encoding="utf-8"))
    store = _load_split_feature_store(work_root, split)
    s1 = _compute_stage1_calibrated_rankings(manifest, store, qb, hp, top_k_cand=20)
    fdata, tmap, tvecs = store["frame_data"], store["text_str_to_idx"], store["text_vecs"]
    cap_queries = sorted(list(s1["ctx"]["cap_queries"]), key=lambda r: str(r["query_id"]))
    ranked_by_qid = s1["ranked_by_qid"]

    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    grounder = JointVPGTransformerGrounder.from_dirs(
        [model_dir],
        device=device,
        apply_order_projection=True,
        span_agg=span_agg,
        overlap_trim_alpha=overlap_trim_alpha,
        overlap_coactive_thresh=overlap_coactive_thresh,
    )

    e2e_preds: dict[str, Any] = {}
    gv_preds: dict[str, Any] = {}
    e2e_lat_ms: list[float] = []
    gv_lat_ms: list[float] = []

    for q in cap_queries:
        qid = str(q["query_id"])
        ranked = ranked_by_qid.get(qid) or []
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: tvecs[b][t_idxs].astype(np.float32) for b in BACKBONE_DIMS_3BB}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch_items, batch_meta, tail_entries = [], [], []
        for r_idx, (vid, s1_sc) in enumerate(ranked[:20]):
            fd = fdata.get(f"full::{vid}")
            if fd is None:
                continue
            if r_idx < top_k_rerank:
                ts_np = fd["pts_sec"].astype(np.float64)
                batch_items.append({
                    "timestamps_sec": ts_np,
                    "duration_sec": max(float(fd.get("duration", 0.0)), float(ts_np[-1])),
                    "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONE_DIMS_3BB},
                    "frame_ordinals": fd["ordinals"].tolist(),
                })
                batch_meta.append((str(vid), float(s1_sc)))
            else:
                tail_entries.append((str(vid), float(s1_sc)))

        head_entries = []
        if batch_items:
            bout = grounder.localize_batch_with_signals(
                batch_items, cl_embs, clause_ids=cids, clause_texts=etxts, relations_to_prev=rels
            )
            for (vid_s, s1_sc), (res, _vm, sa) in zip(batch_meta, bout):
                head_entries.append({
                    "video_id": vid_s,
                    "s1_score": s1_sc,
                    "span_align": float(sa),
                    "event_spans": [dict(sp.to_dict()) for sp in res.spans],
                })
        if len(head_entries) >= 2:
            a_vals = [e["span_align"] for e in head_entries]
            mu_a, sd_a = float(np.mean(a_vals)), max(1e-4, float(np.std(a_vals)))
            head_entries.sort(key=lambda e: -(e["s1_score"] + 1.0 * ((e["span_align"] - mu_a) / sd_a)))
        ordered = head_entries + [{"video_id": v, "event_spans": []} for v, _ in tail_entries]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        e2e_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        e2e_preds[qid] = {
            "ranked_video_ids": [e["video_id"] for e in ordered],
            "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
        }

        ref_vid = str(q["video_id"])
        fd_r = fdata.get(f"full::{ref_vid}")
        if fd_r is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tg0 = time.perf_counter()
            ts_r = fd_r["pts_sec"].astype(np.float64)
            res_r, _ = grounder.localize_with_score(
                ts_r,
                max(float(fd_r.get("duration", 0.0)), float(ts_r[-1])),
                {b: fd_r[b] for b in BACKBONE_DIMS_3BB},
                cl_embs,
                clause_ids=cids,
                clause_texts=etxts,
                relations_to_prev=rels,
                frame_ordinals=fd_r["ordinals"].tolist(),
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gv_lat_ms.append((time.perf_counter() - tg0) * 1000.0)
            gv_preds[qid] = {
                "ranked_video_ids": [ref_vid],
                "top_k_results": [{"video_id": ref_vid, "event_spans": [dict(sp.to_dict()) for sp in res_r.spans]}],
            }

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    gallery_ids = {str(v) for v in manifest["activitynet"]["gallery_video_ids"]}
    ev = evaluate_activitynet_full_chain(
        cap_queries, e2e_preds, indexed_video_ids=gallery_ids, given_video_predictions_by_qid=gv_preds
    )
    ev["video_hit_at_1_rate"] = float(np.mean([1 if (e2e_preds[q["query_id"]]["ranked_video_ids"] or [""])[0] == str(q["video_id"]) else 0 for q in cap_queries]))

    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "metrics": _summarize_metrics(ev, e2e_preds, cap_queries),
        "per_query_hits": list(ev["per_query_hits"]),
        "source_groups": [str(q.get("source_group_id") or q["video_id"]) for q in cap_queries],
        "e2e_latency": _stats_ms(e2e_lat_ms, warmup=5),
        "gv_latency": _stats_ms(gv_lat_ms, warmup=5),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("work/experiments/dmr_jrg_comparison_20261202/vpg_consensus_ablation.json"))
    parser.add_argument("--confirm-valid-confirm", action="store_true")
    args = parser.parse_args()

    work_root = Path("work/activitynet_videocomp_20261124")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)

    tune_manifest = json.loads((work_root / "splits" / "tune_manifest.json").read_text(encoding="utf-8"))
    tune_store = _load_split_feature_store(work_root, "tune")
    tune_s1 = _compute_stage1_calibrated_rankings(tune_manifest, tune_store, qb, hp, top_k_cand=20)
    tune_queries = sorted(list(tune_s1["ctx"]["cap_queries"]), key=lambda r: str(r["query_id"]))
    tune_gal = {str(v) for v in tune_manifest["activitynet"]["gallery_video_ids"]}
    tune_sg = [str(q.get("source_group_id") or q["video_id"]) for q in tune_queries]

    models = {
        "vpg_sota_v3_48f": work_root / "vpg_sota_v3",
        "vpg_sota_v4_rl_48f": work_root / "vpg_sota_v4" / "rl",
    }

    report: dict[str, Any] = {"tune_400q": {}, "valid_confirm_gate": {}}
    best_overall: dict[str, Any] | None = None

    for m_name, m_dir in models.items():
        cached = _collect_cached_forward_outputs(
            model_dir=m_dir,
            cap_queries=tune_queries,
            ranked_by_qid=tune_s1["ranked_by_qid"],
            store=tune_store,
            top_k_rerank=8,
            device=device,
        )
        base_e2e, base_gv = _decode_from_cache(cached, tune_queries, span_agg="mean", alpha_trim=0.0, coact_thresh=0.55)
        base_ev = evaluate_activitynet_full_chain(tune_queries, base_e2e, indexed_video_ids=tune_gal, given_video_predictions_by_qid=base_gv)
        base_ev["video_hit_at_1_rate"] = float(np.mean([1 if (base_e2e[q["query_id"]]["ranked_video_ids"] or [""])[0] == str(q["video_id"]) else 0 for q in tune_queries]))
        base_hits = list(base_ev["per_query_hits"])
        base_sum = _summarize_metrics(base_ev, base_e2e, tune_queries)

        sweep_rows: list[dict[str, Any]] = []
        best_row: dict[str, Any] | None = None
        for agg, alpha_t, coact in GRID_CONFIGS:
            e2e_p, gv_p = _decode_from_cache(cached, tune_queries, span_agg=agg, alpha_trim=alpha_t, coact_thresh=coact)
            ev = evaluate_activitynet_full_chain(tune_queries, e2e_p, indexed_video_ids=tune_gal, given_video_predictions_by_qid=gv_p)
            ev["video_hit_at_1_rate"] = float(np.mean([1 if (e2e_p[q["query_id"]]["ranked_video_ids"] or [""])[0] == str(q["video_id"]) else 0 for q in tune_queries]))
            hits = list(ev["per_query_hits"])
            ci = paired_source_group_bootstrap_ci(hits, base_hits, tune_sg)
            summ = _summarize_metrics(ev, e2e_p, tune_queries)
            row = {
                "span_agg": agg,
                "overlap_trim_alpha": alpha_t,
                "overlap_coactive_thresh": coact,
                "metrics": summ,
                "vs_baseline": {
                    "rescued": ci["rescued"],
                    "lost": ci["lost"],
                    "net": ci["net"],
                    "delta": ci["delta"],
                    "ci95_low": ci["ci95_low"],
                    "ci95_high": ci["ci95_high"],
                },
            }
            sweep_rows.append(row)
            if not (agg == "mean" and alpha_t == 0.0):
                k4_ok = (summ["k4_fc1"] * summ["k4_queries"]) >= (base_sum["k4_fc1"] * base_sum["k4_queries"] - 1.0 - 1e-6)
                pe_ok = summ["per_event_tiou_05_rate"] >= (base_sum["per_event_tiou_05_rate"] - 0.003)
                passes_gate = (ci["net"] >= 3) and k4_ok and pe_ok
                row["passes_tune_gate"] = passes_gate
                if (best_row is None) or (summ["full_chain_hit_at_1_count"], summ["per_event_tiou_05_rate"]) > (best_row["metrics"]["full_chain_hit_at_1_count"], best_row["metrics"]["per_event_tiou_05_rate"]):
                    best_row = row

        # Measure real JointVPGTransformerGrounder latency/VRAM on baseline vs best_row
        real_base = _benchmark_real_grounder_on_split(
            split="tune", model_dir=m_dir, work_root=work_root, hp=hp, qb=qb,
            span_agg="mean", overlap_trim_alpha=0.0, overlap_coactive_thresh=0.55, top_k_rerank=8, device=device,
        )
        assert best_row is not None
        real_best = _benchmark_real_grounder_on_split(
            split="tune", model_dir=m_dir, work_root=work_root, hp=hp, qb=qb,
            span_agg=best_row["span_agg"], overlap_trim_alpha=best_row["overlap_trim_alpha"], overlap_coactive_thresh=best_row["overlap_coactive_thresh"],
            top_k_rerank=8, device=device,
        )
        report["tune_400q"][m_name] = {
            "sweep": sweep_rows,
            "best_candidate": best_row,
            "real_baseline_tune400": {k: v for k, v in real_base.items() if k not in ("per_query_hits", "source_groups")},
            "real_best_tune400": {k: v for k, v in real_best.items() if k not in ("per_query_hits", "source_groups")},
        }
        print(f"[Tune 400q {m_name}] base={base_sum['full_chain_hit_at_1_count']}/400 ({base_sum['per_event_tiou_05_rate']:.4f}) -> best=({best_row['span_agg']}, a={best_row['overlap_trim_alpha']}, c={best_row['overlap_coactive_thresh']}) FC={best_row['metrics']['full_chain_hit_at_1_count']}/400 net={best_row['vs_baseline']['net']} (+{best_row['vs_baseline']['rescued']}/-{best_row['vs_baseline']['lost']}) PE={best_row['metrics']['per_event_tiou_05_rate']:.4f} gate={best_row.get('passes_tune_gate')}", flush=True)

        if best_row.get("passes_tune_gate"):
            if (best_overall is None) or (best_row["metrics"]["full_chain_hit_at_1_count"] > best_overall["best_row"]["metrics"]["full_chain_hit_at_1_count"]):
                best_overall = {"model_name": m_name, "model_dir": m_dir, "best_row": best_row}

    if best_overall is not None and args.confirm_valid_confirm:
        m_name = best_overall["model_name"]
        m_dir = best_overall["model_dir"]
        br = best_overall["best_row"]
        vc_base = _benchmark_real_grounder_on_split(
            split="valid_confirm", model_dir=m_dir, work_root=work_root, hp=hp, qb=qb,
            span_agg="mean", overlap_trim_alpha=0.0, overlap_coactive_thresh=0.55, top_k_rerank=8, device=device,
        )
        vc_cand = _benchmark_real_grounder_on_split(
            split="valid_confirm", model_dir=m_dir, work_root=work_root, hp=hp, qb=qb,
            span_agg=br["span_agg"], overlap_trim_alpha=br["overlap_trim_alpha"], overlap_coactive_thresh=br["overlap_coactive_thresh"],
            top_k_rerank=8, device=device,
        )
        vc_ci = paired_source_group_bootstrap_ci(vc_cand["per_query_hits"], vc_base["per_query_hits"], vc_base["source_groups"])
        report["valid_confirm_gate"] = {
            "opened": True,
            "model_name": m_name,
            "config": {"span_agg": br["span_agg"], "overlap_trim_alpha": br["overlap_trim_alpha"], "overlap_coactive_thresh": br["overlap_coactive_thresh"]},
            "baseline_vc400": {k: v for k, v in vc_base.items() if k not in ("per_query_hits", "source_groups")},
            "candidate_vc400": {k: v for k, v in vc_cand.items() if k not in ("per_query_hits", "source_groups")},
            "paired_bootstrap_ci95": vc_ci,
        }
        print(f"[Valid-Confirm 400q {m_name}] base={vc_base['metrics']['full_chain_hit_at_1_count']}/400 -> cand={vc_cand['metrics']['full_chain_hit_at_1_count']}/400 net={vc_ci['net']} (+{vc_ci['rescued']}/-{vc_ci['lost']}) CI95=[{vc_ci['ci95_low']}, {vc_ci['ci95_high']}]", flush=True)
    else:
        report["valid_confirm_gate"] = {
            "opened": False,
            "reason": "Tune gate not passed by any candidate" if best_overall is None else "Tune gate passed; run with --confirm-valid-confirm to confirm once",
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
