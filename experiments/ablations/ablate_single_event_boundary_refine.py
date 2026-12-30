"""Controlled Zero-Leakage Ablation for Single-Event Low-Consensus Boundary Refinement with Dense128 PTS."""
from __future__ import annotations

import argparse
import gc
import hashlib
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
    detailed_bucket_metrics as _detailed_bucket_metrics,
    diagnose_predictions_by_bucket,
    summarize_latency_ms as _stats_ms,
)
from videntra.localization.vpg_training_utils import BACKBONE_DIMS_3BB
from videntra.benchmarks.activitynet_stage1 import (
    build_or_load_tune_query_bank as _build_or_load_tune_query_bank,
    compute_stage1_calibrated_rankings as _compute_stage1_calibrated_rankings,
    load_locked_stage1_hparams as _load_locked_stage1_hparams,
)
from videntra.storage.feature_store import (
    load_dense128_frame_data as _load_dense128_frame_data,
    load_split_feature_store as _load_split_feature_store,
)
from videntra.evaluation.multievent_evaluator import compute_tiou, paired_source_group_bootstrap_ci
from videntra.evaluation.receipts import (
    assert_receipt_path_available,
    collect_provenance,
    default_unique_receipt_path,
    write_json_exclusive,
)
from videntra.localization.vpg_transformer import (
    encode_relation_id,
    JointVPGTransformerGrounder,
    compute_seed_consensus_scores,
    refine_single_disagreement_event_anchor_frame,
    refine_single_disagreement_event_with_dense_pts,
    refine_spans_with_2d_iou_map,
)


def _sha256_dir(dir_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(dir_path.glob("*.pt")):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[p.name] = h.hexdigest()
    return out


def _short_event_metrics(
    queries: Sequence[Mapping[str, Any]],
    e2e_preds: Mapping[str, Any],
    *,
    short_sec: float = 10.0,
) -> dict[str, Any]:
    """Post-hoc evaluator metric for short GT events (< 10s)."""
    ev_tot = 0
    ev_ok = 0
    q_with_short_tot = 0
    q_with_short_fc = 0
    for q in queries:
        qid = str(q["query_id"])
        gvid = str(q["video_id"])
        gevs = list(q["events"])
        ep = e2e_preds.get(qid) or {}
        evid = (ep.get("ranked_video_ids") or [""])[0]
        esp = ((ep.get("top_k_results") or [{}])[0]).get("event_spans") or []
        by_cid = {str(s.get("clause_id")): s for s in esp}
        rv = (evid == gvid)
        has_short = False
        short_all_ok = rv
        for i, ev in enumerate(gevs):
            g0, g1 = float(ev["start_sec"]), float(ev["end_sec"])
            if (g1 - g0) < short_sec:
                has_short = True
                ev_tot += 1
                if rv:
                    s = by_cid.get(str(ev["clause_id"]), esp[i] if i < len(esp) else None)
                    if s is not None and compute_tiou(float(s["start_sec"]), float(s["end_sec"]), g0, g1) >= 0.5:
                        ev_ok += 1
                    else:
                        short_all_ok = False
                else:
                    short_all_ok = False
        if has_short:
            q_with_short_tot += 1
            if short_all_ok:
                # Check full query hit as well
                pass
    # Also compute FC@1 restricted to queries containing at least one <10s event
    for q in queries:
        qid = str(q["query_id"])
        gevs = list(q["events"])
        if not any((float(ev["end_sec"]) - float(ev["start_sec"])) < short_sec for ev in gevs):
            continue
        sub = _detailed_bucket_metrics([q], e2e_preds, {})
        if int(sub["ALL"]["e2e_fc1"]) == 1:
            q_with_short_fc += 1

    return {
        "short_events_total": ev_tot,
        "short_events_hit": ev_ok,
        "short_events_hit_pct": round(100.0 * ev_ok / max(1, ev_tot), 2),
        "queries_with_short_total": q_with_short_tot,
        "queries_with_short_fc1": q_with_short_fc,
        "queries_with_short_fc1_pct": round(100.0 * q_with_short_fc / max(1, q_with_short_tot), 2),
    }


@torch.no_grad()
def _forward_with_consensus_and_2d(
    grounder: JointVPGTransformerGrounder,
    items: Sequence[Mapping[str, Any]],
    clause_embs: Mapping[str, np.ndarray],
    *,
    cids: Sequence[str],
    etxts: Sequence[str],
    rels: Sequence[str],
    span2d_gain_thresh: float = 0.20,
    span2d_blend: float = 1.0,
) -> list[dict[str, Any]]:
    b_sz = len(items)
    if b_sz == 0:
        return []
    m_v = len(items[0]["timestamps_sec"])
    k_ev = len(cids)
    n_m = float(len(grounder.models))

    word_counts = np.array([max(1.0, float(len(t.split()))) for t in etxts], dtype=np.float32)
    ws_b = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).expand(b_sz, -1).to(grounder.device)
    rel_b = torch.tensor([[encode_relation_id(r) for r in rels]], dtype=torch.long, device=grounder.device).expand(b_sz, -1)
    c_tens = {
        b: torch.from_numpy(np.asarray(clause_embs[b], dtype=np.float32)).unsqueeze(0).expand(b_sz, -1, -1).contiguous().to(grounder.device)
        for b in grounder.backbone_names
        if b in clause_embs
    }
    ts_list = [np.asarray(it["timestamps_sec"], dtype=np.float64) for it in items]
    durs = [max(1.0, float(it["duration_sec"]), float(ts_list[bi][-1])) for bi, it in enumerate(items)]
    f_tens = {
        b: torch.from_numpy(np.stack([np.asarray(it["frame_embeddings_by_backbone"][b], dtype=np.float32) for it in items], axis=0)).to(grounder.device)
        for b in grounder.backbone_names
        if b in clause_embs
    }
    pts_t = torch.from_numpy(np.stack([t.astype(np.float32) for t in ts_list], axis=0)).to(grounder.device)
    dur_t = torch.tensor(durs, dtype=torch.float32, device=grounder.device)
    durs_arr = np.asarray(durs, dtype=np.float64)[:, None, None]

    seed_spans_list: list[np.ndarray] = []
    t2d_acc: np.ndarray | None = None
    p05_acc: np.ndarray | None = None
    ta_np: np.ndarray | None = None
    tb_np: np.ndarray | None = None
    clause_acc = np.zeros((b_sz, k_ev), dtype=np.float64)

    for mdl in grounder.models:
        out = mdl(
            frame_embs=f_tens,
            clause_embs=c_tens,
            pts_sec=pts_t,
            duration_sec=dur_t,
            word_shares=ws_b,
            rel_ids=rel_b,
        )
        seed_spans_list.append(out["pred_spans"].detach().cpu().numpy().astype(np.float64) * durs_arr)
        t2d_l, p05_l, ta_t, tb_t = mdl.predict_2d_span_maps(out["grid"], out["tau"])
        t2d_p = torch.sigmoid(t2d_l).detach().cpu().numpy().astype(np.float64)
        p05_p = torch.sigmoid(p05_l).detach().cpu().numpy().astype(np.float64)
        t2d_acc = t2d_p if t2d_acc is None else (t2d_acc + t2d_p)
        p05_acc = p05_p if p05_acc is None else (p05_acc + p05_p)
        if ta_np is None:
            ta_np = ta_t.detach().cpu().numpy()
            tb_np = tb_t.detach().cpu().numpy()
        clause_acc += torch.sigmoid(out["clause_match_logits"]).detach().cpu().numpy().astype(np.float64)

    spans_batch = grounder._aggregate_seed_spans(seed_spans_list)
    consensus_batch = compute_seed_consensus_scores(seed_spans_list)  # (B, K)
    t2d_batch = t2d_acc / n_m  # type: ignore[operator]
    p05_batch = p05_acc / n_m  # type: ignore[operator]
    clause_batch = clause_acc / n_m

    out_items: list[dict[str, Any]] = []
    for bi in range(b_sz):
        f_ords = items[bi].get("frame_ordinals")
        eff_ords = [int(f_ords[i]) for i in range(m_v)] if (f_ords and len(f_ords) == m_v) else list(range(m_v))
        base_spans = refine_spans_with_2d_iou_map(
            spans_batch[bi],
            t2d_batch[bi],
            p05_batch[bi],
            ta_np,
            tb_np,
            ts_list[bi],
            durs[bi],
            gain_thresh=span2d_gain_thresh,
            blend_alpha=span2d_blend,
            use_pairwise_dp=False,
        )
        out_items.append({
            "ts": ts_list[bi],
            "dur": durs[bi],
            "base_spans": base_spans,
            "consensus": np.asarray(consensus_batch[bi], dtype=np.float64),
            "clause_scores": clause_batch[bi],
            "eff_ords": eff_ords,
        })
    return out_items


def _compute_dense_clause_scores(
    dense_fd: Mapping[str, Any] | None,
    clause_embs: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute (dense_ts, (K, M_dense) similarity) using frozen 3-BB embeddings."""
    if dense_fd is None:
        return np.zeros((0,), dtype=np.float64), None
    dense_ts = np.asarray(dense_fd["pts_sec"], dtype=np.float64)
    sim_acc: np.ndarray | None = None
    n_bbs = 0
    for b in BACKBONE_DIMS_3BB:
        if b not in dense_fd or b not in clause_embs:
            continue
        f_b = np.asarray(dense_fd[b], dtype=np.float32)
        c_b = np.asarray(clause_embs[b], dtype=np.float32)
        f_b = f_b / np.maximum(np.linalg.norm(f_b, axis=-1, keepdims=True), 1e-12)
        c_b = c_b / np.maximum(np.linalg.norm(c_b, axis=-1, keepdims=True), 1e-12)
        s_b = (c_b @ f_b.T).astype(np.float64)
        sim_acc = s_b if sim_acc is None else (sim_acc + s_b)
        n_bbs += 1
    if sim_acc is None or n_bbs == 0:
        return dense_ts, None
    return dense_ts, sim_acc / float(n_bbs)


def _freeze_baseline_cache(
    *,
    model_dir: Path,
    cap_queries: Sequence[Mapping[str, Any]],
    ranked_by_qid: Mapping[str, Sequence[tuple[str, float]]],
    store48: Mapping[str, Any],
    dense128_fdata: Mapping[str, Any],
    top_k_rerank: int,
    device: torch.device,
) -> dict[str, Any]:
    fdata48, tmap, tvecs = store48["frame_data"], store48["text_str_to_idx"], store48["text_vecs"]
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    grounder = JointVPGTransformerGrounder.from_dirs([model_dir], device=device, apply_order_projection=True)
    cached_e2e: dict[str, Any] = {}
    cached_gv: dict[str, Any] = {}
    fwd_ms: list[float] = []

    for q in cap_queries:
        qid = str(q["query_id"])
        ranked = ranked_by_qid.get(qid) or []
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: tvecs[b][t_idxs].astype(np.float32) for b in BACKBONE_DIMS_3BB}

        items48, meta48, tail = [], [], []
        for r_idx, (vid, s1_sc) in enumerate(ranked[:20]):
            fd = fdata48.get(f"full::{vid}")
            if fd is None:
                continue
            if r_idx < top_k_rerank:
                ts_np = fd["pts_sec"].astype(np.float64)
                dur_v = max(float(fd.get("duration", 0.0)), float(ts_np[-1]))
                items48.append({
                    "timestamps_sec": ts_np,
                    "duration_sec": dur_v,
                    "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONE_DIMS_3BB},
                    "frame_ordinals": fd["ordinals"].tolist(),
                    "fd": fd,
                })
                meta48.append((str(vid), float(s1_sc)))
            else:
                tail.append((str(vid), float(s1_sc)))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fwds = _forward_with_consensus_and_2d(
            grounder, items48, cl_embs, cids=cids, etxts=etxts, rels=rels,
            span2d_gain_thresh=0.20, span2d_blend=1.0,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fwd_ms.append((time.perf_counter() - t0) * 1000.0)

        head_by_vid: dict[str, dict[str, Any]] = {}
        ordered_vids: list[str] = []
        for (vid_s, s1_sc), it, fw in zip(meta48, items48, fwds):
            ordered_vids.append(vid_s)
            dense_fd_v = dense128_fdata.get(f"full::{vid_s}")
            d_ts, d_sc = _compute_dense_clause_scores(dense_fd_v, cl_embs)
            head_by_vid[vid_s] = {
                **fw,
                "video_id": vid_s,
                "s1_score": s1_sc,
                "fd": it["fd"],
                "dense_ts": d_ts,
                "dense_scores": d_sc,
                "dense_fd": ({b: dense_fd_v[b] for b in BACKBONE_DIMS_3BB if b in dense_fd_v} if dense_fd_v is not None else None),
            }
        cached_e2e[qid] = {
            "ordered_vids": ordered_vids,
            "head": head_by_vid,
            "tail": tail,
            "cl_embs": cl_embs,
            "cids": cids,
            "etxts": etxts,
            "rels": rels,
        }

        ref_vid = str(q["video_id"])
        if ref_vid in head_by_vid:
            cached_gv[qid] = {k: v for k, v in head_by_vid[ref_vid].items() if k != "s1_score"}
        else:
            fd_r = fdata48[f"full::{ref_vid}"]
            ts_r = fd_r["pts_sec"].astype(np.float64)
            dur_r = max(float(fd_r.get("duration", 0.0)), float(ts_r[-1]))
            it_r = [{
                "timestamps_sec": ts_r,
                "duration_sec": dur_r,
                "frame_embeddings_by_backbone": {b: fd_r[b] for b in BACKBONE_DIMS_3BB},
                "frame_ordinals": fd_r["ordinals"].tolist(),
            }]
            fw_r = _forward_with_consensus_and_2d(
                grounder, it_r, cl_embs, cids=cids, etxts=etxts, rels=rels,
                span2d_gain_thresh=0.20, span2d_blend=1.0,
            )[0]
            dense_fd_r = dense128_fdata.get(f"full::{ref_vid}")
            d_ts_r, d_sc_r = _compute_dense_clause_scores(dense_fd_r, cl_embs)
            cached_gv[qid] = {
                **fw_r,
                "video_id": ref_vid,
                "fd": fd_r,
                "dense_ts": d_ts_r,
                "dense_scores": d_sc_r,
                "dense_fd": ({b: dense_fd_r[b] for b in BACKBONE_DIMS_3BB if b in dense_fd_r} if dense_fd_r is not None else None),
            }

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    helper = JointVPGTransformerGrounder([grounder.models[0].to("cpu")], device="cpu", apply_order_projection=True)
    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "helper": helper,
        "e2e": cached_e2e,
        "gv": cached_gv,
        "fwd_lat": _stats_ms(fwd_ms),
        "peak_vram_alloc_mib": peak_alloc,
        "peak_vram_res_mib": peak_res,
    }


def _eval_variant(
    cached: Mapping[str, Any],
    cap_queries: Sequence[Mapping[str, Any]],
    *,
    enabled: bool,
    anchor_mode: str = "clause_frame",
    consensus_thresh: float = 0.65,
    window_margin_sec: float = 4.0,
    min_window_points: int = 4,
    score_quantile: float = 0.65,
    blend_alpha: float = 0.50,
) -> dict[str, Any]:
    helper = cached["helper"]
    e2e_preds: dict[str, Any] = {}
    gv_preds: dict[str, Any] = {}
    decode_ms: list[float] = []
    win_pts_all: list[int] = []
    applied_count = 0
    insufficient_cov_count = 0
    high_cons_count = 0

    def _run_one(entry: Mapping[str, Any], cids, etxts, rels, cl_embs, *, track_stats: bool) -> tuple[list[dict[str, Any]], float]:
        nonlocal applied_count, insufficient_cov_count, high_cons_count
        if anchor_mode == "anchor_frame":
            spans_sec, meta = refine_single_disagreement_event_anchor_frame(
                entry["base_spans"],
                entry["consensus"],
                entry["dense_ts"],
                entry["dense_scores"],
                entry.get("dense_fd"),
                entry["dur"],
                enabled=enabled,
                consensus_thresh=consensus_thresh,
                window_margin_sec=window_margin_sec,
                min_window_points=min_window_points,
                score_quantile=score_quantile,
                blend_alpha=blend_alpha,
                relations_to_prev=rels,
            )
        else:
            spans_sec, meta = refine_single_disagreement_event_with_dense_pts(
                entry["base_spans"],
                entry["consensus"],
                entry["dense_ts"],
                entry["dense_scores"],
                entry["dur"],
                enabled=enabled,
                consensus_thresh=consensus_thresh,
                window_margin_sec=window_margin_sec,
                min_window_points=min_window_points,
                score_quantile=score_quantile,
                blend_alpha=blend_alpha,
                relations_to_prev=rels,
            )
        if track_stats:
            if meta.get("applied"):
                applied_count += 1
                win_pts_all.append(int(meta.get("window_pts_count", 0)))
            elif meta.get("reason") == "insufficient_dense_coverage":
                insufficient_cov_count += 1
                win_pts_all.append(int(meta.get("window_pts_count", 0)))
            elif meta.get("reason") == "high_consensus":
                high_cons_count += 1
            elif "window_pts_count" in meta and int(meta["window_pts_count"]) > 0:
                win_pts_all.append(int(meta["window_pts_count"]))

        res = helper._build_chain_result(
            entry["ts"], entry["dur"], spans_sec, entry["clause_scores"],
            cids, etxts, rels, entry["eff_ords"],
        )
        sa = JointVPGTransformerGrounder._compute_span_align_score(
            entry["ts"], res.spans, {b: entry["fd"][b] for b in BACKBONE_DIMS_3BB},
            cl_embs, tuple(BACKBONE_DIMS_3BB.keys()),
        )
        return [dict(sp.to_dict()) for sp in res.spans], float(sa)

    for q in cap_queries:
        qid = str(q["query_id"])
        ce = cached["e2e"][qid]
        cids, etxts, rels, cl_embs = ce["cids"], ce["etxts"], ce["rels"], ce["cl_embs"]
        t0 = time.perf_counter()

        entries = []
        for idx_v, vid in enumerate(ce["ordered_vids"]):
            h = ce["head"][vid]
            sp_dicts, sa = _run_one(h, cids, etxts, rels, cl_embs, track_stats=(idx_v == 0))
            entries.append({"video_id": vid, "s1_score": h["s1_score"], "span_align": sa, "event_spans": sp_dicts})

        if len(entries) >= 2:
            a_vals = [e["span_align"] for e in entries]
            mu_a, sd_a = float(np.mean(a_vals)), max(1e-4, float(np.std(a_vals)))
            entries.sort(key=lambda e: -(e["s1_score"] + 1.0 * ((e["span_align"] - mu_a) / sd_a)))
        ordered = entries + [{"video_id": v, "event_spans": []} for v, _ in ce["tail"]]
        e2e_preds[qid] = {
            "ranked_video_ids": [e["video_id"] for e in ordered],
            "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
        }
        decode_ms.append((time.perf_counter() - t0) * 1000.0)

        cg = cached["gv"][qid]
        gsp, _ = _run_one(cg, cids, etxts, rels, cl_embs, track_stats=False)
        gv_preds[qid] = {
            "ranked_video_ids": [cg["video_id"]],
            "top_k_results": [{"video_id": cg["video_id"], "event_spans": gsp}],
        }

    metrics = _detailed_bucket_metrics(cap_queries, e2e_preds, gv_preds)
    short_m = _short_event_metrics(cap_queries, e2e_preds, short_sec=10.0)
    diag_b = diagnose_predictions_by_bucket(cap_queries, e2e_preds)
    per_q_e2e = [int(_detailed_bucket_metrics([q], e2e_preds, gv_preds)["ALL"]["e2e_fc1"]) for q in cap_queries]

    wp_arr = np.asarray(win_pts_all, dtype=np.float64)
    wp_stats = {
        "count": int(wp_arr.size),
        "min": int(wp_arr.min()) if wp_arr.size else 0,
        "median": round(float(np.median(wp_arr)), 1) if wp_arr.size else 0.0,
        "p95": round(float(np.percentile(wp_arr, 95)), 1) if wp_arr.size else 0.0,
        "max": int(wp_arr.max()) if wp_arr.size else 0,
    }
    return {
        "metrics": metrics,
        "short_lt10s": short_m,
        "diag_1miss_all": int(diag_b["by_bucket"]["ALL"]["m1"]),
        "diag_multi_miss_all": int(diag_b["by_bucket"]["ALL"]["mm"]),
        "decode_lat": _stats_ms(decode_ms),
        "top1_refinement_stats": {
            "applied": applied_count,
            "insufficient_dense_coverage": insufficient_cov_count,
            "high_consensus": high_cons_count,
            "window_pts_stats": wp_stats,
        },
        "per_q_e2e": per_q_e2e,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate single-event low-consensus dense PTS boundary refinement")
    parser.add_argument("--split", default="tune", choices=("tune", "valid_confirm"))
    parser.add_argument("--model-dir", default="work/activitynet_videocomp_20261124/vpg_sota_v3_span2d")
    parser.add_argument("--out", "--out-json", dest="out", default=None)
    args = parser.parse_args()

    out_path = assert_receipt_path_available(
        Path(args.out) if args.out else default_unique_receipt_path("boundary_refine_ablation")
    )

    work_root = Path("work/activitynet_videocomp_20261124")
    model_dir = Path(args.model_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)
    manifest = json.loads((work_root / "splits" / f"{args.split}_manifest.json").read_text(encoding="utf-8"))
    store48 = _load_split_feature_store(work_root, args.split)
    dense128_fdata = _load_dense128_frame_data(work_root, args.split)
    print(f"[setup] split={args.split} dense128_videos={len(dense128_fdata)}", flush=True)

    s1 = _compute_stage1_calibrated_rankings(manifest, store48, qb, hp, top_k_cand=20)
    cap_queries = sorted(list(s1["ctx"]["cap_queries"]), key=lambda r: str(r["query_id"]))
    sg_ids = [str(q.get("source_group_id") or q["video_id"]) for q in cap_queries]

    cached = _freeze_baseline_cache(
        model_dir=model_dir,
        cap_queries=cap_queries,
        ranked_by_qid=s1["ranked_by_qid"],
        store48=store48,
        dense128_fdata=dense128_fdata,
        top_k_rerank=8,
        device=device,
    )
    print(f"[frozen] fwd_p95={cached['fwd_lat']['p95_ms']}ms | VRAM={cached['peak_vram_alloc_mib']} / {cached['peak_vram_res_mib']} MiB", flush=True)

    base_res = _eval_variant(cached, cap_queries, enabled=False)
    base_all = base_res["metrics"]["ALL"]
    base_k4 = base_res["metrics"]["K>=4"]
    print(
        f"[baseline OFF] VH@1={base_all['vh1']}/400 | E2E FC@1={base_all['e2e_fc1']}/400 ({round(base_all['e2e_fc1_rate']*100, 2)}%) "
        f"| GV={base_all['gv_fc1']}/400 | K>=4={base_k4['e2e_fc1']}/{base_k4['n']} "
        f"| <10s_ev={base_res['short_lt10s']['short_events_hit']}/{base_res['short_lt10s']['short_events_total']} "
        f"({base_res['short_lt10s']['short_events_hit_pct']}%) | 1-miss={base_res['diag_1miss_all']}",
        flush=True,
    )

    grid = [
        (ct, ba, sq)
        for ct in (0.55, 0.65, 0.75)
        for ba in (0.35, 0.50, 0.75)
        for sq in (0.55, 0.65, 0.75)
    ]

    sweep_rows: list[dict[str, Any]] = []
    best_candidate: dict[str, Any] | None = None
    best_by_mode: dict[str, dict[str, Any] | None] = {"clause_frame": None, "anchor_frame": None}
    for mode_name in ("clause_frame", "anchor_frame"):
        for ct, ba, sq in grid:
            r = _eval_variant(
                cached,
                cap_queries,
                enabled=True,
                anchor_mode=mode_name,
                consensus_thresh=ct,
                window_margin_sec=4.0,
                min_window_points=4,
                score_quantile=sq,
                blend_alpha=ba,
            )
            m_all = r["metrics"]["ALL"]
            m_k4 = r["metrics"]["K>=4"]
            rescued = [str(cap_queries[i]["query_id"]) for i in range(len(cap_queries)) if base_res["per_q_e2e"][i] == 0 and r["per_q_e2e"][i] == 1]
            broken = [str(cap_queries[i]["query_id"]) for i in range(len(cap_queries)) if base_res["per_q_e2e"][i] == 1 and r["per_q_e2e"][i] == 0]
            net = len(rescued) - len(broken)
            ci = paired_source_group_bootstrap_ci(r["per_q_e2e"], base_res["per_q_e2e"], sg_ids, n_resamples=2000, seed=42)
            gate_pass = (net > 0) and (int(m_k4["e2e_fc1"]) >= int(base_k4["e2e_fc1"])) and (cached["peak_vram_alloc_mib"] <= 6144.0)
            row = {
                "anchor_mode": mode_name,
                "consensus_thresh": ct,
                "blend_alpha": ba,
                "score_quantile": sq,
                "e2e_fc1": int(m_all["e2e_fc1"]),
                "e2e_fc1_pct": round(float(m_all["e2e_fc1_rate"]) * 100.0, 2),
                "gv_fc1": int(m_all["gv_fc1"]),
                "gv_fc1_pct": round(float(m_all["gv_fc1_rate"]) * 100.0, 2),
                "vh1": int(m_all["vh1"]),
                "k3_fc1": int(r["metrics"]["K=3"]["e2e_fc1"]),
                "k4_fc1": int(r["metrics"]["K=4"]["e2e_fc1"]),
                "k5p_fc1": int(r["metrics"]["K>=5"]["e2e_fc1"]),
                "k4p_fc1": int(m_k4["e2e_fc1"]),
                "pe_pct": round(float(m_all["e2e_pe_rate"]) * 100.0, 2),
                "short_lt10s": r["short_lt10s"],
                "diag_1miss_all": r["diag_1miss_all"],
                "net": net,
                "rescued_count": len(rescued),
                "broken_count": len(broken),
                "rescued_qids": rescued,
                "broken_qids": broken,
                "ci95_pp": [round(float(ci["ci95_low"]) * 100.0, 2), round(float(ci["ci95_high"]) * 100.0, 2)],
                "decode_p95_ms": r["decode_lat"]["p95_ms"],
                "top1_refinement_stats": r["top1_refinement_stats"],
                "gate_pass": gate_pass,
            }
            sweep_rows.append(row)
            print(
                f"  [{mode_name} ct={ct:.2f} ba={ba:.2f} sq={sq:.2f}] FC@1={row['e2e_fc1']}/400 (net={net:+d}, +{len(rescued)}/-{len(broken)}, CI={row['ci95_pp']}) "
                f"| K>=4={row['k4p_fc1']} | <10s={row['short_lt10s']['short_events_hit']}/{row['short_lt10s']['short_events_total']} "
                f"| applied={row['top1_refinement_stats']['applied']} | gate={gate_pass}",
                flush=True,
            )
            mode_best = best_by_mode[mode_name]
            if mode_best is None or (row["net"], -row["broken_count"], row["k4p_fc1"], row["short_lt10s"]["short_events_hit"]) > (
                mode_best["net"], -mode_best["broken_count"], mode_best["k4p_fc1"], mode_best["short_lt10s"]["short_events_hit"]
            ):
                best_by_mode[mode_name] = row
            if gate_pass and (best_candidate is None or (row["net"], -row["broken_count"], row["k4p_fc1"]) > (best_candidate["net"], -best_candidate["broken_count"], best_candidate["k4p_fc1"])):
                best_candidate = row

    provenance = collect_provenance(
        harness_version="boundary_refine_3branch_v2",
        workload={"split": args.split, "n_queries": len(cap_queries), "branches": ["champion_off", "clause_frame", "anchor_frame"]},
    )
    receipt = {
        "provenance": provenance,
        "timestamp": provenance["timestamp"],
        "split": args.split,
        "hardware": provenance["hardware"],
        "model_dir": str(model_dir),
        "checkpoint_sha256": _sha256_dir(model_dir),
        "dense128_videos_count": len(dense128_fdata),
        "fwd_lat_ms": cached["fwd_lat"],
        "peak_vram_alloc_mib": cached["peak_vram_alloc_mib"],
        "peak_vram_res_mib": cached["peak_vram_res_mib"],
        "baseline_off": {k: v for k, v in base_res.items() if k != "per_q_e2e"},
        "best_by_mode": best_by_mode,
        "sweep_results": sweep_rows,
        "best_gate_candidate": best_candidate,
    }
    write_json_exclusive(out_path, receipt)
    print(f"[done] Saved receipt to {out_path} | best_gate_candidate={best_candidate is not None}", flush=True)


if __name__ == "__main__":
    main()
