"""Controlled Zero-Leakage Ablation for H2: Frozen-Grid 2D-IoU-Gated Mode & Soft-Overlap DP Decoding."""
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

from scripts.ablate_h1_multiscale_fusion import (
    BACKBONE_DIMS_3BB,
    _detailed_bucket_metrics,
    _stats_ms,
)
from scripts.run_activitynet_grounder_upgrade import (
    _build_or_load_tune_query_bank,
    _compute_stage1_calibrated_rankings,
    _load_locked_stage1_hparams,
)
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.evaluation.multievent_evaluator import paired_source_group_bootstrap_ci
from videntra.localization.vpg_transformer import (
    RELATION_TO_ID,
    JointVPGTransformerGrounder,
    refine_spans_with_2d_iou_map,
)

H2_GATED_GRID: list[tuple[float, float]] = [
    (g, b)
    for g in (0.05, 0.10, 0.15, 0.20)
    for b in (0.5, 1.0)
]


@torch.no_grad()
def _forward_items_with_2d(
    grounder: JointVPGTransformerGrounder,
    items: Sequence[Mapping[str, Any]],
    clause_embs: Mapping[str, np.ndarray],
    *,
    cids: Sequence[str],
    etxts: Sequence[str],
    rels: Sequence[str],
) -> list[dict[str, Any]]:
    """Run batch forward across ensemble seeds returning both 1D spans and 2D quality maps."""
    b_sz = len(items)
    if b_sz == 0:
        return []
    m_v = len(items[0]["timestamps_sec"])
    k_ev = len(cids)
    n_m = float(len(grounder.models))

    word_counts = np.array([max(1.0, float(len(t.split()))) for t in etxts], dtype=np.float32)
    ws_b = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).expand(b_sz, -1).to(grounder.device)
    rel_b = torch.tensor([[RELATION_TO_ID.get(r, 1) for r in rels]], dtype=torch.long, device=grounder.device).expand(b_sz, -1)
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
    t2d_batch = t2d_acc / n_m  # type: ignore[operator]
    p05_batch = p05_acc / n_m  # type: ignore[operator]
    clause_batch = clause_acc / n_m

    out_items: list[dict[str, Any]] = []
    for bi in range(b_sz):
        f_ords = items[bi].get("frame_ordinals")
        eff_ords = [int(f_ords[i]) for i in range(m_v)] if (f_ords and len(f_ords) == m_v) else list(range(m_v))
        out_items.append({
            "ts": ts_list[bi],
            "dur": durs[bi],
            "reg_spans": spans_batch[bi],
            "t2d": t2d_batch[bi],
            "p05": p05_batch[bi],
            "ta": ta_np,
            "tb": tb_np,
            "clause_scores": clause_batch[bi],
            "eff_ords": eff_ords,
        })
    return out_items


def _collect_span2d_cache(
    *,
    model_dir: Path,
    cap_queries: Sequence[Mapping[str, Any]],
    ranked_by_qid: Mapping[str, Sequence[tuple[str, float]]],
    store48: Mapping[str, Any],
    top_k_rerank: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run GPU inference once for 1D baseline timing and 1D+2D forward caching."""
    fdata48, tmap, tvecs = store48["frame_data"], store48["text_str_to_idx"], store48["text_vecs"]
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    grounder = JointVPGTransformerGrounder.from_dirs([model_dir], device=device, apply_order_projection=True)
    cached_e2e: dict[str, Any] = {}
    cached_gv: dict[str, Any] = {}
    lat_1d_ms: list[float] = []
    lat_1d2d_ms: list[float] = []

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

        # Measure real 1D-only latency
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        grounder.span2d_mode = "off"
        _ = grounder.localize_batch_with_signals(
            items48, cl_embs, clause_ids=cids, clause_texts=etxts, relations_to_prev=rels
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_1d_ms.append((time.perf_counter() - t0) * 1000.0)

        # Measure real 1D+2D forward pass and cache outputs
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        fwds = _forward_items_with_2d(grounder, items48, cl_embs, cids=cids, etxts=etxts, rels=rels)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_1d2d_ms.append((time.perf_counter() - t1) * 1000.0)

        head_by_vid: dict[str, dict[str, Any]] = {}
        ordered_vids: list[str] = []
        for (vid_s, s1_sc), it, fw in zip(meta48, items48, fwds):
            ordered_vids.append(vid_s)
            head_by_vid[vid_s] = {
                **fw,
                "video_id": vid_s,
                "s1_score": s1_sc,
                "fd": it["fd"],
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
            fw_r = _forward_items_with_2d(grounder, it_r, cl_embs, cids=cids, etxts=etxts, rels=rels)[0]
            cached_gv[qid] = {**fw_r, "video_id": ref_vid, "fd": fd_r}

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    # Keep a lightweight CPU helper grounder strictly for `_build_chain_result(..., span2d_mode="off")` formatting
    helper = JointVPGTransformerGrounder([grounder.models[0].to("cpu")], device="cpu", apply_order_projection=True)
    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "helper": helper,
        "e2e": cached_e2e,
        "gv": cached_gv,
        "lat_1d": _stats_ms(lat_1d_ms),
        "lat_1d2d": _stats_ms(lat_1d2d_ms),
        "peak_vram_alloc_mib": peak_alloc,
        "peak_vram_res_mib": peak_res,
    }


def _decode_entry(
    helper: JointVPGTransformerGrounder,
    entry: Mapping[str, Any],
    *,
    cids: Sequence[str],
    etxts: Sequence[str],
    rels: Sequence[str],
    cl_embs: Mapping[str, np.ndarray],
    span2d_mode: str,
    gain_thresh: float,
    blend_alpha: float,
) -> tuple[list[dict[str, Any]], float]:
    spans_sec = entry["reg_spans"]
    if span2d_mode != "off":
        spans_sec = refine_spans_with_2d_iou_map(
            spans_sec,
            entry["t2d"],
            entry["p05"],
            entry["ta"],
            entry["tb"],
            entry["ts"],
            entry["dur"],
            gain_thresh=gain_thresh,
            blend_alpha=blend_alpha,
            use_pairwise_dp=(span2d_mode == "dp"),
        )
    res = helper._build_chain_result(
        entry["ts"],
        entry["dur"],
        spans_sec,
        entry["clause_scores"],
        cids,
        etxts,
        rels,
        entry["eff_ords"],
    )
    sa = JointVPGTransformerGrounder._compute_span_align_score(
        entry["ts"],
        res.spans,
        {b: entry["fd"][b] for b in BACKBONE_DIMS_3BB},
        cl_embs,
        tuple(BACKBONE_DIMS_3BB.keys()),
    )
    return [dict(sp.to_dict()) for sp in res.spans], float(sa)


def _eval_h2_variant(
    cached: Mapping[str, Any],
    cap_queries: Sequence[Mapping[str, Any]],
    *,
    span2d_mode: str,
    gain_thresh: float = 0.10,
    blend_alpha: float = 1.0,
) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
    helper = cached["helper"]
    e2e_preds: dict[str, Any] = {}
    gv_preds: dict[str, Any] = {}
    decode_ms: list[float] = []

    for q in cap_queries:
        qid = str(q["query_id"])
        ce = cached["e2e"][qid]
        cids, etxts, rels, cl_embs = ce["cids"], ce["etxts"], ce["rels"], ce["cl_embs"]
        t0 = time.perf_counter()

        entries = []
        for vid in ce["ordered_vids"]:
            h = ce["head"][vid]
            sp_dicts, sa = _decode_entry(
                helper, h, cids=cids, etxts=etxts, rels=rels, cl_embs=cl_embs,
                span2d_mode=span2d_mode, gain_thresh=gain_thresh, blend_alpha=blend_alpha,
            )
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
        gsp, _ = _decode_entry(
            helper, cg, cids=cids, etxts=etxts, rels=rels, cl_embs=cl_embs,
            span2d_mode=span2d_mode, gain_thresh=gain_thresh, blend_alpha=blend_alpha,
        )
        gv_preds[qid] = {
            "ranked_video_ids": [cg["video_id"]],
            "top_k_results": [{"video_id": cg["video_id"], "event_spans": gsp}],
        }

    metrics = _detailed_bucket_metrics(cap_queries, e2e_preds, gv_preds)
    per_q_e2e = [int(_detailed_bucket_metrics([q], e2e_preds, gv_preds)["ALL"]["e2e_fc1"]) for q in cap_queries]
    return metrics, per_q_e2e, _stats_ms(decode_ms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="tune", choices=("tune", "valid_confirm"))
    parser.add_argument("--single-model", default="", choices=("", "vpg_sota_v3_span2d", "vpg_sota_v4_span2d"))
    parser.add_argument("--single-config", default="", help="Optional mode,gain_thresh,blend_alpha (e.g. gated,0.2,1.0).")
    parser.add_argument("--out", type=Path, default=Path("work/experiments/vpg_chain_upgrade_20261203/h2_tune400_ablation.json"))
    args = parser.parse_args()

    work_root = Path("work/activitynet_videocomp_20261124")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)
    manifest = json.loads((work_root / "splits" / f"{args.split}_manifest.json").read_text(encoding="utf-8"))
    store48 = _load_split_feature_store(work_root, args.split)
    s1 = _compute_stage1_calibrated_rankings(manifest, store48, qb, hp, top_k_cand=20)
    cap_queries = sorted(list(s1["ctx"]["cap_queries"]), key=lambda r: str(r["query_id"]))
    sg_ids = [str(q.get("source_group_id") or q["video_id"]) for q in cap_queries]

    all_models = {
        "vpg_sota_v3_span2d": work_root / "vpg_sota_v3_span2d",
        "vpg_sota_v4_span2d": work_root / "vpg_sota_v4_span2d",
    }
    models = {args.single_model: all_models[args.single_model]} if args.single_model else all_models
    if args.single_config.strip():
        m_s, g_s, b_s = [x.strip() for x in args.single_config.split(",")]
        configs: list[tuple[str, float, float]] = [(m_s, float(g_s), float(b_s))]
    else:
        configs = [("dp", 0.0, 1.0)] + [("gated", g, b) for g, b in H2_GATED_GRID]
    report: dict[str, Any] = {"split": args.split, "models": {}}
    ref_off_hits: dict[str, list[int]] = {}

    for m_name, m_dir in models.items():
        cached = _collect_span2d_cache(
            model_dir=m_dir,
            cap_queries=cap_queries,
            ranked_by_qid=s1["ranked_by_qid"],
            store48=store48,
            top_k_rerank=8,
            device=device,
        )
        m_off, hits_off, _ = _eval_h2_variant(cached, cap_queries, span2d_mode="off")
        ref_off_hits[m_name] = hits_off
        print(
            f"[{m_name} {args.split} 400q] 1D-off={m_off['ALL']['e2e_fc1']}/400 "
            f"(K3={m_off['K=3']['e2e_fc1']}, K4={m_off['K=4']['e2e_fc1']}, K5+={m_off['K>=5']['e2e_fc1']}, "
            f"K4+={m_off['K>=4']['e2e_fc1']}, GV={m_off['ALL']['gv_fc1']}/400)",
            flush=True,
        )

        rows: list[dict[str, Any]] = []
        best_row = None
        for mode, gt, bl in configs:
            m_cfg, hits_cfg, dms = _eval_h2_variant(
                cached, cap_queries, span2d_mode=mode, gain_thresh=gt, blend_alpha=bl
            )
            ci_own = paired_source_group_bootstrap_ci(hits_cfg, hits_off, sg_ids)
            base_v3 = ref_off_hits.get("vpg_sota_v3_span2d", hits_off)
            ci_v3 = paired_source_group_bootstrap_ci(hits_cfg, base_v3, sg_ids)
            rescued = [str(cap_queries[i]["query_id"]) for i in range(len(cap_queries)) if hits_off[i] == 0 and hits_cfg[i] == 1]
            lost = [str(cap_queries[i]["query_id"]) for i in range(len(cap_queries)) if hits_off[i] == 1 and hits_cfg[i] == 0]
            row = {
                "span2d_mode": mode,
                "gain_thresh": gt,
                "blend_alpha": bl,
                "metrics": m_cfg,
                "decode_overhead_ms": dms,
                "ci95_vs_own_off": ci_own,
                "ci95_vs_v3_off": ci_v3,
                "rescued_qids": rescued,
                "lost_qids": lost,
            }
            rows.append(row)
            print(
                f"  H2(mode={mode}, g={gt}, b={bl}): E2E={m_cfg['ALL']['e2e_fc1']}/400 "
                f"(K3={m_cfg['K=3']['e2e_fc1']}, K4={m_cfg['K=4']['e2e_fc1']}, K5+={m_cfg['K>=5']['e2e_fc1']}, K4+={m_cfg['K>=4']['e2e_fc1']}) "
                f"| GV={m_cfg['ALL']['gv_fc1']}/400 | net={ci_own['net']} (+{ci_own['rescued']}/-{ci_own['lost']}) "
                f"vs_v3={ci_v3['net']}",
                flush=True,
            )
            if best_row is None or (m_cfg["ALL"]["e2e_fc1"], m_cfg["K>=4"]["e2e_fc1"], -len(lost)) > (
                best_row["metrics"]["ALL"]["e2e_fc1"], best_row["metrics"]["K>=4"]["e2e_fc1"], -len(best_row["lost_qids"])
            ):
                best_row = row

        report["models"][m_name] = {
            "baseline_off": m_off,
            "timing": {"lat_1d_only": cached["lat_1d"], "lat_1d_plus_2d": cached["lat_1d2d"]},
            "peak_vram_alloc_mib": cached["peak_vram_alloc_mib"],
            "peak_vram_res_mib": cached["peak_vram_res_mib"],
            "h2_grid": rows,
            "best_h2": best_row,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
