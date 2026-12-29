"""Controlled Zero-Leakage Ablation for H1: Seed-Consensus Multi-Scale 48f + 128f Span Fusion."""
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

from scripts.run_activitynet_grounder_upgrade import (
    _build_or_load_tune_query_bank,
    _compute_stage1_calibrated_rankings,
    _load_locked_stage1_hparams,
)
from videntra.storage.feature_store import (
    load_dense128_frame_data as _load_dense128_frame_data,
    load_split_feature_store as _load_split_feature_store,
)
from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.localization.vpg_transformer import (
    JointVPGTransformerGrounder,
    fuse_multiscale_event_chains,
)

BACKBONE_DIMS_3BB: dict[str, int] = {"pe_bigg": 1280, "pe_l": 1024, "sig400": 1152}

H1_GRID: list[tuple[float, float, float]] = [
    (0.0, 0.5, 0.0),
    (4.0, 0.5, 0.0),
    (6.0, 0.5, 0.0),
    (4.0, 0.5, 0.15),
    (6.0, 0.45, 0.20),
]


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


def _detailed_bucket_metrics(
    queries: Sequence[Mapping[str, Any]],
    e2e_preds: Mapping[str, Any],
    gv_preds: Mapping[str, Any],
) -> dict[str, Any]:
    bkts = ("ALL", "K=2", "K=3", "K=4", "K>=5", "K>=4")
    st: dict[str, dict[str, int]] = {
        b: {"n": 0, "vh1": 0, "e2e_fc1": 0, "gv_fc1": 0, "e2e_ev_ok": 0, "gv_ev_ok": 0, "ev_tot": 0}
        for b in bkts
    }
    for q in queries:
        qid = str(q["query_id"])
        gvid = str(q["video_id"])
        gevs = list(q["events"])
        k_ev = len(gevs)
        op = _extract_gt_strict_order_pairs(gevs, explicit_pairs=q.get("order_pairs"))

        ep = e2e_preds.get(qid) or {}
        evid = (ep.get("ranked_video_ids") or [""])[0]
        esp = ((ep.get("top_k_results") or [{}])[0]).get("event_spans") or []
        rv = (evid == gvid)
        ok_e, mc_e, _ = _check_candidate_full_chain(gevs, op, esp, tiou_threshold=0.5) if rv else (False, 0, False)

        gp = gv_preds.get(qid) or {}
        gsp = ((gp.get("top_k_results") or [{}])[0]).get("event_spans") or []
        ok_g, mc_g, _ = _check_candidate_full_chain(gevs, op, gsp, tiou_threshold=0.5) if gsp else (False, 0, False)

        keys = ["ALL", "K=3" if k_ev == 3 else ("K=4" if k_ev == 4 else ("K>=5" if k_ev >= 5 else "K=2"))]
        if k_ev >= 4:
            keys.append("K>=4")
        for b in keys:
            if b in st:
                st[b]["n"] += 1
                st[b]["vh1"] += int(rv)
                st[b]["e2e_fc1"] += int(ok_e)
                st[b]["gv_fc1"] += int(ok_g)
                st[b]["e2e_ev_ok"] += int(mc_e)
                st[b]["gv_ev_ok"] += int(mc_g)
                st[b]["ev_tot"] += int(k_ev)

    out: dict[str, Any] = {}
    for b, s in st.items():
        n = max(1, s["n"])
        et = max(1, s["ev_tot"])
        out[b] = {
            **s,
            "vh1_rate": round(s["vh1"] / n, 6),
            "e2e_fc1_rate": round(s["e2e_fc1"] / n, 6),
            "gv_fc1_rate": round(s["gv_fc1"] / n, 6),
            "e2e_pe_rate": round(s["e2e_ev_ok"] / et, 6),
            "gv_pe_rate": round(s["gv_ev_ok"] / et, 6),
        }
    return out


def _collect_48f_and_128f_cache(
    *,
    model_dir: Path,
    cap_queries: Sequence[Mapping[str, Any]],
    ranked_by_qid: Mapping[str, Sequence[tuple[str, float]]],
    store48: Mapping[str, Any],
    dense128: Mapping[str, Any],
    top_k_rerank: int,
    c2f_top_k: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run real GPU forward passes once for 48f (Top-8 + ref) and 128f (C2F Top-5 + ref)."""
    fdata48, tmap, tvecs = store48["frame_data"], store48["text_str_to_idx"], store48["text_vecs"]
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    grounder = JointVPGTransformerGrounder.from_dirs([model_dir], device=device, apply_order_projection=True)
    cached_e2e: dict[str, Any] = {}
    cached_gv: dict[str, Any] = {}
    lat_base_c2f_ms: list[float] = []
    lat_base_48f_ms: list[float] = []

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
                })
                meta48.append((str(vid), float(s1_sc), dur_v))
            else:
                tail.append((str(vid), float(s1_sc)))

        out48 = grounder.localize_batch_with_signals(
            items48, cl_embs, clause_ids=cids, clause_texts=etxts, relations_to_prev=rels
        )
        cons48 = list(grounder.last_batch_seed_consensus)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_base_48f_ms.append((time.perf_counter() - t0) * 1000.0)

        head_by_vid: dict[str, dict[str, Any]] = {}
        ordered_head_vids: list[str] = []
        for (vid_s, s1_sc, dur_v), (res48, vm48, sa48), c48 in zip(meta48, out48, cons48):
            ordered_head_vids.append(vid_s)
            head_by_vid[vid_s] = {
                "video_id": vid_s,
                "s1_score": s1_sc,
                "duration_sec": dur_v,
                "coarse_res": res48,
                "coarse_vm": float(vm48),
                "coarse_sa": float(sa48),
                "coarse_cons": c48.copy(),
                "fine": None,
            }

        # Select Top-c2f_top_k blindly using Stage-1 + coarse VPG (same rule as export/unified_pipeline)
        a_vals = [head_by_vid[v]["coarse_sa"] for v in ordered_head_vids]
        mu_a, sd_a = float(np.mean(a_vals)), max(1e-4, float(np.std(a_vals)))
        ranked_for_c2f = sorted(
            ordered_head_vids,
            key=lambda v: -(head_by_vid[v]["s1_score"] + 1.0 * ((head_by_vid[v]["coarse_sa"] - mu_a) / sd_a)),
        )[:c2f_top_k]

        items128, meta128 = [], []
        for vid_s in ranked_for_c2f:
            fd128 = dense128.get(f"full::{vid_s}")
            if fd128 is None:
                continue
            ts128 = fd128["pts_sec"].astype(np.float64)
            dur128 = max(float(fd128.get("duration", 0.0)), float(ts128[-1]))
            items128.append({
                "timestamps_sec": ts128,
                "duration_sec": dur128,
                "frame_embeddings_by_backbone": {b: fd128[b] for b in BACKBONE_DIMS_3BB},
                "frame_ordinals": fd128["ordinals"].tolist(),
            })
            meta128.append((vid_s, fd128))
        if items128:
            out128 = grounder.localize_batch_with_signals(
                items128, cl_embs, clause_ids=cids, clause_texts=etxts, relations_to_prev=rels
            )
            cons128 = list(grounder.last_batch_seed_consensus)
            for (vid_s, fd128), (res128, vm128, sa128), c128 in zip(meta128, out128, cons128):
                head_by_vid[vid_s]["fine"] = {
                    "res": res128,
                    "vm": float(vm128),
                    "sa": float(sa128),
                    "cons": c128.copy(),
                    "fd128": fd128,
                }
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_base_c2f_ms.append((time.perf_counter() - t0) * 1000.0)

        cached_e2e[qid] = {
            "ordered_vids": ordered_head_vids,
            "head": head_by_vid,
            "tail": tail,
            "cl_embs": cl_embs,
        }

        # Given-Video on ref video
        ref_vid = str(q["video_id"])
        gv_entry: dict[str, Any] = {"video_id": ref_vid}
        if ref_vid in head_by_vid:
            h_ref = head_by_vid[ref_vid]
            gv_entry["coarse_res"] = h_ref["coarse_res"]
            gv_entry["coarse_cons"] = h_ref["coarse_cons"]
            gv_entry["duration_sec"] = h_ref["duration_sec"]
        else:
            fd_r48 = fdata48[f"full::{ref_vid}"]
            ts_r48 = fd_r48["pts_sec"].astype(np.float64)
            dur_r48 = max(float(fd_r48.get("duration", 0.0)), float(ts_r48[-1]))
            res_r48, _ = grounder.localize_with_score(
                ts_r48, dur_r48, {b: fd_r48[b] for b in BACKBONE_DIMS_3BB}, cl_embs,
                clause_ids=cids, clause_texts=etxts, relations_to_prev=rels, frame_ordinals=fd_r48["ordinals"].tolist(),
            )
            gv_entry["coarse_res"] = res_r48
            gv_entry["coarse_cons"] = grounder.last_seed_consensus.copy()
            gv_entry["duration_sec"] = dur_r48

        if ref_vid in head_by_vid and head_by_vid[ref_vid]["fine"] is not None:
            gv_entry["fine_res"] = head_by_vid[ref_vid]["fine"]["res"]
            gv_entry["fine_cons"] = head_by_vid[ref_vid]["fine"]["cons"]
        else:
            fd_r128 = dense128.get(f"full::{ref_vid}")
            if fd_r128 is not None:
                ts_r128 = fd_r128["pts_sec"].astype(np.float64)
                dur_r128 = max(float(fd_r128.get("duration", 0.0)), float(ts_r128[-1]))
                res_r128, _ = grounder.localize_with_score(
                    ts_r128, dur_r128, {b: fd_r128[b] for b in BACKBONE_DIMS_3BB}, cl_embs,
                    clause_ids=cids, clause_texts=etxts, relations_to_prev=rels, frame_ordinals=fd_r128["ordinals"].tolist(),
                )
                gv_entry["fine_res"] = res_r128
                gv_entry["fine_cons"] = grounder.last_seed_consensus.copy()
            else:
                gv_entry["fine_res"] = None
                gv_entry["fine_cons"] = None
        cached_gv[qid] = gv_entry

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "e2e": cached_e2e,
        "gv": cached_gv,
        "lat_48f": _stats_ms(lat_base_48f_ms),
        "lat_c2f": _stats_ms(lat_base_c2f_ms),
        "peak_vram_alloc_mib": peak_alloc,
        "peak_vram_res_mib": peak_res,
    }


def _eval_variant_from_cache(
    cached: Mapping[str, Any],
    cap_queries: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    temp: float = 0.0,
    base_fine_w: float = 0.5,
    k4_bonus: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[int], dict[str, Any]]:
    """mode: '48f', 'c2f_replace', or 'h1_fused'."""
    e2e_preds: dict[str, Any] = {}
    gv_preds: dict[str, Any] = {}
    fusion_ms: list[float] = []

    for q in cap_queries:
        qid = str(q["query_id"])
        ce = cached["e2e"][qid]
        cl_embs = ce["cl_embs"]
        tf0 = time.perf_counter()

        entries = []
        for vid in ce["ordered_vids"]:
            h = ce["head"][vid]
            if mode == "48f" or h["fine"] is None:
                res_use = h["coarse_res"]
                sa_use = h["coarse_sa"]
            elif mode == "c2f_replace":
                res_use = h["fine"]["res"]
                sa_use = h["fine"]["sa"]
            else:
                res_use = fuse_multiscale_event_chains(
                    h["coarse_res"],
                    h["fine"]["res"],
                    coarse_consensus=h["coarse_cons"],
                    fine_consensus=h["fine"]["cons"],
                    duration_sec=h["duration_sec"],
                    temp=temp,
                    base_fine_weight=base_fine_w,
                    k4_fine_bonus=k4_bonus,
                )
                fd128 = h["fine"]["fd128"]
                sa_use = JointVPGTransformerGrounder._compute_span_align_score(
                    fd128["pts_sec"].astype(np.float64),
                    res_use.spans,
                    {b: fd128[b] for b in BACKBONE_DIMS_3BB},
                    cl_embs,
                    tuple(BACKBONE_DIMS_3BB.keys()),
                )
            entries.append({
                "video_id": vid,
                "s1_score": h["s1_score"],
                "span_align": sa_use,
                "event_spans": [dict(sp.to_dict()) for sp in res_use.spans],
            })
        if len(entries) >= 2:
            a_vals = [e["span_align"] for e in entries]
            mu_a, sd_a = float(np.mean(a_vals)), max(1e-4, float(np.std(a_vals)))
            entries.sort(key=lambda e: -(e["s1_score"] + 1.0 * ((e["span_align"] - mu_a) / sd_a)))
        ordered = entries + [{"video_id": v, "event_spans": []} for v, _ in ce["tail"]]
        e2e_preds[qid] = {
            "ranked_video_ids": [e["video_id"] for e in ordered],
            "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
        }
        fusion_ms.append((time.perf_counter() - tf0) * 1000.0)

        cg = cached["gv"][qid]
        if mode == "48f" or cg["fine_res"] is None:
            res_g = cg["coarse_res"]
        elif mode == "c2f_replace":
            res_g = cg["fine_res"]
        else:
            res_g = fuse_multiscale_event_chains(
                cg["coarse_res"],
                cg["fine_res"],
                coarse_consensus=cg["coarse_cons"],
                fine_consensus=cg["fine_cons"],
                duration_sec=cg["duration_sec"],
                temp=temp,
                base_fine_weight=base_fine_w,
                k4_fine_bonus=k4_bonus,
            )
        gv_preds[qid] = {
            "ranked_video_ids": [cg["video_id"]],
            "top_k_results": [{"video_id": cg["video_id"], "event_spans": [dict(sp.to_dict()) for sp in res_g.spans]}],
        }

    metrics = _detailed_bucket_metrics(cap_queries, e2e_preds, gv_preds)
    per_q_e2e = [
        int(_detailed_bucket_metrics([q], e2e_preds, gv_preds)["ALL"]["e2e_fc1"])
        for q in cap_queries
    ]
    return metrics, e2e_preds, gv_preds, per_q_e2e, _stats_ms(fusion_ms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="tune", choices=("tune", "valid_confirm"))
    parser.add_argument("--single-config", default="", help="Optional comma-separated temp,base_fine_weight,k4_bonus (e.g. 4.0,0.5,0.15).")
    parser.add_argument("--out", type=Path, default=Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune400_ablation.json"))
    args = parser.parse_args()

    grid = list(H1_GRID)
    if args.single_config.strip():
        t_s, bf_s, k4_s = [float(x.strip()) for x in args.single_config.split(",")]
        grid = [(t_s, bf_s, k4_s)]

    work_root = Path("work/activitynet_videocomp_20261124")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)
    tune_manifest = json.loads((work_root / "splits" / f"{args.split}_manifest.json").read_text(encoding="utf-8"))
    store48 = _load_split_feature_store(work_root, args.split)
    dense128 = _load_dense128_frame_data(work_root, args.split, 128)
    s1 = _compute_stage1_calibrated_rankings(tune_manifest, store48, qb, hp, top_k_cand=20)
    cap_queries = sorted(list(s1["ctx"]["cap_queries"]), key=lambda r: str(r["query_id"]))
    sg_ids = [str(q.get("source_group_id") or q["video_id"]) for q in cap_queries]

    models = {
        "vpg_sota_v3": work_root / "vpg_sota_v3",
        "vpg_sota_v4_rl": work_root / "vpg_sota_v4" / "rl",
    }
    report: dict[str, Any] = {"models": {}}
    ref_48_hits: dict[str, list[int]] = {}
    ref_48_metrics: dict[str, Any] = {}

    for m_name, m_dir in models.items():
        cached = _collect_48f_and_128f_cache(
            model_dir=m_dir,
            cap_queries=cap_queries,
            ranked_by_qid=s1["ranked_by_qid"],
            store48=store48,
            dense128=dense128,
            top_k_rerank=8,
            c2f_top_k=5,
            device=device,
        )
        m48, p48, _, hits48, _ = _eval_variant_from_cache(cached, cap_queries, mode="48f")
        mc2f, pc2f, _, hitsc2f, _ = _eval_variant_from_cache(cached, cap_queries, mode="c2f_replace")
        ref_48_hits[m_name] = hits48
        ref_48_metrics[m_name] = m48
        ci_c2f_vs_48 = paired_source_group_bootstrap_ci(hitsc2f, hits48, sg_ids)

        print(f"[{m_name} Tune 400q] 48f={m48['ALL']['e2e_fc1']}/400 (K4+={m48['K>=4']['e2e_fc1']}/209, GV={m48['ALL']['gv_fc1']}/400) | c2f_replace={mc2f['ALL']['e2e_fc1']}/400 (K4+={mc2f['K>=4']['e2e_fc1']}/209, net_vs_48={ci_c2f_vs_48['net']})", flush=True)

        rows = []
        best_row = None
        for temp, bf, k4b in grid:
            mh1, ph1, _, hitsh1, fms = _eval_variant_from_cache(
                cached, cap_queries, mode="h1_fused", temp=temp, base_fine_w=bf, k4_bonus=k4b
            )
            ci_vs_c2f = paired_source_group_bootstrap_ci(hitsh1, hitsc2f, sg_ids)
            ci_vs_48 = paired_source_group_bootstrap_ci(hitsh1, hits48, sg_ids)
            ci_vs_v3 = paired_source_group_bootstrap_ci(hitsh1, ref_48_hits["vpg_sota_v3"], sg_ids) if "vpg_sota_v3" in ref_48_hits else ci_vs_48
            lost_qids_vs_c2f = [
                str(cap_queries[i]["query_id"])
                for i in range(len(cap_queries))
                if hitsc2f[i] == 1 and hitsh1[i] == 0
            ]
            rescued_qids_vs_c2f = [
                str(cap_queries[i]["query_id"])
                for i in range(len(cap_queries))
                if hitsc2f[i] == 0 and hitsh1[i] == 1
            ]
            row = {
                "temp": temp,
                "base_fine_weight": bf,
                "k4_fine_bonus": k4b,
                "metrics": mh1,
                "fusion_overhead_ms": fms,
                "ci95_vs_c2f_replace": ci_vs_c2f,
                "ci95_vs_own_48f": ci_vs_48,
                "ci95_vs_v3_48f": ci_vs_v3,
                "rescued_qids_vs_c2f": rescued_qids_vs_c2f,
                "lost_qids_vs_c2f": lost_qids_vs_c2f,
            }
            rows.append(row)
            print(f"  H1(t={temp}, bf={bf}, b4={k4b}): E2E={mh1['ALL']['e2e_fc1']}/400 (K3={mh1['K=3']['e2e_fc1']}, K4={mh1['K=4']['e2e_fc1']}, K5+={mh1['K>=5']['e2e_fc1']}, K4+={mh1['K>=4']['e2e_fc1']}) | GV={mh1['ALL']['gv_fc1']}/400 (K4+={mh1['K>=4']['gv_fc1']}) | net_vs_c2f={ci_vs_c2f['net']} (+{ci_vs_c2f['rescued']}/-{ci_vs_c2f['lost']}) net_vs_v3_48f={ci_vs_v3['net']}", flush=True)
            if best_row is None or (mh1["ALL"]["e2e_fc1"], mh1["K>=4"]["e2e_fc1"]) > (best_row["metrics"]["ALL"]["e2e_fc1"], best_row["metrics"]["K>=4"]["e2e_fc1"]):
                best_row = row

        report["models"][m_name] = {
            "baseline_48f": m48,
            "baseline_c2f_replace": mc2f,
            "ci95_c2f_replace_vs_own_48f": ci_c2f_vs_48,
            "timing": {"lat_48f": cached["lat_48f"], "lat_c2f": cached["lat_c2f"]},
            "peak_vram_alloc_mib": cached["peak_vram_alloc_mib"],
            "peak_vram_res_mib": cached["peak_vram_res_mib"],
            "h1_grid": rows,
            "best_h1": best_row,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
