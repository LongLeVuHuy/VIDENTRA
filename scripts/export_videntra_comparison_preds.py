"""Export frozen VIDENTRA E2E & Given-Video predictions + latency/VRAM on Tune 200q and Valid-Confirm 400q."""
from __future__ import annotations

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
    _load_dense128_frame_data,
    _load_locked_stage1_hparams,
)
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder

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


def _run_given_video_for_queries(
    grounder: JointVPGTransformerGrounder,
    queries_gt: Sequence[Mapping[str, Any]],
    fdata_primary: Mapping[str, Any],
    tmap: Mapping[str, int],
    tvecs: Mapping[str, np.ndarray],
    *,
    fdata_fallback: Mapping[str, Any] | None = None,
    warmup: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate Given-Video on 100% of queries (evaluator supplies reference video_id, NO timestamps)."""
    gv_preds: dict[str, Any] = {}
    lat_ms: list[float] = []
    covered = 0

    for q in queries_gt:
        qid = str(q["query_id"])
        vid = str(q["video_id"])
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        if not all(t in tmap for t in etxts):
            continue
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: tvecs[b][t_idxs].astype(np.float32) for b in BACKBONE_DIMS_3BB}
        fkey = f"full::{vid}"
        fd = fdata_primary.get(fkey)
        if fd is None and fdata_fallback is not None:
            fd = fdata_fallback.get(fkey)
        if fd is None:
            continue
        covered += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ts_np = fd["pts_sec"].astype(np.float64)
        dur_v = max(float(fd.get("duration", 0.0)), float(ts_np[-1]))
        res, vm, sa = grounder.localize_with_signals(
            ts_np,
            dur_v,
            {b: fd[b] for b in BACKBONE_DIMS_3BB},
            cl_embs,
            clause_ids=cids,
            clause_texts=etxts,
            relations_to_prev=rels,
            frame_ordinals=fd["ordinals"].tolist(),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        gv_preds[qid] = {
            "ranked_video_ids": [vid],
            "top_k_results": [
                {
                    "video_id": vid,
                    "vid_match": float(vm),
                    "span_align": float(sa),
                    "event_spans": [dict(sp.to_dict()) for sp in res.spans],
                }
            ],
        }
    return gv_preds, {"covered": covered, **_stats_ms(lat_ms, warmup=warmup)}


def run_valid_confirm_config(
    *,
    name: str,
    model_dir: Path,
    work_root: Path,
    vc_manifest_raw: Mapping[str, Any],
    vc_store: Mapping[str, Any],
    vc_dense128: Mapping[str, Any],
    hp: Mapping[str, Any],
    qb: Mapping[str, np.ndarray] | None,
    c2f_top_k: int,
    alpha: float,
    beta: float,
    top_k_rerank: int,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    t_off0 = time.perf_counter()
    s1 = _compute_stage1_calibrated_rankings(vc_manifest_raw, vc_store, qb, hp, top_k_cand=20)
    offline_s1_setup_sec = round(time.perf_counter() - t_off0, 3)

    fdata, tmap, tvecs = vc_store["frame_data"], vc_store["text_str_to_idx"], vc_store["text_vecs"]
    cap_queries = sorted(list(s1["ctx"]["cap_queries"]), key=lambda r: str(r["query_id"]))
    ranked_by_qid = s1["ranked_by_qid"]

    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    grounder = JointVPGTransformerGrounder.from_dirs([model_dir], device=device, apply_order_projection=True)

    e2e_preds: dict[str, Any] = {}
    e2e_lat_ms: list[float] = []

    for q in cap_queries:
        qid = str(q["query_id"])
        ranked = ranked_by_qid.get(qid)
        if not ranked:
            continue
        evs = list(q["events"])
        cids = [str(ev["clause_id"]) for ev in evs]
        etxts = [str(ev["text"]).strip() for ev in evs]
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        t_idxs = [int(tmap[t]) for t in etxts]
        cl_embs = {b: tvecs[b][t_idxs].astype(np.float32) for b in BACKBONE_DIMS_3BB}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch_items: list[dict[str, Any]] = []
        batch_meta: list[tuple[int, str, float]] = []
        tail_entries: list[tuple[int, str, float]] = []
        for rank_idx, (vid, s1_sc) in enumerate(ranked[:20]):
            fkey = f"full::{vid}"
            fd = fdata.get(fkey)
            if fd is None:
                continue
            if rank_idx < top_k_rerank:
                ts_np = fd["pts_sec"].astype(np.float64)
                dur_v = max(float(fd.get("duration", 0.0)), float(ts_np[-1]))
                batch_items.append({
                    "timestamps_sec": ts_np,
                    "duration_sec": dur_v,
                    "frame_embeddings_by_backbone": {b: fd[b] for b in BACKBONE_DIMS_3BB},
                    "frame_ordinals": fd["ordinals"].tolist(),
                })
                batch_meta.append((rank_idx, str(vid), float(s1_sc)))
            else:
                tail_entries.append((rank_idx, str(vid), float(s1_sc)))

        c_entries: list[dict[str, Any]] = []
        if batch_items:
            batch_out = grounder.localize_batch_with_signals(
                batch_items, cl_embs, clause_ids=cids, clause_texts=etxts, relations_to_prev=rels
            )
            for (_r, vid_s, s1_sc), (res, vid_match, span_align) in zip(batch_meta, batch_out):
                c_entries.append({
                    "video_id": vid_s,
                    "s1_score": s1_sc,
                    "vid_match": float(vid_match),
                    "span_align": float(span_align),
                    "event_spans": [dict(sp.to_dict()) for sp in res.spans],
                })
        if c2f_top_k > 0 and vc_dense128 and c_entries:
            c2f_n = min(len(c_entries), c2f_top_k)
            c2f_items, c2f_idxs = [], []
            for idx_e, ce in enumerate(c_entries[:c2f_n]):
                fd128 = vc_dense128.get(f"full::{ce['video_id']}")
                if fd128 is None:
                    continue
                ts128 = fd128["pts_sec"].astype(np.float64)
                dur128 = max(float(fd128.get("duration", 0.0)), float(ts128[-1]))
                c2f_items.append({
                    "timestamps_sec": ts128,
                    "duration_sec": dur128,
                    "frame_embeddings_by_backbone": {b: fd128[b] for b in BACKBONE_DIMS_3BB},
                    "frame_ordinals": fd128["ordinals"].tolist(),
                })
                c2f_idxs.append(idx_e)
            if c2f_items:
                c2f_out = grounder.localize_batch_with_signals(
                    c2f_items, cl_embs, clause_ids=cids, clause_texts=etxts, relations_to_prev=rels
                )
                for idx_e, (res_f, vm_f, sa_f) in zip(c2f_idxs, c2f_out):
                    c_entries[idx_e]["vid_match"] = float(vm_f)
                    c_entries[idx_e]["span_align"] = float(sa_f)
                    c_entries[idx_e]["event_spans"] = [dict(sp.to_dict()) for sp in res_f.spans]
        for _r, vid_s, s1_sc in tail_entries:
            c_entries.append({"video_id": vid_s, "s1_score": s1_sc, "vid_match": 0.0, "span_align": 0.0, "event_spans": []})

        if (alpha != 0.0 or beta != 0.0) and len(c_entries) >= 2:
            top_m = [e["vid_match"] for e in c_entries[:top_k_rerank]]
            mu_m, sd_m = float(np.mean(top_m)), max(1e-4, float(np.std(top_m)))
            top_a = [e["span_align"] for e in c_entries[:top_k_rerank]]
            mu_a, sd_a = float(np.mean(top_a)), max(1e-4, float(np.std(top_a)))
            head = sorted(
                c_entries[:top_k_rerank],
                key=lambda e: -(e["s1_score"] + alpha * ((e["vid_match"] - mu_m) / sd_m) + beta * ((e["span_align"] - mu_a) / sd_a)),
            )
            ordered = head + c_entries[top_k_rerank:]
        else:
            ordered = c_entries

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        e2e_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        e2e_preds[qid] = {
            "ranked_video_ids": [e["video_id"] for e in ordered],
            "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
        }

    # Given-Video on ALL 400 queries (independent of retrieval shortlist)
    gv_primary = vc_dense128 if c2f_top_k > 0 else fdata
    gv_fallback = fdata if c2f_top_k > 0 else None
    gv_preds, gv_lat = _run_given_video_for_queries(
        grounder, cap_queries, gv_primary, tmap, tvecs, fdata_fallback=gv_fallback, warmup=5
    )

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0

    gallery_ids = {str(v) for v in vc_manifest_raw["activitynet"]["gallery_video_ids"]}
    eval_res = evaluate_activitynet_full_chain(
        cap_queries, e2e_preds, indexed_video_ids=gallery_ids, given_video_predictions_by_qid=gv_preds
    )
    vh1 = sum(1 for q in cap_queries if (e2e_preds.get(q["query_id"], {}).get("ranked_video_ids") or [""])[0] == str(q["video_id"]))
    payload = {
        "name": name,
        "model_dir": str(model_dir),
        "alpha": alpha,
        "beta": beta,
        "top_k_rerank": top_k_rerank,
        "c2f_top_k": c2f_top_k,
        "offline_s1_setup_sec": offline_s1_setup_sec,
        "e2e_latency": _stats_ms(e2e_lat_ms, warmup=5),
        "gv_latency": gv_lat,
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "video_hit_at_1_count": vh1,
        "metrics": {k: v for k, v in eval_res.items() if k != "per_query_hits"},
        "e2e_preds": e2e_preds,
        "gv_preds": gv_preds,
    }
    out_p = out_dir / f"videntra_{name}_valid_confirm_400q.json"
    out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{name}] VC400q: VH@1={vh1}/400 ({vh1/400:.2%}) | FC@1={eval_res['full_chain_hit_at_1_count']}/400 ({eval_res['full_chain_hit_at_1']:.2%}) | GV={eval_res['given_video_full_chain_hit_at_1']:.2%} | PE={eval_res['per_event_tiou_05_rate']:.2%} | E2E_med={payload['e2e_latency']['median_ms']}ms p99={payload['e2e_latency']['p99_ms']}ms | VRAM={peak_alloc}/{peak_res} MiB")
    return payload


def main() -> None:
    work_root = Path("work/activitynet_videocomp_20261124")
    out_dir = Path("work/experiments/dmr_jrg_comparison_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Tune 200q: verify frozen E2E parity + export Given-Video on ALL 200/200 queries
    diag_manifest = json.loads((out_dir / "diagnostic_tune_200q.json").read_text(encoding="utf-8"))
    tune_manifest = json.loads((work_root / "splits" / "tune_manifest.json").read_text(encoding="utf-8"))
    diag_qids = {str(q["query_id"]) for q in diag_manifest["queries"]}
    tune_200_gt = sorted(
        [r for r in tune_manifest["activitynet"]["records"] if str(r.get("query_id")) in diag_qids],
        key=lambda r: str(r["query_id"]),
    )

    v4_frozen = json.loads(Path("work/experiments/vpg_v4_error_diagnosis_20261202/v4_e2e_preds.json").read_text(encoding="utf-8"))
    v4_post = v4_frozen["post_preds"]
    v4_vh1 = sum(1 for q in tune_200_gt if (v4_post.get(q["query_id"], {}).get("ranked_video_ids") or [""])[0] == str(q["video_id"]))
    v4_ev = evaluate_activitynet_full_chain(tune_200_gt, v4_post)
    print(f"[v4_e2e_tune200_parity] VH@1={v4_vh1}/200 | FC@1={v4_ev['full_chain_hit_at_1_count']}/200 ({v4_ev['full_chain_hit_at_1']:.2%})")

    tune_store = _load_split_feature_store(work_root, "tune")
    tune_dense = _load_dense128_frame_data(work_root, "tune", 128)
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
    g_v4 = JointVPGTransformerGrounder.from_dirs([work_root / "vpg_sota_v4" / "rl"], device=device, apply_order_projection=True)
    gv_t200, gv_t200_lat = _run_given_video_for_queries(
        g_v4, tune_200_gt, tune_dense, tune_store["text_str_to_idx"], tune_store["text_vecs"], fdata_fallback=tune_store["frame_data"], warmup=5
    )
    gv_t200_eval = evaluate_activitynet_full_chain(tune_200_gt, v4_post, given_video_predictions_by_qid=gv_t200)
    peak_t200 = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    (out_dir / "videntra_v4_tune_200q.json").write_text(
        json.dumps(
            {
                "name": "v4_e2e_tune200",
                "e2e_parity": {"video_hit_at_1": v4_vh1, "full_chain_hit_at_1_count": v4_ev["full_chain_hit_at_1_count"]},
                "gv_latency": gv_t200_lat,
                "gv_peak_vram_allocated_mib": peak_t200,
                "gv_full_chain_hit_at_1": gv_t200_eval["given_video_full_chain_hit_at_1"],
                "e2e_preds": v4_post,
                "pre_vlm_preds": v4_frozen["pre_preds"],
                "gv_preds": gv_t200,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[v4_gv_tune200] covered={gv_t200_lat['covered']}/200 | GV FC@1={gv_t200_eval['given_video_full_chain_hit_at_1']:.2%} | med={gv_t200_lat['median_ms']}ms VRAM={peak_t200} MiB")

    del g_v4, tune_store, tune_dense
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Valid-Confirm 400q (400 clean gallery, ZERO overlap)
    vc_manifest = json.loads((work_root / "splits" / "valid_confirm_manifest.json").read_text(encoding="utf-8"))
    vc_store = _load_split_feature_store(work_root, "valid_confirm")
    vc_dense = _load_dense128_frame_data(work_root, "valid_confirm", 128)
    hp = _load_locked_stage1_hparams(work_root)
    qb = _build_or_load_tune_query_bank(work_root)

    run_valid_confirm_config(
        name="vpg_sota_v3_48f",
        model_dir=work_root / "vpg_sota_v3",
        work_root=work_root,
        vc_manifest_raw=vc_manifest,
        vc_store=vc_store,
        vc_dense128=vc_dense,
        hp=hp,
        qb=qb,
        c2f_top_k=0,
        alpha=0.0,
        beta=1.0,
        top_k_rerank=8,
        out_dir=out_dir,
        device=device,
    )
    run_valid_confirm_config(
        name="vpg_sota_v4_rl_48f",
        model_dir=work_root / "vpg_sota_v4" / "rl",
        work_root=work_root,
        vc_manifest_raw=vc_manifest,
        vc_store=vc_store,
        vc_dense128=vc_dense,
        hp=hp,
        qb=qb,
        c2f_top_k=0,
        alpha=0.0,
        beta=1.0,
        top_k_rerank=8,
        out_dir=out_dir,
        device=device,
    )
    run_valid_confirm_config(
        name="vpg_sota_v4_rl_c2f5",
        model_dir=work_root / "vpg_sota_v4" / "rl",
        work_root=work_root,
        vc_manifest_raw=vc_manifest,
        vc_store=vc_store,
        vc_dense128=vc_dense,
        hp=hp,
        qb=qb,
        c2f_top_k=5,
        alpha=0.0,
        beta=1.0,
        top_k_rerank=8,
        out_dir=out_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
