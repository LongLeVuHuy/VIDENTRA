"""H-CORE-7 Zero-Leakage Complementary Span Fusion Study (`V5` + `H-CORE-4b` + `D1-1b`).

CPU-only, strictly zero-leakage:
1. Fits ALL fusion threshold(s) (`DurGate`, `DurGateTight`, `IoUGated`, `UncGated`) strictly
   on `train_clean` internal val (`300q`, `seed=20261125`, `48f`, disjoint `source_group_id`).
   ZERO tuning on `Tune 200q` or `VPRG Dev`.
2. Evaluates on `Tune 200q (128f)` using official `evaluate_activitynet_full_chain(tol=1e-6s)`
   + `10,000x source_group_id` cluster bootstrap CI95 + Exact McNemar, fusing BOTH
   `V5_e2e` and `V5_plus_G_e2e` with `H-CORE-4b` ordered axial head (`base_pred_spans`).
3. Evaluates on `VPRG Dev (N=4,885)` using official `evaluate_vprg(strict_1p_t2v)`
   + exact `D1-1b` (`0.5*raw + 0.5*train_only_frame_hubcal`) for BOTH `3-BB` and `2-BB`,
   with `10,000x` video-clustered paired bootstrap CI95.

NEVER opens `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, or `tvr_val`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from videntra.benchmarks.vprg_ranking import (  # noqa: E402
    DEFAULT_QUERY_BANK_PATH as QUERY_BANK_PATH,
    DEFAULT_TUNE_FEAT_DIR as TUNE_FEAT_DIR,
    DEFAULT_VPRG_BASELINES_DIR as VPRG_BASELINES_DIR,
    DEFAULT_VPRG_MANIFEST_PATH as VPRG_MANIFEST_PATH,
    l2_normalize_rows as _l2_rows,
    precompute_per_backbone_vprg_stats as _precompute_per_backbone_vprg_stats,
    rank_single_query as _rank_single_query,
    row_zscore as _row_zscore,
)
from videntra.evaluation.vprg_evaluator import (  # noqa: E402
    eval_vprg_from_ranking as _eval_vprg_from_ranking,
)
from scripts.eval_vprg_benchmark import (  # noqa: E402
    BACKBONE_WEIGHTS,
    load_gallery_features_and_texts,
)
from videntra.benchmarks.activitynet_stage1 import (  # noqa: E402
    DEFAULT_UPGRADE_SEED,
    split_train_clean_internal as _split_train_clean_internal,
)
from videntra.benchmarks.vprg_cache import assert_not_locked_val2_manifest  # noqa: E402
from videntra.evaluation.core_research_stats import (  # noqa: E402
    DEFAULT_N_RESAMPLES,
    build_experiment_receipt,
    exact_mcnemar_pvalue,
    paired_cluster_bootstrap,
)
from videntra.evaluation.multievent_evaluator import (  # noqa: E402
    compute_tiou,
    evaluate_activitynet_full_chain,
)
from videntra.localization.multiscale_vpg import load_multiscale_vpg_checkpoint  # noqa: E402
from videntra.localization.vpg_transformer import load_vpg_checkpoint  # noqa: E402
from videntra.query.relation_graph import build_query_relation_graph  # noqa: E402
from videntra.retrieval.hubcal_alignment import fit_frame_hubness_stats  # noqa: E402
from videntra.runtime.checkpointing import atomic_write_text  # noqa: E402

DATA_ROOT = REPO_ROOT / "work/activitynet_videocomp_20261124"
V5_CKPT_DIR = REPO_ROOT / "work/experiments/phase6_vpg_v5_20261214/vpg_v5_strict_focal"
V5_SEEDS = (42, 102, 202)
V5_E2E_PREDS = REPO_ROOT / "work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_e2e/preds.json"
V5G_E2E_PREDS = REPO_ROOT / "work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json"
H4B_CKPT = REPO_ROOT / "work/experiments/hcore4b_adaptive_trident/full_s20261213/vpg_transformer_s20261213.pt"
H4B_VPRG_PROPS = REPO_ROOT / "work/experiments/hcore4b_adaptive_trident/full_s20261213/eval_tune_vprg/vprg_proposals_hcore4.json"
DEFAULT_OUT_DIR = REPO_ROOT / "work/experiments/hcore7_fusion"
BACKBONES = ("pe_bigg", "pe_l", "sig400")
REL_MAP = {"start": 0, "before": 1, "after": 2, "simultaneous": 3}
HUB_SEED = 20261213
HUB_MAX_QUERIES = 2000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_text_store(feat_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    vocab = json.loads((feat_dir / "text_vocab.json").read_text(encoding="utf-8"))
    tid_to_text = {str(item["text_id"]): str(item["text"]) for item in vocab}
    s0 = sorted(feat_dir.glob("*_s000.npz"))[0]
    with np.load(s0, allow_pickle=False) as z:
        tids = [str(x) for x in z["text_ids"].tolist()]
        bb_mats = {b: np.asarray(z[f"{b}_texts"], dtype=np.float32) for b in BACKBONES}
    out: dict[str, dict[str, np.ndarray]] = {}
    for idx, tid in enumerate(tids):
        txt = tid_to_text.get(tid)
        if txt is not None and txt not in out:
            out[txt] = {b: bb_mats[b][idx] for b in BACKBONES}
    return out


def _load_video_store(feat_dir: Path, needed_vids: set[str]) -> dict[str, dict[str, Any]]:
    store: dict[str, dict[str, Any]] = {}
    for p in sorted(feat_dir.glob("*_s*.npz")):
        with np.load(p, allow_pickle=False) as z:
            item_ids = [str(x) for x in z["video_item_ids"].tolist()]
            counts = [int(x) for x in z["video_frame_counts"].tolist()]
            durs = [float(x) for x in z["video_durations_sec"].tolist()]
            pts_all = np.asarray(z["video_frame_pts_sec"], dtype=np.float32)
            bb_frames = {b: z[f"{b}_frames"] for b in BACKBONES}
            offset = 0
            for idx, iid in enumerate(item_ids):
                cnt = counts[idx]
                if iid.startswith("full::"):
                    vid = iid[len("full::") :]
                    if vid in needed_vids and vid not in store:
                        store[vid] = {
                            "duration_sec": durs[idx],
                            "timestamps_sec": pts_all[idx, :cnt].astype(np.float64),
                            "frames": {
                                b: np.asarray(bb_frames[b][offset : offset + cnt], dtype=np.float32)
                                for b in BACKBONES
                            },
                        }
                offset += cnt
        if len(store) >= len(needed_vids):
            break
    return store


def _match_clause_embs(
    clause_texts: Sequence[str],
    text_store: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray] | None:
    vecs: dict[str, list[np.ndarray]] = {b: [] for b in BACKBONES}
    for ct in clause_texts:
        hit = (
            text_store.get(ct)
            or text_store.get(ct.strip())
            or text_store.get(ct.strip().rstrip("."))
            or text_store.get(ct.strip() + ".")
        )
        if hit is None:
            return None
        for b in BACKBONES:
            vecs[b].append(hit[b])
    return {b: np.stack(vecs[b], axis=0).astype(np.float32) for b in BACKBONES}


def _tiou(s1: float, e1: float, s2: float, e2: float) -> float:
    return float(compute_tiou(float(s1), float(e1), float(s2), float(e2)))


def _mean_pairwise_disagreement(seed_spans: Sequence[Sequence[tuple[float, float]]], k: int) -> float:
    """GT-free uncertainty: `1 - mean pairwise IoU` across V5 seeds for event `k`."""
    n = len(seed_spans)
    if n < 2:
        return 0.0
    ious = [
        _tiou(seed_spans[i][k][0], seed_spans[i][k][1], seed_spans[j][k][0], seed_spans[j][k][1])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return float(max(0.0, min(1.0, 1.0 - float(np.mean(ious)))))


def _fuse_pair_span(
    v5_sp: tuple[float, float],
    h4b_sp: tuple[float, float],
    dur: float,
    rule: str,
    params: Mapping[str, float],
    *,
    u_v5: float = 0.0,
) -> tuple[tuple[float, float], bool]:
    """Fuse one event span `(s, e)` in seconds; returns `(fused_span, switched_flag)`."""
    vs, ve = float(v5_sp[0]), float(v5_sp[1])
    hs, he = float(h4b_sp[0]), float(h4b_sp[1])
    d = max(1e-3, float(dur))
    vd_norm = max(0.0, ve - vs) / d
    hd_norm = max(0.0, he - hs) / d

    if rule == "v5_only":
        return (vs, ve), False
    if rule == "h4b_only":
        return (hs, he), True
    if rule == "span_avg_50_50":
        return (0.5 * (vs + hs), 0.5 * (ve + he)), True
    if rule == "dur_gate":
        tau = float(params["tau"])
        if hd_norm < tau:
            return (hs, he), True
        return (vs, ve), False
    if rule == "dur_gate_tight":
        tau = float(params["tau"])
        ratio = float(params["ratio"])
        if hd_norm < tau and hd_norm < ratio * vd_norm:
            return (hs, he), True
        return (vs, ve), False
    if rule == "iou_gated":
        theta = float(params["theta"])
        if _tiou(vs, ve, hs, he) >= theta:
            return (0.5 * (vs + hs), 0.5 * (ve + he)), True
        return (vs, ve), False
    if rule == "unc_gated":
        u_thr = float(params["u_thr"])
        if u_v5 >= u_thr:
            return (0.5 * (vs + hs), 0.5 * (ve + he)), True
        return (vs, ve), False
    raise ValueError(f"Unknown fusion rule: {rule!r}")


def _extract_models_on_records(
    records: Sequence[Mapping[str, Any]],
    feat_dir: Path,
    v5_models: Sequence[Any],
    h4b_model: Any,
    top1_vid_map: Mapping[str, str] | None = None,
    *,
    text_feat_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run CPU inference for V5 (3-seed mean + uncertainty) and H-CORE-4b ordered axial head."""
    needed = {
        str(top1_vid_map[str(r["query_id"])]) if top1_vid_map else str(r["video_id"])
        for r in records
        if (not top1_vid_map or top1_vid_map.get(str(r["query_id"])))
    }
    text_store = _load_text_store(text_feat_dir if text_feat_dir is not None else feat_dir)
    vid_store = _load_video_store(feat_dir, needed)
    out: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for rec in records:
            qid = str(rec["query_id"])
            if top1_vid_map is not None:
                vid = str(top1_vid_map.get(qid, ""))
                if not vid:
                    continue
            else:
                vid = str(rec["video_id"])
            ve = vid_store.get(vid)
            c_texts = [str(e["text"]) for e in rec["events"]]
            c_embs = _match_clause_embs(c_texts, text_store)
            if ve is None or c_embs is None:
                continue
            ts = ve["timestamps_sec"]
            dur = float(ve["duration_sec"])
            k_ev = len(c_texts)
            gq = build_query_relation_graph(str(rec["query_text"]))
            if len(gq.events) == k_ev:
                legacy_rels = [ec.relation_to_prev for ec in gq.to_legacy_event_clauses()]
            else:
                legacy_rels = ["start"] + ["before"] * max(0, k_ev - 1)
            f_tens = {b: torch.from_numpy(ve["frames"][b]).unsqueeze(0).float() for b in BACKBONES}
            c_tens = {b: torch.from_numpy(c_embs[b]).unsqueeze(0).float() for b in BACKBONES}
            pts_t = torch.from_numpy(ts).unsqueeze(0).float()
            dur_t = torch.tensor([dur], dtype=torch.float32)
            wc = np.array([max(1.0, float(len(t.split()))) for t in c_texts], dtype=np.float32)
            ws_t = torch.from_numpy(wc / max(1.0, float(wc.sum()))).unsqueeze(0)
            rel_t = torch.tensor([[REL_MAP.get(r, -1) for r in legacy_rels]], dtype=torch.long)

            seed_spans: list[list[tuple[float, float]]] = []
            for m5 in v5_models:
                o5 = m5.encode_and_decode(
                    frame_embs=f_tens,
                    clause_embs=c_tens,
                    pts_sec=pts_t,
                    duration_sec=dur_t,
                    word_shares=ws_t,
                    rel_ids=rel_t,
                )
                sp5 = np.clip(o5["pred_spans"][0].numpy() * dur, 0.0, dur)
                seed_spans.append([(float(sp5[k, 0]), float(sp5[k, 1])) for k in range(k_ev)])
            v5_ens = [
                (
                    float(np.mean([ss[k][0] for ss in seed_spans])),
                    float(np.mean([ss[k][1] for ss in seed_spans])),
                )
                for k in range(k_ev)
            ]
            u_v5 = [_mean_pairwise_disagreement(seed_spans, k) for k in range(k_ev)]

            o4 = h4b_model.encode_and_decode(
                frame_embs=f_tens,
                clause_embs=c_tens,
                pts_sec=pts_t,
                duration_sec=dur_t,
                word_shares=ws_t,
                rel_ids=rel_t,
            )
            sp4 = np.clip(o4["base_pred_spans"][0].numpy() * dur, 0.0, dur)
            h4b_sp = [(float(sp4[k, 0]), float(sp4[k, 1])) for k in range(k_ev)]
            out[qid] = {
                "video_id": vid,
                "duration_sec": dur,
                "v5_spans": v5_ens,
                "v5_unc": u_v5,
                "h4b_spans": h4b_sp,
            }
    return out


def _eval_internal_val_rule(
    records: Sequence[Mapping[str, Any]],
    extracted: Mapping[str, Mapping[str, Any]],
    rule: str,
    params: Mapping[str, float],
) -> dict[str, float]:
    ious: list[float] = []
    hits05 = 0
    hits07 = 0
    switched = 0
    for rec in records:
        qid = str(rec["query_id"])
        ex = extracted.get(qid)
        if ex is None:
            continue
        dur = float(ex["duration_sec"])
        for k, ev in enumerate(rec["events"]):
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            fs, sw = _fuse_pair_span(
                ex["v5_spans"][k], ex["h4b_spans"][k], dur, rule, params, u_v5=ex["v5_unc"][k]
            )
            iou = _tiou(fs[0], fs[1], gs, ge)
            ious.append(iou)
            if iou >= 0.5:
                hits05 += 1
            if iou >= 0.7:
                hits07 += 1
            if sw:
                switched += 1
    n = max(1, len(ious))
    return {
        "n_events": len(ious),
        "mIoU": round(100.0 * float(np.mean(ious)), 4),
        "r05": round(100.0 * hits05 / n, 4),
        "r07": round(100.0 * hits07 / n, 4),
        "switched_pct": round(100.0 * switched / n, 2),
    }


def _fit_thresholds_on_train_clean_val(
    va_recs: Sequence[Mapping[str, Any]],
    extracted_val: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit fusion rule hyperparameters strictly on `train_clean` internal val (300q)."""
    base_val = _eval_internal_val_rule(va_recs, extracted_val, "v5_only", {})
    h4b_val = _eval_internal_val_rule(va_recs, extracted_val, "h4b_only", {})
    avg_val = _eval_internal_val_rule(va_recs, extracted_val, "span_avg_50_50", {})

    def _fit_grid(rule: str, grid: Sequence[dict[str, float]]) -> dict[str, Any]:
        best_p: dict[str, float] = grid[0]
        best_m: dict[str, float] = _eval_internal_val_rule(va_recs, extracted_val, rule, best_p)
        table: list[dict[str, Any]] = [{"params": best_p, **best_m}]
        for cand in grid[1:]:
            cm = _eval_internal_val_rule(va_recs, extracted_val, rule, cand)
            table.append({"params": cand, **cm})
            if (cm["mIoU"], cm["r05"], cm["r07"]) > (best_m["mIoU"], best_m["r05"], best_m["r07"]):
                best_p, best_m = cand, cm
        return {"best_params": best_p, "best_internal_val": best_m, "grid_size": len(grid), "grid": table}

    dur_grid = [{"tau": t} for t in (0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25)]
    tight_grid = [
        {"tau": t, "ratio": r}
        for t in (0.10, 0.12, 0.15, 0.18, 0.20)
        for r in (0.65, 0.75, 0.85, 0.95)
    ]
    iou_grid = [{"theta": th} for th in (0.30, 0.40, 0.50, 0.60, 0.70)]
    unc_grid = [{"u_thr": u} for u in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)]

    return {
        "split": "train_clean_internal_val_300q",
        "seed": DEFAULT_UPGRADE_SEED,
        "n_queries": len(extracted_val),
        "v5_only_val": base_val,
        "h4b_only_val": h4b_val,
        "span_avg_50_50_val": avg_val,
        "dur_gate": _fit_grid("dur_gate", dur_grid),
        "dur_gate_tight": _fit_grid("dur_gate_tight", tight_grid),
        "iou_gated": _fit_grid("iou_gated", iou_grid),
        "unc_gated": _fit_grid("unc_gated", unc_grid),
    }


def _extract_frozen_top1(preds_path: Path) -> tuple[dict[str, str], dict[str, list[tuple[float, float]]]]:
    data = json.loads(preds_path.read_text(encoding="utf-8"))
    top1_vid: dict[str, str] = {}
    spans_map: dict[str, list[tuple[float, float]]] = {}
    for qid, entry in data["preds"].items():
        ranked = entry.get("ranked_video_ids") or []
        vid = str(ranked[0]) if ranked else ""
        top1_vid[qid] = vid
        tk = entry.get("top_k_results") or []
        matched = next((r for r in tk if str(r.get("video_id")) == vid), tk[0] if tk else None)
        sp = [(float(es["start_sec"]), float(es["end_sec"])) for es in (matched.get("event_spans") or [])] if matched else []
        spans_map[qid] = sp
    return top1_vid, spans_map


def _score_tune_official(
    records: Sequence[Mapping[str, Any]],
    spans_by_qid: Mapping[str, Sequence[tuple[float, float]]],
    top1_vid: Mapping[str, str],
) -> dict[str, Any]:
    preds_payload: dict[str, Any] = {}
    for rec in records:
        qid = str(rec["query_id"])
        vid = str(top1_vid.get(qid, ""))
        gt_evs = rec["events"]
        spans = list(spans_by_qid.get(qid, []))
        ev_dicts = [
            {"clause_id": str(gt_evs[i]["clause_id"]), "start_sec": float(spans[i][0]), "end_sec": float(spans[i][1])}
            for i in range(min(len(gt_evs), len(spans)))
        ]
        preds_payload[qid] = {
            "ranked_video_ids": [vid] if vid else [],
            "top_k_results": [{"video_id": vid, "event_spans": ev_dicts}] if vid else [],
        }
    official = evaluate_activitynet_full_chain(records, preds_payload, tiou_threshold=0.5)
    fc_hits = [int(x) for x in official["per_query_hits"]]
    st_hits = [int(x) for x in official["per_query_strict_hits"]]

    k4_tot = k4_hit = k6_tot = k6_hit = 0
    lt5_tot = lt5_hit = lt10_tot = lt10_hit = 0
    ev_tot = over2x = 0
    dup = adjm = idc = conc_tot = conc_sep = 0

    for idx_r, rec in enumerate(records):
        qid = str(rec["query_id"])
        gt_evs = rec["events"]
        k = len(gt_evs)
        if k >= 4:
            k4_tot += 1
            k4_hit += fc_hits[idx_r]
        if k >= 6:
            k6_tot += 1
            k6_hit += fc_hits[idx_r]
        if str(top1_vid.get(qid, "")) != str(rec["video_id"]):
            continue
        spans = list(spans_by_qid.get(qid, []))
        if len(spans) != k:
            continue
        ious = [_tiou(spans[i][0], spans[i][1], float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"])) for i in range(k)]
        for i in range(k):
            gs, ge = float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"])
            ps, pe = spans[i]
            gd = max(1e-6, ge - gs)
            pd = max(0.0, pe - ps)
            ev_tot += 1
            if pd > 2.0 * gd:
                over2x += 1
            if gd < 5.0:
                lt5_tot += 1
                if ious[i] >= 0.5:
                    lt5_hit += 1
            if gd < 10.0:
                lt10_tot += 1
                if ious[i] >= 0.5:
                    lt10_hit += 1
            if ious[i] < 0.5 and any(
                j != i and _tiou(ps, pe, float(gt_evs[j]["start_sec"]), float(gt_evs[j]["end_sec"])) >= 0.5
                for j in range(k)
            ):
                idc += 1
        for i in range(k):
            for j in range(i + 1, k):
                ps1, pe1 = spans[i]
                ps2, pe2 = spans[j]
                pi = _tiou(ps1, pe1, ps2, pe2)
                if pi >= 0.90:
                    dup += 1
                if j == i + 1 and pi >= 0.50:
                    adjm += 1
                gs1, ge1 = float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"])
                gs2, ge2 = float(gt_evs[j]["start_sec"]), float(gt_evs[j]["end_sec"])
                if min(ge1, ge2) - max(gs1, gs2) > 0.0:
                    conc_tot += 1
                    if min(pe1, pe2) - max(ps1, ps2) <= 0.0:
                        conc_sep += 1

    return {
        "vh1_pct": round(100.0 * float(official["retrieval"]["r_at_1"]), 2),
        "fc1_pct": round(100.0 * float(official["full_chain_hit_at_1_monotonic"]), 2),
        "strict_fc1_pct": round(100.0 * float(official["full_chain_hit_at_1_strict_order"]), 2),
        "pe05_pct": round(100.0 * float(official["per_event_tiou_05_rate"]), 2),
        "miou_pct": round(100.0 * float(official["e2e_mean_tiou"]), 2),
        "k_ge4_fc1_pct": round(100.0 * k4_hit / max(1, k4_tot), 2),
        "k_ge4_counts": f"{k4_hit}/{k4_tot}",
        "k_ge6_fc1_pct": round(100.0 * k6_hit / max(1, k6_tot), 2),
        "k_ge6_counts": f"{k6_hit}/{k6_tot}",
        "lt5s_pe05_pct": round(100.0 * lt5_hit / max(1, lt5_tot), 2),
        "lt5s_counts": f"{lt5_hit}/{lt5_tot}",
        "lt10s_pe05_pct": round(100.0 * lt10_hit / max(1, lt10_tot), 2),
        "lt10s_counts": f"{lt10_hit}/{lt10_tot}",
        "over2x_pct": round(100.0 * over2x / max(1, ev_tot), 2),
        "over2x_count": over2x,
        "dup": dup,
        "adj_merge": adjm,
        "id_conf": idc,
        "conc_sep": f"{conc_sep}/{conc_tot}",
        "_fc_hits": fc_hits,
        "_st_hits": st_hits,
    }


def _eval_tune_pair(
    name: str,
    records: Sequence[Mapping[str, Any]],
    group_ids: Sequence[str],
    top1_vid: Mapping[str, str],
    base_spans_map: Mapping[str, Sequence[tuple[float, float]]],
    extracted: Mapping[str, Mapping[str, Any]],
    fitted: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    rules: list[tuple[str, str, dict[str, float]]] = [
        ("v5_base", "v5_only", {}),
        ("h4b_axial_only", "h4b_only", {}),
        ("span_avg_50_50", "span_avg_50_50", {}),
        ("iou_gated_05", "iou_gated", {"theta": 0.50}),
        ("iou_gated_oof", "iou_gated", fitted["iou_gated"]["best_params"]),
        ("dur_gate_oof", "dur_gate", fitted["dur_gate"]["best_params"]),
        ("dur_gate_tight_oof", "dur_gate_tight", fitted["dur_gate_tight"]["best_params"]),
        ("unc_gated_oof", "unc_gated", fitted["unc_gated"]["best_params"]),
    ]
    arms: dict[str, Any] = {}
    hits_store: dict[str, tuple[list[int], list[int]]] = {}
    for arm_name, rule, params in rules:
        t0 = perf_counter()
        fused_map: dict[str, list[tuple[float, float]]] = {}
        n_sw = 0
        n_ev = 0
        for rec in records:
            qid = str(rec["query_id"])
            v5_sp = list(base_spans_map.get(qid, []))
            ex = extracted.get(qid)
            if ex is None or len(v5_sp) != len(ex["h4b_spans"]):
                fused_map[qid] = v5_sp
                continue
            dur = float(ex["duration_sec"])
            out_sp: list[tuple[float, float]] = []
            for k in range(len(v5_sp)):
                fs, sw = _fuse_pair_span(
                    v5_sp[k], ex["h4b_spans"][k], dur, rule, params, u_v5=ex["v5_unc"][k]
                )
                out_sp.append(fs)
                n_ev += 1
                if sw:
                    n_sw += 1
            fused_map[qid] = out_sp
        lat_ms = (perf_counter() - t0) * 1000.0 / max(1, len(records))
        met = _score_tune_official(records, fused_map, top1_vid)
        hits_store[arm_name] = (met.pop("_fc_hits"), met.pop("_st_hits"))
        met["params"] = params
        met["switched_pct"] = round(100.0 * n_sw / max(1, n_ev), 2)
        met["fusion_cpu_ms_per_q"] = round(lat_ms, 4)
        arms[arm_name] = met

    b_fc, b_st = hits_store["v5_base"]
    comps: dict[str, Any] = {}
    for arm_name, (a_fc, a_st) in hits_store.items():
        if arm_name == "v5_base":
            continue
        comps[arm_name] = {
            "fc1_boot": paired_cluster_bootstrap(b_fc, a_fc, group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=seed),
            "fc1_mcnemar_p": round(exact_mcnemar_pvalue(b_fc, a_fc), 6),
            "strict_boot": paired_cluster_bootstrap(b_st, a_st, group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=seed),
            "strict_mcnemar_p": round(exact_mcnemar_pvalue(b_st, a_st), 6),
        }
    return {"base_name": name, "arms": arms, "comparisons_vs_base": comps}


def _eval_vprg_fusion_suite(
    fitted: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    assert_not_locked_val2_manifest(VPRG_MANIFEST_PATH)
    manifest = json.loads(VPRG_MANIFEST_PATH.read_text(encoding="utf-8"))
    blinded_queries = [{"video_id": q["video_id"], "sentences": q["sentences"]} for q in manifest["queries"]]
    gallery_ids = [str(g["video_id"]) for g in manifest["gallery_items"]]
    gallery_feats, text_embs = load_gallery_features_and_texts(manifest, TUNE_FEAT_DIR, backbones=BACKBONES)
    qb_npz = np.load(str(QUERY_BANK_PATH), allow_pickle=False)
    frames_by_bb: dict[str, np.ndarray] = {}
    hub_stats: dict[str, Any] = {}
    for b in BACKBONES:
        f_mat = _l2_rows(np.stack([gallery_feats[v][b].astype(np.float32) for v in gallery_ids], axis=0))
        frames_by_bb[b] = f_mat
        hub_stats[b] = fit_frame_hubness_stats(
            f_mat,
            qb_npz[f"{b}_clauses"],
            split_name="train_clean",
            backbone=b,
            max_queries=HUB_MAX_QUERIES,
            seed=HUB_SEED,
            video_chunk_size=256,
        )
    precomp = _precompute_per_backbone_vprg_stats(
        blinded_queries, frames_by_bb, hub_stats, text_embs, BACKBONES
    )
    h4b_props = json.loads(H4B_VPRG_PROPS.read_text(encoding="utf-8"))

    rules: list[tuple[str, str, dict[str, float]]] = [
        ("v5_only", "v5_only", {}),
        ("h4b_only", "h4b_only", {}),
        ("span_avg_50_50", "span_avg_50_50", {}),
        ("iou_gated_05", "iou_gated", {"theta": 0.50}),
        ("iou_gated_oof", "iou_gated", fitted["iou_gated"]["best_params"]),
        ("dur_gate_oof", "dur_gate", fitted["dur_gate"]["best_params"]),
        ("dur_gate_tight_oof", "dur_gate_tight", fitted["dur_gate_tight"]["best_params"]),
    ]

    bb_out: dict[str, Any] = {}
    for bb_tag, bb_list, base_key in (
        ("3bb", ("pe_bigg", "pe_l", "sig400"), "vpg_v5_3bb"),
        ("2bb", ("pe_l", "sig400"), "vpg_v5_2bb"),
    ):
        base_preds = json.loads((VPRG_BASELINES_DIR / base_key / "preds.json").read_text(encoding="utf-8"))
        v5_props = base_preds["proposals_on_gt_video_when_in_top100"]
        w_sum = sum(BACKBONE_WEIGHTS[b] for b in bb_list)
        n_q = len(manifest["queries"])
        n_g = len(gallery_ids)
        base_sim = np.zeros((n_q, n_g), dtype=np.float64)
        cal_sim = np.zeros((n_q, n_g), dtype=np.float64)
        for b in bb_list:
            wb = BACKBONE_WEIGHTS[b] / w_sum
            bd = precomp["bb_data"][b]
            for qi, s_idxs in enumerate(precomp["q_sent_idxs"]):
                base_sim[qi] += wb * (
                    0.55 * _row_zscore(bd["raw_max"][:, s_idxs].mean(axis=1))
                    + 0.45 * _row_zscore(bd["raw_top"][:, s_idxs].mean(axis=1))
                )
                cal_sim[qi] += wb * (
                    0.55 * _row_zscore(bd["cal_max"][:, s_idxs].mean(axis=1))
                    + 0.45 * _row_zscore(bd["cal_top"][:, s_idxs].mean(axis=1))
                )
        d11b_mat = 0.5 * base_sim + 0.5 * cal_sim
        ranked_ids = [_rank_single_query(d11b_mat[qi], gallery_ids) for qi in range(n_q)]

        arms: dict[str, Any] = {}
        hits_by_arm: dict[str, dict[str, list[int]]] = {}
        sent_groups: list[str] = []
        for arm_name, rule, params in rules:
            t0 = perf_counter()
            fused_props: dict[str, list[list[float]]] = {}
            n_sw = n_tot = 0
            all_ious: list[float] = []
            lt10_tot = lt10_hit = 0
            over15 = over20 = 0
            for q in manifest["queries"]:
                vid = str(q["video_id"])
                dur = float(q["duration"])
                v5_list = v5_props.get(vid) or []
                h4_list = h4b_props.get(vid) or []
                if not v5_list or len(v5_list) != len(q["timestamps"]) or len(h4_list) != len(v5_list):
                    fused_props[vid] = []
                    continue
                out_list: list[list[float]] = []
                for k, (gs, ge) in enumerate(q["timestamps"]):
                    fs, sw = _fuse_pair_span(
                        (float(v5_list[k][0]), float(v5_list[k][1])),
                        (float(h4_list[k][0]), float(h4_list[k][1])),
                        dur,
                        rule,
                        params,
                    )
                    out_list.append([round(fs[0], 4), round(fs[1], 4)])
                    n_tot += 1
                    if sw:
                        n_sw += 1
                    iou = _tiou(fs[0], fs[1], float(gs), float(ge))
                    all_ious.append(iou)
                    gd = max(1e-6, float(ge) - float(gs))
                    pd = max(0.0, fs[1] - fs[0])
                    if pd > 1.5 * gd:
                        over15 += 1
                    if pd > 2.0 * gd:
                        over20 += 1
                    if gd < 10.0:
                        lt10_tot += 1
                        if iou >= 0.5:
                            lt10_hit += 1
                fused_props[vid] = out_list
            lat_ms = (perf_counter() - t0) * 1000.0 / max(1, n_q)
            ev = _eval_vprg_from_ranking(manifest, ranked_ids, fused_props, tag=f"{bb_tag}_{arm_name}")
            hits_by_arm[arm_name] = ev["per_sentence_hits"]
            sent_groups = ev["sent_groups"]
            arms[arm_name] = {
                "params": params,
                "switched_pct": round(100.0 * n_sw / max(1, n_tot), 2),
                "fusion_cpu_ms_per_para": round(lat_ms, 4),
                "vr_metrics": ev["vr_metrics"],
                "vprg_metrics": ev["vprg_metrics"],
                "diagnostics": {
                    "n_events": n_tot,
                    "mIoU": round(100.0 * float(np.mean(all_ious)), 4) if all_ious else 0.0,
                    "gt_lt10s_cond05": round(100.0 * lt10_hit / max(1, lt10_tot), 2),
                    "gt_lt10s_counts": f"{lt10_hit}/{lt10_tot}",
                    "over_15x_pct": round(100.0 * over15 / max(1, n_tot), 2),
                    "over_2x_pct": round(100.0 * over20 / max(1, n_tot), 2),
                },
            }

        comps: dict[str, Any] = {}
        target_metrics = ("R@10_IoU0.3", "R@10_IoU0.5", "R@10_IoU0.7", "R@100_IoU0.5", "R@100_IoU0.7")
        for arm_name in hits_by_arm:
            if arm_name == "v5_only":
                continue
            comps[arm_name] = {
                mk: paired_cluster_bootstrap(
                    hits_by_arm["v5_only"][mk],
                    hits_by_arm[arm_name][mk],
                    sent_groups,
                    n_resamples=DEFAULT_N_RESAMPLES,
                    seed=seed,
                )
                for mk in target_metrics
                if mk in hits_by_arm["v5_only"] and mk in hits_by_arm[arm_name]
            }
        bb_out[bb_tag] = {"arms": arms, "comparisons_video_clustered": comps}

    return {"n_paragraphs": len(manifest["queries"]), "n_gallery": len(gallery_ids), "backbones": bb_out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=HUB_SEED)
    args = ap.parse_args()

    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0_all = perf_counter()

    print("[1/4] Loading V5 (3 seeds) & H-CORE-4b (s20261213) on CPU...", flush=True)
    v5_models = [load_vpg_checkpoint(V5_CKPT_DIR / f"vpg_transformer_s{s}.pt", device="cpu").eval() for s in V5_SEEDS]
    h4b_model = load_multiscale_vpg_checkpoint(H4B_CKPT, device="cpu").eval()

    print("[2/4] Fitting fusion thresholds strictly on train_clean internal val (300q, seed=20261125)...", flush=True)
    tr_manifest = json.loads((DATA_ROOT / "splits/train_clean_manifest.json").read_text(encoding="utf-8"))
    _, va_sub_m = _split_train_clean_internal(tr_manifest, val_count=300, seed=DEFAULT_UPGRADE_SEED)
    va_recs = list(va_sub_m["activitynet"]["records"])
    extracted_val = _extract_models_on_records(va_recs, DATA_ROOT / "features/train_clean", v5_models, h4b_model)
    fitted = _fit_thresholds_on_train_clean_val(va_recs, extracted_val)
    print(
        f"  OOF-fit locked: DurGate={fitted['dur_gate']['best_params']} | "
        f"DurGateTight={fitted['dur_gate_tight']['best_params']} | "
        f"IoUGated={fitted['iou_gated']['best_params']} | "
        f"UncGated={fitted['unc_gated']['best_params']}",
        flush=True,
    )

    print("[3/4] Evaluating zero-leakage frozen rules on Tune 200q (128f, tol=1e-6s)...", flush=True)
    top1_v5, sp_v5 = _extract_frozen_top1(V5_E2E_PREDS)
    top1_v5g, sp_v5g = _extract_frozen_top1(V5G_E2E_PREDS)
    target_qids = set(top1_v5.keys()) & set(top1_v5g.keys())
    tune_manifest = json.loads((DATA_ROOT / "splits/tune_manifest.json").read_text(encoding="utf-8"))
    tune_recs = [
        r
        for r in tune_manifest["activitynet"]["records"]
        if r.get("task_kind") == "captions" and str(r["query_id"]) in target_qids
    ]
    tune_gids = [str(r["source_group_id"]) for r in tune_recs]
    print(f"  Tune subset matched: {len(tune_recs)} queries", flush=True)
    ex_v5 = _extract_models_on_records(
        tune_recs,
        DATA_ROOT / "features/tune_dense128",
        v5_models,
        h4b_model,
        top1_vid_map=top1_v5,
        text_feat_dir=DATA_ROOT / "features/tune",
    )
    ex_v5g = (
        ex_v5
        if top1_v5 == top1_v5g
        else _extract_models_on_records(
            tune_recs,
            DATA_ROOT / "features/tune_dense128",
            v5_models,
            h4b_model,
            top1_vid_map=top1_v5g,
            text_feat_dir=DATA_ROOT / "features/tune",
        )
    )
    tune_v5 = _eval_tune_pair("V5_e2e", tune_recs, tune_gids, top1_v5, sp_v5, ex_v5, fitted, args.seed)
    tune_v5g = _eval_tune_pair("V5_plus_G_e2e", tune_recs, tune_gids, top1_v5g, sp_v5g, ex_v5g, fitted, args.seed)

    print("[4/4] Evaluating zero-leakage frozen rules on VPRG Dev (N=4,885, D1-1b 3-BB & 2-BB)...", flush=True)
    vprg_res = _eval_vprg_fusion_suite(fitted, args.seed)

    elapsed = perf_counter() - t0_all
    payload = build_experiment_receipt(
        experiment_id="H-CORE-7_ZeroLeakage_Complementary_Fusion",
        hypothesis_id="H-CORE-7-FUSION",
        split="train_clean_val300_fit -> Tune200q(128f) + VPRG_Dev(4885)",
        n_queries=len(tune_recs) + vprg_res["n_paragraphs"],
        seed=args.seed,
        metrics={
            "oof_fit_train_clean_val300": fitted,
            "tune_200q": {"V5_e2e": tune_v5, "V5_plus_G_e2e": tune_v5g},
            "vprg_dev_4885_d11b": vprg_res,
        },
        stats={
            "status_tag": "ZERO_LEAKAGE_OOF_FIT_TRAIN_CLEAN_VAL300",
            "h4b_ckpt_sha256": _sha256_file(H4B_CKPT),
            "v5_e2e_preds_sha256": _sha256_file(V5_E2E_PREDS),
            "v5g_e2e_preds_sha256": _sha256_file(V5G_E2E_PREDS),
            "query_bank_sha256": _sha256_file(QUERY_BANK_PATH),
        },
        compute_telemetry={"device": "cpu_only", "gpu_vram_mib": 0.0, "elapsed_sec": round(elapsed, 2)},
        extra={"utc_timestamp": datetime.now(timezone.utc).isoformat()},
    )
    out_path = args.out_dir / "fusion_results.json"
    atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False), out_path)

    for label, blk in (("V5_e2e", tune_v5), ("V5_plus_G_e2e", tune_v5g)):
        print(f"\n=== Tune 200q (128f, tol=1e-6s) — {label} + H-CORE-4b Axial ===")
        print(f"{'Arm':<22} {'FC@1':>6} {'Strict':>7} {'PE@0.5':>7} {'K>=4':>6} {'K>=6':>6} {'<5s':>6} {'over2x':>7} {'ConcSep':>8} {'Dup':>4} {'ms/q':>6}")
        for aname, m in blk["arms"].items():
            print(
                f"{aname:<22} {m['fc1_pct']:>5.2f}% {m['strict_fc1_pct']:>6.2f}% {m['pe05_pct']:>6.2f}% "
                f"{m['k_ge4_fc1_pct']:>5.2f}% {m['k_ge6_fc1_pct']:>5.2f}% {m['lt5s_pe05_pct']:>5.2f}% "
                f"{m['over2x_pct']:>6.2f}% {m['conc_sep']:>8} {m['dup']:>4} {m['fusion_cpu_ms_per_q']:>6.3f}"
            )
    for bb_tag in ("3bb", "2bb"):
        print(f"\n=== VPRG Dev (N=4,885, D1-1b {bb_tag}) — Zero-Leakage OOF-fit ===")
        print(f"{'Arm':<22} {'R10@0.3':>8} {'R10@0.5':>8} {'R10@0.7':>8} {'R100@0.5':>9} {'GT<10s':>7} {'over1.5x':>9} {'sw%':>6}")
        for aname, m in vprg_res["backbones"][bb_tag]["arms"].items():
            vm = m["vprg_metrics"]
            dm = m["diagnostics"]
            print(
                f"{aname:<22} {vm['R@10_IoU0.3']:>7.2f}% {vm['R@10_IoU0.5']:>7.2f}% {vm['R@10_IoU0.7']:>7.2f}% "
                f"{vm['R@100_IoU0.5']:>8.2f}% {dm['gt_lt10s_cond05']:>6.2f}% {dm['over_15x_pct']:>8.2f}% {m['switched_pct']:>5.1f}%"
            )
    print(f"\nSaved: {out_path} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
