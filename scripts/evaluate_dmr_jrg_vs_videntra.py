"""Unified Zero-Leakage Evaluator comparing DMR-JRG vs. VIDENTRA across Retrieval, Grounding & E2E."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    _length_bucket,
    _normalize_query_prediction,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)


def _retrieval_hits_by_query(
    queries_gt: Sequence[Mapping[str, Any]],
    preds_by_qid: Mapping[str, Any],
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for q in queries_gt:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        _, vids = _normalize_query_prediction(preds_by_qid.get(qid))
        out[qid] = {
            "h1": 1 if (vids and vids[0] == gt_vid) else 0,
            "h5": 1 if gt_vid in vids[:5] else 0,
            "r20": 1 if gt_vid in vids[:20] else 0,
        }
    return out


def _per_query_chain_and_events(
    queries_gt: Sequence[Mapping[str, Any]],
    preds_by_qid: Mapping[str, Any],
    *,
    tiou_threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    details: dict[str, dict[str, Any]] = {}
    for q in queries_gt:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        gt_evs = list(q["events"])
        order_pairs = _extract_gt_strict_order_pairs(gt_evs, explicit_pairs=q.get("order_pairs"))
        cands, vids = _normalize_query_prediction(preds_by_qid.get(qid))
        top_vid = vids[0] if vids else (str(cands[0].get("video_id") or "") if cands else "")
        right_vid = (top_vid == gt_vid)
        matched = 0
        chain_ok = False
        pred_spans = list(cands[0].get("event_spans") or []) if cands else []
        if right_vid and cands:
            chain_ok, matched, _ = _check_candidate_full_chain(
                gt_evs, order_pairs, pred_spans, tiou_threshold=tiou_threshold
            )
        details[qid] = {
            "query_id": qid,
            "gt_vid": gt_vid,
            "top_vid": top_vid,
            "source_group_id": str(q.get("source_group_id") or gt_vid),
            "k": len(gt_evs),
            "bucket": _length_bucket(len(gt_evs)),
            "right_vid": right_vid,
            "matched_events": matched,
            "total_events": len(gt_evs),
            "chain_ok": chain_ok,
            "pred_spans": pred_spans,
            "gt_events": gt_evs,
        }
    return details


def compare_two_systems(
    label_a: str,
    preds_e2e_a: Mapping[str, Any],
    preds_gv_a: Mapping[str, Any],
    label_b: str,
    preds_e2e_b: Mapping[str, Any],
    preds_gv_b: Mapping[str, Any],
    queries_gt: Sequence[Mapping[str, Any]],
    *,
    indexed_video_ids: set[str],
) -> dict[str, Any]:
    """Run Measures A (Retrieval), B (Grounding: both-right-vid & Given-Video), C (E2E + 4-cell + CI)."""
    n = len(queries_gt)
    ret_a = _retrieval_hits_by_query(queries_gt, preds_e2e_a)
    ret_b = _retrieval_hits_by_query(queries_gt, preds_e2e_b)

    only_a_top1 = sum(1 for q in queries_gt if ret_a[q["query_id"]]["h1"] == 1 and ret_b[q["query_id"]]["h1"] == 0)
    only_b_top1 = sum(1 for q in queries_gt if ret_a[q["query_id"]]["h1"] == 0 and ret_b[q["query_id"]]["h1"] == 1)
    both_top1 = sum(1 for q in queries_gt if ret_a[q["query_id"]]["h1"] == 1 and ret_b[q["query_id"]]["h1"] == 1)

    measure_a_retrieval = {
        "n_queries": n,
        label_a: {
            "hit1_count": sum(v["h1"] for v in ret_a.values()),
            "hit1": round(sum(v["h1"] for v in ret_a.values()) / max(1, n), 6),
            "hit5_count": sum(v["h5"] for v in ret_a.values()),
            "hit5": round(sum(v["h5"] for v in ret_a.values()) / max(1, n), 6),
            "recall20_count": sum(v["r20"] for v in ret_a.values()),
            "recall20": round(sum(v["r20"] for v in ret_a.values()) / max(1, n), 6),
        },
        label_b: {
            "hit1_count": sum(v["h1"] for v in ret_b.values()),
            "hit1": round(sum(v["h1"] for v in ret_b.values()) / max(1, n), 6),
            "hit5_count": sum(v["h5"] for v in ret_b.values()),
            "hit5": round(sum(v["h5"] for v in ret_b.values()) / max(1, n), 6),
            "recall20_count": sum(v["r20"] for v in ret_b.values()),
            "recall20": round(sum(v["r20"] for v in ret_b.values()) / max(1, n), 6),
        },
        "both_top1": both_top1,
        f"only_{label_a}_top1": only_a_top1,
        f"only_{label_b}_top1": only_b_top1,
    }

    # Measure B.1: Intersection where BOTH systems retrieved top-1 video correctly
    det_a = _per_query_chain_and_events(queries_gt, preds_e2e_a)
    det_b = _per_query_chain_and_events(queries_gt, preds_e2e_b)
    both_rv_qids = [str(q["query_id"]) for q in queries_gt if det_a[str(q["query_id"])]["right_vid"] and det_b[str(q["query_id"])]["right_vid"]]

    def _subset_grounding_stats(det: Mapping[str, Any], qids: Sequence[str]) -> dict[str, Any]:
        tot_q = len(qids)
        ch_ok = sum(1 for qid in qids if det[qid]["chain_ok"])
        ev_ok = sum(det[qid]["matched_events"] for qid in qids)
        ev_tot = sum(det[qid]["total_events"] for qid in qids)
        k3_qids = [qid for qid in qids if det[qid]["bucket"] == "3"]
        k4_qids = [qid for qid in qids if det[qid]["bucket"] == ">=4"]
        return {
            "queries": tot_q,
            "full_chain_ok": ch_ok,
            "full_chain_rate": round(ch_ok / max(1, tot_q), 6),
            "events_ok": ev_ok,
            "events_total": ev_tot,
            "per_event_rate": round(ev_ok / max(1, ev_tot), 6),
            "k3_queries": len(k3_qids),
            "k3_chain_ok": sum(1 for qid in k3_qids if det[qid]["chain_ok"]),
            "k3_chain_rate": round(sum(1 for qid in k3_qids if det[qid]["chain_ok"]) / max(1, len(k3_qids)), 6),
            "k4_queries": len(k4_qids),
            "k4_chain_ok": sum(1 for qid in k4_qids if det[qid]["chain_ok"]),
            "k4_chain_rate": round(sum(1 for qid in k4_qids if det[qid]["chain_ok"]) / max(1, len(k4_qids)), 6),
        }

    # Measure B.2: Given-Video on ALL queries
    gv_eval_a = evaluate_activitynet_full_chain(queries_gt, preds_gv_a, indexed_video_ids=indexed_video_ids)
    gv_eval_b = evaluate_activitynet_full_chain(queries_gt, preds_gv_b, indexed_video_ids=indexed_video_ids)
    det_gva = _per_query_chain_and_events(queries_gt, preds_gv_a)
    det_gvb = _per_query_chain_and_events(queries_gt, preds_gv_b)
    all_qids = [str(q["query_id"]) for q in queries_gt]
    gv_ci = paired_source_group_bootstrap_ci(
        gv_eval_a["per_query_hits"],
        gv_eval_b["per_query_hits"],
        [str(q.get("source_group_id") or q["video_id"]) for q in queries_gt],
    )

    measure_b_grounding = {
        "both_right_video_intersection": {
            "n_intersection_queries": len(both_rv_qids),
            label_a: _subset_grounding_stats(det_a, both_rv_qids),
            label_b: _subset_grounding_stats(det_b, both_rv_qids),
        },
        "given_video_all_queries": {
            label_a: {**{k: v for k, v in gv_eval_a.items() if k != "per_query_hits"}, **_subset_grounding_stats(det_gva, all_qids)},
            label_b: {**{k: v for k, v in gv_eval_b.items() if k != "per_query_hits"}, **_subset_grounding_stats(det_gvb, all_qids)},
            f"paired_bootstrap_ci95_{label_a}_minus_{label_b}": gv_ci,
        },
    }

    # Measure C: End-to-End Full-Chain Hit@1 + 4-cell table + Paired Bootstrap CI
    e2e_eval_a = evaluate_activitynet_full_chain(queries_gt, preds_e2e_a, indexed_video_ids=indexed_video_ids)
    e2e_eval_b = evaluate_activitynet_full_chain(queries_gt, preds_e2e_b, indexed_video_ids=indexed_video_ids)
    hits_a = list(e2e_eval_a["per_query_hits"])
    hits_b = list(e2e_eval_b["per_query_hits"])
    groups = [str(q.get("source_group_id") or q["video_id"]) for q in queries_gt]
    e2e_ci = paired_source_group_bootstrap_ci(hits_a, hits_b, groups)

    both_ok = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 1)
    only_a = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    only_b = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    both_fail = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 0)

    # Qualitative examples in both directions
    def _build_example(qid: str) -> dict[str, Any]:
        da, db = det_a[qid], det_b[qid]
        return {
            "query_id": qid,
            "gt_vid": da["gt_vid"],
            "k": da["k"],
            f"{label_a}_top_vid": da["top_vid"],
            f"{label_a}_chain_ok": da["chain_ok"],
            f"{label_a}_matched": f"{da['matched_events']}/{da['total_events']}",
            f"{label_b}_top_vid": db["top_vid"],
            f"{label_b}_chain_ok": db["chain_ok"],
            f"{label_b}_matched": f"{db['matched_events']}/{db['total_events']}",
        }

    ex_only_a = [_build_example(str(q["query_id"])) for q, a, b in zip(queries_gt, hits_a, hits_b) if a == 1 and b == 0][:6]
    ex_only_b = [_build_example(str(q["query_id"])) for q, a, b in zip(queries_gt, hits_a, hits_b) if a == 0 and b == 1][:6]

    measure_c_e2e = {
        label_a: {k: v for k, v in e2e_eval_a.items() if k != "per_query_hits"},
        label_b: {k: v for k, v in e2e_eval_b.items() if k != "per_query_hits"},
        "four_cell_table": {
            "both_pass": both_ok,
            f"only_{label_a}_pass": only_a,
            f"only_{label_b}_pass": only_b,
            "both_fail": both_fail,
        },
        f"paired_bootstrap_ci95_{label_a}_minus_{label_b}": e2e_ci,
        f"examples_only_{label_a}": ex_only_a,
        f"examples_only_{label_b}": ex_only_b,
    }

    return {
        "measure_a_retrieval": measure_a_retrieval,
        "measure_b_grounding": measure_b_grounding,
        "measure_c_end_to_end": measure_c_e2e,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune-videntra", type=Path, required=True)
    parser.add_argument("--tune-dmr", type=Path, required=True)
    parser.add_argument("--tune-gt", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--tune-locked", type=Path, default=Path("work/experiments/dmr_jrg_comparison_20261202/diagnostic_tune_200q.json"))
    parser.add_argument("--vc-v3", type=Path, required=True)
    parser.add_argument("--vc-v4", type=Path, required=True)
    parser.add_argument("--vc-dmr", type=Path, required=True)
    parser.add_argument("--vc-gt", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/valid_confirm_manifest.json"))
    parser.add_argument("--vc-locked", type=Path, default=Path("work/experiments/dmr_jrg_comparison_20261202/clean_valid_confirm_400q.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # 1. Tune 200q
    t_locked = json.loads(args.tune_locked.read_text(encoding="utf-8"))
    t_qids = {str(q["query_id"]) for q in t_locked["queries"]}
    t_gt_all = json.loads(args.tune_gt.read_text(encoding="utf-8"))["activitynet"]["records"]
    t_gt = sorted([r for r in t_gt_all if str(r.get("query_id")) in t_qids], key=lambda r: str(r["query_id"]))
    t_gal_ids = {str(g["canonical_video_id"]) for g in t_locked["gallery"]}
    t_vid_raw = json.loads(args.tune_videntra.read_text(encoding="utf-8"))
    t_dmr_raw = json.loads(args.tune_dmr.read_text(encoding="utf-8"))

    comp_tune = compare_two_systems(
        "videntra_v4_e2e", t_vid_raw["e2e_preds"], t_vid_raw["gv_preds"],
        "dmr_jrg", t_dmr_raw["e2e_preds"], t_dmr_raw["gv_preds"],
        t_gt, indexed_video_ids=t_gal_ids,
    )

    # 2. Valid-Confirm 400q (Zero Overlap)
    vc_locked = json.loads(args.vc_locked.read_text(encoding="utf-8"))
    vc_gt_raw = json.loads(args.vc_gt.read_text(encoding="utf-8"))
    vc_gt = sorted([r for r in vc_gt_raw["activitynet"]["records"] if r.get("task_kind") == "captions"], key=lambda r: str(r["query_id"]))
    vc_gal_ids = {str(g["canonical_video_id"]) for g in vc_locked["gallery"]}

    vc_v3_raw = json.loads(args.vc_v3.read_text(encoding="utf-8"))
    vc_v4_raw = json.loads(args.vc_v4.read_text(encoding="utf-8"))
    vc_dmr_raw = json.loads(args.vc_dmr.read_text(encoding="utf-8"))

    comp_vc_v3 = compare_two_systems(
        "videntra_v3_48f", vc_v3_raw["e2e_preds"], vc_v3_raw["gv_preds"],
        "dmr_jrg", vc_dmr_raw["e2e_preds"], vc_dmr_raw["gv_preds"],
        vc_gt, indexed_video_ids=vc_gal_ids,
    )
    comp_vc_v4 = compare_two_systems(
        "videntra_v4_c2f5", vc_v4_raw["e2e_preds"], vc_v4_raw["gv_preds"],
        "dmr_jrg", vc_dmr_raw["e2e_preds"], vc_dmr_raw["gv_preds"],
        vc_gt, indexed_video_ids=vc_gal_ids,
    )

    res = {
        "diagnostic_tune_200q": {
            "manifest_sha256": t_locked["manifest_sha256"],
            "comparison": comp_tune,
            "dmr_jrg_timing": t_dmr_raw["timing"],
            "dmr_jrg_vram": {"alloc": t_dmr_raw["peak_vram_allocated_mib"], "res": t_dmr_raw["peak_vram_reserved_mib"]},
            "dmr_jrg_coverage": t_dmr_raw["c3d_coverage"],
        },
        "clean_valid_confirm_400q": {
            "manifest_sha256": vc_locked["manifest_sha256"],
            "v3_48f_vs_dmr_jrg": comp_vc_v3,
            "v4_c2f5_vs_dmr_jrg": comp_vc_v4,
            "v3_timing": {"offline_s1_sec": vc_v3_raw["offline_s1_setup_sec"], "e2e": vc_v3_raw["e2e_latency"], "gv": vc_v3_raw["gv_latency"], "vram_alloc": vc_v3_raw["peak_vram_allocated_mib"], "vram_res": vc_v3_raw["peak_vram_reserved_mib"]},
            "v4_timing": {"offline_s1_sec": vc_v4_raw["offline_s1_setup_sec"], "e2e": vc_v4_raw["e2e_latency"], "gv": vc_v4_raw["gv_latency"], "vram_alloc": vc_v4_raw["peak_vram_allocated_mib"], "vram_res": vc_v4_raw["peak_vram_reserved_mib"]},
            "dmr_jrg_timing": vc_dmr_raw["timing"],
            "dmr_jrg_vram": {"alloc": vc_dmr_raw["peak_vram_allocated_mib"], "res": vc_dmr_raw["peak_vram_reserved_mib"]},
            "dmr_jrg_coverage": vc_dmr_raw["c3d_coverage"],
        },
    }
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EVAL_DONE]", args.out)


if __name__ == "__main__":
    main()
