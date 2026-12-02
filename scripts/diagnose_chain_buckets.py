"""Frozen-prediction Zero-Leakage Error Taxonomy by Chain Length (`K=3`, `K=4`, `K>=5`, `K>=4`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    compute_tiou,
)


def _bucket_detailed(k: int) -> str:
    if k == 3:
        return "K=3"
    if k == 4:
        return "K=4"
    if k >= 5:
        return "K>=5"
    return f"K={k}"


def diagnose_predictions_by_bucket(
    queries_gt: Sequence[Mapping[str, Any]],
    preds_by_qid: Mapping[str, Any],
    *,
    refinement_meta: Mapping[str, Any] | None = None,
    pre_preds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit frozen predictions against GT strictly in post-hoc evaluation."""
    buckets = ("ALL", "K=2", "K=3", "K=4", "K>=5", "K>=4")
    stats: dict[str, dict[str, int]] = {
        b: {"total": 0, "vh1": 0, "fc1": 0, "rv_wc": 0, "m1": 0, "mm": 0, "ord": 0, "ev_ok": 0, "ev_tot": 0}
        for b in buckets
    }
    one_miss: dict[str, list[dict[str, Any]]] = {b: [] for b in buckets if b != "K=2"}

    vlm_skip_q = vlm_skip_rv = vlm_skip_rv_wc = vlm_skip_wrong_ev = vlm_skip_tot_ev = vlm_skip_hi_wrong = 0
    vlm_applied: list[dict[str, Any]] = []
    vlm_no_span = 0

    for q in queries_gt:
        qid = str(q["query_id"])
        gvid = str(q["video_id"])
        gevs = list(q["events"])
        k_ev = len(gevs)
        op = _extract_gt_strict_order_pairs(gevs, explicit_pairs=q.get("order_pairs"))
        ep = preds_by_qid.get(qid) or {}
        evid = (ep.get("ranked_video_ids") or [""])[0]
        esp = ((ep.get("top_k_results") or [{}])[0]).get("event_spans") or []

        rv = (evid == gvid)
        ok, mc, _ = _check_candidate_full_chain(gevs, op, esp, tiou_threshold=0.5) if rv else (False, 0, False)

        b_keys = ["ALL", _bucket_detailed(k_ev)]
        if k_ev >= 4:
            b_keys.append("K>=4")
        for b in b_keys:
            if b in stats:
                stats[b]["total"] += 1
                stats[b]["vh1"] += int(rv)
                stats[b]["fc1"] += int(ok)
                stats[b]["ev_ok"] += int(mc)
                stats[b]["ev_tot"] += int(k_ev)

        ri = ((refinement_meta or {}).get(qid) or {}).get("ref_info") or {}
        reason = str(ri.get("reason") or "")
        if bool(ri.get("applied")):
            pok = False
            if pre_preds and qid in pre_preds:
                pp = pre_preds[qid]
                pvid = (pp.get("ranked_video_ids") or [""])[0]
                psp = ((pp.get("top_k_results") or [{}])[0]).get("event_spans") or []
                if pvid == gvid:
                    pok, _, _ = _check_candidate_full_chain(gevs, op, psp, tiou_threshold=0.5)
            vlm_applied.append({"query_id": qid, "k": k_ev, "pre_pass": bool(pok), "post_pass": bool(ok)})
        elif reason == "all_events_confident":
            vlm_skip_q += 1
            if rv:
                vlm_skip_rv += 1
                if not ok:
                    vlm_skip_rv_wc += 1
        elif refinement_meta and qid in refinement_meta:
            vlm_no_span += 1

        if rv and not ok:
            by_cid = {str(s.get("clause_id")): s for s in esp}
            ious, s_errs, e_errs, d_rats, conf_adj, gt_durs = [], [], [], [], [], []
            for i, ev in enumerate(gevs):
                s = by_cid.get(str(ev["clause_id"]), esp[i] if i < len(esp) else {"start_sec": 0.0, "end_sec": 0.0, "score": 1.0})
                p0, p1 = float(s["start_sec"]), float(s["end_sec"])
                g0, g1 = float(ev["start_sec"]), float(ev["end_sec"])
                iou = compute_tiou(p0, p1, g0, g1)
                ious.append(iou)
                s_errs.append(p0 - g0)
                e_errs.append(p1 - g1)
                d_rats.append((p1 - p0) / max(1e-6, g1 - g0))
                gt_durs.append(g1 - g0)
                adj_best = max(
                    (compute_tiou(p0, p1, float(gevs[j]["start_sec"]), float(gevs[j]["end_sec"])) for j in (i - 1, i + 1) if 0 <= j < k_ev),
                    default=0.0,
                )
                conf_adj.append(adj_best > iou + 0.05 and adj_best >= 0.35)
                if reason == "all_events_confident":
                    vlm_skip_tot_ev += 1
                    if iou < 0.5:
                        vlm_skip_wrong_ev += 1
                        if float(s.get("score", 1.0)) >= 0.85:
                            vlm_skip_hi_wrong += 1
            elif_done = False
            misses = [i for i, x in enumerate(ious) if x < 0.5]
            for b in b_keys:
                if b in stats:
                    stats[b]["rv_wc"] += 1
                    if len(misses) == 0:
                        stats[b]["ord"] += 1
                    elif len(misses) == 1:
                        stats[b]["m1"] += 1
                    else:
                        stats[b]["mm"] += 1
            if len(misses) == 1:
                idx = misses[0]
                rec1 = {
                    "iou": ious[idx],
                    "start_err": s_errs[idx],
                    "end_err": e_errs[idx],
                    "dur_ratio": d_rats[idx],
                    "gt_dur": gt_durs[idx],
                    "confused_adj": conf_adj[idx],
                }
                for b in b_keys:
                    if b in one_miss:
                        one_miss[b].append(rec1)
        elif rv and ok and reason == "all_events_confident":
            vlm_skip_tot_ev += k_ev

    table: dict[str, Any] = {}
    for b, s in stats.items():
        n = max(1, s["total"])
        et = max(1, s["ev_tot"])
        table[b] = {
            **s,
            "vh1_rate": round(s["vh1"] / n, 6),
            "fc1_rate": round(s["fc1"] / n, 6),
            "pe_rate": round(s["ev_ok"] / et, 6),
        }

    one_miss_summary: dict[str, Any] = {}
    for b, xs in one_miss.items():
        n = len(xs)
        if n == 0:
            one_miss_summary[b] = {"count": 0}
            continue
        one_miss_summary[b] = {
            "count": n,
            "start_early_lt_neg2s": sum(1 for x in xs if x["start_err"] < -2.0),
            "end_late_gt_pos2s": sum(1 for x in xs if x["end_err"] > 2.0),
            "both_wide": sum(1 for x in xs if x["start_err"] < -2.0 and x["end_err"] > 2.0),
            "too_long_gt_1_25x": sum(1 for x in xs if x["dur_ratio"] > 1.25),
            "short_gt_lt10s_and_wide": sum(1 for x in xs if x["gt_dur"] < 10.0 and x["dur_ratio"] > 1.25),
            "too_short_lt_0_80x": sum(1 for x in xs if x["dur_ratio"] < 0.80),
            "confused_adjacent_event": sum(1 for x in xs if x["confused_adj"]),
            "near_05_ge_045": sum(1 for x in xs if x["iou"] >= 0.45),
            "near_05_ge_040": sum(1 for x in xs if x["iou"] >= 0.40),
            "near_05_ge_035": sum(1 for x in xs if x["iou"] >= 0.35),
        }

    return {
        "by_bucket": table,
        "one_miss_anatomy": one_miss_summary,
        "vlm_gate_audit": {
            "all_events_confident_queries": vlm_skip_q,
            "all_events_confident_right_vid": vlm_skip_rv,
            "all_events_confident_wrong_chains": vlm_skip_rv_wc,
            "all_events_confident_wrong_events": vlm_skip_wrong_ev,
            "all_events_confident_total_events_on_rv": vlm_skip_tot_ev,
            "all_events_confident_high_score_ge_085_wrong_events": vlm_skip_hi_wrong,
            "no_refined_span_queries": vlm_no_span,
            "applied_cases": vlm_applied,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds-json", type=Path, default=Path("work/experiments/vpg_v4_error_diagnosis_20261202/v4_e2e_preds.json"))
    parser.add_argument("--manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("work/experiments/vpg_chain_upgrade_20261203/baseline_diagnosis.json"))
    args = parser.parse_args()

    payload = json.loads(args.preds_json.read_text(encoding="utf-8"))
    post = payload["post_preds"]
    pre = payload.get("pre_preds")
    ref_meta = payload.get("refinement_meta")
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    recs = sorted([r for r in man["activitynet"]["records"] if str(r.get("query_id")) in post], key=lambda r: str(r["query_id"]))

    res = {
        "tune_200q_v4_e2e_post": diagnose_predictions_by_bucket(recs, post, refinement_meta=ref_meta, pre_preds=pre),
        "tune_200q_v4_e2e_pre_vlm": diagnose_predictions_by_bucket(recs, pre) if pre else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["tune_200q_v4_e2e_post"]["vlm_gate_audit"], indent=2))
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
