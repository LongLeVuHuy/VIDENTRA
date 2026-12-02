"""Isolated Ground-Truth Error Diagnosis for Frozen VPG E2E Predictions (`Zero Leakage`, Tune Only)."""
from __future__ import annotations

import argparse
from collections import Counter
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
    _length_bucket,
    _normalize_query_prediction,
    compute_tiou,
    evaluate_activitynet_full_chain,
)


def _load_tune_an_queries(manifest_path: Path, target_qids: set[str]) -> list[dict[str, Any]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = []
    for item in data.get("activitynet", {}).get("records", []):
        if item.get("task_kind") != "captions":
            continue
        qid = str(item.get("query_id") or "")
        if qid not in target_qids:
            continue
        events = []
        for idx, ev in enumerate(item.get("events", [])):
            events.append({
                "clause_id": f"e{idx}",
                "start_sec": float(ev["start_sec"]),
                "end_sec": float(ev["end_sec"]),
                "text": str(ev.get("text") or ""),
            })
        queries.append({
            "query_id": qid,
            "video_id": str(item["video_id"]),
            "source_group_id": str(item.get("source_group_id") or item["video_id"]),
            "duration_sec": float(item.get("duration_sec") or 0.0),
            "events": events,
            "strict_order_pairs": _extract_gt_strict_order_pairs(events),
        })
    queries.sort(key=lambda r: r["query_id"])
    return queries


def _med(vals: Sequence[float]) -> float | None:
    return round(float(np.median(vals)), 4) if vals else None


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def _summarize_missed_events(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not items:
        return {"count": 0}
    start_errs = [float(x["start_err_sec"]) for x in items]
    end_errs = [float(x["end_err_sec"]) for x in items]
    abs_starts = [abs(x) for x in start_errs]
    abs_ends = [abs(x) for x in end_errs]
    dur_ratios = [float(x["dur_ratio"]) for x in items]
    tious = [float(x["tiou"]) for x in items]
    scores = [float(x["pred_score"]) for x in items]
    gt_durs = [float(x["gt_dur"]) for x in items]
    pred_durs = [float(x["pred_dur"]) for x in items]

    start_gt_end = sum(1 for a, b in zip(abs_starts, abs_ends) if a > b + 0.5)
    end_gt_start = sum(1 for a, b in zip(abs_starts, abs_ends) if b > a + 0.5)
    both_close = len(items) - start_gt_end - end_gt_start

    too_long = sum(1 for r in dur_ratios if r > 1.25)
    too_short = sum(1 for r in dur_ratios if r < 0.80)
    similar_len_shifted = len(items) - too_long - too_short

    both_left = sum(1 for se, ee in zip(start_errs, end_errs) if se < -0.5 and ee < -0.5)
    both_right = sum(1 for se, ee in zip(start_errs, end_errs) if se > 0.5 and ee > 0.5)

    pos_counts = Counter(str(x["pos_role"]) for x in items)
    lowest_in_chain = sum(1 for x in items if x.get("is_lowest_score_in_chain"))

    return {
        "count": len(items),
        "tiou_median": _med(tious),
        "near_05_ge_045": sum(1 for t in tious if t >= 0.45),
        "near_05_ge_040": sum(1 for t in tious if t >= 0.40),
        "near_05_ge_035": sum(1 for t in tious if t >= 0.35),
        "zero_overlap_tiou_0": sum(1 for t in tious if t <= 1e-6),
        "start_err_median_sec": _med(start_errs),
        "end_err_median_sec": _med(end_errs),
        "abs_start_err_median_sec": _med(abs_starts),
        "abs_end_err_median_sec": _med(abs_ends),
        "start_drift_dominant": start_gt_end,
        "end_drift_dominant": end_gt_start,
        "balanced_drift": both_close,
        "both_shifted_left": both_left,
        "both_shifted_right": both_right,
        "too_long_gt_1_25x": too_long,
        "too_short_lt_0_80x": too_short,
        "similar_len_shifted_0_80_1_25": similar_len_shifted,
        "dur_ratio_median": _med(dur_ratios),
        "gt_dur_median_sec": _med(gt_durs),
        "pred_dur_median_sec": _med(pred_durs),
        "pos_roles": dict(pos_counts),
        "pred_score_median": _med(scores),
        "pred_score_p10": round(float(np.percentile(scores, 10)), 4),
        "pred_score_p90": round(float(np.percentile(scores, 90)), 4),
        "lowest_score_in_chain_count": lowest_in_chain,
    }


def diagnose_frozen_predictions(
    *,
    preds_json_path: Path,
    manifest_path: Path,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    payload = json.loads(preds_json_path.read_text(encoding="utf-8"))
    pre_preds: dict[str, Any] = payload["pre_preds"]
    post_preds: dict[str, Any] = payload["post_preds"]
    vlm_meta: dict[str, Any] = payload.get("vlm_rerank_meta") or {}
    ref_meta: dict[str, Any] = payload.get("refinement_meta") or {}

    target_qids = set(post_preds.keys())
    queries = _load_tune_an_queries(manifest_path, target_qids)
    indexed_vids = {q["video_id"] for q in queries}

    ev_pre = evaluate_activitynet_full_chain(queries, pre_preds, indexed_video_ids=indexed_vids, tiou_threshold=tiou_threshold)
    ev_post = evaluate_activitynet_full_chain(queries, post_preds, indexed_video_ids=indexed_vids, tiou_threshold=tiou_threshold)

    buckets: dict[str, list[dict[str, Any]]] = {"all": [], "3": [], ">=4": [], "2": []}
    missed_single_by_bucket: dict[str, list[dict[str, Any]]] = {"all": [], "3": [], ">=4": [], "2": []}
    missed_all_by_bucket: dict[str, list[dict[str, Any]]] = {"all": [], "3": [], ">=4": [], "2": []}
    hit_all_scores: list[float] = []
    hit_all_ratios: list[float] = []
    hit_all_gt_durs: list[float] = []

    pre_right_vid = 0
    post_right_vid = 0
    vlm_rerank_flips = Counter()
    ref_reason_counts = Counter()
    confident_wrong_stats = Counter()
    applied_cases: list[dict[str, Any]] = []

    for q in queries:
        qid = q["query_id"]
        gt_vid = q["video_id"]
        gt_events = q["events"]
        k_ev = len(gt_events)
        bkt = _length_bucket(k_ev)

        pre_cands, pre_vids = _normalize_query_prediction(pre_preds.get(qid))
        post_cands, post_vids = _normalize_query_prediction(post_preds.get(qid))
        pre_top_vid = pre_cands[0]["video_id"] if pre_cands else (pre_vids[0] if pre_vids else "")
        post_top_vid = post_cands[0]["video_id"] if post_cands else (post_vids[0] if post_vids else "")

        if pre_top_vid == gt_vid:
            pre_right_vid += 1
        if post_top_vid == gt_vid:
            post_right_vid += 1

        pre_pass, _, _ = (
            _check_candidate_full_chain(
                gt_events, q["strict_order_pairs"], pre_cands[0].get("event_spans", []), tiou_threshold=tiou_threshold
            )
            if (pre_cands and pre_top_vid == gt_vid)
            else (False, 0, k_ev)
        )
        post_spans = post_cands[0].get("event_spans", []) if post_cands else []
        post_pass, matched_k, total_k = (
            _check_candidate_full_chain(
                gt_events, q["strict_order_pairs"], post_spans, tiou_threshold=tiou_threshold
            )
            if (post_cands and post_top_vid == gt_vid)
            else (False, 0, k_ev)
        )

        # VLM rerank transition
        v_applied = bool((vlm_meta.get(qid) or {}).get("applied"))
        if v_applied:
            vlm_rerank_flips[f"vid_{pre_top_vid == gt_vid}->{post_top_vid == gt_vid}"] += 1
            vlm_rerank_flips[f"chain_{pre_pass}->{post_pass}"] += 1

        right_vid = (post_top_vid == gt_vid)
        entry = {
            "qid": qid,
            "k": k_ev,
            "right_vid": right_vid,
            "post_pass": post_pass,
            "matched_k": matched_k,
            "missed_k": total_k - matched_k if right_vid else None,
            "order_only_fail": bool(right_vid and matched_k == total_k and not post_pass),
        }
        buckets["all"].append(entry)
        buckets[bkt].append(entry)

        # Event-level inspection when GT video is rank-1
        per_ev_records: list[dict[str, Any]] = []
        if right_vid:
            span_by_cid = {str(sp.get("clause_id") or ""): sp for sp in post_spans}
            chain_scores = [
                float((span_by_cid.get(f"e{i}") or {}).get("score", (span_by_cid.get(f"e{i}") or {}).get("confidence", 0.5)))
                for i in range(k_ev)
            ]
            min_chain_score = min(chain_scores) if chain_scores else 0.0
            for i, gev in enumerate(gt_events):
                cid = gev["clause_id"]
                sp = span_by_cid.get(cid)
                gs, ge = float(gev["start_sec"]), float(gev["end_sec"])
                ps = float(sp.get("start_sec", 0.0)) if sp else 0.0
                pe = float(sp.get("end_sec", 0.0)) if sp else 0.0
                tiou = compute_tiou(ps, pe, gs, ge) if sp else 0.0
                gt_dur = max(0.1, ge - gs)
                pred_dur = max(0.0, pe - ps)
                sc = float(sp.get("score", sp.get("confidence", 0.5))) if sp else 0.0
                pos_role = "first" if i == 0 else ("last" if i == k_ev - 1 else "middle")
                ev_rec = {
                    "qid": qid,
                    "k": k_ev,
                    "ev_idx": i,
                    "pos_role": pos_role,
                    "tiou": round(tiou, 4),
                    "gt_start": gs,
                    "gt_end": ge,
                    "pred_start": ps,
                    "pred_end": pe,
                    "start_err_sec": ps - gs,
                    "end_err_sec": pe - ge,
                    "gt_dur": gt_dur,
                    "pred_dur": pred_dur,
                    "dur_ratio": pred_dur / gt_dur,
                    "pred_score": sc,
                    "is_lowest_score_in_chain": bool(abs(sc - min_chain_score) <= 1e-6),
                }
                if tiou >= tiou_threshold:
                    hit_all_scores.append(sc)
                    hit_all_ratios.append(pred_dur / gt_dur)
                    hit_all_gt_durs.append(gt_dur)
                else:
                    per_ev_records.append(ev_rec)
                    missed_all_by_bucket["all"].append(ev_rec)
                    missed_all_by_bucket[bkt].append(ev_rec)

            if len(per_ev_records) == 1 and not entry["order_only_fail"]:
                missed_single_by_bucket["all"].extend(per_ev_records)
                missed_single_by_bucket[bkt].extend(per_ev_records)

        # Refinement audit
        rm = ref_meta.get(qid) or {}
        rinfo = rm.get("ref_info") or {}
        if rinfo.get("applied"):
            reason = "applied"
            pre_ref_spans = rm.get("pre_refine_spans") or []
            pre_ref_pass, pre_ref_matched, _ = (
                _check_candidate_full_chain(
                    gt_events, q["strict_order_pairs"], pre_ref_spans, tiou_threshold=tiou_threshold
                )
                if right_vid
                else (False, 0, k_ev)
            )
            pre_ref_by_cid = {str(sp.get("clause_id") or ""): sp for sp in pre_ref_spans}
            post_ref_by_cid = {str(sp.get("clause_id") or ""): sp for sp in post_spans}
            ref_ev_diffs = []
            for ridx in rinfo.get("refined_indices") or []:
                cid = f"e{ridx}"
                gev = gt_events[ridx] if ridx < k_ev else None
                sp0 = pre_ref_by_cid.get(cid)
                sp1 = post_ref_by_cid.get(cid)
                t0 = compute_tiou(sp0["start_sec"], sp0["end_sec"], gev["start_sec"], gev["end_sec"]) if (gev and sp0) else None
                t1 = compute_tiou(sp1["start_sec"], sp1["end_sec"], gev["start_sec"], gev["end_sec"]) if (gev and sp1) else None
                ref_ev_diffs.append({
                    "ev_idx": ridx,
                    "score": float((sp0 or {}).get("score", 0.0)),
                    "pre_tiou": round(t0, 4) if t0 is not None else None,
                    "post_tiou": round(t1, 4) if t1 is not None else None,
                })
            applied_cases.append({
                "qid": qid,
                "k": k_ev,
                "right_vid": right_vid,
                "pre_refine_chain_pass": pre_ref_pass,
                "post_refine_chain_pass": post_pass,
                "pre_matched": pre_ref_matched,
                "post_matched": matched_k,
                "refined_events": ref_ev_diffs,
            })
        elif rinfo.get("reason") == "all_events_confident":
            reason = "all_events_confident"
            if right_vid and not post_pass:
                confident_wrong_stats["right_vid_wrong_chain"] += 1
                if matched_k == total_k - 1:
                    confident_wrong_stats["missed_1_event"] += 1
            elif not right_vid:
                confident_wrong_stats["wrong_vid"] += 1
        else:
            reason = str(rinfo.get("reason") or "no_refined_span")
        ref_reason_counts[reason] += 1

    decomposition_by_bucket: dict[str, Any] = {}
    for bkt_name, items in buckets.items():
        if not items:
            continue
        rv = [x for x in items if x["right_vid"]]
        rv_wrong = [x for x in rv if not x["post_pass"]]
        missed_hist = Counter(x["missed_k"] for x in rv_wrong if not x["order_only_fail"])
        decomposition_by_bucket[bkt_name] = {
            "total_queries": len(items),
            "right_video": len(rv),
            "wrong_video": len(items) - len(rv),
            "full_chain_pass": sum(1 for x in items if x["post_pass"]),
            "right_video_wrong_chain": len(rv_wrong),
            "exactly_1_event_missed": sum(1 for x in rv_wrong if not x["order_only_fail"] and x["missed_k"] == 1),
            "multi_event_missed": sum(1 for x in rv_wrong if not x["order_only_fail"] and (x["missed_k"] or 0) >= 2),
            "order_only_missed": sum(1 for x in rv_wrong if x["order_only_fail"]),
            "missed_event_count_hist": {str(k): v for k, v in sorted(missed_hist.items())},
        }

    return {
        "counts_parity": {
            "pre_vlm": {
                "video_hit_at_1": pre_right_vid,
                "full_chain_hit_at_1": int(sum(1 for h in ev_pre.get("per_query_hits", []) if h)),
            },
            "post_vlm": {
                "video_hit_at_1": post_right_vid,
                "full_chain_hit_at_1": int(sum(1 for h in ev_post.get("per_query_hits", []) if h)),
                "per_event_tiou_05": round(ev_post["per_event_tiou_05_rate"] * 100.0, 2),
            },
        },
        "right_video_wrong_chain_decomposition": decomposition_by_bucket,
        "missed_1_event_anatomy": {
            b: _summarize_missed_events(missed_single_by_bucket[b])
            for b in ("all", "3", ">=4")
        },
        "all_missed_events_anatomy": {
            b: _summarize_missed_events(missed_all_by_bucket[b])
            for b in ("all", "3", ">=4")
        },
        "hit_events_reference": {
            "count": len(hit_all_scores),
            "pred_score_median": _med(hit_all_scores),
            "pred_score_p10": round(float(np.percentile(hit_all_scores, 10)), 4) if hit_all_scores else None,
            "pred_score_min": round(min(hit_all_scores), 4) if hit_all_scores else None,
            "dur_ratio_median": _med(hit_all_ratios),
            "gt_dur_median_sec": _med(hit_all_gt_durs),
        },
        "vlm_audit": {
            "rerank_flips": dict(vlm_rerank_flips),
            "refinement_reason_counts": dict(ref_reason_counts),
            "all_events_confident_breakdown": dict(confident_wrong_stats),
            "applied_cases": applied_cases,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnose full-chain errors on frozen VPG E2E predictions.")
    ap.add_argument("--preds-json", type=Path, required=True)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"),
    )
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    diag = diagnose_frozen_predictions(preds_json_path=args.preds_json, manifest_path=args.manifest)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(args.out_json)
    print(json.dumps(diag, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
