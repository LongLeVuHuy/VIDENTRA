"""Isolated evaluator for multi-event ActivityNet Captions full-chain retrieval and VideoComp pairs.

Never imported by retrieval, sampling, query, or ranking runtime modules.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import AbstractSet, Any, Mapping, Sequence

import numpy as np

VIDEOCOMP_DISRUPTION_TYPES: tuple[str, ...] = (
    "temporal_reordering",
    "action_replacement",
    "segment_mismatch",
)

VIDEOCOMP_TYPE_ALIASES: dict[str, str] = {
    "temp_reorder": "temporal_reordering",
    "temporal_reordering": "temporal_reordering",
    "action_replace": "action_replacement",
    "action_replacement": "action_replacement",
    "seg_mismatch": "segment_mismatch",
    "segment_mismatch": "segment_mismatch",
}


def normalize_videocomp_type(raw_type: str) -> str:
    """Normalize official VideoComp short labels (`temp_reorder`, etc.) to canonical names."""
    key = str(raw_type or "").strip().lower()
    return VIDEOCOMP_TYPE_ALIASES.get(key, key)


def videocomp_us_to_sec(val: int | float) -> float:
    """Convert VideoComp microsecond integer timestamps to seconds."""
    return float(val) / 1_000_000.0


def compute_tiou(pred_start: float, pred_end: float, gt_start: float, gt_end: float) -> float:
    """Compute 1D temporal Intersection-over-Union over intervals `[start, end)`."""
    ps, pe = float(pred_start), float(pred_end)
    gs, ge = float(gt_start), float(gt_end)
    if not (math.isfinite(ps) and math.isfinite(pe) and math.isfinite(gs) and math.isfinite(ge)):
        return 0.0
    if pe <= ps or ge <= gs:
        return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def _extract_gt_strict_order_pairs(
    gt_events: Sequence[Mapping[str, Any]],
    explicit_pairs: Sequence[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Return `(earlier_cid, later_cid)` pairs representing strict non-overlapping chronological order."""
    pairs: set[tuple[str, str]] = set()
    if explicit_pairs:
        for a, b in explicit_pairs:
            pairs.add((str(a), str(b)))

    indexed = [
        (str(ev["clause_id"]), float(ev["start_sec"]), float(ev["end_sec"]))
        for ev in gt_events
    ]
    for i in range(len(indexed)):
        cid_a, st_a, et_a = indexed[i]
        for j in range(len(indexed)):
            if i == j:
                continue
            cid_b, st_b, et_b = indexed[j]
            # Strict non-overlapping GT order; concurrent overlapping GT events allow overlap
            if et_a <= st_b + 1e-6 and (st_a < st_b - 1e-6 or et_a < et_b - 1e-6):
                pairs.add((cid_a, cid_b))
    return sorted(pairs)


def _extract_gt_concurrent_pairs(
    gt_events: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Return `(cid_a, cid_b)` pairs whose GT intervals strictly overlap in time."""
    pairs: list[tuple[str, str]] = []
    indexed = [
        (str(ev["clause_id"]), float(ev["start_sec"]), float(ev["end_sec"]))
        for ev in gt_events
    ]
    for i in range(len(indexed)):
        cid_a, st_a, et_a = indexed[i]
        for j in range(i + 1, len(indexed)):
            cid_b, st_b, et_b = indexed[j]
            if min(et_a, et_b) - max(st_a, st_b) > 1e-6:
                pairs.append((cid_a, cid_b))
    return pairs


def _parse_valid_predicted_interval(sp: Mapping[str, Any] | None) -> tuple[float, float] | None:
    """Validate and normalize a predicted span to `(start_sec, end_sec)` or `None` if missing/malformed."""
    if sp is None or str(sp.get("status", "supported")).strip().lower() == "missing":
        return None
    raw_s = sp.get("start_sec")
    raw_e = sp.get("end_sec")
    if raw_s is None or raw_e is None or isinstance(raw_s, bool) or isinstance(raw_e, bool):
        return None
    try:
        ps = float(raw_s)
        pe = float(raw_e)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(ps) and math.isfinite(pe) and pe > ps):
        return None
    return (ps, pe)


def _inspect_candidate_spans(
    gt_events: Sequence[Mapping[str, Any]],
    strict_order_pairs: Sequence[tuple[str, str]],
    pred_spans: Sequence[Mapping[str, Any]],
    *,
    tiou_threshold: float,
    concurrent_pairs: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Inspect candidate spans for tIoU, monotonic vs. strict ordering, duplicates, and interval validity."""
    span_by_cid: dict[str, Mapping[str, Any]] = {}
    valid_intervals: dict[str, tuple[float, float]] = {}
    has_duplicate_cids = False
    invalid_intervals = 0
    for sp in pred_spans:
        cid = str(sp.get("clause_id") or "")
        if not cid:
            continue
        is_missing = str(sp.get("status", "supported")).strip().lower() == "missing"
        parsed = _parse_valid_predicted_interval(sp)
        if not is_missing and parsed is None:
            invalid_intervals += 1
        if cid in span_by_cid:
            has_duplicate_cids = True
        else:
            span_by_cid[cid] = sp
            if parsed is not None:
                valid_intervals[cid] = parsed

    total_events = len(gt_events)
    if total_events == 0:
        return {
            "total_events": 0,
            "matched_thresh": 0,
            "matched_03": 0,
            "matched_05": 0,
            "matched_07": 0,
            "tious": [],
            "monotonic_ok": False,
            "strict_ok": False,
            "mono_pairs_ok": 0,
            "strict_pairs_ok": 0,
            "total_pairs": len(strict_order_pairs),
            "concurrent_ok": 0,
            "total_concurrent": len(concurrent_pairs),
            "has_duplicate_cids": has_duplicate_cids,
            "invalid_intervals": invalid_intervals,
        }

    tious: list[float] = []
    matched_thresh = 0
    matched_03 = 0
    matched_05 = 0
    matched_07 = 0
    for gt_ev in gt_events:
        cid = str(gt_ev["clause_id"])
        iv = valid_intervals.get(cid)
        if iv is None:
            tious.append(0.0)
            continue
        ps, pe = iv
        tiou = compute_tiou(ps, pe, float(gt_ev["start_sec"]), float(gt_ev["end_sec"]))
        tious.append(tiou)
        if tiou >= float(tiou_threshold):
            matched_thresh += 1
        if tiou >= 0.3:
            matched_03 += 1
        if tiou >= 0.5:
            matched_05 += 1
        if tiou >= 0.7:
            matched_07 += 1

    mono_pairs_ok = 0
    strict_pairs_ok = 0
    for cid_a, cid_b in strict_order_pairs:
        iv_a = valid_intervals.get(cid_a)
        iv_b = valid_intervals.get(cid_b)
        if iv_a is None or iv_b is None:
            continue
        sa, ea = iv_a
        sb, eb = iv_b
        if sa <= sb + 1e-6 and ea <= eb + 1e-6:
            mono_pairs_ok += 1
        if ea <= sb + 1e-6 and sa <= sb + 1e-6 and ea <= eb + 1e-6:
            strict_pairs_ok += 1

    concurrent_ok = 0
    for cid_a, cid_b in concurrent_pairs:
        iv_a = valid_intervals.get(cid_a)
        iv_b = valid_intervals.get(cid_b)
        if iv_a is None or iv_b is None:
            continue
        sa, ea = iv_a
        sb, eb = iv_b
        if min(ea, eb) - max(sa, sb) > 1e-6:
            concurrent_ok += 1

    all_matched = matched_thresh >= total_events
    n_pairs = len(strict_order_pairs)
    return {
        "total_events": total_events,
        "matched_thresh": matched_thresh,
        "matched_03": matched_03,
        "matched_05": matched_05,
        "matched_07": matched_07,
        "tious": tious,
        "monotonic_ok": bool(all_matched and mono_pairs_ok == n_pairs),
        "strict_ok": bool(all_matched and strict_pairs_ok == n_pairs),
        "mono_pairs_ok": mono_pairs_ok,
        "strict_pairs_ok": strict_pairs_ok,
        "total_pairs": n_pairs,
        "concurrent_ok": concurrent_ok,
        "total_concurrent": len(concurrent_pairs),
        "has_duplicate_cids": has_duplicate_cids,
        "invalid_intervals": invalid_intervals,
    }


def _check_candidate_full_chain(
    gt_events: Sequence[Mapping[str, Any]],
    strict_order_pairs: Sequence[tuple[str, str]],
    pred_spans: Sequence[Mapping[str, Any]],
    *,
    tiou_threshold: float,
    ordering_mode: str = "monotonic",
) -> tuple[bool, int, int]:
    """Check whether one candidate prediction matches every GT event and chronological constraint."""
    info = _inspect_candidate_spans(
        gt_events,
        strict_order_pairs,
        pred_spans,
        tiou_threshold=tiou_threshold,
    )
    ok = info["strict_ok"] if ordering_mode == "strict" else info["monotonic_ok"]
    return bool(ok), int(info["matched_thresh"]), int(info["total_events"])


def _length_bucket(k: int) -> str:
    if k <= 1:
        return "1"
    if k == 2:
        return "2"
    if k == 3:
        return "3"
    return ">=4"


def _exact_length_bucket(k: int) -> str:
    if k <= 1:
        return "1"
    if k in (2, 3, 4, 5):
        return str(k)
    return ">=6"


def _normalize_query_prediction(raw_pred: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize prediction payload to `(top_k_candidate_dicts, top20_video_ids)`."""
    if raw_pred is None:
        return [], []
    if isinstance(raw_pred, (list, tuple)):
        cands = [dict(c) for c in raw_pred if isinstance(c, Mapping)]
        vids = [str(c.get("video_id") or "") for c in cands if c.get("video_id")]
        return cands, list(dict.fromkeys(vids))
    if isinstance(raw_pred, Mapping):
        if "top_k_results" in raw_pred and isinstance(raw_pred["top_k_results"], (list, tuple)):
            cands = [dict(c) for c in raw_pred["top_k_results"] if isinstance(c, Mapping)]
        elif "video_id" in raw_pred and "event_spans" in raw_pred:
            cands = [dict(raw_pred)]
        else:
            cands = []
        raw_vids = raw_pred.get("ranked_video_ids") or [
            str(c.get("video_id") or "") for c in cands if c.get("video_id")
        ]
        vids = list(dict.fromkeys(str(v) for v in raw_vids if str(v)))
        return cands, vids
    return [], []


def evaluate_activitynet_full_chain(
    locked_queries: Sequence[Mapping[str, Any]],
    predictions_by_qid: Mapping[str, Any],
    *,
    indexed_video_ids: AbstractSet[str] | None = None,
    given_video_predictions_by_qid: Mapping[str, Any] | None = None,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate locked multi-event ActivityNet queries with fixed denominator (zero GT filtering)."""
    n_total = len(locked_queries)
    exact_keys = ("1", "2", "3", "4", "5", ">=6")
    if n_total == 0:
        return {
            "total_queries": 0,
            "tiou_threshold": float(tiou_threshold),
            "full_chain_hit_at_1": 0.0,
            "full_chain_hit_at_1_monotonic": 0.0,
            "full_chain_hit_at_1_count": 0,
            "full_chain_hit_at_1_strict_order": 0.0,
            "full_chain_hit_at_1_strict_order_count": 0,
            "full_chain_hit_at_5": 0.0,
            "given_video_full_chain_hit_at_1": 0.0,
            "given_video_full_chain_hit_at_1_strict_order": 0.0,
            "conditional_full_chain_hit_at_1_given_top1_video": 0.0,
            "video_recall_at_20": 0.0,
            "per_event_tiou_05_rate": 0.0,
            "e2e_per_event_recall": 0.0,
            "e2e_mean_tiou": 0.0,
            "retrieval": {
                "r_at_1": 0.0, "r_at_5": 0.0, "r_at_10": 0.0, "r_at_20": 0.0,
                "mrr": 0.0, "medr": 0.0, "ndcg_at_10": 0.0,
            },
            "given_video_grounding": {
                "r1_at_03": 0.0, "r1_at_05": 0.0, "r1_at_07": 0.0, "miou": 0.0,
            },
            "temporal_relations": {
                "total_order_pairs": 0, "monotonic_order_accuracy": 0.0,
                "strict_order_accuracy": 0.0, "total_concurrent_pairs": 0,
                "concurrent_overlap_consistency": 0.0,
            },
            "coverage": 0.0,
            "missing_predictions": 0,
            "missing_from_index": 0,
            "by_chain_length": {"2": {}, "3": {}, ">=4": {}},
            "by_exact_chain_length": {k: {} for k in exact_keys},
            "diagnostics": {"duplicate_clause_id_queries": 0, "invalid_interval_spans": 0},
            "per_query_hits": [],
        }

    hit1_list: list[int] = []
    hit1_strict_list: list[int] = []
    hit5_list: list[int] = []
    given_vid_hits: list[int] = []
    given_vid_strict_hits: list[int] = []
    top1_video_hits = 0
    r1_list: list[int] = []
    r5_list: list[int] = []
    r10_list: list[int] = []
    rec20_list: list[int] = []
    rr_list: list[float] = []
    ndcg10_list: list[float] = []
    rank_list: list[int] = []
    total_events_all = 0
    matched_events_all = 0
    e2e_tiou_sum = 0.0
    gv_m03_all = 0
    gv_m05_all = 0
    gv_m07_all = 0
    gv_tiou_sum = 0.0
    total_order_pairs = 0
    mono_order_pairs_ok = 0
    strict_order_pairs_ok = 0
    total_concurrent_pairs = 0
    concurrent_pairs_ok = 0
    duplicate_cid_queries = 0
    invalid_interval_spans = 0
    missing_preds = 0
    missing_index = 0
    covered = 0

    bucket_queries: dict[str, int] = defaultdict(int)
    bucket_chain_hits: dict[str, int] = defaultdict(int)
    bucket_ev_total: dict[str, int] = defaultdict(int)
    bucket_ev_hits: dict[str, int] = defaultdict(int)

    exact_queries: dict[str, int] = defaultdict(int)
    exact_chain_hits: dict[str, int] = defaultdict(int)
    exact_strict_hits: dict[str, int] = defaultdict(int)
    exact_ev_total: dict[str, int] = defaultdict(int)
    exact_ev_hits: dict[str, int] = defaultdict(int)
    exact_tiou_sum: dict[str, float] = defaultdict(float)

    miss_rank_penalty = (len(indexed_video_ids) + 1) if indexed_video_ids is not None else 21

    for q in locked_queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        gt_events = list(q.get("events") or [])
        n_ev = len(gt_events)
        b_key = _length_bucket(n_ev)
        ex_key = _exact_length_bucket(n_ev)
        bucket_queries[b_key] += 1
        bucket_ev_total[b_key] += n_ev
        exact_queries[ex_key] += 1
        exact_ev_total[ex_key] += n_ev
        total_events_all += n_ev

        order_pairs = _extract_gt_strict_order_pairs(
            gt_events, explicit_pairs=q.get("order_pairs")
        )
        concurrent_pairs = _extract_gt_concurrent_pairs(gt_events)
        total_order_pairs += len(order_pairs)
        total_concurrent_pairs += len(concurrent_pairs)

        vid_indexed = (indexed_video_ids is None) or (gt_vid in indexed_video_ids)
        if not vid_indexed:
            missing_index += 1

        cands, top_vids = _normalize_query_prediction(predictions_by_qid.get(qid))
        if not cands and not top_vids:
            missing_preds += 1
        elif vid_indexed:
            covered += 1

        rank_pos: int | None = None
        if vid_indexed and gt_vid in top_vids:
            rank_pos = top_vids.index(gt_vid) + 1

        r1 = 1 if rank_pos == 1 else 0
        r5 = 1 if (rank_pos is not None and rank_pos <= 5) else 0
        r10 = 1 if (rank_pos is not None and rank_pos <= 10) else 0
        rec20 = 1 if (rank_pos is not None and rank_pos <= 20) else 0
        r1_list.append(r1)
        r5_list.append(r5)
        r10_list.append(r10)
        rec20_list.append(rec20)
        rr_list.append((1.0 / float(rank_pos)) if rank_pos is not None else 0.0)
        ndcg10_list.append((1.0 / math.log2(rank_pos + 1)) if (rank_pos is not None and rank_pos <= 10) else 0.0)
        rank_list.append(rank_pos if rank_pos is not None else max(miss_rank_penalty, len(top_vids) + 1))
        if vid_indexed and cands and str(cands[0].get("video_id") or "") == gt_vid:
            top1_video_hits += 1

        # Top-1 full-chain evaluation (both Monotonic and Strict Non-Overlapping)
        h1 = 0
        h1_strict = 0
        top1_ev_hits = 0
        q_e2e_tiou = 0.0
        if vid_indexed and cands:
            c1 = cands[0]
            if str(c1.get("video_id") or "") == gt_vid:
                info1 = _inspect_candidate_spans(
                    gt_events,
                    order_pairs,
                    c1.get("event_spans") or (),
                    tiou_threshold=tiou_threshold,
                    concurrent_pairs=concurrent_pairs,
                )
                top1_ev_hits = int(info1["matched_thresh"])
                h1 = 1 if info1["monotonic_ok"] else 0
                h1_strict = 1 if info1["strict_ok"] else 0
                q_e2e_tiou = float(sum(info1["tious"]))
                if info1["has_duplicate_cids"]:
                    duplicate_cid_queries += 1
                invalid_interval_spans += int(info1["invalid_intervals"])

        # Top-5 independent evaluation: at least one of top-5 results has right video AND full chain
        h5 = 0
        if vid_indexed and cands:
            for c_i in cands[:5]:
                if str(c_i.get("video_id") or "") == gt_vid:
                    ok_i, _, _ = _check_candidate_full_chain(
                        gt_events,
                        order_pairs,
                        c_i.get("event_spans") or (),
                        tiou_threshold=tiou_threshold,
                        ordering_mode="monotonic",
                    )
                    if ok_i:
                        h5 = 1
                        break

        # Given-video full-chain & grounding evaluation
        gv_h = 0
        gv_h_strict = 0
        if vid_indexed:
            gv_raw = (
                given_video_predictions_by_qid.get(qid)
                if given_video_predictions_by_qid is not None
                else None
            )
            gv_cands, _ = _normalize_query_prediction(gv_raw)
            target_cand = next(
                (c for c in gv_cands if str(c.get("video_id") or gt_vid) == gt_vid),
                None,
            )
            if target_cand is None and cands:
                target_cand = next(
                    (c for c in cands if str(c.get("video_id") or "") == gt_vid),
                    None,
                )
            if target_cand is not None:
                info_gv = _inspect_candidate_spans(
                    gt_events,
                    order_pairs,
                    target_cand.get("event_spans") or (),
                    tiou_threshold=tiou_threshold,
                    concurrent_pairs=concurrent_pairs,
                )
                gv_h = 1 if info_gv["monotonic_ok"] else 0
                gv_h_strict = 1 if info_gv["strict_ok"] else 0
                gv_m03_all += int(info_gv["matched_03"])
                gv_m05_all += int(info_gv["matched_05"])
                gv_m07_all += int(info_gv["matched_07"])
                gv_tiou_sum += float(sum(info_gv["tious"]))
                mono_order_pairs_ok += int(info_gv["mono_pairs_ok"])
                strict_order_pairs_ok += int(info_gv["strict_pairs_ok"])
                concurrent_pairs_ok += int(info_gv["concurrent_ok"])

        hit1_list.append(h1)
        hit1_strict_list.append(h1_strict)
        hit5_list.append(h5)
        given_vid_hits.append(gv_h)
        given_vid_strict_hits.append(gv_h_strict)
        matched_events_all += top1_ev_hits
        e2e_tiou_sum += q_e2e_tiou
        bucket_chain_hits[b_key] += h1
        bucket_ev_hits[b_key] += top1_ev_hits
        exact_chain_hits[ex_key] += h1
        exact_strict_hits[ex_key] += h1_strict
        exact_ev_hits[ex_key] += top1_ev_hits
        exact_tiou_sum[ex_key] += q_e2e_tiou

    legacy_keys = ["2", "3", ">=4"]
    if bucket_queries.get("1", 0) > 0:
        legacy_keys = ["1", *legacy_keys]
    by_len: dict[str, dict[str, Any]] = {}
    for bk in legacy_keys:
        qn = bucket_queries[bk]
        en = bucket_ev_total[bk]
        by_len[bk] = {
            "queries": qn,
            "full_chain_hit_at_1": round(bucket_chain_hits[bk] / max(1, qn), 6) if qn else 0.0,
            "events": en,
            "per_event_tiou_05_rate": round(bucket_ev_hits[bk] / max(1, en), 6) if en else 0.0,
        }

    by_exact_len: dict[str, dict[str, Any]] = {}
    for ek in exact_keys:
        qn = exact_queries[ek]
        en = exact_ev_total[ek]
        by_exact_len[ek] = {
            "queries": qn,
            "events": en,
            "full_chain_hit_at_1": round(exact_chain_hits[ek] / max(1, qn), 6) if qn else 0.0,
            "full_chain_hit_at_1_strict_order": round(exact_strict_hits[ek] / max(1, qn), 6) if qn else 0.0,
            "per_event_tiou_05_rate": round(exact_ev_hits[ek] / max(1, en), 6) if en else 0.0,
            "e2e_mean_tiou": round(exact_tiou_sum[ek] / max(1, en), 6) if en else 0.0,
        }

    fc_mono = round(sum(hit1_list) / float(n_total), 6)
    fc_strict = round(sum(hit1_strict_list) / float(n_total), 6)
    pe_rate = round(matched_events_all / max(1, total_events_all), 6)
    return {
        "total_queries": n_total,
        "tiou_threshold": float(tiou_threshold),
        "full_chain_hit_at_1": fc_mono,
        "full_chain_hit_at_1_monotonic": fc_mono,
        "full_chain_hit_at_1_count": int(sum(hit1_list)),
        "full_chain_hit_at_1_strict_order": fc_strict,
        "full_chain_hit_at_1_strict_order_count": int(sum(hit1_strict_list)),
        "full_chain_hit_at_5": round(sum(hit5_list) / float(n_total), 6),
        "given_video_full_chain_hit_at_1": round(sum(given_vid_hits) / float(n_total), 6),
        "given_video_full_chain_hit_at_1_strict_order": round(sum(given_vid_strict_hits) / float(n_total), 6),
        "conditional_full_chain_hit_at_1_given_top1_video": round(sum(hit1_list) / float(top1_video_hits), 6) if top1_video_hits > 0 else 0.0,
        "video_recall_at_20": round(sum(rec20_list) / float(n_total), 6),
        "per_event_tiou_05_rate": pe_rate,
        "e2e_per_event_recall": pe_rate,
        "e2e_mean_tiou": round(e2e_tiou_sum / max(1, total_events_all), 6),
        "retrieval": {
            "r_at_1": round(sum(r1_list) / float(n_total), 6),
            "r_at_5": round(sum(r5_list) / float(n_total), 6),
            "r_at_10": round(sum(r10_list) / float(n_total), 6),
            "r_at_20": round(sum(rec20_list) / float(n_total), 6),
            "mrr": round(sum(rr_list) / float(n_total), 6),
            "medr": round(float(np.median(np.asarray(rank_list, dtype=np.float64))), 6),
            "ndcg_at_10": round(sum(ndcg10_list) / float(n_total), 6),
        },
        "given_video_grounding": {
            "r1_at_03": round(gv_m03_all / max(1, total_events_all), 6),
            "r1_at_05": round(gv_m05_all / max(1, total_events_all), 6),
            "r1_at_07": round(gv_m07_all / max(1, total_events_all), 6),
            "miou": round(gv_tiou_sum / max(1, total_events_all), 6),
        },
        "temporal_relations": {
            "total_order_pairs": int(total_order_pairs),
            "monotonic_order_accuracy": round(mono_order_pairs_ok / max(1, total_order_pairs), 6) if total_order_pairs > 0 else 1.0,
            "strict_order_accuracy": round(strict_order_pairs_ok / max(1, total_order_pairs), 6) if total_order_pairs > 0 else 1.0,
            "total_concurrent_pairs": int(total_concurrent_pairs),
            "concurrent_overlap_consistency": round(concurrent_pairs_ok / max(1, total_concurrent_pairs), 6) if total_concurrent_pairs > 0 else 1.0,
        },
        "coverage": round(covered / float(n_total), 6),
        "missing_predictions": int(missing_preds),
        "missing_from_index": int(missing_index),
        "by_chain_length": by_len,
        "by_exact_chain_length": by_exact_len,
        "diagnostics": {
            "duplicate_clause_id_queries": int(duplicate_cid_queries),
            "invalid_interval_spans": int(invalid_interval_spans),
        },
        "per_query_hits": hit1_list,
        "per_query_strict_hits": hit1_strict_list,
    }


def paired_source_group_bootstrap_ci(
    hits_a: Sequence[int | float],
    hits_b: Sequence[int | float],
    source_group_ids: Sequence[str],
    *,
    n_resamples: int = 2000,
    seed: int = 20261124,
) -> dict[str, Any]:
    """Paired cluster bootstrap on `source_group_id` for metric deltas (`hits_a - hits_b`)."""
    n = len(hits_a)
    if n == 0 or len(hits_b) != n or len(source_group_ids) != n:
        raise ValueError("hits_a, hits_b, and source_group_ids must have equal non-zero length")

    a_arr = np.asarray(hits_a, dtype=np.float64)
    b_arr = np.asarray(hits_b, dtype=np.float64)
    delta_obs = float(np.mean(a_arr - b_arr))
    rescued = int(np.sum((a_arr > b_arr)))
    lost = int(np.sum((b_arr > a_arr)))

    by_group: dict[str, tuple[float, int]] = {}
    grp_sums: dict[str, float] = defaultdict(float)
    grp_cnts: dict[str, int] = defaultdict(int)
    for idx, gid in enumerate(source_group_ids):
        gs = str(gid)
        grp_sums[gs] += float(a_arr[idx] - b_arr[idx])
        grp_cnts[gs] += 1
    groups = sorted(grp_cnts.keys())
    g_sum_arr = np.asarray([grp_sums[g] for g in groups], dtype=np.float64)
    g_cnt_arr = np.asarray([grp_cnts[g] for g in groups], dtype=np.float64)
    by_group.clear()

    rng = np.random.default_rng(int(seed))
    n_groups = len(groups)
    boot_deltas = np.empty(int(n_resamples), dtype=np.float64)
    for b_idx in range(int(n_resamples)):
        sample_idx = rng.integers(0, n_groups, size=n_groups)
        tot_cnt = float(np.sum(g_cnt_arr[sample_idx]))
        boot_deltas[b_idx] = float(np.sum(g_sum_arr[sample_idx])) / max(1.0, tot_cnt)

    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n_queries": n,
        "n_groups": n_groups,
        "delta": round(delta_obs, 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "rescued": rescued,
        "lost": lost,
        "net": rescued - lost,
        "significant_gt_zero": bool(float(ci_low) > 0.0),
    }


def evaluate_videocomp(
    pairs: Sequence[Mapping[str, Any]],
    scores_by_pair_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate VideoComp pairs across domains and disruption types with explicit ties + `all` product."""
    buckets: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "ties": 0, "missing": 0}
    )
    overall_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "ties": 0, "missing": 0}
    )

    domains: set[str] = set()
    for pair in pairs:
        pid = str(pair.get("pair_id") or pair.get("key") or "")
        dom = str(pair.get("domain") or "unknown")
        ptype = normalize_videocomp_type(str(pair.get("type") or ""))
        domains.add(dom)
        b_dom = buckets[(dom, ptype)]
        b_all = overall_type[ptype]
        b_dom["total"] += 1
        b_all["total"] += 1

        sc = scores_by_pair_id.get(pid)
        if sc is None or "positive_score" not in sc or "negative_score" not in sc:
            b_dom["missing"] += 1
            b_all["missing"] += 1
            continue
        pos = float(sc["positive_score"])
        neg = float(sc["negative_score"])
        if pos > neg:
            b_dom["correct"] += 1
            b_all["correct"] += 1
        elif pos == neg:
            b_dom["ties"] += 1
            b_all["ties"] += 1

    def _summarize_group(counts_by_type: dict[str, dict[str, int]]) -> dict[str, Any]:
        out_t: dict[str, Any] = {}
        all_prod = 1.0
        for t in VIDEOCOMP_DISRUPTION_TYPES:
            c = counts_by_type.get(t, {"total": 0, "correct": 0, "ties": 0, "missing": 0})
            acc = round(c["correct"] / float(c["total"]), 6) if c["total"] > 0 else 0.0
            out_t[t] = {
                "total": c["total"],
                "correct": c["correct"],
                "ties": c["ties"],
                "missing": c["missing"],
                "accuracy": acc,
            }
            all_prod *= acc
        return {
            **out_t,
            "all": round(float(all_prod), 6),
        }

    by_domain: dict[str, Any] = {}
    for dom in sorted(domains):
        sub = {t: buckets[(dom, t)] for t in VIDEOCOMP_DISRUPTION_TYPES if (dom, t) in buckets}
        by_domain[dom] = _summarize_group(sub)

    return {
        "total_pairs": len(pairs),
        "by_domain": by_domain,
        "overall": _summarize_group(overall_type),
    }
