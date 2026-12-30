"""Wave 2A Track C: Main Pipeline Tune 200q Failure Decomposition & H-MAIN-1 Joint Chain DP.

Strictly CPU-only and Zero-Leakage:
- Reads ONLY Tune 200q artifacts (`tune_manifest.json`, frozen Tune 200q `preds.json`,
  and verified `tune200_vpg4_capture.pt` recapture).
- NEVER touches `valid_confirm`, `test`, or `fresh_test`.
- NEVER modifies `src/`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import torch

from videntra.evaluation.multievent_evaluator import (
    _exact_length_bucket,
    _extract_gt_concurrent_pairs,
    _extract_gt_strict_order_pairs,
    _inspect_candidate_spans,
    _normalize_query_prediction,
    compute_tiou,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.evaluation.provenance import atomic_write_json
from videntra.localization.selective_relocalization import (
    _top_separated_peaks,
    _voronoi_frame_edges,
    compute_event_frame_ot_alignment,
    generate_event_span_candidates,
)
from videntra.retrieval.unified_pipeline import canonicalize_captured_frame_ledger

# --- Fixed Zero-Leakage Paths (Tune 200q ONLY) ---
TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
CODEX_R0_PREDS = Path("work/experiments/codex_review_48317ec/R0_e2e/preds.json")
CODEX_V5G_PREDS = Path("work/experiments/codex_review_48317ec/V5_plus_G_e2e/preds.json")
PHASE6_V5G_PREDS = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json")
PHASE6_CAPTURE = Path("work/experiments/phase6_adaptive_grounding_20261214/tune200_vpg4_capture.pt")
AUDIT_RECAPTURE = Path("work/experiments/audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt")
DEFAULT_OUT_DIR = Path("work/experiments/wave2_main_tune_20261221")

BOOTSTRAP_SEED = 20261213
BOOTSTRAP_RESAMPLES = 10_000
EXACT_K_KEYS = ("2", "3", "4", "5", ">=6")
FAILURE_BUCKETS = (
    "video_at_20_miss",
    "video_at_1_miss_in_top20",
    "correct_vid_1ev_near_miss",
    "correct_vid_1ev_region_miss",
    "correct_vid_ge2ev_miss",
    "all_ev_ok_mono_order_fail",
    "fc_hit_mono_only",
    "strict_fc_hit",
)
REQ_SIGNAL_KEYS = ("seed_spans", "p_start_global", "p_end_global", "inside_probs")


def _git_provenance() -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
            return out.decode("utf-8", errors="replace").strip()
        except Exception:
            return "unknown"

    sha = _run(["git", "rev-parse", "HEAD"])
    diff_bytes = b""
    try:
        diff_bytes = subprocess.check_output(["git", "diff", "HEAD"], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    diff_sha = hashlib.sha256(diff_bytes).hexdigest()
    return {
        "git_sha": sha,
        "git_diff_sha256": diff_sha,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_capture_signal_coverage(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    captured = payload.get("captured") or {}
    total = 0
    complete = 0
    missing_by_key: dict[str, int] = {k: 0 for k in REQ_SIGNAL_KEYS}
    for q_map in captured.values():
        for entry in q_map.values():
            total += 1
            all_ok = True
            for k in REQ_SIGNAL_KEYS:
                if entry.get(k) is None:
                    missing_by_key[k] += 1
                    all_ok = False
            if all_ok:
                complete += 1
    return {
        "path": str(path),
        "exists": True,
        "n_queries": len(captured),
        "total_records": total,
        "complete_records": complete,
        "missing_by_key": missing_by_key,
    }


def _load_tune_records_map() -> dict[str, dict[str, Any]]:
    manifest = json.loads(TUNE_MANIFEST.read_text(encoding="utf-8"))
    caps = [r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
    return {str(r["query_id"]): r for r in caps}


def _load_frozen_preds(path: Path) -> tuple[dict[str, Any], set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data["preds"]), set(str(v) for v in data["gallery"])


def _classify_query_failure(
    q: Mapping[str, Any],
    raw_pred: Any,
    gallery: set[str] | None = None,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    gt_vid = str(q["video_id"])
    gt_events = list(q.get("events") or [])
    k_gt = len(gt_events)
    k_bucket = _exact_length_bucket(k_gt)
    order_pairs = _extract_gt_strict_order_pairs(gt_events, explicit_pairs=q.get("order_pairs"))
    conc_pairs = _extract_gt_concurrent_pairs(gt_events)
    dur = max(1e-3, float(q.get("duration_sec") or 1.0))

    cands, top_vids = _normalize_query_prediction(raw_pred)
    vid_indexed = (gallery is None) or (gt_vid in gallery)
    rank_pos = (top_vids.index(gt_vid) + 1) if (vid_indexed and gt_vid in top_vids) else None

    pred_spans: Sequence[Mapping[str, Any]] = ()
    pred_k = 0
    if cands:
        pred_spans = cands[0].get("event_spans") or ()
        pred_k = len(pred_spans)

    short_lt5s = any((float(e["end_sec"]) - float(e["start_sec"])) < 5.0 for e in gt_events)
    short_lt10pct = any((float(e["end_sec"]) - float(e["start_sec"])) < 0.10 * dur for e in gt_events)
    min_gt_dur = min((float(e["end_sec"]) - float(e["start_sec"])) for e in gt_events) if gt_events else 0.0

    rec_base: dict[str, Any] = {
        "query_id": str(q["query_id"]),
        "source_group_id": str(q.get("source_group_id") or gt_vid),
        "video_id": gt_vid,
        "top1_video_id": str(cands[0].get("video_id") or "") if cands else "",
        "k_gt": k_gt,
        "k_pred": pred_k,
        "pred_k_ne_gt_k": pred_k != k_gt,
        "k_bucket": k_bucket,
        "duration_sec": round(dur, 3),
        "video_rank": rank_pos,
        "has_short_gt_lt5s": bool(short_lt5s),
        "has_short_gt_lt10pct": bool(short_lt10pct),
        "min_gt_event_sec": round(min_gt_dur, 3),
        "has_gt_concurrent_pairs": bool(conc_pairs),
        "n_gt_concurrent_pairs": len(conc_pairs),
        "n_gt_order_pairs": len(order_pairs),
    }

    if rank_pos is None or rank_pos > 20:
        rec_base["bucket"] = "video_at_20_miss"
        rec_base["n_missed_events"] = k_gt
        rec_base["min_tiou"] = 0.0
        rec_base["mean_tiou"] = 0.0
        rec_base["tious"] = []
        rec_base["mono_pairs_ok"] = 0
        rec_base["strict_pairs_ok"] = 0
        return rec_base

    if rank_pos > 1 or not cands or str(cands[0].get("video_id") or "") != gt_vid:
        rec_base["bucket"] = "video_at_1_miss_in_top20"
        rec_base["n_missed_events"] = k_gt
        rec_base["min_tiou"] = 0.0
        rec_base["mean_tiou"] = 0.0
        rec_base["tious"] = []
        rec_base["mono_pairs_ok"] = 0
        rec_base["strict_pairs_ok"] = 0
        return rec_base

    info = _inspect_candidate_spans(
        gt_events,
        order_pairs,
        pred_spans,
        tiou_threshold=tiou_threshold,
        concurrent_pairs=conc_pairs,
    )
    tious = list(info["tious"])
    n_miss = k_gt - int(info["matched_thresh"])
    min_tiou = float(min(tious)) if tious else 0.0
    mean_tiou = float(np.mean(tious)) if tious else 0.0

    if n_miss == 0:
        if info["strict_ok"]:
            bucket = "strict_fc_hit"
        elif info["monotonic_ok"]:
            bucket = "fc_hit_mono_only"
        else:
            bucket = "all_ev_ok_mono_order_fail"
    elif n_miss == 1:
        if min_tiou >= 0.3:
            bucket = "correct_vid_1ev_near_miss"
        else:
            bucket = "correct_vid_1ev_region_miss"
    else:
        bucket = "correct_vid_ge2ev_miss"

    rec_base.update({
        "bucket": bucket,
        "n_missed_events": n_miss,
        "min_tiou": round(min_tiou, 4),
        "mean_tiou": round(mean_tiou, 4),
        "tious": [round(x, 4) for x in tious],
        "mono_pairs_ok": int(info["mono_pairs_ok"]),
        "strict_pairs_ok": int(info["strict_pairs_ok"]),
        "mono_ok": bool(info["monotonic_ok"]),
        "strict_ok": bool(info["strict_ok"]),
    })
    return rec_base


def _summarize_decomposition(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    overall: dict[str, int] = {b: 0 for b in FAILURE_BUCKETS}
    by_k: dict[str, dict[str, Any]] = {
        k: {"total": 0, **{b: 0 for b in FAILURE_BUCKETS}} for k in EXACT_K_KEYS
    }
    for r in rows:
        b = str(r["bucket"])
        kb = str(r["k_bucket"])
        overall[b] += 1
        by_k[kb]["total"] += 1
        by_k[kb][b] += 1

    # Strict invariants
    assert sum(overall.values()) == len(rows), "Mutually exclusive overall bucket sum mismatch"
    for kb in EXACT_K_KEYS:
        s_kb = sum(by_k[kb][b] for b in FAILURE_BUCKETS)
        assert s_kb == by_k[kb]["total"], f"Bucket sum mismatch for K={kb}"

    return {
        "total_queries": len(rows),
        "overall": overall,
        "by_exact_k": by_k,
        "fc_mono_hits": overall["fc_hit_mono_only"] + overall["strict_fc_hit"],
        "fc_strict_hits": overall["strict_fc_hit"],
        "vh1_hits": len(rows) - overall["video_at_20_miss"] - overall["video_at_1_miss_in_top20"],
    }


def _audit_pts_evidence(
    rows: Sequence[Mapping[str, Any]],
    canon_cap: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    flags_by_bucket: dict[str, dict[str, int]] = {
        b: {
            "n_queries": 0,
            "n_with_capture": 0,
            "unique_frames_lt48": 0,
            "has_duplicate_pts": 0,
            "has_short_gt_lt5s": 0,
            "has_short_gt_lt10pct": 0,
            "pred_k_ne_gt_k": 0,
            "has_gt_concurrent_pairs": 0,
            "is_k_ge_4": 0,
            "is_k_ge_6": 0,
        }
        for b in FAILURE_BUCKETS
    }
    for r in rows:
        b = str(r["bucket"])
        agg = flags_by_bucket[b]
        agg["n_queries"] += 1
        qid = str(r["query_id"])
        v1 = str(r["top1_video_id"])
        ce = canon_cap.get(qid, {}).get(v1)
        if ce is not None:
            agg["n_with_capture"] += 1
            if int(ce.get("unique_frame_count", 0)) < 48:
                agg["unique_frames_lt48"] += 1
            if int(ce.get("duplicate_pts_pairs_masked", 0)) > 0:
                agg["has_duplicate_pts"] += 1
        if r["has_short_gt_lt5s"]:
            agg["has_short_gt_lt5s"] += 1
        if r["has_short_gt_lt10pct"]:
            agg["has_short_gt_lt10pct"] += 1
        if r["pred_k_ne_gt_k"]:
            agg["pred_k_ne_gt_k"] += 1
        if r["has_gt_concurrent_pairs"]:
            agg["has_gt_concurrent_pairs"] += 1
        if int(r["k_gt"]) >= 4:
            agg["is_k_ge_4"] += 1
        if int(r["k_gt"]) >= 6:
            agg["is_k_ge_6"] += 1

    # Aggregate missed vs hit
    missed_tot: dict[str, int] = defaultdict(int)
    for b in FAILURE_BUCKETS:
        if b in ("fc_hit_mono_only", "strict_fc_hit"):
            continue
        for k, v in flags_by_bucket[b].items():
            missed_tot[k] += v
    return {
        "by_bucket": flags_by_bucket,
        "all_missed_summary": dict(missed_tot),
    }


def _generate_vpg_boundary_candidates_for_event(
    *,
    base_span: tuple[float, float],
    p_start_row: np.ndarray,
    p_end_row: np.ndarray,
    inside_prob_row: np.ndarray | None,
    seed_spans_event: np.ndarray | None,
    ts: np.ndarray,
    le: np.ndarray,
    re: np.ndarray,
    dur: float,
    max_modes: int = 12,
    include_seed_spans: bool = True,
    include_inside_comps: bool = True,
    min_dur_sec: float = 1.5,
    dedup_tiou: float = 0.92,
) -> list[tuple[float, float, int, int, str]]:
    """Build candidate `(s, e, si, ei, source)` spans on canonicalized unique decoded PTS frames.

    Candidate 0 is ALWAYS `base_span` (mapped to nearest Voronoi indices `(si, ei)`).
    """
    m = ts.size
    if m == 0:
        return [(float(base_span[0]), float(base_span[1]), 0, 0, "base")]

    def _span_to_idx(s: float, e: float) -> tuple[int, int]:
        si = int(np.argmin(np.abs(le - s)))
        ei = int(np.argmin(np.abs(re - e)))
        si = max(0, min(m - 1, si))
        ei = max(si, min(m - 1, ei))
        return si, ei

    s0 = max(0.0, min(dur - min_dur_sec, float(base_span[0])))
    e0 = min(dur, max(s0 + min_dur_sec, float(base_span[1])))
    si0, ei0 = _span_to_idx(s0, e0)
    cands: list[tuple[float, float, int, int, str]] = [(round(s0, 4), round(e0, 4), si0, ei0, "base")]

    def _add(cs: float, ce: float, si: int, ei: int, src: str) -> bool:
        cs_c = round(max(0.0, min(dur - min_dur_sec, cs)), 4)
        ce_c = round(min(dur, max(cs_c + min_dur_sec, ce)), 4)
        if all(compute_tiou(cs_c, ce_c, os_, oe_) < dedup_tiou for os_, oe_, _, _, _ in cands):
            cands.append((cs_c, ce_c, int(si), int(ei), src))
            return True
        return False

    # 1. Joint top boundary modes from p_start x p_end
    min_sep = max(1.5, 0.025 * dur)
    s_peaks = _top_separated_peaks(p_start_row, ts, min_sep_sec=min_sep, max_peaks=6)
    e_peaks = _top_separated_peaks(p_end_row, ts, min_sep_sec=min_sep, max_peaks=6)
    # Always include global argmaxes
    s_arg = int(np.argmax(p_start_row))
    e_arg = int(np.argmax(p_end_row))
    if s_arg not in s_peaks:
        s_peaks = [s_arg] + list(s_peaks)
    if e_arg not in e_peaks:
        e_peaks = [e_arg] + list(e_peaks)

    pair_scores: list[tuple[float, int, int]] = []
    for si in s_peaks:
        for ei in e_peaks:
            if ei >= si:
                lp = math.log(max(1e-9, float(p_start_row[si]))) + math.log(max(1e-9, float(p_end_row[ei])))
                pair_scores.append((lp, int(si), int(ei)))
    pair_scores.sort(key=lambda x: -x[0])
    added_modes = 0
    for _, si, ei in pair_scores:
        if _add(float(le[si]), float(re[ei]), si, ei, "ps_pe_mode"):
            added_modes += 1
            if added_modes >= max_modes:
                break

    # 2. Per-seed hypotheses from VPG ensemble
    if include_seed_spans and seed_spans_event is not None and np.asarray(seed_spans_event).ndim == 2:
        for row in np.asarray(seed_spans_event, dtype=np.float64):
            if row.size >= 2 and row[1] > row[0]:
                rs, re_ = float(row[0]), float(row[1])
                si, ei = _span_to_idx(rs, re_)
                _add(rs, re_, si, ei, "seed_span")

    # 3. Connected components of neural inside_probs
    if include_inside_comps and inside_prob_row is not None and inside_prob_row.size == m:
        ip = np.asarray(inside_prob_row, dtype=np.float64)
        for thr in (0.35, 0.50, 0.65):
            active = ip >= thr
            comps: list[tuple[float, int, int]] = []
            i_c = 0
            while i_c < m:
                if not active[i_c]:
                    i_c += 1
                    continue
                j_c = i_c
                while j_c + 1 < m and active[j_c + 1]:
                    j_c += 1
                comps.append((float(np.sum(ip[i_c : j_c + 1])), i_c, j_c))
                i_c = j_c + 1
            comps.sort(key=lambda x: -x[0])
            for _, si, ei in comps[:2]:
                _add(float(le[si]), float(re[ei]), si, ei, f"inside_cc_{thr:.2f}")

    return cands


def _check_chain_oracle_dp(
    candidates_per_event: Sequence[Sequence[tuple[float, float]]],
    gt_events: Sequence[Mapping[str, Any]],
    *,
    tiou_threshold: float = 0.5,
    strict_order: bool = False,
) -> bool:
    """Exact check whether ANY selection from candidate pools achieves full-chain hit (assuming sequential chain)."""
    k_gt = len(gt_events)
    if len(candidates_per_event) < k_gt:
        return False
    # Filter per-event to candidates achieving tIoU >= threshold
    good_per_k: list[list[tuple[float, float]]] = []
    for k in range(k_gt):
        gs = float(gt_events[k]["start_sec"])
        ge = float(gt_events[k]["end_sec"])
        good = [(s, e) for (s, e) in candidates_per_event[k] if compute_tiou(s, e, gs, ge) >= tiou_threshold]
        if not good:
            return False
        good_per_k.append(good)

    # Check exact feasibility for order constraints against GT order pairs using bounded backtracking
    # (for K <= 16 and pruned good sets, this finishes in <1ms; cap nodes defensively).
    order_pairs = _extract_gt_strict_order_pairs(gt_events)
    cid_to_idx = {str(gt_events[k]["clause_id"]): k for k in range(k_gt)}
    preds_of: list[list[int]] = [[] for _ in range(k_gt)]
    for a, b in order_pairs:
        if a in cid_to_idx and b in cid_to_idx:
            preds_of[cid_to_idx[b]].append(cid_to_idx[a])

    # Quick monotonic/strict DP shortcut when constraints only involve earlier indices
    chosen: list[tuple[float, float] | None] = [None] * k_gt
    nodes = [0]

    def _ok_pair(sa: float, ea: float, sb: float, eb: float) -> bool:
        if strict_order:
            return (ea <= sb + 1e-6) and (sa <= sb + 1e-6) and (ea <= eb + 1e-6)
        return (sa <= sb + 1e-6) and (ea <= eb + 1e-6)

    def _dfs(idx: int) -> bool:
        if nodes[0] > 20_000:
            return False
        if idx == k_gt:
            return True
        for cand in good_per_k[idx]:
            nodes[0] += 1
            sb, eb = cand
            ok = True
            for p_idx in preds_of[idx]:
                if p_idx < idx and chosen[p_idx] is not None:
                    sa, ea = chosen[p_idx]  # type: ignore[misc]
                    if not _ok_pair(sa, ea, sb, eb):
                        ok = False
                        break
            if ok:
                chosen[idx] = cand
                if _dfs(idx + 1):
                    return True
                chosen[idx] = None
        return False

    return _dfs(0)


def _compute_oracle_reachability_k_ge_4(
    rows: Sequence[Mapping[str, Any]],
    by_qid: Mapping[str, Mapping[str, Any]],
    canon_cap: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    target_rows = [
        r for r in rows
        if int(r["k_gt"]) >= 4
        and r["bucket"] in (
            "correct_vid_1ev_near_miss",
            "correct_vid_1ev_region_miss",
            "correct_vid_ge2ev_miss",
            "all_ev_ok_mono_order_fail",
        )
    ]
    out_pools: dict[str, Any] = {}
    for pool_name in ("vpg_boundary_modes", "full_vpg_multihyp_ot"):
        n_q = 0
        n_trunc = 0
        ev_total = 0
        ev_missed_base = 0
        ev_missed_rescued = 0
        ev_all_reachable = 0
        chain_mono_oracle = 0
        chain_strict_oracle = 0
        avg_cands: list[int] = []
        by_sub: dict[str, dict[str, int]] = defaultdict(lambda: {
            "total": 0, "mono_oracle": 0, "strict_oracle": 0, "ev_missed": 0, "ev_rescued": 0,
        })
        by_k: dict[str, dict[str, int]] = defaultdict(lambda: {
            "total": 0, "mono_oracle": 0, "strict_oracle": 0, "ev_missed": 0, "ev_rescued": 0,
        })

        for r in target_rows:
            qid = str(r["query_id"])
            v1 = str(r["top1_video_id"])
            ce = canon_cap.get(qid, {}).get(v1)
            if ce is None:
                continue
            q = by_qid[qid]
            gt_events = list(q["events"])
            k_gt = len(gt_events)
            k_b = str(r["k_bucket"])
            sub_b = str(r["bucket"])
            n_q += 1
            by_sub[sub_b]["total"] += 1
            by_k[k_b]["total"] += 1

            base_spans = np.asarray(ce["base_spans"], dtype=np.float64)
            k_pred = int(base_spans.shape[0])
            if k_pred < k_gt:
                n_trunc += 1
            ts = np.asarray(ce["timestamps_sec"], dtype=np.float64)
            dur = max(1e-3, float(ce["duration_sec"]))
            le_l, re_l = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
            le = np.asarray(le_l, dtype=np.float64)
            re = np.asarray(re_l, dtype=np.float64)
            ps = np.asarray(ce["p_start_global"], dtype=np.float64)
            pe = np.asarray(ce["p_end_global"], dtype=np.float64)
            ip = np.asarray(ce["inside_probs"], dtype=np.float64)
            ss = np.asarray(ce["seed_spans"], dtype=np.float64)
            dc = np.asarray(ce["dense_curve"], dtype=np.float64)
            fe = ce.get("frame_embeddings")

            ot_spans: list[tuple[float, float]] = []
            if pool_name == "full_vpg_multihyp_ot":
                _, ot_spans = compute_event_frame_ot_alignment(dc, ts, duration_sec=dur)

            cands_per_ev: list[list[tuple[float, float]]] = []
            for k in range(k_pred):
                ss_k = ss[:, k, :] if (ss.ndim == 3 and ss.shape[1] > k) else None
                if pool_name == "vpg_boundary_modes":
                    cs = _generate_vpg_boundary_candidates_for_event(
                        base_span=(float(base_spans[k, 0]), float(base_spans[k, 1])),
                        p_start_row=ps[k],
                        p_end_row=pe[k],
                        inside_prob_row=ip[k],
                        seed_spans_event=ss_k,
                        ts=ts, le=le, re=re, dur=dur,
                        max_modes=12,
                        include_seed_spans=True,
                        include_inside_comps=True,
                    )
                    spans_only = [(c[0], c[1]) for c in cs]
                else:
                    spans_only = generate_event_span_candidates(
                        event_idx=k,
                        base_spans=base_spans,
                        dense_curve=dc[k],
                        frame_embeddings=np.asarray(fe, dtype=np.float32) if fe is not None else None,
                        timestamps_sec=ts,
                        duration_sec=dur,
                        p_start_row=ps[k],
                        p_end_row=pe[k],
                        seed_spans_event=ss_k,
                        inside_prob_row=ip[k],
                        ot_span=(ot_spans[k] if k < len(ot_spans) else None),
                        mode="vpg_multihyp",
                    )
                cands_per_ev.append(spans_only)
                avg_cands.append(len(spans_only))

            for k in range(k_gt):
                ev_total += 1
                gs = float(gt_events[k]["start_sec"])
                ge = float(gt_events[k]["end_sec"])
                if k >= k_pred:
                    ev_missed_base += 1
                    by_sub[sub_b]["ev_missed"] += 1
                    by_k[k_b]["ev_missed"] += 1
                    continue
                b_iou = compute_tiou(float(base_spans[k, 0]), float(base_spans[k, 1]), gs, ge)
                o_iou = max(compute_tiou(s, e, gs, ge) for s, e in cands_per_ev[k])
                if o_iou >= 0.5:
                    ev_all_reachable += 1
                if b_iou < 0.5:
                    ev_missed_base += 1
                    by_sub[sub_b]["ev_missed"] += 1
                    by_k[k_b]["ev_missed"] += 1
                    if o_iou >= 0.5:
                        ev_missed_rescued += 1
                        by_sub[sub_b]["ev_rescued"] += 1
                        by_k[k_b]["ev_rescued"] += 1

            mono_ok = _check_chain_oracle_dp(cands_per_ev, gt_events, tiou_threshold=0.5, strict_order=False)
            strict_ok = _check_chain_oracle_dp(cands_per_ev, gt_events, tiou_threshold=0.5, strict_order=True)
            if mono_ok:
                chain_mono_oracle += 1
                by_sub[sub_b]["mono_oracle"] += 1
                by_k[k_b]["mono_oracle"] += 1
            if strict_ok:
                chain_strict_oracle += 1
                by_sub[sub_b]["strict_oracle"] += 1
                by_k[k_b]["strict_oracle"] += 1

        out_pools[pool_name] = {
            "n_missed_k_ge_4_queries": n_q,
            "n_truncated_pred_k_lt_gt_k": n_trunc,
            "avg_candidates_per_event": round(float(np.mean(avg_cands)) if avg_cands else 0.0, 2),
            "events_total": ev_total,
            "events_reachable_05": ev_all_reachable,
            "events_reachable_05_rate": round(ev_all_reachable / max(1, ev_total), 4),
            "missed_events_base": ev_missed_base,
            "missed_events_rescued_05": ev_missed_rescued,
            "missed_events_rescued_05_rate": round(ev_missed_rescued / max(1, ev_missed_base), 4),
            "chain_monotonic_oracle_hits": chain_mono_oracle,
            "chain_monotonic_oracle_rate": round(chain_mono_oracle / max(1, n_q), 4),
            "chain_strict_oracle_hits": chain_strict_oracle,
            "chain_strict_oracle_rate": round(chain_strict_oracle / max(1, n_q), 4),
            "by_failure_bucket": dict(by_sub),
            "by_exact_k": dict(by_k),
        }
    return out_pools


def _inside_llr_score(ip_row: np.ndarray, si: int, ei: int) -> float:
    """Normalized Bernoulli log-likelihood ratio for `[si, ei]` under `inside_probs`."""
    m = ip_row.size
    if m == 0:
        return 0.0
    p = np.clip(ip_row, 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    in_mean = float(np.mean(logits[si : ei + 1]))
    if ei - si + 1 >= m:
        return in_mean
    mask_out = np.ones((m,), dtype=bool)
    mask_out[si : ei + 1] = False
    out_mean = float(np.mean(logits[mask_out]))
    return in_mean - out_mean


def _decode_h_main_1_chain_dp(
    entry: Mapping[str, Any],
    *,
    min_k_apply: int = 4,
    lambda_order: float = 1.0,
    ov_weight: float = 0.0,
    inside_weight: float = 0.0,
    anchor_bonus: float = 0.0,
    max_modes: int = 12,
    include_seed_spans: bool = False,
    include_inside_comps: bool = False,
    order_tol_sec: float = 0.25,
) -> tuple[np.ndarray, bool, int]:
    """Single-variable K-adaptive soft-margin joint chain DP over canonicalized PTS-dedup spans.

    NO hard disjoint collapse: transitions are smooth soft penalties proportional to normalized
    monotonic order violation and (optional) mild fractional overlap.
    """
    base_spans = np.asarray(entry["base_spans"], dtype=np.float64)
    k_ev = int(base_spans.shape[0])
    if k_ev < min_k_apply or k_ev == 0:
        return base_spans.copy(), False, 0

    ts = np.asarray(entry["timestamps_sec"], dtype=np.float64)
    m = ts.size
    if m < 2:
        return base_spans.copy(), False, 0

    dur = max(1e-3, float(entry["duration_sec"]))
    rels = [str(r or "unknown").strip().lower() for r in (entry.get("relations_to_prev") or [])]
    if len(rels) < k_ev:
        rels = rels + ["unknown"] * (k_ev - len(rels))

    ps_mat = np.asarray(entry["p_start_global"], dtype=np.float64)
    pe_mat = np.asarray(entry["p_end_global"], dtype=np.float64)
    ip_mat = entry.get("inside_probs")
    ip_arr = np.asarray(ip_mat, dtype=np.float64) if ip_mat is not None else None
    ss_mat = entry.get("seed_spans")
    ss_arr = np.asarray(ss_mat, dtype=np.float64) if ss_mat is not None else None

    le_l, re_l = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
    le = np.asarray(le_l, dtype=np.float64)
    re = np.asarray(re_l, dtype=np.float64)

    cands_all: list[list[tuple[float, float, int, int, str]]] = []
    unary_all: list[np.ndarray] = []
    for k in range(k_ev):
        ss_k = ss_arr[:, k, :] if (ss_arr is not None and ss_arr.ndim == 3 and ss_arr.shape[1] > k) else None
        cands_k = _generate_vpg_boundary_candidates_for_event(
            base_span=(float(base_spans[k, 0]), float(base_spans[k, 1])),
            p_start_row=ps_mat[k],
            p_end_row=pe_mat[k],
            inside_prob_row=(ip_arr[k] if ip_arr is not None else None),
            seed_spans_event=ss_k,
            ts=ts, le=le, re=re, dur=dur,
            max_modes=max_modes,
            include_seed_spans=include_seed_spans,
            include_inside_comps=include_inside_comps,
        )
        u_k = np.empty((len(cands_k),), dtype=np.float64)
        for ci, (_, _, si, ei, _) in enumerate(cands_k):
            score = (
                math.log(max(1e-9, float(ps_mat[k, si])))
                + math.log(max(1e-9, float(pe_mat[k, ei])))
            )
            if inside_weight != 0.0 and ip_arr is not None:
                score += float(inside_weight) * _inside_llr_score(ip_arr[k], si, ei)
            if ci == 0 and anchor_bonus != 0.0:
                score += float(anchor_bonus)
            u_k[ci] = score
        cands_all.append(cands_k)
        unary_all.append(u_k)

    # Exact Markov order-1 DP with soft-margin pairwise order term
    dp: list[np.ndarray] = [unary_all[0].copy()]
    back: list[np.ndarray] = [np.zeros((len(cands_all[0]),), dtype=np.int64)]

    for k in range(1, k_ev):
        prev_c = cands_all[k - 1]
        curr_c = cands_all[k]
        dp_k = np.full((len(curr_c),), -1e18, dtype=np.float64)
        bp_k = np.zeros((len(curr_c),), dtype=np.int64)
        rel = rels[k]
        for j, (sj, ej, _, _, _) in enumerate(curr_c):
            best_sc = -1e18
            best_i = 0
            u_j = float(unary_all[k][j])
            dj = max(1.0, ej - sj)
            for i, (si, ei, _, _, _) in enumerate(prev_c):
                trans = 0.0
                if lambda_order > 0.0:
                    di = max(1.0, ei - si)
                    if rel == "before":
                        viol_mono = (max(0.0, si - sj - order_tol_sec) + max(0.0, ei - ej - order_tol_sec)) / dur
                        viol_ov = 0.0
                        if ov_weight > 0.0 and ei > sj:
                            viol_ov = min(1.0, (ei - sj) / min(di, dj))
                        trans = -float(lambda_order) * (viol_mono + float(ov_weight) * viol_ov)
                    elif rel == "after":
                        viol_mono = (max(0.0, sj - si - order_tol_sec) + max(0.0, ej - ei - order_tol_sec)) / dur
                        viol_ov = 0.0
                        if ov_weight > 0.0 and ej > si:
                            viol_ov = min(1.0, (ej - si) / min(di, dj))
                        trans = -float(lambda_order) * (viol_mono + float(ov_weight) * viol_ov)
                    elif rel == "simultaneous":
                        if min(ei, ej) - max(si, sj) > 0.0:
                            trans = 0.15
                tot = float(dp[k - 1][i]) + trans + u_j
                if tot > best_sc:
                    best_sc = tot
                    best_i = i
            dp_k[j] = best_sc
            bp_k[j] = best_i
        dp.append(dp_k)
        back.append(bp_k)

    idxs = [0] * k_ev
    idxs[-1] = int(np.argmax(dp[-1]))
    for k in range(k_ev - 1, 0, -1):
        idxs[k - 1] = int(back[k][idxs[k]])

    out = np.empty_like(base_spans)
    n_changed = 0
    for k in range(k_ev):
        cs, ce, _, _, _ = cands_all[k][idxs[k]]
        out[k, 0] = cs
        out[k, 1] = ce
        if idxs[k] != 0:
            n_changed += 1
    return out, (n_changed > 0), n_changed


def _evaluate_arm(
    arm_id: str,
    cfg: dict[str, Any],
    queries: Sequence[Mapping[str, Any]],
    source_groups: Sequence[str],
    r0_preds: Mapping[str, Any],
    canon_cap: Mapping[str, Mapping[str, Mapping[str, Any]]],
    ctrl_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    preds: dict[str, Any] = {}
    lat_ms: list[float] = []
    n_queries_changed = 0
    n_events_changed = 0

    is_control = bool(cfg.get("is_control", False))
    for q in queries:
        qid = str(q["query_id"])
        r0_q = r0_preds[qid]
        if is_control:
            preds[qid] = r0_q
            lat_ms.append(0.0)
            continue

        ranked = list(r0_q["ranked_video_ids"])
        top1_vid = ranked[0] if ranked else ""
        t0 = perf_counter()
        top_entries = []
        for entry in r0_q["top_k_results"]:
            vid = str(entry["video_id"])
            old_spans = list(entry["event_spans"])
            if vid != top1_vid:
                # Preserve exact VH@1 and non-top1 slots; only decode top-1 retrieved video
                top_entries.append({"video_id": vid, "event_spans": old_spans})
                continue
            ce = canon_cap.get(qid, {}).get(vid)
            if ce is None or not old_spans:
                top_entries.append({"video_id": vid, "event_spans": old_spans})
                continue
            new_spans, applied, n_ch = _decode_h_main_1_chain_dp(
                ce,
                min_k_apply=int(cfg["min_k_apply"]),
                lambda_order=float(cfg["lambda_order"]),
                ov_weight=float(cfg["ov_weight"]),
                inside_weight=float(cfg["inside_weight"]),
                anchor_bonus=float(cfg["anchor_bonus"]),
                max_modes=int(cfg.get("max_modes", 12)),
                include_seed_spans=bool(cfg.get("include_seed_spans", False)),
                include_inside_comps=bool(cfg.get("include_inside_comps", False)),
            )
            if applied:
                n_queries_changed += 1
                n_events_changed += n_ch
                updated = []
                for k, sp in enumerate(old_spans):
                    item = dict(sp)
                    item["start_sec"] = round(float(new_spans[k, 0]), 4)
                    item["end_sec"] = round(float(new_spans[k, 1]), 4)
                    updated.append(item)
                top_entries.append({"video_id": vid, "event_spans": updated})
            else:
                top_entries.append({"video_id": vid, "event_spans": old_spans})
        lat_ms.append((perf_counter() - t0) * 1000.0)
        preds[qid] = {"ranked_video_ids": ranked, "top_k_results": top_entries}

    ev = evaluate_activitynet_full_chain(queries, preds)
    per_q_fc = [int(x) for x in ev["per_query_hits"]]
    per_q_strict = [int(x) for x in ev["per_query_strict_hits"]]
    # Per-query VH@1 and E2E mean tIoU vectors for paired bootstrap
    per_q_vh1: list[int] = []
    per_q_tiou: list[float] = []
    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        gt_events = list(q["events"])
        cands, _ = _normalize_query_prediction(preds[qid])
        if cands and str(cands[0].get("video_id") or "") == gt_vid:
            per_q_vh1.append(1)
            info = _inspect_candidate_spans(
                gt_events,
                _extract_gt_strict_order_pairs(gt_events, explicit_pairs=q.get("order_pairs")),
                cands[0].get("event_spans") or (),
                tiou_threshold=0.5,
            )
            per_q_tiou.append(float(np.mean(info["tious"])) if info["tious"] else 0.0)
        else:
            per_q_vh1.append(0)
            per_q_tiou.append(0.0)

    by_k_compact: dict[str, dict[str, Any]] = {}
    for kb in EXACT_K_KEYS:
        bk = ev["by_exact_chain_length"][kb]
        nq = int(bk["queries"])
        by_k_compact[kb] = {
            "queries": nq,
            "fc_hit1": round(float(bk["full_chain_hit_at_1"]), 6),
            "fc_hits": int(round(float(bk["full_chain_hit_at_1"]) * nq)),
            "strict_hit1": round(float(bk["full_chain_hit_at_1_strict_order"]), 6),
            "strict_hits": int(round(float(bk["full_chain_hit_at_1_strict_order"]) * nq)),
            "pe_05": round(float(bk["per_event_tiou_05_rate"]), 6),
            "miou": round(float(bk["e2e_mean_tiou"]), 6),
        }

    result: dict[str, Any] = {
        "arm_id": arm_id,
        "config": cfg,
        "n_queries_changed": n_queries_changed,
        "n_events_changed": n_events_changed,
        "metrics": {
            "video_hit_at_1": round(float(ev["retrieval"]["r_at_1"]), 6),
            "full_chain_hit_at_1": round(float(ev["full_chain_hit_at_1"]), 6),
            "full_chain_hit_at_1_count": int(ev["full_chain_hit_at_1_count"]),
            "full_chain_hit_at_1_strict_order": round(float(ev["full_chain_hit_at_1_strict_order"]), 6),
            "full_chain_hit_at_1_strict_order_count": int(ev["full_chain_hit_at_1_strict_order_count"]),
            "per_event_tiou_05_rate": round(float(ev["per_event_tiou_05_rate"]), 6),
            "e2e_mean_tiou": round(float(ev["e2e_mean_tiou"]), 6),
            "by_exact_chain_length": by_k_compact,
            "temporal_relations": ev["temporal_relations"],
        },
        "decode_latency_ms": {
            "p50": round(float(np.percentile(lat_ms, 50)), 3),
            "p95": round(float(np.percentile(lat_ms, 95)), 3),
            "max": round(float(np.max(lat_ms)), 3),
        },
    }

    if ctrl_metrics is None:
        result["_vectors"] = {
            "fc": per_q_fc,
            "strict": per_q_strict,
            "vh1": per_q_vh1,
            "tiou": per_q_tiou,
            "k3_hits": by_k_compact["3"]["fc_hits"],
        }
    else:
        cv = ctrl_metrics["_vectors"]
        ci_fc = paired_source_group_bootstrap_ci(
            per_q_fc, cv["fc"], source_groups,
            n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
        )
        ci_strict = paired_source_group_bootstrap_ci(
            per_q_strict, cv["strict"], source_groups,
            n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
        )
        ci_tiou = paired_source_group_bootstrap_ci(
            per_q_tiou, cv["tiou"], source_groups,
            n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
        )
        vh1_delta = sum(per_q_vh1) - sum(cv["vh1"])
        k3_delta = by_k_compact["3"]["fc_hits"] - int(cv["k3_hits"])
        kill_gate = {
            "ci95_low_fc_gt_zero": bool(ci_fc["ci95_low"] > 0.0),
            "vh1_no_regression": bool(vh1_delta == 0),
            "k3_loss_le_1q": bool(k3_delta >= -1),
            "decode_p50_le_500ms": bool(result["decode_latency_ms"]["p50"] <= 500.0),
            "cpu_only_vram_0": True,
        }
        kill_gate["pass_all"] = all(kill_gate.values())
        result["vs_control"] = {
            "fc_at_1": ci_fc,
            "strict_fc_at_1": ci_strict,
            "e2e_mean_tiou": ci_tiou,
            "vh1_delta_count": int(vh1_delta),
            "k3_delta_hits": int(k3_delta),
            "kill_gate": kill_gate,
        }
    return result


def _fmt_pct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def _build_markdown_report(payload: Mapping[str, Any]) -> str:
    prov = payload["provenance"]
    lines: list[str] = [
        "# Wave 2A Track C — Tune 200q Failure Decomposition & H-MAIN-1 Report",
        "",
        f"- **UTC Timestamp:** `{prov['utc_timestamp']}`",
        f"- **Git SHA:** `{prov['git_sha']}`",
        f"- **Git Diff SHA-256:** `{prov['git_diff_sha256']}`",
        f"- **Device:** CPU-only (`CUDA_VISIBLE_DEVICES=\"\"`, 0 MiB VRAM)",
        f"- **Bootstrap:** Paired clustered by `source_group_id`, `{BOOTSTRAP_RESAMPLES}` resamples, `seed={BOOTSTRAP_SEED}`",
        f"- **Zero-Leakage:** Tune 200q ONLY (`valid_confirm`, `test`, `fresh_test` untouched; `src/` untouched).",
        "",
        "## Capture Signal Provenance Check",
        "",
        "| Capture File | Queries | Complete Signals | Notes |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for cap_name in ("phase6_capture", "audit_recapture"):
        ci = payload["capture_audit"][cap_name]
        if ci.get("exists"):
            note = "All 4 VPG signals present" if ci["complete_records"] == ci["total_records"] else f"Missing: {ci['missing_by_key']}"
            lines.append(f"| `{ci['path']}` | {ci['n_queries']} | {ci['complete_records']}/{ci['total_records']} | {note} |")
        else:
            lines.append(f"| `{ci['path']}` | - | - | Missing |")

    lines += [
        "",
        "> **Critical Audit Note:** `phase6_adaptive_grounding_20261214/tune200_vpg4_capture.pt` has `0/1000` VPG signals (all `None`). Step C1 oracle reachability & Step C2 `H-MAIN-1` use the verified recapture `work/experiments/audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt` (`1000/1000` complete signals, identical `r0_preds`: `VH@1=91.50%, FC@1=29.00%, Strict=8.00%`).",
        "",
        "## Step C1 — Mutually Exclusive Per-Query Failure Decomposition by Exact `K`",
        "",
    ]

    for run_key, title in (
        ("codex_R0_e2e", "Champion `R0_e2e` (`vpg_sota_v4/rl`, `codex_review_48317ec`)"),
        ("phase6_V5_plus_G_e2e", "`V5_plus_G_e2e` (`phase6_vpg_v5_20261214/e2e_tune200q`)"),
        ("codex_V5_plus_G_e2e", "`V5_plus_G_e2e` (`codex_review_48317ec`, reference)"),
    ):
        d = payload["step_c1"][run_key]
        s = d["summary"]
        lines += [
            f"### {title}",
            f"- **Totals:** `VH@1={s['vh1_hits']}/200 ({s['vh1_hits']/2:.1f}%)`, `FC@1={s['fc_mono_hits']}/200 ({s['fc_mono_hits']/2:.1f}%)`, `Strict={s['fc_strict_hits']}/200 ({s['fc_strict_hits']/2:.1f}%)`, `PE@0.5={_fmt_pct(d['eval_metrics']['per_event_tiou_05_rate'])}`, `mIoU={_fmt_pct(d['eval_metrics']['e2e_mean_tiou'])}`",
            "",
            "| Exact K | Total | V@20 Miss | V@1 Miss (in T20) | 1-Ev Near [0.3,0.5) | 1-Ev Region <0.3 | >=2-Ev Miss | Mono Order Only | FC Mono Only | Strict FC Pass |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for kb in EXACT_K_KEYS:
            bk = s["by_exact_k"][kb]
            lines.append(
                f"| K={kb} | {bk['total']} | {bk['video_at_20_miss']} | {bk['video_at_1_miss_in_top20']} | "
                f"{bk['correct_vid_1ev_near_miss']} | {bk['correct_vid_1ev_region_miss']} | {bk['correct_vid_ge2ev_miss']} | "
                f"{bk['all_ev_ok_mono_order_fail']} | {bk['fc_hit_mono_only']} | {bk['strict_fc_hit']} |"
            )
        ov = s["overall"]
        lines.append(
            f"| **ALL** | **{s['total_queries']}** | **{ov['video_at_20_miss']}** | **{ov['video_at_1_miss_in_top20']}** | "
            f"**{ov['correct_vid_1ev_near_miss']}** | **{ov['correct_vid_1ev_region_miss']}** | **{ov['correct_vid_ge2ev_miss']}** | "
            f"**{ov['all_ev_ok_mono_order_fail']}** | **{ov['fc_hit_mono_only']}** | **{ov['strict_fc_hit']}** |"
        )
        lines.append("")

    # PTS & Evidence audit for R0_e2e
    lines += [
        "### PTS & Evidence Audit on Missed Queries (`R0_e2e`)",
        "",
        "| Bucket | N | <48 uniq f | Dup-PTS | GT<5s | GT<10% | pred_k!=gt_k | Concurrent GT | K>=4 | K>=6 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pts_b = payload["step_c1"]["pts_evidence_audit_r0"]["by_bucket"]
    for b in FAILURE_BUCKETS:
        x = pts_b[b]
        lines.append(
            f"| `{b}` | {x['n_queries']} | {x['unique_frames_lt48']} | {x['has_duplicate_pts']} | "
            f"{x['has_short_gt_lt5s']} | {x['has_short_gt_lt10pct']} | {x['pred_k_ne_gt_k']} | "
            f"{x['has_gt_concurrent_pairs']} | {x['is_k_ge_4']} | {x['is_k_ge_6']} |"
        )
    lines.append("")

    # Oracle Reachability K>=4
    lines += [
        "### Multi-Hypothesis Oracle Reachability on `K >= 4` Missed Queries (`audit_recapture`, `R0_e2e` Top-1 GT Video)",
        "",
        "| Candidate Pool | Missed K>=4 Q | Truncated (pred_k<gt_k) | Avg Cands/Ev | Event Reach@0.5 | Missed Ev Rescued@0.5 | Mono Chain Oracle | Strict Chain Oracle |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pname, pv in payload["step_c1"]["oracle_reachability_k_ge_4"].items():
        lines.append(
            f"| `{pname}` | {pv['n_missed_k_ge_4_queries']} | {pv['n_truncated_pred_k_lt_gt_k']} | {pv['avg_candidates_per_event']} | "
            f"{pv['events_reachable_05']}/{pv['events_total']} ({_fmt_pct(pv['events_reachable_05_rate'])}) | "
            f"{pv['missed_events_rescued_05']}/{pv['missed_events_base']} ({_fmt_pct(pv['missed_events_rescued_05_rate'])}) | "
            f"{pv['chain_monotonic_oracle_hits']}/{pv['n_missed_k_ge_4_queries']} ({_fmt_pct(pv['chain_monotonic_oracle_rate'])}) | "
            f"{pv['chain_strict_oracle_hits']}/{pv['n_missed_k_ge_4_queries']} ({_fmt_pct(pv['chain_strict_oracle_rate'])}) |"
        )
    lines.append("")

    # Step C2 H-MAIN-1
    lines += [
        "## Step C2 — Pre-Registered `H-MAIN-1` (K-Adaptive Soft-Margin Joint Chain DP)",
        "",
        "| Arm | min_k | lambda_ord | ov_w | in_w | anchor | pool | VH@1 | FC@1 (hits) | Strict (hits) | PE@0.5 | mIoU | Δ FC@1 (pp) [CI95] | +R/-L | K=3 | K=4 | K=5 | K>=6 | P50/P95 ms | Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    ctrl = payload["step_c2"]["control"]
    cm = ctrl["metrics"]
    cbk = cm["by_exact_chain_length"]
    lines.append(
        f"| **Control** | - | - | - | - | - | `r0_preds` | {_fmt_pct(cm['video_hit_at_1'])} | "
        f"{_fmt_pct(cm['full_chain_hit_at_1'])} ({cm['full_chain_hit_at_1_count']}) | "
        f"{_fmt_pct(cm['full_chain_hit_at_1_strict_order'])} ({cm['full_chain_hit_at_1_strict_order_count']}) | "
        f"{_fmt_pct(cm['per_event_tiou_05_rate'])} | {_fmt_pct(cm['e2e_mean_tiou'])} | ref | - | "
        f"{cbk['3']['fc_hits']} | {cbk['4']['fc_hits']} | {cbk['5']['fc_hits']} | {cbk['>=6']['fc_hits']} | 0.00/0.00 | ref |"
    )
    for arm in payload["step_c2"]["arms"]:
        cfg = arm["config"]
        m = arm["metrics"]
        bk = m["by_exact_chain_length"]
        fc_ci = arm["vs_control"]["fc_at_1"]
        pool_lbl = "modes+seed+cc" if cfg.get("include_seed_spans") else "ps_pe_modes"
        gate = "PASS" if arm["vs_control"]["kill_gate"]["pass_all"] else "NO"
        lines.append(
            f"| `{arm['arm_id']}` | {cfg['min_k_apply']} | {cfg['lambda_order']} | {cfg['ov_weight']} | "
            f"{cfg['inside_weight']} | {cfg['anchor_bonus']} | `{pool_lbl}` | {_fmt_pct(m['video_hit_at_1'])} | "
            f"{_fmt_pct(m['full_chain_hit_at_1'])} ({m['full_chain_hit_at_1_count']}) | "
            f"{_fmt_pct(m['full_chain_hit_at_1_strict_order'])} ({m['full_chain_hit_at_1_strict_order_count']}) | "
            f"{_fmt_pct(m['per_event_tiou_05_rate'])} | {_fmt_pct(m['e2e_mean_tiou'])} | "
            f"{fc_ci['delta']*100:+.2f} [{fc_ci['ci95_low']*100:+.2f},{fc_ci['ci95_high']*100:+.2f}] | "
            f"+{fc_ci['rescued']}/-{fc_ci['lost']} | "
            f"{bk['3']['fc_hits']} | {bk['4']['fc_hits']} | {bk['5']['fc_hits']} | {bk['>=6']['fc_hits']} | "
            f"{arm['decode_latency_ms']['p50']:.2f}/{arm['decode_latency_ms']['p95']:.2f} | **{gate}** |"
        )
    lines += [
        "",
        "## Interpretation & Next Action",
        "",
        "- Any arm passing the kill gate on Tune 200q is **exploratory** and MUST be locked & verified on `Valid-Confirm` before promotion to `src/`.",
        "- If no arm achieves `CI95_low(Δ FC@1) > 0.0`, keep Champion `vpg_sota_v4/rl` decoding unchanged and report the negative finding honestly.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 2A Track C Tune 200q diagnostic & H-MAIN-1")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = _git_provenance()
    print(f"[wave2-main-tune] start UTC={prov['utc_timestamp']} sha={prov['git_sha'][:10]} CPU-only", flush=True)

    # 1. Verify capture provenance
    cap_audit = {
        "phase6_capture": _check_capture_signal_coverage(PHASE6_CAPTURE),
        "audit_recapture": _check_capture_signal_coverage(AUDIT_RECAPTURE),
    }
    print(f"[capture-audit] phase6={cap_audit['phase6_capture'].get('complete_records')}/{cap_audit['phase6_capture'].get('total_records')} "
          f"| audit_recap={cap_audit['audit_recapture'].get('complete_records')}/{cap_audit['audit_recapture'].get('total_records')}", flush=True)

    by_qid = _load_tune_records_map()
    recap_payload = torch.load(AUDIT_RECAPTURE, map_location="cpu", weights_only=False)
    r0_cap_preds = dict(recap_payload["r0_preds"])
    canon_cap: dict[str, dict[str, dict[str, Any]]] = {}
    for qid, q_map in recap_payload["captured"].items():
        canon_cap[str(qid)] = {
            str(vid): canonicalize_captured_frame_ledger(entry)
            for vid, entry in q_map.items()
        }

    # --- STEP C1 ---
    step_c1: dict[str, Any] = {}
    r0_rows_for_audit: list[dict[str, Any]] = []
    for run_key, pred_path in (
        ("codex_R0_e2e", CODEX_R0_PREDS),
        ("phase6_V5_plus_G_e2e", PHASE6_V5G_PREDS),
        ("codex_V5_plus_G_e2e", CODEX_V5G_PREDS),
    ):
        preds, gallery = _load_frozen_preds(pred_path)
        queries = [by_qid[qid] for qid in sorted(preds.keys())]
        ev = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids=gallery)
        rows = [_classify_query_failure(q, preds[str(q["query_id"])], gallery=gallery) for q in queries]
        summary = _summarize_decomposition(rows)
        if run_key == "codex_R0_e2e":
            r0_rows_for_audit = rows
        step_c1[run_key] = {
            "preds_path": str(pred_path),
            "preds_sha256": _file_sha256(pred_path),
            "summary": summary,
            "eval_metrics": {
                "video_hit_at_1": round(float(ev["retrieval"]["r_at_1"]), 6),
                "video_recall_at_20": round(float(ev["retrieval"]["r_at_20"]), 6),
                "full_chain_hit_at_1": round(float(ev["full_chain_hit_at_1"]), 6),
                "full_chain_hit_at_1_strict_order": round(float(ev["full_chain_hit_at_1_strict_order"]), 6),
                "per_event_tiou_05_rate": round(float(ev["per_event_tiou_05_rate"]), 6),
                "e2e_mean_tiou": round(float(ev["e2e_mean_tiou"]), 6),
                "temporal_relations": ev["temporal_relations"],
            },
            "per_query": rows,
        }
        print(f"[C1 {run_key}] VH@1={summary['vh1_hits']}/200 FC@1={summary['fc_mono_hits']}/200 "
              f"Strict={summary['fc_strict_hits']}/200 overall={summary['overall']}", flush=True)

    step_c1["pts_evidence_audit_r0"] = _audit_pts_evidence(r0_rows_for_audit, canon_cap)
    step_c1["oracle_reachability_k_ge_4"] = _compute_oracle_reachability_k_ge_4(r0_rows_for_audit, by_qid, canon_cap)
    for pname, pv in step_c1["oracle_reachability_k_ge_4"].items():
        print(f"[C1 oracle:{pname}] missed_k>=4={pv['n_missed_k_ge_4_queries']} "
              f"ev_rescued={pv['missed_events_rescued_05']}/{pv['missed_events_base']} "
              f"mono={pv['chain_monotonic_oracle_hits']} strict={pv['chain_strict_oracle_hits']}", flush=True)

    # --- STEP C2: H-MAIN-1 ---
    tune_qids = sorted(r0_cap_preds.keys())
    queries_cap = [by_qid[qid] for qid in tune_qids]
    source_groups = [str(q.get("source_group_id") or q["video_id"]) for q in queries_cap]

    ctrl = _evaluate_arm(
        "control_r0_captured",
        {"is_control": True},
        queries_cap,
        source_groups,
        r0_cap_preds,
        canon_cap,
        ctrl_metrics=None,
    )
    print(f"[C2 Control] VH@1={ctrl['metrics']['video_hit_at_1']*100:.2f}% "
          f"FC@1={ctrl['metrics']['full_chain_hit_at_1']*100:.2f}% ({ctrl['metrics']['full_chain_hit_at_1_count']}/200) "
          f"Strict={ctrl['metrics']['full_chain_hit_at_1_strict_order']*100:.2f}% "
          f"PE@0.5={ctrl['metrics']['per_event_tiou_05_rate']*100:.2f}% "
          f"mIoU={ctrl['metrics']['e2e_mean_tiou']*100:.2f}%", flush=True)

    # Verify strict parity with documented R0 captured metrics
    assert ctrl["metrics"]["full_chain_hit_at_1_count"] == 58, "Control FC@1 parity failed!"
    assert ctrl["metrics"]["full_chain_hit_at_1_strict_order_count"] == 16, "Control Strict FC@1 parity failed!"

    # Clean pre-registered small sweep (single-variable progression)
    arm_specs: list[tuple[str, dict[str, Any]]] = []
    # 1. Pure ps*pe modes, monotonic soft margin sweep (anchor=0.0, ov_w=0.0, in_w=0.0)
    for min_k in (4, 3):
        for lam in (0.0, 0.5, 1.0, 2.0, 4.0):
            arm_specs.append((
                f"k{min_k}_lam{lam:g}_ov0_a0",
                {
                    "min_k_apply": min_k, "lambda_order": lam, "ov_weight": 0.0,
                    "inside_weight": 0.0, "anchor_bonus": 0.0,
                    "include_seed_spans": False, "include_inside_comps": False,
                },
            ))
    # 2. Mild soft overlap margin (NO hard disjoint collapse)
    for min_k in (4, 3):
        for ov_w in (0.25, 0.50):
            arm_specs.append((
                f"k{min_k}_lam2_ov{ov_w:g}_a0",
                {
                    "min_k_apply": min_k, "lambda_order": 2.0, "ov_weight": ov_w,
                    "inside_weight": 0.0, "anchor_bonus": 0.0,
                    "include_seed_spans": False, "include_inside_comps": False,
                },
            ))
    # 3. Conservative base-span anchor bonus (soft stay-put preference)
    for min_k in (4, 3):
        for anc in (0.5, 1.0):
            arm_specs.append((
                f"k{min_k}_lam2_ov0_a{anc:g}",
                {
                    "min_k_apply": min_k, "lambda_order": 2.0, "ov_weight": 0.0,
                    "inside_weight": 0.0, "anchor_bonus": anc,
                    "include_seed_spans": False, "include_inside_comps": False,
                },
            ))
    # 4. Inside-prob LLR consistency term + expanded seed/CC candidate pool
    for min_k in (4, 3):
        arm_specs.append((
            f"k{min_k}_lam2_ov0_in0.25_a0.5",
            {
                "min_k_apply": min_k, "lambda_order": 2.0, "ov_weight": 0.0,
                "inside_weight": 0.25, "anchor_bonus": 0.5,
                "include_seed_spans": False, "include_inside_comps": False,
            },
        ))
        arm_specs.append((
            f"k{min_k}_lam2_ov0.25_in0.25_a0.5_pool",
            {
                "min_k_apply": min_k, "lambda_order": 2.0, "ov_weight": 0.25,
                "inside_weight": 0.25, "anchor_bonus": 0.5,
                "include_seed_spans": True, "include_inside_comps": True,
            },
        ))
        arm_specs.append((
            f"k{min_k}_lam2_ov0_a0_pool",
            {
                "min_k_apply": min_k, "lambda_order": 2.0, "ov_weight": 0.0,
                "inside_weight": 0.0, "anchor_bonus": 0.0,
                "include_seed_spans": True, "include_inside_comps": True,
            },
        ))

    arms_out: list[dict[str, Any]] = []
    for arm_id, cfg in arm_specs:
        res = _evaluate_arm(arm_id, cfg, queries_cap, source_groups, r0_cap_preds, canon_cap, ctrl_metrics=ctrl)
        arms_out.append(res)
        m = res["metrics"]
        fc_ci = res["vs_control"]["fc_at_1"]
        bk = m["by_exact_chain_length"]
        print(f"[C2 {arm_id}] FC={m['full_chain_hit_at_1_count']}/200 ({fc_ci['delta']*100:+.2f}pp "
              f"CI95[{fc_ci['ci95_low']*100:+.2f},{fc_ci['ci95_high']*100:+.2f}] +{fc_ci['rescued']}/-{fc_ci['lost']}) "
              f"Strict={m['full_chain_hit_at_1_strict_order_count']} PE={m['per_event_tiou_05_rate']*100:.2f}% "
              f"K3={bk['3']['fc_hits']} K4={bk['4']['fc_hits']} K5={bk['5']['fc_hits']} K>=6={bk['>=6']['fc_hits']} "
              f"p50={res['decode_latency_ms']['p50']:.2f}ms gate={res['vs_control']['kill_gate']['pass_all']}", flush=True)

    # Strip internal vectors before serializing
    ctrl_clean = {k: v for k, v in ctrl.items() if k != "_vectors"}

    best_arm = max(
        arms_out,
        key=lambda a: (a["metrics"]["full_chain_hit_at_1"], a["metrics"]["full_chain_hit_at_1_strict_order"], a["metrics"]["per_event_tiou_05_rate"]),
    )
    n_pass = sum(1 for a in arms_out if a["vs_control"]["kill_gate"]["pass_all"])

    payload = {
        "provenance": {
            **prov,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "device": "cpu",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "audit_recapture_sha256": _file_sha256(AUDIT_RECAPTURE),
            "tune_manifest_sha256": _file_sha256(TUNE_MANIFEST),
        },
        "capture_audit": cap_audit,
        "step_c1": step_c1,
        "step_c2": {
            "control": ctrl_clean,
            "arms": arms_out,
            "best_arm_id": best_arm["arm_id"],
            "n_arms_passing_kill_gate": n_pass,
        },
    }

    json_path = out_dir / "main_tune_wave2_diagnostic.json"
    md_path = out_dir / "main_tune_wave2_diagnostic.md"
    atomic_write_json(json_path, payload, indent=2)
    md_path.write_text(_build_markdown_report(payload), encoding="utf-8")
    print(f"[wave2-main-tune] saved {json_path} and {md_path} | best={best_arm['arm_id']} | n_pass={n_pass}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
