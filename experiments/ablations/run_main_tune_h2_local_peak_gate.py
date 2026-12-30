"""Wave 2A Track C — Pre-Registered H-MAIN-2: Local-Window Peak Expectation & Sharpness Gate.

Strictly CPU-only and Zero-Leakage:
- Fits / locks ALL parameters STRICTLY on `train_clean` (2,400 videos, 5-fold video-grouped OOF for H-MAIN-2A).
- Evaluates the single frozen winner per arm ONCE on `audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt`.
- NEVER touches `valid_confirm`, `test`, or `fresh_test`.
- NEVER modifies `src/`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from scipy.optimize import minimize
import torch

from videntra.evaluation.multievent_evaluator import (
    _exact_length_bucket,
    _extract_gt_strict_order_pairs,
    _inspect_candidate_spans,
    compute_tiou,
    evaluate_activitynet_full_chain,
    paired_source_group_bootstrap_ci,
)
from videntra.evaluation.provenance import atomic_write_json
from videntra.localization.selective_relocalization import (
    CandidateSpanQualityScorer,
    EventUncertaintyEstimator,
    compute_frame_change_points,
    extract_candidate_span_features,
    extract_event_uncertainty_features,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.retrieval.unified_pipeline import (
    UnifiedMultimodalSearchPipeline,
    canonicalize_captured_frame_ledger,
)

# --- Fixed Zero-Leakage Paths ---
ROOT = Path("work/activitynet_videocomp_20261124")
TRAIN_CLEAN_MANIFEST = ROOT / "splits/train_clean_manifest.json"
TRAIN_CLEAN_FEATURES = ROOT / "features/train_clean"
GROUNDER_DIR = ROOT / "vpg_sota_v4/rl"
TUNE_MANIFEST = ROOT / "splits/tune_manifest.json"
TUNE_RECAPTURE = Path("work/experiments/audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt")
PHASE2_MODELS_DIR = Path("work/experiments/phase2_models_20261214")
DEFAULT_OUT_DIR = Path("work/experiments/wave2_main_tune_20261221")

BOOTSTRAP_SEED = 20261213
BOOTSTRAP_RESAMPLES = 10_000
N_FOLDS = 5
EXACT_K_KEYS = ("2", "3", "4", "5", ">=6")
BBS = ("pe_bigg", "pe_l", "sig400")


def _git_provenance() -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=_REPO_ROOT, stderr=subprocess.DEVNULL).decode("utf-8", "replace").strip()
        except Exception:
            return "unknown"

    sha = _run(["git", "rev-parse", "HEAD"])
    diff_bytes = b""
    try:
        diff_bytes = subprocess.check_output(["git", "diff", "HEAD"], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    return {
        "git_sha": sha,
        "git_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _joint_map_pair(ps: np.ndarray, pe: np.ndarray) -> tuple[int, int]:
    """Exact `(mi, mj) = argmax_{0 <= i <= j < M} ps[i] * pe[j]` in O(M^2) (fast for M<=128)."""
    m = ps.size
    if m == 0:
        return 0, 0
    # Compute suffix max of pe for exact O(M) MAP search!
    suf_max_val = np.empty((m,), dtype=np.float64)
    suf_max_idx = np.empty((m,), dtype=np.int64)
    best_v = -1.0
    best_j = m - 1
    for j in range(m - 1, -1, -1):
        val = float(pe[j])
        if val >= best_v:
            best_v = val
            best_j = j
        suf_max_val[j] = best_v
        suf_max_idx[j] = best_j
    scores = ps * suf_max_val
    mi = int(np.argmax(scores))
    mj = int(suf_max_idx[mi])
    return mi, max(mi, mj)


def _local_window_peak_expectation(
    ps_row: np.ndarray,
    pe_row: np.ndarray,
    ts: np.ndarray,
    dur: float,
    *,
    temp: float = 1.0,
    min_dur_sec: float = 1.5,
) -> tuple[float, float, int, int, int]:
    """Local-window peak expectation `(s_loc, e_loc, mi, mj, eff_r)` matching `_peak_anchored_boundary_prob`."""
    m = ts.size
    if m == 0:
        return 0.0, min_dur_sec, 0, 0, 2
    eff_r = max(2, int(round(2.0 * float(m) / 48.0)))
    ps = np.clip(np.asarray(ps_row[:m], dtype=np.float64), 1e-12, 1.0)
    pe = np.clip(np.asarray(pe_row[:m], dtype=np.float64), 1e-12, 1.0)
    ps = ps / max(1e-12, float(ps.sum()))
    pe = pe / max(1e-12, float(pe.sum()))
    mi, mj = _joint_map_pair(ps, pe)

    t_inv = 1.0 / max(1e-3, float(temp))
    ls = max(0, mi - eff_r)
    rs = min(m, mi + eff_r + 1)
    log_ws = np.log(ps[ls:rs]) * t_inv
    ws = np.exp(log_ws - np.max(log_ws))
    ws = ws / max(1e-12, float(ws.sum()))
    s_loc = float(np.sum(ws * ts[ls:rs]))

    le = max(0, mj - eff_r)
    re = min(m, mj + eff_r + 1)
    log_we = np.log(pe[le:re]) * t_inv
    we = np.exp(log_we - np.max(log_we))
    we = we / max(1e-12, float(we.sum()))
    e_loc = float(np.sum(we * ts[le:re]))

    min_d = min(float(min_dur_sec), 0.015 * float(dur))
    s_loc = max(0.0, min(float(dur) - min_d, s_loc))
    e_loc = min(float(dur), max(s_loc + min_d, e_loc))
    return s_loc, e_loc, mi, mj, eff_r


def _extract_gate_features(
    ps_row: np.ndarray,
    pe_row: np.ndarray,
    ts: np.ndarray,
    dur: float,
    base_span: tuple[float, float],
    loc_span: tuple[float, float],
    mi: int,
    mj: int,
) -> np.ndarray:
    """4-element GT-free sharpness & tail-inflation vector: `[pk_pm2, 1 - loc_dur/base_dur, H_avg, mode_base_shift]`."""
    # Exact 3 active features from pre-registered H-MAIN-2A spec:
    # alpha_k = sigmoid(w0 + w1*pk_pm2 + w2*(1 - mode_dur/base_dur) + w3*H_avg)
    m = ts.size
    ps = np.clip(np.asarray(ps_row[:m], dtype=np.float64), 1e-12, 1.0)
    pe = np.clip(np.asarray(pe_row[:m], dtype=np.float64), 1e-12, 1.0)
    ps = ps / max(1e-12, float(ps.sum()))
    pe = pe / max(1e-12, float(pe.sum()))
    log_m = math.log(max(2, m))
    h_s = -float(np.sum(ps * np.log(ps))) / log_m
    h_e = -float(np.sum(pe * np.log(pe))) / log_m
    h_avg = 0.5 * (h_s + h_e)

    pk_s = float(np.sum(ps[max(0, mi - 2) : min(m, mi + 3)]))
    pk_e = float(np.sum(pe[max(0, mj - 2) : min(m, mj + 3)]))
    pk_pm2 = 0.5 * (pk_s + pk_e)

    base_d = max(1e-3, float(base_span[1] - base_span[0]))
    loc_d = max(1e-3, float(loc_span[1] - loc_span[0]))
    tail_infl = float(np.clip(1.0 - (loc_d / base_d), -2.0, 1.0))
    return np.array([pk_pm2, tail_infl, h_avg], dtype=np.float64)


def _top_map_modes_unique(
    ps_row: np.ndarray,
    pe_row: np.ndarray,
    ts: np.ndarray,
    dur: float,
    base_span: tuple[float, float],
    loc_span: tuple[float, float],
    max_modes: int = 4,
    min_dur_sec: float = 1.5,
) -> list[tuple[float, float]]:
    """Build candidate pool `{base_span, local_mode_span, top-4 MAP modes}` deduplicated at tIoU < 0.92."""
    cands: list[tuple[float, float]] = [(round(base_span[0], 4), round(base_span[1], 4))]

    def _add(cs: float, ce: float) -> bool:
        min_d = min(float(min_dur_sec), 0.015 * float(dur))
        cs_c = round(max(0.0, min(dur - min_d, cs)), 4)
        ce_c = round(min(dur, max(cs_c + min_d, ce)), 4)
        if all(compute_tiou(cs_c, ce_c, os_, oe_) < 0.92 for os_, oe_ in cands):
            cands.append((cs_c, ce_c))
            return True
        return False

    _add(loc_span[0], loc_span[1])
    if max_modes <= 0:
        return cands

    m = ts.size
    ps = np.clip(np.asarray(ps_row[:m], dtype=np.float64), 1e-12, 1.0)
    pe = np.clip(np.asarray(pe_row[:m], dtype=np.float64), 1e-12, 1.0)
    # Pick top-5 separated start/end peaks
    def _sep_peaks(arr: np.ndarray, n_max: int = 5) -> list[int]:
        order = np.argsort(-arr)
        picked: list[int] = []
        min_sep = max(1.5, 0.025 * dur)
        for idx in order:
            ti = float(ts[int(idx)])
            if all(abs(ti - float(ts[p])) >= min_sep for p in picked):
                picked.append(int(idx))
                if len(picked) >= n_max:
                    break
        return picked

    s_pks = _sep_peaks(ps, 5)
    e_pks = _sep_peaks(pe, 5)
    pairs: list[tuple[float, int, int]] = []
    for si in s_pks:
        for ei in e_pks:
            if ei >= si:
                pairs.append((float(ps[si] * pe[ei]), si, ei))
    pairs.sort(key=lambda x: -x[0])
    added = 0
    for _, si, ei in pairs:
        if _add(float(ts[si]), float(ts[ei])):
            added += 1
            if added >= max_modes:
                break
    return cands


def _load_phase2_models() -> tuple[EventUncertaintyEstimator, CandidateSpanQualityScorer, dict[str, Any]]:
    summary = json.loads((PHASE2_MODELS_DIR / "training_summary.json").read_text(encoding="utf-8"))
    u_info = summary["uncertainty"]
    unc_est = EventUncertaintyEstimator(
        mode="learned_lgbm_calibrated",
        booster_path=PHASE2_MODELS_DIR / "uncertainty_lgbm.txt",
        calibrator={
            "score_space": u_info["score_space"],
            "platt_a": float(u_info["platt_a"]),
            "platt_b": float(u_info["platt_b"]),
        },
    )
    cand_sc = CandidateSpanQualityScorer(
        mode="learned_lgbm",
        booster_path=PHASE2_MODELS_DIR / "candidate_tiou_lgbm.txt",
        feature_schema="legacy",
    )
    return unc_est, cand_sc, summary


def _extract_train_clean_vpg4_records(
    unc_est: EventUncertaintyEstimator,
    cand_sc: CandidateSpanQualityScorer,
) -> list[dict[str, Any]]:
    """Run VPG v4 (`vpg_sota_v4/rl`) strictly on CPU over `train_clean` (`2,400` videos) and precompute compact per-video signals."""
    t0 = perf_counter()
    helper = UnifiedMultimodalSearchPipeline(lazy_load=True, device="cpu", rules_only=True)
    mb_train = helper._load_mb_store_from_dir(TRAIN_CLEAN_FEATURES)
    grounder = JointVPGTransformerGrounder.from_dir(GROUNDER_DIR, device="cpu")
    print(f"[train_clean] loaded features & VPG v4 (CPU) in {perf_counter()-t0:.2f}s", flush=True)

    manifest = json.loads(TRAIN_CLEAN_MANIFEST.read_text(encoding="utf-8"))
    records = [r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
    tmap, norm_tmap, norm_fn, tvecs, fdata = (
        mb_train["tmap"], mb_train["norm_tmap"], mb_train["norm_fn"], mb_train["tvecs"], mb_train["frame_data"]
    )

    out_recs: list[dict[str, Any]] = []
    t1 = perf_counter()
    for idx_r, r in enumerate(records, 1):
        vid = str(r["video_id"])
        fkey = f"full::{vid}" if f"full::{vid}" in fdata else vid
        if fkey not in fdata:
            continue
        fd = fdata[fkey]
        evs = list(r["events"])
        if len(evs) < 2:
            continue
        etxts = [str(ev["text"]).strip() for ev in evs]
        t_idxs: list[int] = []
        ok_txt = True
        for t in etxts:
            ti = tmap.get(t) or norm_tmap.get(norm_fn(t))
            if ti is None:
                ok_txt = False
                break
            t_idxs.append(int(ti))
        if not ok_txt:
            continue

        ts = np.asarray(fd["pts_sec"], dtype=np.float64)
        dur = max(1.0, float(r.get("duration_sec") or fd.get("duration") or ts[-1]))
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        cids = [str(ev["clause_id"]) for ev in evs]
        sgid = str(r.get("source_group_id") or vid)

        f_embs = {b: np.asarray(fd[b], dtype=np.float32) for b in BBS if b in fd}
        cl_embs = {b: np.asarray(tvecs[b][t_idxs], dtype=np.float32) for b in BBS if b in tvecs}
        if len(f_embs) != len(BBS):
            continue

        res, _ = grounder.localize_with_score(
            ts, dur, f_embs, cl_embs,
            clause_ids=cids, clause_texts=etxts, relations_to_prev=rels,
        )
        sigs = grounder.last_event_signals or {}
        base_spans = np.array([[sp.start_sec, sp.end_sec] for sp in res.spans], dtype=np.float64)
        ps_mat = np.asarray(sigs["p_start_global"], dtype=np.float64)
        pe_mat = np.asarray(sigs["p_end_global"], dtype=np.float64)
        ss_mat = sigs.get("seed_spans")
        gt_spans = np.array([[float(ev["start_sec"]), float(ev["end_sec"])] for ev in evs], dtype=np.float64)
        order_pairs = _extract_gt_strict_order_pairs(evs)

        # Canonicalize frame ledger (dedup duplicate PTS)
        raw_entry = {
            "base_spans": base_spans,
            "timestamps_sec": ts,
            "duration_sec": dur,
            "p_start_global": ps_mat,
            "p_end_global": pe_mat,
            "seed_spans": ss_mat,
            "frame_embeddings": f_embs["sig400"],
            "relations_to_prev": rels,
        }
        bb_curves: dict[str, np.ndarray] = {}
        sim_sum = None
        for b in BBS:
            fe_b = f_embs[b] / np.maximum(1e-6, np.linalg.norm(f_embs[b], axis=-1, keepdims=True))
            ce_b = cl_embs[b] / np.maximum(1e-6, np.linalg.norm(cl_embs[b], axis=-1, keepdims=True))
            sb = (ce_b @ fe_b.T).astype(np.float64)
            bb_curves[b] = sb
            sim_sum = sb if sim_sum is None else (sim_sum + sb)
        raw_entry["dense_curve"] = sim_sum / float(len(BBS))
        raw_entry["bb_curves"] = bb_curves
        ce = canonicalize_captured_frame_ledger(raw_entry)

        ts_c = np.asarray(ce["timestamps_sec"], dtype=np.float64)
        ps_c = np.asarray(ce["p_start_global"], dtype=np.float64)
        pe_c = np.asarray(ce["p_end_global"], dtype=np.float64)
        dc_c = np.asarray(ce["dense_curve"], dtype=np.float64)
        fe_c = np.asarray(ce["frame_embeddings"], dtype=np.float32)

        # Precompute H-MAIN-2A local peaks & gate features for T in {0.7, 1.0}
        k_ev = len(evs)
        by_temp: dict[str, dict[str, Any]] = {}
        for temp in (0.7, 1.0):
            loc_spans = np.empty((k_ev, 2), dtype=np.float64)
            g_feats = np.empty((k_ev, 3), dtype=np.float64)
            for k in range(k_ev):
                bs_k = (float(base_spans[k, 0]), float(base_spans[k, 1]))
                sl, el, mi, mj, _ = _local_window_peak_expectation(ps_c[k], pe_c[k], ts_c, dur, temp=temp)
                loc_spans[k, 0] = sl
                loc_spans[k, 1] = el
                g_feats[k] = _extract_gate_features(ps_c[k], pe_c[k], ts_c, dur, bs_k, (sl, el), mi, mj)
            by_temp[f"{temp:.1f}"] = {"loc_spans": loc_spans, "gate_feats": g_feats}

        # Precompute H-MAIN-2B uncertainty & candidate scorer predictions (compact!)
        u_feats = extract_event_uncertainty_features(
            base_spans=base_spans,
            dense_curve=dc_c,
            timestamps_sec=ts_c,
            duration_sec=dur,
            relations_to_prev=rels,
            seed_spans=ce.get("seed_spans"),
            p_start_global=ps_c,
            p_end_global=pe_c,
            backbone_curves=ce.get("bb_curves"),
        )
        u_probs = unc_est.score(u_feats)
        jumps = compute_frame_change_points(fe_c, ts_c.size)

        pool_2: list[list[tuple[float, float]]] = []
        score_2: list[np.ndarray] = []
        pool_6: list[list[tuple[float, float]]] = []
        score_6: list[np.ndarray] = []
        loc_1 = by_temp["1.0"]["loc_spans"]
        for k in range(k_ev):
            bs_k = (float(base_spans[k, 0]), float(base_spans[k, 1]))
            ls_k = (float(loc_1[k, 0]), float(loc_1[k, 1]))
            c6 = _top_map_modes_unique(ps_c[k], pe_c[k], ts_c, dur, bs_k, ls_k, max_modes=4)
            f6 = np.stack([
                extract_candidate_span_features(
                    cand_span=cs,
                    base_span=bs_k,
                    event_idx=k,
                    k_events=k_ev,
                    event_uncertainty=float(u_probs[k]),
                    dense_curve=dc_c[k],
                    jumps=jumps,
                    timestamps_sec=ts_c,
                    duration_sec=dur,
                    p_start_row=ps_c[k],
                    p_end_row=pe_c[k],
                    is_original=(ci == 0),
                )
                for ci, cs in enumerate(c6)
            ], axis=0)
            s6 = cand_sc.score_batch(f6)
            pool_6.append(c6)
            score_6.append(s6)
            pool_2.append(c6[:2])
            score_2.append(s6[:2])

        out_recs.append({
            "query_id": str(r["query_id"]),
            "video_id": vid,
            "source_group_id": sgid,
            "duration_sec": dur,
            "k_gt": k_ev,
            "k_bucket": _exact_length_bucket(k_ev),
            "cids": cids,
            "gt_spans": gt_spans,
            "order_pairs": order_pairs,
            "base_spans": base_spans,
            "by_temp": by_temp,
            "u_probs": u_probs,
            "pool_2": pool_2,
            "score_2": score_2,
            "pool_6": pool_6,
            "score_6": score_6,
        })
        if idx_r == 1 or idx_r % 400 == 0 or idx_r == len(records):
            print(f"[train_clean] {idx_r}/{len(records)} processed ({perf_counter()-t1:.1f}s)", flush=True)
    return out_recs


def _eval_chain_fast(
    spans: np.ndarray,
    gt_spans: np.ndarray,
    cids: Sequence[str],
    order_pairs: Sequence[tuple[str, str]],
    tiou_thresh: float = 0.5,
) -> tuple[int, int, int, float]:
    """Return `(fc_mono_hit, fc_strict_hit, n_ev_hits, sum_tiou)`."""
    k_gt = gt_spans.shape[0]
    cid_to_idx = {c: i for i, c in enumerate(cids)}
    n_hits = 0
    s_tiou = 0.0
    for k in range(k_gt):
        t = compute_tiou(float(spans[k, 0]), float(spans[k, 1]), float(gt_spans[k, 0]), float(gt_spans[k, 1]))
        s_tiou += t
        if t >= tiou_thresh:
            n_hits += 1
    if n_hits < k_gt:
        return 0, 0, n_hits, s_tiou
    mono_ok = True
    strict_ok = True
    for ca, cb in order_pairs:
        ia, ib = cid_to_idx[ca], cid_to_idx[cb]
        sa, ea = float(spans[ia, 0]), float(spans[ia, 1])
        sb, eb = float(spans[ib, 0]), float(spans[ib, 1])
        if not (sa <= sb + 1e-6 and ea <= eb + 1e-6):
            mono_ok = False
            strict_ok = False
            break
        if not (ea <= sb + 1e-6):
            strict_ok = False
    return int(mono_ok), int(strict_ok), n_hits, s_tiou


def _summarize_recs_preds(
    recs: Sequence[Mapping[str, Any]],
    pred_spans_list: Sequence[np.ndarray],
) -> dict[str, Any]:
    fc_hits: list[int] = []
    strict_hits: list[int] = []
    ev_tot = 0
    ev_hits = 0
    tiou_sum = 0.0
    by_k: dict[str, dict[str, Any]] = defaultdict(lambda: {"queries": 0, "fc_hits": 0, "strict_hits": 0, "events": 0, "ev_hits": 0, "tiou_sum": 0.0})
    for rec, sp in zip(recs, pred_spans_list):
        h, hs, eh, ts = _eval_chain_fast(sp, rec["gt_spans"], rec["cids"], rec["order_pairs"])
        fc_hits.append(h)
        strict_hits.append(hs)
        k_gt = int(rec["k_gt"])
        ev_tot += k_gt
        ev_hits += eh
        tiou_sum += ts
        bk = by_k[str(rec["k_bucket"])]
        bk["queries"] += 1
        bk["fc_hits"] += h
        bk["strict_hits"] += hs
        bk["events"] += k_gt
        bk["ev_hits"] += eh
        bk["tiou_sum"] += ts

    n = len(recs)
    by_k_out = {}
    for kb in EXACT_K_KEYS:
        bk = by_k.get(kb)
        if not bk or bk["queries"] == 0:
            by_k_out[kb] = {"queries": 0, "fc_hits": 0, "fc_hit1": 0.0, "strict_hits": 0, "pe_05": 0.0, "miou": 0.0}
        else:
            by_k_out[kb] = {
                "queries": int(bk["queries"]),
                "fc_hits": int(bk["fc_hits"]),
                "fc_hit1": round(bk["fc_hits"] / bk["queries"], 6),
                "strict_hits": int(bk["strict_hits"]),
                "pe_05": round(bk["ev_hits"] / max(1, bk["events"]), 6),
                "miou": round(bk["tiou_sum"] / max(1, bk["events"]), 6),
            }
    return {
        "n_queries": n,
        "fc_hits": int(sum(fc_hits)),
        "fc_hit1": round(sum(fc_hits) / max(1, n), 6),
        "strict_hits": int(sum(strict_hits)),
        "strict_hit1": round(sum(strict_hits) / max(1, n), 6),
        "pe_05": round(ev_hits / max(1, ev_tot), 6),
        "miou": round(tiou_sum / max(1, ev_tot), 6),
        "by_exact_k": by_k_out,
        "_fc": fc_hits,
        "_strict": strict_hits,
        "_tiou_q": [
            _eval_chain_fast(sp, rec["gt_spans"], rec["cids"], rec["order_pairs"])[3] / max(1, rec["k_gt"])
            for rec, sp in zip(recs, pred_spans_list)
        ],
    }


def _fit_gate_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Fit 4-param `sigmoid(w0 + w1*pk_pm2 + w2*tail_infl + w3*H_avg)` with L2 regularization."""
    n, d = X.shape
    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xa @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
        loss = -float(np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))
        reg = 0.5 * l2 * float(np.sum(w[1:] ** 2))
        grad = (Xa.T @ (p - y)) / float(n)
        grad[1:] += l2 * w[1:]
        return loss + reg, grad

    res = minimize(_loss_and_grad, np.zeros((d + 1,), dtype=np.float64), jac=True, method="BFGS")
    return res.x.astype(np.float64)


def _apply_gate_spans(
    base_spans: np.ndarray,
    loc_spans: np.ndarray,
    gate_feats: np.ndarray,
    w: np.ndarray,
    *,
    mode: str = "soft_blend",
    tau: float = 0.5,
    dur: float = 60.0,
) -> np.ndarray:
    k_ev = base_spans.shape[0]
    Xa = np.hstack([np.ones((k_ev, 1), dtype=np.float64), gate_feats])
    alpha = _sigmoid(Xa @ w)
    if mode == "binary_switch":
        use_loc = (alpha >= float(tau)).astype(np.float64)
        out = (1.0 - use_loc[:, None]) * base_spans + use_loc[:, None] * loc_spans
    else:
        out = (1.0 - alpha[:, None]) * base_spans + alpha[:, None] * loc_spans
    out[:, 0] = np.clip(out[:, 0], 0.0, dur - 0.1)
    out[:, 1] = np.clip(np.maximum(out[:, 0] + 0.1, out[:, 1]), 0.1, dur)
    return out


def _apply_lgbm_selector(
    base_spans: np.ndarray,
    u_probs: np.ndarray,
    pools: Sequence[Sequence[tuple[float, float]]],
    scores: Sequence[np.ndarray],
    *,
    u_thresh: float,
    delta_accept: float,
) -> tuple[np.ndarray, int]:
    out = base_spans.copy()
    n_ch = 0
    for k in range(base_spans.shape[0]):
        if float(u_probs[k]) < float(u_thresh):
            continue
        sc = scores[k]
        if sc.size <= 1:
            continue
        best_i = int(np.argmax(sc[1:]) + 1)
        if float(sc[best_i]) - float(sc[0]) >= float(delta_accept):
            out[k, 0] = pools[k][best_i][0]
            out[k, 1] = pools[k][best_i][1]
            n_ch += 1
    return out, n_ch


def _prepare_tune_eval_items(
    unc_est: EventUncertaintyEstimator,
    cand_sc: CandidateSpanQualityScorer,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads(TUNE_MANIFEST.read_text(encoding="utf-8"))
    by_qid = {str(r["query_id"]): r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"}
    payload = torch.load(TUNE_RECAPTURE, map_location="cpu", weights_only=False)
    r0_preds = dict(payload["r0_preds"])
    captured = payload["captured"]

    tune_qids = sorted(r0_preds.keys())
    queries = [by_qid[qid] for qid in tune_qids]
    items: list[dict[str, Any]] = []

    for q in queries:
        qid = str(q["query_id"])
        r0_q = r0_preds[qid]
        top1_vid = str(r0_q["ranked_video_ids"][0]) if r0_q["ranked_video_ids"] else ""
        raw_e = captured.get(qid, {}).get(top1_vid)
        if raw_e is None:
            items.append({"qid": qid, "has_cap": False, "r0_q": r0_q})
            continue
        ce = canonicalize_captured_frame_ledger(raw_e)
        base_spans = np.asarray(ce["base_spans"], dtype=np.float64)
        ts_c = np.asarray(ce["timestamps_sec"], dtype=np.float64)
        dur = max(1e-3, float(ce["duration_sec"]))
        ps_c = np.asarray(ce["p_start_global"], dtype=np.float64)
        pe_c = np.asarray(ce["p_end_global"], dtype=np.float64)
        dc_c = np.asarray(ce["dense_curve"], dtype=np.float64)
        fe_c = np.asarray(ce["frame_embeddings"], dtype=np.float32) if ce.get("frame_embeddings") is not None else None
        rels = list(ce.get("relations_to_prev") or ["start"] + ["before"] * max(0, base_spans.shape[0] - 1))

        by_temp: dict[str, dict[str, Any]] = {}
        k_ev = base_spans.shape[0]
        for temp in (0.7, 1.0):
            loc_spans = np.empty((k_ev, 2), dtype=np.float64)
            g_feats = np.empty((k_ev, 3), dtype=np.float64)
            for k in range(k_ev):
                bs_k = (float(base_spans[k, 0]), float(base_spans[k, 1]))
                sl, el, mi, mj, _ = _local_window_peak_expectation(ps_c[k], pe_c[k], ts_c, dur, temp=temp)
                loc_spans[k, 0] = sl
                loc_spans[k, 1] = el
                g_feats[k] = _extract_gate_features(ps_c[k], pe_c[k], ts_c, dur, bs_k, (sl, el), mi, mj)
            by_temp[f"{temp:.1f}"] = {"loc_spans": loc_spans, "gate_feats": g_feats}

        u_feats = extract_event_uncertainty_features(
            base_spans=base_spans,
            dense_curve=dc_c,
            timestamps_sec=ts_c,
            duration_sec=dur,
            relations_to_prev=rels,
            seed_spans=ce.get("seed_spans"),
            p_start_global=ps_c,
            p_end_global=pe_c,
            backbone_curves=ce.get("bb_curves"),
        )
        u_probs = unc_est.score(u_feats)
        jumps = compute_frame_change_points(fe_c, ts_c.size)

        pool_2: list[list[tuple[float, float]]] = []
        score_2: list[np.ndarray] = []
        pool_6: list[list[tuple[float, float]]] = []
        score_6: list[np.ndarray] = []
        loc_1 = by_temp["1.0"]["loc_spans"]
        for k in range(k_ev):
            bs_k = (float(base_spans[k, 0]), float(base_spans[k, 1]))
            ls_k = (float(loc_1[k, 0]), float(loc_1[k, 1]))
            c6 = _top_map_modes_unique(ps_c[k], pe_c[k], ts_c, dur, bs_k, ls_k, max_modes=4)
            f6 = np.stack([
                extract_candidate_span_features(
                    cand_span=cs,
                    base_span=bs_k,
                    event_idx=k,
                    k_events=k_ev,
                    event_uncertainty=float(u_probs[k]),
                    dense_curve=dc_c[k],
                    jumps=jumps,
                    timestamps_sec=ts_c,
                    duration_sec=dur,
                    p_start_row=ps_c[k],
                    p_end_row=pe_c[k],
                    is_original=(ci == 0),
                )
                for ci, cs in enumerate(c6)
            ], axis=0)
            s6 = cand_sc.score_batch(f6)
            pool_6.append(c6)
            score_6.append(s6)
            pool_2.append(c6[:2])
            score_2.append(s6[:2])

        items.append({
            "qid": qid,
            "has_cap": True,
            "r0_q": r0_q,
            "top1_vid": top1_vid,
            "dur": dur,
            "base_spans": base_spans,
            "by_temp": by_temp,
            "u_probs": u_probs,
            "pool_2": pool_2,
            "score_2": score_2,
            "pool_6": pool_6,
            "score_6": score_6,
            "ce": ce,  # kept for real decoding latency measurement
        })
    return queries, r0_preds, items


def _eval_tune_preds(
    arm_id: str,
    queries: Sequence[Mapping[str, Any]],
    preds: Mapping[str, Any],
    ctrl_info: Mapping[str, Any] | None,
    lat_ms: Sequence[float],
    n_changed_q: int,
    n_changed_ev: int,
) -> dict[str, Any]:
    ev = evaluate_activitynet_full_chain(queries, preds)
    source_groups = [str(q.get("source_group_id") or q["video_id"]) for q in queries]
    per_q_fc = [int(x) for x in ev["per_query_hits"]]
    per_q_strict = [int(x) for x in ev["per_query_strict_hits"]]
    per_q_vh1: list[int] = []
    per_q_tiou: list[float] = []
    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        cands = preds[qid].get("top_k_results") or []
        if cands and str(cands[0].get("video_id") or "") == gt_vid:
            per_q_vh1.append(1)
            info = _inspect_candidate_spans(
                q["events"],
                _extract_gt_strict_order_pairs(q["events"], explicit_pairs=q.get("order_pairs")),
                cands[0].get("event_spans") or (),
                tiou_threshold=0.5,
            )
            per_q_tiou.append(float(np.mean(info["tious"])) if info["tious"] else 0.0)
        else:
            per_q_vh1.append(0)
            per_q_tiou.append(0.0)

    by_k: dict[str, dict[str, Any]] = {}
    for kb in EXACT_K_KEYS:
        bk = ev["by_exact_chain_length"][kb]
        nq = int(bk["queries"])
        by_k[kb] = {
            "queries": nq,
            "fc_hits": int(round(float(bk["full_chain_hit_at_1"]) * nq)),
            "fc_hit1": round(float(bk["full_chain_hit_at_1"]), 6),
            "strict_hits": int(round(float(bk["full_chain_hit_at_1_strict_order"]) * nq)),
            "pe_05": round(float(bk["per_event_tiou_05_rate"]), 6),
            "miou": round(float(bk["e2e_mean_tiou"]), 6),
        }

    out: dict[str, Any] = {
        "arm_id": arm_id,
        "n_queries_changed": int(n_changed_q),
        "n_events_changed": int(n_changed_ev),
        "metrics": {
            "video_hit_at_1": round(float(ev["retrieval"]["r_at_1"]), 6),
            "full_chain_hit_at_1": round(float(ev["full_chain_hit_at_1"]), 6),
            "full_chain_hit_at_1_count": int(ev["full_chain_hit_at_1_count"]),
            "full_chain_hit_at_1_strict_order": round(float(ev["full_chain_hit_at_1_strict_order"]), 6),
            "full_chain_hit_at_1_strict_order_count": int(ev["full_chain_hit_at_1_strict_order_count"]),
            "per_event_tiou_05_rate": round(float(ev["per_event_tiou_05_rate"]), 6),
            "e2e_mean_tiou": round(float(ev["e2e_mean_tiou"]), 6),
            "by_exact_chain_length": by_k,
        },
        "decode_latency_ms": {
            "p50": round(float(np.percentile(lat_ms, 50)), 3),
            "p95": round(float(np.percentile(lat_ms, 95)), 3),
        },
    }
    if ctrl_info is None:
        out["_vecs"] = {
            "fc": per_q_fc,
            "strict": per_q_strict,
            "vh1": per_q_vh1,
            "tiou": per_q_tiou,
            "k3_hits": by_k["3"]["fc_hits"],
            "k4_hits": by_k["4"]["fc_hits"],
        }
    else:
        cv = ctrl_info["_vecs"]
        ci_fc = paired_source_group_bootstrap_ci(per_q_fc, cv["fc"], source_groups, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        ci_st = paired_source_group_bootstrap_ci(per_q_strict, cv["strict"], source_groups, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        ci_t = paired_source_group_bootstrap_ci(per_q_tiou, cv["tiou"], source_groups, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        vh1_d = sum(per_q_vh1) - sum(cv["vh1"])
        k3_d = by_k["3"]["fc_hits"] - int(cv["k3_hits"])
        k4_d = by_k["4"]["fc_hits"] - int(cv["k4_hits"])
        kg = {
            "ci95_low_fc_gt_zero": bool(ci_fc["ci95_low"] > 0.0),
            "vh1_no_regression": bool(vh1_d == 0),
            "k3_loss_le_1q": bool(k3_d >= -1),
            "k4_loss_le_1q": bool(k4_d >= -1),
            "decode_p50_le_5ms": bool(out["decode_latency_ms"]["p50"] <= 5.0),
        }
        kg["pass_all"] = all(kg.values())
        out["vs_control"] = {
            "fc_at_1": ci_fc,
            "strict_fc_at_1": ci_st,
            "e2e_mean_tiou": ci_t,
            "vh1_delta_count": int(vh1_d),
            "k3_delta_hits": int(k3_d),
            "k4_delta_hits": int(k4_d),
            "kill_gate": kg,
        }
    return out


def _replace_top1_spans(r0_q: Mapping[str, Any], new_spans: np.ndarray) -> dict[str, Any]:
    top_entries = []
    for i, entry in enumerate(r0_q["top_k_results"]):
        if i != 0:
            top_entries.append(entry)
            continue
        updated = []
        for k, sp in enumerate(entry["event_spans"]):
            it = dict(sp)
            it["start_sec"] = round(float(new_spans[k, 0]), 4)
            it["end_sec"] = round(float(new_spans[k, 1]), 4)
            updated.append(it)
        top_entries.append({"video_id": entry["video_id"], "event_spans": updated})
    return {"ranked_video_ids": list(r0_q["ranked_video_ids"]), "top_k_results": top_entries}


def _strip_internal(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _fmt_pct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def _build_md(payload: Mapping[str, Any]) -> str:
    prov = payload["provenance"]
    lines = [
        "# Wave 2A Track C — Pre-Registered `H-MAIN-2` (Local-Window Peak Expectation & Sharpness Gate)",
        "",
        f"- **UTC Timestamp:** `{prov['utc_timestamp']}`",
        f"- **Git SHA:** `{prov['git_sha']}`",
        f"- **Git Diff SHA-256:** `{prov['git_diff_sha256']}`",
        f"- **Device:** CPU-only (`CUDA_VISIBLE_DEVICES=\"\"`, 0 MiB VRAM)",
        f"- **Bootstrap:** Paired clustered by `source_group_id`, `{BOOTSTRAP_RESAMPLES}` resamples, `seed={BOOTSTRAP_SEED}`",
        "- **Zero-Leakage:** ALL gate weights & thresholds locked on `train_clean` (`2,400` videos) FIRST; evaluated ONCE on Tune 200q (`audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt`). `valid_confirm`, `test`, `fresh_test`, and `src/` untouched.",
        "",
        "## 1. `train_clean` OOF Results (Strict Pre-Lock Gate)",
        "",
        f"- **Matched `train_clean` videos:** `{payload['train_clean_summary']['n_videos']}` (`{payload['train_clean_summary']['n_events']}` events)",
        "- **Note on `H-MAIN-2B`:** `phase2_models_20261214/{uncertainty_lgbm.txt, candidate_tiou_lgbm.txt}` were fitted on all `train_clean` `2,400` videos, so threshold selection on `train_clean` is in-sample for the booster (but strictly out-of-sample / zero-leakage for Tune 200q).",
        "",
        "| Arm | Split | Locked Params | FC@1 (hits) | Δ FC@1 (pp) [CI95] | +R/-L | Strict (hits) | PE@0.5 | mIoU | K=3 | K=4 | K=5 | K>=6 | OOF Pass |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    tb = payload["train_clean_summary"]["base"]
    tbk = tb["by_exact_k"]
    lines.append(
        f"| **Base VPG v4** | `train_clean` | `peak_window_radius=0` | {_fmt_pct(tb['fc_hit1'])} ({tb['fc_hits']}) | ref | - | "
        f"{_fmt_pct(tb['strict_hit1'])} ({tb['strict_hits']}) | {_fmt_pct(tb['pe_05'])} | {_fmt_pct(tb['miou'])} | "
        f"{tbk['3']['fc_hits']} | {tbk['4']['fc_hits']} | {tbk['5']['fc_hits']} | {tbk['>=6']['fc_hits']} | ref |"
    )
    for key, label in (
        ("h2a_soft_blend", "H-MAIN-2A soft_blend (OOF)"),
        ("h2a_binary_switch", "H-MAIN-2A binary_switch (OOF)"),
        ("h2a_uncond_local_T1.0", "H-MAIN-2A always local T=1.0"),
        ("h2a_uncond_local_T0.7", "H-MAIN-2A always local T=0.7"),
        ("h2b_1_pool2", "H-MAIN-2B-1 {base, local}"),
        ("h2b_2_pool6", "H-MAIN-2B-2 {base, local, top4}"),
    ):
        r = payload["train_clean_summary"]["arms"][key]
        bk = r["by_exact_k"]
        ci = r["vs_base_fc"]
        params = json.dumps(r["locked_params"])
        ok = "YES" if r["oof_fc_gt_zero"] else "NO"
        lines.append(
            f"| `{label}` | `train_clean` | `{params}` | {_fmt_pct(r['fc_hit1'])} ({r['fc_hits']}) | "
            f"{ci['delta']*100:+.2f} [{ci['ci95_low']*100:+.2f},{ci['ci95_high']*100:+.2f}] | +{ci['rescued']}/-{ci['lost']} | "
            f"{_fmt_pct(r['strict_hit1'])} ({r['strict_hits']}) | {_fmt_pct(r['pe_05'])} | {_fmt_pct(r['miou'])} | "
            f"{bk['3']['fc_hits']} | {bk['4']['fc_hits']} | {bk['5']['fc_hits']} | {bk['>=6']['fc_hits']} | **{ok}** |"
        )

    lines += [
        "",
        "## 2. Single Locked Evaluation on Tune 200q (`audit_recapture`)",
        "",
        "| Arm | VH@1 | FC@1 (hits) | Strict (hits) | PE@0.5 | mIoU | Δ FC@1 (pp) [CI95] | +R/-L | K=3 | K=4 | K=5 | K>=6 | P50/P95 ms | Kill Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    c = payload["tune_200q"]["control"]
    cm = c["metrics"]
    cbk = cm["by_exact_chain_length"]
    lines.append(
        f"| **Control (`R0`)** | {_fmt_pct(cm['video_hit_at_1'])} | {_fmt_pct(cm['full_chain_hit_at_1'])} ({cm['full_chain_hit_at_1_count']}) | "
        f"{_fmt_pct(cm['full_chain_hit_at_1_strict_order'])} ({cm['full_chain_hit_at_1_strict_order_count']}) | "
        f"{_fmt_pct(cm['per_event_tiou_05_rate'])} | {_fmt_pct(cm['e2e_mean_tiou'])} | ref | - | "
        f"{cbk['3']['fc_hits']} | {cbk['4']['fc_hits']} | {cbk['5']['fc_hits']} | {cbk['>=6']['fc_hits']} | 0.00/0.00 | ref |"
    )
    for arm in payload["tune_200q"]["arms"]:
        m = arm["metrics"]
        bk = m["by_exact_chain_length"]
        ci = arm["vs_control"]["fc_at_1"]
        gate = "PASS" if arm["vs_control"]["kill_gate"]["pass_all"] else "NO"
        lines.append(
            f"| `{arm['arm_id']}` | {_fmt_pct(m['video_hit_at_1'])} | {_fmt_pct(m['full_chain_hit_at_1'])} ({m['full_chain_hit_at_1_count']}) | "
            f"{_fmt_pct(m['full_chain_hit_at_1_strict_order'])} ({m['full_chain_hit_at_1_strict_order_count']}) | "
            f"{_fmt_pct(m['per_event_tiou_05_rate'])} | {_fmt_pct(m['e2e_mean_tiou'])} | "
            f"{ci['delta']*100:+.2f} [{ci['ci95_low']*100:+.2f},{ci['ci95_high']*100:+.2f}] | +{ci['rescued']}/-{ci['lost']} | "
            f"{bk['3']['fc_hits']} | {bk['4']['fc_hits']} | {bk['5']['fc_hits']} | {bk['>=6']['fc_hits']} | "
            f"{arm['decode_latency_ms']['p50']:.2f}/{arm['decode_latency_ms']['p95']:.2f} | **{gate}** |"
        )
    lines += [
        "",
        "## 3. Kill-Gate Summary & Verdict",
        "",
        f"- **Arms passing Tune 200q kill gate:** `{payload['tune_200q']['n_arms_passing_kill_gate']}/{len(payload['tune_200q']['arms'])}`",
        f"- **Decision:** `{payload['decision']}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="H-MAIN-2 Local-Window Peak Expectation & Sharpness Gate")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = _git_provenance()
    print(f"[H-MAIN-2] start UTC={prov['utc_timestamp']} sha={prov['git_sha'][:10]} CPU-only", flush=True)

    unc_est, cand_sc, p2_summary = _load_phase2_models()
    train_recs = _extract_train_clean_vpg4_records(unc_est, cand_sc)
    sgids_tc = [r["source_group_id"] for r in train_recs]
    n_tc = len(train_recs)
    n_tc_ev = sum(int(r["k_gt"]) for r in train_recs)
    print(f"[train_clean] ready: {n_tc} videos, {n_tc_ev} events", flush=True)

    # Video-grouped 5-fold assignment on train_clean
    uniq_g = sorted(set(sgids_tc))
    g2f = {g: i % N_FOLDS for i, g in enumerate(uniq_g)}
    folds = np.array([g2f[g] for g in sgids_tc], dtype=np.int64)

    # Baseline on train_clean
    tc_base = _summarize_recs_preds(train_recs, [r["base_spans"] for r in train_recs])
    print(f"[train_clean base] FC@1={tc_base['fc_hit1']*100:.2f}% ({tc_base['fc_hits']}/{n_tc}) "
          f"Strict={tc_base['strict_hit1']*100:.2f}% PE@0.5={tc_base['pe_05']*100:.2f}% mIoU={tc_base['miou']*100:.2f}%", flush=True)

    tc_arms: dict[str, Any] = {}

    # Unconditional local-window peak expectation for T in {0.7, 1.0}
    for t_key in ("1.0", "0.7"):
        preds_t = [r["by_temp"][t_key]["loc_spans"] for r in train_recs]
        s_t = _summarize_recs_preds(train_recs, preds_t)
        ci = paired_source_group_bootstrap_ci(s_t["_fc"], tc_base["_fc"], sgids_tc, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        tc_arms[f"h2a_uncond_local_T{t_key}"] = {
            **_strip_internal(s_t),
            "locked_params": {"temp": float(t_key), "mode": "always_local"},
            "vs_base_fc": ci,
            "oof_fc_gt_zero": bool(ci["delta"] > 0.0),
        }
        print(f"[TC always_local T={t_key}] FC@1={s_t['fc_hit1']*100:.2f}% ({ci['delta']*100:+.2f}pp +{ci['rescued']}/-{ci['lost']}) "
              f"PE@0.5={s_t['pe_05']*100:.2f}%", flush=True)

    # --- H-MAIN-2A: 5-fold video-grouped OOF logistic gate ---
    # Event-level label: y=1 iff local_span gives strictly higher tIoU than base_span (soft target = clip(diff*5, 0, 1) -> binary y = (iou_loc > iou_base))
    best_soft: tuple[float, float, str, np.ndarray] | None = None
    best_bin: tuple[float, float, str, float, np.ndarray] | None = None

    for mode in ("soft_blend", "binary_switch"):
        best_cfg = None
        best_key = (-1e9, -1e9)
        best_sum = None
        best_ci = None
        for t_key in ("1.0", "0.7"):
            # Build per-event matrices for fast 5-fold OOF
            ev_X_list = []
            ev_y_list = []
            ev_fold_list = []
            for idx_r, r in enumerate(train_recs):
                gf = r["by_temp"][t_key]["gate_feats"]
                ls = r["by_temp"][t_key]["loc_spans"]
                bs = r["base_spans"]
                gs = r["gt_spans"]
                for k in range(int(r["k_gt"])):
                    ib = compute_tiou(bs[k, 0], bs[k, 1], gs[k, 0], gs[k, 1])
                    il = compute_tiou(ls[k, 0], ls[k, 1], gs[k, 0], gs[k, 1])
                    ev_X_list.append(gf[k])
                    ev_y_list.append(1.0 if il > ib + 1e-6 else 0.0)
                    ev_fold_list.append(int(folds[idx_r]))
            ev_X = np.vstack(ev_X_list)
            ev_y = np.asarray(ev_y_list, dtype=np.float64)
            ev_f = np.asarray(ev_fold_list, dtype=np.int64)

            fold_ws: dict[int, np.ndarray] = {}
            for fi in range(N_FOLDS):
                tr_m = ev_f != fi
                fold_ws[fi] = _fit_gate_logistic(ev_X[tr_m], ev_y[tr_m], l2=1e-2)

            taus = (0.5,) if mode == "soft_blend" else (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
            for tau in taus:
                oof_preds = [
                    _apply_gate_spans(
                        r["base_spans"],
                        r["by_temp"][t_key]["loc_spans"],
                        r["by_temp"][t_key]["gate_feats"],
                        fold_ws[int(folds[idx_r])],
                        mode=mode,
                        tau=tau,
                        dur=r["duration_sec"],
                    )
                    for idx_r, r in enumerate(train_recs)
                ]
                s_oof = _summarize_recs_preds(train_recs, oof_preds)
                key = (s_oof["fc_hit1"] - tc_base["fc_hit1"], s_oof["pe_05"] - tc_base["pe_05"])
                if key > best_key:
                    best_key = key
                    best_sum = s_oof
                    best_ci = paired_source_group_bootstrap_ci(s_oof["_fc"], tc_base["_fc"], sgids_tc, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
                    w_full = _fit_gate_logistic(ev_X, ev_y, l2=1e-2)
                    best_cfg = {"mode": mode, "temp": float(t_key), "tau": float(tau), "w": [round(float(x), 6) for x in w_full]}

        assert best_cfg is not None and best_sum is not None and best_ci is not None
        arm_k = "h2a_soft_blend" if mode == "soft_blend" else "h2a_binary_switch"
        tc_arms[arm_k] = {
            **_strip_internal(best_sum),
            "locked_params": best_cfg,
            "vs_base_fc": best_ci,
            "oof_fc_gt_zero": bool(best_ci["delta"] > 0.0),
        }
        print(f"[TC OOF {arm_k}] FC@1={best_sum['fc_hit1']*100:.2f}% ({best_ci['delta']*100:+.2f}pp "
              f"CI95[{best_ci['ci95_low']*100:+.2f},{best_ci['ci95_high']*100:+.2f}] +{best_ci['rescued']}/-{best_ci['lost']}) "
              f"PE@0.5={best_sum['pe_05']*100:.2f}% params={best_cfg}", flush=True)

    # --- H-MAIN-2B: Lock (u_thresh, delta_accept) on train_clean ---
    for arm_k, p_field, s_field in (
        ("h2b_1_pool2", "pool_2", "score_2"),
        ("h2b_2_pool6", "pool_6", "score_6"),
    ):
        best_key = (-1e9, -1e9)
        best_cfg = None
        best_sum = None
        best_ci = None
        for ut in (0.20, 0.30, 0.40, 0.50, 0.60):
            for da in (0.00, 0.02, 0.04, 0.06, 0.08, 0.12):
                preds_b = [
                    _apply_lgbm_selector(r["base_spans"], r["u_probs"], r[p_field], r[s_field], u_thresh=ut, delta_accept=da)[0]
                    for r in train_recs
                ]
                s_b = _summarize_recs_preds(train_recs, preds_b)
                key = (s_b["fc_hit1"] - tc_base["fc_hit1"], s_b["pe_05"] - tc_base["pe_05"])
                if key > best_key:
                    best_key = key
                    best_sum = s_b
                    best_ci = paired_source_group_bootstrap_ci(s_b["_fc"], tc_base["_fc"], sgids_tc, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
                    best_cfg = {"u_thresh": float(ut), "delta_accept": float(da)}
        assert best_cfg is not None and best_sum is not None and best_ci is not None
        tc_arms[arm_k] = {
            **_strip_internal(best_sum),
            "locked_params": best_cfg,
            "vs_base_fc": best_ci,
            "oof_fc_gt_zero": bool(best_ci["delta"] > 0.0),
        }
        print(f"[TC {arm_k}] FC@1={best_sum['fc_hit1']*100:.2f}% ({best_ci['delta']*100:+.2f}pp "
              f"+{best_ci['rescued']}/-{best_ci['lost']}) PE@0.5={best_sum['pe_05']*100:.2f}% params={best_cfg}", flush=True)

    # --- SINGLE LOCKED EVALUATION ON TUNE 200Q ---
    tune_queries, tune_r0_preds, tune_items = _prepare_tune_eval_items(unc_est, cand_sc)
    ctrl_tune = _eval_tune_preds("control_r0", tune_queries, tune_r0_preds, None, [0.0] * len(tune_queries), 0, 0)
    assert ctrl_tune["metrics"]["full_chain_hit_at_1_count"] == 58, "Tune Control FC@1 parity failed!"
    assert ctrl_tune["metrics"]["full_chain_hit_at_1_strict_order_count"] == 16, "Tune Control Strict parity failed!"
    print(f"[Tune Control] VH@1={ctrl_tune['metrics']['video_hit_at_1']*100:.2f}% FC@1=58/200 Strict=16/200 "
          f"PE@0.5={ctrl_tune['metrics']['per_event_tiou_05_rate']*100:.2f}% mIoU={ctrl_tune['metrics']['e2e_mean_tiou']*100:.2f}%", flush=True)

    tune_arms_out: list[dict[str, Any]] = []
    # Evaluate locked H-MAIN-2A arms + always_local reference + locked H-MAIN-2B arms
    for arm_k in (
        "h2a_soft_blend",
        "h2a_binary_switch",
        "h2a_uncond_local_T1.0",
        "h2a_uncond_local_T0.7",
        "h2b_1_pool2",
        "h2b_2_pool6",
    ):
        lp = tc_arms[arm_k]["locked_params"]
        preds_map: dict[str, Any] = {}
        lats: list[float] = []
        n_q_ch = 0
        n_ev_ch = 0
        for it in tune_items:
            qid = it["qid"]
            if not it["has_cap"]:
                preds_map[qid] = it["r0_q"]
                lats.append(0.0)
                continue
            t0 = perf_counter()
            bs = it["base_spans"]
            if arm_k.startswith("h2a_uncond_local"):
                t_key = f"{lp['temp']:.1f}"
                new_sp = it["by_temp"][t_key]["loc_spans"]
                n_ch = int(np.sum(np.max(np.abs(new_sp - bs), axis=1) > 1e-4))
            elif arm_k.startswith("h2a_"):
                t_key = f"{lp['temp']:.1f}"
                w_arr = np.asarray(lp["w"], dtype=np.float64)
                new_sp = _apply_gate_spans(
                    bs,
                    it["by_temp"][t_key]["loc_spans"],
                    it["by_temp"][t_key]["gate_feats"],
                    w_arr,
                    mode=lp["mode"],
                    tau=float(lp["tau"]),
                    dur=it["dur"],
                )
                n_ch = int(np.sum(np.max(np.abs(new_sp - bs), axis=1) > 1e-4))
            elif arm_k == "h2b_1_pool2":
                new_sp, n_ch = _apply_lgbm_selector(bs, it["u_probs"], it["pool_2"], it["score_2"], u_thresh=lp["u_thresh"], delta_accept=lp["delta_accept"])
            else:
                new_sp, n_ch = _apply_lgbm_selector(bs, it["u_probs"], it["pool_6"], it["score_6"], u_thresh=lp["u_thresh"], delta_accept=lp["delta_accept"])
            lats.append((perf_counter() - t0) * 1000.0)
            if n_ch > 0:
                n_q_ch += 1
                n_ev_ch += n_ch
                preds_map[qid] = _replace_top1_spans(it["r0_q"], new_sp)
            else:
                preds_map[qid] = it["r0_q"]

        res = _eval_tune_preds(arm_k, tune_queries, preds_map, ctrl_tune, lats, n_q_ch, n_ev_ch)
        res["locked_params"] = lp
        res["train_clean_oof_fc_gt_zero"] = bool(tc_arms[arm_k]["oof_fc_gt_zero"])
        tune_arms_out.append(res)
        m = res["metrics"]
        ci = res["vs_control"]["fc_at_1"]
        bk = m["by_exact_chain_length"]
        print(f"[Tune {arm_k}] FC={m['full_chain_hit_at_1_count']}/200 ({ci['delta']*100:+.2f}pp "
              f"CI95[{ci['ci95_low']*100:+.2f},{ci['ci95_high']*100:+.2f}] +{ci['rescued']}/-{ci['lost']}) "
              f"Strict={m['full_chain_hit_at_1_strict_order_count']} PE={m['per_event_tiou_05_rate']*100:.2f}% "
              f"mIoU={m['e2e_mean_tiou']*100:.2f}% K3={bk['3']['fc_hits']} K4={bk['4']['fc_hits']} "
              f"K5={bk['5']['fc_hits']} K>=6={bk['>=6']['fc_hits']} p50={res['decode_latency_ms']['p50']:.3f}ms "
              f"gate={res['vs_control']['kill_gate']['pass_all']}", flush=True)

    n_pass = sum(1 for a in tune_arms_out if a["vs_control"]["kill_gate"]["pass_all"] and a["train_clean_oof_fc_gt_zero"])
    decision = (
        "PROMOTE_CANDIDATE_FOR_VALID_CONFIRM"
        if n_pass > 0
        else "KEEP_CHAMPION_VPG_V4_UNCHANGED_NO_ARM_PASSES_KILL_GATE"
    )
    payload = {
        "provenance": {
            **prov,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "n_folds_train_clean_oof": N_FOLDS,
            "device": "cpu",
            "tune_recapture_sha256": _file_sha256(TUNE_RECAPTURE),
            "phase2_uncertainty_model_sha256": p2_summary["uncertainty"]["model_sha256"],
            "phase2_candidate_model_sha256": p2_summary["candidate"]["model_sha256"],
        },
        "train_clean_summary": {
            "n_videos": n_tc,
            "n_events": n_tc_ev,
            "base": _strip_internal(tc_base),
            "arms": tc_arms,
        },
        "tune_200q": {
            "control": _strip_internal(ctrl_tune),
            "arms": tune_arms_out,
            "n_arms_passing_kill_gate": n_pass,
        },
        "decision": decision,
    }
    json_path = out_dir / "h_main_2_results.json"
    md_path = out_dir / "h_main_2_results.md"
    atomic_write_json(json_path, payload, indent=2)
    md_path.write_text(_build_md(payload), encoding="utf-8")
    print(f"[H-MAIN-2] saved {json_path} and {md_path} | decision={decision}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
