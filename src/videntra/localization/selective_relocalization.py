"""Uncertainty-Guided Selective Temporal Re-localization & Multi-Candidate Chain DP.

Zero-Leakage & PTS-Aligned:
- Never reads Ground Truth during inference.
- Uses decoded presentation-order `timestamps_sec` + Voronoi frame edges (`_voronoi_frame_edges`),
  never `timestamp * FPS` for VFR video.
- Reuses `compute_seed_consensus_scores` and `enforce_monotonic_start_order` from `vpg_transformer`.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.localization.vpg_transformer import (
    compute_seed_consensus_scores,
    enforce_monotonic_start_order,
)
from videntra.retrieval.alignment import _voronoi_frame_edges

UNCERTAINTY_FEATURE_NAMES: tuple[str, ...] = (
    "seed_disagreement",
    "start_seed_std_rel",
    "end_seed_std_rel",
    "center_seed_std_rel",
    "boundary_entropy_start",
    "boundary_entropy_end",
    "dense_z_peak",
    "dense_peak_margin_12",
    "cross_backbone_std",
    "rel_pred_dur",
    "dur_vs_expected_k",
    "in_vs_out_visual_contrast",
    "neighbor_overlap_conflict",
    "event_pos_is_middle",
    "k_events",
)

CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "sim_mean",
    "sim_max",
    "sim_p75",
    "sim_contrast_in_out",
    "left_edge_contrast",
    "right_edge_contrast",
    "left_jump_strength",
    "right_jump_strength",
    "p_start_mass",
    "p_end_mass",
    "iou_with_base",
    "center_shift_rel",
    "rel_dur",
    "dur_vs_expected_k",
    "norm_center",
    "rel_center_vs_chain_pos",
    "event_uncertainty",
    "is_original_vpg",
    "k_events",
)

DEBIASED_CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "sim_mean",
    "sim_max",
    "sim_p75",
    "sim_contrast_in_out",
    "left_edge_contrast",
    "right_edge_contrast",
    "left_jump_strength",
    "right_jump_strength",
    "p_start_mass",
    "p_end_mass",
    "inside_prob_mean",
    "inside_prob_contrast",
    "ot_mass_ratio",
    "center_shift_rel",
    "rel_dur",
    "dur_vs_expected_k",
    "norm_center",
    "rel_center_vs_chain_pos",
    "event_uncertainty",
    "k_events",
)

FEATURE_SCHEMA_VERSION = "2.0.0"


def uncertainty_feature_schema_sha256() -> str:
    payload = json.dumps({"version": FEATURE_SCHEMA_VERSION, "features": list(UNCERTAINTY_FEATURE_NAMES)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def candidate_feature_schema_sha256() -> str:
    payload = json.dumps({"version": FEATURE_SCHEMA_VERSION, "features": list(CANDIDATE_FEATURE_NAMES)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_uncertainty_calibrator(
    model_dir: Path | str,
    *,
    default_on_missing: bool = False,
) -> dict[str, Any]:
    """Load Platt uncertainty calibrator parameters from ``training_summary.json``.

    When ``default_on_missing=True`` and the summary file is absent (or lacks
    uncertainty Platt keys), returns identity calibration ``{"platt_a": 1.0, "platt_b": 0.0}``
    matching ``run_phase9_ablations._default_calibrator``. Otherwise raises
    ``FileNotFoundError`` and includes ``score_space`` matching
    ``run_corrected_relocalization_ablation._load_calibrator``.
    """
    summary_path = Path(model_dir) / "training_summary.json"
    if not summary_path.is_file():
        if default_on_missing:
            return {"platt_a": 1.0, "platt_b": 0.0}
        raise FileNotFoundError(f"Uncertainty calibrator summary not found: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    unc = data.get("uncertainty") or {}
    if default_on_missing:
        if "platt_a" in unc and "platt_b" in unc:
            return {"platt_a": float(unc["platt_a"]), "platt_b": float(unc["platt_b"])}
        return dict(data.get("platt_calibrator", {"platt_a": 1.0, "platt_b": 0.0}))

    return {
        "platt_a": float(unc["platt_a"]),
        "platt_b": float(unc["platt_b"]),
        "score_space": str(unc.get("score_space", "raw_margin")),
    }


def _validate_booster_schema(mdl: Any, expected_names: tuple[str, ...], label: str) -> str:
    n_feat = int(mdl.num_feature())
    if n_feat != len(expected_names):
        raise ValueError(f"{label} booster feature count mismatch: expected {len(expected_names)}, got {n_feat}")
    b_names = list(mdl.feature_name() or ())
    if b_names and not all(str(n).startswith("Column_") for n in b_names):
        if b_names != list(expected_names):
            raise ValueError(f"{label} booster feature order mismatch: expected {list(expected_names)}, got {b_names}")
    try:
        dump = mdl.dump_model()
        return str(dump.get("objective", "") or "")
    except Exception:
        return ""


def _tiou_1d(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(1e-6, (e1 - s1) + (e2 - s2) - inter)
    return float(inter / union)


def _smooth_1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or x.size < k:
        return x.astype(np.float64, copy=False)
    pad = k // 2
    xp = np.pad(x.astype(np.float64), (pad, k - 1 - pad), mode="edge")
    w = np.ones(k, dtype=np.float64) / float(k)
    return np.convolve(xp, w, mode="valid")


def _normalized_entropy(prob: np.ndarray) -> float:
    m = prob.size
    if m <= 1:
        return 0.0
    p = np.clip(prob.astype(np.float64), 1e-8, 1.0)
    p = p / float(np.sum(p))
    return float(-(p * np.log(p)).sum() / math.log(float(m)))


def compute_frame_change_points(
    frame_embeddings: np.ndarray | None,
    m_frames: int,
) -> np.ndarray:
    """Compute multi-scale L2 embedding change-point jumps along decoded frame sequence."""
    if frame_embeddings is None or frame_embeddings.ndim != 2 or frame_embeddings.shape[0] < 2:
        return np.zeros((max(1, m_frames),), dtype=np.float64)
    fe = np.asarray(frame_embeddings, dtype=np.float32)
    fe = fe / np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
    n = fe.shape[0]
    jumps = np.zeros((n,), dtype=np.float64)
    for lag, w in ((1, 0.65), (2, 0.35)):
        if n > 2 * lag:
            diff = 1.0 - np.sum(fe[2 * lag :] * fe[: n - 2 * lag], axis=-1)
            jumps[lag : n - lag] += w * np.clip(diff, 0.0, 2.0)
        elif n > 1:
            diff1 = 1.0 - np.sum(fe[1:] * fe[:-1], axis=-1)
            jumps[1:] += w * np.clip(diff1, 0.0, 2.0)
    sd = float(np.std(jumps))
    if sd > 1e-6:
        jumps = (jumps - float(np.mean(jumps))) / sd
    return jumps


def _top_separated_peaks(
    curve: np.ndarray,
    ts: np.ndarray,
    *,
    min_sep_sec: float = 4.0,
    max_peaks: int = 5,
    lo_t: float | None = None,
    hi_t: float | None = None,
) -> list[int]:
    """Return frame indices of separated local maxima inside `[lo_t, hi_t]`."""
    m = curve.size
    if m == 0:
        return []
    valid = np.ones((m,), dtype=bool)
    if lo_t is not None:
        valid &= ts >= float(lo_t)
    if hi_t is not None:
        valid &= ts <= float(hi_t)
    if not np.any(valid):
        valid = np.ones((m,), dtype=bool)
    masked = np.where(valid, curve, -1e9)
    order = np.argsort(-masked, kind="mergesort")
    chosen: list[int] = []
    for idx_np in order:
        idx = int(idx_np)
        if not valid[idx]:
            continue
        t_cand = float(ts[idx])
        if all(abs(t_cand - float(ts[p])) >= min_sep_sec for p in chosen):
            chosen.append(idx)
        if len(chosen) >= max_peaks:
            break
    return chosen


def extract_event_uncertainty_features(
    *,
    base_spans: np.ndarray,
    dense_curve: np.ndarray,
    timestamps_sec: np.ndarray,
    duration_sec: float,
    relations_to_prev: Sequence[str] | None = None,
    seed_spans: np.ndarray | None = None,
    p_start_global: np.ndarray | None = None,
    p_end_global: np.ndarray | None = None,
    backbone_curves: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute zero-GT uncertainty features `(K, D)` for every event in a predicted chain."""
    spans = np.asarray(base_spans, dtype=np.float64)
    k_ev = int(spans.shape[0]) if spans.ndim == 2 else 0
    if k_ev == 0:
        return np.zeros((0, len(UNCERTAINTY_FEATURE_NAMES)), dtype=np.float64)
    dur = max(1e-3, float(duration_sec))
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    curves = np.asarray(dense_curve, dtype=np.float64)
    if curves.ndim == 1:
        curves = np.repeat(curves[None, :], k_ev, axis=0)

    if seed_spans is not None and np.asarray(seed_spans).ndim == 3 and np.asarray(seed_spans).shape[0] >= 2:
        s_arr = np.asarray(seed_spans, dtype=np.float64)
        cons = compute_seed_consensus_scores([s_arr[i] for i in range(s_arr.shape[0])])
        s_std = np.std(s_arr[:, :, 0], axis=0) / dur
        e_std = np.std(s_arr[:, :, 1], axis=0) / dur
        c_std = np.std(0.5 * (s_arr[:, :, 0] + s_arr[:, :, 1]), axis=0) / dur
    else:
        cons = np.ones((k_ev,), dtype=np.float64)
        s_std = np.zeros((k_ev,), dtype=np.float64)
        e_std = np.zeros((k_ev,), dtype=np.float64)
        c_std = np.zeros((k_ev,), dtype=np.float64)

    rels = [str(relations_to_prev[i]) if (relations_to_prev and i < len(relations_to_prev)) else ("start" if i == 0 else "before") for i in range(k_ev)]

    feats = np.zeros((k_ev, len(UNCERTAINTY_FEATURE_NAMES)), dtype=np.float64)
    for k in range(k_ev):
        sk, ek = float(spans[k, 0]), float(spans[k, 1])
        pred_dur = max(1e-3, ek - sk)
        c_k = curves[k] if k < curves.shape[0] else np.zeros((max(1, ts.size),), dtype=np.float64)
        mu_c = float(np.mean(c_k)) if c_k.size else 0.0
        sd_c = max(1e-6, float(np.std(c_k))) if c_k.size else 1.0
        z_curve = (c_k - mu_c) / sd_c
        z_peak = float(np.max(z_curve)) if z_curve.size else 0.0

        peaks = _top_separated_peaks(z_curve, ts, min_sep_sec=max(4.0, 0.05 * dur), max_peaks=2) if ts.size == z_curve.size and ts.size > 0 else []
        margin_12 = float(z_curve[peaks[0]] - z_curve[peaks[1]]) if len(peaks) >= 2 else (1.5 if len(peaks) == 1 else 0.0)

        ent_s = _normalized_entropy(p_start_global[k]) if (p_start_global is not None and k < len(p_start_global)) else 0.7
        ent_e = _normalized_entropy(p_end_global[k]) if (p_end_global is not None and k < len(p_end_global)) else 0.7

        bb_std = 0.0
        if backbone_curves and len(backbone_curves) >= 2:
            per_bb = []
            in_m = (ts >= sk - 0.25) & (ts <= ek + 0.25) if ts.size else np.zeros((0,), dtype=bool)
            for b_mat in backbone_curves.values():
                if k < len(b_mat) and np.any(in_m):
                    per_bb.append(float(np.mean(b_mat[k, in_m])))
            if len(per_bb) >= 2:
                bb_std = float(np.std(per_bb))

        if ts.size == c_k.size and ts.size > 0:
            in_m = (ts >= sk - 0.25) & (ts <= ek + 0.25)
            if not np.any(in_m):
                in_m[int(np.argmin(np.abs(ts - 0.5 * (sk + ek))))] = True
            in_mean = float(np.mean(z_curve[in_m]))
            out_mean = float(np.mean(z_curve[~in_m])) if np.any(~in_m) else in_mean
            contrast = in_mean - out_mean
        else:
            contrast = 0.0

        ov_conf = 0.0
        if k > 0 and rels[k] in ("before", "after"):
            ps, pe = float(spans[k - 1, 0]), float(spans[k - 1, 1])
            ov_conf = max(ov_conf, _tiou_1d(ps, pe, sk, ek))
        if k + 1 < k_ev and rels[k + 1] in ("before", "after"):
            ns, ne = float(spans[k + 1, 0]), float(spans[k + 1, 1])
            ov_conf = max(ov_conf, _tiou_1d(sk, ek, ns, ne))

        is_mid = 1.0 if (k_ev >= 3 and 0 < k < k_ev - 1) else 0.0
        feats[k] = [
            1.0 - float(cons[k]),
            float(s_std[k]),
            float(e_std[k]),
            float(c_std[k]),
            float(ent_s),
            float(ent_e),
            float(z_peak),
            float(margin_12),
            float(bb_std),
            float(pred_dur / dur),
            float((pred_dur * float(k_ev)) / dur),
            float(contrast),
            float(ov_conf),
            float(is_mid),
            float(k_ev),
        ]
    return feats


class EventUncertaintyEstimator:
    """Predict event failure risk (`P(tIoU < 0.5)`) without GT using rule/z-score/learned models."""

    def __init__(
        self,
        *,
        mode: str = "standardized_z",
        booster_path: str | Path | None = None,
        calibrator: Mapping[str, float | str] | None = None,
    ) -> None:
        self.mode = str(mode)
        self.booster_path = Path(booster_path) if booster_path else None
        self.calibrator = dict(calibrator or {})
        self._booster: Any = None
        self._booster_objective: str = ""
        self.last_telemetry: dict[str, Any] = {}

    def _ensure_booster(self) -> Any:
        if self._booster is None and self.booster_path and self.booster_path.is_file():
            import lightgbm as lgb
            mdl = lgb.Booster(model_file=str(self.booster_path))
            self._booster_objective = _validate_booster_schema(mdl, UNCERTAINTY_FEATURE_NAMES, "EventUncertaintyEstimator")
            self._booster = mdl
        return self._booster

    def score(self, feats: np.ndarray) -> np.ndarray:
        arr = np.asarray(feats, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            self.last_telemetry = {"mode": self.mode, "used_booster": False, "fallback_reason": None, "n_rows": 0}
            return np.zeros((0,), dtype=np.float64)
        if arr.shape[1] != len(UNCERTAINTY_FEATURE_NAMES):
            raise ValueError(
                f"EventUncertaintyEstimator feature count mismatch: expected {len(UNCERTAINTY_FEATURE_NAMES)}, got {arr.shape[1]}"
            )

        if self.mode == "learned_lgbm_calibrated":
            mdl = self._ensure_booster()
            if mdl is not None:
                score_space = str(self.calibrator.get("score_space", "raw_margin")).lower()
                is_binary_obj = "binary" in self._booster_objective.lower()
                use_raw = bool(score_space == "raw_margin" or is_binary_obj)
                raw = np.asarray(mdl.predict(arr, raw_score=use_raw), dtype=np.float64)
                a = float(self.calibrator.get("platt_a", 1.0))
                b = float(self.calibrator.get("platt_b", 0.0))
                self.last_telemetry = {
                    "mode": self.mode,
                    "used_booster": True,
                    "fallback_reason": None,
                    "objective": self._booster_objective,
                    "score_space": "raw_margin" if use_raw else "prob",
                    "n_rows": int(arr.shape[0]),
                }
                return 1.0 / (1.0 + np.exp(-np.clip(a * raw + b, -20.0, 20.0)))
            fb_reason = "missing_or_unloaded_booster"
        else:
            fb_reason = None

        # idx: 0=seed_disagree, 3=center_std, 4=ent_s, 5=ent_e, 9=rel_dur, 10=dur_vs_k, 11=contrast, 12=ov_conf, 13=mid
        seed_d = arr[:, 0]
        c_std = arr[:, 3]
        ent = 0.5 * (arr[:, 4] + arr[:, 5])
        dur_k = np.clip(arr[:, 10] - 1.0, 0.0, 4.0) / 4.0
        neg_contrast = np.clip(-arr[:, 11], -2.0, 2.0) * 0.25 + 0.5
        ov = arr[:, 12]
        mid = arr[:, 13]

        self.last_telemetry = {
            "mode": self.mode,
            "used_booster": False,
            "fallback_reason": fb_reason,
            "objective": None,
            "score_space": "heuristic",
            "n_rows": int(arr.shape[0]),
        }
        if self.mode == "rule_based":
            raw_sc = 0.45 * seed_d + 0.20 * ent + 0.15 * dur_k + 0.10 * ov + 0.10 * mid
            return np.clip(raw_sc, 0.0, 1.0)

        # standardized_z: combines normalized dispersion within chain and absolute cues
        raw_sc = (
            0.40 * seed_d
            + 0.15 * np.clip(c_std * 5.0, 0.0, 1.0)
            + 0.15 * ent
            + 0.12 * dur_k
            + 0.10 * np.clip(neg_contrast, 0.0, 1.0)
            + 0.08 * ov
        )
        return np.clip(raw_sc, 0.0, 1.0)


def _asymmetric_boundary_around_peak(
    peak_idx: int,
    z_curve: np.ndarray,
    jumps: np.ndarray,
    le: np.ndarray,
    re: np.ndarray,
    dur: float,
    *,
    c_thresh: float = 0.45,
    min_dur_sec: float = 1.5,
    max_half_frac: float = 0.45,
) -> tuple[float, float]:
    """Expand left & right independently from `peak_idx` using similarity drop and change-points."""
    m = z_curve.size
    pk_val = float(z_curve[peak_idx])
    med = float(np.median(z_curve))
    thresh = med + float(c_thresh) * max(0.05, pk_val - med)
    max_half = max(min_dur_sec, max_half_frac * dur)
    pk_t = 0.5 * (float(le[peak_idx]) + float(re[peak_idx]))

    l_idx = peak_idx
    while l_idx > 0:
        if float(pk_t - le[l_idx - 1]) > max_half:
            break
        val_l = float(z_curve[l_idx - 1])
        # Strong visual jump + below threshold terminates expansion
        if val_l < thresh and (jumps[l_idx] > 0.75 or val_l < thresh - 0.15):
            break
        l_idx -= 1

    r_idx = peak_idx
    while r_idx + 1 < m:
        if float(re[r_idx + 1] - pk_t) > max_half:
            break
        val_r = float(z_curve[r_idx + 1])
        if val_r < thresh and (jumps[r_idx] > 0.75 or val_r < thresh - 0.15):
            break
        r_idx += 1

    s_out = max(0.0, float(le[l_idx]))
    e_out = min(dur, max(s_out + min_dur_sec, float(re[r_idx])))
    return round(s_out, 4), round(e_out, 4)


def compute_event_frame_ot_alignment(
    sim_matrix: np.ndarray,
    timestamps_sec: np.ndarray,
    duration_sec: float = 60.0,
    *,
    reg: float = 0.08,
    n_iters: int = 25,
    bg_penalty: float = 0.15,
    min_dur_sec: float = 1.5,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Unbalanced Sinkhorn OT alignment between `K` event clauses and `M` frames with dustbin background."""
    sim = np.asarray(sim_matrix, dtype=np.float64)
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] == 0 or sim.shape[1] == 0 or ts.size == 0:
        return np.zeros((0, 0), dtype=np.float64), []
    k_ev, m_v = sim.shape[0], min(sim.shape[1], ts.size)
    sim = sim[:, :m_v]
    ts = ts[:m_v]
    dur = max(1e-3, float(duration_sec))

    # Row-normalize similarities so scales across clauses/backbones are comparable
    mu = np.mean(sim, axis=1, keepdims=True)
    sd = np.maximum(1e-6, np.std(sim, axis=1, keepdims=True))
    z_sim = np.clip((sim - mu) / sd, -4.0, 4.0)
    # Soft positional prior prevents far-out duplicate swapping without locking order
    tau = np.clip(ts / dur, 0.0, 1.0)[None, :]
    pos_c = ((np.arange(k_ev, dtype=np.float64) + 0.5) / float(max(1, k_ev)))[:, None]
    affinity = z_sim - 0.15 * np.abs(tau - pos_c)

    # Append 1 dustbin background row so unaligned frames can drop cleanly
    bg_row = np.full((1, m_v), float(bg_penalty), dtype=np.float64)
    aug_aff = np.vstack([affinity, bg_row])
    K_mat = np.exp(np.clip((aug_aff - np.max(aug_aff, axis=0, keepdims=True)) / max(1e-3, float(reg)), -30.0, 0.0))

    col_target = np.full((m_v,), 1.0 / float(m_v), dtype=np.float64)
    # Relaxed marginal for events + larger sink for background dustbin
    ev_target = 0.70 / float(k_ev)
    row_target = np.concatenate([np.full((k_ev,), ev_target, dtype=np.float64), np.array([0.30], dtype=np.float64)])

    u = np.ones((k_ev + 1,), dtype=np.float64)
    v = np.ones((m_v,), dtype=np.float64)
    for _ in range(max(5, int(n_iters))):
        kv = np.maximum(1e-12, K_mat @ v)
        # Unbalanced damping exponent 0.65 allows natural duration variation across events
        u = (row_target / kv) ** 0.65
        ktu = np.maximum(1e-12, K_mat.T @ u)
        v = col_target / ktu

    plan_aug = (u[:, None] * K_mat) * v[None, :]
    plan = plan_aug[:k_ev, :]
    plan_sum = np.maximum(1e-12, np.sum(plan, axis=1, keepdims=True))
    plan_norm = plan / plan_sum

    le_list, re_list = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
    le = np.asarray(le_list, dtype=np.float64)
    re = np.asarray(re_list, dtype=np.float64)
    ot_spans: list[tuple[float, float]] = []
    for k in range(k_ev):
        pk = plan_norm[k]
        pk_idx = int(np.argmax(pk))
        thresh = max(0.35 * float(pk[pk_idx]), 0.5 / float(m_v))
        l_i, r_i = pk_idx, pk_idx
        while l_i > 0 and pk[l_i - 1] >= thresh:
            l_i -= 1
        while r_i + 1 < m_v and pk[r_i + 1] >= thresh:
            r_i += 1
        s_ot = max(0.0, float(le[l_i]))
        e_ot = min(dur, max(s_ot + min_dur_sec, float(re[r_i])))
        ot_spans.append((round(s_ot, 4), round(e_ot, 4)))
    return plan, ot_spans


def generate_event_span_candidates(
    *,
    event_idx: int,
    base_spans: np.ndarray,
    dense_curve: np.ndarray,
    frame_embeddings: np.ndarray | None,
    timestamps_sec: np.ndarray,
    duration_sec: float,
    p_start_row: np.ndarray | None = None,
    p_end_row: np.ndarray | None = None,
    seed_spans_event: np.ndarray | None = None,
    inside_prob_row: np.ndarray | None = None,
    ot_span: tuple[float, float] | None = None,
    mode: str = "full_selective",
    max_peaks: int = 5,
    min_dur_sec: float = 1.5,
    ot_telemetry_out: dict[str, Any] | None = None,
) -> list[tuple[float, float]]:
    """Generate candidate `(start_sec, end_sec)` spans using decoded PTS & Voronoi edges (candidate 0 = original)."""
    dur = max(1e-3, float(duration_sec))
    s0 = max(0.0, min(dur - min_dur_sec, float(base_spans[event_idx, 0])))
    e0 = min(dur, max(s0 + min_dur_sec, float(base_spans[event_idx, 1])))
    candidates: list[tuple[float, float]] = [(round(s0, 4), round(e0, 4))]

    ts = np.asarray(timestamps_sec, dtype=np.float64)
    curve = np.asarray(dense_curve, dtype=np.float64)
    m = min(ts.size, curve.size)
    if m < 4:
        return candidates
    ts = ts[:m]
    curve = curve[:m]
    le_list, re_list = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
    le = np.asarray(le_list, dtype=np.float64)
    re = np.asarray(re_list, dtype=np.float64)

    mu = float(np.mean(curve))
    sd = max(1e-6, float(np.std(curve)))
    z_raw = (curve - mu) / sd
    z_s3 = _smooth_1d(z_raw, 3)
    z_s7 = _smooth_1d(z_raw, 7)
    z_multi = 0.55 * z_s3 + 0.45 * z_s7
    jumps = compute_frame_change_points(frame_embeddings[:m] if frame_embeddings is not None else None, m)

    def _add(cand_s: float, cand_e: float) -> bool:
        cs = round(max(0.0, min(dur - min_dur_sec, cand_s)), 4)
        ce = round(min(dur, max(cs + min_dur_sec, cand_e)), 4)
        if all(_tiou_1d(cs, ce, os, oe) < 0.92 for os, oe in candidates):
            candidates.append((cs, ce))
            return True
        return False

    if mode == "duration_only":
        c0 = 0.5 * (s0 + e0)
        old_w = max(min_dur_sec, e0 - s0)
        for scale in (0.35, 0.5, 0.7):
            hw = 0.5 * scale * old_w
            if 2.0 * hw < min_dur_sec:
                continue
            cand_s = c0 - hw
            cand_e = c0 + hw
            if cand_s >= 0.0 and cand_e <= dur:
                _add(cand_s, cand_e)
        return candidates

    if mode == "asymmetric_boundary":
        c0 = 0.5 * (s0 + e0)
        pk_idx = int(np.argmin(np.abs(ts - c0)))
        for ct in (0.35, 0.50, 0.65):
            sa, ea = _asymmetric_boundary_around_peak(pk_idx, z_multi, jumps, le, re, dur, c_thresh=ct, min_dur_sec=min_dur_sec)
            _add(sa, ea)
        return candidates

    # center_reloc or full_selective: global PTS peak search across entire video
    peaks_idx = _top_separated_peaks(
        z_multi, ts, min_sep_sec=max(3.0, 0.04 * dur), max_peaks=max_peaks
    )
    if mode == "center_reloc":
        orig_w = min(dur, max(min_dur_sec, e0 - s0))
        for pid in peaks_idx:
            pt = float(ts[pid])
            cs = pt - 0.5 * orig_w
            ce = pt + 0.5 * orig_w
            if cs < 0.0:
                cs = 0.0
                ce = min(dur, orig_w)
            elif ce > dur:
                ce = dur
                cs = max(0.0, dur - orig_w)
            _add(cs, ce)
        return candidates

    # full_selective: peaks + asymmetric change-point boundaries + VPG mode span
    for pid in peaks_idx:
        for ct in (0.35, 0.55):
            sa, ea = _asymmetric_boundary_around_peak(pid, z_multi, jumps, le, re, dur, c_thresh=ct, min_dur_sec=min_dur_sec)
            _add(sa, ea)
        # Also include compact local window around strong peak for very short events
        pt = float(ts[pid])
        hw_short = max(2.0, min(6.0, 0.06 * dur))
        _add(pt - hw_short, pt + hw_short)

    if p_start_row is not None and p_end_row is not None and p_start_row.size == m and p_end_row.size == m:
        si = int(np.argmax(p_start_row))
        ei = int(np.argmax(p_end_row))
        if ei >= si:
            _add(float(le[si]), float(re[ei]))

    if mode == "vpg_multihyp":
        # 1. Per-seed hypotheses from VPG ensemble (rescues blurred multimodal averaging)
        if seed_spans_event is not None and np.asarray(seed_spans_event).ndim == 2:
            for row in np.asarray(seed_spans_event, dtype=np.float64):
                if row.size >= 2 and row[1] > row[0]:
                    _add(float(row[0]), float(row[1]))

        # 2. Joint (p_start x p_end) top-4 local mode pairs (breaks bimodal expectation collapse)
        if p_start_row is not None and p_end_row is not None and p_start_row.size == m and p_end_row.size == m:
            min_sep = max(2.0, 0.03 * dur)
            s_peaks = _top_separated_peaks(np.asarray(p_start_row, dtype=np.float64), ts, min_sep_sec=min_sep, max_peaks=4)
            e_peaks = _top_separated_peaks(np.asarray(p_end_row, dtype=np.float64), ts, min_sep_sec=min_sep, max_peaks=4)
            pair_cands: list[tuple[float, float, float]] = []
            for si in s_peaks:
                for ei in e_peaks:
                    if ei >= si:
                        sc_p = math.log(max(1e-8, float(p_start_row[si]))) + math.log(max(1e-8, float(p_end_row[ei])))
                        pair_cands.append((sc_p, float(le[si]), float(re[ei])))
            pair_cands.sort(key=lambda x: -x[0])
            for _, ps_t, pe_t in pair_cands[:6]:
                _add(ps_t, pe_t)

        # 3. Multi-threshold connected components of neural inside_prob_row
        if inside_prob_row is not None and inside_prob_row.size == m:
            ip = np.asarray(inside_prob_row, dtype=np.float64)
            for thr in (0.35, 0.50, 0.65):
                active = ip >= thr
                comps: list[tuple[float, float, float]] = []
                i_c = 0
                while i_c < m:
                    if not active[i_c]:
                        i_c += 1
                        continue
                    j_c = i_c
                    while j_c + 1 < m and active[j_c + 1]:
                        j_c += 1
                    mass = float(np.sum(ip[i_c : j_c + 1]))
                    comps.append((mass, float(le[i_c]), float(re[j_c])))
                    i_c = j_c + 1
                comps.sort(key=lambda x: -x[0])
                for _, cs_t, ce_t in comps[:2]:
                    _add(cs_t, ce_t)

        # 4. Optimal Transport span hypothesis if provided
        ot_received = bool(ot_span is not None and len(ot_span) >= 2 and ot_span[1] > ot_span[0])
        ot_added = False
        ot_cand_span: tuple[float, float] | None = None
        if ot_received:
            ot_added = _add(float(ot_span[0]), float(ot_span[1]))
            if ot_added:
                ot_cand_span = candidates[-1]
        if ot_telemetry_out is not None:
            ot_telemetry_out.update({
                "ot_span_received": ot_received,
                "ot_proposal_added": ot_added,
                "ot_candidate_span": ot_cand_span,
            })
    elif ot_telemetry_out is not None:
        ot_received = bool(ot_span is not None and len(ot_span) >= 2 and ot_span[1] > ot_span[0])
        ot_added = False
        ot_cand_span = None
        if ot_received and mode == "full_selective":
            ot_added = _add(float(ot_span[0]), float(ot_span[1]))
            if ot_added:
                ot_cand_span = candidates[-1]
        ot_telemetry_out.update({
            "ot_span_received": ot_received,
            "ot_proposal_added": ot_added,
            "ot_candidate_span": ot_cand_span,
        })

    # Also include asymmetric refinement from current VPG center
    c0_idx = int(np.argmin(np.abs(ts - 0.5 * (s0 + e0))))
    sa0, ea0 = _asymmetric_boundary_around_peak(c0_idx, z_multi, jumps, le, re, dur, c_thresh=0.50, min_dur_sec=min_dur_sec)
    _add(sa0, ea0)
    return candidates


def extract_debiased_candidate_features(
    *,
    cand_span: tuple[float, float],
    base_span: tuple[float, float],
    event_idx: int,
    k_events: int,
    event_uncertainty: float,
    dense_curve: np.ndarray,
    jumps: np.ndarray,
    timestamps_sec: np.ndarray,
    duration_sec: float,
    p_start_row: np.ndarray | None = None,
    p_end_row: np.ndarray | None = None,
    inside_prob_row: np.ndarray | None = None,
    ot_row: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 20d base-unbiased candidate features (no `is_original_vpg` / `iou_with_base` lock-in)."""
    dur = max(1e-3, float(duration_sec))
    cs, ce = float(cand_span[0]), float(cand_span[1])
    bs, be = float(base_span[0]), float(base_span[1])
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    curve = np.asarray(dense_curve, dtype=np.float64)
    m = min(ts.size, curve.size)
    if m == 0:
        return np.zeros((len(DEBIASED_CANDIDATE_FEATURE_NAMES),), dtype=np.float64)
    ts = ts[:m]
    curve = curve[:m]
    mu = float(np.mean(curve))
    sd = max(1e-6, float(np.std(curve)))
    zc = (curve - mu) / sd

    in_m = (ts >= cs - 0.25) & (ts <= ce + 0.25)
    if not np.any(in_m):
        in_m[int(np.argmin(np.abs(ts - 0.5 * (cs + ce))))] = True
    in_vals = zc[in_m]
    out_vals = zc[~in_m] if np.any(~in_m) else in_vals

    sim_mean = float(np.mean(in_vals))
    sim_max = float(np.max(in_vals))
    sim_p75 = float(np.percentile(in_vals, 75))
    sim_contrast = sim_mean - float(np.mean(out_vals))

    margin = max(2.0, min(8.0, 0.25 * (ce - cs)))
    l_flank = (ts >= cs - margin) & (ts < cs)
    r_flank = (ts > ce) & (ts <= ce + margin)
    l_contrast = sim_mean - (float(np.mean(zc[l_flank])) if np.any(l_flank) else float(np.mean(out_vals)))
    r_contrast = sim_mean - (float(np.mean(zc[r_flank])) if np.any(r_flank) else float(np.mean(out_vals)))

    l_idx = int(np.argmin(np.abs(ts - cs)))
    r_idx = int(np.argmin(np.abs(ts - ce)))
    l_jump = float(jumps[l_idx]) if l_idx < jumps.size else 0.0
    r_jump = float(jumps[r_idx]) if r_idx < jumps.size else 0.0

    p_s_mass = float(np.sum(p_start_row[max(0, l_idx - 2) : min(m, l_idx + 3)])) if (p_start_row is not None and p_start_row.size == m) else 0.0
    p_e_mass = float(np.sum(p_end_row[max(0, r_idx - 2) : min(m, r_idx + 3)])) if (p_end_row is not None and p_end_row.size == m) else 0.0

    if inside_prob_row is not None and inside_prob_row.size == m:
        ip = np.asarray(inside_prob_row, dtype=np.float64)
        ip_in = float(np.mean(ip[in_m]))
        ip_out = float(np.mean(ip[~in_m])) if np.any(~in_m) else ip_in
        ip_contrast = ip_in - ip_out
    else:
        ip_in, ip_contrast = 0.0, 0.0

    if ot_row is not None and ot_row.size == m:
        ot_tot = max(1e-8, float(np.sum(ot_row)))
        ot_ratio = float(np.sum(ot_row[in_m])) / ot_tot
    else:
        ot_ratio = 0.0

    c_shift = abs(0.5 * (cs + ce) - 0.5 * (bs + be)) / dur
    rel_dur = max(1e-4, ce - cs) / dur
    dur_vs_k = rel_dur * float(max(1, k_events))
    norm_c = (0.5 * (cs + ce)) / dur
    chain_pos = float(event_idx) / float(max(1, k_events - 1)) if k_events > 1 else 0.5

    return np.array([
        sim_mean,
        sim_max,
        sim_p75,
        sim_contrast,
        l_contrast,
        r_contrast,
        l_jump,
        r_jump,
        p_s_mass,
        p_e_mass,
        ip_in,
        ip_contrast,
        ot_ratio,
        c_shift,
        rel_dur,
        dur_vs_k,
        norm_c,
        abs(norm_c - chain_pos),
        float(event_uncertainty),
        float(k_events),
    ], dtype=np.float64)


def extract_candidate_span_features(
    *,
    cand_span: tuple[float, float],
    base_span: tuple[float, float],
    event_idx: int,
    k_events: int,
    event_uncertainty: float,
    dense_curve: np.ndarray,
    jumps: np.ndarray,
    timestamps_sec: np.ndarray,
    duration_sec: float,
    p_start_row: np.ndarray | None = None,
    p_end_row: np.ndarray | None = None,
    is_original: bool = False,
) -> np.ndarray:
    """Extract inference-time quality features for one candidate span `(s, e)`."""
    dur = max(1e-3, float(duration_sec))
    cs, ce = float(cand_span[0]), float(cand_span[1])
    bs, be = float(base_span[0]), float(base_span[1])
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    curve = np.asarray(dense_curve, dtype=np.float64)
    m = min(ts.size, curve.size)
    if m == 0:
        return np.zeros((len(CANDIDATE_FEATURE_NAMES),), dtype=np.float64)
    ts = ts[:m]
    curve = curve[:m]
    mu = float(np.mean(curve))
    sd = max(1e-6, float(np.std(curve)))
    zc = (curve - mu) / sd

    in_m = (ts >= cs - 0.25) & (ts <= ce + 0.25)
    if not np.any(in_m):
        in_m[int(np.argmin(np.abs(ts - 0.5 * (cs + ce))))] = True
    in_vals = zc[in_m]
    out_vals = zc[~in_m] if np.any(~in_m) else in_vals

    sim_mean = float(np.mean(in_vals))
    sim_max = float(np.max(in_vals))
    sim_p75 = float(np.percentile(in_vals, 75))
    sim_contrast = sim_mean - float(np.mean(out_vals))

    # Immediate left/right flank contrast
    margin = max(2.0, min(8.0, 0.25 * (ce - cs)))
    l_flank = (ts >= cs - margin) & (ts < cs)
    r_flank = (ts > ce) & (ts <= ce + margin)
    l_contrast = sim_mean - (float(np.mean(zc[l_flank])) if np.any(l_flank) else float(np.mean(out_vals)))
    r_contrast = sim_mean - (float(np.mean(zc[r_flank])) if np.any(r_flank) else float(np.mean(out_vals)))

    l_idx = int(np.argmin(np.abs(ts - cs)))
    r_idx = int(np.argmin(np.abs(ts - ce)))
    l_jump = float(jumps[l_idx]) if l_idx < jumps.size else 0.0
    r_jump = float(jumps[r_idx]) if r_idx < jumps.size else 0.0

    p_s_mass = float(np.sum(p_start_row[max(0, l_idx - 2) : min(m, l_idx + 3)])) if (p_start_row is not None and p_start_row.size == m) else 0.0
    p_e_mass = float(np.sum(p_end_row[max(0, r_idx - 2) : min(m, r_idx + 3)])) if (p_end_row is not None and p_end_row.size == m) else 0.0

    iou_base = _tiou_1d(cs, ce, bs, be)
    c_shift = abs(0.5 * (cs + ce) - 0.5 * (bs + be)) / dur
    rel_dur = max(1e-4, ce - cs) / dur
    dur_vs_k = rel_dur * float(max(1, k_events))
    norm_c = (0.5 * (cs + ce)) / dur
    chain_pos = float(event_idx) / float(max(1, k_events - 1)) if k_events > 1 else 0.5

    return np.array([
        sim_mean,
        sim_max,
        sim_p75,
        sim_contrast,
        l_contrast,
        r_contrast,
        l_jump,
        r_jump,
        p_s_mass,
        p_e_mass,
        iou_base,
        c_shift,
        rel_dur,
        dur_vs_k,
        norm_c,
        abs(norm_c - chain_pos),
        float(event_uncertainty),
        1.0 if is_original else 0.0,
        float(k_events),
    ], dtype=np.float64)


class CandidateSpanQualityScorer:
    """Score candidate `(start, end)` spans via training-free composite or clean-trained LightGBM."""

    def __init__(
        self,
        *,
        mode: str = "training_free",
        booster_path: str | Path | None = None,
        feature_schema: str = "legacy",
    ) -> None:
        self.mode = str(mode)
        self.booster_path = Path(booster_path) if booster_path else None
        self.feature_schema = str(feature_schema)
        self._expected_features = (
            DEBIASED_CANDIDATE_FEATURE_NAMES if self.feature_schema == "debiased" else CANDIDATE_FEATURE_NAMES
        )
        self._booster: Any = None
        self._booster_objective: str = ""
        self.last_telemetry: dict[str, Any] = {}

    def _ensure_booster(self) -> Any:
        if self._booster is None and self.booster_path and self.booster_path.is_file():
            import lightgbm as lgb
            mdl = lgb.Booster(model_file=str(self.booster_path))
            self._booster_objective = _validate_booster_schema(mdl, self._expected_features, "CandidateSpanQualityScorer")
            self._booster = mdl
        return self._booster

    def score_batch(self, cand_feats: np.ndarray) -> np.ndarray:
        arr = np.asarray(cand_feats, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            self.last_telemetry = {"mode": self.mode, "used_booster": False, "fallback_reason": None, "n_rows": 0}
            return np.zeros((0,), dtype=np.float64)
        if arr.shape[1] != len(self._expected_features):
            raise ValueError(
                f"CandidateSpanQualityScorer feature count mismatch: expected {len(self._expected_features)}, got {arr.shape[1]}"
            )
        if self.mode == "learned_lgbm":
            mdl = self._ensure_booster()
            if mdl is not None:
                self.last_telemetry = {
                    "mode": self.mode,
                    "used_booster": True,
                    "fallback_reason": None,
                    "objective": self._booster_objective,
                    "feature_schema": self.feature_schema,
                    "n_rows": int(arr.shape[0]),
                }
                preds = np.asarray(mdl.predict(arr), dtype=np.float64)
                if "lambdarank" in self._booster_objective.lower():
                    return 1.0 / (1.0 + np.exp(-np.clip(preds, -10.0, 10.0)))
                return np.clip(preds, 0.0, 1.0)
            fb_reason = "missing_or_unloaded_booster"
        else:
            fb_reason = None

        self.last_telemetry = {
            "mode": self.mode,
            "used_booster": False,
            "fallback_reason": fb_reason,
            "objective": None,
            "feature_schema": self.feature_schema,
            "n_rows": int(arr.shape[0]),
        }
        # Training-free expected-tIoU proxy (normalized to ~[0, 1])
        sim_sig = 1.0 / (1.0 + np.exp(-np.clip(0.55 * arr[:, 0] + 0.45 * arr[:, 3], -10.0, 10.0)))
        edge_sig = 1.0 / (1.0 + np.exp(-np.clip(0.35 * (arr[:, 4] + arr[:, 5]) + 0.15 * (arr[:, 6] + arr[:, 7]), -10.0, 10.0)))
        p_mass = np.clip(0.5 * (arr[:, 8] + arr[:, 9]), 0.0, 1.0)
        if self.feature_schema == "debiased":
            ip_sig = np.clip(arr[:, 10] + 0.5 * arr[:, 11], 0.0, 1.0)
            dur_pen = np.clip(arr[:, 15] - 1.6, 0.0, 3.0) * 0.12
            raw = 0.35 * sim_sig + 0.25 * edge_sig + 0.20 * p_mass + 0.20 * ip_sig - dur_pen
        else:
            dur_pen = np.clip(arr[:, 13] - 1.6, 0.0, 3.0) * 0.12
            raw = 0.42 * sim_sig + 0.28 * edge_sig + 0.15 * p_mass + 0.15 * arr[:, 10] - dur_pen
        return np.clip(raw, 0.0, 1.0)


def select_events_to_refine(
    uncertainties: Sequence[float] | np.ndarray,
    *,
    max_events_to_refine: int,
    uncertainty_thresh: float,
    budget_strategy: str = "fixed",
    budget_alpha: float = 0.5,
    uncertainty_mass_target: float = 1.5,
) -> list[int]:
    """Select events >= `uncertainty_thresh` under fixed or adaptive budget with deterministic tie-breaking."""
    budget = int(max_events_to_refine)
    if budget <= 0:
        return []
    k_ev = len(uncertainties)
    strat = str(budget_strategy or "fixed").strip().lower()
    if strat == "proportional":
        eff_budget = min(budget, max(1, int(math.ceil(float(budget_alpha) * float(k_ev)))))
    else:
        eff_budget = budget

    thresh = float(uncertainty_thresh)
    eligible: list[tuple[float, int]] = []
    for idx, val_raw in enumerate(uncertainties):
        val = float(val_raw)
        if math.isfinite(val) and val >= thresh:
            eligible.append((-val, idx))
    eligible.sort()

    if strat == "uncertainty_mass":
        chosen: list[int] = []
        acc_mass = 0.0
        target = float(uncertainty_mass_target)
        for neg_val, idx in eligible[:eff_budget]:
            chosen.append(idx)
            acc_mass += -neg_val
            if acc_mass >= target:
                break
        return chosen
    return [idx for _, idx in eligible[:eff_budget]]


def _normalize_dp_relation(rel: Any, idx: int, has_explicit_rels: bool) -> str:
    if idx == 0:
        return "start"
    if not has_explicit_rels:
        return "before"
    if rel is None:
        return "unknown"
    r = str(rel).strip().lower()
    if r in ("before", "after", "simultaneous", "unknown"):
        return r
    return "unknown"


def decode_multicandidate_chain_dp(
    candidates_per_event: Sequence[Sequence[tuple[float, float]]],
    qualities_per_event: Sequence[Sequence[float]],
    *,
    relations_to_prev: Sequence[str] | None = None,
    uncertainties: np.ndarray | Sequence[float] | None = None,
    duration_sec: float = 60.0,
    delta_accept: float = 0.06,
    anchor_weight: float = 0.20,
    order_tol_sec: float = 0.5,
    strict_overlap_penalty: float = 0.0,
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Exact `O(K * C^2)` adjacent-pair (Markov order-1) DP respecting `before`, `after`, `simultaneous`, `unknown`.

    Note: optimizes adjacent `(k-1, k)` transition constraints exactly; does not claim global optimality
    over arbitrary non-adjacent constraint graphs.
    """
    k_ev = len(candidates_per_event)
    if k_ev == 0:
        return [], {"applied": False, "n_relocated": 0}
    dur = max(1e-3, float(duration_sec))
    has_rels = relations_to_prev is not None
    rels = [
        _normalize_dp_relation(
            relations_to_prev[i] if (has_rels and i < len(relations_to_prev)) else None,
            i,
            has_rels,
        )
        for i in range(k_ev)
    ]
    uncs = np.asarray(uncertainties, dtype=np.float64) if uncertainties is not None else np.full((k_ev,), 0.5, dtype=np.float64)

    unary: list[np.ndarray] = []
    for k in range(k_ev):
        qs = np.asarray(qualities_per_event[k], dtype=np.float64)
        u_k = float(np.clip(uncs[k], 0.0, 1.0)) if k < uncs.size else 0.5
        u_arr = qs.copy()
        if u_arr.size > 0:
            # Anchor candidate 0 proportionally to model certainty (1 - u_k), plus conservative delta gate
            u_arr[0] += float(anchor_weight) * (1.0 - u_k) + float(delta_accept)
        unary.append(u_arr)

    dp: list[np.ndarray] = [unary[0].copy()]
    back: list[np.ndarray] = [np.zeros((len(candidates_per_event[0]),), dtype=np.int64)]

    for k in range(1, k_ev):
        c_prev_n = len(candidates_per_event[k - 1])
        c_curr_n = len(candidates_per_event[k])
        dp_k = np.full((c_curr_n,), -1e9, dtype=np.float64)
        bp_k = np.zeros((c_curr_n,), dtype=np.int64)
        rel = rels[k]

        for j in range(c_curr_n):
            sj, ej = candidates_per_event[k][j]
            best_sc = -1e18
            best_i = 0
            for i in range(c_prev_n):
                si, ei = candidates_per_event[k - 1][i]
                trans = 0.0
                if rel == "before":
                    # Canonical: E_{k-1} precedes E_k (si <= sj and ei <= ej)
                    if si > sj + order_tol_sec or ei > ej + order_tol_sec:
                        viol = (max(0.0, si - sj) + max(0.0, ei - ej)) / dur
                        trans -= 2.5 + 3.0 * viol
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.75:
                        trans -= 1.2 * (ov_iou - 0.75)
                    elif ei > sj:
                        if float(strict_overlap_penalty) > 0.0:
                            trans -= float(strict_overlap_penalty) * min(1.0, (ei - sj) / max(1.0, min(ei - si, ej - sj)))
                        min_d = max(1e-3, min(ei - si, ej - sj))
                        ov_frac = (min(ei, ej) - max(si, sj)) / min_d
                        if ov_frac > 0.45:
                            trans -= 0.25 * (ov_frac - 0.45)
                elif rel == "after":
                    # Canonical: E_{k-1} happens after E_k (sj <= si and ej <= ei)
                    if sj > si + order_tol_sec or ej > ei + order_tol_sec:
                        viol = (max(0.0, sj - si) + max(0.0, ej - ei)) / dur
                        trans -= 2.5 + 3.0 * viol
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.75:
                        trans -= 1.2 * (ov_iou - 0.75)
                    elif ej > si:
                        if float(strict_overlap_penalty) > 0.0:
                            trans -= float(strict_overlap_penalty) * min(1.0, (ej - si) / max(1.0, min(ei - si, ej - sj)))
                        min_d = max(1e-3, min(ei - si, ej - sj))
                        ov_frac = (min(ei, ej) - max(si, sj)) / min_d
                        if ov_frac > 0.45:
                            trans -= 0.25 * (ov_frac - 0.45)
                elif rel == "simultaneous":
                    ov_inter = max(0.0, min(ei, ej) - max(si, sj))
                    if ov_inter > 0.0:
                        trans += 0.15
                else:
                    # unknown: mild duplicate penalty only, never assume before/after
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.85:
                        trans -= 0.6 * (ov_iou - 0.85)

                tot = float(dp[k - 1][i]) + trans + float(unary[k][j])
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

    chosen = [candidates_per_event[k][idxs[k]] for k in range(k_ev)]
    n_reloc = sum(1 for c_idx in idxs if c_idx != 0)
    return chosen, {
        "applied": n_reloc > 0,
        "n_relocated": int(n_reloc),
        "chosen_indices": idxs,
    }


def selective_relocalize_chain(
    *,
    base_spans: np.ndarray,
    dense_curve: np.ndarray,
    frame_embeddings: np.ndarray | None,
    timestamps_sec: np.ndarray,
    duration_sec: float,
    relations_to_prev: Sequence[str] | None = None,
    seed_spans: np.ndarray | None = None,
    p_start_global: np.ndarray | None = None,
    p_end_global: np.ndarray | None = None,
    inside_probs: np.ndarray | None = None,
    backbone_curves: Mapping[str, np.ndarray] | None = None,
    uncertainty_estimator: EventUncertaintyEstimator | None = None,
    candidate_scorer: CandidateSpanQualityScorer | None = None,
    mode: str = "full_selective",
    max_events_to_refine: int = 2,
    uncertainty_thresh: float = 0.35,
    delta_accept: float = 0.06,
    anchor_weight: float = 0.20,
    use_chain_dp: bool = True,
    return_candidates: bool = False,
    budget_strategy: str = "fixed",
    budget_alpha: float = 0.5,
    uncertainty_mass_target: float = 1.5,
    strict_overlap_penalty: float = 0.0,
    use_ot_candidates: bool = False,
    use_ot_features: bool | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run Uncertainty-Guided Selective Temporal Re-localization on one predicted event chain."""
    spans = np.asarray(base_spans, dtype=np.float64).copy()
    k_ev = int(spans.shape[0]) if spans.ndim == 2 else 0
    if k_ev == 0:
        return spans, {"applied": False, "reason": "empty"}
    dur = max(1e-3, float(duration_sec))
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    curves = np.asarray(dense_curve, dtype=np.float64)
    if curves.ndim == 1:
        curves = np.repeat(curves[None, :], k_ev, axis=0)
    m = min(ts.size, curves.shape[1])
    if m < 4:
        return spans, {"applied": False, "reason": "too_few_frames"}

    u_est = uncertainty_estimator or EventUncertaintyEstimator(mode="standardized_z")
    c_scorer = candidate_scorer or CandidateSpanQualityScorer(mode="training_free")
    eff_use_ot_candidates = bool(use_ot_candidates)
    use_debiased = getattr(c_scorer, "feature_schema", "legacy") == "debiased"
    eff_use_ot_features = bool(use_debiased) if use_ot_features is None else bool(use_ot_features)

    u_feats = extract_event_uncertainty_features(
        base_spans=spans,
        dense_curve=curves[:, :m],
        timestamps_sec=ts[:m],
        duration_sec=dur,
        relations_to_prev=relations_to_prev,
        seed_spans=seed_spans,
        p_start_global=p_start_global[:, :m] if p_start_global is not None else None,
        p_end_global=p_end_global[:, :m] if p_end_global is not None else None,
        backbone_curves=backbone_curves,
    )
    unc = u_est.score(u_feats)

    selected_indices = set(
        select_events_to_refine(
            unc,
            max_events_to_refine=max_events_to_refine,
            uncertainty_thresh=uncertainty_thresh,
            budget_strategy=budget_strategy,
            budget_alpha=budget_alpha,
            uncertainty_mass_target=uncertainty_mass_target,
        )
    )

    if not selected_indices:
        return np.round(spans, 4), {
            "applied": False,
            "reason": "no_selected_events" if int(max_events_to_refine) <= 0 else "all_events_confident",
            "selected_indices": [],
            "boundary_clipped_count": 0,
            "uncertainties": [round(float(x), 4) for x in unc.tolist()],
            "uncertainty_telemetry": dict(getattr(u_est, "last_telemetry", {})),
            "ot_telemetry": {
                "use_ot_candidates": eff_use_ot_candidates,
                "use_ot_features": eff_use_ot_features,
                "ot_generator_calls": 0,
                "ot_unique_proposals_added": 0,
                "ot_proposals_selected": 0,
                "prediction_changed": False,
                "ot_prediction_changed": False,
            },
        }

    jumps = compute_frame_change_points(frame_embeddings[:m] if frame_embeddings is not None else None, m)
    ot_plan, ot_spans = (
        compute_event_frame_ot_alignment(curves[:, :m], ts[:m], duration_sec=dur)
        if (eff_use_ot_candidates or eff_use_ot_features)
        else (None, [])
    )
    cands_all: list[list[tuple[float, float]]] = []
    quals_all: list[list[float]] = []
    ot_generator_calls = 0
    ot_unique_added = 0
    ot_added_span_by_ev: dict[int, tuple[float, float]] = {}

    for k in range(k_ev):
        s0 = max(0.0, float(spans[k, 0]))
        e0 = min(dur, max(s0 + 0.5, float(spans[k, 1])))
        ps_row = p_start_global[k, :m] if (p_start_global is not None and k < len(p_start_global)) else None
        pe_row = p_end_global[k, :m] if (p_end_global is not None and k < len(p_end_global)) else None
        ip_row = inside_probs[k, :m] if (inside_probs is not None and k < len(inside_probs)) else None
        seed_ev = seed_spans[:, k, :] if (seed_spans is not None and np.asarray(seed_spans).ndim == 3 and k < seed_spans.shape[1]) else None
        ot_sp = ot_spans[k] if k < len(ot_spans) else None
        ot_r = ot_plan[k, :m] if (ot_plan is not None and k < len(ot_plan)) else None
        if k in selected_indices:
            gen_ot_tel: dict[str, Any] = {}
            cands_k = generate_event_span_candidates(
                event_idx=k,
                base_spans=spans,
                dense_curve=curves[k, :m],
                frame_embeddings=frame_embeddings,
                timestamps_sec=ts[:m],
                duration_sec=dur,
                p_start_row=ps_row,
                p_end_row=pe_row,
                seed_spans_event=seed_ev,
                inside_prob_row=ip_row,
                ot_span=ot_sp if eff_use_ot_candidates else None,
                mode=mode,
                ot_telemetry_out=gen_ot_tel,
            )
            if eff_use_ot_candidates and gen_ot_tel.get("ot_span_received"):
                ot_generator_calls += 1
            if gen_ot_tel.get("ot_proposal_added") and gen_ot_tel.get("ot_candidate_span") is not None:
                ot_unique_added += 1
                ot_added_span_by_ev[k] = gen_ot_tel["ot_candidate_span"]
        else:
            cands_k = [(round(s0, 4), round(e0, 4))]

        if use_debiased:
            f_mat = np.stack([
                extract_debiased_candidate_features(
                    cand_span=c_span,
                    base_span=(s0, e0),
                    event_idx=k,
                    k_events=k_ev,
                    event_uncertainty=float(unc[k]),
                    dense_curve=curves[k, :m],
                    jumps=jumps,
                    timestamps_sec=ts[:m],
                    duration_sec=dur,
                    p_start_row=ps_row,
                    p_end_row=pe_row,
                    inside_prob_row=ip_row,
                    ot_row=ot_r if eff_use_ot_features else None,
                )
                for c_span in cands_k
            ], axis=0)
        else:
            f_mat = np.stack([
                extract_candidate_span_features(
                    cand_span=c_span,
                    base_span=(s0, e0),
                    event_idx=k,
                    k_events=k_ev,
                    event_uncertainty=float(unc[k]),
                    dense_curve=curves[k, :m],
                    jumps=jumps,
                    timestamps_sec=ts[:m],
                    duration_sec=dur,
                    p_start_row=ps_row,
                    p_end_row=pe_row,
                    is_original=(ci == 0),
                )
                for ci, c_span in enumerate(cands_k)
            ], axis=0)
        q_k = c_scorer.score_batch(f_mat).tolist()
        cands_all.append(cands_k)
        quals_all.append(q_k)

    boundary_clipped_count = 0
    if use_chain_dp:
        chosen, dp_meta = decode_multicandidate_chain_dp(
            cands_all,
            quals_all,
            relations_to_prev=relations_to_prev,
            uncertainties=unc,
            duration_sec=dur,
            delta_accept=delta_accept,
            anchor_weight=anchor_weight,
            strict_overlap_penalty=strict_overlap_penalty,
        )
        out = np.asarray(chosen, dtype=np.float64)
        n_reloc = int(dp_meta["n_relocated"])
        if n_reloc == 0:
            out = spans.copy()
    else:
        out = spans.copy()
        n_reloc = 0
        for k in selected_indices:
            q0 = quals_all[k][0]
            best_idx = int(np.argmax(quals_all[k]))
            if best_idx > 0 and quals_all[k][best_idx] >= q0 + float(delta_accept):
                cs_new, ce_new = cands_all[k][best_idx]
                out[k, 0], out[k, 1] = cs_new, ce_new
                n_reloc += 1
                if mode == "center_reloc" and (cs_new <= 1e-4 or ce_new >= dur - 1e-4):
                    boundary_clipped_count += 1
        if n_reloc > 0 and mode not in ("duration_only", "center_reloc"):
            out = enforce_monotonic_start_order(out, dur, relations_to_prev=relations_to_prev)

    ot_selected_count = 0
    for k_idx, ot_cand in ot_added_span_by_ev.items():
        if abs(float(out[k_idx, 0]) - float(ot_cand[0])) <= 1e-3 and abs(float(out[k_idx, 1]) - float(ot_cand[1])) <= 1e-3:
            ot_selected_count += 1
    pred_changed = bool(n_reloc > 0 and np.any(np.abs(out - spans) > 1e-4))

    out_meta: dict[str, Any] = {
        "applied": n_reloc > 0,
        "n_relocated": n_reloc,
        "selected_indices": sorted(selected_indices),
        "boundary_clipped_count": int(boundary_clipped_count),
        "uncertainties": [round(float(x), 4) for x in unc.tolist()],
        "uncertainty_telemetry": dict(getattr(u_est, "last_telemetry", {})),
        "scorer_telemetry": dict(getattr(c_scorer, "last_telemetry", {})),
        "ot_telemetry": {
            "use_ot_candidates": eff_use_ot_candidates,
            "use_ot_features": eff_use_ot_features,
            "ot_generator_calls": int(ot_generator_calls),
            "ot_unique_proposals_added": int(ot_unique_added),
            "ot_proposals_selected": int(ot_selected_count),
            "prediction_changed": pred_changed,
            "ot_prediction_changed": bool(ot_selected_count > 0 and pred_changed),
        },
    }
    if return_candidates:
        out_meta["cands_all"] = cands_all
    return np.round(out, 4), out_meta
