"""Train clean-split Event Uncertainty & Candidate Span Quality models strictly on `train_clean`.

Zero Leakage & 2-Stage Source-Group Cross-Fitting (P0-02, P0-03):
- Trains ONLY on `train_clean` (2,400 captions, 0 overlap with Tune/Valid-Confirm/Test/fresh_test).
- Stage 1 trains 5-fold group-disjoint LightGBM uncertainty models with inner-fold Platt calibration
  on `raw_score=True` logits to produce 100% out-of-fold calibrated uncertainty predictions.
- Stage 2 populates `CandidateSpanQualityScorer`'s `event_uncertainty` column using Stage-1 OOF
  predictions (exact serving contract) and trains on the identical 5-fold group partition.
- Writes outputs to new immutable directories (default `work/experiments/phase2_models_20261214`
  and `work/experiments/phase2_uncertainty_20261214`) and evaluates Before/After calibration & drift.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import compute_tiou
from videntra.localization.selective_relocalization import (
    CANDIDATE_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    UNCERTAINTY_FEATURE_NAMES,
    CandidateSpanQualityScorer,
    EventUncertaintyEstimator,
    candidate_feature_schema_sha256,
    compute_frame_change_points,
    extract_candidate_span_features,
    extract_event_uncertainty_features,
    generate_event_span_candidates,
    uncertainty_feature_schema_sha256,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.query.rules import decompose_query_event_chain
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
TRAIN_MANIFEST = ROOT / "splits/train_clean_manifest.json"
TUNE_MANIFEST = ROOT / "splits/tune_manifest.json"
DEFAULT_AUDIT_JSON = Path("work/experiments/review_20261214/auto.json")
LEGACY_MODEL_DIR = Path("work/experiments/phase4_models_20261213")
DEFAULT_MODEL_DIR = Path("work/experiments/phase2_models_20261214")
DEFAULT_UNC_OUT = Path("work/experiments/phase2_uncertainty_20261214")


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_train_clean_datasets(seed: int = 20261213) -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    rng = np.random.default_rng(seed)
    helper = UnifiedMultimodalSearchPipeline(lazy_load=True, device="cuda", rules_only=True)
    mb_train = helper._load_mb_store_from_dir(ROOT / "features/train_clean")
    grounder = JointVPGTransformerGrounder.from_dir(ROOT / "vpg_sota_v4/rl", device="cuda")

    manifest = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    records = [r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
    tmap = mb_train["tmap"]
    norm_tmap = mb_train["norm_tmap"]
    norm_fn = mb_train["norm_fn"]
    tvecs = mb_train["tvecs"]
    fdata = mb_train["frame_data"]

    u_rows: list[np.ndarray] = []
    u_labels: list[float] = []
    u_groups: list[str] = []

    c_rows: list[np.ndarray] = []
    c_labels: list[float] = []
    c_groups: list[str] = []
    c_u_indices: list[int] = []

    for idx_r, r in enumerate(records):
        vid = str(r["video_id"])
        fkey = f"full::{vid}" if f"full::{vid}" in fdata else vid
        if fkey not in fdata:
            continue
        fd = fdata[fkey]
        evs = list(r["events"])
        if len(evs) < 2:
            continue
        etxts = [str(ev["text"]).strip() for ev in evs]
        t_idxs = []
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

        # Include both 3-BB and 1-BB (sig400) views for generalization to auto & online
        bb_views = [("pe_bigg", "pe_l", "sig400")]
        if rng.random() < 0.5:
            bb_views.append(("sig400",))

        for bbs in bb_views:
            f_embs = {b: np.asarray(fd[b], dtype=np.float32) for b in bbs if b in fd}
            cl_embs = {b: np.asarray(tvecs[b][t_idxs], dtype=np.float32) for b in bbs if b in tvecs}
            if len(f_embs) != len(bbs):
                continue

            res, _ = grounder.localize_with_score(
                ts, dur, f_embs, cl_embs,
                clause_ids=cids, clause_texts=etxts, relations_to_prev=rels,
            )
            sigs = grounder.last_event_signals or {}
            base_spans = np.array([[sp.start_sec, sp.end_sec] for sp in res.spans], dtype=np.float64)

            bb_curves: dict[str, np.ndarray] = {}
            sim_sum = None
            for b in bbs:
                fe = f_embs[b] / np.maximum(1e-6, np.linalg.norm(f_embs[b], axis=-1, keepdims=True))
                ce = cl_embs[b] / np.maximum(1e-6, np.linalg.norm(cl_embs[b], axis=-1, keepdims=True))
                sb = (ce @ fe.T).astype(np.float64)
                bb_curves[b] = sb
                sim_sum = sb if sim_sum is None else (sim_sum + sb)
            dense_curve = sim_sum / float(len(bbs))
            f_mean = f_embs["sig400"]

            u_mat = extract_event_uncertainty_features(
                base_spans=base_spans,
                dense_curve=dense_curve,
                timestamps_sec=ts,
                duration_sec=dur,
                relations_to_prev=rels,
                seed_spans=sigs.get("seed_spans"),
                p_start_global=sigs.get("p_start_global"),
                p_end_global=sigs.get("p_end_global"),
                backbone_curves=bb_curves,
            )
            jumps = compute_frame_change_points(f_mean, len(ts))
            ps_mat = sigs.get("p_start_global")
            pe_mat = sigs.get("p_end_global")
            k_ev = len(evs)

            for k, ev in enumerate(evs):
                gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
                bs, be = float(base_spans[k, 0]), float(base_spans[k, 1])
                base_tiou = compute_tiou(bs, be, gs, ge)
                u_idx = len(u_rows)
                u_rows.append(u_mat[k])
                u_labels.append(1.0 if base_tiou < 0.5 else 0.0)
                u_groups.append(sgid)

                if base_tiou < 0.65 or rng.random() < 0.35:
                    ps_r = ps_mat[k] if ps_mat is not None else None
                    pe_r = pe_mat[k] if pe_mat is not None else None
                    cands = generate_event_span_candidates(
                        event_idx=k,
                        base_spans=base_spans,
                        dense_curve=dense_curve[k],
                        frame_embeddings=f_mean,
                        timestamps_sec=ts,
                        duration_sec=dur,
                        p_start_row=ps_r,
                        p_end_row=pe_r,
                        mode="full_selective",
                    )
                    for ci, cs_span in enumerate(cands):
                        # Placeholder 0.0 for event_uncertainty; filled with 100% OOF Stage-1 probability below
                        cf = extract_candidate_span_features(
                            cand_span=cs_span,
                            base_span=(bs, be),
                            event_idx=k,
                            k_events=k_ev,
                            event_uncertainty=0.0,
                            dense_curve=dense_curve[k],
                            jumps=jumps,
                            timestamps_sec=ts,
                            duration_sec=dur,
                            p_start_row=ps_r,
                            p_end_row=pe_r,
                            is_original=(ci == 0),
                        )
                        c_rows.append(cf)
                        c_labels.append(compute_tiou(cs_span[0], cs_span[1], gs, ge))
                        c_groups.append(sgid)
                        c_u_indices.append(u_idx)

        if (idx_r + 1) % 400 == 0:
            print(f"  [train_clean feature build] {idx_r + 1}/{len(records)} | u_rows={len(u_rows)} c_rows={len(c_rows)}", flush=True)

    del grounder
    torch.cuda.empty_cache()
    return (
        np.asarray(u_rows, dtype=np.float64),
        np.asarray(u_labels, dtype=np.float64),
        np.asarray(u_groups),
        np.asarray(c_rows, dtype=np.float64),
        np.asarray(c_labels, dtype=np.float64),
        np.asarray(c_groups),
        np.asarray(c_u_indices, dtype=np.int64),
    )


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1, dtype=np.float64)
    return float(np.sum(prec[y_ord == 1]) / float(n_pos))


def _calibration_metrics(y_true: np.ndarray, probs: np.ndarray, *, n_bins: int = 10) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel_bins: list[dict[str, Any]] = []
    n = max(1, len(y))
    for bi in range(n_bins):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            fp = float(np.mean(y[mask]))
            ece += (cnt / float(n)) * abs(mp - fp)
            rel_bins.append({"bin": [round(lo, 2), round(hi, 2)], "count": cnt, "mean_pred": round(mp, 4), "frac_pos": round(fp, 4)})
        else:
            rel_bins.append({"bin": [round(lo, 2), round(hi, 2)], "count": 0, "mean_pred": None, "frac_pos": None})

    pcts = np.percentile(p, [0, 5, 25, 50, 75, 95, 100]).round(4).tolist()
    return {
        "n": int(len(y)),
        "auroc": round(_roc_auc(y, p), 4),
        "auprc": round(_average_precision(y, p), 4),
        "brier_score": round(brier, 4),
        "ece_10bin": round(float(ece), 4),
        "nll": round(nll, 4),
        "mean": round(float(np.mean(p)), 4),
        "std": round(float(np.std(p)), 4),
        "percentiles": {"min": pcts[0], "p05": pcts[1], "p25": pcts[2], "p50": pcts[3], "p75": pcts[4], "p95": pcts[5], "max": pcts[6]},
        "selection_rate_at_035": round(float(np.mean(p >= 0.35)), 4),
        "reliability_diagram": rel_bins,
    }


def _fit_platt_1d(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        lin = np.clip(a * z + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + 1e-3 * (a * a + b * b))

    res = minimize(_nll, np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _assign_group_buckets(groups: np.ndarray, n_splits: int = 5) -> dict[str, int]:
    uniq = sorted(set(groups.tolist()))
    return {g: idx % n_splits for idx, g in enumerate(uniq)}


def _folds_from_buckets(groups: np.ndarray, group_to_fold: dict[str, int], n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    g_list = groups.tolist()
    all_idx = np.arange(len(g_list))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        va_mask = np.array([group_to_fold[g] == f for g in g_list], dtype=bool)
        tr_idx = all_idx[~va_mask]
        va_idx = all_idx[va_mask]
        assert not (set(groups[tr_idx].tolist()) & set(groups[va_idx].tolist())), "Group leakage detected across folds!"
        folds.append((tr_idx, va_idx))
    return folds


def _train_two_stage_oof(
    Xu: np.ndarray,
    yu: np.ndarray,
    gu: np.ndarray,
    Xc: np.ndarray,
    yc: np.ndarray,
    gc: np.ndarray,
    c_u_indices: np.ndarray,
    *,
    out_model_dir: Path,
    seed: int = 20261213,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Strict 2-stage source-group-disjoint cross-fitting for Uncertainty -> Candidate Quality."""
    out_model_dir.mkdir(parents=True, exist_ok=True)
    group_to_fold = _assign_group_buckets(gu, n_splits=5)
    u_folds = _folds_from_buckets(gu, group_to_fold, n_splits=5)
    c_folds = _folds_from_buckets(gc, group_to_fold, n_splits=5)

    u_params: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "seed": seed,
        "verbose": -1,
    }
    oof_raw = np.zeros_like(yu, dtype=np.float64)
    oof_prob = np.zeros_like(yu, dtype=np.float64)
    best_iters_u: list[int] = []

    for tr_idx, va_idx in u_folds:
        # Inner 3-fold group CV strictly inside tr_idx to fit fold Platt scaler without touching va_idx
        inner_map = _assign_group_buckets(gu[tr_idx], n_splits=3)
        inner_folds = _folds_from_buckets(gu[tr_idx], inner_map, n_splits=3)
        inner_raw = np.zeros((len(tr_idx),), dtype=np.float64)
        for itr, iva in inner_folds:
            d_itr = lgb.Dataset(Xu[tr_idx[itr]], label=yu[tr_idx[itr]], feature_name=list(UNCERTAINTY_FEATURE_NAMES))
            d_iva = lgb.Dataset(Xu[tr_idx[iva]], label=yu[tr_idx[iva]], reference=d_itr, feature_name=list(UNCERTAINTY_FEATURE_NAMES))
            bst_in = lgb.train(
                u_params, d_itr, num_boost_round=250, valid_sets=[d_iva],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            inner_raw[iva] = bst_in.predict(Xu[tr_idx[iva]], raw_score=True)
        pa_f, pb_f = _fit_platt_1d(inner_raw, yu[tr_idx])

        d_tr = lgb.Dataset(Xu[tr_idx], label=yu[tr_idx], feature_name=list(UNCERTAINTY_FEATURE_NAMES))
        d_va = lgb.Dataset(Xu[va_idx], label=yu[va_idx], reference=d_tr, feature_name=list(UNCERTAINTY_FEATURE_NAMES))
        bst = lgb.train(
            u_params, d_tr, num_boost_round=250, valid_sets=[d_va],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        best_iters_u.append(int(bst.best_iteration or 180))
        raw_va = np.asarray(bst.predict(Xu[va_idx], raw_score=True), dtype=np.float64)
        oof_raw[va_idx] = raw_va
        oof_prob[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(pa_f * raw_va + pb_f, -20.0, 20.0)))

    pa_full, pb_full = _fit_platt_1d(oof_raw, yu)
    u_rounds = int(np.median(best_iters_u)) if best_iters_u else 180
    d_u_full = lgb.Dataset(Xu, label=yu, feature_name=list(UNCERTAINTY_FEATURE_NAMES))
    final_u_bst = lgb.train(u_params, d_u_full, num_boost_round=max(40, u_rounds))
    u_path = out_model_dir / "uncertainty_lgbm.txt"
    final_u_bst.save_model(str(u_path))

    u_cal_stats = _calibration_metrics(yu, oof_prob)
    u_info = {
        "n_rows": int(len(yu)),
        "n_groups": int(len(set(gu.tolist()))),
        "num_boost_round_final": int(max(40, u_rounds)),
        "objective": "binary",
        "score_space": "raw_margin",
        "platt_a": pa_full,
        "platt_b": pb_full,
        "oof_auroc": u_cal_stats["auroc"],
        "oof_auprc": u_cal_stats["auprc"],
        "oof_brier_score": u_cal_stats["brier_score"],
        "oof_ece_10bin": u_cal_stats["ece_10bin"],
        "oof_nll": u_cal_stats["nll"],
        "feature_names": list(UNCERTAINTY_FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_sha256": uncertainty_feature_schema_sha256(),
        "model_sha256": _sha256_file(u_path),
    }

    # Stage 2: Populate event_uncertainty strictly from Stage-1 OOF calibrated probabilities
    Xc_oof = Xc.copy()
    unc_col_idx = CANDIDATE_FEATURE_NAMES.index("event_uncertainty")
    Xc_oof[:, unc_col_idx] = oof_prob[c_u_indices]

    c_params: dict[str, Any] = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "seed": seed,
        "verbose": -1,
    }
    oof_c = np.zeros_like(yc, dtype=np.float64)
    best_iters_c: list[int] = []
    for tr_idx, va_idx in c_folds:
        d_tr = lgb.Dataset(Xc_oof[tr_idx], label=yc[tr_idx], feature_name=list(CANDIDATE_FEATURE_NAMES))
        d_va = lgb.Dataset(Xc_oof[va_idx], label=yc[va_idx], reference=d_tr, feature_name=list(CANDIDATE_FEATURE_NAMES))
        bst_c = lgb.train(
            c_params, d_tr, num_boost_round=250, valid_sets=[d_va],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        best_iters_c.append(int(bst_c.best_iteration or 180))
        oof_c[va_idx] = bst_c.predict(Xc_oof[va_idx])

    c_rounds = int(np.median(best_iters_c)) if best_iters_c else 180
    d_c_full = lgb.Dataset(Xc_oof, label=yc, feature_name=list(CANDIDATE_FEATURE_NAMES))
    final_c_bst = lgb.train(c_params, d_c_full, num_boost_round=max(40, c_rounds))
    c_path = out_model_dir / "candidate_tiou_lgbm.txt"
    final_c_bst.save_model(str(c_path))

    c_info = {
        "n_rows": int(len(yc)),
        "n_groups": int(len(set(gc.tolist()))),
        "num_boost_round_final": int(max(40, c_rounds)),
        "objective": "regression",
        "event_uncertainty_source": "stage1_oof_calibrated_prob",
        "oof_rmse": round(float(np.sqrt(np.mean((oof_c - yc) ** 2))), 4),
        "oof_pearson_r": round(float(np.corrcoef(oof_c, yc)[0, 1]), 4),
        "feature_names": list(CANDIDATE_FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_sha256": candidate_feature_schema_sha256(),
        "model_sha256": _sha256_file(c_path),
    }
    return u_info, c_info, Xc_oof


def _feature_drift_summary(
    X_train: np.ndarray,
    X_serve: np.ndarray,
    names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    drift: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(names):
        tr_col = X_train[:, idx]
        sv_col = X_serve[:, idx]
        mu_tr = float(np.mean(tr_col))
        sd_tr = max(1e-6, float(np.std(tr_col)))
        mu_sv = float(np.mean(sv_col))
        sd_sv = float(np.std(sv_col))
        drift[name] = {
            "train_mean": round(mu_tr, 4),
            "train_std": round(sd_tr, 4),
            "serve_mean": round(mu_sv, 4),
            "serve_std": round(sd_sv, 4),
            "std_mean_diff": round((mu_sv - mu_tr) / sd_tr, 4),
        }
    return drift


def _evaluate_uncertainty_and_calibration_on_tune(
    *,
    u_info: dict[str, Any],
    Xu_train: np.ndarray,
    Xc_train: np.ndarray,
    out_model_dir: Path,
    out_unc_dir: Path,
    audit_json_path: Path,
) -> dict[str, Any]:
    out_unc_dir.mkdir(parents=True, exist_ok=True)
    auto_raw = json.loads(audit_json_path.read_text(encoding="utf-8"))
    ids = list(auto_raw["preds"])
    records = json.loads(TUNE_MANIFEST.read_text(encoding="utf-8"))["activitynet"]["records"]
    q_map = {q["query_id"]: q for q in records if q["task_kind"] == "captions" and q["query_id"] in set(ids)}
    ordered_queries = [q_map[qid] for qid in ids]

    helper = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        device="cuda",
        rules_only=True,
        online_mb_text_encoder=OnlineMultiBackboneTextEncoder(device="cpu"),
    )
    mb48 = helper._load_mb_store_from_dir(ROOT / "features/tune")
    mb128 = helper._load_mb_store_from_dir(ROOT / "features/tune_dense128", fallback_tvecs_dir=ROOT / "features/tune")
    grounder = JointVPGTransformerGrounder.from_dir(ROOT / "vpg_sota_v4/rl", device="cuda")

    feats_list: list[np.ndarray] = []
    miss_labels: list[int] = []
    chain_groups: list[tuple[str, int, int]] = []
    cand_serve_rows: list[np.ndarray] = []
    cand_oracle_total = 0
    cand_oracle_hit = 0
    cand_miss_total = 0
    cand_miss_rescued = 0

    new_est = EventUncertaintyEstimator(
        mode="learned_lgbm_calibrated",
        booster_path=out_model_dir / "uncertainty_lgbm.txt",
        calibrator={
            "platt_a": u_info["platt_a"],
            "platt_b": u_info["platt_b"],
            "score_space": "raw_margin",
        },
    )

    for q in ordered_queries:
        qid = q["query_id"]
        gt_vid = q["video_id"]
        top1_res = auto_raw["preds"][qid]["top_k_results"][0]
        if top1_res["video_id"] != gt_vid:
            continue
        clauses = decompose_query_event_chain(q["query_text"])
        clause_texts = [c.text for c in clauses]
        rels = [c.relation_to_prev for c in clauses]
        cids = [c.clause_id for c in clauses]
        cl_embs, active_bbs, _ = helper._resolve_or_encode_mb_clauses(mb48, clause_texts)

        fkey = f"full::{gt_vid}" if f"full::{gt_vid}" in mb128["frame_data"] else gt_vid
        fd = mb128["frame_data"][fkey]
        ts = np.asarray(fd["pts_sec"], dtype=np.float64)
        dur = max(1.0, float(q.get("duration_sec") or fd["duration"]))
        f_embs = {b: np.asarray(fd[b], dtype=np.float32) for b in active_bbs if b in fd}

        res, _ = grounder.localize_with_score(
            ts, dur, f_embs, cl_embs,
            clause_ids=cids, clause_texts=clause_texts, relations_to_prev=rels,
        )
        sigs = grounder.last_event_signals or {}
        span_by_cid = {sp["clause_id"]: sp for sp in top1_res["event_spans"] if sp.get("status") != "missing"}
        base_spans = np.array(
            [
                [float(span_by_cid[ev["clause_id"]]["start_sec"]), float(span_by_cid[ev["clause_id"]]["end_sec"])]
                if ev["clause_id"] in span_by_cid
                else [0.0, 0.5]
                for ev in q["events"]
            ],
            dtype=np.float64,
        )
        bb_curves: dict[str, np.ndarray] = {}
        sim_sum = None
        for b in active_bbs:
            fe = f_embs[b] / np.maximum(1e-6, np.linalg.norm(f_embs[b], axis=-1, keepdims=True))
            ce = cl_embs[b] / np.maximum(1e-6, np.linalg.norm(cl_embs[b], axis=-1, keepdims=True))
            sb = (ce @ fe.T).astype(np.float64)
            bb_curves[b] = sb
            sim_sum = sb if sim_sum is None else (sim_sum + sb)
        dense_curve = sim_sum / float(len(active_bbs))

        u_mat = extract_event_uncertainty_features(
            base_spans=base_spans,
            dense_curve=dense_curve,
            timestamps_sec=ts,
            duration_sec=dur,
            relations_to_prev=rels,
            seed_spans=sigs.get("seed_spans"),
            p_start_global=sigs.get("p_start_global"),
            p_end_global=sigs.get("p_end_global"),
            backbone_curves=bb_curves,
        )
        u_scores_q = new_est.score(u_mat)
        jumps = compute_frame_change_points(f_embs["sig400"], len(ts))
        s0_idx = len(miss_labels)
        ps_mat = sigs.get("p_start_global")
        pe_mat = sigs.get("p_end_global")
        k_ev = len(q["events"])
        for k, ev in enumerate(q["events"]):
            if k >= len(u_mat):
                break
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            tiou_base = compute_tiou(base_spans[k, 0], base_spans[k, 1], gs, ge) if ev["clause_id"] in span_by_cid else 0.0
            is_miss = 1 if tiou_base < 0.5 else 0
            feats_list.append(u_mat[k])
            miss_labels.append(is_miss)

            cands = generate_event_span_candidates(
                event_idx=k,
                base_spans=base_spans,
                dense_curve=dense_curve[k],
                frame_embeddings=f_embs["sig400"],
                timestamps_sec=ts,
                duration_sec=dur,
                p_start_row=ps_mat[k] if ps_mat is not None else None,
                p_end_row=pe_mat[k] if pe_mat is not None else None,
                mode="full_selective",
            )
            for ci, c_span in enumerate(cands):
                cand_serve_rows.append(
                    extract_candidate_span_features(
                        cand_span=c_span,
                        base_span=(float(base_spans[k, 0]), float(base_spans[k, 1])),
                        event_idx=k,
                        k_events=k_ev,
                        event_uncertainty=float(u_scores_q[k]),
                        dense_curve=dense_curve[k],
                        jumps=jumps,
                        timestamps_sec=ts,
                        duration_sec=dur,
                        p_start_row=ps_mat[k] if ps_mat is not None else None,
                        p_end_row=pe_mat[k] if pe_mat is not None else None,
                        is_original=(ci == 0),
                    )
                )
            best_tiou = max(compute_tiou(cs, ce, gs, ge) for cs, ce in cands)
            cand_oracle_total += 1
            if best_tiou >= 0.5:
                cand_oracle_hit += 1
            if is_miss:
                cand_miss_total += 1
                if best_tiou >= 0.5:
                    cand_miss_rescued += 1

        chain_groups.append((qid, s0_idx, len(miss_labels)))

    if helper.online_mb_text_encoder is not None:
        helper.online_mb_text_encoder.unload()
    del grounder
    torch.cuda.empty_cache()

    X_tune = np.asarray(feats_list, dtype=np.float64)
    y_tune = np.asarray(miss_labels, dtype=np.int64)
    Xc_tune = np.asarray(cand_serve_rows, dtype=np.float64)

    def _score_budget_metrics(sc: np.ndarray) -> dict[str, Any]:
        order = np.argsort(-sc)
        prec_top1_list, prec_top2_list = [], []
        for _, a, b in chain_groups:
            if b <= a:
                continue
            loc_ord = np.argsort(-sc[a:b])
            prec_top1_list.append(int(y_tune[a + int(loc_ord[0])]))
            k2 = min(2, b - a)
            prec_top2_list.append(float(np.mean(y_tune[a + loc_ord[:k2]])))
        cal = _calibration_metrics(y_tune, sc)
        cal["precision_at_top1_per_chain"] = round(float(np.mean(prec_top1_list)), 4)
        cal["precision_at_top2_per_chain"] = round(float(np.mean(prec_top2_list)), 4)
        cal["miss_recall_at_top20pct_budget"] = round(float(y_tune[order[: max(1, int(0.2 * len(y_tune)))]].sum() / max(1, y_tune.sum())), 4)
        cal["miss_recall_at_top40pct_budget"] = round(float(y_tune[order[: max(1, int(0.4 * len(y_tune)))]].sum() / max(1, y_tune.sum())), 4)
        return cal

    calibration_comparison: dict[str, Any] = {}
    legacy_summary_p = LEGACY_MODEL_DIR / "training_summary.json"
    legacy_bst_p = LEGACY_MODEL_DIR / "uncertainty_lgbm.txt"
    if legacy_bst_p.is_file() and legacy_summary_p.is_file():
        leg_sum = json.loads(legacy_summary_p.read_text(encoding="utf-8"))["uncertainty"]
        leg_bst = lgb.Booster(model_file=str(legacy_bst_p))
        la, lb = float(leg_sum["platt_a"]), float(leg_sum["platt_b"])
        # Reproduce P0-02 bug (prob -> sigmoid)
        leg_prob = np.asarray(leg_bst.predict(X_tune, raw_score=False), dtype=np.float64)
        sc_buggy = 1.0 / (1.0 + np.exp(-np.clip(la * leg_prob + lb, -20.0, 20.0)))
        calibration_comparison["before_legacy_double_sigmoid"] = _score_budget_metrics(sc_buggy)

        # Same legacy booster with fixed raw_score=True
        leg_raw = np.asarray(leg_bst.predict(X_tune, raw_score=True), dtype=np.float64)
        sc_leg_fixed = 1.0 / (1.0 + np.exp(-np.clip(la * leg_raw + lb, -20.0, 20.0)))
        calibration_comparison["legacy_booster_fixed_raw_margin"] = _score_budget_metrics(sc_leg_fixed)

    sc_new = new_est.score(X_tune)
    calibration_comparison["after_new_oof_fixed_raw_margin"] = _score_budget_metrics(sc_new)
    calibration_comparison["rule_based"] = _score_budget_metrics(EventUncertaintyEstimator(mode="rule_based").score(X_tune))
    calibration_comparison["standardized_z"] = _score_budget_metrics(EventUncertaintyEstimator(mode="standardized_z").score(X_tune))

    eval_out: dict[str, Any] = {
        "audit_source": audit_json_path.as_posix(),
        "n_events_on_top1_correct_videos": int(len(y_tune)),
        "miss_rate": round(float(np.mean(y_tune)), 4),
        "candidate_oracle_reachability": {
            "total_events": cand_oracle_total,
            "reachable_tiou05": cand_oracle_hit,
            "rate": round(cand_oracle_hit / max(1, cand_oracle_total), 4),
            "missed_events_total": cand_miss_total,
            "missed_events_reachable": cand_miss_rescued,
            "missed_events_rate": round(cand_miss_rescued / max(1, cand_miss_total), 4),
        },
        "calibration_comparison": calibration_comparison,
        "feature_drift": {
            "uncertainty_train_vs_tune": _feature_drift_summary(Xu_train, X_tune, UNCERTAINTY_FEATURE_NAMES),
            "candidate_train_vs_tune": _feature_drift_summary(Xc_train, Xc_tune, CANDIDATE_FEATURE_NAMES),
        },
    }
    (out_unc_dir / "calibration_before_after.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    return eval_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2-stage OOF selective relocalization models on train_clean.")
    parser.add_argument("--out-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-unc-dir", type=Path, default=DEFAULT_UNC_OUT)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("Building train_clean uncertainty & candidate datasets (Zero Leakage)...")
    Xu, yu, gu, Xc, yc, gc, c_u_indices = _build_train_clean_datasets(seed=args.seed)
    print(f"Running 2-stage source-group OOF cross-fitting (u_rows={len(yu)}, c_rows={len(yc)})...")
    u_info, c_info, Xc_oof = _train_two_stage_oof(
        Xu, yu, gu, Xc, yc, gc, c_u_indices, out_model_dir=args.out_model_dir, seed=args.seed
    )
    print("Uncertainty OOF:", json.dumps(u_info, indent=2))
    print("Candidate OOF:", json.dumps(c_info, indent=2))

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (2**20), 2) if torch.cuda.is_available() else 0.0
    summary = {
        "seed": args.seed,
        "peak_cuda_allocated_mib": peak_vram_mib,
        "uncertainty": u_info,
        "candidate": c_info,
    }
    (args.out_model_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Evaluating Before/After calibration & train-vs-serving drift on Tune 200q...")
    tune_eval = _evaluate_uncertainty_and_calibration_on_tune(
        u_info=u_info,
        Xu_train=Xu,
        Xc_train=Xc_oof,
        out_model_dir=args.out_model_dir,
        out_unc_dir=args.out_unc_dir,
        audit_json_path=args.audit_json,
    )
    print("Calibration comparison summary:")
    for k, v in tune_eval["calibration_comparison"].items():
        print(f"  {k}: auroc={v['auroc']} brier={v['brier_score']} ece={v['ece_10bin']} nll={v['nll']} range=[{v['percentiles']['min']},{v['percentiles']['max']}] sel@0.35={v['selection_rate_at_035']}")


if __name__ == "__main__":
    main()
