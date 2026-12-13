"""Train clean-split Event Uncertainty & Candidate Span Quality models strictly on `train_clean`.

Zero Leakage:
- Trains ONLY on `train_clean` (2,400 captions, 0 overlap with Tune/Valid-Confirm/Test/fresh_test).
- Evaluates Phase 4.1 uncertainty AUROC/AUPRC/Risk-Coverage on frozen Tune 200q diagnostics.
"""
from __future__ import annotations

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
    UNCERTAINTY_FEATURE_NAMES,
    CandidateSpanQualityScorer,
    EventUncertaintyEstimator,
    compute_frame_change_points,
    extract_candidate_span_features,
    extract_event_uncertainty_features,
    generate_event_span_candidates,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.query.rules import decompose_query_event_chain
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
TRAIN_MANIFEST = ROOT / "splits/train_clean_manifest.json"
TUNE_MANIFEST = ROOT / "splits/tune_manifest.json"
AUDIT_DIR = Path("work/experiments/audit_20261213")
MODEL_DIR = Path("work/experiments/phase4_models_20261213")
UNC_OUT = Path("work/experiments/phase4_uncertainty_20261213")


def _build_train_clean_datasets(seed: int = 20261213) -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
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

        # Include both 3-BB and 1-BB (sig400) views for generalization to auto & online!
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
                u_rows.append(u_mat[k])
                u_labels.append(1.0 if base_tiou < 0.5 else 0.0)
                u_groups.append(sgid)

                # Candidate training rows (balance missed & near-miss + random subset of hits)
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
                    u_approx = float(np.clip(u_mat[k, 0], 0.0, 1.0))
                    for ci, cs_span in enumerate(cands):
                        cf = extract_candidate_span_features(
                            cand_span=cs_span,
                            base_span=(bs, be),
                            event_idx=k,
                            k_events=k_ev,
                            event_uncertainty=u_approx,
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


def _group_kfold_indices(groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = list(dict.fromkeys(groups.tolist()))
    buckets = [set() for _ in range(n_splits)]
    for idx_g, g in enumerate(uniq):
        buckets[idx_g % n_splits].add(g)
    all_idx = np.arange(len(groups))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for bset in buckets:
        va_mask = np.array([g in bset for g in groups.tolist()], dtype=bool)
        folds.append((all_idx[~va_mask], all_idx[va_mask]))
    return folds


def _train_lgbm_and_calibrate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    objective: str,
    out_model_path: Path,
    feature_names: tuple[str, ...],
    seed: int = 20261213,
) -> dict[str, Any]:
    oof = np.zeros_like(y, dtype=np.float64)
    params: dict[str, Any] = {
        "objective": objective,
        "metric": "binary_logloss" if objective == "binary" else "rmse",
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
    for tr_idx, va_idx in _group_kfold_indices(groups, n_splits=5):
        d_tr = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=list(feature_names))
        d_va = lgb.Dataset(X[va_idx], label=y[va_idx], reference=d_tr, feature_name=list(feature_names))
        bst = lgb.train(
            params,
            d_tr,
            num_boost_round=250,
            valid_sets=[d_va],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof[va_idx] = bst.predict(X[va_idx], raw_score=(objective == "binary"))

    d_full = lgb.Dataset(X, label=y, feature_name=list(feature_names))
    final_bst = lgb.train(params, d_full, num_boost_round=180)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    final_bst.save_model(str(out_model_path))

    info: dict[str, Any] = {"n_rows": int(len(y)), "n_groups": int(len(set(groups.tolist())))}
    if objective == "binary":
        pa, pb = _fit_platt_1d(oof, y)
        probs = 1.0 / (1.0 + np.exp(-np.clip(pa * oof + pb, -20.0, 20.0)))
        info["oof_auroc"] = round(_roc_auc(y, probs), 4)
        info["oof_auprc"] = round(_average_precision(y, probs), 4)
        info["platt_a"] = pa
        info["platt_b"] = pb
    else:
        info["oof_rmse"] = round(float(np.sqrt(np.mean((oof - y) ** 2))), 4)
        info["oof_pearson_r"] = round(float(np.corrcoef(oof, y)[0, 1]), 4)
    return info


def _evaluate_uncertainty_on_tune(cal_info: dict[str, Any]) -> dict[str, Any]:
    UNC_OUT.mkdir(parents=True, exist_ok=True)
    auto_raw = json.loads((AUDIT_DIR / "auto.json").read_text(encoding="utf-8"))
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
    chain_groups: list[tuple[str, int, int]] = []  # (qid, start_idx, end_idx)
    cand_oracle_total = 0
    cand_oracle_hit = 0
    cand_miss_total = 0
    cand_miss_rescued = 0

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
        # Use frozen top-1 spans from audit_20261213/auto.json so miss labels match exactly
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
        s0_idx = len(miss_labels)
        ps_mat = sigs.get("p_start_global")
        pe_mat = sigs.get("p_end_global")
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
    estimators = {
        "rule_based": EventUncertaintyEstimator(mode="rule_based"),
        "standardized_z": EventUncertaintyEstimator(mode="standardized_z"),
        "learned_lgbm_calibrated": EventUncertaintyEstimator(
            mode="learned_lgbm_calibrated",
            booster_path=MODEL_DIR / "uncertainty_lgbm.txt",
            calibrator=cal_info,
        ),
    }

    eval_out: dict[str, Any] = {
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
        "estimators": {},
    }
    for name, est in estimators.items():
        sc = est.score(X_tune)
        auroc = _roc_auc(y_tune, sc)
        auprc = _average_precision(y_tune, sc)
        # Risk-coverage at 20%, 40%, 60% selected highest-uncertainty events
        order = np.argsort(-sc)
        prec_top1_list = []
        prec_top2_list = []
        for _, a, b in chain_groups:
            if b <= a:
                continue
            loc_ord = np.argsort(-sc[a:b])
            prec_top1_list.append(int(y_tune[a + int(loc_ord[0])]))
            k2 = min(2, b - a)
            prec_top2_list.append(float(np.mean(y_tune[a + loc_ord[:k2]])))

        eval_out["estimators"][name] = {
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "precision_at_top1_per_chain": round(float(np.mean(prec_top1_list)), 4),
            "precision_at_top2_per_chain": round(float(np.mean(prec_top2_list)), 4),
            "miss_recall_at_top20pct_budget": round(float(y_tune[order[: max(1, int(0.2 * len(y_tune)))]].sum() / max(1, y_tune.sum())), 4),
            "miss_recall_at_top40pct_budget": round(float(y_tune[order[: max(1, int(0.4 * len(y_tune)))]].sum() / max(1, y_tune.sum())), 4),
        }
    (UNC_OUT / "uncertainty_eval.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    return eval_out


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Building train_clean uncertainty & candidate datasets (Zero Leakage)...")
    Xu, yu, gu, Xc, yc, gc = _build_train_clean_datasets()
    print(f"Training uncertainty_lgbm on {len(yu)} rows (miss_rate={yu.mean():.4f})...")
    u_info = _train_lgbm_and_calibrate(
        Xu, yu, gu,
        objective="binary",
        out_model_path=MODEL_DIR / "uncertainty_lgbm.txt",
        feature_names=UNCERTAINTY_FEATURE_NAMES,
    )
    print("Uncertainty OOF:", u_info)
    print(f"Training candidate_tiou_lgbm on {len(yc)} rows (mean_tiou={yc.mean():.4f})...")
    c_info = _train_lgbm_and_calibrate(
        Xc, yc, gc,
        objective="regression",
        out_model_path=MODEL_DIR / "candidate_tiou_lgbm.txt",
        feature_names=CANDIDATE_FEATURE_NAMES,
    )
    print("Candidate OOF:", c_info)
    cal_meta = {"uncertainty": u_info, "candidate": c_info}
    (MODEL_DIR / "training_summary.json").write_text(json.dumps(cal_meta, indent=2), encoding="utf-8")

    print("Evaluating uncertainty estimators & candidate oracle reachability on Tune 200q...")
    tune_eval = _evaluate_uncertainty_on_tune(u_info)
    print(json.dumps(tune_eval, indent=2))


if __name__ == "__main__":
    main()
