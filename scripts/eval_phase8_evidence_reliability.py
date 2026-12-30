"""Phase 8 Evidence Reliability, Uncertainty Integration & No-Answer Calibration.

Root causes fixed relative to historical `phase6_abstention_20261213` (where calibrated
AUROC dropped 0.8411 -> 0.7146 with 48.3% answerable false abstention):
1. Separates deterministic exact literal verification (`verify_literal_evidence` when
   `expected_literal != ""` -> `unknown`) from visual/grounding OOD abstention rather than
   mixing nonexistent-literal failures into visual threshold calibration.
2. Uses standardized z-score features fit strictly per training fold (fixing unstandardized
   scale mismatch between binary `ev_cov` and raw visual cosine `[0.05, 0.35]`).
3. Integrates calibrated `EventUncertaintyEstimator` (`phase2_models_20261214/uncertainty_lgbm.txt`)
   + visual top-1/margin + logsumexp Energy OOD score across 5-fold stratified CV comparing
   Temperature Scaling, Standardized Platt Scaling, and Isotonic Regression (PAV).

Writes outputs strictly to `work/experiments/phase8_evidence_20261214/` and
`benchmark/evidence_reliability_results.md` (preserving `phase6_abstention_20261213`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from videntra.benchmarks.tune_workloads import load_tune200_workload
from videntra.evaluation.moment_selection import select_representative_moments_by_video
from videntra.localization.selective_relocalization import (
    load_uncertainty_calibrator as _load_calibrator,
)

_TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
_TUNE_IDS = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")


def _load_tune200_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    return load_tune200_workload(_TUNE_MANIFEST, _TUNE_IDS, expected_count=200)
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.localization.selective_relocalization import (
    EventUncertaintyEstimator,
    extract_event_uncertainty_features,
)
from videntra.query.rules import RuleBasedQueryParser
from videntra.query.translator import VietnameseToEnglishTranslator
from videntra.ranking.evidence_reliability import (
    compute_evidence_ood_features,
    extract_required_literal_specs,
    extract_required_literals,
    score_evidence_calibrator,
)
from videntra.retrieval.lexical_evidence import verify_literal_evidence
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
GROUNDER_DIR = ROOT / "vpg_sota_v4/rl"
PHASE2_MODELS_DIR = Path("work/experiments/phase2_models_20261214")
OV320_PATH = Path("tests/fixtures/open_vocab_robustness_320.json")
OUT_DIR = Path("work/experiments/phase8_evidence_20261214")
REPORT_MD = Path("benchmark/evidence_reliability_results.md")
SEED = 20261213


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
    return float(wins / float(pos.size * neg.size))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    y_ord = y_true[order]
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_ord == 1)
    prec = tp / np.arange(1, len(y_ord) + 1)
    return float(np.sum(prec[y_ord == 1]) / float(n_pos))


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(y_true))
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / total) * abs(float(np.mean(y_true[m])) - float(np.mean(probs[m])))
    return float(ece)


def _pav_isotonic_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-Adjacent-Violators (PAV) monotonic isotonic calibration without sklearn."""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order].astype(np.float64)
    blocks: list[list[Any]] = [[float(ys[i]), 1, float(xs[i]), float(xs[i])] for i in range(len(xs))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            w_tot = blocks[i][1] + blocks[i + 1][1]
            v_avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w_tot
            blocks[i] = [v_avg, w_tot, blocks[i][2], blocks[i + 1][3]]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    knots_x = np.array([0.5 * (b[2] + b[3]) for b in blocks], dtype=np.float64)
    knots_y = np.clip(np.array([b[0] for b in blocks], dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return knots_x, knots_y


def _fit_logistic_standardized(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(1e-6, np.std(X_tr, axis=0))
    Xs = (X_tr - mu) / sd
    d = Xs.shape[1]

    def _loss(theta: np.ndarray) -> float:
        w, b = theta[:d], float(theta[d])
        p = np.clip(_sigmoid(Xs @ w + b), 1e-6, 1.0 - 1e-6)
        nll = -np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p))
        return float(nll + 0.5 * (l2 / max(1, len(y_tr))) * np.sum(w ** 2))

    res = minimize(_loss, np.zeros((d + 1,), dtype=np.float64), method="BFGS")
    return mu, sd, res.x[:d], float(res.x[d])


def _fit_temp_scale(logit_tr: np.ndarray, y_tr: np.ndarray) -> tuple[float, float]:
    def _loss(p: np.ndarray) -> float:
        t, b = float(np.exp(np.clip(p[0], -3.0, 3.0))), float(p[1])
        pr = np.clip(_sigmoid(logit_tr / t + b), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_tr * np.log(pr) + (1.0 - y_tr) * np.log(1.0 - pr)) + 1e-4 * (p[0] ** 2 + b ** 2))

    res = minimize(_loss, np.array([0.0, 0.0], dtype=np.float64), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -3.0, 3.0))), float(res.x[1])


def _extract_records(
    items: list[dict[str, Any]],
    *,
    is_answerable: int,
    pipe: UnifiedMultimodalSearchPipeline,
    u_est: EventUncertaintyEstimator,
) -> list[dict[str, Any]]:
    parser = RuleBasedQueryParser()
    pipe._capture_reloc_inputs = True
    recs: list[dict[str, Any]] = []
    for item in items:
        q_txt = str(item["query"])
        resp = pipe.search_with_metadata(
            snapshot_id="phase8",
            query=q_txt,
            mode="accurate",
            ranking_mode="diverse_video",
            top_k=10,
        )
        diag = pipe.last_diagnostics or {}
        pool_raw = [float(x) for x in (diag.get("evidence_pool_raw_visual_scores") or diag.get("raw_visual_scores") or [0.0])]
        pool_sc = [float(x) for x in (diag.get("evidence_pool_scores") or [0.0])]
        # Shared canonical OOD + uncertainty features (exact parity with API serving)
        feats = compute_evidence_ood_features(pool_raw, mean_event_uncertainty=0.5)
        raw_top1 = feats["raw_top1"]
        raw_z = feats["raw_z"]
        margin = feats["margin"]
        energy = feats["energy"]

        # Calibrated event uncertainty on top-1 retrieved video via Stage-1 OOF calibrator
        mean_unc = 0.5
        max_unc = 0.5
        top_vid = str(resp["moments"][0].video_id) if resp.get("moments") else ""
        cap_all = getattr(pipe, "_last_captured_reloc_inputs", None) or {}
        cap = cap_all.get(top_vid)
        if cap is not None:
            u_feats = extract_event_uncertainty_features(
                base_spans=cap["base_spans"],
                dense_curve=cap["dense_curve"],
                timestamps_sec=cap["timestamps_sec"],
                duration_sec=cap["duration_sec"],
                relations_to_prev=cap["relations_to_prev"],
                seed_spans=cap.get("seed_spans"),
                p_start_global=cap.get("p_start_global"),
                p_end_global=cap.get("p_end_global"),
                backbone_curves=cap.get("bb_curves"),
            )
            if len(u_feats) > 0:
                u_scores = u_est.score(u_feats)
                mean_unc = float(np.mean(u_scores))
                max_unc = float(np.max(u_scores))

        # Deterministic literal check (Stage 1 of abstention cascade)
        en_txt = ""
        if isinstance(getattr(pipe, "last_translation_info", None), dict) and pipe.last_translation_info.get("applied"):
            en_txt = str(pipe.last_translation_info.get("translated_text") or "")
        qg_dict = parser.parse(en_txt or q_txt).to_dict()
        req_specs = extract_required_literal_specs(q_txt, qg_dict)
        req_lits, lit_mod = extract_required_literals(q_txt, qg_dict)
        has_req_lit = bool(req_lits)
        lit_matched = False
        if has_req_lit and top_vid:
            top_m = resp["moments"][0]
            lit_res = verify_literal_evidence(
                getattr(pipe, "db_conn", None),
                top_vid,
                req_lits,
                start_ms=float(top_m.moment_start_seconds) * 1000.0,
                end_ms=float(top_m.moment_end_seconds) * 1000.0,
                modality=lit_mod,
                literal_specs=req_specs,
            )
            lit_matched = bool(lit_res.get("verified_all") and lit_res.get("matched_in_scope"))

        recs.append({
            "id": str(item.get("id") or item.get("query_id")),
            "split": str(item.get("split", "tune")),
            "query": q_txt,
            "answerable": int(is_answerable),
            "has_required_literal": has_req_lit,
            "literal_verified": lit_matched,
            "raw_top1": raw_top1,
            "raw_z": raw_z,
            "margin": margin,
            "energy": energy,
            "ranking_top1": pool_sc[0] if pool_sc else 0.0,
            "mean_unc": mean_unc,
            "max_unc": max_unc,
        })
    return recs


_HARD_NEG_ENTITY_SWAPS: tuple[tuple[str, str], ...] = (
    ("kitchen", "lighthouse"),
    ("refrigerator", "telescope"),
    ("milk", "mercury"),
    ("track", "glacier"),
    ("finish line", "submarine"),
    ("dough", "obsidian"),
    ("table", "catwalk"),
    ("oven", "aquarium"),
    ("helmet", "accordion"),
    ("park", "volcano"),
    ("trail", "runway"),
    ("man", "astronaut"),
    ("woman", "conductor"),
    ("athletes", "divers"),
    ("baker", "sculptor"),
    ("cyclist", "violinist"),
    ("guitar", "anvil"),
    ("ball", "lantern"),
    ("dog", "penguin"),
    ("car", "kayak"),
)


def build_matched_hard_negatives(
    pos_items: Sequence[dict[str, Any]],
    *,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Construct near-semantic hard negatives matched on language, sentence/period count, and word length."""
    import random
    import re

    rng = random.Random(seed)
    fallback_pool = ["meteorite", "submarine", "accordion", "chandelier", "trampoline", "kaleidoscope", "escalator"]
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(pos_items):
        q = str(item.get("query", "")).strip()
        new_q = q
        replaced = 0
        for src, dst in _HARD_NEG_ENTITY_SWAPS:
            pat = re.compile(rf"\b{re.escape(src)}\b", flags=re.IGNORECASE)
            if pat.search(new_q):
                new_q = pat.sub(dst, new_q)
                replaced += 1
                if replaced >= 2:
                    break
        if new_q == q:
            words = q.split()
            if len(words) >= 4:
                rep_idx = max(1, min(len(words) - 2, len(words) // 2))
                w_old = words[rep_idx]
                trailing = "." if w_old.endswith(".") else ("," if w_old.endswith(",") else "")
                words[rep_idx] = f"{fallback_pool[(idx + rng.randrange(len(fallback_pool))) % len(fallback_pool)]}{trailing}"
                new_q = " ".join(words)
            else:
                new_q = f"{fallback_pool[idx % len(fallback_pool)]} {q}"
        out.append({
            "id": f"hn_{item.get('id', idx)}",
            "parent_query_id": str(item.get("id", idx)),
            "split": "hard_negative_matched",
            "query": new_q,
        })
    return out


def compute_length_punctuation_baselines(
    pos_queries: Sequence[str],
    neg_queries: Sequence[str],
) -> dict[str, float]:
    """Compute naive surface-feature baselines (word count & punctuation count) to expose dataset leakage."""
    y = np.array([1.0] * len(pos_queries) + [0.0] * len(neg_queries), dtype=np.float64)
    all_q = list(pos_queries) + list(neg_queries)
    wc = np.array([float(len(q.split())) for q in all_q], dtype=np.float64)
    pc = np.array([float(q.count(".")) for q in all_q], dtype=np.float64)
    punct = np.array([float(sum(q.count(c) for c in ".,;!?")) for q in all_q], dtype=np.float64)
    return {
        "word_count_auroc": round(_auroc(y, wc), 5),
        "period_count_auroc": round(_auroc(y, pc), 5),
        "total_punct_auroc": round(_auroc(y, punct), 5),
    }


def _recs_to_feature_matrix(recs: Sequence[Mapping[str, Any]]) -> np.ndarray:
    if not recs:
        return np.zeros((0, 5), dtype=np.float64)
    return np.array(
        [[r["raw_top1"], r["raw_z"], r["margin"], r["energy"], -r["mean_unc"]] for r in recs],
        dtype=np.float64,
    )


def evaluate_grouped_oof_with_hard_negatives(
    ans_recs: Sequence[Mapping[str, Any]],
    vis_na_recs: Sequence[Mapping[str, Any]],
    hn_recs: Sequence[Mapping[str, Any]],
    *,
    n_folds: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Grouped K-fold OOF evaluation where each original query and its matched hard negative share a fold.

    Fits each fold's standardized Platt calibrator strictly on `(ans_tr, vis_na_tr)` (`fold != f`)
    and scores `(ans_va, hn_va)` (`fold == f`), guaranteeing zero reuse of fitted positives.
    """
    ans_id_to_group: dict[str, str] = {}
    for r in ans_recs:
        rid = str(r["id"])
        ans_id_to_group[rid] = str(r.get("source_group_id") or rid)

    def _group_of_vis_na(r: Mapping[str, Any]) -> str:
        return f"na_grp::{r.get('source_group_id') or r['id']}"

    def _group_of_hn(r: Mapping[str, Any]) -> str:
        pid = str(r.get("parent_query_id") or "")
        if not pid:
            rid = str(r["id"])
            pid = rid[3:] if rid.startswith("hn_") else rid
        return ans_id_to_group.get(pid, pid)

    pos_groups = sorted(set(ans_id_to_group.values()))
    na_groups = sorted({_group_of_vis_na(r) for r in vis_na_recs})
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_groups)
    rng.shuffle(na_groups)

    eff_folds = max(2, min(int(n_folds), max(2, len(pos_groups))))
    group_to_fold: dict[str, int] = {}
    for idx_g, g in enumerate(pos_groups):
        group_to_fold[g] = idx_g % eff_folds
    for idx_g, g in enumerate(na_groups):
        group_to_fold[g] = idx_g % eff_folds
    for r in hn_recs:
        g_hn = _group_of_hn(r)
        if g_hn not in group_to_fold:
            group_to_fold[g_hn] = abs(hash(g_hn)) % eff_folds

    matched_checks = []
    for r in hn_recs:
        pid = str(r.get("parent_query_id") or "")
        if not pid:
            rid = str(r["id"])
            pid = rid[3:] if rid.startswith("hn_") else rid
        if pid in ans_id_to_group:
            matched_checks.append(group_to_fold[_group_of_hn(r)] == group_to_fold[ans_id_to_group[pid]])
    same_fold_rate = float(np.mean(matched_checks)) if matched_checks else 1.0

    oof_recs: list[Mapping[str, Any]] = []
    oof_scores_list: list[float] = []
    fold_diagnostics: list[dict[str, int]] = []
    max_group_overlap = 0

    for f in range(eff_folds):
        tr_pos = [r for r in ans_recs if group_to_fold[ans_id_to_group[str(r["id"])]] != f]
        tr_na = [r for r in vis_na_recs if group_to_fold[_group_of_vis_na(r)] != f]
        tr_recs = tr_pos + tr_na

        va_pos = [r for r in ans_recs if group_to_fold[ans_id_to_group[str(r["id"])]] == f]
        va_hn = [r for r in hn_recs if group_to_fold[_group_of_hn(r)] == f]
        va_recs = va_pos + va_hn

        tr_groups = {ans_id_to_group[str(r["id"])] for r in tr_pos} | {_group_of_vis_na(r) for r in tr_na}
        va_groups = {ans_id_to_group[str(r["id"])] for r in va_pos} | {_group_of_hn(r) for r in va_hn}
        grp_overlap = len(tr_groups & va_groups)
        max_group_overlap = max(max_group_overlap, grp_overlap)
        val_pos_in_train = len({str(r["id"]) for r in tr_pos} & {str(r["id"]) for r in va_pos})
        assert grp_overlap == 0 and val_pos_in_train == 0, "Leakage detected between train and OOF validation fold"

        X_tr = _recs_to_feature_matrix(tr_recs)
        y_tr = np.array([int(r["answerable"]) for r in tr_recs], dtype=np.float64)
        mu_f, sd_f, w_f, b_f = _fit_logistic_standardized(X_tr, y_tr, l2=2.0)
        cal_fold = {
            "schema": "phase8_standardized_platt",
            "name": f"phase8_platt_std_unc_oof_f{f}",
            "version": "2026.12.15",
            "feature_names": ["raw_top1", "raw_z", "margin", "energy", "neg_mean_unc"],
            "mean": mu_f.tolist(),
            "std": sd_f.tolist(),
            "weights": w_f.tolist(),
            "intercept": float(b_f),
            "unknown_thresh": 0.50,
        }
        for r in va_recs:
            sc = float(
                score_evidence_calibrator(
                    cal_fold,
                    {
                        "raw_top1": float(r["raw_top1"]),
                        "raw_z": float(r["raw_z"]),
                        "margin": float(r["margin"]),
                        "energy": float(r["energy"]),
                        "neg_mean_unc": -float(r["mean_unc"]),
                    },
                )
                or 0.0
            )
            oof_recs.append(r)
            oof_scores_list.append(sc)
        fold_diagnostics.append(
            {
                "fold": f,
                "train_pos": len(tr_pos),
                "train_vis_na": len(tr_na),
                "val_pos": len(va_pos),
                "val_hard_neg": len(va_hn),
                "train_val_group_overlap": grp_overlap,
                "val_pos_in_train": val_pos_in_train,
            }
        )

    X_oof = _recs_to_feature_matrix(oof_recs)
    y_oof = np.array([int(r["answerable"]) for r in oof_recs], dtype=np.float64)
    oof_scores = np.array(oof_scores_list, dtype=np.float64)
    return {
        "evaluation_protocol": "grouped_oof_zero_positive_reuse",
        "used_fitted_positives_in_eval": False,
        "n_folds": eff_folds,
        "n_pos": len(ans_recs),
        "n_hard_neg": len(hn_recs),
        "max_train_val_group_overlap": max_group_overlap,
        "matched_pair_same_fold_rate": round(same_fold_rate, 4),
        "fold_diagnostics": fold_diagnostics,
        "surface_baselines": compute_length_punctuation_baselines(
            [str(r["query"]) for r in ans_recs],
            [str(r["query"]) for r in hn_recs],
        ),
        "raw_top1_auroc": round(_auroc(y_oof, X_oof[:, 0]), 4),
        "standardized_platt_unc_eval": _eval_calibrator_scores(
            y_oof, oof_scores, "Platt chuẩn hóa Z OOF theo nhóm (Matched Hard Negatives)"
        ),
    }


def _eval_calibrator_scores(y: np.ndarray, probs: np.ndarray, name: str) -> dict[str, Any]:
    auroc = _auroc(y, probs)
    auprc = _auprc(y, probs)
    brier = float(np.mean((probs - y) ** 2))
    ece = _ece(y, probs)
    p_c = np.clip(probs, 1e-6, 1.0 - 1e-6)
    nll = float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))

    # Operating thresholds balancing answerable false abstention vs no-answer recall (y==1 answerable)
    neg_scores = probs[y == 0]
    pos_scores = probs[y == 1]
    t_90 = float(np.quantile(neg_scores, 0.90)) + 1e-6 if neg_scores.size else 0.5
    t_100 = float(np.max(neg_scores)) + 1e-6 if neg_scores.size else 0.5
    t_050 = 0.50

    def _op(th: float) -> dict[str, float]:
        ans_rec = float(np.mean(pos_scores >= th)) if pos_scores.size else 0.0
        fa = 1.0 - ans_rec
        na_rec = float(np.mean(neg_scores < th)) if neg_scores.size else 0.0
        fpr = float(np.mean(neg_scores >= th)) if neg_scores.size else 0.0
        return {
            "threshold": round(th, 4),
            "no_answer_recall": round(na_rec, 4),
            "no_answer_fpr": round(fpr, 4),
            "answerable_recall": round(ans_rec, 4),
            "answerable_false_abstention": round(fa, 4),
        }

    # Risk-coverage curve (fraction of accepted queries above threshold -> accuracy = answerable precision)
    rc_curve = []
    for cov in [0.50, 0.70, 0.80, 0.90, 0.95, 1.00]:
        k_acc = max(1, int(round(cov * len(probs))))
        top_idx = np.argsort(-probs)[:k_acc]
        acc_prec = float(np.mean(y[top_idx]))
        risk = 1.0 - acc_prec
        rc_curve.append({"coverage": round(k_acc / len(probs), 3), "precision": round(acc_prec, 4), "risk": round(risk, 4)})

    return {
        "method": name,
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "at_thresh_050": _op(t_050),
        "at_90pct_no_answer_recall": _op(t_90),
        "at_100pct_no_answer_recall": _op(t_100),
        "risk_coverage_curve": rc_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 Evidence Reliability & Hard-Negative Evaluation.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    is_custom_out = out_dir.resolve() != OUT_DIR.resolve()
    p2_cal = _load_calibrator(PHASE2_MODELS_DIR)
    u_est = EventUncertaintyEstimator(
        mode="learned_lgbm_calibrated",
        booster_path=PHASE2_MODELS_DIR / "uncertainty_lgbm.txt",
        calibrator=p2_cal,
    )
    reloc_cfg = {
        "enabled": True,
        "top_n_videos": 5,
        "uncertainty_mode": "learned_lgbm_calibrated",
        "uncertainty_model_path": str(PHASE2_MODELS_DIR / "uncertainty_lgbm.txt"),
        "uncertainty_calibrator": p2_cal,
        "candidate_model_path": str(PHASE2_MODELS_DIR / "candidate_tiou_lgbm.txt"),
        "max_events_to_refine": 2,
        "uncertainty_thresh": 0.35,
    }

    tune_queries, texts = _load_tune200_workload()
    ans_items = [{"id": str(q["query_id"]), "split": "tune_answerable", "query": texts[str(q["query_id"])]} for q in tune_queries[:80]]
    ov_data = json.loads(OV320_PATH.read_text(encoding="utf-8"))
    na_items = [q for q in ov_data["queries"] if q.get("is_no_answer")]

    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    translator = VietnameseToEnglishTranslator(backend="opus_mt", device="cpu", structure_preserving=True)
    try:
        with UnifiedMultimodalSearchPipeline(
            db_path=resolve_env_db_path(),
            faiss_path=resolve_env_faiss_path(),
            device=args.device,
            text_encoder_device="cpu",
            use_disk_cache=False,
            rules_only=True,
            vlm_rerank_enabled=False,
            enable_grounder_v2=True,
            grounder_v2_grid_m=128,
            grounder_v2_dir=GROUNDER_DIR,
            span2d_mode="off",
            multibackbone_features_dir=ROOT / "features/tune",
            multibackbone_dense128_dir=ROOT / "features/tune_dense128",
            lean_vpg_cascade=True,
            coarse_to_fine_top_k=5,
            online_mb_text_encoder=encoder,
            translator=translator,
            selective_reloc_config=reloc_cfg,
        ) as pipe:
            ans_recs = _extract_records(ans_items, is_answerable=1, pipe=pipe, u_est=u_est)
            na_recs = _extract_records(na_items, is_answerable=0, pipe=pipe, u_est=u_est)
    finally:
        translator.unload()
        encoder.unload()

    all_recs = ans_recs + na_recs
    # Deterministic literal abstention layer (Stage 1)
    lit_na = [r for r in na_recs if r["has_required_literal"]]
    lit_na_caught = sum(1 for r in lit_na if not r["literal_verified"])

    # Visual + Uncertainty OOD calibration (Stage 2) across all queries AND non-literal queries
    vis_recs = [r for r in all_recs if not (r["answerable"] == 0 and r["has_required_literal"])]
    X_all = np.array([[r["raw_top1"], r["raw_z"], r["margin"], r["energy"], -r["mean_unc"]] for r in vis_recs], dtype=np.float64)
    y_all = np.array([r["answerable"] for r in vis_recs], dtype=np.float64)
    raw_s = X_all[:, 0]
    energy_s = X_all[:, 3]

    # Stratified 5-fold CV OOF evaluation
    rng = np.random.default_rng(SEED)
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds = np.zeros((len(y_all),), dtype=np.int64)
    for rank_i, idx in enumerate(pos_idx):
        folds[idx] = rank_i % 5
    for rank_i, idx in enumerate(neg_idx):
        folds[idx] = rank_i % 5

    oof_raw = np.zeros_like(y_all)
    oof_energy = np.zeros_like(y_all)
    oof_temp = np.zeros_like(y_all)
    oof_platt_std = np.zeros_like(y_all)
    oof_iso = np.zeros_like(y_all)

    for f in range(5):
        tr, va = folds != f, folds == f
        # Rescale raw cosine & energy into [0,1] using min-max on train fold for baseline reference
        r_lo, r_hi = float(np.percentile(raw_s[tr], 5)), float(np.percentile(raw_s[tr], 95))
        oof_raw[va] = np.clip((raw_s[va] - r_lo) / max(1e-6, r_hi - r_lo), 0.0, 1.0)
        e_lo, e_hi = float(np.percentile(energy_s[tr], 5)), float(np.percentile(energy_s[tr], 95))
        oof_energy[va] = np.clip((energy_s[va] - e_lo) / max(1e-6, e_hi - e_lo), 0.0, 1.0)

        # Temperature scaling on standardized raw_top1
        mu_r, sd_r = float(np.mean(raw_s[tr])), max(1e-6, float(np.std(raw_s[tr])))
        t_val, b_val = _fit_temp_scale((raw_s[tr] - mu_r) / sd_r, y_all[tr])
        oof_temp[va] = _sigmoid(((raw_s[va] - mu_r) / sd_r) / t_val + b_val)

        # Standardized Logistic / Platt OOD + Uncertainty
        mu_x, sd_x, w_x, b_x = _fit_logistic_standardized(X_all[tr], y_all[tr], l2=2.0)
        oof_platt_std[va] = _sigmoid(((X_all[va] - mu_x) / sd_x) @ w_x + b_x)
        tr_logits_for_iso = ((X_all[tr] - mu_x) / sd_x) @ w_x + b_x
        va_logits_for_iso = ((X_all[va] - mu_x) / sd_x) @ w_x + b_x
        kx, ky = _pav_isotonic_fit(tr_logits_for_iso, y_all[tr])
        oof_iso[va] = np.interp(va_logits_for_iso, kx, ky)

    results = {
        "seed": SEED,
        "track": "api_evidence_reliability_auxiliary_track",
        "dataset": {"tune_answerable_n": len(ans_recs), "no_answer_total_n": len(na_recs), "no_answer_literal_n": len(lit_na), "no_answer_visual_ood_n": int(np.sum(y_all == 0))},
        "surface_baselines_ov320": compute_length_punctuation_baselines(
            [r["query"] for r in vis_recs if r["answerable"] == 1],
            [r["query"] for r in vis_recs if r["answerable"] == 0],
        ),
        "stage1_literal_gate": {"total_literal_no_answer": len(lit_na), "exact_missing_detected": lit_na_caught, "recall": round(lit_na_caught / max(1, len(lit_na)), 4)},
        "stage2_oof_visual_ood_methods": {
            "raw_top1_minmax": _eval_calibrator_scores(y_all, oof_raw, "Điểm cosine thô ban đầu (Baseline)"),
            "energy_ood": _eval_calibrator_scores(y_all, oof_energy, "Điểm năng lượng LogSumExp (OOD)"),
            "temperature_scaling": _eval_calibrator_scores(y_all, oof_temp, "Temperature Scaling (Chuẩn hóa Z)"),
            "standardized_platt_unc": _eval_calibrator_scores(y_all, oof_platt_std, "Platt chuẩn hóa Z + Bất định OOF (Đề xuất)"),
            "isotonic_pav_unc": _eval_calibrator_scores(y_all, oof_iso, "Hồi quy Isotonic PAV + Bất định OOF"),
        },
        "historical_phase6_reference": {"raw_top1_auroc": 0.8411, "unstandardized_calibrated_auroc": 0.7146, "false_abstention_cal": 0.4833},
    }
    # Fit canonical full calibrator artifact for exact API parity (Phase 8 standardized Platt)
    mu_full, sd_full, w_full, b_full = _fit_logistic_standardized(X_all, y_all, l2=2.0)
    cal_artifact = {
        "schema": "phase8_standardized_platt",
        "name": "phase8_platt_std_unc",
        "version": "2026.12.14",
        "feature_names": ["raw_top1", "raw_z", "margin", "energy", "neg_mean_unc"],
        "mean": [round(float(v), 8) for v in mu_full.tolist()],
        "std": [round(float(v), 8) for v in sd_full.tolist()],
        "weights": [round(float(v), 8) for v in w_full.tolist()],
        "intercept": round(float(b_full), 8),
        "unknown_thresh": 0.50,
    }
    (out_dir / "evidence_calibrator.json").write_text(json.dumps(cal_artifact, indent=2), encoding="utf-8")
    # Parity check on sample 0
    if len(vis_recs) > 0:
        sample_f = {
            "raw_top1": vis_recs[0]["raw_top1"],
            "raw_z": vis_recs[0]["raw_z"],
            "margin": vis_recs[0]["margin"],
            "energy": vis_recs[0]["energy"],
            "neg_mean_unc": -vis_recs[0]["mean_unc"],
        }
        expected_p = float(_sigmoid(((X_all[0] - mu_full) / sd_full) @ w_full + b_full))
        served_p = float(score_evidence_calibrator(cal_artifact, sample_f) or 0.0)
        results["calibrator_parity_check"] = {
            "offline_score": round(expected_p, 4),
            "serving_score": round(served_p, 4),
            "abs_diff": round(abs(expected_p - served_p), 6),
        }

    # Matched hard-negative track (prevents word/period-count shortcut)
    hn_items = build_matched_hard_negatives(ans_items, seed=SEED)
    with UnifiedMultimodalSearchPipeline(
        db_path=resolve_env_db_path(),
        faiss_path=resolve_env_faiss_path(),
        device=args.device,
        text_encoder_device="cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_grid_m=128,
        grounder_v2_dir=GROUNDER_DIR,
        span2d_mode="off",
        multibackbone_features_dir=ROOT / "features/tune",
        multibackbone_dense128_dir=ROOT / "features/tune_dense128",
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=5,
        online_mb_text_encoder=encoder,
        translator=translator,
        selective_reloc_config=reloc_cfg,
    ) as pipe_hn:
        hn_recs = _extract_records(hn_items, is_answerable=0, pipe=pipe_hn, u_est=u_est)
    vis_na_recs = [r for r in vis_recs if int(r["answerable"]) == 0]
    results["api_hard_negative_track"] = evaluate_grouped_oof_with_hard_negatives(
        ans_recs,
        vis_na_recs,
        hn_recs,
        n_folds=5,
        seed=SEED,
    )
    (out_dir / "evidence_reliability.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if is_custom_out:
        print(f"[phase8] Saved {out_dir / 'evidence_reliability.json'}", flush=True)
        return

    md = [
        "# Kết quả Hiệu chuẩn Độ tin cậy Bằng chứng & Từ chối Truy vấn Không đáp án (Phase 8)\n",
        f"- **Phân tách 2 tầng:** Tầng 1 xác minh exact literal (`{lit_na_caught}/{len(lit_na)}` = {results['stage1_literal_gate']['recall']*100:.1f}% phát hiện `unknown` tiền định); Tầng 2 đánh giá 5-fold CV OOF trên `{len(ans_recs)}` truy vấn trả lời được vs `{int(np.sum(y_all == 0))}` truy vấn không đáp án trực quan (khắc phục lỗi thiếu chuẩn hóa feature khiến AUROC cũ sụt `0.8411 -> 0.7146` và từ chối nhầm `48.3%`).\n",
        "| Phương pháp | AUROC | AUPRC | Brier ↓ | ECE ↓ | NLL ↓ | Từ chối nhầm @90% NaRec ↓ | Từ chối nhầm @0.50 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_obj in results["stage2_oof_visual_ood_methods"].values():
        md.append(
            f"| {m_obj['method']} | {m_obj['auroc']:.4f} | {m_obj['auprc']:.4f} | "
            f"{m_obj['brier']:.4f} | {m_obj['ece']:.4f} | {m_obj['nll']:.4f} | "
            f"{m_obj['at_90pct_no_answer_recall']['answerable_false_abstention']*100:.2f}% | "
            f"{m_obj['at_thresh_050']['answerable_false_abstention']*100:.2f}% |"
        )
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase8] Saved {OUT_DIR / 'evidence_reliability.json'} & {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
