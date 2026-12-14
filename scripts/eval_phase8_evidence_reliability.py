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

import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from scripts.benchmark_local_unified import select_representative_moments_by_video
from scripts.run_corrected_relocalization_ablation import _load_calibrator
from scripts.run_phase9_ablations import _load_tune200_workload
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.localization.selective_relocalization import (
    EventUncertaintyEstimator,
    extract_event_uncertainty_features,
)
from videntra.query.rules import RuleBasedQueryParser
from videntra.query.translator import VietnameseToEnglishTranslator
from videntra.ranking.evidence_reliability import extract_required_literals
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
        raw_top1 = pool_raw[0] if pool_raw else 0.0
        raw_top2 = pool_raw[1] if len(pool_raw) >= 2 else raw_top1
        raw_mean = float(np.mean(pool_raw)) if pool_raw else 0.0
        raw_std = max(1e-6, float(np.std(pool_raw))) if len(pool_raw) >= 2 else 1.0
        raw_z = (raw_top1 - raw_mean) / raw_std
        margin = raw_top1 - raw_top2
        # Energy score on top-5 raw scores (Liu et al. NeurIPS 2020)
        top5 = np.asarray(pool_raw[:5], dtype=np.float64)
        temp_e = 0.05
        m_e = float(np.max(top5)) if top5.size else 0.0
        energy = float(temp_e * (m_e / temp_e + np.log(np.sum(np.exp(np.clip((top5 - m_e) / temp_e, -30.0, 0.0)))))) if top5.size else 0.0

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
            )
            lit_matched = bool(lit_res.get("verified_all") and lit_res.get("matched_in_scope"))

        recs.append({
            "id": str(item.get("id") or item.get("query_id")),
            "split": str(item.get("split", "tune")),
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
            device="cuda",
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
        "dataset": {"tune_answerable_n": len(ans_recs), "no_answer_total_n": len(na_recs), "no_answer_literal_n": len(lit_na), "no_answer_visual_ood_n": int(np.sum(y_all == 0))},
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
    (OUT_DIR / "evidence_reliability.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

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
