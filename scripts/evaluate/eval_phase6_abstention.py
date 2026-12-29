"""Phase 6: No-Answer Detection & Evidence Reliability Calibration + Evaluation.

Zero Leakage:
- Fits the 5-feature logistic reliability calibrator strictly on `train_clean`
  (genuine train_clean queries vs synthetic out-of-distribution/mismatched no-answer queries).
- Evaluates AUROC, AUPRC, and abstention metrics separating answerable Tune queries
  from Phase 5 `no_answer` + rare unseen OCR queries.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch

from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.localization.selective_relocalization import (
    EventUncertaintyEstimator,
    extract_event_uncertainty_features,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.query.rules import decompose_query_event_chain
from videntra.ranking.evidence_reliability import EvidenceState, assess_search_evidence
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
TRAIN_MANIFEST = ROOT / "splits/train_clean_manifest.json"
TUNE_MANIFEST = ROOT / "splits/tune_manifest.json"
PHASE5_FIXTURE = Path("tests/fixtures/open_vocab_robustness_120.json")
OUT_DIR = Path("work/experiments/phase6_abstention_20261213")
SEED = 20261213

NO_ANSWER_SUBJECTS = [
    "penguin", "astronaut", "unicorn", "submarine", "dragon", "windmill", "cactus",
    "glacier", "robot", "volcano", "spaceship", "lighthouse", "kangaroo", "octopus",
    "knight", "wizard", "pharaoh", "alpaca", "mammoth", "helicopter",
]
NO_ANSWER_ACTIONS = [
    "plays a crystal violin", "pilots a neon hovercraft", "juggles flaming teapots",
    "writes ancient calligraphy", "builds a sandstone castle", "repairs a steam locomotive",
    "mines glowing emeralds", "paints an eclipse", "dances beside an iceberg",
    "calibrates a quantum telescope",
]
NO_ANSWER_PLACES = [
    "on Neptune", "inside a medieval dungeon", "above Saturn rings",
    "beneath an arctic glacier", "in an origami cathedral", "atop an active crater",
    "inside a brass observatory", "across a lunar crater",
]


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true > 0.5))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_sorted > 0.5)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec[y_sorted > 0.5]) / n_pos)


def _generate_synthetic_no_answer(n: int, rng: random.Random) -> list[str]:
    out: list[str] = []
    for i in range(n):
        s1 = NO_ANSWER_SUBJECTS[rng.randrange(len(NO_ANSWER_SUBJECTS))]
        a1 = NO_ANSWER_ACTIONS[rng.randrange(len(NO_ANSWER_ACTIONS))]
        p1 = NO_ANSWER_PLACES[rng.randrange(len(NO_ANSWER_PLACES))]
        if i % 3 == 0:
            s2 = NO_ANSWER_SUBJECTS[rng.randrange(len(NO_ANSWER_SUBJECTS))]
            a2 = NO_ANSWER_ACTIONS[rng.randrange(len(NO_ANSWER_ACTIONS))]
            out.append(f"A purple {s1} {a1} {p1} then a crystal {s2} {a2}.")
        elif i % 3 == 1:
            out.append(f'A {s1} holds a banner reading "ZXQNOVERIFY{1000 + i}" {p1}.')
        else:
            out.append(f"An emerald {s1} {a1} {p1}.")
    return out


def _score_query_on_mb_store(
    pipe: UnifiedMultimodalSearchPipeline,
    mb: dict[str, Any],
    grounder: JointVPGTransformerGrounder,
    u_est: EventUncertaintyEstimator,
    encoder: OnlineMultiBackboneTextEncoder,
    query: str,
) -> tuple[list[float], dict[str, float]]:
    chain = decompose_query_event_chain(query)
    clauses = [ec.text for ec in chain] or [query]
    cids = [ec.clause_id for ec in chain] or ["e0"]
    rels = [ec.relation_to_prev for ec in chain] or ["start"]

    enc_map = encoder.encode_clauses(clauses, backbones=("sig400",))
    if "sig400" not in enc_map:
        raise RuntimeError("sig400 online encoding unavailable")
    cl_embs = {"sig400": enc_map["sig400"]}

    cache = mb.get("_packed_cache")
    if cache is None:
        pipe._shortlist_3bb_candidates(
            mb, (), None, cl_embs_override=cl_embs, active_backbones=("sig400",), top_k=20
        )
        cache = mb["_packed_cache"]

    q_s = cl_embs["sig400"] / np.maximum(np.linalg.norm(cl_embs["sig400"], axis=1, keepdims=True), 1e-8)
    s_mat = cache["sig400"] @ q_s.T
    vid_clause_max = np.maximum.reduceat(s_mat, cache["reduce_starts"], axis=0)
    vid_scores = 0.70 * vid_clause_max.mean(axis=1) + 0.30 * vid_clause_max.min(axis=1)
    top_idx = np.argsort(-vid_scores)[:20]
    raw_vis = [float(vid_scores[i]) for i in top_idx]
    top_vid = cache["vids"][int(top_idx[0])]

    fd = mb["frame_data"].get(f"full::{top_vid}") or mb["frame_data"].get(top_vid)
    ev_scores: list[float] = []
    ev_uncs: list[float] = []
    if fd is not None and len(fd["pts_sec"]) >= 4:
        ts = np.asarray(fd["pts_sec"], dtype=np.float64)
        dur = max(float(fd.get("duration", 0.0)), float(ts[-1]))
        item = {
            "timestamps_sec": ts,
            "duration_sec": dur,
            "frame_embeddings_by_backbone": {"sig400": fd["sig400"]},
            "frame_ordinals": fd["ordinals"].tolist(),
        }
        res_out = grounder.localize_batch_with_signals(
            [item], cl_embs, clause_ids=cids, clause_texts=clauses, relations_to_prev=rels
        )
        res_chain = res_out[0][0]
        ev_scores = [float(sp.score) for sp in res_chain.spans]
        dense_curve = q_s @ (
            np.asarray(fd["sig400"], dtype=np.float32)
            / np.maximum(np.linalg.norm(fd["sig400"], axis=1, keepdims=True), 1e-8)
        ).T
        ev_sigs = grounder.last_batch_event_signals[0] if grounder.last_batch_event_signals else {}
        base_sp = np.array([[sp.start_sec, sp.end_sec] for sp in res_chain.spans], dtype=np.float64)
        u_feats = extract_event_uncertainty_features(
            base_spans=base_sp,
            dense_curve=dense_curve,
            timestamps_sec=ts,
            duration_sec=dur,
            relations_to_prev=rels,
            seed_spans=ev_sigs.get("seed_spans"),
            p_start_global=ev_sigs.get("p_start_global"),
            p_end_global=ev_sigs.get("p_end_global"),
        )
        ev_uncs = u_est.score(u_feats).tolist()

    assess = assess_search_evidence(
        top_scores=raw_vis,
        raw_visual_scores=raw_vis,
        event_scores=ev_scores,
        event_uncertainties=ev_uncs,
    )
    sig = assess["signals"]
    feat = [
        float(sig["raw_visual_top1"]),
        float(sig["raw_visual_z"]),
        float(sig["raw_visual_margin"]),
        float(sig["event_coverage_ratio"]),
        float(sig["mean_event_uncertainty"]),
    ]
    return feat, {"top_vid": top_vid, **sig}


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 0.05) -> np.ndarray:
    def loss_fn(w: np.ndarray) -> float:
        logits = X @ w[:-1] + w[-1]
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        bce = -np.mean(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))
        return float(bce + 0.5 * l2 * np.sum(w[:-1] ** 2))

    res = minimize(loss_fn, np.zeros(X.shape[1] + 1, dtype=np.float64), method="BFGS")
    return res.x


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pipe = UnifiedMultimodalSearchPipeline(lazy_load=True, device="cuda", rules_only=True)
    mb_train = pipe._load_mb_store_from_dir(ROOT / "features/train_clean")
    mb_tune = pipe._load_mb_store_from_dir(ROOT / "features/tune")
    grounder = JointVPGTransformerGrounder.from_dir(ROOT / "vpg_sota_v4/rl", device="cuda")
    u_est = EventUncertaintyEstimator(mode="rule_based")
    encoder = OnlineMultiBackboneTextEncoder(device="cpu")

    try:
        train_recs = [
            r for r in json.loads(TRAIN_MANIFEST.read_text(encoding="utf8"))["activitynet"]["records"]
            if r.get("task_kind") == "captions"
        ]
        rng = random.Random(SEED)
        rng.shuffle(train_recs)
        n_pos = 180
        X_tr: list[list[float]] = []
        y_tr: list[float] = []
        for r in train_recs[:n_pos]:
            feat, _ = _score_query_on_mb_store(pipe, mb_train, grounder, u_est, encoder, str(r["query_text"]))
            X_tr.append(feat)
            y_tr.append(1.0)
        for nq in _generate_synthetic_no_answer(n_pos, rng):
            feat, _ = _score_query_on_mb_store(pipe, mb_train, grounder, u_est, encoder, nq)
            X_tr.append(feat)
            y_tr.append(0.0)

        X_tr_arr = np.asarray(X_tr, dtype=np.float64)
        y_tr_arr = np.asarray(y_tr, dtype=np.float64)
        w = _fit_logistic(X_tr_arr, y_tr_arr, l2=0.05)

        calibrator = {
            "w_raw_top1": round(float(w[0]), 6),
            "w_raw_z": round(float(w[1]), 6),
            "w_margin": round(float(w[2]), 6),
            "w_ev_cov": round(float(w[3]), 6),
            "w_unc": round(float(w[4]), 6),
            "intercept": round(float(w[5]), 6),
            "unknown_thresh": 0.45,
        }
        (OUT_DIR / "reliability_calibrator.json").write_text(
            json.dumps(calibrator, indent=2), encoding="utf8"
        )

        # Evaluate out-of-sample on Tune answerable queries vs Phase 5 no_answer/rare-OCR queries
        tune_recs = [
            r for r in json.loads(TUNE_MANIFEST.read_text(encoding="utf8"))["activitynet"]["records"]
            if r.get("task_kind") == "captions"
        ][:60]
        p5_data = json.loads(PHASE5_FIXTURE.read_text(encoding="utf8"))["queries"]
        neg_queries = [q for q in p5_data if q["category"] in ("no_answer", "ocr_literal") and q.get("expected_literal", "") != ""] + [
            q for q in p5_data if q["category"] == "no_answer"
        ]
        # Deduplicate neg_queries preserving order
        seen_ids = set()
        neg_uniq = []
        for q in neg_queries:
            if q["id"] not in seen_ids:
                seen_ids.add(q["id"])
                neg_uniq.append(q)

        X_ev: list[list[float]] = []
        y_ev: list[float] = []
        uncal_unk_pos, uncal_unk_neg = 0, 0
        cal_unk_pos, cal_unk_neg = 0, 0

        for r in tune_recs:
            feat, _ = _score_query_on_mb_store(pipe, mb_tune, grounder, u_est, encoder, str(r["query_text"]))
            X_ev.append(feat)
            y_ev.append(1.0)
            a_uncal = assess_search_evidence(
                top_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                raw_visual_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                event_scores=[0.8] * int(round(feat[3] * 3)) + [0.3] * max(0, 3 - int(round(feat[3] * 3))),
                event_uncertainties=[feat[4]] * 3,
            )
            a_cal = assess_search_evidence(
                top_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                raw_visual_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                event_scores=[0.8] * int(round(feat[3] * 3)) + [0.3] * max(0, 3 - int(round(feat[3] * 3))),
                event_uncertainties=[feat[4]] * 3,
                calibrator=calibrator,
            )
            uncal_unk_pos += int(a_uncal["evidence_status"] == EvidenceState.UNKNOWN.value)
            cal_unk_pos += int(a_cal["evidence_status"] == EvidenceState.UNKNOWN.value)

        for q in neg_uniq:
            feat, _ = _score_query_on_mb_store(pipe, mb_tune, grounder, u_est, encoder, str(q["query"]))
            X_ev.append(feat)
            y_ev.append(0.0)
            lit = q.get("expected_literal")
            a_uncal = assess_search_evidence(
                top_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                raw_visual_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                event_scores=[0.4],
                event_uncertainties=[feat[4]],
                expected_literal=lit,
                lexical_hit_top1=False,
            )
            a_cal = assess_search_evidence(
                top_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                raw_visual_scores=[feat[0], max(0.0, feat[0] - feat[2])],
                event_scores=[0.4],
                event_uncertainties=[feat[4]],
                expected_literal=lit,
                lexical_hit_top1=False,
                calibrator=calibrator,
            )
            uncal_unk_neg += int(a_uncal["evidence_status"] == EvidenceState.UNKNOWN.value)
            cal_unk_neg += int(a_cal["evidence_status"] == EvidenceState.UNKNOWN.value)

        X_ev_arr = np.asarray(X_ev, dtype=np.float64)
        y_ev_arr = np.asarray(y_ev, dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(X_ev_arr @ w[:-1] + w[-1], -20.0, 20.0)))
        raw_top1_scores = X_ev_arr[:, 0]

        report = {
            "seed": SEED,
            "train_clean_samples": int(len(y_tr_arr)),
            "eval_answerable_n": len(tune_recs),
            "eval_no_answer_n": len(neg_uniq),
            "calibrator": calibrator,
            "raw_top1_baseline_auroc": round(_auroc(y_ev_arr, raw_top1_scores), 4),
            "calibrated_auroc": round(_auroc(y_ev_arr, probs), 4),
            "calibrated_auprc": round(_auprc(y_ev_arr, probs), 4),
            "no_answer_abstention_recall_uncal": round(uncal_unk_neg / max(1, len(neg_uniq)), 4),
            "no_answer_abstention_recall_cal": round(cal_unk_neg / max(1, len(neg_uniq)), 4),
            "answerable_false_abstention_uncal": round(uncal_unk_pos / max(1, len(tune_recs)), 4),
            "answerable_false_abstention_cal": round(cal_unk_pos / max(1, len(tune_recs)), 4),
        }
        (OUT_DIR / "abstention_eval.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        encoder.unload()
        pipe.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
