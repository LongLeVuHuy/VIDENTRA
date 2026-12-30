"""Phase 6 Adaptive Grounding & Multi-Hypothesis Re-Localization Experiments (Zero-Leakage).

Protocol & Zero-Leakage:
- Trains Stage-1 OOF uncertainty calibrators and Stage-2 `debiased` LightGBM
  `lambdarank` candidate ranker strictly on `train_clean` (2,400 captions,
  source-group-disjoint cross-fitting).
- Captures frozen Tune 200q retrieval & VPG signals once (or reuses provenance-
  matched cache under `work/experiments/phase6_adaptive_grounding_20261214/`).
- Evaluates Protocol A controlled ablations (`G0..G4`):
  G0: Frozen VPG 3-BB baseline
  G1: Candidate generator reachability (`full_selective` vs `vpg_multihyp`)
  G2: Adaptive refinement budget + anchor sensitivity + DP vs no-DP
  G3: Unbalanced Sinkhorn OT multi-hypothesis candidates
  G4: Strict-overlap-aware chain DP Pareto sweep (`Strict FC@1` vs `FC@1`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import lightgbm as lgb
import numpy as np
import psutil
from scipy.optimize import minimize
import torch

from videntra.benchmarks.tune_workloads import load_tune200_workload
from videntra.evaluation.moment_selection import select_representative_moments_by_video
from videntra.evaluation.relocalization_metrics import (
    score_and_decompose_predictions as _score_and_decompose,
)
from videntra.localization.selective_relocalization import (
    load_uncertainty_calibrator as _load_calibrator,
)
from videntra.runtime.telemetry import collect_hardware_info as _hardware_info

_TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
_TUNE_IDS = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")


def _load_tune200_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    return load_tune200_workload(_TUNE_MANIFEST, _TUNE_IDS, expected_count=200)
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import (
    compute_tiou,
    paired_source_group_bootstrap_ci,
)
from videntra.evaluation.provenance import (
    aggregate_k_ge_4,
    atomic_write_json,
    can_resume_run,
    compute_run_fingerprint,
    evaluate_promotion_guardrails,
    hash_predictions,
    mark_run_completed,
)
from videntra.localization.selective_relocalization import (
    DEBIASED_CANDIDATE_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    UNCERTAINTY_FEATURE_NAMES,
    CandidateSpanQualityScorer,
    EventUncertaintyEstimator,
    compute_event_frame_ot_alignment,
    compute_frame_change_points,
    extract_debiased_candidate_features,
    extract_event_uncertainty_features,
    generate_event_span_candidates,
    selective_relocalize_chain,
    uncertainty_feature_schema_sha256,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.retrieval.unified_pipeline import (
    UnifiedMultimodalSearchPipeline,
    canonicalize_captured_frame_ledger,
)

ROOT = Path("work/activitynet_videocomp_20261124")
TRAIN_MANIFEST = ROOT / "splits/train_clean_manifest.json"
MANIFEST = ROOT / "splits/tune_manifest.json"
GROUNDER_DIR = ROOT / "vpg_sota_v4/rl"
PHASE2_MODELS_DIR = Path("work/experiments/phase2_models_20261214")
OUT_ROOT = Path("work/experiments/phase6_adaptive_grounding_20261214")
MODELS_DIR = OUT_ROOT / "models"
CAPTURE_CACHE = OUT_ROOT / "tune200_vpg4_capture.pt"
SEED = 20261213


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _fit_platt_from_logits(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        p = np.clip(_sigmoid(a * logits + b), 1e-6, 1.0 - 1e-6)
        loss = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        reg = 1e-4 * ((a - 1.0) ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(_nll, np.array([1.0, 0.0], dtype=np.float64), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _group_kfold_assign(groups: list[str], n_folds: int = 5) -> np.ndarray:
    unique = sorted(set(groups))
    g_to_f = {g: i % n_folds for i, g in enumerate(unique)}
    return np.array([g_to_f[g] for g in groups], dtype=np.int64)


def _train_debiased_ranker_on_train_clean(seed: int = SEED) -> tuple[Path, dict[str, Any]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ranker_path = MODELS_DIR / "candidate_ranker_lgbm.txt"
    summary_path = MODELS_DIR / "ranker_training_summary.json"
    ranker_fp = compute_run_fingerprint(
        {
            "stage": "train_debiased_ranker",
            "seed": seed,
            "grounder_dir": str(GROUNDER_DIR),
            "schema_version": FEATURE_SCHEMA_VERSION,
            "debiased_features": list(DEBIASED_CANDIDATE_FEATURE_NAMES),
            "uncertainty_features": list(UNCERTAINTY_FEATURE_NAMES),
        },
        file_paths={
            "train_manifest": TRAIN_MANIFEST,
            **{f"ckpt_{p.name}": p for p in sorted(GROUNDER_DIR.glob("*.pt"))},
        },
    )["fingerprint_sha256"]
    if ranker_path.is_file() and summary_path.is_file():
        try:
            existing_sum = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                existing_sum.get("input_fingerprint_sha256") == ranker_fp
                and existing_sum.get("ranker_sha256") == compute_run_fingerprint({}, {"ranker": ranker_path})["components"]["files"]["ranker"]
            ):
                return ranker_path, existing_sum
        except Exception:
            pass

    t0 = perf_counter()
    data_cache = MODELS_DIR / "train_clean_debiased_cache.npz"
    if data_cache.is_file():
        npz = np.load(data_cache, allow_pickle=False)
        X_u = npz["X_u"]
        y_u = npz["y_u"]
        u_groups = [str(x) for x in npz["u_groups"].tolist()]
        X_c = npz["X_c"]
        y_tiou = npz["y_tiou"]
        y_rel = npz["y_rel"]
        c_u_indices = npz["c_u_indices"].tolist()
        c_group_sizes = npz["c_group_sizes"].tolist()
        c_sgids = [str(x) for x in npz["c_sgids"].tolist()]
        n_ev_total = int(npz["n_ev_total"])
        n_ev_base_ok = int(npz["n_ev_base_ok"])
        n_ev_oracle_ok = int(npz["n_ev_oracle_ok"])
    else:
        rng = np.random.default_rng(seed)
        helper = UnifiedMultimodalSearchPipeline(lazy_load=True, device="cuda", rules_only=True)
        mb_train = helper._load_mb_store_from_dir(ROOT / "features/train_clean")
        grounder = JointVPGTransformerGrounder.from_dir(GROUNDER_DIR, device="cuda")

        manifest = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
        records = [r for r in manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
        tmap, norm_tmap, norm_fn, tvecs, fdata = (
            mb_train["tmap"], mb_train["norm_tmap"], mb_train["norm_fn"], mb_train["tvecs"], mb_train["frame_data"]
        )

        u_rows: list[np.ndarray] = []
        u_labels: list[float] = []
        u_groups = []

        c_rows: list[np.ndarray] = []
        c_tious: list[float] = []
        c_relevances: list[int] = []
        c_u_indices = []
        c_group_sizes = []
        c_sgids = []

        n_ev_total = 0
        n_ev_base_ok = 0
        n_ev_oracle_ok = 0

        try:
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

                bb_views = [("pe_bigg", "pe_l", "sig400")]
                if rng.random() < 0.35:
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
                    ss_mat = sigs.get("seed_spans")
                    ip_mat = sigs.get("inside_probs")
                    ot_plan, ot_spans = compute_event_frame_ot_alignment(dense_curve, ts, duration_sec=dur)
                    k_ev = len(evs)

                    for k, ev in enumerate(evs):
                        gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
                        bs, be = float(base_spans[k, 0]), float(base_spans[k, 1])
                        base_tiou = compute_tiou(bs, be, gs, ge)
                        u_idx = len(u_rows)
                        u_rows.append(u_mat[k])
                        u_labels.append(1.0 if base_tiou < 0.5 else 0.0)
                        u_groups.append(sgid)

                        ps_r = ps_mat[k] if ps_mat is not None else None
                        pe_r = pe_mat[k] if pe_mat is not None else None
                        ss_r = ss_mat[:, k, :] if (ss_mat is not None and ss_mat.ndim == 3 and k < ss_mat.shape[1]) else None
                        ip_r = ip_mat[k] if (ip_mat is not None and k < len(ip_mat)) else None
                        ot_r = ot_plan[k] if (ot_plan.ndim == 2 and k < ot_plan.shape[0]) else None
                        ot_sp = ot_spans[k] if k < len(ot_spans) else None

                        cands = generate_event_span_candidates(
                            event_idx=k,
                            base_spans=base_spans,
                            dense_curve=dense_curve[k],
                            frame_embeddings=f_mean,
                            timestamps_sec=ts,
                            duration_sec=dur,
                            p_start_row=ps_r,
                            p_end_row=pe_r,
                            seed_spans_event=ss_r,
                            inside_prob_row=ip_r,
                            ot_span=ot_sp,
                            mode="vpg_multihyp",
                        )
                        if bbs == ("pe_bigg", "pe_l", "sig400"):
                            n_ev_total += 1
                            if base_tiou >= 0.5:
                                n_ev_base_ok += 1
                            if max(compute_tiou(cs, ce, gs, ge) for cs, ce in cands) >= 0.5:
                                n_ev_oracle_ok += 1

                        if len(cands) < 2:
                            continue
                        c_group_sizes.append(len(cands))
                        c_sgids.append(sgid)
                        for cs_span in cands:
                            cf = extract_debiased_candidate_features(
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
                                inside_prob_row=ip_r,
                                ot_row=ot_r,
                            )
                            tiou_val = float(compute_tiou(cs_span[0], cs_span[1], gs, ge))
                            c_rows.append(cf)
                            c_tious.append(tiou_val)
                            c_relevances.append(int(min(10, max(0, round(tiou_val * 10.0)))))
                            c_u_indices.append(u_idx)

                if (idx_r + 1) % 600 == 0:
                    print(f"[train_debiased] processed {idx_r + 1}/{len(records)} captions", flush=True)
        finally:
            try:
                grounder.unload()
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        X_u = np.asarray(u_rows, dtype=np.float64)
        y_u = np.asarray(u_labels, dtype=np.float64)
        X_c = np.asarray(c_rows, dtype=np.float64)
        y_tiou = np.asarray(c_tious, dtype=np.float64)
        y_rel = np.asarray(c_relevances, dtype=np.int32)
        np.savez_compressed(
            data_cache,
            X_u=X_u,
            y_u=y_u,
            u_groups=np.asarray(u_groups, dtype=str),
            X_c=X_c,
            y_tiou=y_tiou,
            y_rel=y_rel,
            c_u_indices=np.asarray(c_u_indices, dtype=np.int64),
            c_group_sizes=np.asarray(c_group_sizes, dtype=np.int32),
            c_sgids=np.asarray(c_sgids, dtype=str),
            n_ev_total=np.int64(n_ev_total),
            n_ev_base_ok=np.int64(n_ev_base_ok),
            n_ev_oracle_ok=np.int64(n_ev_oracle_ok),
        )

    u_folds = _group_kfold_assign(u_groups, n_folds=5)
    oof_unc = np.zeros((X_u.shape[0],), dtype=np.float64)

    u_params = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 40,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "feature_fraction": 0.85,
        "lambda_l2": 3.0,
        "seed": seed,
        "verbose": -1,
    }
    for f in range(5):
        tr = u_folds != f
        va = u_folds == f
        ds_tr = lgb.Dataset(X_u[tr], label=y_u[tr])
        mdl = lgb.train(u_params, ds_tr, num_boost_round=240)
        # Inner-fold Platt on raw logits to keep OOF uncertainty strictly out-of-sample
        tr_logits = np.asarray(mdl.predict(X_u[tr], raw_score=True), dtype=np.float64)
        a_f, b_f = _fit_platt_from_logits(tr_logits, y_u[tr])
        va_logits = np.asarray(mdl.predict(X_u[va], raw_score=True), dtype=np.float64)
        oof_unc[va] = _sigmoid(a_f * va_logits + b_f)

    u_col_idx = DEBIASED_CANDIDATE_FEATURE_NAMES.index("event_uncertainty")
    X_c[:, u_col_idx] = oof_unc[np.asarray(c_u_indices, dtype=np.int64)]

    # 5-fold group CV for lambdarank evaluation
    g_folds = _group_kfold_assign(c_sgids, n_folds=5)
    group_sizes = np.asarray(c_group_sizes, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(group_sizes)])

    oof_rank_tiou: list[float] = []
    oof_base_tiou: list[float] = []
    r_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [1, 3],
        "learning_rate": 0.03,
        "num_leaves": 23,
        "max_depth": 5,
        "min_data_in_leaf": 40,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "feature_fraction": 0.85,
        "lambda_l2": 4.0,
        "seed": seed,
        "verbose": -1,
    }
    for f in range(5):
        tr_rows, va_rows = [], []
        tr_gs, va_gs = [], []
        va_g_idxs = []
        for gi in range(len(group_sizes)):
            s_i, e_i = int(offsets[gi]), int(offsets[gi + 1])
            if g_folds[gi] == f:
                va_rows.append(np.arange(s_i, e_i))
                va_gs.append(int(group_sizes[gi]))
                va_g_idxs.append((s_i, e_i))
            else:
                tr_rows.append(np.arange(s_i, e_i))
                tr_gs.append(int(group_sizes[gi]))
        tr_idx = np.concatenate(tr_rows)
        va_idx = np.concatenate(va_rows)
        ds_r_tr = lgb.Dataset(X_c[tr_idx], label=y_rel[tr_idx], group=tr_gs)
        ranker_cv = lgb.train(r_params, ds_r_tr, num_boost_round=260)
        va_scores = ranker_cv.predict(X_c[va_idx])
        cur = 0
        for s_i, e_i in va_g_idxs:
            sz = e_i - s_i
            g_scores = va_scores[cur : cur + sz]
            best_pos = int(np.argmax(g_scores))
            oof_base_tiou.append(float(y_tiou[s_i]))
            oof_rank_tiou.append(float(y_tiou[s_i + best_pos]))
            cur += sz

    ds_r_full = lgb.Dataset(X_c, label=y_rel, group=c_group_sizes)
    ranker_full = lgb.train(r_params, ds_r_full, num_boost_round=260)
    tmp_ranker = ranker_path.with_name(f".{ranker_path.name}.tmp.{os.getpid()}")
    ranker_full.save_model(str(tmp_ranker))
    os.replace(tmp_ranker, ranker_path)
    ranker_sha = compute_run_fingerprint({}, {"ranker": ranker_path})["components"]["files"]["ranker"]

    summary = {
        "input_fingerprint_sha256": ranker_fp,
        "ranker_sha256": ranker_sha,
        "schema_version": FEATURE_SCHEMA_VERSION,
        "debiased_candidate_schema_sha256": hashlib.sha256(
            json.dumps({"version": FEATURE_SCHEMA_VERSION, "features": list(DEBIASED_CANDIDATE_FEATURE_NAMES)}, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "uncertainty_schema_sha256": uncertainty_feature_schema_sha256(),
        "train_events_3bb": int(n_ev_total),
        "train_base_tiou05_rate_3bb": round(n_ev_base_ok / max(1, n_ev_total), 4),
        "train_vpg_multihyp_oracle_tiou05_rate_3bb": round(n_ev_oracle_ok / max(1, n_ev_total), 4),
        "n_groups": int(len(group_sizes)),
        "n_candidate_rows": int(X_c.shape[0]),
        "oof_base_mean_tiou": round(float(np.mean(oof_base_tiou)), 4),
        "oof_lambdarank_top1_mean_tiou": round(float(np.mean(oof_rank_tiou)), 4),
        "oof_top1_tiou05_base": round(float(np.mean(np.asarray(oof_base_tiou) >= 0.5)), 4),
        "oof_top1_tiou05_lambdarank": round(float(np.mean(np.asarray(oof_rank_tiou) >= 0.5)), 4),
        "elapsed_sec": round(perf_counter() - t0, 2),
    }
    atomic_write_json(summary_path, summary)
    print(f"[train_debiased] saved {ranker_path} | summary={summary}", flush=True)
    return ranker_path, summary


def canonicalize_captured_signals(
    captured: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Apply explicit valid-frame mask & decoded presentation-order ledger mapping to all captures."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for qid, q_map in captured.items():
        q_out: dict[str, dict[str, Any]] = {}
        for vid, entry in q_map.items():
            q_out[str(vid)] = canonicalize_captured_frame_ledger(entry)
        out[str(qid)] = q_out
    return out


def _captured_signals_valid(captured: Any, expected_qids: list[str]) -> bool:
    if not isinstance(captured, dict) or set(captured.keys()) != set(expected_qids):
        return False
    req_keys = ("seed_spans", "p_start_global", "p_end_global", "inside_probs")
    for qid in expected_qids:
        q_map = captured.get(qid)
        if not isinstance(q_map, dict) or not q_map:
            return False
        for entry in q_map.values():
            if not isinstance(entry, dict) or any(entry.get(k) is None for k in req_keys):
                return False
            ts = np.asarray(entry["timestamps_sec"])
            ps = np.asarray(entry["p_start_global"])
            pe = np.asarray(entry["p_end_global"])
            ip = np.asarray(entry["inside_probs"])
            if ps.ndim != 2 or pe.shape != ps.shape or ip.shape != ps.shape or ps.shape[1] != ts.shape[0]:
                return False
    return True


def _get_tune_baseline_and_captures(
    queries: list[dict[str, Any]],
    texts: dict[str, str],
    force_recapture: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]], dict[str, float], dict[str, float], float]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    expected_qids = [str(q["query_id"]) for q in queries]
    manifest_fp = compute_run_fingerprint(
        {
            "grounder": str(GROUNDER_DIR),
            "seed": SEED,
            "workload": "tune_200q",
            "query_ids": expected_qids,
            "capture_vpg_signals": True,
        },
        file_paths={
            "tune_manifest": MANIFEST,
            "db_path": resolve_env_db_path(),
            "faiss_path": resolve_env_faiss_path(),
            **{f"ckpt_{p.name}": p for p in sorted(GROUNDER_DIR.glob("*.pt"))},
        },
    )["fingerprint_sha256"]
    if (not force_recapture) and CAPTURE_CACHE.is_file():
        cached = torch.load(CAPTURE_CACHE, weights_only=False)
        if (
            cached.get("fingerprint_sha256") == manifest_fp
            and _captured_signals_valid(cached.get("captured"), expected_qids)
        ):
            print(f"[capture] reusing verified R0 capture cache ({CAPTURE_CACHE})", flush=True)
            return (
                cached["r0_preds"],
                canonicalize_captured_signals(cached["captured"]),
                cached["r0_telemetry"],
                cached["peak_mib"],
                float(cached["peak_ram_mib"]),
            )

    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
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
            grounder_vpg_alpha=0.25,
            grounder_vpg_rerank_weight=0.35,
            online_mb_text_encoder=encoder,
            disable_mb_text_store_lookup=False,
            fast_reranker_mode="lgbm_lambdarank",
            selective_reloc_config=None,
            capture_vpg_signals=True,
        ) as pipe:
            pipe._capture_reloc_inputs = True
            proc = psutil.Process()
            peak_ram = proc.memory_info().rss / (2**20)
            for w_text in list(texts.values())[:5]:
                pipe.search_with_metadata(snapshot_id="phase6", query=w_text, mode="accurate", ranking_mode="diverse_video", top_k=20)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            r0_preds: dict[str, Any] = {}
            captured: dict[str, dict[str, dict[str, Any]]] = {}
            r0_tel: dict[str, dict[str, float]] = {}
            for i, (qid, text) in enumerate(texts.items(), 1):
                t0 = perf_counter()
                resp = pipe.search_with_metadata(snapshot_id="phase6", query=text, mode="accurate", ranking_mode="diverse_video", top_k=20)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ms = (perf_counter() - t0) * 1000.0
                peak_ram = max(peak_ram, proc.memory_info().rss / (2**20))
                ranked = [str(m.video_id) for m in (resp["ranked_videos"] or resp["moments"])]
                reps, _ = select_representative_moments_by_video(resp["moments"])
                r0_preds[qid] = {
                    "ranked_video_ids": ranked,
                    "top_k_results": [
                        {"video_id": v, "event_spans": [dict(s) for s in reps[v].event_spans] if v in reps else []}
                        for v in ranked
                    ],
                }
                r0_tel[qid] = {"ms": round(ms, 3)}
                captured[qid] = canonicalize_captured_signals({qid: dict(getattr(pipe, "_last_captured_reloc_inputs", {}) or {})})[qid]
                if i == 1 or i % 50 == 0:
                    print(f"[R0 capture] {i}/200 ms={ms:.1f}", flush=True)

            peak_mib = {
                "allocated": round(torch.cuda.max_memory_allocated() / (2**20), 2),
                "reserved": round(torch.cuda.max_memory_reserved() / (2**20), 2),
            } if torch.cuda.is_available() else {"allocated": 0.0, "reserved": 0.0}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tmp_cache = CAPTURE_CACHE.with_name(f".{CAPTURE_CACHE.name}.tmp.{os.getpid()}")
    torch.save(
        {
            "fingerprint_sha256": manifest_fp,
            "r0_preds": r0_preds,
            "captured": captured,
            "r0_telemetry": r0_tel,
            "peak_mib": peak_mib,
            "peak_ram_mib": round(peak_ram, 2),
        },
        tmp_cache,
    )
    os.replace(tmp_cache, CAPTURE_CACHE)
    return r0_preds, captured, r0_tel, peak_mib, round(peak_ram, 2)


def _run_protocol_a_cfg(
    cfg_id: str,
    method_name: str,
    hypothesis: str,
    independent_var: str,
    reloc_kwargs: dict[str, Any] | None,
    *,
    queries: list[dict[str, Any]],
    gallery: set[str],
    r0_preds: dict[str, Any],
    captured: dict[str, dict[str, dict[str, Any]]],
    r0_tel: dict[str, dict[str, float]],
    peak_mib: dict[str, float],
    peak_ram: float,
) -> dict[str, Any]:
    out_dir = OUT_ROOT / "protocol_a" / cfg_id
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_qids = [str(q["query_id"]) for q in queries]
    fp_info = compute_run_fingerprint(
        {
            "protocol": "A_adaptive",
            "cfg_id": cfg_id,
            "seed": SEED,
            "query_ids": expected_qids,
            "reloc_kwargs": str(reloc_kwargs),
        },
        file_paths={
            "tune_manifest": MANIFEST,
            "ranker_summary": MODELS_DIR / "ranker_training_summary.json",
            "ranker": MODELS_DIR / "candidate_ranker_lgbm.txt",
        },
    )
    if can_resume_run(out_dir, fp_info["fingerprint_sha256"], expected_query_ids=expected_qids):
        return json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))
    completed_marker = out_dir / "completed.json"
    if completed_marker.exists():
        completed_marker.unlink()
    atomic_write_json(out_dir / "fingerprint.json", fp_info)
    preds: dict[str, Any] = {}
    tel: dict[str, dict[str, float]] = {}
    reloc_meta_by_q: dict[str, dict[str, Any]] = {}

    if eval_p := (out_dir / "eval.json"):
        pass
    ot_agg = {
        "ot_generator_calls": 0,
        "ot_unique_proposals_added": 0,
        "ot_proposals_selected": 0,
        "prediction_changed": 0,
        "ot_prediction_changed": 0,
    }
    for q in queries:
        qid = str(q["query_id"])
        r0_q = r0_preds[qid]
        ranked = list(r0_q["ranked_video_ids"])
        if reloc_kwargs is None:
            preds[qid] = r0_q
            tel[qid] = dict(r0_tel[qid])
            continue

        cap_q = captured.get(qid, {})
        top1_vid = ranked[0] if ranked else ""
        top_entries = []
        t0 = perf_counter()
        for entry in r0_q["top_k_results"]:
            vid = str(entry["video_id"])
            old_spans = list(entry["event_spans"])
            cap = cap_q.get(vid)
            if cap is None or not old_spans:
                top_entries.append({"video_id": vid, "event_spans": old_spans})
                continue
            new_spans, meta = selective_relocalize_chain(
                base_spans=cap["base_spans"],
                dense_curve=cap["dense_curve"],
                frame_embeddings=cap["frame_embeddings"],
                timestamps_sec=cap["timestamps_sec"],
                duration_sec=cap["duration_sec"],
                relations_to_prev=cap["relations_to_prev"],
                seed_spans=cap.get("seed_spans"),
                p_start_global=cap.get("p_start_global"),
                p_end_global=cap.get("p_end_global"),
                inside_probs=cap.get("inside_probs"),
                backbone_curves=cap.get("bb_curves"),
                return_candidates=True,
                **reloc_kwargs,
            )
            if vid == top1_vid:
                reloc_meta_by_q[qid] = meta
            ot_t = meta.get("ot_telemetry") or {}
            ot_agg["ot_generator_calls"] += int(ot_t.get("ot_generator_calls", 0))
            ot_agg["ot_unique_proposals_added"] += int(ot_t.get("ot_unique_proposals_added", 0))
            ot_agg["ot_proposals_selected"] += int(ot_t.get("ot_proposals_selected", 0))
            if ot_t.get("prediction_changed"):
                ot_agg["prediction_changed"] += 1
            if ot_t.get("ot_prediction_changed"):
                ot_agg["ot_prediction_changed"] += 1
            if meta.get("applied"):
                updated = []
                for k, sp in enumerate(old_spans):
                    item = dict(sp)
                    item["start_sec"] = round(float(new_spans[k, 0]), 4)
                    item["end_sec"] = round(float(new_spans[k, 1]), 4)
                    updated.append(item)
                top_entries.append({"video_id": vid, "event_spans": updated})
            else:
                top_entries.append({"video_id": vid, "event_spans": old_spans})
        extra_ms = (perf_counter() - t0) * 1000.0
        preds[qid] = {"ranked_video_ids": ranked, "top_k_results": top_entries}
        tel[qid] = {"ms": round(float(r0_tel[qid]["ms"]) + extra_ms, 3)}

    receipt = {
        "config_id": cfg_id,
        "method_name": method_name,
        "hypothesis": hypothesis,
        "independent_variable": independent_var,
        "seed": SEED,
        "fingerprint_sha256": fp_info["fingerprint_sha256"],
        "ot_telemetry": ot_agg,
        "hardware": _hardware_info(),
    }
    atomic_write_json(out_dir / "preds.json", {"preds": preds, "gallery": sorted(gallery), "telemetry": tel}, indent=None)
    ev = _score_and_decompose(
        preds, queries, gallery, tel, peak_mib, peak_ram, receipt,
        base_preds=r0_preds, reloc_meta_by_q=reloc_meta_by_q if reloc_kwargs is not None else None,
    )
    atomic_write_json(out_dir / "eval.json", ev)
    mark_run_completed(out_dir, fp_info["fingerprint_sha256"], n_queries=len(preds), preds_sha256=hash_predictions(preds))
    return ev


def _verify_captured_signals_summary(captured: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    total_records = 0
    with_all_signals = 0
    shape_pts_valid = 0
    masked_duplicate_records = 0
    duplicate_pts_pairs_masked = 0
    grid_lengths: dict[str, int] = {}
    raw_grid_lengths: dict[str, int] = {}
    req_keys = ("seed_spans", "p_start_global", "p_end_global", "inside_probs")
    for q_map in captured.values():
        for entry in q_map.values():
            total_records += 1
            if all(entry.get(k) is not None for k in req_keys):
                with_all_signals += 1
                ts = np.asarray(entry["timestamps_sec"])
                dc = np.asarray(entry["dense_curve"])
                ps = np.asarray(entry["p_start_global"])
                pe = np.asarray(entry["p_end_global"])
                ip = np.asarray(entry["inside_probs"])
                ss = np.asarray(entry["seed_spans"])
                m_len = int(ts.shape[0])
                grid_lengths[str(m_len)] = grid_lengths.get(str(m_len), 0) + 1
                raw_len = int(entry.get("raw_grid_len", m_len))
                raw_grid_lengths[str(raw_len)] = raw_grid_lengths.get(str(raw_len), 0) + 1
                dup_removed = int(entry.get("duplicate_pts_pairs_masked", max(0, raw_len - m_len)))
                if dup_removed > 0:
                    masked_duplicate_records += 1
                    duplicate_pts_pairs_masked += dup_removed
                mask_ok = True
                if "valid_frame_mask" in entry and entry["valid_frame_mask"] is not None:
                    vm = np.asarray(entry["valid_frame_mask"], dtype=bool)
                    mask_ok = (vm.ndim == 1) and (vm.shape[0] == raw_len) and (int(np.sum(vm)) == m_len)
                if (
                    mask_ok
                    and ps.ndim == 2
                    and dc.shape == ps.shape
                    and pe.shape == ps.shape
                    and ip.shape == ps.shape
                    and ps.shape[1] == m_len
                    and ss.ndim == 3
                    and ss.shape[1] == ps.shape[0]
                    and ss.shape[2] == 2
                    and bool(np.all(np.diff(ts) > 0))
                ):
                    shape_pts_valid += 1
    return {
        "total_records": total_records,
        "records_with_all_signals": with_all_signals,
        "shape_pts_valid": shape_pts_valid,
        "masked_duplicate_records": masked_duplicate_records,
        "duplicate_pts_pairs_masked": duplicate_pts_pairs_masked,
        "grid_lengths": grid_lengths,
        "raw_grid_lengths": raw_grid_lengths,
    }


def main() -> None:
    global OUT_ROOT, MODELS_DIR, CAPTURE_CACHE
    parser = argparse.ArgumentParser(description="Run Phase 6 Adaptive Grounding & Multi-Hypothesis Protocol A Ablation.")
    parser.add_argument("--force-recapture", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--ranker-path", type=Path, default=None)
    parser.add_argument("--ot-4way-only", action="store_true")
    args = parser.parse_args()

    OUT_ROOT = args.out_dir
    MODELS_DIR = OUT_ROOT / "models"
    CAPTURE_CACHE = OUT_ROOT / "tune200_vpg4_capture.pt"
    if args.ranker_path is not None and args.ranker_path.is_file():
        ranker_path = args.ranker_path
        sum_p = ranker_path.parent / "ranker_training_summary.json"
        train_summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {"external_ranker": str(ranker_path)}
    else:
        ranker_path, train_summary = _train_debiased_ranker_on_train_clean()
    queries, texts = _load_tune200_workload()
    gallery = {str(q["video_id"]) for q in queries} | {f"yc2_{i:02d}" for i in range(1, 21)}
    r0_preds, captured, r0_tel, peak_mib, peak_ram = _get_tune_baseline_and_captures(
        queries, texts, force_recapture=bool(args.force_recapture)
    )
    capture_summary = _verify_captured_signals_summary(captured)
    print(f"[capture_verify] {capture_summary}", flush=True)

    p2_cal = _load_calibrator(PHASE2_MODELS_DIR)
    p2_u_est = EventUncertaintyEstimator(
        mode="learned_lgbm_calibrated",
        booster_path=PHASE2_MODELS_DIR / "uncertainty_lgbm.txt",
        calibrator=p2_cal,
    )
    p2_c_scorer = CandidateSpanQualityScorer(
        mode="learned_lgbm",
        booster_path=PHASE2_MODELS_DIR / "candidate_tiou_lgbm.txt",
        feature_schema="legacy",
    )
    debiased_ranker = CandidateSpanQualityScorer(
        mode="learned_lgbm",
        booster_path=ranker_path,
        feature_schema="debiased",
    )

    specs = [
        ("G0", "VPG 3-Backbone Chuẩn (Baseline Đông Cứng)", "Frozen baseline.", "None", None),
        ("G1_full_sel", "Tái định vị Heuristic Cũ + Scorer Phiên bản 2", "Legacy full_selective generator reachability baseline.", "mode=full_selective, fixed=2, thresh=0.35", dict(uncertainty_estimator=p2_u_est, candidate_scorer=p2_c_scorer, mode="full_selective", max_events_to_refine=2, uncertainty_thresh=0.35, delta_accept=0.06, anchor_weight=0.20, use_chain_dp=True)),
        ("G1_multihyp", "Sinh đa giả thuyết VPG (inside_probs + seed) + Debiased LambdaRank", "vpg_multihyp generator + debiased lambdarank with default fixed=2.", "mode=vpg_multihyp, debiased_lambdarank, fixed=2, thresh=0.35", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", max_events_to_refine=2, uncertainty_thresh=0.35, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_fixed_1", "Ngân sách Cố định 1 sự kiện (thresh=0.25)", "Fixed budget B=1.", "budget_strategy=fixed, B=1, thresh=0.25", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="fixed", max_events_to_refine=1, uncertainty_thresh=0.25, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_fixed_2", "Ngân sách Cố định 2 sự kiện (thresh=0.25)", "Fixed budget B=2.", "budget_strategy=fixed, B=2, thresh=0.25", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="fixed", max_events_to_refine=2, uncertainty_thresh=0.25, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_fixed_3", "Ngân sách Cố định 3 sự kiện (thresh=0.25)", "Fixed budget B=3.", "budget_strategy=fixed, B=3, thresh=0.25", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="fixed", max_events_to_refine=3, uncertainty_thresh=0.25, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_fixed_4", "Ngân sách Cố định 4 sự kiện (thresh=0.25)", "Fixed budget B=4.", "budget_strategy=fixed, B=4, thresh=0.25", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="fixed", max_events_to_refine=4, uncertainty_thresh=0.25, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_prop_05", "Ngân sách Tỷ lệ 0.5*K (tối đa 6, thresh=0.25)", "Proportional budget ceil(0.5*K).", "budget_strategy=proportional, alpha=0.5, max=6", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="proportional", budget_alpha=0.5, max_events_to_refine=6, uncertainty_thresh=0.25, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_mass_20", "Ngân sách Khối bất định tích lũy M=2.0 (thresh=0.20)", "Uncertainty mass adaptive budget.", "budget_strategy=uncertainty_mass, target=2.0, thresh=0.20", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_thresh_020", "Ngân sách Theo ngưỡng thuần u>=0.20 (tối đa 6)", "All events >=0.20 up to 6.", "budget_strategy=threshold_all, thresh=0.20", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="threshold_all", max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_thresh_025", "Ngân sách Theo ngưỡng thuần u>=0.25 (tối đa 6)", "All events >=0.25 up to 6.", "budget_strategy=threshold_all, thresh=0.25", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="threshold_all", max_events_to_refine=6, uncertainty_thresh=0.25, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_thresh_030", "Ngân sách Theo ngưỡng thuần u>=0.30 (tối đa 6)", "All events >=0.30 up to 6.", "budget_strategy=threshold_all, thresh=0.30", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="threshold_all", max_events_to_refine=6, uncertainty_thresh=0.30, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_thresh_035", "Ngân sách Theo ngưỡng thuần u>=0.35 (tối đa 6)", "All events >=0.35 up to 6.", "budget_strategy=threshold_all, thresh=0.35", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="threshold_all", max_events_to_refine=6, uncertainty_thresh=0.35, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)),
        ("G2_anchor_00", "Khối bất định M=2.0 + Không phạt neo (anchor=0)", "Zero anchor bias.", "anchor_weight=0.0, delta_accept=0.0", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.0, anchor_weight=0.0, use_chain_dp=True)),
        ("G2_anchor_10", "Khối bất định M=2.0 + Neo vừa (anchor=0.10)", "Moderate anchor bias 0.10.", "anchor_weight=0.10, delta_accept=0.02", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.10, use_chain_dp=True)),
        ("G2_nodp_mass20", "Khối bất định M=2.0 + LambdaRank (Bỏ DP chuỗi)", "Isolates DP contribution on mass_20.", "use_chain_dp=False", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=False)),
        ("G3_ot_multihyp", "Sinh đa giả thuyết VPG + Căn chỉnh Sinkhorn OT (Không cân bằng)", "Adds Unbalanced Sinkhorn OT candidates.", "use_ot_candidates=True", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True, use_ot_candidates=True)),
        ("G4_strict_02", "VPG Đa giả thuyết + OT + DP Phạt Chồng lấn Nhẹ (0.2)", "Pareto check strict_overlap_penalty=0.2.", "strict_overlap_penalty=0.2", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True, use_ot_candidates=True, strict_overlap_penalty=0.2)),
        ("G4_strict_05", "VPG Đa giả thuyết + OT + DP Phạt Chồng lấn Vừa (0.5)", "Pareto check strict_overlap_penalty=0.5.", "strict_overlap_penalty=0.5", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True, use_ot_candidates=True, strict_overlap_penalty=0.5)),
        ("G4_strict_10", "VPG Đa giả thuyết + OT + DP Phạt Chồng lấn Mạnh (1.0)", "Pareto check strict_overlap_penalty=1.0.", "strict_overlap_penalty=1.0", dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True, use_ot_candidates=True, strict_overlap_penalty=1.0)),
    ]
    if args.ot_4way_only:
        # 4-way controlled OT ablation on the SAME set of refined events (mass_20 uncertainty budget)
        base_ot_kw = dict(uncertainty_estimator=p2_u_est, candidate_scorer=debiased_ranker, mode="vpg_multihyp", budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0, max_events_to_refine=6, uncertainty_thresh=0.20, delta_accept=0.02, anchor_weight=0.05, use_chain_dp=True)
        specs = [
            ("G0", "VPG 3-Backbone Chuẩn (Baseline Đông Cứng)", "Frozen baseline.", "None", None),
            ("OT_00_base", "Tái định vị Đa giả thuyết Không OT (use_ot_features=False, use_ot_candidates=False)", "No OT features or proposals.", "use_ot_features=False, use_ot_candidates=False", dict(**base_ot_kw, use_ot_candidates=False, use_ot_features=False)),
            ("OT_10_feat_only", "Tái định vị Đa giả thuyết Chỉ dùng OT Features (use_ot_features=True, use_ot_candidates=False)", "OT features only.", "use_ot_features=True, use_ot_candidates=False", dict(**base_ot_kw, use_ot_candidates=False, use_ot_features=True)),
            ("OT_11_feat_prop", "Tái định vị Đa giả thuyết OT Features + OT Proposals (use_ot_features=True, use_ot_candidates=True)", "Both OT features and proposals.", "use_ot_features=True, use_ot_candidates=True", dict(**base_ot_kw, use_ot_candidates=True, use_ot_features=True)),
            ("OT_01_prop_only", "Tái định vị Đa giả thuyết Chỉ dùng OT Proposals (use_ot_features=False, use_ot_candidates=True)", "OT proposals only.", "use_ot_features=False, use_ot_candidates=True", dict(**base_ot_kw, use_ot_candidates=True, use_ot_features=False)),
        ]

    evals: dict[str, dict[str, Any]] = {}
    groups = [q["source_group_id"] for q in queries]
    for cid, mname, hyp, ivar, kwargs in specs:
        eval_p = OUT_ROOT / "protocol_a" / cid / "eval.json"
        if args.summarize_only and eval_p.is_file():
            evals[cid] = json.loads(eval_p.read_text(encoding="utf-8"))
        else:
            evals[cid] = _run_protocol_a_cfg(
                cid, mname, hyp, ivar, kwargs,
                queries=queries, gallery=gallery, r0_preds=r0_preds,
                captured=captured, r0_tel=r0_tel, peak_mib=peak_mib, peak_ram=peak_ram,
            )

    base = evals["G0"]
    bc, bs = base["per_chain_hits"], base["per_strict_hits"]
    comparisons: dict[str, Any] = {}
    print("\n=== Protocol A Adaptive Grounding Summary (Tune 200q) ===", flush=True)
    for cid, ev in evals.items():
        m = ev["metrics"]
        fd = ev["failure_decomposition"]
        bylen = m["by_exact_chain_length"]
        k3 = bylen.get("3", {}).get("full_chain_hit_at_1", 0.0)
        k4p = aggregate_k_ge_4(bylen)["full_chain_hit_at_1"]
        k6p_b = bylen.get(">=6") or {}
        if k6p_b:
            k6p = float(k6p_b.get("full_chain_hit_at_1", 0.0))
        else:
            k6p_hits = sum(int(round(float(v.get("full_chain_hit_at_1", 0.0)) * int(v.get("queries", 0)))) for k_s, v in bylen.items() if k_s.isdigit() and int(k_s) >= 6)
            k6p_cnt = sum(int(v.get("queries", 0)) for k_s, v in bylen.items() if k_s.isdigit() and int(k_s) >= 6)
            k6p = k6p_hits / max(1, k6p_cnt)
        ci_fc = paired_source_group_bootstrap_ci(ev["per_chain_hits"], bc, groups, n_resamples=10000, seed=SEED)
        ci_st = paired_source_group_bootstrap_ci(ev["per_strict_hits"], bs, groups, n_resamples=10000, seed=SEED)
        rescued = sum(1 for b, c in zip(bc, ev["per_chain_hits"]) if b == 0 and c == 1)
        harmed = sum(1 for b, c in zip(bc, ev["per_chain_hits"]) if b == 1 and c == 0)
        guard = evaluate_promotion_guardrails(
            n_total=len(queries),
            cand_video_hits=sum(ev["per_video_hits"]),
            base_video_hits=sum(base["per_video_hits"]),
            cand_chain_hits=sum(ev["per_chain_hits"]),
            base_chain_hits=sum(bc),
            cand_by_exact_len=m["by_exact_chain_length"],
            base_by_exact_len=base["metrics"]["by_exact_chain_length"],
            peak_vram_allocated_mib=float(ev["peak_vram_mib"]["allocated"]),
            ci95_full_chain_low=float(ci_fc["ci95_low"]),
        ) if cid != "G0" else {"video_hit1_guardrail_ok": True, "full_chain_guardrail_ok": True, "k4_guardrail_ok": True, "vram_under_5500mib_ok": True}
        all_ok = bool(guard["video_hit1_guardrail_ok"] and guard["full_chain_guardrail_ok"] and guard["k4_guardrail_ok"] and guard["vram_under_5500mib_ok"])
        comparisons[cid] = {
            "fc_delta": round(m["full_chain_hit_at_1"] - base["metrics"]["full_chain_hit_at_1"], 6),
            "fc_ci95": [round(ci_fc["ci95_low"], 6), round(ci_fc["ci95_high"], 6)],
            "strict_delta": round(m["full_chain_hit_at_1_strict_order"] - base["metrics"]["full_chain_hit_at_1_strict_order"], 6),
            "strict_ci95": [round(ci_st["ci95_low"], 6), round(ci_st["ci95_high"], 6)],
            "rescued": rescued,
            "harmed": harmed,
            "guardrails_passed": all_ok,
            "guardrail_details": guard,
        }
        print(
            f"{cid:14s} | FC@1={m['full_chain_hit_at_1']*100:5.2f}% ({rescued:+d}/-{harmed}) "
            f"| Strict={m['full_chain_hit_at_1_strict_order']*100:5.2f}% "
            f"| PE@0.5={m['per_event_tiou_05_rate']*100:5.2f}% "
            f"| mIoU={m['e2e_mean_tiou']*100:5.2f}% "
            f"| K3={k3*100:4.1f}% K4+={k4p*100:4.1f}% K6+={k6p*100:4.1f}% "
            f"| sel={fd['selected_events_total']:3d} miss_sel={fd['miss_selected_recall']*100:4.1f}% "
            f"| oracle={fd['selected_miss_candidate_oracle_reach']*100:4.1f}% "
            f"| fixed={fd['selected_miss_fixed_count']:3d} corrupt={fd['correct_event_corrupted_count']:2d} "
            f"| P50={ev['latency_ms']['p50']:5.1f}ms",
            flush=True,
        )

    out_summary = {
        "capture_verification": capture_summary,
        "train_debiased_summary": train_summary,
        "comparisons_vs_G0": comparisons,
        "configs": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_")} for k, v in evals.items()},
    }
    (OUT_ROOT / "adaptive_ablation_results.json").write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
