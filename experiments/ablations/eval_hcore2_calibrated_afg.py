"""H-CORE-2 Controlled CPU Evaluation & Ablation: Gq-Lite (ALGO-5) + Calibrated-AFG (ALGO-3).

Zero-Leakage & Provenance:
- Structured-margin potential weights (5 params) are fit strictly on `train_clean` ONLY.
- Evaluates strictly on `OV320` (parsing/latency) and `Tune 200q` (cached VPG v5, CPU-only).
- Never touches `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, or `tvr_val`.
- Reuses `core_research_stats` (10,000x cluster bootstrap, Exact McNemar, standardized receipt).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import torch

from videntra.evaluation.core_research_stats import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    build_experiment_receipt,
    exact_mcnemar_pvalue,
    paired_cluster_bootstrap,
)
from videntra.evaluation.multievent_evaluator import compute_tiou, evaluate_activitynet_full_chain
from videntra.localization.calibrated_afg import (
    AFGWeights,
    SparseVideoGraph,
    build_sparse_video_graph,
    fit_afg_structured_margin_weights,
    solve_calibrated_afg,
)
from videntra.localization.selective_relocalization import (
    CandidateSpanQualityScorer,
    EventUncertaintyEstimator,
    compute_event_frame_ot_alignment,
    compute_frame_change_points,
    decode_multicandidate_chain_dp,
    extract_debiased_candidate_features,
    extract_event_uncertainty_features,
    generate_event_span_candidates,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.query.relation_graph import RelationEdge, build_query_relation_graph
from videntra.query.rules import split_event_clauses_with_relations

DATA_ROOT = Path("work/activitynet_videocomp_20261124")
V5_DIR = Path("work/experiments/phase6_vpg_v5_20261214/vpg_v5_strict_focal")
V5_E2E_PREDS = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_e2e/preds.json")
V5G_E2E_PREDS = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json")
PHASE2_MODELS_DIR = Path("work/experiments/phase2_models_20261214")
PHASE6_RANKER_PATH = Path("work/experiments/phase6_adaptive_grounding_20261214/models/candidate_ranker_lgbm.txt")
OV320_PATH = Path("tests/fixtures/open_vocab_robustness_320.json")
OUT_DIR = Path("work/experiments/hcore2_calibrated_afg")
BACKBONES = ("pe_bigg", "pe_l", "sig400")


def _load_calibrator() -> dict[str, Any]:
    summary = json.loads((PHASE2_MODELS_DIR / "training_summary.json").read_text(encoding="utf-8"))
    unc = summary["uncertainty"]
    return {
        "platt_a": float(unc["platt_a"]),
        "platt_b": float(unc["platt_b"]),
        "score_space": str(unc.get("score_space", "raw_margin")),
    }


def _load_text_store(feat_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """Return `(text_to_bb_vecs, tid_to_text)` from `text_vocab.json` + shard 000."""
    vocab = json.loads((feat_dir / "text_vocab.json").read_text(encoding="utf-8"))
    tid_to_text = {str(item["text_id"]): str(item["text"]) for item in vocab}
    s0 = sorted(feat_dir.glob("*_s000.npz"))[0]
    z = np.load(s0, allow_pickle=False)
    tids = [str(x) for x in z["text_ids"].tolist()]
    by_text: dict[str, dict[str, np.ndarray]] = {}
    bb_mats = {b: np.asarray(z[f"{b}_texts"], dtype=np.float32) for b in BACKBONES}
    for idx, tid in enumerate(tids):
        txt = tid_to_text.get(tid)
        if txt is not None and txt not in by_text:
            by_text[txt] = {b: bb_mats[b][idx] for b in BACKBONES}
    return by_text, tid_to_text


def _load_video_store(feat_dir: Path, needed_vids: set[str]) -> dict[str, dict[str, Any]]:
    """Load `full::<vid>` frames, PTS, and durations strictly for `needed_vids`."""
    store: dict[str, dict[str, Any]] = {}
    for p in sorted(feat_dir.glob("*_s*.npz")):
        z = np.load(p, allow_pickle=False)
        item_ids = [str(x) for x in z["video_item_ids"].tolist()]
        counts = [int(x) for x in z["video_frame_counts"].tolist()]
        durs = [float(x) for x in z["video_durations_sec"].tolist()]
        pts_all = np.asarray(z["video_frame_pts_sec"], dtype=np.float32)
        bb_frames = {b: z[f"{b}_frames"] for b in BACKBONES}
        offset = 0
        for idx, iid in enumerate(item_ids):
            cnt = counts[idx]
            if iid.startswith("full::"):
                vid = iid[len("full::"):]
                if vid in needed_vids and vid not in store:
                    store[vid] = {
                        "duration_sec": durs[idx],
                        "timestamps_sec": pts_all[idx, :cnt].astype(np.float64),
                        "frames": {b: np.asarray(bb_frames[b][offset : offset + cnt], dtype=np.float32) for b in BACKBONES},
                    }
            offset += cnt
        if len(store) >= len(needed_vids):
            break
    return store


def _match_clause_embs(
    clause_texts: Sequence[str],
    text_store: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray] | None:
    vecs: dict[str, list[np.ndarray]] = {b: [] for b in BACKBONES}
    for ct in clause_texts:
        hit = text_store.get(ct) or text_store.get(ct.strip())
        if hit is None:
            # Try stripping trailing period
            alt = ct.strip().rstrip(".")
            hit = text_store.get(alt) or text_store.get(alt + ".")
        if hit is None:
            return None
        for b in BACKBONES:
            vecs[b].append(hit[b])
    return {b: np.stack(vecs[b], axis=0).astype(np.float32) for b in BACKBONES}


def _evaluate_ov320_ablation() -> dict[str, Any]:
    data = json.loads(OV320_PATH.read_text(encoding="utf-8"))
    items = list(data["queries"])
    k_ok_a1 = 0
    k_ok_a5 = 0
    lat_a1: list[float] = []
    lat_a5: list[float] = []
    n_rep = 0
    n_conc = 0
    n_amb_coref = 0
    n_contra = 0
    for item in items:
        q = str(item["query"])
        lo, hi = int(item["expected_k_min"]), int(item["expected_k_max"])
        t0 = perf_counter()
        c_a1, _ = split_event_clauses_with_relations(q)
        lat_a1.append((perf_counter() - t0) * 1000.0)
        if lo <= len(c_a1) <= hi:
            k_ok_a1 += 1

        t1 = perf_counter()
        gq = build_query_relation_graph(q)
        lat_a5.append((perf_counter() - t1) * 1000.0)
        if lo <= len(gq.events) <= hi:
            k_ok_a5 += 1
        if any(e.family == "repeated" for e in gq.edges):
            n_rep += 1
        if any(e.family == "temporal_allen" and e.rel == "concurrent_or_overlap" for e in gq.edges):
            n_conc += 1
        if any(any("ambiguous_coref" in f for f in ev.uncertainty_flags) for ev in gq.events):
            n_amb_coref += 1
        n_contra += len(gq.contradictions)

    return {
        "n_queries": len(items),
        "A1_existing_rules": {
            "k_acc": round(k_ok_a1 / len(items), 4),
            "k_correct": k_ok_a1,
            "mean_ms": round(float(np.mean(lat_a1)), 4),
            "p95_ms": round(float(np.percentile(lat_a1, 95)), 4),
        },
        "A5_gq_lite": {
            "k_acc": round(k_ok_a5 / len(items), 4),
            "k_correct": k_ok_a5,
            "mean_ms": round(float(np.mean(lat_a5)), 4),
            "p95_ms": round(float(np.percentile(lat_a5, 95)), 4),
            "queries_with_repeat_edge": n_rep,
            "queries_with_concurrent_edge": n_conc,
            "queries_with_ambiguous_coref_abstain": n_amb_coref,
            "total_contradictions_downgraded": n_contra,
        },
    }


def _build_chain_case(
    *,
    video_id: str,
    query_text: str,
    clause_texts: Sequence[str],
    clause_embs_bb: Mapping[str, np.ndarray],
    vid_entry: Mapping[str, Any],
    grounder: JointVPGTransformerGrounder,
    u_est: EventUncertaintyEstimator,
    c_scorer: CandidateSpanQualityScorer,
) -> dict[str, Any]:
    """Run frozen VPG v5 on CPU once for one `(query, video)` and construct sparse `Gv` + candidate pool."""
    gq = build_query_relation_graph(query_text)
    ts = vid_entry["timestamps_sec"]
    dur = float(vid_entry["duration_sec"])
    frames_bb = vid_entry["frames"]
    k_ev = len(clause_texts)
    # Match Gq-Lite relations to GT/V5 clause count safely (never mismatch K on Tune multi-sentence)
    if len(gq.events) == k_ev:
        gq_edges = list(gq.edges)
        legacy_rels = [ec.relation_to_prev for ec in gq.to_legacy_event_clauses()]
    else:
        # Preserve exact K from query clauses while deriving adjacent cues conservatively
        gq_edges = [
            RelationEdge(src=i - 1, dst=i, family="temporal_allen", rel="precedes_monotonic", explicit=False, confidence=0.35)
            for i in range(1, k_ev)
        ]
        legacy_rels = ["start"] + ["before"] * max(0, k_ev - 1)

    res_list = grounder.localize_batch_with_signals(
        [{"timestamps_sec": ts, "duration_sec": dur, "frame_embeddings_by_backbone": frames_bb}],
        clause_embs_bb,
        clause_ids=[f"e{i}" for i in range(k_ev)],
        clause_texts=clause_texts,
        relations_to_prev=legacy_rels,
    )
    res = res_list[0][0]
    ev_sigs = grounder.last_batch_event_signals[0]
    base_spans = np.asarray([[float(sp.start_sec), float(sp.end_sec)] for sp in res.spans], dtype=np.float64)

    # Dense curve averaged across 3 normalized backbones (same space as selective_relocalization)
    m_v = ts.size
    curves_bb: dict[str, np.ndarray] = {}
    curve_acc = np.zeros((k_ev, m_v), dtype=np.float64)
    for b in BACKBONES:
        fn = frames_bb[b].astype(np.float64)
        fn = fn / np.maximum(1e-8, np.linalg.norm(fn, axis=-1, keepdims=True))
        tn = clause_embs_bb[b].astype(np.float64)
        tn = tn / np.maximum(1e-8, np.linalg.norm(tn, axis=-1, keepdims=True))
        s_bm = tn @ fn.T
        curves_bb[b] = s_bm
        curve_acc += s_bm
    dense_curve = curve_acc / float(len(BACKBONES))

    seed_spans = ev_sigs.get("seed_spans")
    p_start = ev_sigs.get("p_start_global")
    p_end = ev_sigs.get("p_end_global")
    inside_probs = ev_sigs.get("inside_probs")

    u_feats = extract_event_uncertainty_features(
        base_spans=base_spans,
        dense_curve=dense_curve,
        timestamps_sec=ts,
        duration_sec=dur,
        relations_to_prev=legacy_rels,
        seed_spans=seed_spans,
        p_start_global=p_start,
        p_end_global=p_end,
        backbone_curves=curves_bb,
    )
    unc = u_est.score(u_feats)
    jumps = compute_frame_change_points(frames_bb["sig400"], m_v)
    ot_plan, ot_spans = compute_event_frame_ot_alignment(dense_curve, ts, duration_sec=dur)

    cands_all: list[list[tuple[float, float]]] = []
    probs_all: list[np.ndarray] = []
    for k in range(k_ev):
        cands_k = generate_event_span_candidates(
            event_idx=k,
            base_spans=base_spans,
            dense_curve=dense_curve[k],
            frame_embeddings=frames_bb["sig400"],
            timestamps_sec=ts,
            duration_sec=dur,
            p_start_row=p_start[k] if p_start is not None else None,
            p_end_row=p_end[k] if p_end is not None else None,
            seed_spans_event=seed_spans[:, k, :] if seed_spans is not None else None,
            inside_prob_row=inside_probs[k] if inside_probs is not None else None,
            ot_span=ot_spans[k] if k < len(ot_spans) else None,
            mode="vpg_multihyp",
            max_peaks=4,
        )[:12]
        f_mat = np.stack([
            extract_debiased_candidate_features(
                cand_span=cs,
                base_span=(float(base_spans[k, 0]), float(base_spans[k, 1])),
                event_idx=k,
                k_events=k_ev,
                event_uncertainty=float(unc[k]),
                dense_curve=dense_curve[k],
                jumps=jumps,
                timestamps_sec=ts,
                duration_sec=dur,
                p_start_row=p_start[k] if p_start is not None else None,
                p_end_row=p_end[k] if p_end is not None else None,
                inside_prob_row=inside_probs[k] if inside_probs is not None else None,
                ot_row=ot_plan[k] if ot_plan is not None and k < len(ot_plan) else None,
            )
            for cs in cands_k
        ], axis=0)
        q_k = np.clip(c_scorer.score_batch(f_mat), 0.02, 0.98)
        cands_all.append(cands_k)
        probs_all.append(q_k)

    # Concatenate L2-normalized 3-backbone embeddings for entity continuity & anti-diag
    f_cat = np.concatenate([
        frames_bb[b].astype(np.float32) / np.maximum(1e-8, np.linalg.norm(frames_bb[b].astype(np.float32), axis=-1, keepdims=True))
        for b in BACKBONES
    ], axis=-1)
    c_cat = np.concatenate([
        clause_embs_bb[b].astype(np.float32) / np.maximum(1e-8, np.linalg.norm(clause_embs_bb[b].astype(np.float32), axis=-1, keepdims=True))
        for b in BACKBONES
    ], axis=-1)
    # Visual concurrence matrix estimated directly from neural inside_probs + dense_curve co-activation (zero GT)
    if inside_probs is not None and inside_probs.shape == (k_ev, m_v):
        ip_n = inside_probs / np.maximum(1e-8, np.linalg.norm(inside_probs, axis=1, keepdims=True))
        coact = np.clip(ip_n @ ip_n.T, 0.0, 1.0)
    else:
        coact = None

    gv = build_sparse_video_graph(
        video_id=video_id,
        duration_sec=dur,
        timestamps_sec=ts,
        frame_embeddings=f_cat,
        candidates_per_event=cands_all,
        candidate_hit_probs=probs_all,
        event_uncertainties=unc,
        clause_embeddings=c_cat,
        coact_matrix=coact,
    )
    return {
        "gv": gv,
        "base_spans": [(float(base_spans[k, 0]), float(base_spans[k, 1])) for k in range(k_ev)],
        "gq_edges": gq_edges,
        "legacy_rels": legacy_rels,
        "unc": unc,
        "has_repeat": any(e.family == "repeated" for e in gq_edges),
    }


def _perturb_temporal_edges(
    edges: Sequence[RelationEdge],
    flip_rate: float,
    rng: random.Random,
) -> list[RelationEdge]:
    out: list[RelationEdge] = []
    for e in edges:
        if e.family == "temporal_allen" and e.rel in ("before", "after", "precedes_monotonic") and rng.random() < flip_rate:
            new_rel = "after" if e.rel in ("before", "precedes_monotonic") else "before"
            out.append(
                RelationEdge(
                    src=e.src,
                    dst=e.dst,
                    family=e.family,
                    rel=new_rel,
                    explicit=e.explicit,
                    constraint_strength=e.constraint_strength,
                    confidence=e.confidence,
                    source_span=e.source_span,
                )
            )
        else:
            out.append(e)
    return out


def _score_predictions(
    tune_records: Sequence[Mapping[str, Any]],
    pred_spans_by_qid: Mapping[str, Sequence[tuple[float, float]]],
    top1_vid_by_qid: Mapping[str, str],
    repeated_qids: set[str],
) -> dict[str, Any]:
    """Compute official Tune 200q metrics via `evaluate_activitynet_full_chain` (`tol=1e-6s`) + diagnostics."""
    # Format predictions in exact official evaluator payload schema
    preds_payload: dict[str, Any] = {}
    for rec in tune_records:
        qid = str(rec["query_id"])
        vid = str(top1_vid_by_qid.get(qid, ""))
        gt_evs = rec["events"]
        spans = list(pred_spans_by_qid.get(qid, []))
        ev_dicts = [
            {
                "clause_id": str(gt_evs[i]["clause_id"]),
                "start_sec": float(spans[i][0]),
                "end_sec": float(spans[i][1]),
            }
            for i in range(min(len(gt_evs), len(spans)))
        ]
        preds_payload[qid] = {
            "ranked_video_ids": [vid] if vid else [],
            "top_k_results": [{"video_id": vid, "event_spans": ev_dicts}] if vid else [],
        }

    official = evaluate_activitynet_full_chain(tune_records, preds_payload, tiou_threshold=0.5)
    fc_hits = [int(x) for x in official["per_query_hits"]]
    strict_hits = [int(x) for x in official["per_query_strict_hits"]]
    temp_rel = dict(official.get("temporal_relations") or {})
    by_len_off = dict(official.get("by_exact_chain_length") or {})

    # Additional diagnostic breakdown (ConcSep, IdConf, Mid PE@0.5, repeated subset)
    conc_total = 0
    conc_sep = 0
    id_conf = 0
    rep_fc: list[int] = []
    mid_hits: list[int] = []
    for idx, rec in enumerate(tune_records):
        qid = str(rec["query_id"])
        gt_vid = str(rec["video_id"])
        pred_vid = str(top1_vid_by_qid.get(qid, ""))
        gt_evs = rec["events"]
        k = len(gt_evs)
        spans = list(pred_spans_by_qid.get(qid, []))
        if qid in repeated_qids:
            rep_fc.append(fc_hits[idx])
        if pred_vid != gt_vid or len(spans) != k:
            continue
        ious = [
            compute_tiou(spans[i][0], spans[i][1], float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"]))
            for i in range(k)
        ]
        for i in range(1, k - 1):
            mid_hits.append(int(ious[i] >= 0.5))
        for i in range(k):
            if ious[i] < 0.5 and any(
                j != i and compute_tiou(spans[i][0], spans[i][1], float(gt_evs[j]["start_sec"]), float(gt_evs[j]["end_sec"])) >= 0.5
                for j in range(k)
            ):
                id_conf += 1
        for i in range(k):
            for j in range(i + 1, k):
                gs1, ge1 = float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"])
                gs2, ge2 = float(gt_evs[j]["start_sec"]), float(gt_evs[j]["end_sec"])
                if min(ge1, ge2) - max(gs1, gs2) > 0.0:
                    conc_total += 1
                    ps1, pe1 = spans[i]
                    ps2, pe2 = spans[j]
                    if min(pe1, pe2) - max(ps1, ps2) <= 0.0:
                        conc_sep += 1

    return {
        "n_queries": len(tune_records),
        "strict_tol_sec": 1e-6,
        "vh1_pct": round(100.0 * float(official["retrieval"]["r_at_1"]), 2),
        "fc1_pct": round(100.0 * float(official["full_chain_hit_at_1_monotonic"]), 2),
        "fc1_count": int(sum(fc_hits)),
        "strict_fc1_pct": round(100.0 * float(official["full_chain_hit_at_1_strict_order"]), 2),
        "strict_fc1_count": int(sum(strict_hits)),
        "e2e_pe05_pct": round(100.0 * float(official["per_event_tiou_05_rate"]), 2),
        "e2e_miou_pct": round(100.0 * float(official["e2e_mean_tiou"]), 2),
        "middle_pe05_pct": round(100.0 * float(np.mean(mid_hits)), 2) if mid_hits else 0.0,
        "concurrent_gt_pairs": conc_total,
        "concurrent_separated_pairs": conc_sep,
        "official_concurrent_overlap_consistency_pct": round(100.0 * float(temp_rel.get("concurrent_overlap_consistency", 0.0)), 2),
        "official_strict_order_accuracy_pct": round(100.0 * float(temp_rel.get("strict_order_accuracy", 0.0)), 2),
        "official_monotonic_order_accuracy_pct": round(100.0 * float(temp_rel.get("monotonic_order_accuracy", 0.0)), 2),
        "event_identity_confusion": id_conf,
        "repeated_n": len(rep_fc),
        "repeated_fc1_pct": round(100.0 * float(np.mean(rep_fc)), 2) if rep_fc else 0.0,
        "by_k_fc1_pct": {
            bk: round(100.0 * float(by_len_off.get(bk, {}).get("full_chain_hit_at_1", 0.0)), 2)
            for bk in ("3", "4", "5", ">=6")
        },
        "_fc_hits": fc_hits,
        "_strict_hits": strict_hits,
    }


def _extract_spans_from_preds_json(path: Path) -> tuple[dict[str, str], dict[str, list[tuple[float, float]]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    top1_vid: dict[str, str] = {}
    spans_map: dict[str, list[tuple[float, float]]] = {}
    for qid, entry in data["preds"].items():
        ranked = entry.get("ranked_video_ids") or []
        vid = str(ranked[0]) if ranked else ""
        top1_vid[qid] = vid
        tk = entry.get("top_k_results") or []
        matched = next((r for r in tk if str(r.get("video_id")) == vid), tk[0] if tk else None)
        sp: list[tuple[float, float]] = []
        if matched and matched.get("event_spans"):
            for es in matched["event_spans"]:
                sp.append((float(es["start_sec"]), float(es["end_sec"])))
        spans_map[qid] = sp
    return top1_vid, spans_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-fit", type=int, default=300, help="Number of train_clean captions for OOF weight fit")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()

    # 1. Track A OV320 ablation
    print("[1/4] Evaluating Track A OV320 (A1 vs A5 Gq-Lite)...", flush=True)
    ov320_res = _evaluate_ov320_ablation()
    print(f"  OV320 A1 K-acc={ov320_res['A1_existing_rules']['k_acc']:.4f} ({ov320_res['A1_existing_rules']['mean_ms']:.3f} ms)"
          f" | A5 Gq-Lite K-acc={ov320_res['A5_gq_lite']['k_acc']:.4f} ({ov320_res['A5_gq_lite']['mean_ms']:.3f} ms)", flush=True)

    # 2. Load frozen CPU VPG v5 grounder + OOF uncertainty/ranker
    print("[2/4] Loading VPG v5 3-seed ensemble (CPU) + OOF calibrators...", flush=True)
    grounder = JointVPGTransformerGrounder.from_dir(V5_DIR, device="cpu")
    cal = _load_calibrator()
    u_est = EventUncertaintyEstimator(
        mode="learned_lgbm_calibrated",
        booster_path=PHASE2_MODELS_DIR / "uncertainty_lgbm.txt",
        calibrator=cal,
    )
    c_scorer = CandidateSpanQualityScorer(
        mode="learned_lgbm",
        booster_path=PHASE6_RANKER_PATH,
        feature_schema="debiased",
    )

    # 3. Fit 5 structured-margin potential weights STRICTLY on train_clean (cache cleanly)
    weights_cache = args.out_dir / "train_clean_weights.json"
    if weights_cache.is_file():
        fit_info = json.loads(weights_cache.read_text(encoding="utf-8"))
        fw = fit_info["final_weights"]
        w_full = AFGWeights(
            w_allen=float(fw["w_allen"]),
            w_anti=float(fw["w_anti"]),
            w_ent=float(fw["w_ent"]),
            w_rep=float(fw["w_rep"]),
            w_coact_relax=float(fw["w_coact_relax"]),
        )
        print(f"[3/4] Loaded cached train_clean weights: {fw}", flush=True)
    else:
        print(f"[3/4] Fitting 5 AFG weights strictly on train_clean (n={args.n_train_fit})...", flush=True)
        tr_manifest = json.loads((DATA_ROOT / "splits/train_clean_manifest.json").read_text(encoding="utf-8"))
        tr_records_all = [
            r for r in tr_manifest["activitynet"]["records"]
            if r.get("task_kind") == "captions" and len(r.get("events") or []) >= 2
        ]
        rng = random.Random(args.seed)
        tr_sample_recs = rng.sample(tr_records_all, min(args.n_train_fit, len(tr_records_all)))
        tr_vids = {str(r["video_id"]) for r in tr_sample_recs}
        tr_text_store, _ = _load_text_store(DATA_ROOT / "features/train_clean")
        tr_vid_store = _load_video_store(DATA_ROOT / "features/train_clean", tr_vids)

        fit_samples: list[tuple[SparseVideoGraph, Sequence[RelationEdge], Sequence[tuple[float, float]]]] = []
        for rec in tr_sample_recs:
            vid = str(rec["video_id"])
            ve = tr_vid_store.get(vid)
            if ve is None:
                continue
            c_texts = [str(e["text"]) for e in rec["events"]]
            c_embs = _match_clause_embs(c_texts, tr_text_store)
            if c_embs is None:
                continue
            case = _build_chain_case(
                video_id=vid,
                query_text=str(rec["query_text"]),
                clause_texts=c_texts,
                clause_embs_bb=c_embs,
                vid_entry=ve,
                grounder=grounder,
                u_est=u_est,
                c_scorer=c_scorer,
            )
            gt_spans = [(float(e["start_sec"]), float(e["end_sec"])) for e in rec["events"]]
            fit_samples.append((case["gv"], case["gq_edges"], gt_spans))

        w_full, fit_info = fit_afg_structured_margin_weights(fit_samples, n_epochs=6, lr=0.04, l2_reg=0.05)
        weights_cache.write_text(json.dumps(fit_info, indent=2), encoding="utf-8")
        print(f"  Fit on {len(fit_samples)} clean samples -> weights={fit_info['final_weights']}", flush=True)
        del tr_text_store, tr_vid_store, fit_samples

    # 4. Controlled Protocol A evaluation on Tune 200q (FIXED V5_e2e Top-1 retrieval!)
    print("[4/4] Running Protocol A ablation ladder on Tune 200q (CPU)...", flush=True)
    v5_top1_vid, v5_ref_spans = _extract_spans_from_preds_json(V5_E2E_PREDS)
    v5g_top1_vid, v5g_ref_spans = _extract_spans_from_preds_json(V5G_E2E_PREDS)
    target_qids = set(v5_top1_vid.keys())

    tune_manifest = json.loads((DATA_ROOT / "splits/tune_manifest.json").read_text(encoding="utf-8"))
    tune_records = [
        r for r in tune_manifest["activitynet"]["records"]
        if r.get("task_kind") == "captions" and str(r["query_id"]) in target_qids
    ]
    assert len(tune_records) == 200, f"Expected 200 Tune captions matching V5_e2e, got {len(tune_records)}"
    group_ids = [str(r["source_group_id"]) for r in tune_records]

    needed_tune_vids = {str(v5_top1_vid[str(r["query_id"])]) for r in tune_records}
    tune_text_store, _ = _load_text_store(DATA_ROOT / "features/tune")
    tune_vid_store = _load_video_store(DATA_ROOT / "features/tune_dense128", needed_tune_vids)

    tune_cases: dict[str, dict[str, Any]] = {}
    repeated_qids: set[str] = set()
    missing_vids = 0
    for rec in tune_records:
        qid = str(rec["query_id"])
        vid = v5_top1_vid[qid]
        ve = tune_vid_store.get(vid)
        c_texts = [str(e["text"]) for e in rec["events"]]
        c_embs = _match_clause_embs(c_texts, tune_text_store)
        if ve is None or c_embs is None:
            missing_vids += 1
            continue
        case = _build_chain_case(
            video_id=vid,
            query_text=str(rec["query_text"]),
            clause_texts=c_texts,
            clause_embs_bb=c_embs,
            vid_entry=ve,
            grounder=grounder,
            u_est=u_est,
            c_scorer=c_scorer,
        )
        tune_cases[qid] = case
        if case["has_repeat"]:
            repeated_qids.add(qid)

    print(f"  Built sparse Gv for {len(tune_cases)}/200 Tune queries (missing={missing_vids}, repeated={len(repeated_qids)})", flush=True)

    # Helper to decode one ablation config
    def _run_cfg(
        cfg_name: str,
        fn,
    ) -> dict[str, Any]:
        pred_map: dict[str, list[tuple[float, float]]] = {}
        lats: list[float] = []
        n_dustbin_fallback = 0
        for rec in tune_records:
            qid = str(rec["query_id"])
            if qid not in tune_cases:
                pred_map[qid] = list(v5_ref_spans.get(qid, []))
                continue
            t0 = perf_counter()
            sp, n_fb = fn(tune_cases[qid])
            lats.append((perf_counter() - t0) * 1000.0)
            pred_map[qid] = sp
            n_dustbin_fallback += n_fb
        met = _score_predictions(tune_records, pred_map, v5_top1_vid, repeated_qids)
        met["solver_mean_ms"] = round(float(np.mean(lats)), 4) if lats else 0.0
        met["solver_p95_ms"] = round(float(np.percentile(lats, 95)), 4) if lats else 0.0
        met["dustbin_fallback_events"] = n_dustbin_fallback
        return met

    def _decode_afg(case: dict[str, Any], weights: AFGWeights, edges_override: Sequence[RelationEdge] | None = None):
        gv: SparseVideoGraph = case["gv"]
        edges = edges_override if edges_override is not None else case["gq_edges"]
        idxs, _, _ = solve_calibrated_afg(gv, edges, weights, max_trws_iters=20)
        spans_out: list[tuple[float, float]] = []
        n_fb = 0
        for k, ci in enumerate(idxs):
            cands_k = gv.candidates_per_event[k]
            if ci >= len(cands_k):
                # UNKNOWN dustbin -> safe API fallback to original VPG span (candidate 0)
                spans_out.append(cands_k[0])
                n_fb += 1
            else:
                spans_out.append(cands_k[ci])
        return spans_out, n_fb

    def _decode_markov_dp(case: dict[str, Any]):
        gv: SparseVideoGraph = case["gv"]
        cands = [list(r) for r in gv.candidates_per_event]
        quals = [p.tolist() for p in gv.candidate_hit_probs]
        chosen, _ = decode_multicandidate_chain_dp(
            cands,
            quals,
            relations_to_prev=case["legacy_rels"],
            uncertainties=gv.event_uncertainties,
            duration_sec=gv.duration_sec,
            delta_accept=0.02,
            anchor_weight=0.05,
        )
        return chosen, 0

    w_allen_only = AFGWeights(w_allen=w_full.w_allen, w_anti=0.0, w_ent=0.0, w_rep=0.0, w_coact_relax=w_full.w_coact_relax)
    w_allen_anti_rep = AFGWeights(w_allen=w_full.w_allen, w_anti=w_full.w_anti, w_ent=0.0, w_rep=w_full.w_rep, w_coact_relax=w_full.w_coact_relax)
    w_default_prior = AFGWeights()  # diagnostic reference: un-shrunk balanced prior

    rng10 = random.Random(args.seed + 10)
    rng20 = random.Random(args.seed + 20)
    edges_10 = {qid: _perturb_temporal_edges(c["gq_edges"], 0.10, rng10) for qid, c in tune_cases.items()}
    edges_20 = {qid: _perturb_temporal_edges(c["gq_edges"], 0.20, rng20) for qid, c in tune_cases.items()}

    # Reference frozen baselines
    c0_ref = _score_predictions(tune_records, v5_ref_spans, v5_top1_vid, repeated_qids)
    c0_v5g_ref = _score_predictions(tune_records, v5g_ref_spans, v5g_top1_vid, repeated_qids)

    configs: dict[str, dict[str, Any]] = {
        "C0_V5_frozen": c0_ref,
        "REF_V5_plus_G_frozen": c0_v5g_ref,
        "C0_V5_cpu_base": _run_cfg("C0_V5_cpu_base", lambda c: (c["base_spans"], 0)),
        "AC_a_GqLite_Markov1": _run_cfg("AC_a_GqLite_Markov1", _decode_markov_dp),
        "AC_b_AFG_Allen_Dustbin": _run_cfg("AC_b_AFG_Allen_Dustbin", lambda c: _decode_afg(c, w_allen_only)),
        "AC_c_AFG_Anti_Rep": _run_cfg("AC_c_AFG_Anti_Rep", lambda c: _decode_afg(c, w_allen_anti_rep)),
        "AC_d_AFG_Full_fit": _run_cfg("AC_d_AFG_Full_fit", lambda c: _decode_afg(c, w_full)),
        "AC_d_AFG_prior_ref": _run_cfg("AC_d_AFG_prior_ref", lambda c: _decode_afg(c, w_default_prior)),
        "AC_stress_flip10": _run_cfg("AC_stress_flip10", lambda c: _decode_afg(c, w_full, edges_10.get(next(k for k, v in tune_cases.items() if v is c)))),
        "AC_stress_flip20": _run_cfg("AC_stress_flip20", lambda c: _decode_afg(c, w_full, edges_20.get(next(k for k, v in tune_cases.items() if v is c)))),
    }

    # Compute paired stats vs C0_V5_cpu_base and vs REF_V5_plus_G_frozen
    base_fc = configs["C0_V5_cpu_base"]["_fc_hits"]
    base_st = configs["C0_V5_cpu_base"]["_strict_hits"]
    v5g_fc = configs["REF_V5_plus_G_frozen"]["_fc_hits"]
    v5g_st = configs["REF_V5_plus_G_frozen"]["_strict_hits"]

    comparisons: dict[str, Any] = {}
    for name, met in configs.items():
        if name in ("C0_V5_frozen", "REF_V5_plus_G_frozen", "C0_V5_cpu_base"):
            continue
        comparisons[name] = {
            "vs_V5_base_fc1": paired_cluster_bootstrap(base_fc, met["_fc_hits"], group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=args.seed),
            "vs_V5_base_fc1_mcnemar_p": round(exact_mcnemar_pvalue(base_fc, met["_fc_hits"]), 6),
            "vs_V5_base_strict": paired_cluster_bootstrap(base_st, met["_strict_hits"], group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=args.seed),
            "vs_V5_base_strict_mcnemar_p": round(exact_mcnemar_pvalue(base_st, met["_strict_hits"]), 6),
            "vs_V5G_fc1": paired_cluster_bootstrap(v5g_fc, met["_fc_hits"], group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=args.seed),
            "vs_V5G_strict": paired_cluster_bootstrap(v5g_st, met["_strict_hits"], group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=args.seed),
            "vs_V5G_strict_mcnemar_p": round(exact_mcnemar_pvalue(v5g_st, met["_strict_hits"]), 6),
        }

    # Strip private hit vectors into dedicated per_query_hits map before saving receipt
    per_query_hits = {k: {"fc_hits": v.pop("_fc_hits"), "strict_hits": v.pop("_strict_hits")} for k, v in configs.items()}

    elapsed_sec = perf_counter() - t_start
    receipt = build_experiment_receipt(
        experiment_id="H-CORE-2_GqLite_CalibratedAFG",
        hypothesis_id="H-CORE-2",
        split="tune_200q_protocol_a",
        n_queries=len(tune_records),
        seed=args.seed,
        metrics={"ov320": ov320_res, "tune_200q_configs": configs},
        stats={"comparisons": comparisons, "train_clean_weight_fit": fit_info},
        compute_telemetry={"device": "cpu", "elapsed_sec": round(elapsed_sec, 2), "n_train_fit": args.n_train_fit},
        extra={"per_query_hits": per_query_hits, "query_ids": [str(r["query_id"]) for r in tune_records]},
    )
    out_path = args.out_dir / "hcore2_results.json"
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== H-CORE-2 Tune 200q Summary (Protocol A, CPU-only) ===")
    print(f"{'Config':<26} {'VH@1':>6} {'FC@1':>6} {'Strict':>7} {'PE@0.5':>7} {'Mid':>6} {'ConcSep':>8} {'IdConf':>7} {'ms':>7}")
    for name, met in configs.items():
        print(
            f"{name:<26} {met['vh1_pct']:>5.2f}% {met['fc1_pct']:>5.2f}% {met['strict_fc1_pct']:>6.2f}% "
            f"{met['e2e_pe05_pct']:>6.2f}% {met['middle_pe05_pct']:>5.2f}% "
            f"{met['concurrent_separated_pairs']:>3}/{met['concurrent_gt_pairs']:<4} "
            f"{met['event_identity_confusion']:>7} {met.get('solver_mean_ms', 0.0):>7.2f}"
        )
    print(f"\nSaved receipt: {out_path} ({elapsed_sec:.1f}s)")


if __name__ == "__main__":
    main()
