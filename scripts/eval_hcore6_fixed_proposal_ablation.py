"""H-CORE-6 / H-CORE-7 Fixed-Candidate / Fixed-Proposal 3-Pillar Ablation Harness.

Supports frozen `preds.json` + `--hcore4b-ckpt` extracting REAL multi-scale Trident Top-12 NMS
proposals (`[48, 24, 12, 6]` pyramid) + ordered `base_pred_spans` on CPU!
Tests ALL 6 isolated modes (`non_graph`, `temporal_only`, `entity_consistency`,
`object_state_transition`, `sparse_gv_evidence`, `combined`) under BOTH `dustbin=ON`
and `dustbin=OFF` (+ `combined_rep_anti` with `psi_rep` + `psi_anti` from `Calibrated-AFG`).

Zero-Leakage & Official Evaluator:
- Uses official `evaluate_activitynet_full_chain` (`Strict tol=1e-6s`) + `core_research_stats`.
- NEVER touches `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, or `tvr_val`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np

from videntra.config.paths import resolve_env_db_path
from videntra.evaluation.core_research_stats import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    build_experiment_receipt,
    exact_mcnemar_pvalue,
    paired_cluster_bootstrap,
)
from videntra.evaluation.multievent_evaluator import compute_tiou, evaluate_activitynet_full_chain
from videntra.localization.multiscale_vpg import load_multiscale_vpg_checkpoint
from videntra.localization.selective_relocalization import _tiou_1d
from videntra.localization.video_evidence_graph import (
    PillarWeights,
    VideoEvidenceGraph,
    build_video_evidence_graph,
    compute_pillar_potentials,
    decode_with_evidence_graph,
    load_cached_sqlite_evidence,
)
from videntra.localization.calibrated_afg import (
    compute_unary_potentials,
    solve_afg_dp,
    solve_afg_trws,
)
from videntra.query.relation_graph import RelationEdge, build_query_relation_graph

DATA_ROOT = Path("work/activitynet_videocomp_20261124")
DEFAULT_PREDS = Path("work/experiments/hcore4b_adaptive_trident/full_s20261213/eval_tune_vprg/proposals_tune200q.json")
DEFAULT_CKPT = Path("work/experiments/hcore4b_adaptive_trident/full_s20261213/vpg_transformer_s20261213.pt")
DEFAULT_OUT = Path("work/experiments/hcore6_on_hcore4b")
BACKBONES = ("pe_bigg", "pe_l", "sig400")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _load_text_store(feat_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    vocab = json.loads((feat_dir / "text_vocab.json").read_text(encoding="utf-8"))
    tid_to_text = {str(item["text_id"]): str(item["text"]) for item in vocab}
    s0 = sorted(feat_dir.glob("*_s000.npz"))[0]
    z = np.load(s0, allow_pickle=False)
    tids = [str(x) for x in z["text_ids"].tolist()]
    bb_mats = {b: np.asarray(z[f"{b}_texts"], dtype=np.float32) for b in BACKBONES}
    out: dict[str, dict[str, np.ndarray]] = {}
    for idx, tid in enumerate(tids):
        txt = tid_to_text.get(tid)
        if txt is not None and txt not in out:
            out[txt] = {b: bb_mats[b][idx] for b in BACKBONES}
    return out


def _load_video_store(feat_dir: Path, needed_vids: set[str]) -> dict[str, dict[str, Any]]:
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


def _match_clause_embs(clause_texts: Sequence[str], text_store: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, np.ndarray] | None:
    vecs: dict[str, list[np.ndarray]] = {b: [] for b in BACKBONES}
    for ct in clause_texts:
        hit = text_store.get(ct) or text_store.get(ct.strip()) or text_store.get(ct.strip().rstrip(".")) or text_store.get(ct.strip() + ".")
        if hit is None:
            return None
        for b in BACKBONES:
            vecs[b].append(hit[b])
    return {b: np.stack(vecs[b], axis=0).astype(np.float32) for b in BACKBONES}


def _extract_top1_and_spans(
    preds_path: Path,
) -> tuple[dict[str, str], dict[str, list[tuple[float, float]]], dict[str, list[dict[str, Any]]]]:
    data = json.loads(preds_path.read_text(encoding="utf-8"))
    top1_vid: dict[str, str] = {}
    spans_map: dict[str, list[tuple[float, float]]] = {}
    meta_map: dict[str, list[dict[str, Any]]] = {}
    for qid, entry in data["preds"].items():
        ranked = entry.get("ranked_video_ids") or []
        vid = str(ranked[0]) if ranked else ""
        top1_vid[qid] = vid
        tk = entry.get("top_k_results") or []
        matched = next((r for r in tk if str(r.get("video_id")) == vid), tk[0] if tk else None)
        sp: list[tuple[float, float]] = []
        meta_list: list[dict[str, Any]] = []
        if matched and matched.get("event_spans"):
            for es in matched["event_spans"]:
                sp.append((float(es["start_sec"]), float(es["end_sec"])))
                meta_list.append(es)
        spans_map[qid] = sp
        meta_map[qid] = meta_list
    return top1_vid, spans_map, meta_map


def _exterior_delta_vec(
    ts: np.ndarray,
    v_mod: np.ndarray,
    s: float,
    e: float,
    *,
    ctx_frac: float = 0.25,
    min_ctx_frac: float = 0.02,
    max_ctx_frac: float = 0.12,
    dur: float = 1.0,
) -> np.ndarray | None:
    """Compute strictly exterior unit `Pre -> Post` delta in `v_mod` space (zero interior overlap)."""
    if v_mod.shape[0] < 3 or ts.size < 3:
        return None
    d = max(1e-3, float(dur))
    tau = ts / d
    sn = float(s) / d
    en = float(e) / d
    span_d = max(1e-4, en - sn)
    ctx = float(np.clip(ctx_frac * span_d, min_ctx_frac, max_ctx_frac))
    pre_m = (tau >= (sn - ctx)) & (tau < sn)
    post_m = (tau > en) & (tau <= (en + ctx))
    if not np.any(pre_m) or not np.any(post_m):
        return None
    delta = np.mean(v_mod[post_m], axis=0) - np.mean(v_mod[pre_m], axis=0)
    nd = float(np.linalg.norm(delta))
    if nd <= 1e-8:
        return None
    return delta / nd


def _compute_vmod_state_extra(
    gv: VideoEvidenceGraph,
    ts: np.ndarray,
    v_mod: np.ndarray,
    dir_vecs_per_ev: Sequence[np.ndarray | None],
    *,
    w_state: float,
    require_state_cue: bool = True,
) -> tuple[list[np.ndarray], int, int]:
    """Return `(unary_extra_list, n_active_clauses, n_nonzero_cands)` using strictly exterior `Pre -> Post`."""
    k_ev = len(gv.candidates_per_event)
    extras = [np.zeros((len(gv.candidates_per_event[k]) + 1,), dtype=np.float64) for k in range(k_ev)]
    active_clauses = 0
    nonzero_cands = 0
    if w_state <= 0.0:
        return extras, 0, 0
    for k in range(k_ev):
        if require_state_cue and gv.state_cues[k] is None:
            continue
        dv = dir_vecs_per_ev[k] if k < len(dir_vecs_per_ev) else None
        if dv is None or dv.size != v_mod.shape[1]:
            continue
        ndv = float(np.linalg.norm(dv))
        if ndv <= 1e-8:
            continue
        dv_u = dv / ndv
        obs_k = 1.0 - float(gv.event_uncertainties[k])
        if obs_k <= 1e-6:
            continue
        clause_hit = False
        for j, (s, e) in enumerate(gv.candidates_per_event[k]):
            dvec = _exterior_delta_vec(ts, v_mod, s, e, dur=gv.duration_sec)
            if dvec is None:
                continue
            val = w_state * obs_k * float(np.dot(dvec, dv_u))
            if abs(val) > 1e-12:
                extras[k][j] = val
                nonzero_cands += 1
                clause_hit = True
        if clause_hit:
            active_clauses += 1
    return extras, active_clauses, nonzero_cands


def _auroc_binary(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact rank-sum AUROC without external dependencies."""
    n_p = len(pos_scores)
    n_n = len(neg_scores)
    if n_p == 0 or n_n == 0:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(n_p * n_n)


def _run_proxy_counterfactual_probes(
    graphs: Mapping[str, tuple[VideoEvidenceGraph, list[RelationEdge]]],
    state_ctx: Mapping[str, dict[str, Any]],
    global_w_vec: np.ndarray | None,
    *,
    seed: int,
) -> dict[str, Any]:
    """[PROXY / COUNTERFACTUAL PROBE] Strictly separated from GT benchmark metrics."""
    rng = np.random.default_rng(seed)
    qids = sorted(graphs.keys())

    # Pool of (qid, event_idx, centered_span_vec) for cross-video actor-swap distractors
    ent_pool: list[tuple[str, np.ndarray]] = []
    for qid in qids:
        gv, _ = graphs[qid]
        for k in range(len(gv.candidates_per_event)):
            if gv.base_afg.span_centered_embs[k].shape[0] > 0:
                ent_pool.append((gv.video_id, gv.base_afg.span_centered_embs[k][0]))

    ent_pos: list[float] = []
    ent_neg: list[float] = []
    ent_pair_ok = 0
    if ent_pool:
        for qid in qids:
            gv, edges = graphs[qid]
            for e in edges:
                if e.family == "coreference" and e.rel == "same_entity":
                    i, j = e.src, e.dst
                    if i >= len(gv.candidates_per_event) or j >= len(gv.candidates_per_event):
                        continue
                    vi = gv.base_afg.span_centered_embs[i][0]
                    vj = gv.base_afg.span_centered_embs[j][0]
                    obs_g = (1.0 - float(gv.event_uncertainties[i])) * (1.0 - float(gv.event_uncertainties[j]))
                    if obs_g <= 1e-6:
                        continue
                    # Pick a cross-video distractor
                    for _ in range(10):
                        d_vid, d_vec = ent_pool[int(rng.integers(0, len(ent_pool)))]
                        if d_vid != gv.video_id:
                            break
                    else:
                        continue
                    sp = float(e.confidence) * obs_g * float(np.dot(vi, vj))
                    sn = float(e.confidence) * obs_g * float(np.dot(vi, d_vec))
                    ent_pos.append(sp)
                    ent_neg.append(sn)
                    if sp > sn:
                        ent_pair_ok += 1

    # Pool of valid exterior deltas for cross-video state-mismatch distractors
    state_pool: list[tuple[str, np.ndarray]] = []
    state_pool_qcond: list[tuple[str, np.ndarray]] = []
    for qid in qids:
        sc = state_ctx.get(qid)
        gv, _ = graphs[qid]
        if not sc:
            continue
        ts, v_mod = sc["ts"], sc["v_mod"]
        v_st = sc.get("v_state_seq")
        for k in range(len(gv.candidates_per_event)):
            s0, e0 = gv.candidates_per_event[k][0]
            dv = _exterior_delta_vec(ts, v_mod, s0, e0, dur=gv.duration_sec)
            if dv is not None:
                state_pool.append((gv.video_id, dv))
            if v_st is not None:
                dv_q = _exterior_delta_vec(ts, v_st, s0, e0, dur=gv.duration_sec)
                if dv_q is not None:
                    state_pool_qcond.append((gv.video_id, dv_q))

    def _probe_state(label: str, src_mode: str) -> dict[str, Any]:
        pos_sc: list[float] = []
        rev_sc: list[float] = []
        xvid_sc: list[float] = []
        rev_ok = 0
        xvid_ok = 0
        eff_pool = state_pool_qcond if (src_mode == "query_conditioned" and state_pool_qcond) else state_pool
        for qid in qids:
            gv, _ = graphs[qid]
            sc = state_ctx.get(qid)
            if not sc:
                continue
            ts = sc["ts"]
            v_mat = sc["v_state_seq"] if (src_mode == "query_conditioned" and sc.get("v_state_seq") is not None) else sc["v_mod"]
            for k in range(len(gv.candidates_per_event)):
                if src_mode != "query_conditioned" and gv.state_cues[k] is None:
                    continue
                if src_mode == "model_global_weight":
                    target_dv = global_w_vec
                elif src_mode == "query_conditioned":
                    qc_list = sc.get("qcond_dir_vecs") or ()
                    target_dv = qc_list[k] if k < len(qc_list) else None
                else:
                    target_dv = sc["prop_dir_vecs"][k]
                if target_dv is None or float(np.linalg.norm(target_dv)) <= 1e-8:
                    continue
                t_u = target_dv / float(np.linalg.norm(target_dv))
                obs_k = 1.0 - float(gv.event_uncertainties[k])
                s0, e0 = gv.candidates_per_event[k][0]
                d_real = _exterior_delta_vec(ts, v_mat, s0, e0, dur=gv.duration_sec)
                if d_real is None:
                    continue
                for _ in range(10):
                    d_vid, d_other = eff_pool[int(rng.integers(0, len(eff_pool)))]
                    if d_vid != gv.video_id:
                        break
                else:
                    continue
                sp = obs_k * float(np.dot(d_real, t_u))
                sr = -sp  # Pre <-> Post temporal reversal flips exterior delta sign
                sx = obs_k * float(np.dot(d_other, t_u))
                pos_sc.append(sp)
                rev_sc.append(sr)
                xvid_sc.append(sx)
                if sp > sr:
                    rev_ok += 1
                if sp > sx:
                    xvid_ok += 1
        n = len(pos_sc)
        note_map = {
            "model_global_weight": "Non-circular global learned model.prepost_delta.proj.weight",
            "query_conditioned": "Non-circular query-conditioned q_state_dir = W_t(q_k) (zero anchor dependence)",
            "proposals_per_event": "Per-event state_dir_vec from axial anchor (contains anchor circularity; compare vs global/qcond)",
        }
        return {
            "label": label,
            "n_pairs": n,
            "note": note_map[src_mode],
            "vs_temporal_reversal_auroc": round(_auroc_binary(pos_sc, rev_sc), 4),
            "vs_temporal_reversal_pair_acc": round(rev_ok / max(1, n), 4),
            "vs_cross_video_mismatch_auroc": round(_auroc_binary(pos_sc, xvid_sc), 4),
            "vs_cross_video_mismatch_pair_acc": round(xvid_ok / max(1, n), 4),
        }

    return {
        "tag": "PROXY_COUNTERFACTUAL_PROBE_NOT_GT",
        "entity_consistency_actor_swap": {
            "n_pairs": len(ent_pos),
            "auroc": round(_auroc_binary(ent_pos, ent_neg), 4),
            "pair_acc": round(ent_pair_ok / max(1, len(ent_pos)), 4),
            "mean_pos": round(float(np.mean(ent_pos)), 4) if ent_pos else 0.0,
            "mean_neg": round(float(np.mean(ent_neg)), 4) if ent_neg else 0.0,
        },
        "object_state_transition_global_weight": _probe_state("model_global_weight", "model_global_weight"),
        "object_state_transition_query_conditioned": _probe_state("query_conditioned", "query_conditioned"),
        "object_state_transition_proposals_per_event": _probe_state("proposals_per_event", "proposals_per_event"),
    }


def _nms_trident_candidates(
    scores_row: np.ndarray,
    spans_row_sec: np.ndarray,
    *,
    max_cands: int = 12,
    iou_thresh: float = 0.85,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    order = np.argsort(-scores_row, kind="mergesort")
    chosen_spans: list[tuple[float, float]] = []
    chosen_probs: list[float] = []
    probs_all = _sigmoid(scores_row)
    for idx_np in order:
        idx = int(idx_np)
        s, e = float(spans_row_sec[idx, 0]), float(spans_row_sec[idx, 1])
        if e <= s + 0.1:
            continue
        if all(_tiou_1d(s, e, os, oe) < iou_thresh for os, oe in chosen_spans):
            chosen_spans.append((round(s, 4), round(e, 4)))
            chosen_probs.append(float(np.clip(probs_all[idx], 0.02, 0.98)))
        if len(chosen_spans) >= max_cands:
            break
    if not chosen_spans:
        chosen_spans = [(float(spans_row_sec[0, 0]), float(spans_row_sec[0, 1]))]
        chosen_probs = [0.5]
    return chosen_spans, np.asarray(chosen_probs, dtype=np.float64)


def _score_official_with_diagnostics(
    records: Sequence[Mapping[str, Any]],
    spans_by_qid: Mapping[str, Sequence[tuple[float, float]]],
    top1_vid_by_qid: Mapping[str, str],
) -> dict[str, Any]:
    preds_payload: dict[str, Any] = {}
    for rec in records:
        qid = str(rec["query_id"])
        vid = str(top1_vid_by_qid.get(qid, ""))
        gt_evs = rec["events"]
        spans = list(spans_by_qid.get(qid, []))
        ev_dicts = [
            {"clause_id": str(gt_evs[i]["clause_id"]), "start_sec": float(spans[i][0]), "end_sec": float(spans[i][1])}
            for i in range(min(len(gt_evs), len(spans)))
        ]
        preds_payload[qid] = {
            "ranked_video_ids": [vid] if vid else [],
            "top_k_results": [{"video_id": vid, "event_spans": ev_dicts}] if vid else [],
        }
    official = evaluate_activitynet_full_chain(records, preds_payload, tiou_threshold=0.5)
    temp_rel = dict(official.get("temporal_relations") or {})
    fc_hits = [int(x) for x in official["per_query_hits"]]
    st_hits = [int(x) for x in official["per_query_strict_hits"]]

    dup_span_pairs = 0
    adj_merge_pairs = 0
    id_conf = 0
    conc_total = 0
    conc_sep = 0
    for rec in records:
        qid = str(rec["query_id"])
        if str(top1_vid_by_qid.get(qid, "")) != str(rec["video_id"]):
            continue
        gt_evs = rec["events"]
        k = len(gt_evs)
        spans = list(spans_by_qid.get(qid, []))
        if len(spans) != k:
            continue
        ious = [compute_tiou(spans[i][0], spans[i][1], float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"])) for i in range(k)]
        for i in range(k):
            if ious[i] < 0.5 and any(
                j != i and compute_tiou(spans[i][0], spans[i][1], float(gt_evs[j]["start_sec"]), float(gt_evs[j]["end_sec"])) >= 0.5
                for j in range(k)
            ):
                id_conf += 1
        for i in range(k):
            for j in range(i + 1, k):
                ps1, pe1 = spans[i]
                ps2, pe2 = spans[j]
                p_iou = _tiou_1d(ps1, pe1, ps2, pe2)
                if p_iou >= 0.90:
                    dup_span_pairs += 1
                if j == i + 1 and p_iou >= 0.50:
                    adj_merge_pairs += 1
                gs1, ge1 = float(gt_evs[i]["start_sec"]), float(gt_evs[i]["end_sec"])
                gs2, ge2 = float(gt_evs[j]["start_sec"]), float(gt_evs[j]["end_sec"])
                if min(ge1, ge2) - max(gs1, gs2) > 0.0:
                    conc_total += 1
                    if min(pe1, pe2) - max(ps1, ps2) <= 0.0:
                        conc_sep += 1

    return {
        "vh1_pct": round(100.0 * float(official["retrieval"]["r_at_1"]), 2),
        "fc1_pct": round(100.0 * float(official["full_chain_hit_at_1_monotonic"]), 2),
        "strict_fc1_pct": round(100.0 * float(official["full_chain_hit_at_1_strict_order"]), 2),
        "pe05_pct": round(100.0 * float(official["per_event_tiou_05_rate"]), 2),
        "miou_pct": round(100.0 * float(official["e2e_mean_tiou"]), 2),
        "conc_cons_pct": round(100.0 * float(temp_rel.get("concurrent_overlap_consistency", 0.0)), 2),
        "strict_ord_pct": round(100.0 * float(temp_rel.get("strict_order_accuracy", 0.0)), 2),
        "dup_span_pairs": dup_span_pairs,
        "adj_merge_pairs": adj_merge_pairs,
        "id_conf": id_conf,
        "conc_sep": conc_sep,
        "conc_total": conc_total,
        "_fc_hits": fc_hits,
        "_strict_hits": st_hits,
    }


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-json", type=Path, default=DEFAULT_PREDS)
    ap.add_argument("--hcore4b-ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-cands", type=int, default=12)
    ap.add_argument(
        "--state-dir-source",
        choices=("none", "proposals_per_event", "model_global_weight", "query_conditioned"),
        default="none",
        help="Source for exterior Pre->Post state direction vector in v_mod space.",
    )
    ap.add_argument("--run-proxy-probes", action="store_true")
    ap.add_argument("--mu-corpus-npy", type=Path, default=None, help="Optional train-only corpus global mean .npy for entity_consistency.")
    ap.add_argument("--out-name", type=str, default="fixed_proposal_ablation.json")
    args = ap.parse_args()

    mu_corpus: np.ndarray | None = None
    if args.mu_corpus_npy is not None:
        mu_corpus = np.load(args.mu_corpus_npy, allow_pickle=False).astype(np.float64)

    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0_all = perf_counter()

    top1_vid, ref_spans, span_meta_map = _extract_top1_and_spans(args.preds_json)
    preds_raw = json.loads(args.preds_json.read_text(encoding="utf-8"))
    state_npz_data: Any | None = None
    state_npz_rel = preds_raw.get("state_features_npz")
    if state_npz_rel:
        cand_npz = Path(str(state_npz_rel))
        if not cand_npz.is_file():
            cand_npz = args.preds_json.parent / cand_npz.name
        if cand_npz.is_file():
            state_npz_data = np.load(str(cand_npz), allow_pickle=False)
    target_qids = set(top1_vid.keys())
    tune_manifest = json.loads((DATA_ROOT / "splits/tune_manifest.json").read_text(encoding="utf-8"))
    records = [
        r for r in tune_manifest["activitynet"]["records"]
        if r.get("task_kind") == "captions" and str(r["query_id"]) in target_qids
    ]
    group_ids = [str(r["source_group_id"]) for r in records]
    needed_vids = {str(top1_vid[str(r["query_id"])]) for r in records if top1_vid.get(str(r["query_id"]))}

    db_path = resolve_env_db_path()
    ev_db = load_cached_sqlite_evidence(db_path, sorted(needed_vids))
    text_store = _load_text_store(DATA_ROOT / "features/tune")
    vid_store = _load_video_store(DATA_ROOT / "features/tune_dense128", needed_vids)

    model = load_multiscale_vpg_checkpoint(args.hcore4b_ckpt, device="cpu")
    model.eval()
    model_type_name = type(model).__name__
    global_w_vec: np.ndarray | None = None
    if hasattr(model, "prepost_delta") and hasattr(model.prepost_delta, "proj"):
        gw_t = model.prepost_delta.proj.weight.detach().float().cpu().numpy().ravel()
        if float(np.linalg.norm(gw_t)) > 1e-8:
            global_w_vec = gw_t.astype(np.float64)
    rel_map = {"start": 0, "before": 1, "after": 2, "simultaneous": 3}

    graphs: dict[str, tuple[VideoEvidenceGraph, list[RelationEdge]]] = {}
    state_ctx: dict[str, dict[str, Any]] = {}
    base_axial_spans_map: dict[str, list[tuple[float, float]]] = {}
    trident_argmax_map: dict[str, list[tuple[float, float]]] = {}
    oracle_ev_hits = 0
    total_ev = 0
    n_clauses_tot = 0
    n_state_cue_clauses = 0
    n_prepost_valid_clauses = 0
    n_cue_and_valid_clauses = 0

    with torch.no_grad():
        for rec in records:
            qid = str(rec["query_id"])
            vid = top1_vid[qid]
            ve = vid_store.get(vid)
            c_texts = [str(e["text"]) for e in rec["events"]]
            c_embs = _match_clause_embs(c_texts, text_store)
            if ve is None or c_embs is None:
                continue
            ts = ve["timestamps_sec"]
            dur = float(ve["duration_sec"])
            frames_bb = ve["frames"]
            k_ev = len(c_texts)
            gq = build_query_relation_graph(str(rec["query_text"]))
            if len(gq.events) == k_ev:
                edges = list(gq.edges)
                legacy_rels = [ec.relation_to_prev for ec in gq.to_legacy_event_clauses()]
            else:
                edges = [
                    RelationEdge(src=i - 1, dst=i, family="temporal_allen", rel="precedes_monotonic", explicit=False, confidence=0.35)
                    for i in range(1, k_ev)
                ]
                legacy_rels = ["start"] + ["before"] * max(0, k_ev - 1)

            f_tens = {b: torch.from_numpy(frames_bb[b]).unsqueeze(0).float() for b in BACKBONES}
            c_tens = {b: torch.from_numpy(c_embs[b]).unsqueeze(0).float() for b in BACKBONES}
            pts_t = torch.from_numpy(ts).unsqueeze(0).float()
            dur_t = torch.tensor([dur], dtype=torch.float32)
            wc = np.array([max(1.0, float(len(t.split()))) for t in c_texts], dtype=np.float32)
            ws_t = torch.from_numpy(wc / max(1.0, float(wc.sum()))).unsqueeze(0)
            rel_t = torch.tensor([[rel_map.get(r, -1) for r in legacy_rels]], dtype=torch.long)

            out = model.encode_and_decode(
                frame_embs=f_tens,
                clause_embs=c_tens,
                pts_sec=pts_t,
                duration_sec=dur_t,
                word_shares=ws_t,
                rel_ids=rel_t,
            )
            cat_scores = out["trident_center_scores"][0].numpy()  # (K, 90)
            cat_spans_sec = np.clip(out["trident_all_spans"][0].numpy() * dur, 0.0, dur)  # (K, 90, 2)
            trid_t = out.get("trident_pred_spans", out["pred_spans"])
            trid_top = np.clip(trid_t[0].numpy() * dur, 0.0, dur)
            base_top = np.clip(out["base_pred_spans"][0].numpy() * dur, 0.0, dur)
            trident_argmax_map[qid] = [(float(trid_top[k, 0]), float(trid_top[k, 1])) for k in range(k_ev)]
            base_axial_spans_map[qid] = [(float(base_top[k, 0]), float(base_top[k, 1])) for k in range(k_ev)]

            cands_all: list[list[tuple[float, float]]] = []
            probs_all: list[np.ndarray] = []
            uncs: list[float] = []
            for k in range(k_ev):
                ck, pk = _nms_trident_candidates(cat_scores[k], cat_spans_sec[k], max_cands=args.max_cands, iou_thresh=0.85)
                cands_all.append(ck)
                probs_all.append(pk)
                uncs.append(float(np.clip(1.0 - pk[0], 0.05, 0.90)))
                if vid == str(rec["video_id"]):
                    gs, ge = float(rec["events"][k]["start_sec"]), float(rec["events"][k]["end_sec"])
                    total_ev += 1
                    if any(compute_tiou(s, e, gs, ge) >= 0.5 for s, e in ck):
                        oracle_ev_hits += 1

            f_cat = np.concatenate([
                frames_bb[b].astype(np.float32) / np.maximum(1e-8, np.linalg.norm(frames_bb[b].astype(np.float32), axis=-1, keepdims=True))
                for b in BACKBONES
            ], axis=-1)
            c_cat = np.concatenate([
                c_embs[b].astype(np.float32) / np.maximum(1e-8, np.linalg.norm(c_embs[b].astype(np.float32), axis=-1, keepdims=True))
                for b in BACKBONES
            ], axis=-1)
            db_v = ev_db.get(vid, {})
            gv = build_video_evidence_graph(
                video_id=vid,
                duration_sec=dur,
                timestamps_sec=ts,
                frame_embeddings=f_cat,
                candidates_per_event=cands_all,
                candidate_hit_probs=probs_all,
                event_uncertainties=np.asarray(uncs, dtype=np.float64),
                clause_texts=c_texts,
                clause_embeddings=c_cat,
                evidence_nodes=db_v.get("evidence_nodes", ()),
                shot_boundaries_sec=db_v.get("shot_boundaries_sec", ()),
                has_ocr_index=bool(db_v.get("has_ocr_index", False)),
                has_asr_index=bool(db_v.get("has_asr_index", False)),
                has_object_index=bool(db_v.get("has_object_index", False)),
                pts_source="pts_x_time_base",
                mu_corpus=mu_corpus,
            )
            graphs[qid] = (gv, edges)
            # Load per-event exported state_dir_vec & query-conditioned q_state_dir (NON-CIRCULAR) when present
            meta_k = span_meta_map.get(qid, [])
            prop_dvs: list[np.ndarray | None] = []
            qcond_dvs: list[np.ndarray | None] = []
            out_qsd = out.get("q_state_dir")
            for k in range(k_ev):
                n_clauses_tot += 1
                has_cue = gv.state_cues[k] is not None
                if has_cue:
                    n_state_cue_clauses += 1
                dv_arr: np.ndarray | None = None
                if k < len(meta_k) and meta_k[k].get("prepost_valid") and meta_k[k].get("state_dir_vec") is not None:
                    raw_dv = np.asarray(meta_k[k]["state_dir_vec"], dtype=np.float64)
                    if float(np.linalg.norm(raw_dv)) > 1e-8:
                        dv_arr = raw_dv
                        n_prepost_valid_clauses += 1
                        if has_cue:
                            n_cue_and_valid_clauses += 1
                prop_dvs.append(dv_arr)
                qc_arr: np.ndarray | None = None
                if k < len(meta_k) and meta_k[k].get("q_state_dir") is not None:
                    raw_qc = np.asarray(meta_k[k]["q_state_dir"], dtype=np.float64)
                    if float(np.linalg.norm(raw_qc)) > 1e-8:
                        qc_arr = raw_qc
                elif out_qsd is not None and k < out_qsd.shape[1]:
                    raw_qc = out_qsd[0, k].detach().cpu().numpy().astype(np.float64)
                    if float(np.linalg.norm(raw_qc)) > 1e-8:
                        qc_arr = raw_qc
                qcond_dvs.append(qc_arr)
            if "v_mod" in out or "v_state_seq" in out:
                v_mod_np = out["v_mod"][0].detach().cpu().numpy().astype(np.float64) if "v_mod" in out else None
                v_state_np: np.ndarray | None = None
                if state_npz_data is not None and f"v_state_seq__{qid}__{vid}" in state_npz_data.files:
                    v_state_np = np.asarray(state_npz_data[f"v_state_seq__{qid}__{vid}"], dtype=np.float64)
                elif "v_state_seq" in out:
                    v_state_np = out["v_state_seq"][0].detach().cpu().numpy().astype(np.float64)
                elif state_npz_data is not None and "meta__v_proj_weight" in state_npz_data.files and v_mod_np is not None:
                    w_v = np.asarray(state_npz_data["meta__v_proj_weight"], dtype=np.float64)
                    v_state_np = v_mod_np @ w_v.T
                elif hasattr(model, "prepost_delta") and hasattr(model.prepost_delta, "v_proj") and v_mod_np is not None:
                    w_v = model.prepost_delta.v_proj.weight.detach().float().cpu().numpy().astype(np.float64)
                    v_state_np = v_mod_np @ w_v.T
                state_ctx[qid] = {
                    "ts": np.asarray(ts, dtype=np.float64),
                    "v_mod": v_mod_np if v_mod_np is not None else v_state_np,
                    "v_state_seq": v_state_np,
                    "prop_dir_vecs": prop_dvs,
                    "qcond_dir_vecs": qcond_dvs,
                }

    print(
        f"Built {len(graphs)}/200 {model_type_name} Trident-{args.max_cands} Gv graphs | "
        f"oracle_reach_ev={oracle_ev_hits}/{total_ev} ({100.0*oracle_ev_hits/max(1,total_ev):.2f}%) | "
        f"state_cues={n_state_cue_clauses}/{n_clauses_tot}, prepost_valid={n_prepost_valid_clauses}, "
        f"cue&valid={n_cue_and_valid_clauses}",
        flush=True,
    )

    w = PillarWeights()
    results: dict[str, dict[str, Any]] = {}
    results["REF_trident_argmax_frozen"] = _score_official_with_diagnostics(records, trident_argmax_map, top1_vid)
    results["REF_hcore4b_base_axial"] = _score_official_with_diagnostics(records, base_axial_spans_map, top1_vid)

    def _run_suite(
        suffix: str,
        use_dustbin: bool,
        mode: str,
        use_rep_anti: bool = False,
        state_override: str | None = None,
    ) -> None:
        if state_override is not None:
            key = f"{mode}_{state_override}_{suffix}"
        else:
            key = f"{mode}_{suffix}" if not use_rep_anti else f"combined_rep_anti_{suffix}"
        eff_state_src = state_override if state_override is not None else args.state_dir_source
        use_vmod_state = (mode in ("object_state_transition", "combined")) and (eff_state_src != "none") and bool(state_ctx)
        pred_map: dict[str, list[tuple[float, float]]] = {}
        lats: list[float] = []
        n_fb = 0
        tot_active_clauses = 0
        tot_nonzero_cands = 0
        for rec in records:
            qid = str(rec["query_id"])
            if qid not in graphs:
                pred_map[qid] = list(ref_spans.get(qid, []))
                continue
            gv, edges = graphs[qid]
            t0 = perf_counter()
            if not use_vmod_state or qid not in state_ctx:
                out_d = decode_with_evidence_graph(
                    gv, edges, mode=mode, weights=w, use_dustbin=use_dustbin, use_rep_anti=use_rep_anti,
                    w_anti=0.25, w_rep=0.80,
                )
            else:
                base_unary = compute_unary_potentials(gv.base_afg)
                pots = compute_pillar_potentials(
                    gv, edges, w, mode=mode, use_rep_anti=use_rep_anti, w_anti=0.25, w_rep=0.80
                )
                sc = state_ctx[qid]
                if eff_state_src == "model_global_weight":
                    dv_list = [global_w_vec] * len(gv.candidates_per_event)
                    req_cue = True
                    v_state_mat = sc["v_mod"]
                elif eff_state_src == "query_conditioned":
                    dv_list = sc.get("qcond_dir_vecs") or [None] * len(gv.candidates_per_event)
                    req_cue = False
                    v_state_mat = sc["v_state_seq"] if sc.get("v_state_seq") is not None else sc["v_mod"]
                else:
                    dv_list = sc["prop_dir_vecs"]
                    req_cue = True
                    v_state_mat = sc["v_mod"]
                st_extras, n_act, n_nz = _compute_vmod_state_extra(
                    gv, sc["ts"], v_state_mat, dv_list, w_state=w.w_state, require_state_cue=req_cue
                )
                tot_active_clauses += n_act
                tot_nonzero_cands += n_nz
                unary = [
                    base_unary[k] + pots["unary_extra"][k] + st_extras[k]
                    for k in range(len(base_unary))
                ]
                pair_mats = pots["pairwise"]
                if not use_dustbin:
                    unary = [u[:-1] for u in unary]
                    pair_mats = {pk: pm[:-1, :-1] for pk, pm in pair_mats.items()}
                n_nodes = len(unary)
                if not pair_mats:
                    chosen_idx = [int(np.argmax(u)) for u in unary]
                elif all(j == i + 1 for i, j in pair_mats.keys()):
                    chosen_idx, _ = solve_afg_dp(unary, pair_mats, n_nodes)
                else:
                    chosen_idx, _, _ = solve_afg_trws(unary, pair_mats, n_nodes=n_nodes, max_iters=20)
                spans_out: list[tuple[float, float]] = []
                fb_q = 0
                for k, ci in enumerate(chosen_idx):
                    ck = gv.candidates_per_event[k]
                    if ci >= len(ck):
                        spans_out.append(ck[0])
                        fb_q += 1
                    else:
                        spans_out.append(ck[ci])
                out_d = {"chosen_spans": spans_out, "dustbin_fallbacks": fb_q}
            lats.append((perf_counter() - t0) * 1000.0)
            pred_map[qid] = out_d["chosen_spans"]
            n_fb += int(out_d["dustbin_fallbacks"])
        met = _score_official_with_diagnostics(records, pred_map, top1_vid)
        met["solver_mean_ms"] = round(float(np.mean(lats)), 4) if lats else 0.0
        met["solver_p95_ms"] = round(float(np.percentile(lats, 95)), 4) if lats else 0.0
        met["dustbin_fallbacks"] = n_fb
        if use_vmod_state:
            met["active_state_clauses"] = tot_active_clauses
            met["nonzero_state_cands"] = tot_nonzero_cands
        results[key] = met

    _run_suite("base", True, "non_graph")
    for use_db, suf in ((True, "dbON"), (False, "dbOFF")):
        for mode in ("temporal_only", "entity_consistency", "object_state_transition", "sparse_gv_evidence", "combined"):
            _run_suite(suf, use_db, mode, use_rep_anti=False)
        _run_suite(suf, use_db, "combined", use_rep_anti=True)
        if global_w_vec is not None and args.state_dir_source == "proposals_per_event":
            _run_suite(suf, use_db, "object_state_transition", state_override="model_global_weight")

    proxy_probes: dict[str, Any] | None = None
    if args.run_proxy_probes:
        proxy_probes = _run_proxy_counterfactual_probes(graphs, state_ctx, global_w_vec, seed=args.seed)

    base_fc = results["non_graph_base"]["_fc_hits"]
    base_st = results["non_graph_base"]["_strict_hits"]
    comparisons: dict[str, Any] = {}
    for key, met in results.items():
        if key in ("non_graph_base", "REF_trident_argmax_frozen", "REF_hcore4b_base_axial"):
            continue
        comparisons[key] = {
            "vs_non_graph_fc1": paired_cluster_bootstrap(base_fc, met["_fc_hits"], group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=args.seed),
            "vs_non_graph_fc1_mcnemar_p": round(exact_mcnemar_pvalue(base_fc, met["_fc_hits"]), 6),
            "vs_non_graph_strict": paired_cluster_bootstrap(base_st, met["_strict_hits"], group_ids, n_resamples=DEFAULT_N_RESAMPLES, seed=args.seed),
            "vs_non_graph_strict_mcnemar_p": round(exact_mcnemar_pvalue(base_st, met["_strict_hits"]), 6),
        }

    per_query_hits = {k: {"fc_hits": v.pop("_fc_hits"), "strict_hits": v.pop("_strict_hits")} for k, v in results.items()}
    elapsed = perf_counter() - t0_all
    receipt = build_experiment_receipt(
        experiment_id=f"H-CORE-6_on_{model_type_name}_FixedProposals",
        hypothesis_id="H-CORE-6",
        split=f"tune_200q_fixed_trident{args.max_cands}",
        n_queries=len(records),
        seed=args.seed,
        metrics={
            "modes": results,
            "oracle_reach_ev_pct": round(100.0 * oracle_ev_hits / max(1, total_ev), 2),
            "oracle_reach_ev_counts": [oracle_ev_hits, total_ev],
            "state_activation_summary": {
                "state_dir_source": args.state_dir_source,
                "total_clauses": n_clauses_tot,
                "state_cue_clauses": n_state_cue_clauses,
                "prepost_valid_clauses": n_prepost_valid_clauses,
                "state_cue_and_prepost_valid_clauses": n_cue_and_valid_clauses,
                "global_prepost_weight_norm": round(float(np.linalg.norm(global_w_vec)), 6) if global_w_vec is not None else 0.0,
            },
        },
        stats={"comparisons_vs_non_graph": comparisons},
        compute_telemetry={"device": "cpu", "elapsed_sec": round(elapsed, 2), "n_graphs": len(graphs)},
        extra={"per_query_hits": per_query_hits, "proxy_counterfactual_probes": proxy_probes},
    )
    out_file = args.out_dir / str(args.out_name)
    out_file.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== H-CORE-6 Fixed-Proposal Ablation on {model_type_name} Trident-{args.max_cands} (CPU, tol=1e-6s) ===")
    print(f"{'Mode':<42} {'FC@1':>6} {'Strict':>7} {'PE@0.5':>7} {'Dup':>4} {'AdjM':>5} {'IdC':>4} {'ConcSep':>8} {'FB':>4} {'ms':>6}")
    for key, met in results.items():
        print(
            f"{key:<42} {met['fc1_pct']:>5.2f}% {met['strict_fc1_pct']:>6.2f}% {met['pe05_pct']:>6.2f}% "
            f"{met['dup_span_pairs']:>4} {met['adj_merge_pairs']:>5} {met['id_conf']:>4} "
            f"{met['conc_sep']:>3}/{met['conc_total']:<4} {met.get('dustbin_fallbacks',0):>4} {met.get('solver_mean_ms',0):>6.2f}"
        )
    if proxy_probes is not None:
        print("\n=== [PROXY / COUNTERFACTUAL PROBES - NOT GT] ===")
        print(json.dumps(proxy_probes, indent=2))
    print(f"Saved: {out_file} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
