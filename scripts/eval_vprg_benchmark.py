"""Track 1 VPRG Benchmark Runner on Zero-Leakage Dev (N=4,885) or Public Splits.

Strict Ground-Truth Isolation:
- Retrieval and grounding functions NEVER receive ground-truth `timestamps` or gold `video_id`s.
- Queries are indexed by opaque keys `q_0000..` during inference and mapped back to `video_id`
  ONLY inside `vprg_evaluator.evaluate_vprg(...)`.
- Evaluates strictly under `strict_1p_t2v` (1 span/sentence/video, T2V direction, strict `IoU > t`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videntra.evaluation.vprg_evaluator import evaluate_vprg, paired_bootstrap_vprg  # noqa: E402
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder  # noqa: E402
from videntra.retrieval.alignment import (  # noqa: E402
    build_zeroshot_soft_dp_emissions,
    localize_soft_overlap_segment_dp,
)

DEFAULT_MANIFEST = REPO_ROOT / "work/external_benchmarks/vprg_dev/dev_4885_manifest.json"
DEFAULT_TUNE_FEAT_DIR = REPO_ROOT / "work/activitynet_videocomp_20261124/features/tune"
DEFAULT_OUT_DIR = REPO_ROOT / "work/external_benchmarks/vprg_dev/baselines"
DEFAULT_V4_RL_DIR = REPO_ROOT / "work/activitynet_videocomp_20261124/vpg_sota_v4/rl"
DEFAULT_V5_DIR = REPO_ROOT / "work/experiments/phase6_vpg_v5_20261214/vpg_v5_strict_focal"
DEFAULT_V5_PEL_1BB_DIR = REPO_ROOT / "work/external_benchmarks/vprg_dev/vpg_v5_pel_1bb"
BACKBONE_WEIGHTS: dict[str, float] = {"pe_bigg": 1.40, "pe_l": 1.10, "sig400": 0.75}
ALL_BACKBONES: tuple[str, ...] = ("pe_bigg", "pe_l", "sig400")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gallery_features_and_texts(
    manifest: Mapping[str, Any],
    tune_feat_dir: Path,
    backbones: Sequence[str] = ALL_BACKBONES,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Load 48f `.npz` gallery features & query sentence embeddings referenced by manifest."""
    needed_by_shard: dict[str, list[tuple[str, str]]] = {}
    for g in manifest["gallery_items"]:
        needed_by_shard.setdefault(str(g["npz_shard"]), []).append(
            (str(g["video_id"]), str(g["feature_item_id"]))
        )

    gallery_feats: dict[str, dict[str, Any]] = {}
    for shard_rel, items in sorted(needed_by_shard.items()):
        shard_path = REPO_ROOT / shard_rel
        wanted = {f_id: vid for vid, f_id in items}
        with np.load(shard_path, allow_pickle=False) as z:
            vids_arr = z["video_item_ids"]
            cnts = z["video_frame_counts"]
            durs = z["video_durations_sec"]
            ords = z["video_frame_ordinals"]
            ptss = z["video_frame_pts_sec"]
            bb_arrays = {b: z[f"{b}_frames"] for b in backbones}

            off = 0
            for i, raw_id in enumerate(vids_arr):
                c = int(cnts[i])
                f_id = str(raw_id)
                if f_id in wanted and c > 0:
                    vid = wanted[f_id]
                    entry: dict[str, Any] = {
                        "duration_sec": float(durs[i]),
                        "ordinals": ords[i, :c].astype(np.int32),
                        "pts_sec": ptss[i, :c].astype(np.float32),
                    }
                    for b in backbones:
                        arr = bb_arrays[b][off : off + c]
                        entry[b] = arr.astype(np.float16)
                    gallery_feats[vid] = entry
                off += c

    # Load text embeddings from tune text_vocab.json + tune_s000.npz (or whichever shard has text_ids)
    vocab_list = json.loads((tune_feat_dir / "text_vocab.json").read_text(encoding="utf-8"))
    id_to_text = {str(x["text_id"]): str(x["text"]).strip() for x in vocab_list}

    needed_texts = {str(s).strip() for q in manifest["queries"] for s in q["sentences"]}
    text_embs: dict[str, dict[str, np.ndarray]] = {b: {} for b in backbones}
    for npz_p in sorted(tune_feat_dir.glob("*.npz")):
        with np.load(npz_p, allow_pickle=False) as z:
            tids = z["text_ids"]
            if len(tids) == 0:
                continue
            t_vecs = {b: z[f"{b}_texts"] for b in backbones}
            for idx, tid in enumerate(tids):
                txt = id_to_text.get(str(tid))
                if txt in needed_texts:
                    for b in backbones:
                        v = np.asarray(t_vecs[b][idx], dtype=np.float32)
                        nrm = max(1e-6, float(np.linalg.norm(v)))
                        text_embs[b][txt] = (v / nrm).astype(np.float32)
        if all(t in text_embs[backbones[0]] for t in needed_texts):
            break

    missing = [t for t in needed_texts if t not in text_embs[backbones[0]]]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} sentence embeddings in {tune_feat_dir}: {missing[:3]}")
    return gallery_feats, text_embs


def compute_paragraph_similarity_matrix(
    blinded_queries: Sequence[Mapping[str, Any]],
    gallery_ids: Sequence[str],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    backbones: Sequence[str],
    *,
    retrieval_mode: str = "mean_max",
    dense_topk: int = 6,
    sent_chunk: int = 512,
) -> np.ndarray:
    """Compute `(N_queries, N_gallery)` T2V paragraph similarity matrix without touching GT.

    Chunks sentence GEMM and `np.partition` along `sent_chunk` (default 512) so large
    corpora (e.g., 17,031 sentences x 4,885 videos) stay under ~1 GiB transient RAM.
    """
    n_q = len(blinded_queries)
    n_g = len(gallery_ids)

    # Flatten unique sentences across queries for chunked GEMM scoring per backbone
    all_sents: list[str] = []
    sent_to_idx: dict[str, int] = {}
    q_sent_idxs: list[list[int]] = []
    for q in blinded_queries:
        idxs = []
        for s in q["sentences"]:
            st = str(s).strip()
            if st not in sent_to_idx:
                sent_to_idx[st] = len(all_sents)
                all_sents.append(st)
            idxs.append(sent_to_idx[st])
        q_sent_idxs.append(idxs)

    # Pre-pack gallery frame matrix (N_g, M, D) per backbone (all 48f)
    m_frames = len(gallery_feats[gallery_ids[0]]["pts_sec"])
    assert all(len(gallery_feats[vid]["pts_sec"]) == m_frames for vid in gallery_ids)

    scores_accum = np.zeros((n_q, n_g), dtype=np.float64)
    w_sum = 0.0
    n_sents = len(all_sents)
    eff_chunk = max(1, int(sent_chunk))
    k_top = min(dense_topk, m_frames)

    for b in backbones:
        # Frame matrix (N_g * M, D) normalized
        f_mat = np.stack(
            [gallery_feats[vid][b].astype(np.float32) for vid in gallery_ids], axis=0
        )  # (N_g, M, D)
        f_mat /= np.maximum(1e-6, np.linalg.norm(f_mat, axis=-1, keepdims=True))
        f_flat = f_mat.reshape(n_g * m_frames, -1)
        t_mat = np.stack([text_embs[b][s] for s in all_sents], axis=0).astype(np.float32, copy=False)  # (S, D)

        sim_max_gs = np.empty((n_g, n_sents), dtype=np.float32)
        sim_topk_gs = np.empty((n_g, n_sents), dtype=np.float32) if retrieval_mode == "calibrated" else None

        for s_st in range(0, n_sents, eff_chunk):
            s_en = min(n_sents, s_st + eff_chunk)
            sim_sub = (f_flat @ t_mat[s_st:s_en].T).reshape(n_g, m_frames, s_en - s_st)
            sim_max_gs[:, s_st:s_en] = sim_sub.max(axis=1)
            if sim_topk_gs is not None:
                part = np.partition(sim_sub, m_frames - k_top, axis=1)[:, m_frames - k_top :, :]
                sim_topk_gs[:, s_st:s_en] = part.mean(axis=1)

        q_scores_b = np.zeros((n_q, n_g), dtype=np.float64)
        for qi, s_idxs in enumerate(q_sent_idxs):
            s_max = sim_max_gs[:, s_idxs].mean(axis=1)  # (N_g,)
            if sim_topk_gs is not None:
                s_top = sim_topk_gs[:, s_idxs].mean(axis=1)
                z_max = (s_max - float(np.mean(s_max))) / max(1e-6, float(np.std(s_max)))
                z_top = (s_top - float(np.mean(s_top))) / max(1e-6, float(np.std(s_top)))
                q_scores_b[qi] = 0.55 * z_max + 0.45 * z_top
            else:
                if len(backbones) > 1:
                    q_scores_b[qi] = (s_max - float(np.mean(s_max))) / max(1e-6, float(np.std(s_max)))
                else:
                    q_scores_b[qi] = s_max

        w_b = BACKBONE_WEIGHTS[b] if retrieval_mode == "calibrated" else 1.0
        scores_accum += w_b * q_scores_b
        w_sum += w_b

    return scores_accum / max(1e-6, w_sum)


def _compute_vr_metrics(sim_matrix: np.ndarray, q_vids: Sequence[str], g_vids: Sequence[str]) -> dict[str, float]:
    ranks = []
    for qi, qid in enumerate(q_vids):
        order = sorted(range(len(g_vids)), key=lambda gi: (-float(sim_matrix[qi, gi]), str(g_vids[gi])))
        r_found = next((idx for idx, gi in enumerate(order, 1) if str(g_vids[gi]) == str(qid)), None)
        ranks.append(r_found)
    n_q = max(1, len(ranks))
    return {
        f"VR_R@{k}": round(100.0 * sum(1 for r in ranks if r is not None and r <= k) / n_q, 4)
        for k in (1, 5, 10, 100)
    }


def apply_dual_softmax_and_qbnorm(
    sim_matrix: np.ndarray,
    *,
    tau_col: float = 0.12,
    alpha_ds: float = 0.50,
    qb_k: int = 1,
) -> np.ndarray:
    """Apply zero-leakage Dual-Softmax / QB-Norm column calibration across corpus queries."""
    s = np.asarray(sim_matrix, dtype=np.float64)
    # Row z-normalize per query first so scales match across queries
    s_mu = np.mean(s, axis=1, keepdims=True)
    s_sd = np.maximum(1e-6, np.std(s, axis=1, keepdims=True))
    s_z = (s - s_mu) / s_sd

    # Column-wise softmax across queries (hubness suppression / QB-Norm)
    scaled = s_z / max(1e-4, float(tau_col))
    scaled = scaled - np.max(scaled, axis=0, keepdims=True)
    exp_col = np.exp(scaled)
    p_col = exp_col / np.maximum(1e-12, np.sum(exp_col, axis=0, keepdims=True))
    log_p_col = np.log(np.maximum(1e-12, p_col))
    # Z-normalize log_p_col per query row and blend
    lp_mu = np.mean(log_p_col, axis=1, keepdims=True)
    lp_sd = np.maximum(1e-6, np.std(log_p_col, axis=1, keepdims=True))
    lp_z = (log_p_col - lp_mu) / lp_sd
    return s_z + float(alpha_ds) * lp_z


def _build_multiscale_contrastive_emissions(
    vis_curves: np.ndarray,
    *,
    alpha_out: float = 0.65,
    cross_clause_beta: float = 0.50,
    contrast_weight: float = 0.35,
) -> np.ndarray:
    """Training-free Multi-Scale Background-Subtracted Span Emissions `(K, M, M)`."""
    mat = np.asarray(vis_curves, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    k_ev, m_v = mat.shape
    z = (mat - np.mean(mat, axis=1, keepdims=True)) / np.maximum(1e-6, np.std(mat, axis=1, keepdims=True))
    if k_ev > 1:
        other_mean = (np.sum(z, axis=0, keepdims=True) - z) / float(k_ev - 1)
        c = z - float(cross_clause_beta) * other_mean
    else:
        c = z.copy()
    # Re-center each clause curve around 0 so contiguous positive segments expand naturally
    c = c - np.mean(c, axis=1, keepdims=True)

    ta, tb = np.triu_indices(m_v)
    cnt = (tb - ta + 1).astype(np.float64)
    out_cnt = np.maximum(1.0, float(m_v) - cnt)
    emit = np.full((k_ev, m_v, m_v), -np.inf, dtype=np.float64)
    for k in range(k_ev):
        pref = np.concatenate([[0.0], np.cumsum(c[k])])
        s_in = pref[tb + 1] - pref[ta]
        mean_in = s_in / cnt
        mean_out = np.where(cnt < m_v, (pref[-1] - s_in) / out_cnt, 0.0)
        emit[k, ta, tb] = (s_in / float(m_v)) + float(contrast_weight) * (mean_in - float(alpha_out) * mean_out)
    return emit


def _ground_zeroshot_multiscale_dp(
    blinded_queries: Sequence[Mapping[str, Any]],
    topk_gallery_by_q: Sequence[Sequence[str]],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    backbones: Sequence[str],
) -> tuple[list[dict[str, list[tuple[float, float]]]], dict[str, int]]:
    """H2: Zero-Shot Multi-Scale Background-Subtracted Contrastive Span-DP."""
    preds_by_q: list[dict[str, list[tuple[float, float]]]] = []
    valid_counts = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}

    for qi, q in enumerate(blinded_queries):
        sents = [str(s).strip() for s in q["sentences"]]
        k_ev = len(sents)
        q_map: dict[str, list[tuple[float, float]]] = {}
        c_vecs = {b: np.stack([text_embs[b][s] for s in sents], axis=0) for b in backbones}

        for r_idx, vid in enumerate(topk_gallery_by_q[qi]):
            fd = gallery_feats[vid]
            ts = fd["pts_sec"].astype(np.float64)
            dur = max(float(fd["duration_sec"]), float(ts[-1]) if len(ts) else 1.0)
            sim_acc = None
            for b in backbones:
                fe = fd[b].astype(np.float32)
                fe_n = fe / np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
                s_mat = c_vecs[b] @ fe_n.T
                sim_acc = s_mat if sim_acc is None else (sim_acc + s_mat)
            vis_curves = sim_acc / float(len(backbones))
            emit = _build_multiscale_contrastive_emissions(vis_curves)
            res = localize_soft_overlap_segment_dp(
                ts,
                emit,
                clause_texts=sents,
                frame_ordinals=fd["ordinals"].tolist(),
                v_dur_sec=dur,
                w_gap=0.30,
                w_ov=0.50,
                w_edge=0.10,
                max_ov_ratio=0.35,
                use_pts_space=True,
                phi_curves=vis_curves,
                compute_reverse=False,
            )
            if res is not None and len(res.spans) == k_ev:
                spans = [(float(sp.start_sec), float(sp.end_sec)) for sp in res.spans]
            else:
                spans = [(dur * k / k_ev, dur * (k + 1) / k_ev) for k in range(k_ev)]

            q_map[vid] = spans
            for st_s, en_s in spans:
                is_ok = int(0.0 <= st_s < en_s <= dur + 1e-2 and np.isfinite(st_s) and np.isfinite(en_s))
                valid_counts["K100_total"] += 1
                valid_counts["K100_valid"] += is_ok
                if r_idx < 10:
                    valid_counts["K10_total"] += 1
                    valid_counts["K10_valid"] += is_ok
        preds_by_q.append(q_map)
    return preds_by_q, valid_counts


def _ground_zeroshot_soft_dp(
    blinded_queries: Sequence[Mapping[str, Any]],
    topk_gallery_by_q: Sequence[Sequence[str]],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    backbones: Sequence[str],
) -> tuple[list[dict[str, list[tuple[float, float]]]], dict[str, int]]:
    """Training-free Zero-Shot grounding on top-K retrieved videos using Semi-Markov Soft-DP."""
    preds_by_q: list[dict[str, list[tuple[float, float]]]] = []
    valid_counts = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}

    for qi, q in enumerate(blinded_queries):
        sents = [str(s).strip() for s in q["sentences"]]
        k_ev = len(sents)
        q_map: dict[str, list[tuple[float, float]]] = {}
        c_vecs = {b: np.stack([text_embs[b][s] for s in sents], axis=0) for b in backbones}

        for r_idx, vid in enumerate(topk_gallery_by_q[qi]):
            fd = gallery_feats[vid]
            ts = fd["pts_sec"].astype(np.float64)
            dur = max(float(fd["duration_sec"]), float(ts[-1]) if len(ts) else 1.0)
            sim_acc = None
            emb_list = []
            for b in backbones:
                fe = fd[b].astype(np.float32)
                fe_n = fe / np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
                s_mat = c_vecs[b] @ fe_n.T  # (K, M)
                sim_acc = s_mat if sim_acc is None else (sim_acc + s_mat)
                emb_list.append(fe_n)
            vis_curves = sim_acc / float(len(backbones))
            emit = build_zeroshot_soft_dp_emissions(
                ts,
                vis_curves,
                frame_embeddings=emb_list,
            )
            res = localize_soft_overlap_segment_dp(
                ts,
                emit,
                clause_texts=sents,
                frame_ordinals=fd["ordinals"].tolist(),
                v_dur_sec=dur,
                use_pts_space=True,
                phi_curves=vis_curves,
                compute_reverse=False,
            )
            if res is not None and len(res.spans) == k_ev:
                spans = [(float(sp.start_sec), float(sp.end_sec)) for sp in res.spans]
            else:
                spans = [(dur * k / k_ev, dur * (k + 1) / k_ev) for k in range(k_ev)]

            q_map[vid] = spans
            for st_s, en_s in spans:
                is_ok = int(0.0 <= st_s < en_s <= dur + 1e-2 and np.isfinite(st_s) and np.isfinite(en_s))
                valid_counts["K100_total"] += 1
                valid_counts["K100_valid"] += is_ok
                if r_idx < 10:
                    valid_counts["K10_total"] += 1
                    valid_counts["K10_valid"] += is_ok
        preds_by_q.append(q_map)
    return preds_by_q, valid_counts


def tighten_boundaries_h3_t1(
    spans: Sequence[tuple[float, float]],
    p_start_global: np.ndarray | None,
    p_end_global: np.ndarray | None,
    pts_sec: np.ndarray | Sequence[float],
    duration_sec: float,
    *,
    window_radius: int = 2,
    temp: float = 0.5,
    local_alpha: float = 0.65,
    min_span_sec: float = 0.5,
) -> list[tuple[float, float]]:
    """H3-T1 Anti-Over-Expansion Boundary Tightening around argmax +- W bins in PTS space."""
    raw_list = [(float(s), float(e)) for s, e in spans]
    alpha = float(local_alpha)
    if alpha <= 0.0 or p_start_global is None or p_end_global is None:
        return raw_list
    pts = np.asarray(pts_sec, dtype=np.float64)
    ps = np.asarray(p_start_global, dtype=np.float64)
    pe = np.asarray(p_end_global, dtype=np.float64)
    m_len = int(pts.shape[0])
    if m_len == 0 or ps.ndim != 2 or pe.ndim != 2 or ps.shape[-1] != m_len or pe.shape[-1] != m_len:
        return raw_list

    w_rad = max(1, int(window_radius))
    inv_temp = 1.0 / max(1e-3, float(temp))
    dur = max(float(min_span_sec) + 1e-3, float(duration_sec))
    tight_spans: list[tuple[float, float]] = []
    prev_s = 0.0
    for k_i, (raw_s, raw_e) in enumerate(raw_list):
        if k_i >= ps.shape[0] or k_i >= pe.shape[0]:
            tight_spans.append((raw_s, raw_e))
            continue
        p_s = np.power(np.maximum(1e-8, ps[k_i]), inv_temp)
        p_e = np.power(np.maximum(1e-8, pe[k_i]), inv_temp)
        pk_s = int(np.argmax(p_s))
        pk_e = int(np.argmax(p_e))
        if pk_e < pk_s:
            pk_e = pk_s
        lo_s, hi_s = max(0, pk_s - w_rad), min(m_len, pk_s + w_rad + 1)
        lo_e, hi_e = max(pk_s, pk_e - w_rad), min(m_len, pk_e + w_rad + 1)
        loc_s = float(np.sum(p_s[lo_s:hi_s] * pts[lo_s:hi_s]) / max(1e-12, float(np.sum(p_s[lo_s:hi_s]))))
        loc_e = float(np.sum(p_e[lo_e:hi_e] * pts[lo_e:hi_e]) / max(1e-12, float(np.sum(p_e[lo_e:hi_e]))))
        ns = (1.0 - alpha) * raw_s + alpha * loc_s
        ne = (1.0 - alpha) * raw_e + alpha * loc_e
        ns = max(prev_s, min(dur - float(min_span_sec), ns))
        ne = max(ns + float(min_span_sec), min(dur, ne))
        tight_spans.append((ns, ne))
        prev_s = ns
    return tight_spans


def _ground_vpg_model(
    model_dir: Path,
    blinded_queries: Sequence[Mapping[str, Any]],
    topk_gallery_by_q: Sequence[Sequence[str]],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    backbones: Sequence[str],
    *,
    device: str,
    batch_videos: int = 50,
    rerank_match_weight: float = 0.0,
    peak_window_radius: int = 0,
    h3_local_alpha: float = 0.0,
    h3_temp: float = 0.5,
) -> tuple[
    list[dict[str, list[tuple[float, float]]]],
    list[list[tuple[str, float]]],
    dict[str, int],
]:
    """Run JointVPGTransformerGrounder over Top-100 candidate videos per query."""
    grounder = JointVPGTransformerGrounder.from_dir(model_dir, device=device)
    if peak_window_radius > 0:
        for mdl in grounder.models:
            mdl.peak_window_radius = int(peak_window_radius)
    preds_by_q: list[dict[str, list[tuple[float, float]]]] = []
    match_scores_by_q: list[list[tuple[str, float]]] = []
    valid_counts = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}

    for qi, q in enumerate(blinded_queries):
        sents = [str(s).strip() for s in q["sentences"]]
        k_ev = len(sents)
        c_embs = {b: np.stack([text_embs[b][s] for s in sents], axis=0) for b in backbones}
        cids = [f"e{i}" for i in range(k_ev)]
        rels = ["start"] + ["before"] * max(0, k_ev - 1)
        cands = list(topk_gallery_by_q[qi])

        q_map: dict[str, list[tuple[float, float]]] = {}
        q_scores: list[tuple[str, float]] = []

        for st in range(0, len(cands), batch_videos):
            sub_vids = cands[st : st + batch_videos]
            items = [
                {
                    "timestamps_sec": gallery_feats[vid]["pts_sec"],
                    "duration_sec": gallery_feats[vid]["duration_sec"],
                    "frame_embeddings_by_backbone": {b: gallery_feats[vid][b] for b in backbones},
                    "frame_ordinals": gallery_feats[vid]["ordinals"].tolist(),
                }
                for vid in sub_vids
            ]
            batch_out = grounder.localize_batch_with_signals(
                items,
                c_embs,
                clause_ids=cids,
                clause_texts=sents,
                relations_to_prev=rels,
            )
            for local_i, (vid, (res, vid_match, _)) in enumerate(zip(sub_vids, batch_out)):
                r_idx = st + local_i
                dur = float(gallery_feats[vid]["duration_sec"])
                spans = [(float(sp.start_sec), float(sp.end_sec)) for sp in res.spans]
                if h3_local_alpha > 0.0 and local_i < len(grounder.last_batch_event_signals):
                    sigs = grounder.last_batch_event_signals[local_i]
                    spans = tighten_boundaries_h3_t1(
                        spans,
                        sigs.get("p_start_global"),
                        sigs.get("p_end_global"),
                        gallery_feats[vid]["pts_sec"],
                        dur,
                        window_radius=peak_window_radius if peak_window_radius > 0 else 2,
                        temp=h3_temp,
                        local_alpha=h3_local_alpha,
                    )
                q_map[vid] = spans
                q_scores.append((vid, float(vid_match)))
                for st_s, en_s in spans:
                    is_ok = int(0.0 <= st_s < en_s <= dur + 1e-2 and np.isfinite(st_s) and np.isfinite(en_s))
                    valid_counts["K100_total"] += 1
                    valid_counts["K100_valid"] += is_ok
                    if r_idx < 10:
                        valid_counts["K10_total"] += 1
                        valid_counts["K10_valid"] += is_ok

        preds_by_q.append(q_map)
        match_scores_by_q.append(q_scores)
        if (qi + 1) % 100 == 0 or (qi + 1) == len(blinded_queries):
            print(f"  [VPG {model_dir.name}] localized {qi + 1}/{len(blinded_queries)} queries", flush=True)

    del grounder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds_by_q, match_scores_by_q, valid_counts


def resolve_mode_spec(mode_name: str) -> dict[str, Any]:
    """Return canonical mode configuration (single source of truth for feature loading & inference)."""
    spec: dict[str, Any] = {
        "backbones": ALL_BACKBONES,
        "ret_mode": "calibrated",
        "grounder_dir": None,
        "use_dual_softmax": False,
        "zs_kind": "soft_dp",
        "rerank_weight": 0.0,
        "peak_window_radius": 0,
        "h3_local_alpha": 0.0,
        "h3_asym_trim": None,
    }
    if mode_name == "zeroshot_sig400":
        spec.update(backbones=("sig400",), ret_mode="mean_max")
    elif mode_name == "zeroshot_pel":
        spec.update(backbones=("pe_l",), ret_mode="mean_max")
    elif mode_name == "zeroshot_2bb":
        spec.update(backbones=("pe_l", "sig400"), ret_mode="mean_max")
    elif mode_name == "zeroshot_3bb":
        spec.update(backbones=("pe_bigg", "pe_l", "sig400"), ret_mode="calibrated")
    elif mode_name == "zeroshot_pel_h2":
        spec.update(backbones=("pe_l",), ret_mode="mean_max", zs_kind="multiscale_dp")
    elif mode_name == "zeroshot_2bb_h2":
        spec.update(backbones=("pe_l", "sig400"), ret_mode="calibrated", zs_kind="multiscale_dp")
    elif mode_name == "zeroshot_3bb_h2":
        spec.update(backbones=("pe_bigg", "pe_l", "sig400"), ret_mode="calibrated", zs_kind="multiscale_dp")
    elif mode_name == "zeroshot_3bb_h1_h2":
        spec.update(
            backbones=("pe_bigg", "pe_l", "sig400"),
            ret_mode="calibrated",
            use_dual_softmax=True,
            zs_kind="multiscale_dp",
        )
    elif mode_name == "vpg_v4_rl_1bb_pel":
        spec.update(backbones=("pe_l",), grounder_dir=DEFAULT_V4_RL_DIR)
    elif mode_name == "vpg_v4_rl_2bb":
        spec.update(backbones=("pe_l", "sig400"), grounder_dir=DEFAULT_V4_RL_DIR)
    elif mode_name == "vpg_v4_rl_3bb":
        spec.update(backbones=("pe_bigg", "pe_l", "sig400"), grounder_dir=DEFAULT_V4_RL_DIR)
    elif mode_name == "vpg_v5_1bb_pel":
        spec.update(backbones=("pe_l",), grounder_dir=DEFAULT_V5_DIR)
    elif mode_name == "vpg_v5_2bb":
        spec.update(backbones=("pe_l", "sig400"), grounder_dir=DEFAULT_V5_DIR)
    elif mode_name == "vpg_v5_3bb":
        spec.update(backbones=("pe_bigg", "pe_l", "sig400"), grounder_dir=DEFAULT_V5_DIR)
    elif mode_name == "vpg_v5_2bb_h1":
        spec.update(backbones=("pe_l", "sig400"), grounder_dir=DEFAULT_V5_DIR, use_dual_softmax=True, rerank_weight=0.35)
    elif mode_name == "vpg_v5_3bb_h1":
        spec.update(
            backbones=("pe_bigg", "pe_l", "sig400"),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
        )
    elif mode_name == "vpg_v5_1bb_pel_h1":
        spec.update(backbones=("pe_l",), grounder_dir=DEFAULT_V5_DIR, use_dual_softmax=True, rerank_weight=0.35)
    elif mode_name == "vpg_v5_pel_1bb_ft":
        spec.update(backbones=("pe_l",), grounder_dir=DEFAULT_V5_PEL_1BB_DIR)
    elif mode_name == "vpg_v5_pel_1bb_ft_h1":
        spec.update(
            backbones=("pe_l",),
            grounder_dir=DEFAULT_V5_PEL_1BB_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
        )
    elif mode_name == "vpg_v4_rl_1bb_pel_h1":
        spec.update(backbones=("pe_l",), grounder_dir=DEFAULT_V4_RL_DIR, use_dual_softmax=True, rerank_weight=0.35)
    elif mode_name == "vpg_v5_2bb_h1_h3_trim":
        spec.update(
            backbones=("pe_l", "sig400"),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            h3_asym_trim=(0.04, 0.09),
        )
    elif mode_name == "vpg_v5_3bb_h1_h3_trim":
        spec.update(
            backbones=("pe_bigg", "pe_l", "sig400"),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            h3_asym_trim=(0.04, 0.09),
        )
    elif mode_name == "vpg_v5_2bb_h1_h3":
        spec.update(
            backbones=("pe_l", "sig400"),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            peak_window_radius=3,
            h3_local_alpha=0.50,
        )
    elif mode_name == "vpg_v5_2bb_h1_h3_w2":
        spec.update(
            backbones=("pe_l", "sig400"),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            peak_window_radius=2,
            h3_local_alpha=0.65,
        )
    elif mode_name == "vpg_v5_3bb_h1_h3":
        spec.update(
            backbones=("pe_bigg", "pe_l", "sig400"),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            peak_window_radius=3,
            h3_local_alpha=0.50,
        )
    elif mode_name == "vpg_v5_1bb_pel_h1_h3":
        spec.update(
            backbones=("pe_l",),
            grounder_dir=DEFAULT_V5_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            peak_window_radius=3,
            h3_local_alpha=0.50,
        )
    elif mode_name == "vpg_v4_rl_1bb_pel_h1_h3":
        spec.update(
            backbones=("pe_l",),
            grounder_dir=DEFAULT_V4_RL_DIR,
            use_dual_softmax=True,
            rerank_weight=0.35,
            peak_window_radius=3,
            h3_local_alpha=0.50,
        )
    else:
        raise ValueError(f"Unknown mode: {mode_name}")
    return spec


def _apply_match_score_rerank(
    ranked_by_key: Mapping[str, Sequence[tuple[str, float]]],
    key_order: Sequence[str],
    match_scores_by_q: Sequence[Sequence[tuple[str, float]]],
    *,
    top_k: int,
    rerank_weight: float,
) -> dict[str, list[tuple[str, float]]]:
    """Apply standardized z-score VPG match-score reranking on Top-K while preserving tail order."""
    reranked: dict[str, list[tuple[str, float]]] = {}
    for qi, q_key in enumerate(key_order):
        base_list = list(ranked_by_key[q_key])
        top_vids = [v for v, _ in base_list[:top_k]]
        s1_top = np.array([sc for _, sc in base_list[:top_k]], dtype=np.float64)
        s1_z = (s1_top - np.mean(s1_top)) / max(1e-6, float(np.std(s1_top)))
        m_map = dict(match_scores_by_q[qi])
        m_top = np.array([m_map[v] for v in top_vids], dtype=np.float64)
        m_z = (m_top - np.mean(m_top)) / max(1e-6, float(np.std(m_top)))
        comb_top = s1_z + float(rerank_weight) * m_z
        top_items = sorted(
            [(top_vids[j], float(comb_top[j])) for j in range(len(top_vids))],
            key=lambda x: (-x[1], x[0]),
        )
        min_comb = min(float(comb_top.min()), -10.0) - 10.0
        tail = [(v, min_comb - 1e-3 * idx) for idx, (v, _) in enumerate(base_list[top_k:], 1)]
        reranked[q_key] = top_items + tail
    return reranked


def run_single_config(
    mode_name: str,
    manifest: Mapping[str, Any],
    gallery_feats: Mapping[str, dict[str, Any]],
    text_embs: Mapping[str, dict[str, np.ndarray]],
    out_dir: Path,
    *,
    device: str,
    top_k: int = 100,
    h3_t1: bool = False,
    h3_window_radius: int | None = None,
    h3_temp: float | None = None,
    h3_local_alpha_override: float | None = None,
) -> dict[str, Any]:
    run_dir = out_dir / mode_name
    run_dir.mkdir(parents=True, exist_ok=True)

    queries_raw = manifest["queries"]
    gallery_ids = [str(g["video_id"]) for g in manifest["gallery_items"]]

    # Strictly blinded query payload (NO gold video_id or timestamps passed to inference!)
    blinded_queries = [
        {"opaque_qid": f"q_{i:04d}", "sentences": list(q["sentences"])}
        for i, q in enumerate(queries_raw)
    ]
    opaque_qids = [str(bq["opaque_qid"]) for bq in blinded_queries]

    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = perf_counter()

    spec = resolve_mode_spec(mode_name)
    backbones: tuple[str, ...] = tuple(spec["backbones"])
    ret_mode: str = str(spec["ret_mode"])
    grounder_dir: Path | None = spec["grounder_dir"]
    use_dual_softmax: bool = bool(spec["use_dual_softmax"])
    zs_kind: str = str(spec["zs_kind"])
    rerank_weight: float = float(spec["rerank_weight"])
    peak_window_radius: int = int(spec["peak_window_radius"])
    h3_local_alpha: float = float(spec["h3_local_alpha"])
    eff_h3_temp: float = float(h3_temp) if h3_temp is not None else 0.5
    h3_asym_trim: tuple[float, float] | None = spec["h3_asym_trim"]
    if h3_t1:
        peak_window_radius = int(h3_window_radius) if h3_window_radius is not None else (peak_window_radius or 2)
        h3_local_alpha = float(h3_local_alpha_override) if h3_local_alpha_override is not None else (h3_local_alpha or 0.65)
    else:
        if h3_window_radius is not None:
            peak_window_radius = int(h3_window_radius)
        if h3_local_alpha_override is not None:
            h3_local_alpha = float(h3_local_alpha_override)
    h3_t1_cfg = {
        "enabled": bool(h3_t1 or h3_local_alpha > 0.0),
        "window_radius": int(peak_window_radius),
        "temp": float(eff_h3_temp),
        "local_alpha": float(h3_local_alpha),
    }

    sim_matrix = compute_paragraph_similarity_matrix(
        blinded_queries,
        gallery_ids,
        gallery_feats,
        text_embs,
        backbones,
        retrieval_mode=ret_mode,
    )
    if use_dual_softmax:
        sim_matrix = apply_dual_softmax_and_qbnorm(sim_matrix)

    topk_gallery_by_q: list[list[str]] = []
    ranked_by_opaque_qid: dict[str, list[tuple[str, float]]] = {}
    for qi, opaque_qid in enumerate(opaque_qids):
        order = sorted(range(len(gallery_ids)), key=lambda gi: (-float(sim_matrix[qi, gi]), gallery_ids[gi]))
        ranked_by_opaque_qid[opaque_qid] = [(gallery_ids[gi], float(sim_matrix[qi, gi])) for gi in order]
        topk_gallery_by_q.append([gallery_ids[gi] for gi in order[:top_k]])

    if grounder_dir is None:
        if zs_kind == "multiscale_dp":
            preds_by_q, valid_counts = _ground_zeroshot_multiscale_dp(
                blinded_queries, topk_gallery_by_q, gallery_feats, text_embs, backbones
            )
        else:
            preds_by_q, valid_counts = _ground_zeroshot_soft_dp(
                blinded_queries, topk_gallery_by_q, gallery_feats, text_embs, backbones
            )
        match_scores_by_q = None
    else:
        preds_by_q, match_scores_by_q, valid_counts = _ground_vpg_model(
            grounder_dir,
            blinded_queries,
            topk_gallery_by_q,
            gallery_feats,
            text_embs,
            backbones,
            device=device,
            peak_window_radius=peak_window_radius,
            h3_local_alpha=h3_local_alpha,
            h3_temp=eff_h3_temp,
        )
        if h3_asym_trim is not None:
            f_st, f_ed = h3_asym_trim
            valid_counts = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
            for qi, q_map in enumerate(preds_by_q):
                for r_idx, vid in enumerate(topk_gallery_by_q[qi]):
                    dur_v = float(gallery_feats[vid]["duration_sec"])
                    trimmed: list[tuple[float, float]] = []
                    prev_s = 0.0
                    for s0, e0 in q_map[vid]:
                        w = max(0.0, e0 - s0)
                        ns = min(dur_v - 0.5, max(prev_s, s0 + f_st * w))
                        ne = max(ns + 0.5, min(dur_v, e0 - f_ed * w))
                        trimmed.append((ns, ne))
                        prev_s = ns
                        is_ok = int(0.0 <= ns < ne <= dur_v + 1e-2)
                        valid_counts["K100_total"] += 1
                        valid_counts["K100_valid"] += is_ok
                        if r_idx < 10:
                            valid_counts["K10_total"] += 1
                            valid_counts["K10_valid"] += is_ok
                    q_map[vid] = trimmed

    if rerank_weight > 0.0 and match_scores_by_q is not None:
        ranked_by_opaque_qid = _apply_match_score_rerank(
            ranked_by_opaque_qid,
            opaque_qids,
            match_scores_by_q,
            top_k=top_k,
            rerank_weight=rerank_weight,
        )
        for qi, opaque_qid in enumerate(opaque_qids):
            vid_to_score = dict(ranked_by_opaque_qid[opaque_qid])
            for gi, gv in enumerate(gallery_ids):
                sim_matrix[qi, gi] = vid_to_score[gv]

    # Compute optional extra VPG match-score reranking BEFORE evaluator, keyed by opaque_qid
    extra_reranked_by_opaque_qid: dict[str, list[tuple[str, float]]] | None = None
    if match_scores_by_q is not None:
        extra_reranked_by_opaque_qid = _apply_match_score_rerank(
            ranked_by_opaque_qid,
            opaque_qids,
            match_scores_by_q,
            top_k=top_k,
            rerank_weight=0.35,
        )

    if is_cuda:
        torch.cuda.synchronize()
    elapsed_sec = perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (2**20), 2) if is_cuda else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0

    # Save full top-K spans and rankings keyed by anonymized `opaque_qid` BEFORE touching GT/evaluator!
    top100_ranked_primary_by_qid: dict[str, list[tuple[str, float]]] = {}
    top100_proposals_by_qid: dict[str, dict[str, list[list[float]]]] = {}
    for qi, opaque_qid in enumerate(opaque_qids):
        top_items = ranked_by_opaque_qid[opaque_qid][:top_k]
        top100_ranked_primary_by_qid[opaque_qid] = top_items
        top100_proposals_by_qid[opaque_qid] = {
            vid: [[round(float(s), 4), round(float(e), 4)] for s, e in preds_by_q[qi].get(vid, ())]
            for vid, _ in top_items
        }

    variants_preds: dict[str, Any] = {
        "h1_primary": {
            "dual_softmax": use_dual_softmax,
            "rerank_weight": float(rerank_weight),
            "top100_ranked_videos_by_qid": top100_ranked_primary_by_qid,
        }
    }
    if extra_reranked_by_opaque_qid is not None:
        variants_preds["h1_extra_rerank"] = {
            "extra_rerank_weight": 0.35,
            "total_match_rerank_passes": 2 if rerank_weight > 0.0 else 1,
            "top100_ranked_videos_by_qid": {
                opaque_qid: extra_reranked_by_opaque_qid[opaque_qid][:top_k]
                for opaque_qid in opaque_qids
            },
        }

    preds_payload = {
        "mode": mode_name,
        "backbones": list(backbones),
        "top_k_grounded": top_k,
        "query_key_scheme": "opaque_qid_zero_gt_leakage",
        "top100_proposals_by_qid": top100_proposals_by_qid,
        "variants": variants_preds,
    }
    preds_path = run_dir / "preds.json"
    preds_path.write_text(json.dumps(preds_payload) + "\n", encoding="utf-8")

    # Map back from anonymized `opaque_qid` to gold `video_id` ONLY inside evaluator phase
    gt_records = [
        {"video_id": str(q["video_id"]), "sentences": list(q["sentences"]), "timestamps": q["timestamps"]}
        for q in queries_raw
    ]
    q_true_vids = [str(q["video_id"]) for q in queries_raw]
    proposals_by_query: dict[str, list[tuple[float, float]]] = {}
    for qi, (opaque_qid, q_true_vid) in enumerate(zip(opaque_qids, q_true_vids)):
        gt_spans = top100_proposals_by_qid[opaque_qid].get(q_true_vid, ())
        proposals_by_query[q_true_vid] = [(float(sp[0]), float(sp[1])) for sp in gt_spans]

    ev_res = evaluate_vprg(
        gt_records,
        similarity_matrix=sim_matrix,
        query_video_ids=q_true_vids,
        gallery_video_ids=gallery_ids,
        proposals_by_query=proposals_by_query,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    vr_metrics = _compute_vr_metrics(sim_matrix, q_true_vids, gallery_ids)

    # Sanity check 1: ID/row permutation invariance
    rng = random.Random(20261214)
    q_perm = list(range(len(q_true_vids)))
    g_perm = list(range(len(gallery_ids)))
    rng.shuffle(q_perm)
    rng.shuffle(g_perm)
    sim_perm = sim_matrix[np.ix_(q_perm, g_perm)]
    ev_perm = evaluate_vprg(
        [gt_records[i] for i in q_perm],
        similarity_matrix=sim_perm,
        query_video_ids=[q_true_vids[i] for i in q_perm],
        gallery_video_ids=[gallery_ids[j] for j in g_perm],
        proposals_by_query=proposals_by_query,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    perm_exact = (ev_perm["metrics"] == ev_res["metrics"])
    assert perm_exact, f"Permutation invariance failed: {ev_perm['metrics']} vs {ev_res['metrics']}"

    # Sanity check 2: Random query baseline (shuffle query->video assignment)
    rand_order = list(range(len(q_true_vids)))
    rng.shuffle(rand_order)
    sim_rand = sim_matrix[rand_order, :]
    ev_rand = evaluate_vprg(
        gt_records,
        similarity_matrix=sim_rand,
        query_video_ids=q_true_vids,
        gallery_video_ids=gallery_ids,
        proposals_by_query={q_true_vids[i]: preds_by_q[rand_order[i]].get(q_true_vids[i], []) for i in range(len(q_true_vids))},
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    vr_rand = _compute_vr_metrics(sim_rand, q_true_vids, gallery_ids)

    h1_primary_block = {
        "variant": "h1_primary",
        "dual_softmax": use_dual_softmax,
        "rerank_weight": float(rerank_weight),
        "metrics": ev_res["metrics"],
        "vr_metrics": vr_metrics,
        "per_sentence_hits": ev_res["per_sentence_hits"],
        "sentence_video_ids": ev_res["sentence_video_ids"],
    }

    # Evaluate separated `h1_extra_rerank` variant with its own per_sentence_hits & VR metrics
    rerank_metrics = None
    rerank_vr = None
    h1_extra_rerank_block: dict[str, Any] | None = None
    if extra_reranked_by_opaque_qid is not None:
        reranked_videos_by_q = {
            q_true_vid: extra_reranked_by_opaque_qid[opaque_qid]
            for opaque_qid, q_true_vid in zip(opaque_qids, q_true_vids)
        }
        ev_rr = evaluate_vprg(
            gt_records,
            ranked_videos_by_query=reranked_videos_by_q,
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        rerank_metrics = ev_rr["metrics"]
        rerank_vr = {
            f"VR_R@{k}": round(
                100.0
                * sum(1 for qv in q_true_vids if any(v == qv for v, _ in reranked_videos_by_q[qv][:k]))
                / max(1, len(q_true_vids)),
                4,
            )
            for k in (1, 5, 10, 100)
        }
        h1_extra_rerank_block = {
            "variant": "h1_extra_rerank",
            "extra_rerank_weight": 0.35,
            "total_match_rerank_passes": 2 if rerank_weight > 0.0 else 1,
            "metrics": rerank_metrics,
            "vr_metrics": rerank_vr,
            "per_sentence_hits": ev_rr["per_sentence_hits"],
            "sentence_video_ids": ev_rr["sentence_video_ids"],
        }

    eval_payload = {
        "mode": mode_name,
        "backbones": list(backbones),
        "retrieval_mode": ret_mode,
        "grounder_dir": str(grounder_dir.relative_to(REPO_ROOT).as_posix()) if grounder_dir else f"zeroshot_{zs_kind}",
        "h3_t1": h3_t1_cfg,
        "protocol_alignment": ev_res["protocol_alignment"],
        "h1_primary": h1_primary_block,
        "h1_extra_rerank": h1_extra_rerank_block,
        "vprg_metrics_strict_1p_t2v": ev_res["metrics"],
        "vr_metrics": vr_metrics,
        "vprg_match_reranked_top100": rerank_metrics,
        "vr_match_reranked_top100": rerank_vr,
        "valid_span_counts_by_k": valid_counts,
        "permutation_invariance_passed": perm_exact,
        "random_query_baseline": {"vprg": ev_rand["metrics"], "vr": vr_rand},
        "per_sentence_hits": ev_res["per_sentence_hits"],
        "sentence_video_ids": ev_res["sentence_video_ids"],
    }

    eval_path = run_dir / "eval.json"
    receipt_path = run_dir / "receipt.json"
    eval_path.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")

    receipt_payload = {
        "generated_at": "2026-12-14",
        "mode": mode_name,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "num_queries": len(q_true_vids),
        "num_sentences": ev_res["total_sentences"],
        "num_gallery": len(gallery_ids),
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "valid_span_counts_by_k": valid_counts,
        "permutation_invariance_passed": perm_exact,
        "sha256": {
            "preds.json": sha256_file(preds_path),
            "eval.json": sha256_file(eval_path),
        },
    }
    receipt_path.write_text(json.dumps(receipt_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{mode_name}] R@10_IoU0.5={ev_res['metrics']['R@10_IoU0.5']:.2f} "
        f"R@100_IoU0.5={ev_res['metrics']['R@100_IoU0.5']:.2f} "
        f"VR_R@10={vr_metrics['VR_R@10']:.2f} VR_R@100={vr_metrics['VR_R@100']:.2f} "
        f"elapsed={elapsed_sec:.1f}s peak_vram={peak_alloc:.1f}MiB",
        flush=True,
    )
    return {
        "mode": mode_name,
        "backbones": list(backbones),
        "vprg": ev_res["metrics"],
        "vr": vr_metrics,
        "vprg_reranked": rerank_metrics,
        "vr_reranked": rerank_vr,
        "valid_span_counts_by_k": valid_counts,
        "random_baseline_r10_05": ev_rand["metrics"]["R@10_IoU0.5"],
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_vram_allocated_mib": peak_alloc,
    }


def _extract_variant_eval_block(eval_doc: Mapping[str, Any], variant: str) -> dict[str, Any]:
    """Return the exact variant block (`h1_primary` or `h1_extra_rerank`) from an eval payload."""
    block = eval_doc.get(variant)
    if isinstance(block, dict) and "per_sentence_hits" in block and "sentence_video_ids" in block:
        return block
    if variant == "h1_primary" and "per_sentence_hits" in eval_doc and "sentence_video_ids" in eval_doc:
        return {
            "variant": "h1_primary",
            "metrics": eval_doc.get("vprg_metrics_strict_1p_t2v", {}),
            "per_sentence_hits": eval_doc["per_sentence_hits"],
            "sentence_video_ids": eval_doc["sentence_video_ids"],
        }
    raise KeyError(f"Variant '{variant}' with per_sentence_hits not found in eval payload")


def compute_variant_paired_bootstrap(
    cand_eval: Mapping[str, Any],
    base_eval: Mapping[str, Any],
    *,
    cand_variant: str = "h1_primary",
    base_variant: str = "h1_primary",
    metric_keys: Sequence[str] = ("R@10_IoU0.5", "R@100_IoU0.5", "R@10_IoU0.7"),
    n_resamples: int = 10000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Compute paired video-clustered bootstrap CI strictly matching each variant's own hit vector."""
    c_blk = _extract_variant_eval_block(cand_eval, cand_variant)
    b_blk = _extract_variant_eval_block(base_eval, base_variant)
    c_vids = list(c_blk["sentence_video_ids"])
    b_vids = list(b_blk["sentence_video_ids"])
    if c_vids != b_vids:
        raise ValueError("Candidate and base sentence_video_ids must match for paired bootstrap")
    n_sent = max(1, len(c_vids))

    out: dict[str, Any] = {
        "cand_variant": cand_variant,
        "base_variant": base_variant,
        "cand_metrics": dict(c_blk.get("metrics") or {}),
        "base_metrics": dict(b_blk.get("metrics") or {}),
    }
    for metric_k in metric_keys:
        c_hits = c_blk["per_sentence_hits"][metric_k]
        b_hits = b_blk["per_sentence_hits"][metric_k]
        # Verify hit vectors strictly match each variant's reported headline metric
        if metric_k in out["cand_metrics"]:
            c_rate = round(100.0 * sum(c_hits) / float(n_sent), 4)
            assert abs(c_rate - float(out["cand_metrics"][metric_k])) < 1e-3, (
                f"Candidate metric/hit mismatch for {cand_variant}.{metric_k}: {c_rate} vs {out['cand_metrics'][metric_k]}"
            )
        if metric_k in out["base_metrics"]:
            b_rate = round(100.0 * sum(b_hits) / float(n_sent), 4)
            assert abs(b_rate - float(out["base_metrics"][metric_k])) < 1e-3, (
                f"Base metric/hit mismatch for {base_variant}.{metric_k}: {b_rate} vs {out['base_metrics'][metric_k]}"
            )
        out[metric_k] = paired_bootstrap_vprg(
            c_hits,
            b_hits,
            c_vids,
            n_resamples=n_resamples,
            seed=seed,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1 VPRG baselines on VPRG Dev (N=4,885).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tune-feat-dir", type=Path, default=DEFAULT_TUNE_FEAT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "zeroshot_sig400",
            "zeroshot_pel",
            "zeroshot_2bb",
            "zeroshot_3bb",
            "zeroshot_pel_h2",
            "zeroshot_2bb_h2",
            "zeroshot_3bb_h2",
            "zeroshot_3bb_h1_h2",
            "vpg_v4_rl_1bb_pel",
            "vpg_v4_rl_2bb",
            "vpg_v4_rl_3bb",
            "vpg_v5_1bb_pel",
            "vpg_v5_2bb",
            "vpg_v5_3bb",
            "vpg_v5_2bb_h1",
            "vpg_v5_3bb_h1",
            "vpg_v5_2bb_h1_h3",
            "vpg_v5_2bb_h1_h3_w2",
            "vpg_v5_3bb_h1_h3",
            "vpg_v5_1bb_pel_h1_h3",
            "vpg_v4_rl_1bb_pel_h1_h3",
        ],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--h3-t1", action="store_true", help="Enable H3-T1 local-window boundary tightening.")
    parser.add_argument("--h3-window-radius", type=int, default=None, help="H3-T1 local window radius W around argmax.")
    parser.add_argument("--h3-temp", type=float, default=None, help="H3-T1 probability sharpening temperature T.")
    parser.add_argument("--h3-local-alpha", type=float, default=None, help="H3-T1 blend alpha toward local peak expectation.")
    args = parser.parse_args()

    needed_backbones: list[str] = []
    for mode_name in args.modes:
        for bb in resolve_mode_spec(mode_name)["backbones"]:
            if bb not in needed_backbones:
                needed_backbones.append(bb)
    if not needed_backbones:
        needed_backbones = list(ALL_BACKBONES)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gallery_feats, text_embs = load_gallery_features_and_texts(
        manifest, args.tune_feat_dir, tuple(needed_backbones)
    )
    first_bb = needed_backbones[0]
    print(
        f"Loaded {len(gallery_feats)} gallery videos & {len(text_embs[first_bb])} texts "
        f"(backbones={tuple(needed_backbones)}).",
        flush=True,
    )

    results = []
    for mode_name in args.modes:
        eval_p = args.out_dir / mode_name / "eval.json"
        rcpt_p = args.out_dir / mode_name / "receipt.json"
        if args.skip_existing and eval_p.is_file() and rcpt_p.is_file():
            ev_old = json.loads(eval_p.read_text(encoding="utf-8"))
            rc_old = json.loads(rcpt_p.read_text(encoding="utf-8"))
            print(f"[{mode_name}] Reusing verified existing output at {eval_p}", flush=True)
            results.append(
                {
                    "mode": mode_name,
                    "backbones": ev_old["backbones"],
                    "vprg": ev_old["vprg_metrics_strict_1p_t2v"],
                    "vr": ev_old["vr_metrics"],
                    "vprg_reranked": ev_old.get("vprg_match_reranked_top100"),
                    "vr_reranked": ev_old.get("vr_match_reranked_top100"),
                    "valid_span_counts_by_k": ev_old["valid_span_counts_by_k"],
                    "random_baseline_r10_05": ev_old["random_query_baseline"]["vprg"]["R@10_IoU0.5"],
                    "elapsed_sec": rc_old["elapsed_sec"],
                    "peak_vram_allocated_mib": rc_old["peak_vram_allocated_mib"],
                }
            )
            continue
        res = run_single_config(
            mode_name,
            manifest,
            gallery_feats,
            text_embs,
            args.out_dir,
            device=args.device,
            top_k=args.top_k,
            h3_t1=bool(args.h3_t1),
            h3_window_radius=args.h3_window_radius,
            h3_temp=args.h3_temp,
            h3_local_alpha_override=args.h3_local_alpha,
        )
        results.append(res)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)

    # Paired bootstrap comparisons (10,000 resamples clustered by video_id), strictly matched by variant
    pairs = [
        ("vpg_v5_2bb_h1", "vpg_v5_2bb"),
        ("vpg_v5_3bb_h1", "vpg_v5_3bb"),
        ("vpg_v5_2bb_h1_h3_trim", "vpg_v5_2bb"),
        ("vpg_v5_2bb_h1_h3_trim", "vpg_v5_2bb_h1"),
        ("vpg_v5_3bb_h1_h3_trim", "vpg_v5_3bb"),
        ("vpg_v5_3bb_h1_h3_trim", "vpg_v5_3bb_h1"),
        ("vpg_v5_1bb_pel_h1", "vpg_v5_2bb"),
        ("vpg_v5_pel_1bb_ft", "vpg_v5_2bb"),
        ("vpg_v5_pel_1bb_ft_h1", "vpg_v5_2bb"),
        ("vpg_v5_pel_1bb_ft_h1", "vpg_v5_2bb_h1"),
        ("vpg_v5_pel_1bb_ft_h1", "vpg_v5_pel_1bb_ft"),
        ("vpg_v5_pel_1bb_ft_h1", "zeroshot_pel"),
        ("vpg_v5_pel_1bb_ft", "zeroshot_pel"),
        ("vpg_v4_rl_1bb_pel_h1", "vpg_v5_2bb"),
        ("vpg_v5_2bb_h1_h3", "vpg_v5_2bb"),
        ("vpg_v5_2bb_h1_h3", "vpg_v5_2bb_h1"),
        ("vpg_v5_2bb_h1_h3_w2", "vpg_v5_2bb"),
        ("vpg_v5_2bb_h1_h3_w2", "vpg_v5_2bb_h1"),
        ("vpg_v5_1bb_pel", "vpg_v5_2bb"),
        ("vpg_v5_2bb", "vpg_v5_3bb"),
        ("zeroshot_pel_h2", "zeroshot_pel"),
        ("zeroshot_2bb_h2", "zeroshot_2bb"),
        ("zeroshot_3bb_h2", "zeroshot_3bb"),
        ("zeroshot_3bb_h1_h2", "zeroshot_3bb"),
    ]
    boot_out: dict[str, Any] = {}
    for cand_m, base_m in pairs:
        c_p = args.out_dir / cand_m / "eval.json"
        b_p = args.out_dir / base_m / "eval.json"
        if not (c_p.is_file() and b_p.is_file()):
            continue
        c_ev = json.loads(c_p.read_text(encoding="utf-8"))
        b_ev = json.loads(b_p.read_text(encoding="utf-8"))
        boot_out[f"{cand_m}__vs__{base_m}"] = compute_variant_paired_bootstrap(
            c_ev, b_ev, cand_variant="h1_primary", base_variant="h1_primary"
        )
        if isinstance(c_ev.get("h1_extra_rerank"), dict):
            boot_out[f"{cand_m}[h1_extra_rerank]__vs__{base_m}[h1_primary]"] = compute_variant_paired_bootstrap(
                c_ev, b_ev, cand_variant="h1_extra_rerank", base_variant="h1_primary"
            )
            boot_out[f"{cand_m}[h1_extra_rerank]__vs__{cand_m}[h1_primary]"] = compute_variant_paired_bootstrap(
                c_ev, c_ev, cand_variant="h1_extra_rerank", base_variant="h1_primary"
            )
    boot_path = args.out_dir / "bootstrap_comparisons.json"
    boot_path.write_text(json.dumps(boot_out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved bootstrap comparisons to {boot_path}", flush=True)


if __name__ == "__main__":
    main()
