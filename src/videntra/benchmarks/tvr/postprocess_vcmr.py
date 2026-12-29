"""R2-H2: Zero-starvation calibrated cross-video ranking & per-video temporal NMS.

Fixes two verified bottlenecks in Stage-2 VCMR inference:
1) Replaces unbounded z-scores (`vr_z`, `vm_z`) with shift-invariant temperature-scaled
   `log_softmax` distributions over the candidate video pool.
2) Replaces global `max_before_nms=600` pre-truncation (which starved rank 11..50 videos)
   with per-video top-M -> per-video Temporal NMS (`IoU > 0.7`, keep `C_v`) -> global Top-100.
   Preserves `force_diverse_video=False` and maintains exact parity with `TVRetrieval/standalone_eval/eval.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.benchmarks.protocol_guard import verify_hex_sha256


def validate_vr_shortlist_path(
    path: Path | str,
    *,
    allow_locked_val: bool = False,
    lock_sha256: str | None = None,
) -> Path:
    """Reject leaked `train_select100_top2000` and unauthorized `tvr_val` paths."""
    p = Path(path)
    norm = str(p).replace("\\", "/").lower()
    if "train_select100_top2000" in norm or "tvr_train_select100" in norm:
        raise ValueError(
            f"Refusing leaked CONQUER shortlist `{p}`: train_select100_top2000 has Train->Dev leakage."
        )
    if "tvr_val" in norm and not allow_locked_val:
        raise ValueError(
            f"Refusing locked validation path `{p}` without explicit --allow-locked-val and lock SHA-256."
        )
    if allow_locked_val:
        verify_hex_sha256(lock_sha256, field_name="lock_sha256")
    return p


def _log_softmax_1d(x: np.ndarray, tau: float) -> np.ndarray:
    t = max(1e-4, float(tau))
    scaled = np.asarray(x, dtype=np.float64) / t
    m = np.max(scaled)
    shifted = scaled - m
    return shifted - float(np.log(np.sum(np.exp(shifted))))


def compute_calibrated_span_scores(
    log_p_sn: np.ndarray,
    log_iou: np.ndarray,
    vr_scores: np.ndarray,
    vm_scores: np.ndarray,
    *,
    alpha_vr: float = 1.0,
    gamma_vm: float = 0.35,
    beta_iou: float = 0.5,
    tau_vr: float = 1.0,
    tau_vm: float = 1.0,
    lam_rrf: float = 0.0,
    k0_rrf: float = 10.0,
) -> np.ndarray:
    """Compute shift-invariant calibrated VCMR span scores across `K` candidate videos."""
    lp_sn = np.asarray(log_p_sn, dtype=np.float64)
    li = np.asarray(log_iou, dtype=np.float64)
    vr = np.asarray(vr_scores, dtype=np.float64)
    vm = np.asarray(vm_scores, dtype=np.float64)

    log_p_vr = _log_softmax_1d(vr, tau=tau_vr)
    log_p_vm = _log_softmax_1d(vm, tau=tau_vm)

    extra_shape = (1,) * (lp_sn.ndim - 1)
    score = (
        lp_sn
        + float(alpha_vr) * log_p_vr.reshape((-1,) + extra_shape)
        + float(gamma_vm) * log_p_vm.reshape((-1,) + extra_shape)
        + float(beta_iou) * li
    )
    if lam_rrf != 0.0:
        order = np.argsort(-vr, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(vr) + 1, dtype=np.float64)
        log_rrf = -np.log(float(k0_rrf) + ranks)
        score = score + float(lam_rrf) * log_rrf.reshape((-1,) + extra_shape)
    return score


def _temporal_iou(st_a: float, ed_a: float, st_b: float, ed_b: float) -> float:
    inter = max(0.0, min(ed_a, ed_b) - max(st_a, st_b))
    union = max(ed_a, ed_b) - min(st_a, st_b)
    return float(inter / union) if union > 0.0 else 0.0


def zero_starvation_per_video_nms(
    predictions: Sequence[tuple[Any, float, float, float]],
    *,
    iou_thr: float = 0.7,
    per_video_top_m: int = 40,
    per_video_max_keep: int = 15,
    max_after_nms: int = 100,
) -> list[tuple[Any, float, float, float]]:
    """Per-video top-M -> per-video Temporal NMS (`IoU > iou_thr`) -> global sort Top-`max_after_nms`.

    Preserves `force_diverse_video=False` (allows multiple distinct moments per video) while
    completely eliminating pre-NMS video starvation caused by global `max_before_nms` slicing.
    """
    if not predictions:
        return []

    by_vid: dict[Any, list[tuple[Any, float, float, float]]] = {}
    for vid, st, ed, sc in predictions:
        by_vid.setdefault(vid, []).append((vid, float(st), float(ed), float(sc)))

    kept_all: list[tuple[Any, float, float, float]] = []
    m_lim = max(1, int(per_video_top_m))
    c_lim = max(1, int(per_video_max_keep))
    thr = float(iou_thr)

    for vid_items in by_vid.values():
        vid_items.sort(key=lambda x: (-x[3], x[1], x[2]))
        kept_vid: list[tuple[Any, float, float, float]] = []
        for cand in vid_items[:m_lim]:
            if all(_temporal_iou(cand[1], cand[2], prev[1], prev[2]) <= thr for prev in kept_vid):
                kept_vid.append(cand)
                if len(kept_vid) >= c_lim:
                    break
        kept_all.extend(kept_vid)

    kept_all.sort(key=lambda x: (-x[3], str(x[0]), x[1], x[2]))
    return kept_all[: max(1, int(max_after_nms))]


def _lookup_by_query_id(
    mapping: Mapping[Any, Any],
    query_id: int | str,
    default: Any,
) -> Any:
    if query_id in mapping:
        return mapping[query_id]
    s_qid = str(query_id)
    if s_qid in mapping:
        return mapping[s_qid]
    if isinstance(query_id, str):
        try:
            i_qid = int(query_id)
        except ValueError:
            return default
        if i_qid in mapping:
            return mapping[i_qid]
    return default


def rerank_from_raw_cache(
    raw_cache: Mapping[int | str, Sequence[Sequence[Any]]],
    query_ids: Sequence[int | str],
    idx2vid: Mapping[int, str],
    *,
    k_cand: int = 50,
    alpha_vr: float = 1.0,
    gamma_vm: float = 0.35,
    beta_iou: float = 0.5,
    tau_vr: float = 1.0,
    tau_vm: float = 1.0,
    lam_rrf: float = 0.0,
    k0_rrf: float = 10.0,
    iou_thr: float = 0.7,
    per_video_top_m: int = 40,
    per_video_max_keep: int = 15,
    max_after_nms: int = 100,
    override_vr_by_did: Mapping[int | str, Mapping[str, float]] | None = None,
) -> dict[int | str, list[tuple[str, float, float, float]]]:
    """Rerank saved Stage-2 `raw_cache` entries on CPU using anonymous query IDs only.

    Runtime post-processing never accepts ground-truth rows or invokes evaluators.
    Offline evaluation should pass the returned predictions mapping to the evaluator.
    """
    preds_by_qid: dict[int | str, list[tuple[str, float, float, float]]] = {}

    for qid in query_ids:
        if isinstance(qid, bool) or not isinstance(qid, (int, str)):
            raise TypeError(
                f"rerank_from_raw_cache expects anonymous int/str query IDs, got {type(qid).__name__}."
            )
        cached = _lookup_by_query_id(raw_cache, qid, ())
        ents = [e for e in cached if int(e[0]) < int(k_cand)]
        if not ents:
            preds_by_qid[qid] = []
            continue

        vr_override = (
            _lookup_by_query_id(override_vr_by_did, qid, {})
            if override_vr_by_did
            else {}
        )
        by_m: dict[int, tuple[float, float]] = {}
        for e in ents:
            mi = int(e[0])
            if mi not in by_m:
                vn = idx2vid[int(e[1])]
                vr_val = float(vr_override.get(vn, e[6]))
                by_m[mi] = (vr_val, float(e[7]))

        sorted_m = sorted(by_m.keys())
        m_pos = {mi: pos for pos, mi in enumerate(sorted_m)}
        vr_arr = np.array([by_m[mi][0] for mi in sorted_m], dtype=np.float64)
        vm_arr = np.array([by_m[mi][1] for mi in sorted_m], dtype=np.float64)
        log_p_vr = _log_softmax_1d(vr_arr, tau=tau_vr)
        log_p_vm = _log_softmax_1d(vm_arr, tau=tau_vm)

        if lam_rrf != 0.0:
            order = np.argsort(-vr_arr, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(1, len(vr_arr) + 1, dtype=np.float64)
            log_rrf = -np.log(float(k0_rrf) + ranks)
        else:
            log_rrf = np.zeros_like(vr_arr)

        cands: list[tuple[str, float, float, float]] = []
        for e in ents:
            pos = m_pos[int(e[0])]
            vn = idx2vid[int(e[1])]
            sc = (
                float(e[4])
                + float(alpha_vr) * float(log_p_vr[pos])
                + float(gamma_vm) * float(log_p_vm[pos])
                + float(beta_iou) * float(e[5])
                + float(lam_rrf) * float(log_rrf[pos])
            )
            cands.append((vn, float(e[2]), float(e[3]), sc))

        preds_by_qid[qid] = zero_starvation_per_video_nms(
            cands,
            iou_thr=iou_thr,
            per_video_top_m=per_video_top_m,
            per_video_max_keep=per_video_max_keep,
            max_after_nms=max_after_nms,
        )

    return preds_by_qid
