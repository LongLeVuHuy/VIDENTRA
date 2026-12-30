"""Track 1 VPRG Evaluator (ActivityNet Captions val_2 / DMR-JRG Paper Protocol).

Supports:
- `strict_1p_t2v` (primary, aligned to Wang et al. IEEE TMM 2025 / arXiv:2411.17481v1):
  Text-paragraph-to-video (T2V) ranking, 1 top-1 span per sentence per video,
  denominator = total GT sentences across all paragraphs, strict `IoU > threshold`,
  deterministic ascending `video_id` tie-breaking.
- `upstream_topk_diagnostic`: 1D temporal NMS (thresh=0.5) + top-r proposals per sentence (default r=10)
  matching `DMR-JRG/lib/core/eval.py` (`TEST.RECALL=10`).

Upstream `X7J92/DMR-JRG` (commit `b9223edd329ca3e9123d344c8061ab09efb23194`) Code Discrepancies Audited:
1. `experiments/dense_activitynet/acnet.yaml` sets `TEST.RECALL=10`, so `lib/core/eval.py#L78-L86`
   evaluates up to top-10 proposals/sentence after NMS(0.5) instead of 1 proposal/sentence.
2. `moment_localization/dense_train.py#L438` computes `sims_l = video @ text.T` (V2T direction)
   and `calculate_sentence_ranks(sims_l, ...)` indexes rows as queries (V2T instead of T2V).
3. `moment_localization/dense_train.py#L440` calls `calculate_sentence_ranks(sims_g, ...)` where
   `sims_g` is undefined (`NameError`), and `best_test.py` is missing from the repository.
4. `lib/core/eval.py#L71,L77` skips paragraphs unless `len(segs) == len(timestamps) or len(segs) == 8`
   and truncates `timestamps[:8]` when `len(segs) == 8`.
This module is a protocol-aligned VIDENTRA evaluator (`is_official_upstream_runner=False`).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def compute_bounding_iou(pred_span: tuple[float, float], gt_span: tuple[float, float]) -> float:
    """Compute 1D temporal IoU matching `DMR-JRG/lib/core/eval.py#L15-L33`."""
    p0, p1 = float(pred_span[0]), float(pred_span[1])
    g0, g1 = float(gt_span[0]), float(gt_span[1])
    if p1 <= p0 or g1 <= g0:
        return 0.0
    inter = max(0.0, min(p1, g1) - max(p0, g0))
    union = max(0.0, max(p1, g1) - min(p0, g0))
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def nms_1d(
    dets: Sequence[Sequence[float]],
    *,
    thresh: float = 0.5,
    top_k: int = -1,
) -> list[tuple[float, float]]:
    """1D temporal NMS matching `DMR-JRG/lib/core/eval.py#L38-L59` (suppresses `ovr > thresh`)."""
    if not dets:
        return []
    arr = np.asarray([[float(d[0]), float(d[1])] for d in dets], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return []
    x1 = arr[:, 0]
    x2 = arr[:, 1]
    lengths = np.maximum(0.0, x2 - x1)
    order = np.arange(len(arr), dtype=np.int64)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if top_k > 0 and len(keep) == int(top_k):
            break
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1)
        denom = np.maximum(1e-12, lengths[i] + lengths[order[1:]] - inter)
        ovr = inter / denom
        inds = np.where(ovr <= float(thresh))[0]
        order = order[inds + 1]
    return [(float(arr[i, 0]), float(arr[i, 1])) for i in keep]


def _normalize_gt_records(
    ground_truth: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(ground_truth, Mapping):
        for vid, entry in ground_truth.items():
            records.append({
                "video_id": str(vid),
                "sentences": list(entry.get("sentences") or ()),
                "timestamps": [(float(t[0]), float(t[1])) for t in (entry.get("timestamps") or ())],
            })
        return records
    for entry in ground_truth:
        records.append({
            "video_id": str(entry["video_id"]),
            "sentences": list(entry.get("sentences") or ()),
            "timestamps": [(float(t[0]), float(t[1])) for t in (entry.get("timestamps") or ())],
        })
    return records


def _extract_sentence_proposals(raw_prop: Any) -> list[tuple[float, float]]:
    if raw_prop is None:
        return []
    if isinstance(raw_prop, Mapping):
        s = raw_prop.get("start_sec")
        e = raw_prop.get("end_sec")
        if s is not None and e is not None:
            return [(float(s), float(e))]
        return []
    if isinstance(raw_prop, (list, tuple)):
        if len(raw_prop) == 2 and all(isinstance(x, (int, float)) for x in raw_prop):
            return [(float(raw_prop[0]), float(raw_prop[1]))]
        out: list[tuple[float, float]] = []
        for item in raw_prop:
            if isinstance(item, Mapping):
                s = item.get("start_sec")
                e = item.get("end_sec")
                if s is not None and e is not None:
                    out.append((float(s), float(e)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                out.append((float(item[0]), float(item[1])))
        return out
    return []


def evaluate_vprg(
    ground_truth: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    similarity_matrix: np.ndarray | None = None,
    query_video_ids: Sequence[str] | None = None,
    gallery_video_ids: Sequence[str] | None = None,
    ranked_videos_by_query: Mapping[str, Sequence[tuple[str, float] | str]] | None = None,
    proposals_by_query: Mapping[str, Sequence[Any]] | None = None,
    mode: str = "strict_1p_t2v",
    iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    recall_cutoffs: Sequence[int] = (1, 5, 10, 100),
    diagnostic_top_r: int = 10,
    nms_thresh: float = 0.5,
) -> dict[str, Any]:
    """Evaluate Video Paragraph Retrieval and Grounding (VPRG) with strict `IoU > t` and T2V ranking."""
    if mode not in ("strict_1p_t2v", "upstream_topk_diagnostic"):
        raise ValueError(f"Unsupported VPRG evaluation mode: {mode}")

    gt_records = _normalize_gt_records(ground_truth)
    if not gt_records:
        raise ValueError("ground_truth must be non-empty")

    # Resolve deterministic 1-indexed video rank per query paragraph (tie-break: ascending video_id)
    ranks_by_qid: dict[str, int | None] = {}
    if similarity_matrix is not None:
        sim = np.asarray(similarity_matrix, dtype=np.float64)
        if query_video_ids is None or gallery_video_ids is None:
            raise ValueError("query_video_ids and gallery_video_ids are required with similarity_matrix")
        q_vids = [str(v) for v in query_video_ids]
        g_vids = [str(v) for v in gallery_video_ids]
        if sim.shape != (len(q_vids), len(g_vids)):
            raise ValueError(f"similarity_matrix shape {sim.shape} does not match ({len(q_vids)}, {len(g_vids)})")
        for qi, qid in enumerate(q_vids):
            order = sorted(range(len(g_vids)), key=lambda gi: (-float(sim[qi, gi]), g_vids[gi]))
            found_rank: int | None = None
            for r_idx, gi in enumerate(order, 1):
                if g_vids[gi] == qid:
                    found_rank = r_idx
                    break
            ranks_by_qid[qid] = found_rank
    elif ranked_videos_by_query is not None:
        for qid, items in ranked_videos_by_query.items():
            q_str = str(qid)
            seen: set[str] = set()
            scored: list[tuple[str, float]] = []
            for rank_pos, entry in enumerate(items):
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    vid_s, sc_v = str(entry[0]), float(entry[1])
                else:
                    vid_s, sc_v = str(entry), float(-rank_pos)
                if vid_s in seen:
                    continue
                seen.add(vid_s)
                scored.append((vid_s, sc_v))
            scored.sort(key=lambda x: (-x[1], x[0]))
            found_rank = None
            for r_idx, (vid_s, _) in enumerate(scored, 1):
                if vid_s == q_str:
                    found_rank = r_idx
                    break
            ranks_by_qid[q_str] = found_rank
    else:
        raise ValueError("Either similarity_matrix or ranked_videos_by_query must be provided")

    eff_r = 1 if mode == "strict_1p_t2v" else max(1, int(diagnostic_top_r))
    proposals_map = proposals_by_query or {}

    per_sentence_hits: dict[str, list[int]] = {
        f"R@{k}_IoU{t:.1f}": []
        for t in iou_thresholds
        for k in recall_cutoffs
    }
    sentence_video_ids: list[str] = []
    missing_video_ranks = 0
    missing_sentence_proposals = 0

    for rec in gt_records:
        vid = rec["video_id"]
        gt_ts = rec["timestamps"]
        v_rank = ranks_by_qid.get(vid)
        if v_rank is None:
            missing_video_ranks += 1
        vid_props = proposals_map.get(vid) or ()

        for s_idx, (gs, ge) in enumerate(gt_ts):
            sentence_video_ids.append(vid)
            cands = _extract_sentence_proposals(vid_props[s_idx]) if s_idx < len(vid_props) else []
            if not cands:
                missing_sentence_proposals += 1
            if mode == "strict_1p_t2v":
                eval_cands = cands[:1]
            else:
                eval_cands = nms_1d(cands, thresh=nms_thresh, top_k=eff_r) if cands else []
            max_iou = max((compute_bounding_iou(p, (gs, ge)) for p in eval_cands), default=0.0)

            for t in iou_thresholds:
                # Strict `>` matching DMR-JRG/lib/core/eval.py#L86
                iou_ok = max_iou > float(t)
                for k in recall_cutoffs:
                    hit = int(v_rank is not None and v_rank <= int(k) and iou_ok)
                    per_sentence_hits[f"R@{k}_IoU{t:.1f}"].append(hit)

    total_sentences = len(sentence_video_ids)
    metrics = {
        key: round(100.0 * float(sum(vec)) / float(max(1, total_sentences)), 4)
        for key, vec in per_sentence_hits.items()
    }
    protocol_alignment = {
        "protocol_name": (
            "ActivityNet Captions VPRG (DMR-JRG Paper Protocol)"
            if mode == "strict_1p_t2v"
            else "DMR-JRG Upstream Top-K Diagnostic"
        ),
        "runner_label": (
            "videntra_strict_1p_t2v_protocol_aligned"
            if mode == "strict_1p_t2v"
            else "videntra_upstream_topk_diagnostic"
        ),
        "is_official_upstream_runner": False,
        "upstream_repo": "X7J92/DMR-JRG",
        "upstream_commit": "b9223edd329ca3e9123d344c8061ab09efb23194",
        "ranking_direction": "text_paragraph_to_video",
        "proposals_per_sentence_per_video": eff_r,
        "iou_operator": "strict_greater_than (>)",
        "upstream_code_discrepancies": [
            "experiments/dense_activitynet/acnet.yaml sets TEST.RECALL=10 (top-10 proposals/sentence after NMS 0.5 vs 1 proposal/sentence in strict_1p_t2v)",
            "moment_localization/dense_train.py#L438 computes video @ text.T (V2T direction) instead of T2V",
            "moment_localization/dense_train.py#L440 references undefined sims_g (NameError); best_test.py missing",
            "lib/core/eval.py#L71,L77 skips/truncates paragraphs when len(segs)==8 instead of evaluating all GT sentences",
        ],
    }
    return {
        "mode": mode,
        "total_videos": len(gt_records),
        "total_sentences": total_sentences,
        "missing_video_ranks": missing_video_ranks,
        "missing_sentence_proposals": missing_sentence_proposals,
        "metrics": metrics,
        "per_sentence_hits": per_sentence_hits,
        "sentence_video_ids": sentence_video_ids,
        "protocol_alignment": protocol_alignment,
    }


def paired_bootstrap_vprg(
    hits_cand: Sequence[int],
    hits_base: Sequence[int],
    sentence_video_ids: Sequence[str],
    *,
    n_resamples: int = 10000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Video-clustered paired bootstrap CI95 for VPRG sentence-level hit vectors."""
    if not (len(hits_cand) == len(hits_base) == len(sentence_video_ids)):
        raise ValueError("hits_cand, hits_base, and sentence_video_ids must share identical length")
    if not hits_cand:
        return {
            "n_videos": 0,
            "n_sentences": 0,
            "delta_mean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci95_excludes_zero": False,
            "rescued": 0,
            "broken": 0,
        }

    by_vid_c: dict[str, int] = {}
    by_vid_b: dict[str, int] = {}
    by_vid_n: dict[str, int] = {}
    for hc, hb, vid in zip(hits_cand, hits_base, sentence_video_ids):
        v = str(vid)
        by_vid_c[v] = by_vid_c.get(v, 0) + int(hc)
        by_vid_b[v] = by_vid_b.get(v, 0) + int(hb)
        by_vid_n[v] = by_vid_n.get(v, 0) + 1

    vids = sorted(by_vid_n.keys())
    c_arr = np.array([by_vid_c[v] for v in vids], dtype=np.float64)
    b_arr = np.array([by_vid_b[v] for v in vids], dtype=np.float64)
    n_arr = np.array([by_vid_n[v] for v in vids], dtype=np.float64)
    n_v = len(vids)

    rng = np.random.default_rng(seed)
    deltas = np.empty((int(n_resamples),), dtype=np.float64)
    for r in range(int(n_resamples)):
        idx = rng.integers(0, n_v, size=n_v)
        denom = max(1.0, float(np.sum(n_arr[idx])))
        deltas[r] = 100.0 * (float(np.sum(c_arr[idx])) - float(np.sum(b_arr[idx]))) / denom

    obs_delta = 100.0 * (float(np.sum(c_arr)) - float(np.sum(b_arr))) / max(1.0, float(np.sum(n_arr)))
    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    rescued = sum(1 for hc, hb in zip(hits_cand, hits_base) if int(hb) == 0 and int(hc) == 1)
    broken = sum(1 for hc, hb in zip(hits_cand, hits_base) if int(hb) == 1 and int(hc) == 0)
    return {
        "n_videos": n_v,
        "n_sentences": len(hits_cand),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "delta_mean": round(obs_delta, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "rescued": rescued,
        "broken": broken,
    }


def compute_vr_hits(
    ranked_ids_by_q: Sequence[Sequence[str]],
    gt_vids: Sequence[str],
) -> tuple[dict[str, float], dict[str, list[int]]]:
    """Compute Video Retrieval R@{1,5,10,100} percentages and binary hit vectors."""
    n_q = max(1, len(gt_vids))
    hits: dict[str, list[int]] = {f"VR_R@{k}": [] for k in (1, 5, 10, 100)}
    for ranked, gt in zip(ranked_ids_by_q, gt_vids):
        rank = next((i for i, vid in enumerate(ranked, 1) if vid == gt), None)
        for k in (1, 5, 10, 100):
            hits[f"VR_R@{k}"].append(1 if (rank is not None and rank <= k) else 0)
    rates = {k: round(100.0 * sum(v) / n_q, 4) for k, v in hits.items()}
    return rates, hits


def eval_vprg_from_ranking(
    manifest: Mapping[str, Any],
    ranked_ids_by_q: Sequence[Sequence[str]],
    gt_proposals_by_vid: Mapping[str, list[list[float]]],
    *,
    tag: str,
) -> dict[str, Any]:
    """Evaluate ranking under exact ``strict_1p_t2v`` using precomputed GT-video spans."""
    gt_list = []
    ranked_map: dict[str, list[str]] = {}
    proposals_map: dict[str, Any] = {}
    missing_prop = 0
    for q, ranked_ids in zip(manifest["queries"], ranked_ids_by_q):
        q_vid = str(q["video_id"])
        gt_list.append({
            "video_id": q_vid,
            "duration": float(q["duration"]),
            "sentences": list(q["sentences"]),
            "timestamps": list(q["timestamps"]),
        })
        ranked_list = list(ranked_ids)
        ranked_map[q_vid] = ranked_list
        if q_vid in gt_proposals_by_vid:
            proposals_map[q_vid] = gt_proposals_by_vid[q_vid]
        else:
            if q_vid in ranked_list[:100]:
                missing_prop += 1
            proposals_map[q_vid] = []
    ev = evaluate_vprg(
        gt_list,
        ranked_videos_by_query=ranked_map,
        proposals_by_query=proposals_map,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    q_gt_vids = [str(q["video_id"]) for q in manifest["queries"]]
    vr_rates, vr_hits = compute_vr_hits(ranked_ids_by_q, q_gt_vids)
    return {
        "tag": tag,
        "vprg_metrics": ev["metrics"],
        "vr_metrics": vr_rates,
        "vr_hits": vr_hits,
        "per_sentence_hits": ev["per_sentence_hits"],
        "q_groups": list(q_gt_vids),
        "sent_groups": list(ev["sentence_video_ids"]),
        "missing_baseline_proposal_in_top100": missing_prop,
    }
