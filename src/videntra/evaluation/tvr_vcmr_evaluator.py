"""Track 2 TVR VCMR Evaluator & Adapter for pinned `TVRetrieval/standalone_eval/eval.py`.

Matches DeMUL / TVRetrieval protocol:
- `IoU >= m` (`0.5`, `0.7`), `R@1/5/10/100`, `max_pred_per_query = 100`
- Multiple moments per video allowed (`diverse_video` MUST NOT be forced)
- Per-video temporal NMS with strict `IoU > 0.7` suppression (`ovr <= 0.7` kept)
- Subgroup reporting across query types `v`, `t`, `vt`
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import numpy as np

UPSTREAM_TVR_EVAL_PATH = Path("work/external_benchmarks/upstream/TVRetrieval/standalone_eval/eval.py")


def upstream_eval_available(eval_path: Path | str | None = None) -> bool:
    p = Path(eval_path) if eval_path is not None else UPSTREAM_TVR_EVAL_PATH
    return p.is_file()


def _load_upstream_tvr_eval(eval_path: Path | str | None = None) -> Any:
    p = Path(eval_path) if eval_path is not None else UPSTREAM_TVR_EVAL_PATH
    spec = importlib.util.spec_from_file_location("tvretrieval_standalone_eval", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load upstream TVR evaluator at {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compute_bounding_iou(st_a: float, ed_a: float, st_b: float, ed_b: float) -> float:
    inter = max(0.0, min(ed_a, ed_b) - max(st_a, st_b))
    union = max(ed_a, ed_b) - min(st_a, st_b)
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def compute_temporal_iou_batch_float32(preds: np.ndarray, gt_ts: np.ndarray) -> np.ndarray:
    """Exact float32 port of pinned `TVRetrieval/standalone_eval/eval.py:compute_temporal_iou_batch`."""
    preds_f32 = np.asarray(preds, dtype=np.float32).reshape(-1, 2)
    gt_f32 = np.asarray(gt_ts, dtype=np.float32).reshape(2)
    if preds_f32.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    intersection = np.maximum(
        np.float32(0.0),
        np.minimum(preds_f32[:, 1], gt_f32[1]) - np.maximum(preds_f32[:, 0], gt_f32[0]),
    )
    union = np.maximum(preds_f32[:, 1], gt_f32[1]) - np.minimum(preds_f32[:, 0], gt_f32[0])
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union != 0)


def _round_percentage(value: float, n_floats: int = 2) -> float:
    """Exact match to upstream `TVRetrieval/standalone_eval/eval.py:get_rounded_percentage`."""
    return float(round(float(value) * 100.0, n_floats))


def _query_iou_corrects_float32(
    q_preds: Sequence[Sequence[Any]],
    gt_vid: str,
    gt_ts_raw: Sequence[Any],
    iou_thds: Sequence[float],
) -> dict[float, np.ndarray]:
    """Compute per-prediction IoU hit masks matching pinned upstream TVRetrieval float32 rules."""
    n_pred = len(q_preds)
    if n_pred == 0:
        return {thd: np.zeros((0,), dtype=bool) for thd in iou_thds}

    pred_spans = np.array([[p[1], p[2]] for p in q_preds], dtype=np.float32)
    vid_matched = np.array([str(p[0]) == gt_vid for p in q_preds], dtype=bool)

    if len(gt_ts_raw) >= 4:
        least_n_overlap = 2
        counts: dict[float, np.ndarray] = {
            thd: np.zeros((n_pred,), dtype=np.int64) for thd in iou_thds
        }
        for single_ts in gt_ts_raw:
            single_gt = np.array(single_ts, dtype=np.float32)
            iou_scores = compute_temporal_iou_batch_float32(pred_spans, single_gt) * vid_matched
            for thd in iou_thds:
                counts[thd] += (iou_scores >= float(thd))
        return {thd: counts[thd] >= least_n_overlap for thd in iou_thds}

    single_gt = np.array(gt_ts_raw, dtype=np.float32)
    iou_scores = compute_temporal_iou_batch_float32(pred_spans, single_gt) * vid_matched
    return {thd: iou_scores >= float(thd) for thd in iou_thds}


def serialize_tvr_predictions(
    eval_rows: Sequence[Mapping[str, Any]],
    predictions_by_desc_id: Mapping[Any, Sequence[tuple[str, float, float, float] | Sequence[Any]]],
    video2idx: Mapping[str, int],
    *,
    max_pred_per_query: int = 100,
) -> dict[str, Any]:
    """Serialize TVR VCMR predictions in canonical `{video2idx, VCMR}` format without coordinate rounding loss."""
    limit = int(max_pred_per_query)
    if limit < 0:
        raise ValueError("max_pred_per_query must be >= 0")
    canonical_v2i = {str(k): int(v) for k, v in video2idx.items()}
    ordered_preds: list[dict[str, Any]] = []
    for row in eval_rows:
        did = row["desc_id"]
        raw = predictions_by_desc_id.get(did)
        if raw is None and str(did) in predictions_by_desc_id:
            raw = predictions_by_desc_id[str(did)]
        elif raw is None and int(did) in predictions_by_desc_id:
            raw = predictions_by_desc_id[int(did)]
        entries: list[list[float | int]] = []
        for pred in list(raw or [])[:limit]:
            vid_name = str(pred[0])
            if vid_name not in canonical_v2i:
                raise KeyError(f"Video {vid_name!r} missing from video2idx")
            score = float(pred[3]) if len(pred) > 3 else 0.0
            entries.append([canonical_v2i[vid_name], float(pred[1]), float(pred[2]), score])
        ordered_preds.append(
            {
                "desc_id": int(did),
                "desc": str(row.get("desc", "")),
                "predictions": entries,
            }
        )
    return {"video2idx": canonical_v2i, "VCMR": ordered_preds}


def load_tvr_predictions_by_desc_id(doc: Mapping[str, Any]) -> dict[int, list[tuple[str, float, float, float]]]:
    """Load canonical `{video2idx, VCMR}` JSON document into `{desc_id: [(vid_name, st, ed, score)]}`."""
    idx2vid = {int(idx): str(vn) for vn, idx in doc["video2idx"].items()}
    out: dict[int, list[tuple[str, float, float, float]]] = {}
    for item in doc["VCMR"]:
        did = int(item["desc_id"])
        out[did] = [
            (idx2vid[int(p[0])], float(p[1]), float(p[2]), float(p[3]) if len(p) > 3 else 0.0)
            for p in item["predictions"]
        ]
    return out


def per_video_temporal_nms(
    predictions: Sequence[tuple[str, float, float, float]],
    *,
    nms_thresh: float = 0.7,
    max_before_nms: int = 600,
    max_per_video: int = 100,
    max_after_nms: int = 100,
) -> list[tuple[str, float, float, float]]:
    """Run per-video temporal NMS (suppressing strict `IoU > nms_thresh`) then global top-`max_after_nms`."""
    if not predictions:
        return []
    # Deterministic global pre-sort (score desc, vid asc, start asc, end asc)
    sorted_all = sorted(
        ((str(v), float(s), float(e), float(sc)) for v, s, e, sc in predictions),
        key=lambda x: (-x[3], x[0], x[1], x[2]),
    )[: max(1, int(max_before_nms))]

    by_vid: dict[str, list[tuple[str, float, float, float]]] = {}
    for item in sorted_all:
        by_vid.setdefault(item[0], []).append(item)

    kept_all: list[tuple[str, float, float, float]] = []
    for vid_items in by_vid.values():
        kept_vid: list[tuple[str, float, float, float]] = []
        for cand in vid_items:
            if all(_compute_bounding_iou(cand[1], cand[2], k[1], k[2]) <= float(nms_thresh) for k in kept_vid):
                kept_vid.append(cand)
                if len(kept_vid) >= int(max_per_video):
                    break
        kept_all.extend(kept_vid)

    kept_all.sort(key=lambda x: (-x[3], x[0], x[1], x[2]))
    return kept_all[: max(1, int(max_after_nms))]


def evaluate_tvr_vcmr(
    ground_truth: Sequence[Mapping[str, Any]],
    predictions_by_desc_id: Mapping[Any, Sequence[tuple[str, float, float, float] | Sequence[Any]]],
    *,
    iou_thds: Sequence[float] = (0.5, 0.7),
    recall_topks: Sequence[int] = (1, 5, 10, 100),
    max_pred_per_query: int = 100,
    use_upstream_if_available: bool = True,
    upstream_eval_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate TVR VCMR predictions using pinned upstream `TVRetrieval/standalone_eval/eval.py` or exact float32 parity."""
    gt_list = list(ground_truth)
    if not gt_list:
        raise ValueError("ground_truth must be non-empty")
    limit = int(max_pred_per_query)
    if limit < 0:
        raise ValueError("max_pred_per_query must be >= 0")

    # Build deterministic video2idx covering all GT and predicted videos
    all_vids: set[str] = {str(g["vid_name"]) for g in gt_list}
    norm_preds: dict[Any, list[list[Any]]] = {}
    for qid, raw_list in predictions_by_desc_id.items():
        cleaned: list[list[Any]] = []
        for item in list(raw_list)[:limit]:
            vid_s = str(item[0])
            all_vids.add(vid_s)
            cleaned.append([vid_s, float(item[1]), float(item[2]), float(item[3]) if len(item) > 3 else 0.0])
        norm_preds[qid] = cleaned
    video2idx = {v: i for i, v in enumerate(sorted(all_vids))}

    # Compute exact float32 per-query hits matching pinned upstream TVRetrieval rules
    per_query_hits: dict[str, list[int]] = {
        f"{thd}-r{k}": []
        for thd in iou_thds
        for k in recall_topks
    }
    query_vid_names: list[str] = []
    query_types: list[str] = []
    missing_queries = 0
    has_empty_pred_list = False

    for gt_item in gt_list:
        qid = gt_item["desc_id"]
        gt_vid = str(gt_item["vid_name"])
        q_type = str(gt_item.get("type", "v"))
        query_vid_names.append(gt_vid)
        query_types.append(q_type)

        q_preds = norm_preds.get(qid)
        if not q_preds:
            if qid not in norm_preds:
                missing_queries += 1
            else:
                has_empty_pred_list = True
            q_preds = []

        ok_by_thd = _query_iou_corrects_float32(q_preds[:limit], gt_vid, gt_item["ts"], iou_thds)
        for thd in iou_thds:
            ok_vec = ok_by_thd[thd]
            for k in recall_topks:
                per_query_hits[f"{thd}-r{k}"].append(int(np.any(ok_vec[: int(k)])))

    use_desc_type = all("type" in g for g in gt_list)
    type_counts = {qt: sum(1 for t in query_types if t == qt) for qt in ("v", "t", "vt")} if use_desc_type else {}
    has_empty_type_group = use_desc_type and any(c == 0 for c in type_counts.values())
    dummy_safe = (not has_empty_pred_list) or all(float(t) > 0.0 for t in iou_thds)

    used_upstream = False
    if use_upstream_if_available and upstream_eval_available(upstream_eval_path) and missing_queries == 0 and dummy_safe:
        up_mod = _load_upstream_tvr_eval(upstream_eval_path)
        # Upstream numpy>=1.24 compatibility: ensure np.bool exists if upstream uses np.bool
        if not hasattr(np, "bool"):
            np.bool = bool  # type: ignore[attr-defined]
        up_preds = [
            {
                "desc": str(g.get("desc", "")),
                "desc_id": g["desc_id"],
                "predictions": [
                    [video2idx[p[0]], p[1], p[2], p[3]]
                    for p in norm_preds[g["desc_id"]]
                ]
                if norm_preds.get(g["desc_id"])
                else [[len(video2idx), 0.0, 0.0, 0.0]],
            }
            for g in gt_list
        ]
        # Upstream divides by 0 for empty `desc_type` groups; suppress only that RuntimeWarning and sanitize NaN -> 0.0
        with warnings.catch_warnings():
            if has_empty_type_group:
                warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value encountered in scalar divide.*")
            up_metrics, up_metrics_by_type = up_mod.eval_by_task_type(
                up_preds,
                video2idx,
                gt_list,
                iou_thds=tuple(iou_thds),
                recall_topks=tuple(recall_topks),
                task_type="VCMR",
                max_pred_per_query=limit,
                match_number=True,
                verbose=False,
                use_desc_type=use_desc_type,
            )
        metrics = {k: float(v) for k, v in up_metrics.items()}
        metrics_by_type = _sanitize_upstream_by_type(up_metrics_by_type, has_empty_type_group=has_empty_type_group)
        used_upstream = True
    else:
        n_q = len(gt_list)
        metrics = {
            key: _round_percentage(float(np.mean(vec)))
            for key, vec in per_query_hits.items()
        }
        metrics_by_type = _compute_by_type_from_hits(
            per_query_hits, query_types, iou_thds, recall_topks, use_desc_type=use_desc_type, n_q=n_q
        )

    return {
        "task_type": "VCMR",
        "used_upstream": used_upstream,
        "total_queries": len(gt_list),
        "missing_queries": missing_queries,
        "metrics": metrics,
        "metrics_by_type": metrics_by_type,
        "per_query_hits": per_query_hits,
        "query_vid_names": query_vid_names,
    }


def _sanitize_upstream_by_type(raw_by_type: Mapping[str, Any], *, has_empty_type_group: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw_by_type.items():
        if k == "desc_type_ratio":
            out[k] = str(v)
        else:
            fv = float(v)
            out[k] = 0.0 if (has_empty_type_group and np.isnan(fv)) else fv
    return out


def _compute_by_type_from_hits(
    per_query_hits: Mapping[str, Sequence[int]],
    query_types: Sequence[str],
    iou_thds: Sequence[float],
    recall_topks: Sequence[int],
    *,
    use_desc_type: bool,
    n_q: int,
) -> dict[str, Any]:
    if not use_desc_type:
        return {}
    metrics_by_type: dict[str, Any] = {}
    q_arr = np.array(query_types, dtype=object)
    for q_t in ("v", "t", "vt"):
        t_mask = q_arr == q_t
        n_t = int(np.sum(t_mask))
        for thd in iou_thds:
            for k in recall_topks:
                vec = np.asarray(per_query_hits[f"{thd}-r{k}"], dtype=np.int64)
                val = (float(np.sum(vec & t_mask)) / float(n_t)) if n_t > 0 else 0.0
                metrics_by_type[f"{q_t}-{thd}-r{k}"] = _round_percentage(val)
    metrics_by_type["desc_type_ratio"] = "v {} t {} vt {}".format(
        *[_round_percentage(float(np.sum(q_arr == k_t)) / float(max(1, n_q))) for k_t in ("v", "t", "vt")]
    )
    return metrics_by_type


def evaluate_tvr_svmr(
    submission: Mapping[str, Any],
    ground_truth: Sequence[Mapping[str, Any]],
    *,
    iou_thds: Sequence[float] = (0.5, 0.7),
    recall_topks: Sequence[int] = (1, 5, 10, 100),
    max_pred_per_query: int = 100,
    use_upstream_if_available: bool = True,
    upstream_eval_path: Path | str | None = None,
    match_number: bool = True,
    use_desc_type: bool | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Drop-in SVMR evaluator using pinned upstream `TVRetrieval/standalone_eval/eval.py` (no `work.*` package import).

    Matches `eval_retrieval({"video2idx": ..., "SVMR": ...}, ground_truth, ...)` return schema:
    `{"SVMR": {...}, "SVMR_by_type": {...}}` with empty query-type groups sanitized to `0.0`.
    """
    gt_list = list(ground_truth)
    if not gt_list:
        raise ValueError("ground_truth must be non-empty")
    limit = int(max_pred_per_query)
    if limit < 0:
        raise ValueError("max_pred_per_query must be >= 0")

    raw_video2idx = {str(k): int(v) for k, v in submission["video2idx"].items()}
    idx2vid = {int(v): str(k) for k, v in raw_video2idx.items()}
    svmr_rows = list(submission["SVMR"])
    pred_by_did = {row["desc_id"]: row for row in svmr_rows}

    eval_gt = gt_list if match_number else [g for g in gt_list if g["desc_id"] in pred_by_did]
    if not eval_gt:
        raise ValueError("no matching ground_truth entries for SVMR submission")

    if use_desc_type is None:
        use_desc_type = all("type" in g for g in eval_gt)
    query_types = [str(g.get("type", "v")) for g in eval_gt]
    type_counts = {qt: sum(1 for t in query_types if t == qt) for qt in ("v", "t", "vt")} if use_desc_type else {}
    has_empty_type_group = bool(use_desc_type and any(c == 0 for c in type_counts.values()))

    missing_queries = sum(1 for g in eval_gt if g["desc_id"] not in pred_by_did)
    has_empty_pred_list = any(
        len(list(pred_by_did[g["desc_id"]].get("predictions", []))[:limit]) == 0
        for g in eval_gt
        if g["desc_id"] in pred_by_did
    )
    dummy_safe = (not has_empty_pred_list) or all(float(t) > 0.0 for t in iou_thds)
    dummy_idx = (max(raw_video2idx.values(), default=-1) + 1)

    if use_upstream_if_available and upstream_eval_available(upstream_eval_path) and missing_queries == 0 and dummy_safe:
        up_mod = _load_upstream_tvr_eval(upstream_eval_path)
        if not hasattr(np, "bool"):
            np.bool = bool  # type: ignore[attr-defined]
        up_preds = []
        for g in eval_gt:
            raw_item = pred_by_did[g["desc_id"]]
            raw_p = list(raw_item.get("predictions", []))[:limit]
            up_preds.append(
                {
                    "desc": str(raw_item.get("desc", g.get("desc", ""))),
                    "desc_id": g["desc_id"],
                    "predictions": raw_p if raw_p else [[dummy_idx, 0.0, 0.0, 0.0]],
                }
            )
        with warnings.catch_warnings():
            if has_empty_type_group:
                warnings.filterwarnings(
                    "ignore",
                    category=RuntimeWarning,
                    message=".*invalid value encountered in scalar divide.*",
                )
            up_metrics, up_by_type = up_mod.eval_by_task_type(
                up_preds,
                raw_video2idx,
                eval_gt,
                iou_thds=tuple(iou_thds),
                recall_topks=tuple(recall_topks),
                task_type="SVMR",
                max_pred_per_query=limit,
                match_number=match_number,
                verbose=verbose,
                use_desc_type=bool(use_desc_type),
            )
        result: dict[str, Any] = {"SVMR": {k: float(v) for k, v in up_metrics.items()}}
        if use_desc_type:
            result["SVMR_by_type"] = _sanitize_upstream_by_type(up_by_type, has_empty_type_group=has_empty_type_group)
        return result

    # Exact float32 SVMR fallback: filter to GT-video predictions BEFORE slicing [:k]
    per_query_hits: dict[str, list[int]] = {f"{thd}-r{k}": [] for thd in iou_thds for k in recall_topks}
    for g in eval_gt:
        gt_vid = str(g["vid_name"])
        raw_item = pred_by_did.get(g["desc_id"])
        raw_p = list(raw_item.get("predictions", []))[:limit] if raw_item is not None else []
        matched_preds = [
            [idx2vid.get(int(p[0]), "__MISSING__"), float(p[1]), float(p[2]), float(p[3]) if len(p) > 3 else 0.0]
            for p in raw_p
            if idx2vid.get(int(p[0])) == gt_vid
        ]
        ok_by_thd = _query_iou_corrects_float32(matched_preds, gt_vid, g["ts"], iou_thds)
        for thd in iou_thds:
            ok_vec = ok_by_thd[thd]
            for k in recall_topks:
                per_query_hits[f"{thd}-r{k}"].append(int(np.any(ok_vec[: int(k)])))

    result = {"SVMR": {key: _round_percentage(float(np.mean(vec))) for key, vec in per_query_hits.items()}}
    if use_desc_type:
        result["SVMR_by_type"] = _compute_by_type_from_hits(
            per_query_hits, query_types, iou_thds, recall_topks, use_desc_type=True, n_q=len(eval_gt)
        )
    return result


def paired_bootstrap_tvr_vcmr(
    hits_cand: Sequence[int],
    hits_base: Sequence[int],
    query_vid_names: Sequence[str],
    *,
    n_resamples: int = 10000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Video/episode-clustered paired bootstrap CI95 for TVR VCMR query-level hits."""
    if not (len(hits_cand) == len(hits_base) == len(query_vid_names)):
        raise ValueError("hits_cand, hits_base, and query_vid_names must share identical length")
    if not hits_cand:
        return {
            "n_videos": 0,
            "n_queries": 0,
            "delta_mean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci95_excludes_zero": False,
            "rescued": 0,
            "broken": 0,
        }

    by_v_c: dict[str, int] = {}
    by_v_b: dict[str, int] = {}
    by_v_n: dict[str, int] = {}
    for hc, hb, vn in zip(hits_cand, hits_base, query_vid_names):
        v = str(vn)
        by_v_c[v] = by_v_c.get(v, 0) + int(hc)
        by_v_b[v] = by_v_b.get(v, 0) + int(hb)
        by_v_n[v] = by_v_n.get(v, 0) + 1

    vids = sorted(by_v_n.keys())
    c_arr = np.array([by_v_c[v] for v in vids], dtype=np.float64)
    b_arr = np.array([by_v_b[v] for v in vids], dtype=np.float64)
    n_arr = np.array([by_v_n[v] for v in vids], dtype=np.float64)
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
        "n_queries": len(hits_cand),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "delta_mean": round(obs_delta, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "rescued": rescued,
        "broken": broken,
    }


def evaluate_svmr_dev_v4(
    model: Any,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vid2dur_idx: Mapping[str, Mapping[str, Any]],
    bank: Any,
    device: Any,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate Single-Video Moment Retrieval (SVMR) + v/t/vt breakdown on GT videos."""
    import torch

    from videntra.benchmarks.tvr.model_vcmr_v4 import decode_vcmr_v4_spans
    from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms
    from videntra.benchmarks.tvr_training import last_valid_lengths_cpu

    model.eval()
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    vmap = dev_vid2dur_idx["val"] if ("val" in dev_vid2dur_idx and isinstance(dev_vid2dur_idx["val"], Mapping)) else dev_vid2dur_idx
    dev_vid2idx = {vn: int(info[1] if isinstance(info, (list, tuple)) else info["idx"]) for vn, info in vmap.items()}
    dev_vid2dur = {vn: float(info[0] if isinstance(info, (list, tuple)) else info["duration"]) for vn, info in vmap.items()}
    sub_nz_by_vid = {
        vn: ((np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3) if sa.shape[0] > 0 else np.zeros((0,), dtype=bool))
        for vn, sa in bank.sub_feats.items()
    }

    q_order = sorted((min(100, int(bank.vis_feats[str(r["vid_name"])].shape[0])), i) for i, r in enumerate(dev_rows))
    preds_map: dict[int, dict[str, Any]] = {}
    with torch.inference_mode():
        for st in range(0, len(q_order), batch_size):
            sub_rows = [dev_rows[i] for _, i in q_order[st : st + batch_size]]
            bs = len(sub_rows)
            q_max = min(30, max(1, max(int(bank.query_feats[int(r["desc_id"])].shape[0]) for r in sub_rows)))
            t_max = min(100, max(1, max(int(bank.vis_feats[str(r["vid_name"])].shape[0]) for r in sub_rows)))

            qf_cpu = torch.zeros((bs, q_max, 768), dtype=in_dtype)
            qm_cpu = torch.zeros((bs, q_max), dtype=torch.bool)
            vf_cpu = torch.zeros((bs, 1, t_max, 4352), dtype=in_dtype)
            vm_cpu = torch.zeros((bs, 1, t_max), dtype=torch.bool)
            sf_cpu = torch.zeros((bs, 1, t_max, 768), dtype=in_dtype)
            sm_cpu = torch.zeros((bs, 1, t_max), dtype=torch.bool)

            for bi, r in enumerate(sub_rows):
                qa = bank.query_feats[int(r["desc_id"])]
                nq = min(int(qa.shape[0]), q_max)
                if nq > 0:
                    qf_cpu[bi, :nq] = torch.from_numpy(qa[:nq]).to(dtype=in_dtype)
                    qm_cpu[bi, :nq] = True
                vn = str(r["vid_name"])
                va = bank.vis_feats[vn]
                nv = min(int(va.shape[0]), t_max)
                if nv > 0:
                    vf_cpu[bi, 0, :nv] = torch.from_numpy(va[:nv]).to(dtype=in_dtype)
                    vm_cpu[bi, 0, :nv] = True
                sa = bank.sub_feats[vn]
                ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
                if ns > 0:
                    sf_cpu[bi, 0, :ns] = torch.from_numpy(sa[:ns]).to(dtype=in_dtype)
                    sm_cpu[bi, 0, :ns] = torch.from_numpy(sub_nz_by_vid[vn][:ns])

            lengths_cpu = {"fus": last_valid_lengths_cpu(vm_cpu | sm_cpu)}
            qf = qf_cpu.to(device, non_blocking=is_cuda)
            qm = qm_cpu.to(device, non_blocking=is_cuda)
            vf = vf_cpu.to(device, non_blocking=is_cuda)
            vm = vm_cpu.to(device, non_blocking=is_cuda)
            sf = sf_cpu.to(device, non_blocking=is_cuda)
            sm = sm_cpu.to(device, non_blocking=is_cuda)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                out = model(qf, qm, vf, vm, sf, sm, lengths_cpu=lengths_cpu, eval_only=True)
            fus = out["fus"]
            fmask = out["fus_mask"].reshape(bs, 1, t_max)
            for bi, r in enumerate(sub_rows):
                vn = str(r["vid_name"])
                cands = decode_vcmr_v4_spans(
                    b_st=fus["b_st"][bi : bi + 1],
                    b_ed=fus["b_ed"][bi : bi + 1],
                    delta_st=fus["delta_st"][bi : bi + 1],
                    delta_ed=fus["delta_ed"][bi : bi + 1],
                    valid_mask=fmask[bi],
                    vr_scores=np.array([1.0], dtype=np.float32),
                    vid_names=[vn],
                    vid_durs=[dev_vid2dur[vn]],
                    alpha_vr=0.0,
                    max_pred_l=model.max_pred_l,
                    per_video_top_m=100,
                )
                nms_kept = zero_starvation_per_video_nms(
                    cands, iou_thr=0.7, per_video_top_m=100, per_video_max_keep=100, max_after_nms=100
                )
                did_int = int(r["desc_id"])
                preds_map[did_int] = {
                    "desc_id": did_int,
                    "desc": str(r["desc"]),
                    "predictions": [[dev_vid2idx[p[0]], round(p[1], 3), round(p[2], 3), round(p[3], 5)] for p in nms_kept],
                }

    ordered = [preds_map[int(r["desc_id"])] for r in dev_rows]
    return evaluate_tvr_svmr({"video2idx": dev_vid2idx, "SVMR": ordered}, list(dev_rows), iou_thds=(0.5, 0.7), verbose=False)
