"""Shared benchmark/tune workload loaders with explicit paths and zero heavy imports."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


DEFAULT_AVC_PILOT_EVAL_FILE = Path(
    "data/raw/avc/provenance/data/processed/avc_1.8m/manifests/pilot_queries_eval_only.json"
)


def load_tune200_workload(
    manifest_path: Path | str,
    ids_path: Path | str,
    *,
    expected_count: int | None = 200,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load the frozen Tune captions subset selected by ``ids_path``.

    Raises ``FileNotFoundError`` when either input file is missing and
    ``ValueError`` if ``expected_count`` is set and matched queries differ.
    """
    m_path = Path(manifest_path)
    i_path = Path(ids_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Tune manifest not found: {m_path}")
    if not i_path.is_file():
        raise FileNotFoundError(f"Tune query IDs file not found: {i_path}")

    ids = set(json.loads(i_path.read_text(encoding="utf-8"))["preds"])
    records = json.loads(m_path.read_text(encoding="utf-8"))["activitynet"]["records"]
    queries = [q for q in records if q.get("task_kind") == "captions" and q.get("query_id") in ids]
    matched_ids = {q["query_id"] for q in queries}
    if expected_count is not None and (len(queries) != expected_count or matched_ids != ids):
        raise ValueError(
            f"Expected {expected_count} Tune queries matching {len(ids)} IDs, "
            f"got {len(queries)} queries ({len(matched_ids)} unique)."
        )
    texts = {str(q["query_id"]): str(q["query_text"]) for q in queries}
    return queries, texts


def load_tune_queries(
    split_manifest: Path | str,
    indexed_vids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ActivityNet captions and deduplicated YouCook2 queries from a split manifest."""
    m_path = Path(split_manifest)
    if not m_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {m_path}")
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    an_captions: list[dict[str, Any]] = []
    for r in doc.get("activitynet", {}).get("records", []):
        if r.get("task_kind") == "captions" and (
            indexed_vids is None or str(r.get("video_id")) in indexed_vids
        ):
            an_captions.append(r)

    yc2_seen: set[str] = set()
    yc2_queries: list[dict[str, Any]] = []
    for r in doc.get("youcook2", {}).get("records", []):
        vid = str(r.get("video_id"))
        if (indexed_vids is None or vid in indexed_vids) and vid not in yc2_seen and r.get("positive_text"):
            yc2_seen.add(vid)
            yc2_queries.append({
                "query_id": r["query_id"],
                "video_id": vid,
                "query_text": r["positive_text"],
                "source_group_id": r.get("source_group_id", vid),
            })
    return an_captions, yc2_queries


def load_validation_queries(
    val_dir: Path | str,
    indexed_videos: set[str],
    max_msrvtt: int | None = 100,
    *,
    pilot_file: Path | str | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load validation queries (QVHighlights, AVC, MSR-VTT) filtered to indexed videos.

    Evaluation labels (target_videos/target_windows) are attached solely for
    evaluator callers; runtime retrieval modules must never consume them.
    """
    v_dir = Path(val_dir)
    queries: list[dict[str, Any]] = []

    qvh_file = v_dir / "qvhighlights" / "highlight_val_release.jsonl"
    if qvh_file.exists():
        with qvh_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("vid") in indexed_videos:
                        queries.append({
                            "dataset": "qvhighlights",
                            "query_id": f"qvh_{item['qid']}",
                            "query_text": item["query"],
                            "target_videos": [item["vid"]],
                            "target_windows": item.get("relevant_windows", []),
                        })

    avc_file = v_dir / "avc" / "candidate_plan_inference.json"
    p_file = Path(pilot_file) if pilot_file is not None else DEFAULT_AVC_PILOT_EVAL_FILE
    pilot_targets: dict[str, str] = {}
    if p_file.exists():
        with p_file.open("r", encoding="utf-8") as pf:
            for p_item in json.load(pf):
                pilot_targets[p_item["query_id"]] = p_item["known_target_window_id"]

    if avc_file.exists():
        with avc_file.open("r", encoding="utf-8") as f:
            avc_data = json.load(f)
            unlabeled = 0
            for item in avc_data.get("queries", []):
                target_vid = pilot_targets.get(item["query_id"])
                if not target_vid:
                    unlabeled += 1
                    continue
                valid_cands = [c for c in item.get("candidate_ids", []) if c in indexed_videos]
                if valid_cands and target_vid in indexed_videos:
                    queries.append({
                        "dataset": "avc",
                        "query_id": f"avc_{item['query_id']}",
                        "query_text": item["query_text"],
                        "target_videos": [target_vid],
                        "target_windows": [],
                    })
            if unlabeled:
                print(f"AVC unlabeled queries excluded: {unlabeled}")

    msr_file = v_dir / "msrvtt" / "test_videodatainfo.json"
    if msr_file.exists():
        with msr_file.open("r", encoding="utf-8") as f:
            msr_data = json.load(f)
            sentences = msr_data.get("sentences", [])
            valid_sentences = [s for s in sentences if s.get("video_id") in indexed_videos]

            by_vid: dict[str, dict[str, Any]] = {}
            for s in valid_sentences:
                vid = s["video_id"]
                if vid not in by_vid:
                    by_vid[vid] = s

            sample_sentences = list(by_vid.values())
            rng = random.Random(seed)
            rng.shuffle(sample_sentences)
            if max_msrvtt is not None and max_msrvtt > 0:
                sample_sentences = sample_sentences[:max_msrvtt]

            for s in sample_sentences:
                queries.append({
                    "dataset": "msrvtt",
                    "query_id": f"msr_{s.get('sen_id', s['video_id'])}",
                    "query_text": s["caption"],
                    "target_videos": [s["video_id"]],
                    "target_windows": [],
                })

    return queries
