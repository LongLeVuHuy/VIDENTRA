"""Manifest loading and cross-manifest validation helpers for CLI commands."""
from __future__ import annotations

import json
from pathlib import Path

from videntra.contracts import validate


def load_manifest(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"kind", "revision", "records"}:
        raise ValueError("Manifest envelope must contain only kind, revision, records")
    if doc["kind"] not in ("media_asset", "dataset") or not isinstance(doc["revision"], str) or not doc["revision"]:
        raise ValueError("Invalid manifest kind/revision")
    if not isinstance(doc["records"], list) or not doc["records"]:
        raise ValueError("Manifest requires nonempty records")
    ids = []
    for record in doc["records"]:
        validate(doc["kind"], record)
        ids.append(record["video_id" if doc["kind"] == "media_asset" else "dataset_id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate manifest IDs")
    return doc


def validate_manifests(directory):
    paths = sorted(Path(directory).glob("*.json"))
    if not paths:
        raise ValueError("No manifests found")
    docs = [load_manifest(path) for path in paths]
    media_rows = [r for d in docs if d["kind"] == "media_asset" for r in d["records"]]
    media = {r["video_id"]: r for r in media_rows}
    if len(media) != len(media_rows):
        raise ValueError("Duplicate media identity across manifests")
    for doc in docs:
        if doc["kind"] == "dataset":
            for dataset in doc["records"]:
                if not set(dataset["media_ids"]) <= media.keys():
                    raise ValueError("Dataset refers to unavailable media records")
                for identity in dataset["media_ids"]:
                    member = media[identity]
                    if member["official_split"] != dataset["official_split"] or member["exposure"] != dataset["exposure"]:
                        raise ValueError("Dataset split/exposure differs from member")
    return docs
