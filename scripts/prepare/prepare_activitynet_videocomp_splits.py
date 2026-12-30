"""CPU-only deterministic 40/40/20 source-disjoint split lock for ActivityNet Captions & VideoComp."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from videntra.evaluation.split_lock import (
    DEFAULT_SPLIT_SEED,
    _deterministic_group_rank,
    _sha256_json,
    assign_source_disjoint_splits,
    build_source_group_catalog,
    normalize_source_key,
)


def _load_json_records(path: Path | None, *, default_domain: str, default_kind: str) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            r = dict(item)
            r.setdefault("domain", default_domain)
            r.setdefault("task_kind", default_kind)
            r.setdefault("query_id", str(r.get("key") or f"{default_domain}_{idx}"))
            out.append(r)
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if not isinstance(v, dict):
                continue
            r = dict(v)
            r.setdefault("video_id", str(k))
            r.setdefault("domain", default_domain)
            r.setdefault("task_kind", default_kind)
            r.setdefault("query_id", str(r.get("key") or k))
            out.append(r)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lock 40/40/20 source-disjoint ActivityNet & VideoComp splits.")
    parser.add_argument("--activitynet-captions", type=Path, default=None)
    parser.add_argument("--activitynet-comp", type=Path, default=None)
    parser.add_argument("--youcook2-comp", type=Path, default=None)
    parser.add_argument("--media-hashes", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--max-groups-per-domain", type=int, default=2000)
    parser.add_argument("--annotation-version", type=str, default="v1")
    args = parser.parse_args(list(argv) if argv is not None else None)

    records: list[dict[str, Any]] = []
    records.extend(
        _load_json_records(args.activitynet_captions, default_domain="activitynet", default_kind="captions")
    )
    records.extend(
        _load_json_records(args.activitynet_comp, default_domain="activitynet", default_kind="videocomp")
    )
    records.extend(
        _load_json_records(args.youcook2_comp, default_domain="youcook2", default_kind="videocomp")
    )

    hashes: dict[str, str] | None = None
    if args.media_hashes is not None and args.media_hashes.is_file():
        hashes = json.loads(args.media_hashes.read_text(encoding="utf-8"))

    bundle = assign_source_disjoint_splits(
        records,
        seed=args.seed,
        max_groups_per_domain=args.max_groups_per_domain,
        annotation_version=args.annotation_version,
        file_sha256_by_video_id=hashes,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for sname, manifest in bundle["splits"].items():
        (args.output_dir / f"{sname}_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    summary = {k: v for k, v in bundle.items() if k != "splits"}
    (args.output_dir / "split_lock_receipt.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
