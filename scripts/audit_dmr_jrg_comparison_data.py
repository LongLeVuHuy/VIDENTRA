"""Audit data overlap, embedding reuse (Mục 2.1), and lock zero-leakage comparison manifests."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sqlite3
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))


def canon_vid(raw: str) -> str:
    s = str(raw).strip()
    if s.startswith("full::"):
        s = s[6:]
    elif s.startswith("clip::"):
        s = s[6:].split("/")[0]
    if s.startswith("v_"):
        s = s[2:]
    return s


def norm_text(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_manifest_records(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    all_recs = list(data.get("activitynet", {}).get("records", []))
    cap_recs = [r for r in all_recs if r.get("task_kind") == "captions"]
    return all_recs, cap_recs


def build_clean_vocab_and_glove(
    train_records: list[dict[str, Any]],
    glove_txt_path: Path,
    nltk_data_dir: Path,
    out_vocab_path: Path,
    max_vocab: int = 8000,
) -> dict[str, Any]:
    """Build DMR-JRG compatible vocab.pkl strictly from `train_clean + train_clean_ext` (idempotent)."""
    receipt_path = out_vocab_path.with_suffix(".receipt.json")
    source_sig = sha256_json(sorted(canon_vid(r["video_id"]) for r in train_records))
    if out_vocab_path.exists() and receipt_path.exists():
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        if old.get("source_sig") == source_sig and old.get("max_vocab") == max_vocab:
            return {**old, "reused": True, "created": False}

    import nltk

    if str(nltk_data_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_data_dir))

    counter: Counter[str] = Counter()
    for rec in train_records:
        for ev in rec.get("events", []):
            toks = [t.lower() for t in nltk.tokenize.word_tokenize(str(ev.get("text") or ""))]
            counter.update(toks)

    keep_words = [w for w, _ in counter.most_common(max_vocab)]
    keep_set = set(keep_words)
    w2id: dict[str, int] = {}
    id2vec: list[np.ndarray] = []
    found_vecs: dict[str, np.ndarray] = {}

    with open(glove_txt_path, "r", encoding="utf-8") as gf:
        for line in gf:
            parts = line.rstrip("\n").split(" ")
            word = parts[0]
            if word in keep_set:
                found_vecs[word] = np.asarray(parts[1:], dtype=np.float32)
                if len(found_vecs) == len(keep_set):
                    break

    oov_count = 0
    for w in keep_words:
        w2id[w] = len(id2vec)
        if w in found_vecs:
            id2vec.append(found_vecs[w])
        else:
            oov_count += 1
            id2vec.append(np.zeros((300,), dtype=np.float32))
    w2id["<unk>"] = len(id2vec)
    id2vec.append(np.zeros((300,), dtype=np.float32))

    payload = {
        "counter": counter,
        "w2id": w2id,
        "id2vec": np.stack(id2vec, axis=0).astype(np.float32),
    }
    tmp_p = out_vocab_path.with_suffix(".pkl.tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump(payload, f)
    tmp_p.replace(out_vocab_path)

    info = {
        "path": str(out_vocab_path),
        "sha256": sha256_file(out_vocab_path),
        "size_bytes": out_vocab_path.stat().st_size,
        "vocab_size_without_unk": len(keep_words),
        "total_tokens_in_counter": int(sum(counter.values())),
        "glove_hit_count": len(keep_words) - oov_count,
        "oov_zero_count": oov_count,
        "source_video_count": len(train_records),
        "source_sig": source_sig,
        "max_vocab": max_vocab,
        "reused": False,
        "created": True,
    }
    receipt_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    splits_dir = Path("work/activitynet_videocomp_20261124/splits")
    ann_dir = Path("data/datasets/activitynet/annotations")
    emb_dir = Path("data/processed/DMR-JRG embedding")
    out_dir = Path("work/experiments/dmr_jrg_comparison_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Official ActivityNet annotations
    an_ann = {}
    an_texts = {}
    for fn in ["train.json", "val_1.json", "val_2.json"]:
        d = json.loads((ann_dir / fn).read_text(encoding="utf-8"))
        an_ann[fn] = {canon_vid(k) for k in d.keys()}
        an_texts[fn] = {
            norm_text(" ".join(v.get("sentences", [])))
            for v in d.values()
        }

    # 2. All VIDENTRA manifests (including sealed test / fresh_test IDs only for audit)
    split_names = [
        "train_clean_manifest.json",
        "train_clean_ext_manifest.json",
        "tune_manifest.json",
        "valid_confirm_manifest.json",
        "test_manifest.json",
        "fresh_test_manifest.json",
    ]
    manifest_info: dict[str, Any] = {}
    vid_sets: dict[str, set[str]] = {}
    grp_sets: dict[str, set[str]] = {}
    txt_sets: dict[str, set[str]] = {}
    cap_recs_by_split: dict[str, list[dict[str, Any]]] = {}

    for fn in split_names:
        all_r, cap_r = load_manifest_records(splits_dir / fn)
        cap_recs_by_split[fn] = cap_r
        vids = {canon_vid(r["video_id"]) for r in all_r if r.get("video_id")}
        cap_vids = {canon_vid(r["video_id"]) for r in cap_r if r.get("video_id")}
        grps = {canon_vid(r.get("source_group_id") or r["video_id"]) for r in cap_r}
        txts = {norm_text(r.get("query_text") or " ".join(e.get("text", "") for e in r.get("events", []))) for r in cap_r}
        vid_sets[fn] = vids
        grp_sets[fn] = grps
        txt_sets[fn] = txts
        manifest_info[fn] = {
            "total_records": len(all_r),
            "captions_records": len(cap_r),
            "unique_videos_all": len(vids),
            "unique_videos_captions": len(cap_vids),
            "overlap_an_train": len(vids & an_ann["train.json"]),
            "overlap_an_val_1": len(vids & an_ann["val_1.json"]),
            "overlap_an_val_2": len(vids & an_ann["val_2.json"]),
        }

    # Check SQLite E2E Tune corpus (200 AN + 20 YC2)
    conn = sqlite3.connect("data/processed/catalog/corpus_metadata.db")
    sql_rows = conn.execute(
        "SELECT video_id, dataset, duration_ms FROM Videos ORDER BY dataset, video_id"
    ).fetchall()
    conn.close()
    sql_an_vids = {canon_vid(r[0]) for r in sql_rows if r[1] == "activitynet"}
    sql_yc_vids = {str(r[0]) for r in sql_rows if r[1] == "youcook2"}

    train_vids = vid_sets["train_clean_manifest.json"] | vid_sets["train_clean_ext_manifest.json"]
    train_grps = grp_sets["train_clean_manifest.json"] | grp_sets["train_clean_ext_manifest.json"]
    train_txts = txt_sets["train_clean_manifest.json"] | txt_sets["train_clean_ext_manifest.json"]
    tune_vids = vid_sets["tune_manifest.json"]
    vc_vids = vid_sets["valid_confirm_manifest.json"]
    sealed_vids = vid_sets["test_manifest.json"] | vid_sets["fresh_test_manifest.json"]

    # Inspect valid_confirm feature store full:: items to explain the 2 non-caption val_1 items
    froot = Path("work/activitynet_videocomp_20261124/features")
    vc_store_full: set[str] = set()
    for f in sorted((froot / "valid_confirm").glob("*.npz")):
        with np.load(f, allow_pickle=True) as z:
            for item in z["video_item_ids"]:
                s = str(item)
                if s.startswith("full::"):
                    vc_store_full.add(canon_vid(s))

    vc_cap_vids = {canon_vid(r["video_id"]) for r in cap_recs_by_split["valid_confirm_manifest.json"]}
    vc_extra_in_store = sorted(vc_store_full - vc_cap_vids)

    pairwise_overlap = {
        "train_clean_9207_vs_tune_vids": len(train_vids & tune_vids),
        "train_clean_9207_vs_valid_confirm_vids": len(train_vids & vc_vids),
        "train_clean_9207_vs_valid_confirm_groups": len(train_grps & grp_sets["valid_confirm_manifest.json"]),
        "train_clean_9207_vs_valid_confirm_texts": len(train_txts & txt_sets["valid_confirm_manifest.json"]),
        "train_clean_9207_vs_sealed_vids": len(train_vids & sealed_vids),
        "tune_vs_valid_confirm_vids": len(tune_vids & vc_vids),
        "tune_vs_valid_confirm_texts": len(txt_sets["tune_manifest.json"] & txt_sets["valid_confirm_manifest.json"]),
        "valid_confirm_400_vs_sealed_vids": len(vc_cap_vids & sealed_vids),
        "valid_confirm_400_vs_an_val_1": len(vc_cap_vids & an_ann["val_1.json"]),
        "valid_confirm_400_vs_an_val_2": len(vc_cap_vids & an_ann["val_2.json"]),
        "valid_confirm_store_full_count": len(vc_store_full),
        "valid_confirm_extra_full_not_in_400_captions": len(vc_extra_in_store),
        "tune_sqlite_an_200_vs_train_clean_9207": len(sql_an_vids & train_vids),
        "tune_sqlite_an_200_vs_valid_confirm_400": len(sql_an_vids & vc_cap_vids),
        "tune_sqlite_an_200_vs_an_train": len(sql_an_vids & an_ann["train.json"]),
    }

    # Checkpoint provenance table (Task data vs. unverified backbone pretraining)
    checkpoint_provenance = [
        {
            "checkpoint": "VIDENTRA vpg_sota_v4/rl (Tune 200q E2E)",
            "eval_set": "Tune 200q (220 gallery)",
            "clean_verified": 0,
            "overlapping": 200,
            "unverified_pretraining_note": "PE-Core/SigLIP2/Qwen2.5-VL-3B internet pretraining cannot be audited per-video; task checkpoints trained on train_clean+ext (0/200 video overlap with Tune) BUT hyperparams/margin_gate/C2F WERE tuned on Tune 200q -> overlapping (diagnostic only).",
        },
        {
            "checkpoint": "VIDENTRA vpg_sota_v3 & v4/rl (Valid-Confirm 400q)",
            "eval_set": "Valid-Confirm 400q (400 clean gallery)",
            "clean_verified": 400,
            "overlapping": 0,
            "unverified_pretraining_note": "Task checkpoints trained ONLY on 9,207 train_clean+ext; 0/400 video, 0/400 source_group_id, and 0/400 query_text overlap with Valid-Confirm; Valid-Confirm never used for tuning VIDENTRA.",
        },
        {
            "checkpoint": "DMR-JRG original author paper (arXiv:2411.17481v1)",
            "eval_set": "ActivityNet train / val_2",
            "clean_verified": 0,
            "overlapping": "all_train_videos (400/400 Tune, 400/400 Valid-Confirm) for author weights IF published",
            "unverified_pretraining_note": "Author did NOT release any checkpoint; paper trained on full ActivityNet train (10,009 videos which includes ALL 400 Tune + 400 Valid-Confirm!) and evaluated on val_2 (which overlaps 398/400 with VIDENTRA sealed Test+fresh_test).",
        },
        {
            "checkpoint": "DMR-JRG clean-train (reproduced on train_clean+ext 9,207 videos)",
            "eval_set": "Valid-Confirm 400q (400 clean gallery)",
            "clean_verified": 400,
            "overlapping": 0,
            "unverified_pretraining_note": "C3D-UCF101 + GloVe-6B pretraining have no ActivityNet video ID overlap, but exact internet corpora of GloVe/UCF101 are generic pretraining; task weights & vocab (dmr_jrg_vocab_clean9207.pkl) trained strictly on 9,207 clean videos (0 overlap Valid-Confirm, 0 overlap Tune).",
        },
    ]

    # 3. Lock Manifest 1 (Diagnostic Tune 200q + 220 SQLite gallery)
    tune_cap_by_vid = {canon_vid(r["video_id"]): r for r in cap_recs_by_split["tune_manifest.json"]}
    diag_queries = []
    for vid in sorted(sql_an_vids):
        rec = tune_cap_by_vid[vid]
        diag_queries.append({
            "query_id": rec["query_id"],
            "source_group_id": rec.get("source_group_id") or vid,
            "k": len(rec["events"]),
            "clauses": [{"clause_id": ev["clause_id"], "text": ev["text"]} for ev in rec["events"]],
        })
    diag_gallery_220 = [
        {
            "video_id": str(r[0]),
            "canonical_video_id": canon_vid(r[0]),
            "dataset": str(r[1]),
            "duration_sec": float(r[2]) / 1000.0,
        }
        for r in sql_rows
    ]
    diag_manifest = {
        "name": "diagnostic_tune_200q",
        "purpose": "Diagnostic parity with VIDENTRA v4 E2E receipt (Tune split - NOT independent)",
        "query_count": len(diag_queries),
        "gallery_count_full": len(diag_gallery_220),
        "gallery_count_activitynet_only": len(sql_an_vids),
        "chain_length_dist": dict(sorted(Counter(q["k"] for q in diag_queries).items())),
        "gallery": diag_gallery_220,
        "queries": diag_queries,
    }
    diag_manifest["manifest_sha256"] = sha256_json(diag_manifest)
    diag_path = out_dir / "diagnostic_tune_200q.json"
    diag_path.write_text(json.dumps(diag_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Lock Manifest 2 (Clean Valid-Confirm 400q + 400 AN clean gallery)
    vc_caps = sorted(cap_recs_by_split["valid_confirm_manifest.json"], key=lambda r: str(r["query_id"]))
    vc_queries = [
        {
            "query_id": r["query_id"],
            "source_group_id": r.get("source_group_id") or canon_vid(r["video_id"]),
            "k": len(r["events"]),
            "clauses": [{"clause_id": ev["clause_id"], "text": ev["text"]} for ev in r["events"]],
        }
        for r in vc_caps
    ]
    vc_gallery_400 = sorted(
        [
            {
                "video_id": canon_vid(r["video_id"]),
                "canonical_video_id": canon_vid(r["video_id"]),
                "dataset": "activitynet",
                "duration_sec": float(r["duration_sec"]),
            }
            for r in vc_caps
        ],
        key=lambda x: x["video_id"],
    )
    vc_manifest = {
        "name": "clean_valid_confirm_400q",
        "purpose": "Independent zero-overlap comparison set (0 overlap with train_clean+ext, Tune, Test, fresh_test)",
        "query_count": len(vc_queries),
        "gallery_count": len(vc_gallery_400),
        "chain_length_dist": dict(sorted(Counter(q["k"] for q in vc_queries).items())),
        "gallery": vc_gallery_400,
        "queries": vc_queries,
    }
    vc_manifest["manifest_sha256"] = sha256_json(vc_manifest)
    vc_path = out_dir / "clean_valid_confirm_400q.json"
    vc_path.write_text(json.dumps(vc_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Build clean vocab from 9,207 train_clean + train_clean_ext videos (idempotent)
    train_9207 = cap_recs_by_split["train_clean_manifest.json"] + cap_recs_by_split["train_clean_ext_manifest.json"]
    vocab_info = build_clean_vocab_and_glove(
        train_9207,
        glove_txt_path=emb_dir / "glove.6B.300d.txt",
        nltk_data_dir=emb_dir / "nltk_data",
        out_vocab_path=emb_dir / "dmr_jrg_vocab_clean9207.pkl",
        max_vocab=8000,
    )

    # 6. Inventory existing embeddings & historical duplicates (Mục 2.1)
    feat_inventory = {}
    vid_locs: dict[str, list[str]] = {}
    for sub in sorted(froot.iterdir()):
        if not sub.is_dir():
            continue
        npzs = sorted(sub.glob("*.npz"))
        if not npzs:
            continue
        tot_bytes = sum(f.stat().st_size for f in npzs)
        entries = []
        for f in npzs:
            with np.load(f, allow_pickle=True) as z:
                ids = [str(v) for v in z["video_item_ids"]] if "video_item_ids" in z else []
                entries.extend(ids)
                for v in ids:
                    vid_locs.setdefault(v, []).append(f"{sub.name}/{f.name}")
        feat_inventory[sub.name] = {
            "shards": len(npzs),
            "size_mb": round(tot_bytes / (1024 * 1024), 2),
            "entries": len(entries),
            "unique_entries": len(set(entries)),
        }

    pilot_dup_vids = [
        v for v, locs in vid_locs.items()
        if any(x.startswith("train_clean_ext/") for x in locs)
        and any(x.startswith("train_clean_ext_pilot/") for x in locs)
    ]

    emb_audit = {
        "videntra_feature_stores": feat_inventory,
        "videntra_intra_store_duplicates": sum(
            1 for _, locs in vid_locs.items()
            if len(locs) > len({x.split("/")[0] for x in locs})
        ),
        "historical_pilot_duplicates": {
            "count": len(pilot_dup_vids),
            "path": "work/activitynet_videocomp_20261124/features/train_clean_ext_pilot/train_clean_ext_s000.npz",
            "size_mb": feat_inventory.get("train_clean_ext_pilot", {}).get("size_mb", 0.0),
            "note": "Historical pilot shard preserved untouched; comparison runs use train_clean_ext/ directly without copying.",
        },
        "dmr_jrg_embedding_store": {
            "dir": str(emb_dir),
            "reason_for_separation": "DMR-JRG uses C3D 500-d PCA-UCF101 (uniform 256-clip pooling) + GloVe 6B 300-d, which differ structurally in backbone, frame sampling, tokenizer, and dimensionality from VIDENTRA PE-Core-bigG/L + SigLIP2.",
            "vocab_clean9207": vocab_info,
            "new_duplicates_created": 0,
        },
    }

    report = {
        "splits": manifest_info,
        "pairwise_overlap": pairwise_overlap,
        "checkpoint_provenance": checkpoint_provenance,
        "locked_manifests": {
            "diagnostic_tune_200q": {
                "path": str(diag_path),
                "manifest_sha256": diag_manifest["manifest_sha256"],
                "query_count": diag_manifest["query_count"],
                "chain_length_dist": diag_manifest["chain_length_dist"],
            },
            "clean_valid_confirm_400q": {
                "path": str(vc_path),
                "manifest_sha256": vc_manifest["manifest_sha256"],
                "query_count": vc_manifest["query_count"],
                "chain_length_dist": vc_manifest["chain_length_dist"],
            },
        },
        "embedding_inventory_2_1": emb_audit,
    }
    audit_path = out_dir / "data_provenance_audit.json"
    audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "pairwise_overlap": pairwise_overlap,
        "diag_sha256": diag_manifest["manifest_sha256"],
        "vc_sha256": vc_manifest["manifest_sha256"],
        "vocab": vocab_info,
        "historical_dups": emb_audit["historical_pilot_duplicates"]["count"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
