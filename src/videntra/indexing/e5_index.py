"""Shared E5 dense text index constants, encoding, and offline FAISS builder."""
from __future__ import annotations

import gc
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from videntra.config.paths import (
    DEFAULT_E5_FAISS_PATH,
    DEFAULT_E5_MANIFEST_PATH,
    DEFAULT_METADATA_DB_PATH,
    DEFAULT_PROCESSED_DIR,
)

E5_MODEL_ID = "intfloat/multilingual-e5-small"
E5_REVISION = os.environ.get("VIDENTRA_E5_REVISION", "c007d7ef6fd86656326059b28395a7a03a7c5846")
E5_EMBEDDING_DIM = 384


def load_text_rows(db_path: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ASRSegments and OCRObservations from metadata.db in deterministic order."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        asr_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT segment_id, video_id, start_ms, end_ms, raw_text
                FROM ASRSegments
                WHERE TRIM(COALESCE(raw_text, '')) != ''
                ORDER BY video_id, start_ms, segment_id
                """
            ).fetchall()
        ]
        ocr_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT observation_id, video_id, timestamp_ms, raw_text
                FROM OCRObservations
                WHERE TRIM(COALESCE(raw_text, '')) != ''
                ORDER BY video_id, timestamp_ms, observation_id
                """
            ).fetchall()
        ]
    finally:
        conn.close()
    return asr_rows, ocr_rows


def encode_e5_passages(
    texts: list[str],
    tokenizer: Any,
    model: Any,
    device: str = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    """Encode ASR/OCR passages into L2-normalized 384d float32 embeddings for E5."""
    import torch

    if not texts:
        return np.zeros((0, E5_EMBEDDING_DIM), dtype=np.float32)

    prefixed = [t if t.startswith("passage: ") else f"passage: {t}" for t in texts]
    chunks: list[np.ndarray] = []

    for st in range(0, len(prefixed), batch_size):
        batch = prefixed[st : st + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            hidden = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            emb = summed / counts
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
            chunks.append(emb.detach().cpu().numpy().astype(np.float32))

    return np.vstack(chunks)


def _atomic_write_bytes(target_path: Path, write_fn: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def build_canonical_e5_index(
    db_path: Path = DEFAULT_METADATA_DB_PATH,
    out_dir: Path = DEFAULT_PROCESSED_DIR,
    *,
    device: str = "auto",
    model_id: str = E5_MODEL_ID,
    revision: str = E5_REVISION,
    local_model_dir: Path = Path("models/text/multilingual-e5-small"),
) -> dict[str, Any]:
    """Build canonical E5 dense text FAISS index & manifest from corpus_metadata.db offline."""
    import faiss
    import torch

    from videntra.config.device import preferred_cuda_dtype, resolve_device

    asr_rows, ocr_rows = load_text_rows(db_path)
    entries: list[dict[str, Any]] = []
    texts: list[str] = []

    for seg in asr_rows:
        raw_txt = str(seg.get("raw_text", "")).strip()
        if not raw_txt:
            continue
        entries.append({
            "faiss_id": len(entries),
            "source_type": "asr",
            "item_id": seg.get("segment_id", ""),
            "video_id": seg.get("video_id", ""),
            "start_ms": int(seg.get("start_ms", 0)),
            "end_ms": int(seg.get("end_ms", 0)),
            "raw_text": raw_txt,
        })
        texts.append(raw_txt)

    for obs in ocr_rows:
        raw_txt = str(obs.get("raw_text", "")).strip()
        if not raw_txt:
            continue
        ts_ms = int(obs.get("timestamp_ms", 0))
        entries.append({
            "faiss_id": len(entries),
            "source_type": "ocr",
            "item_id": obs.get("observation_id", ""),
            "video_id": obs.get("video_id", ""),
            "start_ms": ts_ms,
            "end_ms": ts_ms,
            "raw_text": raw_txt,
        })
        texts.append(raw_txt)

    resolved_device = resolve_device(device, default="auto")
    index = faiss.IndexFlatIP(E5_EMBEDDING_DIM)
    if texts:
        from transformers import AutoModel, AutoTokenizer

        use_local_dir = model_id == E5_MODEL_ID and (local_model_dir / "config.json").is_file()
        if use_local_dir:
            tokenizer = AutoTokenizer.from_pretrained(str(local_model_dir), local_files_only=True)
            model = AutoModel.from_pretrained(str(local_model_dir), local_files_only=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
            model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True)

        target_dtype = preferred_cuda_dtype(resolved_device)
        try:
            model = model.to(device=resolved_device, dtype=target_dtype)
        except TypeError:
            model = model.to(resolved_device)
        model.eval()
        try:
            vectors = encode_e5_passages(texts, tokenizer=tokenizer, model=model, device=resolved_device)
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if vectors.shape[1] != E5_EMBEDDING_DIM:
            raise ValueError(f"Expected {E5_EMBEDDING_DIM}d E5 vectors, got {vectors.shape[1]}")
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    out_root = Path(out_dir)
    if out_root == DEFAULT_PROCESSED_DIR:
        faiss_path = DEFAULT_E5_FAISS_PATH
        manifest_path = DEFAULT_E5_MANIFEST_PATH
    else:
        faiss_path = out_root / "text_evidence" / "e5_ocr_asr_384d.faiss"
        manifest_path = out_root / "text_evidence" / "e5_ocr_asr_manifest.json"

    _atomic_write_bytes(faiss_path, lambda tmp: faiss.write_index(index, str(tmp)))
    _atomic_write_bytes(
        manifest_path,
        lambda tmp: tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"),
    )
    return {
        "index_path": str(faiss_path),
        "manifest_path": str(manifest_path),
        "device": resolved_device,
        "asr_count": len(asr_rows),
        "ocr_count": len(ocr_rows),
        "num_entries": len(entries),
        "ntotal": int(index.ntotal),
    }
