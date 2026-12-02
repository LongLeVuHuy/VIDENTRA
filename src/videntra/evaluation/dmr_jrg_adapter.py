"""Zero-leakage adapter & inference helpers bridging X7J92/DMR-JRG to VIDENTRA's evaluator."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import pickle
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_DMR_JRG_SENTENCES = 8


def map_cell_indices_to_seconds(
    start_idx: int,
    end_idx: int,
    *,
    num_clips: int,
    duration_sec: float,
) -> tuple[float, float]:
    """Convert inclusive 2D grid cell `(start_idx, end_idx)` on `num_clips` to seconds `[start, end)`."""
    t_clips = max(1, int(num_clips))
    dur = max(0.0, float(duration_sec))
    if dur <= 0.0:
        return 0.0, 0.0
    s_i = max(0, min(t_clips - 1, int(start_idx)))
    e_i = max(s_i, min(t_clips - 1, int(end_idx)))
    s_sec = (float(s_i) / float(t_clips)) * dur
    e_sec = (float(e_i + 1) / float(t_clips)) * dur
    s_sec = max(0.0, min(dur, s_sec))
    e_sec = max(s_sec, min(dur, e_sec))
    return float(round(s_sec, 6)), float(round(e_sec, 6))


def extract_top1_span_seconds(
    score_map: np.ndarray,
    map_mask: np.ndarray | None,
    *,
    duration_sec: float,
) -> tuple[float, float, float]:
    """Pick highest-scoring valid upper-triangular cell from a `(T, T)` score map."""
    mat = np.asarray(score_map, dtype=np.float32)
    t_clips = int(mat.shape[-1])
    tri_mask = np.triu(np.ones((t_clips, t_clips), dtype=bool), k=0)
    if map_mask is not None:
        m = np.asarray(map_mask, dtype=np.float32) > 0.5
        if np.any(m & tri_mask):
            tri_mask = tri_mask & m
    masked = np.where(tri_mask, mat, -np.inf)
    flat_idx = int(np.argmax(masked))
    s_idx, e_idx = np.unravel_index(flat_idx, masked.shape)
    best_score = float(mat[s_idx, e_idx])
    s_sec, e_sec = map_cell_indices_to_seconds(
        int(s_idx), int(e_idx), num_clips=t_clips, duration_sec=duration_sec
    )
    return s_sec, e_sec, best_score


def chunk_clauses_for_dmr_jrg(
    clauses: Sequence[Mapping[str, Any]],
    *,
    max_sentences: int = MAX_DMR_JRG_SENTENCES,
) -> list[list[dict[str, Any]]]:
    """Split arbitrary-length clause sequence into contiguous chunks of at most `max_sentences`."""
    limit = max(1, int(max_sentences))
    items = [dict(c) for c in clauses]
    return [items[i : i + limit] for i in range(0, len(items), limit)]


def rank_gallery_by_similarity(
    sim_row: np.ndarray,
    gallery_video_ids: Sequence[str],
    *,
    valid_mask: np.ndarray | None = None,
    top_k: int = 20,
) -> list[tuple[str, float]]:
    """Rank gallery videos descending by cosine/dot similarity without touching gold labels."""
    scores = np.asarray(sim_row, dtype=np.float64).copy()
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        scores = np.where(vm, scores, -np.inf)
    k = max(1, min(int(top_k), len(gallery_video_ids)))
    order = np.argsort(-scores, kind="mergesort")
    ranked: list[tuple[str, float]] = []
    for idx in order[:k]:
        sc = float(scores[int(idx)])
        if not np.isfinite(sc):
            continue
        ranked.append((str(gallery_video_ids[int(idx)]), sc))
    return ranked


def build_dmr_jrg_prediction_entry(
    *,
    ranked_videos: Sequence[tuple[str, float]],
    spans_by_video: Mapping[str, Sequence[Mapping[str, Any]]],
    top_k_results_limit: int = 20,
) -> dict[str, Any]:
    """Format DMR-JRG outputs into VIDENTRA `evaluate_activitynet_full_chain` schema."""
    top_vids = [str(v) for v, _ in ranked_videos[:top_k_results_limit]]
    top_k_results: list[dict[str, Any]] = []
    for v, sc in ranked_videos[:top_k_results_limit]:
        vid_s = str(v)
        top_k_results.append(
            {
                "video_id": vid_s,
                "score": float(sc),
                "event_spans": [dict(sp) for sp in spans_by_video.get(vid_s, ())],
            }
        )
    return {
        "ranked_video_ids": top_vids,
        "top_k_results": top_k_results,
    }


def average_c3d_to_fixed_length(features: np.ndarray, num_sample_clips: int = 256) -> np.ndarray:
    """Match DMR-JRG `average_to_fixed_length` pooling of C3D `(T, D)` -> `(num_sample_clips, D)`."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((num_sample_clips, 500), dtype=np.float32)
    n_src = int(arr.shape[0])
    idxs = np.round(np.linspace(0, n_src, num_sample_clips + 1)).astype(np.int64)
    out = np.zeros((num_sample_clips, arr.shape[1]), dtype=np.float32)
    for i in range(num_sample_clips):
        s, e = int(idxs[i]), int(idxs[i + 1])
        if s < e:
            out[i] = arr[s:e].mean(axis=0)
        else:
            out[i] = arr[min(s, n_src - 1)]
    return out


class CleanVocabEncoder:
    """Sentence -> GloVe-300d + POS importance weights + vocab IDs without torchtext."""

    def __init__(self, vocab_pkl_path: Path, nltk_data_dir: Path | None = None) -> None:
        with open(vocab_pkl_path, "rb") as f:
            payload = pickle.load(f)
        self.counter: Counter[str] = payload["counter"]
        self.w2id: dict[str, int] = dict(payload["w2id"])
        self.id2vec: np.ndarray = np.asarray(payload["id2vec"], dtype=np.float32)
        self.keep_vocab: dict[str, int] = {}
        for idx, (w, _) in enumerate(self.counter.most_common(8000)):
            self.keep_vocab[str(w)] = idx
        self.unk_id = len(self.keep_vocab)

        import nltk

        if nltk_data_dir is not None and str(nltk_data_dir) not in nltk.data.path:
            nltk.data.path.insert(0, str(nltk_data_dir))
        self._nltk = nltk

    def encode_sentences(
        self, sentences: Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `K` sentences -> `(word_vectors, txt_mask, weights, ids)` aligned shapes."""
        vecs_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []
        weights_list: list[torch.Tensor] = []
        ids_list: list[torch.Tensor] = []

        for sent in sentences:
            words: list[str] = []
            w_weights: list[float] = []
            toks = self._nltk.tokenize.word_tokenize(str(sent or ""))
            for word, tag in self._nltk.pos_tag(toks):
                wl = word.lower()
                if wl in self.keep_vocab:
                    words.append(wl)
                    if ("NN" in tag) or ("VB" in tag) or ("JJ" in tag) or ("RB" in tag):
                        w_weights.append(2.0)
                    else:
                        w_weights.append(1.0)
            if not words:
                # Safe fallback for empty/OOV sentences instead of IndexError in upstream DenseActivityNet
                vecs = np.zeros((1, 300), dtype=np.float32)
                wids = np.asarray([self.unk_id], dtype=np.int64)
                wts = np.asarray([1.0], dtype=np.float32)
            else:
                # Include BOS-like first token matching DMR-JRG DenseActivityNet word_vectors length (L+1)
                emb_rows = [self.id2vec[self.w2id.get(words[0], self.w2id["<unk>"])]]
                emb_rows.extend(self.id2vec[self.w2id.get(w, self.w2id["<unk>"])] for w in words)
                vecs = np.asarray(emb_rows, dtype=np.float32)
                wids = np.asarray([self.keep_vocab[w] for w in words], dtype=np.int64)
                wts = np.asarray(w_weights, dtype=np.float32)

            vecs_list.append(torch.from_numpy(vecs))
            masks_list.append(torch.ones((vecs.shape[0], 1), dtype=torch.float32))
            weights_list.append(torch.from_numpy(wts).unsqueeze(1))
            ids_list.append(torch.from_numpy(wids).unsqueeze(1))

        from torch.nn.utils.rnn import pad_sequence

        wv_pad = pad_sequence(vecs_list, batch_first=True)
        tm_pad = pad_sequence(masks_list, batch_first=True)
        wt_pad = pad_sequence(weights_list, batch_first=True)
        id_pad = pad_sequence(ids_list, batch_first=True)
        return wv_pad, tm_pad, wt_pad, id_pad


def load_patched_dmr_jrg_tan(
    dmr_jrg_root: Path,
    cfg_path: Path,
    *,
    device: torch.device,
) -> tuple[nn.Module, Any]:
    """Import X7J92/DMR-JRG `TAN` with minimal module fixes (no global/per-forward layers)."""
    root_s = str(dmr_jrg_root.resolve())
    if root_s not in sys.path:
        sys.path.insert(0, root_s)

    from lib.core.config import config, update_config
    from lib.models import tan as tan_mod

    update_config(str(cfg_path))
    # Disable unused global `tan_mod.trans` allocation if imported on CPU/low-VRAM
    if hasattr(tan_mod, "trans"):
        tan_mod.trans = None
    from lib.models.transformer import DualTransformer

    model = tan_mod.TAN().to(device)
    if not hasattr(model, "trans"):
        model.trans = DualTransformer().to(device)
    if not hasattr(model, "fc"):
        model.fc = nn.Linear(500, 512).to(device)
    if not hasattr(model, "fc_comp"):
        model.fc_comp = nn.Linear(512, 8001).to(device)
    return model, config
