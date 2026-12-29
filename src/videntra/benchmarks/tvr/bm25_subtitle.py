"""Official TVR subtitle two-field BM25 (Dialogue + Speaker) and rank/adaptive fusion.

Zero external models: strictly indexes `tvqa_preprocessed_subtitles.jsonl` restricted
to the active gallery `video_ids` (never reads or leaks outside videos).
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SPEAKER_RE = re.compile(r"^\s*([A-Za-z][^:]{0,59}?)\s*:\s*(.*)$")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "i", "in",
    "is", "it", "its", "my", "no", "not", "of", "on", "or", "our",
    "she", "so", "that", "the", "their", "them", "they", "this", "to",
    "was", "we", "were", "what", "who", "with", "you", "your",
})


def _tokenize_unigrams(text: str, *, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        filtered = [t for t in toks if t not in _STOPWORDS]
        return filtered if filtered else toks
    return toks


def _extract_dialogue_and_speaker_tokens(
    sub_entries: Sequence[Mapping[str, Any]],
    *,
    include_bigrams: bool = False,
) -> tuple[list[str], list[str]]:
    diag_toks: list[str] = []
    spk_toks: list[str] = []
    for entry in sub_entries:
        raw = str(entry.get("text", "")).strip()
        if not raw:
            continue
        m = _SPEAKER_RE.match(raw)
        if m:
            speaker_raw = m.group(1).strip()
            body_raw = m.group(2).strip()
            s_toks = _tokenize_unigrams(speaker_raw, drop_stopwords=True)
            spk_toks.extend(s_toks)
            unigrams = _tokenize_unigrams(f"{speaker_raw} {body_raw}", drop_stopwords=True)
        else:
            unigrams = _tokenize_unigrams(raw, drop_stopwords=True)
        diag_toks.extend(unigrams)
        if include_bigrams:
            for i in range(len(unigrams) - 1):
                diag_toks.append(f"{unigrams[i]}_{unigrams[i + 1]}")
    return diag_toks, spk_toks


def _build_bm25_csr(
    docs_tokens: Sequence[list[str]],
    *,
    canonical_order: Sequence[int],
    k1: float,
    b: float,
) -> tuple[sparse.csr_matrix, dict[str, int]]:
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return sparse.csr_matrix((0, 0), dtype=np.float32), {}

    df: Counter[str] = Counter()
    lengths = np.zeros((n_docs,), dtype=np.float64)
    doc_counters: list[Counter[str]] = [Counter() for _ in range(n_docs)]
    for i in canonical_order:
        toks = docs_tokens[i]
        lengths[i] = float(len(toks))
        c = Counter(toks)
        doc_counters[i] = c
        df.update(c.keys())

    # Canonical sorted vocabulary guarantees invariance to video_ids permutation
    vocab = {term: tidx for tidx, term in enumerate(sorted(df.keys()))}
    n_vocab = len(vocab)
    if n_vocab == 0:
        return sparse.csr_matrix((n_docs, 0), dtype=np.float32), vocab

    avgdl = max(1.0, float(np.mean(lengths)))
    idf = np.empty((n_vocab,), dtype=np.float64)
    for term, tidx in vocab.items():
        df_t = df[term]
        idf[tidx] = math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for doc_i, cnt in enumerate(doc_counters):
        if not cnt:
            continue
        dl_norm = 1.0 - b + b * (lengths[doc_i] / avgdl)
        for term, tf in cnt.items():
            tidx = vocab[term]
            w = idf[tidx] * (tf * (k1 + 1.0)) / (tf + k1 * dl_norm)
            rows.append(doc_i)
            cols.append(tidx)
            vals.append(float(w))

    mat = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
        shape=(n_docs, n_vocab),
        dtype=np.float32,
    )
    return mat, vocab


def _encode_queries_csr(
    queries: Sequence[str],
    vocab: Mapping[str, int],
    *,
    include_bigrams: bool,
) -> sparse.csr_matrix:
    n_q = len(queries)
    n_v = len(vocab)
    if n_q == 0 or n_v == 0:
        return sparse.csr_matrix((n_q, n_v), dtype=np.float32)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for qi, q in enumerate(queries):
        toks = _tokenize_unigrams(q, drop_stopwords=True)
        q_terms = list(toks)
        if include_bigrams:
            for i in range(len(toks) - 1):
                q_terms.append(f"{toks[i]}_{toks[i + 1]}")
        cnt = Counter(t for t in q_terms if t in vocab)
        for term, tf in cnt.items():
            rows.append(qi)
            cols.append(vocab[term])
            vals.append(float(tf))

    return sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
        shape=(n_q, n_v),
        dtype=np.float32,
    )


class SubtitleBM25Index:
    """Two-field (Dialogue + Speaker/Entity) BM25 index strictly bounded to gallery `video_ids`."""

    def __init__(
        self,
        video_ids: Sequence[str],
        subtitles_by_vid: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        k1_diag: float = 1.5,
        b_diag: float = 0.75,
        k1_spk: float = 1.2,
        b_spk: float = 0.5,
        w_speaker: float = 0.4,
        include_bigrams: bool = False,
    ) -> None:
        # Preserve caller column order while computing corpus stats in canonical order
        seen: set[str] = set()
        clean_vids: list[str] = []
        for vn in video_ids:
            v_str = str(vn)
            if v_str not in seen:
                seen.add(v_str)
                clean_vids.append(v_str)

        self.video_ids: list[str] = clean_vids
        self.w_speaker = float(w_speaker)
        self.include_bigrams = bool(include_bigrams)

        diag_docs: list[list[str]] = []
        spk_docs: list[list[str]] = []
        for vn in self.video_ids:
            dt, st = _extract_dialogue_and_speaker_tokens(
                subtitles_by_vid.get(vn, ()), include_bigrams=self.include_bigrams
            )
            diag_docs.append(dt)
            spk_docs.append(st)

        canonical_order = sorted(range(len(self.video_ids)), key=lambda i: self.video_ids[i])
        self._diag_mat, self._diag_vocab = _build_bm25_csr(
            diag_docs, canonical_order=canonical_order, k1=float(k1_diag), b=float(b_diag)
        )
        self._spk_mat, self._spk_vocab = _build_bm25_csr(
            spk_docs, canonical_order=canonical_order, k1=float(k1_spk), b=float(b_spk)
        )

    @classmethod
    def from_jsonl(
        cls,
        subtitle_jsonl: Path,
        video_ids: Sequence[str],
        **kwargs: Any,
    ) -> "SubtitleBM25Index":
        """Load ONLY subtitle records belonging to `video_ids` (zero leakage outside gallery)."""
        allowed = {str(v) for v in video_ids}
        subtitles_by_vid: dict[str, list[Mapping[str, Any]]] = {}
        with open(subtitle_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                vn = str(rec["vid_name"])
                if vn in allowed:
                    subtitles_by_vid[vn] = list(rec.get("sub", ()))
        return cls(video_ids=video_ids, subtitles_by_vid=subtitles_by_vid, **kwargs)

    def score_queries(self, queries: Sequence[str], *, batch_size: int = 2048) -> np.ndarray:
        """Compute `(N_q, N_v)` BM25 relevance score matrix on CPU."""
        n_q = len(queries)
        n_v = len(self.video_ids)
        out = np.zeros((n_q, n_v), dtype=np.float32)
        if n_q == 0 or n_v == 0:
            return out

        for st in range(0, n_q, batch_size):
            sub_q = queries[st : st + batch_size]
            if self._diag_vocab:
                q_diag = _encode_queries_csr(sub_q, self._diag_vocab, include_bigrams=self.include_bigrams)
                sc = (q_diag @ self._diag_mat.T).toarray().astype(np.float32, copy=False)
            else:
                sc = np.zeros((len(sub_q), n_v), dtype=np.float32)

            if self._spk_vocab and self.w_speaker != 0.0:
                q_spk = _encode_queries_csr(sub_q, self._spk_vocab, include_bigrams=False)
                sc_spk = (q_spk @ self._spk_mat.T).toarray().astype(np.float32, copy=False)
                sc = sc + float(self.w_speaker) * sc_spk

            out[st : st + len(sub_q)] = sc
        return out

    def export_top_k(
        self,
        queries: Sequence[str],
        desc_ids: Sequence[int | str],
        *,
        top_k: int = 100,
    ) -> tuple[np.ndarray, dict[str, list[list[Any]]]]:
        """Score all queries and export deterministic top-K `[vid_name, score]` lists."""
        sim = self.score_queries(queries)
        k = min(int(top_k), len(self.video_ids))
        vids = self.video_ids
        out_map: dict[str, list[list[Any]]] = {}
        for qi, did in enumerate(desc_ids):
            row = sim[qi]
            if k == len(vids):
                order = sorted(range(len(vids)), key=lambda j: (-float(row[j]), vids[j]))
            else:
                # Deterministic tie-breaking by vid_name ascending on full top-k pool
                cand_idx = np.argpartition(-row, k - 1)[:k]
                # Include any exact ties at the boundary score
                min_sc = float(np.min(row[cand_idx]))
                tie_idx = np.flatnonzero(row >= min_sc - 1e-7)
                order = sorted((int(j) for j in tie_idx), key=lambda j: (-float(row[j]), vids[j]))[:k]
            out_map[str(did)] = [[vids[j], round(float(row[j]), 6)] for j in order]
        return sim, out_map


def rrf_fuse_vr_and_bm25(
    neural_top: Mapping[str, Sequence[Sequence[Any]]],
    bm25_top: Mapping[str, Sequence[Sequence[Any]]],
    *,
    k_rrf: int = 60,
    w_neural: float = 1.0,
    w_bm25: float = 0.8,
    top_k: int = 100,
) -> dict[str, list[list[Any]]]:
    """Reciprocal Rank Fusion of neural VR shortlist and official subtitle BM25 shortlist."""
    fused: dict[str, list[list[Any]]] = {}
    k0 = float(k_rrf)
    for did, n_list in neural_top.items():
        did_s = str(did)
        r_n = {str(x[0]): rank for rank, x in enumerate(n_list, start=1)}
        b_list = bm25_top.get(did_s, ())
        r_b = {str(x[0]): rank for rank, x in enumerate(b_list, start=1) if float(x[1]) > 0.0}

        scores: list[tuple[str, float]] = []
        for vn in set(r_n.keys()) | set(r_b.keys()):
            sc = 0.0
            if vn in r_n:
                sc += float(w_neural) / (k0 + r_n[vn])
            if vn in r_b:
                sc += float(w_bm25) / (k0 + r_b[vn])
            scores.append((vn, sc))
        scores.sort(key=lambda x: (-x[1], x[0]))
        fused[did_s] = [[vn, round(sc, 8)] for vn, sc in scores[: int(top_k)]]
    return fused


def query_adaptive_vr_bm25_fusion(
    sim_neural: np.ndarray,
    sim_bm25: np.ndarray,
    *,
    p_type: np.ndarray | None = None,
    lam0: float = 0.15,
    lam_t: float = 0.60,
    lam_vt: float = 0.40,
    normalize_rows: bool = True,
) -> np.ndarray:
    """Query-adaptive calibrated fusion using router probabilities `[p_v, p_t, p_vt]`."""
    sn = np.asarray(sim_neural, dtype=np.float64)
    sb = np.asarray(sim_bm25, dtype=np.float64)
    if normalize_rows:
        sn = (sn - sn.mean(axis=-1, keepdims=True)) / np.maximum(1e-6, sn.std(axis=-1, keepdims=True))
        sb_std = sb.std(axis=-1, keepdims=True)
        sb = np.where(sb_std > 1e-6, (sb - sb.mean(axis=-1, keepdims=True)) / np.maximum(1e-6, sb_std), 0.0)

    if p_type is None:
        w = np.full((sn.shape[0], 1), float(lam0), dtype=np.float64)
    else:
        pt = np.asarray(p_type, dtype=np.float64)
        w = (float(lam0) + float(lam_t) * pt[:, 1:2] + float(lam_vt) * pt[:, 2:3])
    return (sn + w * sb).astype(np.float32)


def rank_calibrated_hero_own_fusion(
    hero_top: Mapping[str, Sequence[Sequence[Any]]],
    own_top: Mapping[str, Sequence[Sequence[Any]]],
    *,
    w_hero: float = 0.5,
    k_r: int = 20,
    top_k: int = 100,
) -> dict[str, list[list[Any]]]:
    """Parameter-free rank-calibrated fusion between HERO top-K and Own-VR top-K."""
    return rrf_fuse_vr_and_bm25(
        hero_top,
        own_top,
        k_rrf=int(k_r),
        w_neural=float(w_hero),
        w_bm25=1.0 - float(w_hero),
        top_k=int(top_k),
    )


def fuse_vr_score_maps(
    score_maps: Sequence[Mapping[str, Sequence[Sequence[Any]]]],
    weights: Sequence[float],
    *,
    z_normalize: bool = True,
    filter_positive_mask: Sequence[bool] | None = None,
    missing_floor_offset: float = 0.5,
    top_k: int = 100,
) -> dict[str, list[list[Any]]]:
    """Deterministically fuse multiple `{desc_id: [[vid, score], ...]}` VR shortlists."""
    if not score_maps or len(score_maps) != len(weights):
        raise ValueError("score_maps and weights must be non-empty and equal length")
    pos_mask = list(filter_positive_mask) if filter_positive_mask is not None else [False] * len(score_maps)
    if len(pos_mask) != len(score_maps):
        raise ValueError("filter_positive_mask must match len(score_maps)")

    qids = sorted(
        {str(k) for m in score_maps for k in m.keys()},
        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
    )
    out: dict[str, list[list[Any]]] = {}
    for did in qids:
        normed_maps: list[dict[str, float]] = []
        floors: list[float] = []
        union_vids: set[str] = set()

        for mp, only_pos in zip(score_maps, pos_mask):
            raw_entries = mp.get(did, ())
            d_map: dict[str, float] = {}
            for item in raw_entries:
                sc = float(item[1])
                if only_pos and sc <= 0.0:
                    continue
                vn = str(item[0])
                if vn not in d_map or sc > d_map[vn]:
                    d_map[vn] = sc
            union_vids.update(d_map.keys())
            if not d_map:
                normed_maps.append({})
                floors.append(0.0)
                continue

            if z_normalize:
                vals = np.fromiter(d_map.values(), dtype=np.float64)
                mu = float(np.mean(vals))
                sd = max(1e-6, float(np.std(vals)))
                z_map = {k: (v - mu) / sd for k, v in d_map.items()}
                fl = 0.0 if only_pos else ((float(np.min(vals)) - mu) / sd - float(missing_floor_offset))
                normed_maps.append(z_map)
                floors.append(fl)
            else:
                normed_maps.append(d_map)
                floors.append(0.0 if only_pos else (min(d_map.values()) - float(missing_floor_offset)))

        fused_scores: list[tuple[str, float]] = []
        for vn in union_vids:
            tot = 0.0
            for w, d_map, fl in zip(weights, normed_maps, floors):
                tot += float(w) * d_map.get(vn, fl)
            fused_scores.append((vn, tot))
        fused_scores.sort(key=lambda x: (-x[1], x[0]))
        out[did] = [[vn, round(sc, 6)] for vn, sc in fused_scores[: int(top_k)]]
    return out
