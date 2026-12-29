"""Gq-Lite: Lightweight zero-new-dependency Query Relation Graph (ALGO-5 / H-CORE-2).

Provides:
- Programmatically derived exact 13-relation Allen's Interval Algebra composition table
  and O(K^3) path-consistency solver that downgrades contradictory cycles cleanly to `unknown`.
- Bilingual (VI/EN) typed `QueryRelationGraph` preserving `original_text` verbatim
  and exposing `to_legacy_event_clauses()` for backward compatibility.
- VI-native discourse/negation/repeat extraction before translation.
- Salience-stack pronoun coreference with explicit abstention (`ambiguous_coref`)
  when multiple compatible actors exist.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence

from videntra.evidence.normalize import has_vietnamese_diacritics
from videntra.query.rules import (
    EventClause,
    _CLAUSE_NEGATION_RE,
    _QUOTED_LITERAL_RE,
    _detect_clause_polarity,
    _mask_quoted_literals,
    _unmask_quoted_literals,
    split_event_clauses_with_relations,
)

# 13 basic Allen interval relations (Allen, CACM 1983)
ALLEN_RELATIONS: tuple[str, ...] = (
    "before",        # 0: e_a < s_b
    "after",         # 1: e_b < s_a
    "meets",         # 2: e_a == s_b
    "met_by",        # 3: e_b == s_a
    "overlaps",      # 4: s_a < s_b < e_a < e_b
    "overlapped_by", # 5: s_b < s_a < e_b < e_a
    "during",        # 6: s_b < s_a and e_a < e_b
    "contains",      # 7: s_a < s_b and e_b < e_a
    "starts",        # 8: s_a == s_b and e_a < e_b
    "started_by",    # 9: s_a == s_b and e_b < e_a
    "finishes",      # 10: s_b < s_a and e_a == e_b
    "finished_by",   # 11: s_a < s_b and e_a == e_b
    "equals",        # 12: s_a == s_b and e_a == e_b
)
_ALLEN_IDX: dict[str, int] = {name: i for i, name in enumerate(ALLEN_RELATIONS)}
ALLEN_ALL_MASK: int = (1 << len(ALLEN_RELATIONS)) - 1

_ALLEN_INV_IDX: tuple[int, ...] = (
    1, 0,   # before <-> after
    3, 2,   # meets <-> met_by
    5, 4,   # overlaps <-> overlapped_by
    7, 6,   # during <-> contains
    9, 8,   # starts <-> started_by
    11, 10, # finishes <-> finished_by
    12,     # equals <-> equals
)

# Soft semantic relation subsets mapped onto exact 13-bit Allen masks
_CONCURRENT_MASK: int = sum(
    1 << _ALLEN_IDX[r]
    for r in ("overlaps", "overlapped_by", "during", "contains", "starts", "started_by", "finishes", "finished_by", "equals")
)
_PRECEDES_MONOTONIC_MASK: int = sum(
    1 << _ALLEN_IDX[r]
    for r in ("before", "meets", "overlaps", "starts", "finishes", "equals")
)


def _classify_pair(a: tuple[int, int], b: tuple[int, int]) -> int:
    sa, ea = a
    sb, eb = b
    if ea < sb:
        return 0  # before
    if eb < sa:
        return 1  # after
    if ea == sb:
        return 2  # meets
    if eb == sa:
        return 3  # met_by
    if sa < sb and sb < ea and ea < eb:
        return 4  # overlaps
    if sb < sa and sa < eb and eb < ea:
        return 5  # overlapped_by
    if sb < sa and ea < eb:
        return 6  # during
    if sa < sb and eb < ea:
        return 7  # contains
    if sa == sb and ea < eb:
        return 8  # starts
    if sa == sb and eb < ea:
        return 9  # started_by
    if sb < sa and ea == eb:
        return 10  # finishes
    if sa < sb and ea == eb:
        return 11  # finished_by
    return 12  # equals


def _build_allen_comp_table() -> tuple[tuple[int, ...], ...]:
    """Programmatically derive the exact 13x13 Allen composition table over {0..5}."""
    intervals = [(s, e) for s in range(6) for e in range(s + 1, 6)]
    by_rel: list[list[tuple[int, int]]] = [[] for _ in range(13)]
    pair_rel: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for a in intervals:
        for b in intervals:
            r = _classify_pair(a, b)
            pair_rel[(a, b)] = r
    # Collect representative (a, b) pairs per relation
    reps: list[list[tuple[tuple[int, int], tuple[int, int]]]] = [[] for _ in range(13)]
    for (a, b), r in pair_rel.items():
        reps[r].append((a, b))
    # Build composition table r1 o r2
    table = [[0] * 13 for _ in range(13)]
    for r1 in range(13):
        for r2 in range(13):
            # Only need representatives where b is shared
            b_to_a: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for a, b in reps[r1]:
                b_to_a.setdefault(b, []).append(a)
            mask = 0
            for b, c in reps[r2]:
                a_list = b_to_a.get(b)
                if not a_list:
                    continue
                for a in a_list:
                    mask |= 1 << pair_rel[(a, c)]
                    if mask == ALLEN_ALL_MASK:
                        break
                if mask == ALLEN_ALL_MASK:
                    break
            table[r1][r2] = mask
    return tuple(tuple(row) for row in table)


_ALLEN_COMP_TABLE: tuple[tuple[int, ...], ...] = _build_allen_comp_table()


def allen_inverse_mask(mask: int) -> int:
    inv = 0
    m = mask & ALLEN_ALL_MASK
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        inv |= 1 << _ALLEN_INV_IDX[idx]
        m ^= lsb
    return inv


def allen_compose_mask(mask_ab: int, mask_bc: int) -> int:
    """Return bitmask of all Allen relations consistent with (A r1 B) and (B r2 C)."""
    out = 0
    ma = mask_ab & ALLEN_ALL_MASK
    mb = mask_bc & ALLEN_ALL_MASK
    if not ma or not mb:
        return 0
    while ma:
        lsba = ma & -ma
        ia = lsba.bit_length() - 1
        ma ^= lsba
        row = _ALLEN_COMP_TABLE[ia]
        tmp = mb
        while tmp:
            lsbb = tmp & -tmp
            ib = lsbb.bit_length() - 1
            tmp ^= lsbb
            out |= row[ib]
            if out == ALLEN_ALL_MASK:
                return ALLEN_ALL_MASK
    return out


def rel_name_to_allen_mask(rel: str) -> int:
    key = str(rel or "").strip().lower()
    if key in _ALLEN_IDX:
        return 1 << _ALLEN_IDX[key]
    if key in ("concurrent_or_overlap", "simultaneous", "while", "meanwhile", "concurrent"):
        return _CONCURRENT_MASK
    if key in ("precedes_monotonic", "before_or_overlap"):
        return _PRECEDES_MONOTONIC_MASK
    if key in ("start", "unknown", "vague", ""):
        return ALLEN_ALL_MASK
    return ALLEN_ALL_MASK


def allen_mask_to_names(mask: int) -> list[str]:
    names: list[str] = []
    m = mask & ALLEN_ALL_MASK
    for i, name in enumerate(ALLEN_RELATIONS):
        if m & (1 << i):
            names.append(name)
    return names


@dataclass(frozen=True)
class EventNode:
    idx: int
    clause_id: str
    text: str
    source_span: str = ""
    polarity: str = "positive"  # "positive" | "negative"
    surface_idx: int = 0
    occurrence_index: int = 0
    modality_hint: str = "visual"
    uncertainty_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityNode:
    entity_id: str
    label: str
    category: str  # "male_person" | "female_person" | "neutral_person" | "plural_person" | "object"
    first_event_idx: int
    mention: str


@dataclass(frozen=True)
class RelationEdge:
    src: int
    dst: int
    family: str  # "temporal_allen" | "coreference" | "repeated" | "negation" | "semantic_srl"
    rel: str
    explicit: bool = False
    constraint_strength: str = "soft"  # "hard" | "soft"
    confidence: float = 0.35
    source_span: str = ""
    uncertainty_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryRelationGraph:
    original_text: str
    language: str
    events: tuple[EventNode, ...]
    entities: tuple[EntityNode, ...]
    edges: tuple[RelationEdge, ...]
    temporal_matrix: tuple[tuple[int, ...], ...]
    narrative_to_chrono: dict[int, int]
    contradictions: tuple[dict[str, Any], ...]
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_legacy_event_clauses(self) -> list[EventClause]:
        """Convert to linear `EventClause[]` preserving backward compatibility."""
        edge_map: dict[tuple[int, int], RelationEdge] = {}
        for e in self.edges:
            if e.family == "temporal_allen":
                edge_map[(e.src, e.dst)] = e
        out: list[EventClause] = []
        for i, ev in enumerate(self.events):
            if i == 0:
                rel = "start"
            elif (i - 1, i) in edge_map:
                raw_r = edge_map[(i - 1, i)].rel
                if raw_r in ("concurrent_or_overlap", "simultaneous", "during", "contains", "overlaps", "equals"):
                    rel = "simultaneous"
                elif raw_r in ("before", "meets", "precedes_monotonic"):
                    rel = "before"
                elif raw_r in ("after", "met_by"):
                    rel = "after"
                else:
                    rel = "unknown"
            elif (i, i - 1) in edge_map:
                raw_r = edge_map[(i, i - 1)].rel
                if raw_r in ("before", "meets", "precedes_monotonic"):
                    rel = "after"
                elif raw_r in ("after", "met_by"):
                    rel = "before"
                elif raw_r in ("concurrent_or_overlap", "simultaneous", "during", "contains", "overlaps", "equals"):
                    rel = "simultaneous"
                else:
                    rel = "unknown"
            else:
                rel = "unknown"
            out.append(
                EventClause(
                    clause_id=ev.clause_id,
                    text=ev.text,
                    relation_to_prev=rel,
                    source_span=ev.source_span,
                    polarity=ev.polarity,
                )
            )
        return out


def _run_pc3(n: int, mat: list[list[int]]) -> tuple[int, int] | None:
    """Run Allen PC-3 propagation; return conflicting pair `(i, j)` or `None` if consistent."""
    queue: list[tuple[int, int]] = [(i, j) for i in range(n) for j in range(n) if i != j]
    in_q: set[tuple[int, int]] = set(queue)
    while queue:
        i, j = queue.pop(0)
        in_q.discard((i, j))
        m_ij = mat[i][j]
        for k in range(n):
            if k == i or k == j:
                continue
            # Check (i, k) via (i, j) o (j, k)
            new_ik = mat[i][k] & allen_compose_mask(m_ij, mat[j][k])
            if new_ik == 0:
                return (i, k)
            if new_ik != mat[i][k]:
                mat[i][k] = new_ik
                mat[k][i] = allen_inverse_mask(new_ik)
                if (i, k) not in in_q:
                    queue.append((i, k))
                    in_q.add((i, k))
                if (k, i) not in in_q:
                    queue.append((k, i))
                    in_q.add((k, i))
            # Check (k, j) via (k, i) o (i, j)
            new_kj = mat[k][j] & allen_compose_mask(mat[k][i], m_ij)
            if new_kj == 0:
                return (k, j)
            if new_kj != mat[k][j]:
                mat[k][j] = new_kj
                mat[j][k] = allen_inverse_mask(new_kj)
                if (k, j) not in in_q:
                    queue.append((k, j))
                    in_q.add((k, j))
                if (j, k) not in in_q:
                    queue.append((j, k))
                    in_q.add((j, k))
    return None


def allen_path_consistency(
    n_events: int,
    edges: Sequence[RelationEdge],
) -> tuple[tuple[tuple[int, ...], ...], list[dict[str, Any]]]:
    """Enforce Allen O(K^3) path consistency; downgrade weakest edges in conflicting cycles to `unknown`."""
    n = max(0, int(n_events))
    if n == 0:
        return (), []
    if n == 1:
        return ((1 << _ALLEN_IDX["equals"],),), []

    active_edges: list[RelationEdge] = [
        e for e in edges if e.family == "temporal_allen" and 0 <= e.src < n and 0 <= e.dst < n and e.src != e.dst
    ]
    # Sort descending by strength so weakest edges are dropped first on contradiction
    active_edges.sort(key=lambda e: (1 if e.explicit else 0, float(e.confidence)), reverse=True)
    contradictions: list[dict[str, Any]] = []
    kept: list[RelationEdge] = list(active_edges)

    while True:
        mat = [[ALLEN_ALL_MASK] * n for _ in range(n)]
        for i in range(n):
            mat[i][i] = 1 << _ALLEN_IDX["equals"]
        conflict_edge: RelationEdge | None = None
        for idx, e in enumerate(kept):
            mask = rel_name_to_allen_mask(e.rel)
            if mask == ALLEN_ALL_MASK:
                continue
            inter = mat[e.src][e.dst] & mask
            if inter == 0:
                conflict_edge = e
                kept.pop(idx)
                contradictions.append({
                    "type": "direct_temporal_conflict",
                    "src": e.src,
                    "dst": e.dst,
                    "rel": e.rel,
                    "action": "downgraded_to_unknown",
                })
                break
            mat[e.src][e.dst] = inter
            mat[e.dst][e.src] = allen_inverse_mask(inter)
        if conflict_edge is not None:
            continue

        bad_pair = _run_pc3(n, mat)
        if bad_pair is None:
            return tuple(tuple(row) for row in mat), contradictions

        if not kept:
            # Safety escape: always return identity-consistent all-unknown matrix
            safe = [[ALLEN_ALL_MASK] * n for _ in range(n)]
            for i in range(n):
                safe[i][i] = 1 << _ALLEN_IDX["equals"]
            return tuple(tuple(row) for row in safe), contradictions

        # Drop weakest active edge (tail of descending-sorted `kept`)
        dropped = kept.pop()
        contradictions.append({
            "type": "allen_cycle_contradiction",
            "conflict_pair": list(bad_pair),
            "dropped_edge": {"src": dropped.src, "dst": dropped.dst, "rel": dropped.rel, "confidence": dropped.confidence},
            "action": "downgraded_to_unknown",
        })


# --- Lightweight Bilingual Discourse, Repeat, Negation & Coref Rules ---

_VI_HINT_RE = re.compile(
    r"\b(?:người|đàn\s+ông|phụ\s+nữ|cô\s+gái|chàng\s+trai|anh\s+ấy|cô\s+ấy|sau\s+đó|trước\s+khi|sau\s+khi|trong\s+khi|lần\s+nữa|không|chưa|chẳng|rồi)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_SEQ_RE = re.compile(
    r"\b(?:then|and\s+then|next|afterwards?|finally|followed\s+by|after|before|sau\s+đó|sau\s+khi|trước\s+khi|tiếp\s+theo|cuối\s+cùng|rồi|kế\s+tiếp)\b",
    flags=re.IGNORECASE,
)
_SIMUL_RE = re.compile(
    r"\b(?:while|meanwhile|simultaneously|at\s+the\s+same\s+time|during|trong\s+khi|trong\s+lúc|khi\s+đang|cùng\s+lúc)\b",
    flags=re.IGNORECASE,
)
_REPEAT_CUE_RE = re.compile(
    r"\b(?:again|once\s+more|twice|another\s+time|second\s+time|returns?\s+to|repeats?|lần\s+nữa|lại\s+lần|quay\s+lại|tiếp\s+tục|lặp\s+lại)\b",
    flags=re.IGNORECASE,
)
_CONTRAST_VI_RE = re.compile(r"\b(?:mà)\b", flags=re.IGNORECASE)

_STOPWORDS_LEMMA: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at",
    "and", "or", "with", "for", "from", "into", "over", "by", "as", "then", "next",
    "finally", "again", "once", "more", "twice", "he", "she", "it", "they", "his",
    "her", "their", "him", "them", "this", "that", "there", "not", "no", "never",
    "does", "do", "did", "while", "after", "before", "meanwhile", "person", "man",
    "woman", "boy", "girl", "someone", "people", "một", "và", "là", "có", "đang",
    "đã", "sẽ", "không", "chưa", "sau", "đó", "khi", "trong", "rồi", "lần", "nữa",
    "anh", "cô", "ấy", "họ", "nó", "người", "đàn", "ông", "phụ", "nữ", "cuối", "cùng",
})

_ACTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("male_person", re.compile(r"\b(?:another\s+|a\s+|an\s+|the\s+|one\s+)?(?:man|boy|guy|father|gentleman|husband|người\s+đàn\s+ông|chàng\s+trai|bé\s+trai|cậu\s+bé)\b", re.IGNORECASE)),
    ("female_person", re.compile(r"\b(?:another\s+|a\s+|an\s+|the\s+|one\s+)?(?:woman|girl|lady|mother|wife|người\s+phụ\s+nữ|cô\s+gái|bé\s+gái|bà\s+già)\b", re.IGNORECASE)),
    ("plural_person", re.compile(r"\b(?:two|three|four|several|multiple|some|a\s+group\s+of|the)?\s*(?:people|men|women|boys|girls|children|kids|players|couple|nhóm\s+người|hai\s+người|nhiều\s+người)\b", re.IGNORECASE)),
    ("neutral_person", re.compile(r"\b(?:a\s+|the\s+|someone\s+|somebody\s+|a\s+person|the\s+person|chef|speaker|player|driver|người)\b", re.IGNORECASE)),
)

_PRONOUN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("male_person", re.compile(r"\b(?:he|him|his|anh\s+ấy|anh\s+ta|ông\s+ấy|cậu\s+ấy)\b", re.IGNORECASE)),
    ("female_person", re.compile(r"\b(?:she|her|hers|cô\s+ấy|cô\s+ta|bà\s+ấy|chị\s+ấy)\b", re.IGNORECASE)),
    ("plural_person", re.compile(r"\b(?:they|them|their|họ|chúng|cả\s+hai)\b", re.IGNORECASE)),
)


def _content_stems(text: str) -> set[str]:
    low = _QUOTED_LITERAL_RE.sub(" ", text).lower()
    toks = re.findall(r"[a-zà-ỹ]{3,}", low)
    out: set[str] = set()
    for t in toks:
        if t in _STOPWORDS_LEMMA:
            continue
        # Light English suffix normalization for repeat detection
        stem = t
        for suf in ("ing", "ed", "es", "s"):
            if len(stem) >= 5 and stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        if len(stem) >= 3 and stem not in _STOPWORDS_LEMMA:
            out.add(stem)
    return out


def _detect_modality_hint(text: str) -> str:
    has_quote = bool(_QUOTED_LITERAL_RE.search(text))
    low = text.lower()
    has_asr = bool(re.search(r"\b(?:says?|said|speaking|talks?|talking|explains?|nói|kể|hỏi)\b", low))
    has_ocr = has_quote or bool(re.search(r"\b(?:sign|text|title|logo|caption|subtitle|written|biển|chữ)\b", low))
    if has_ocr and has_asr:
        return "mixed"
    if has_ocr:
        return "ocr"
    if has_asr:
        return "asr"
    return "visual"


def _detect_explicit_temporal_cue_between(
    raw_lower: str,
    prev_span: str,
    curr_span: str,
    relation_to_prev: str,
) -> tuple[str, bool, str, float]:
    """Classify temporal edge between adjacent chronological clauses `(prev -> curr)`."""
    if relation_to_prev == "simultaneous":
        return "concurrent_or_overlap", True, "soft", 0.85
    if relation_to_prev == "after":
        return "after", True, "hard", 0.90
    # Strictly inspect ONLY the inter-clause gap (between prev_span end and curr_span start)
    # and the leading edge of curr_span — NEVER look past curr_span into the next sentence!
    ps = prev_span.lower().strip()
    cs = curr_span.lower().strip()
    p_idx = raw_lower.find(ps) if ps else -1
    c_idx = raw_lower.find(cs) if cs else -1
    window = ""
    if p_idx >= 0 and c_idx >= 0:
        if p_idx < c_idx:
            gap_s = max(0, p_idx + len(ps) - 2)
            gap_e = min(len(raw_lower), c_idx + 2)
            window = raw_lower[gap_s:gap_e]
        else:
            gap_s = max(0, c_idx + len(cs) - 2)
            gap_e = min(len(raw_lower), p_idx + 2)
            window = raw_lower[gap_s:gap_e]
    elif c_idx >= 0:
        window = raw_lower[max(0, c_idx - 16) : c_idx]

    if _SIMUL_RE.search(window) or _SIMUL_RE.match(cs):
        return "concurrent_or_overlap", True, "soft", 0.85
    if _EXPLICIT_SEQ_RE.search(window) or _EXPLICIT_SEQ_RE.match(cs):
        return "before", True, "hard", 0.90
    if relation_to_prev == "unknown":
        return "unknown", False, "soft", 0.0
    # Default narrative period transition in ActivityNet captions (31.3% overlap!)
    return "precedes_monotonic", False, "soft", 0.35


def _detect_language(raw: str) -> str:
    if has_vietnamese_diacritics(raw) or _VI_HINT_RE.search(raw):
        return "vi"
    return "en"


def _split_vi_contrast_if_needed(raw: str) -> str:
    """Keep Vietnamese negative-contrast clauses intact by noting `mà` as discourse cue."""
    # Only used when checking polarity; actual clause split reuses `split_event_clauses_with_relations`
    return raw


_AND_ACTION_SPLIT_RE = re.compile(
    r"\s+and\s+(?=(?:walks?|runs?|jumps?|leaves?|enters?|sits?|stands?|opens?|closes?|turns?|picks?|puts?|takes?|throws?|catches?|pulls?|pushes?|looks?|smiles?|laughs?|waves?|talks?|speaks?|gives?|hands?|drinks?|eats?|cuts?|pours?|lifts?|drops?|moves?|starts?|stops?|falls?|climbs?|rides?|drives?|plays?|holds?)\b)",
    flags=re.IGNORECASE,
)


def _refine_clauses_with_and_actions(clauses: list[EventClause]) -> list[EventClause]:
    """Split compound 'X and <finite action verb> Y' only when both sides are substantial clauses."""
    out: list[EventClause] = []
    for ec in clauses:
        parts = _AND_ACTION_SPLIT_RE.split(ec.text)
        if len(parts) == 2 and len(parts[0].split()) >= 3 and len(parts[1].split()) >= 2:
            left, right = parts[0].strip(), parts[1].strip()
            out.append(
                EventClause(
                    clause_id=f"e{len(out)}",
                    text=left,
                    relation_to_prev="start" if not out else ec.relation_to_prev,
                    source_span=left,
                    polarity=_detect_clause_polarity(left),
                )
            )
            out.append(
                EventClause(
                    clause_id=f"e{len(out)}",
                    text=right,
                    relation_to_prev="before",
                    source_span=right,
                    polarity=_detect_clause_polarity(right),
                )
            )
        else:
            out.append(
                EventClause(
                    clause_id=f"e{len(out)}",
                    text=ec.text,
                    relation_to_prev="start" if not out else ec.relation_to_prev,
                    source_span=ec.source_span,
                    polarity=ec.polarity,
                )
            )
    return out


def build_query_relation_graph(query: str, *, max_clauses: int = 32) -> QueryRelationGraph:
    """Build lightweight bilingual `QueryRelationGraph` (Gq-Lite) with Allen O(K^3) consistency."""
    raw = str(query or "")
    raw_stripped = raw.strip()
    if not raw_stripped:
        return QueryRelationGraph(
            original_text=raw,
            language="en",
            events=(),
            entities=(),
            edges=(),
            temporal_matrix=(),
            narrative_to_chrono={},
            contradictions=(),
            provenance={"parser_mode": "gq_lite_v1", "vi_native_parsed": False},
        )

    lang = _detect_language(raw_stripped)
    vi_native = lang == "vi"
    masked, quote_map = _mask_quoted_literals(raw_stripped)
    raw_lower = masked.lower()

    # Reuse tested VIDENTRA deterministic clause splitter (handles quotes, after/before inversion, VI connectives)
    clauses, _ = split_event_clauses_with_relations(raw_stripped, max_clauses=max_clauses)
    if not clauses:
        clauses = [EventClause(clause_id="e0", text=raw_stripped, relation_to_prev="start", source_span=raw_stripped)]
    # Only refine compound 'and <finite verb>' or leading 'While X, Y' for single-sentence queries
    if "." not in raw_stripped.rstrip("."):
        if len(clauses) == 1 and _SIMUL_RE.match(raw_lower.strip()) and "," in masked:
            m_lead = _SIMUL_RE.match(masked.strip())
            if m_lead:
                rest = masked.strip()[m_lead.end():].lstrip(" ,:-")
                p1, p2 = [p.strip(" .,;:!?") for p in rest.split(",", 1)]
                if len(p1.split()) >= 2 and len(p2.split()) >= 2:
                    t1 = _unmask_quoted_literals(p1, quote_map)
                    t2 = _unmask_quoted_literals(p2, quote_map)
                    clauses = [
                        EventClause(clause_id="e0", text=t1, relation_to_prev="start", source_span=t1, polarity=_detect_clause_polarity(t1)),
                        EventClause(clause_id="e1", text=t2, relation_to_prev="simultaneous", source_span=t2, polarity=_detect_clause_polarity(t2)),
                    ]
        clauses = _refine_clauses_with_and_actions(clauses)[:max_clauses]

    # Build surface -> chronological index mapping
    surface_positions: list[tuple[int, int]] = []
    for ci, ec in enumerate(clauses):
        span_key = ec.source_span or ec.text
        pos = raw_stripped.lower().find(span_key.lower())
        if pos < 0:
            pos = raw_stripped.lower().find(ec.text.lower())
        surface_positions.append((pos if pos >= 0 else 10**6 + ci, ci))
    surface_sorted = sorted(surface_positions, key=lambda x: x[0])
    narrative_to_chrono = {s_idx: chrono_idx for s_idx, (_, chrono_idx) in enumerate(surface_sorted)}

    # Build EventNodes & local Negation edges
    events_list: list[EventNode] = []
    edges_list: list[RelationEdge] = []
    clause_stems: list[set[str]] = []
    stem_seen_count: dict[tuple[str, ...], int] = {}

    for i, ec in enumerate(clauses):
        pol = ec.polarity or _detect_clause_polarity(ec.text)
        stems = _content_stems(ec.text)
        clause_stems.append(stems)
        sig = tuple(sorted(stems)[:4])
        occ = stem_seen_count.get(sig, 0)
        stem_seen_count[sig] = occ + 1
        surf_idx = next((s for s, c in narrative_to_chrono.items() if c == i), i)
        events_list.append(
            EventNode(
                idx=i,
                clause_id=ec.clause_id,
                text=ec.text,
                source_span=ec.source_span,
                polarity=pol,
                surface_idx=surf_idx,
                occurrence_index=occ,
                modality_hint=_detect_modality_hint(ec.text),
                uncertainty_flags=(),
            )
        )
        if pol == "negative":
            edges_list.append(
                RelationEdge(
                    src=i,
                    dst=i,
                    family="negation",
                    rel="negates",
                    explicit=True,
                    constraint_strength="soft",
                    confidence=0.85,
                    source_span=ec.source_span,
                )
            )

    # Adjacent temporal edges (Allen-mapped, explicit vs inferred)
    for i in range(1, len(clauses)):
        prev_ec = clauses[i - 1]
        curr_ec = clauses[i]
        rel_name, is_exp, strength, conf = _detect_explicit_temporal_cue_between(
            raw_lower,
            prev_ec.source_span or prev_ec.text,
            curr_ec.source_span or curr_ec.text,
            curr_ec.relation_to_prev,
        )
        # Re-check VI native simultaneous cue directly on raw clause text
        if rel_name == "precedes_monotonic" and _SIMUL_RE.search(curr_ec.text):
            rel_name, is_exp, strength, conf = "concurrent_or_overlap", True, "soft", 0.85
        # Handle leading "While X, Y" / "Trong khi X, Y" where the cue lives at sentence start
        if i == 1 and rel_name in ("precedes_monotonic", "unknown") and _SIMUL_RE.match(raw_lower.strip()):
            rel_name, is_exp, strength, conf = "concurrent_or_overlap", True, "soft", 0.85
        edges_list.append(
            RelationEdge(
                src=i - 1,
                dst=i,
                family="temporal_allen",
                rel=rel_name,
                explicit=is_exp,
                constraint_strength=strength,
                confidence=conf,
                source_span=curr_ec.source_span,
            )
        )

    # Repeated event detection (explicit cue OR high lemma Jaccard overlap)
    for i in range(1, len(clauses)):
        has_rep_cue = bool(_REPEAT_CUE_RE.search(clauses[i].text)) or bool(
            _REPEAT_CUE_RE.search(clauses[i].source_span or "")
        )
        best_j = -1
        best_ov = 0.0
        si = clause_stems[i]
        for j in range(i):
            sj = clause_stems[j]
            if not si or not sj:
                continue
            inter = len(si & sj)
            union = len(si | sj)
            jac = inter / max(1, union)
            if jac > best_ov:
                best_ov = jac
                best_j = j
        if best_j >= 0 and ((has_rep_cue and best_ov >= 0.25) or (best_ov >= 0.60 and len(si & clause_stems[best_j]) >= 2)):
            edges_list.append(
                RelationEdge(
                    src=i,
                    dst=best_j,
                    family="repeated",
                    rel="repeat_of",
                    explicit=has_rep_cue,
                    constraint_strength="soft",
                    confidence=0.90 if has_rep_cue else 0.70,
                    source_span=clauses[i].source_span,
                )
            )
        elif has_rep_cue and len(clauses) >= 2:
            # Explicit repeat cue with paraphrased text links conservatively to earliest non-adjacent event
            target = 0 if i >= 2 else i - 1
            edges_list.append(
                RelationEdge(
                    src=i,
                    dst=target,
                    family="repeated",
                    rel="repeat_of",
                    explicit=True,
                    constraint_strength="soft",
                    confidence=0.65,
                    source_span=clauses[i].source_span,
                )
            )

    # Salience-stack entity extraction & pronoun coreference with ambiguity abstention
    entities_list: list[EntityNode] = []
    salience_by_cat: dict[str, list[EntityNode]] = {}
    event_flags: list[list[str]] = [[] for _ in range(len(clauses))]

    for i, ec in enumerate(clauses):
        txt_unq = _QUOTED_LITERAL_RE.sub(" ", ec.text)
        # 1. Resolve pronouns against prior salience stack FIRST (before registering new actors in same clause)
        for cat, pat in _PRONOUN_PATTERNS:
            if not pat.search(txt_unq):
                continue
            candidates = salience_by_cat.get(cat, [])
            if len(candidates) == 1:
                ent = candidates[0]
                if ent.first_event_idx != i:
                    edges_list.append(
                        RelationEdge(
                            src=i,
                            dst=ent.first_event_idx,
                            family="coreference",
                            rel="same_entity",
                            explicit=False,
                            constraint_strength="soft",
                            confidence=0.70,
                            source_span=ec.source_span,
                        )
                    )
            elif len(candidates) >= 2:
                # Strict abstention invariant: unknown_identity != guessing
                event_flags[i].append(f"ambiguous_coref:{cat}")

        # 2. Register explicit actor mentions in this clause
        for cat, pat in _ACTOR_PATTERNS:
            if cat == "neutral_person" and any(
                m_cat in ("male_person", "female_person", "plural_person")
                and any(e.first_event_idx == i for e in salience_by_cat.get(m_cat, ()))
                for m_cat in ("male_person", "female_person", "plural_person")
            ):
                continue
            for m in pat.finditer(txt_unq):
                span_m = m.group(0).strip()
                ent = EntityNode(
                    entity_id=f"ent_{len(entities_list)}",
                    label=cat,
                    category=cat,
                    first_event_idx=i,
                    mention=span_m,
                )
                entities_list.append(ent)
                salience_by_cat.setdefault(cat, []).append(ent)

    # Finalize uncertainty flags on events
    final_events = tuple(
        EventNode(
            idx=ev.idx,
            clause_id=ev.clause_id,
            text=ev.text,
            source_span=ev.source_span,
            polarity=ev.polarity,
            surface_idx=ev.surface_idx,
            occurrence_index=ev.occurrence_index,
            modality_hint=ev.modality_hint,
            uncertainty_flags=tuple(event_flags[ev.idx]),
        )
        for ev in events_list
    )

    # Enforce Allen O(K^3) path consistency (downgrades contradictions safely to unknown)
    temp_mat, contradictions = allen_path_consistency(len(final_events), edges_list)

    return QueryRelationGraph(
        original_text=raw,
        language=lang,
        events=final_events,
        entities=tuple(entities_list),
        edges=tuple(edges_list),
        temporal_matrix=temp_mat,
        narrative_to_chrono=narrative_to_chrono,
        contradictions=tuple(contradictions),
        provenance={
            "parser_mode": "gq_lite_v1",
            "vi_native_parsed": vi_native,
            "has_contrast_vi": bool(_CONTRAST_VI_RE.search(masked)) if vi_native else False,
            "n_quotes_masked": len(quote_map),
            "n_contradictions": len(contradictions),
        },
    )
