"""Small LLM query parser, adaptive complexity gate, compact wire expander, and semantic validator."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence
import unicodedata

from videntra.contracts import validate
from videntra.evidence.normalize import fold_diacritics, has_vietnamese_diacritics, normalize_text
from .schemas import (
    CompactDecomposedQuery,
    Entity,
    EntityAttribute,
    LogicNode,
    ModalityRoutingPlan,
    ParserMetadata,
    Predicate,
    PredicateScope,
    QueryGraph,
)
from .rules import (
    COCO_SYNONYM_MAP,
    RuleBasedQueryParser,
    VALID_COCO_CLASSES,
    normalize_object_requirements,
    resolve_coco_class,
    split_event_clauses_with_relations,
    split_query_sentences,
)
from .canonicalize import canonicalize_color, canonicalize_spatial
from .cache import QueryGraphCache


QG_SYSTEM_PROMPT = """Bạn là trợ lý phân tích cú pháp truy vấn video VIDENTRA.
Nhiệm vụ: Chuyển câu hỏi ngôn ngữ tự nhiên tiếng Việt hoặc tiếng Anh thành QueryGraph JSON v1.
Quy tắc:
1. Trích xuất entities (person, object, text_region).
2. Trích xuất predicates (action, ocr, asr, spatial, temporal).
3. Nếu màu là 'xanh', ghi rõ ambiguity không chắc chắn giữa blue/green.
4. Chỉ trả về duy nhất chuỗi JSON hợp lệ, không giải thích ngoài JSON.
"""


class LLMQueryParser:
    """Parses natural queries via small LLM with guaranteed fallback to rules on schema deviation."""

    def __init__(
        self,
        llm_generate_fn: Callable[[str], str] | None = None,
        model_revision: str = "qwen2.5_3b_instruct",
        cache: QueryGraphCache | None = None,
    ):
        self.llm_generate_fn = llm_generate_fn
        self.model_revision = model_revision
        self.rule_parser = RuleBasedQueryParser()
        self.cache = cache or QueryGraphCache()

    def parse(self, query: str) -> QueryGraph:
        """Parse query, attempting LLM inference first, falling back to rule parser on failure."""
        cached = self.cache.get(query, self.model_revision)
        if cached is not None:
            return cached

        # If no LLM callable configured, directly use rules
        if self.llm_generate_fn is None:
            graph = self.rule_parser.parse(query)
            self.cache.put(query, graph, self.model_revision)
            return graph



        try:
            # 1. Execute LLM call
            raw_response = self.llm_generate_fn(query)

            # 2. Extract JSON block if wrapped in markdown fences
            json_str = raw_response.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0].strip()

            data = json.loads(json_str)

            # 3. Validate against official JSON schema
            validate("query_graph", data)

            # Reconstruct typed QueryGraph
            entities = [
                Entity(
                    id=e["id"],
                    type=e["type"],
                    mention=e["mention"],
                    attributes=[EntityAttribute(**a) for a in e.get("attributes", [])],
                    coreference_of=e.get("coreference_of"),
                    uncertainty=e.get("uncertainty", []),
                )
                for e in data["entities"]
            ]

            predicates = [
                Predicate(
                    id=p["id"],
                    kind=p["kind"],
                    operator=p["operator"],
                    roles=p["roles"],
                    value=p.get("value"),
                    source_span=p.get("source_span", ""),
                    polarity=p.get("polarity", "positive"),
                    modality_options=p.get("modality_options", [["visual"]]),
                    scope=PredicateScope(**p["scope"]) if p.get("scope") else None,
                    confidence=p.get("confidence"),
                    uncertainty=p.get("uncertainty", []),
                )
                for p in data["predicates"]
            ]

            logic = [
                LogicNode(
                    id=l["id"],
                    op=l["op"],
                    children=l["children"],
                )
                for l in data["logic"]
            ]

            graph = QueryGraph(
                original_query=data["original_query"],
                language=data["language"],
                entities=entities,
                predicates=predicates,
                logic=logic,
                root_id=data["root_id"],
                ambiguities=data.get("ambiguities", []),
                residual_constraints=data.get("residual_constraints", []),
                parser=ParserMetadata(
                    status="validated",
                    model_revision=self.model_revision,
                    prompt_version="qg-v1",
                    confidence_kind="uncalibrated",
                ),
            )
            self.cache.put(query, graph, self.model_revision)
            return graph



        except Exception:
            # Zero-crash contract: Fallback seamlessly to rule-based parser
            graph = self.rule_parser.parse(query)
            # Mark status as fallback
            graph.parser = ParserMetadata(
                status="fallback",
                model_revision=self.model_revision,
                prompt_version="qg-v1",
                confidence_kind="uncalibrated",
            )
            self.cache.put(query, graph, self.model_revision)
            return graph


# ---------------------------------------------------------------------------
# Phase 7.2: Small-LLM Compact Wire Decomposer & Adaptive Modality Router
# ---------------------------------------------------------------------------

COMPACT_WIRE_SYSTEM_PROMPT = """You are VIDENTRA Query Decomposer.
Convert a Vietnamese/English video query into Compact Wire JSON (~60-100 tokens):
{
  "lang": "vi|en|mixed",
  "events": [{"id": "e1", "vis": "visual action clause", "ocr": [], "asr": [], "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": ""}], "pol": "pos|neg"}],
  "spatial": [{"subj": "p1", "op": "left_of|right_of|above|below|inside|near|behind|in_front_of", "obj": "o1", "pol": "pos|neg"}],
  "temporal": [{"first": "e1", "op": "before", "second": "e2"}]
}
Rules:
1. Order events chronologically (invert "after"/"sau khi" so first occurs before second).
2. Put on-screen text in "ocr", spoken words/topics in "asr", visual scenes in "vis".
3. Never invent OCR/ASR words not present in the user query.
4. Output ONLY valid JSON."""

EXTRACTIVE_V2_SYSTEM_PROMPT = """You are VIDENTRA Query Decomposer.
Extract events from a Vietnamese/English video query into Compact Wire JSON:
{
  "lang": "vi|en|mixed",
  "events": [{"id": "e1", "vis": "<exact visual words from query>", "ocr": [], "asr": [], "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": ""}], "pol": "pos|neg"}],
  "spatial": [{"subj": "p1", "op": "left_of|right_of|above|below|inside|near|behind|in_front_of", "obj": "o1", "pol": "pos|neg"}],
  "temporal": [{"first": "e1", "op": "before", "second": "e2"}]
}
Rules:
1. "vis" MUST contain real descriptive words/phrases copied or closely extracted from the user query (e.g. "woman in red shirt", "người đàn ông mở cửa"). NEVER output generic placeholders or template labels.
2. Extract wider spans that preserve negation tokens along with auxiliaries/adverbs (e.g. "is not really swimming", "không hề bơi"), as well as cardinality/digits along with classifiers and adjectives (e.g. "two brown dogs", "hai con chó nâu"). Never drop negation or quantity modifiers from a phrase.
3. Order events chronologically (invert "after"/"sau khi" so first occurs before second).
4. Put on-screen text in "ocr", spoken words/topics in "asr". Never invent OCR/ASR words not in the query.
5. Output ONLY valid JSON.

Example:
Query: "Người phụ nữ mặc áo đỏ đứng bên trái ô tô"
{"lang":"vi","events":[{"id":"e1","vis":"người phụ nữ mặc áo đỏ đứng bên trái ô tô","ocr":[],"asr":[],"objs":[{"id":"p1","cls":"phụ nữ","cnt":1,"color":"đỏ"},{"id":"o1","cls":"ô tô","cnt":1,"color":""}],"pol":"pos"}],"spatial":[{"subj":"p1","op":"left_of","obj":"o1","pol":"pos"}],"temporal":[]}"""

EVENT_CHUNK_V1_SYSTEM_PROMPT = """Split a video search description into chronological visual event chunks.
Output ONLY compact single-line JSON with a JSON array of strings under "events".
Example:
Query: "A dog runs across a yard and then jumps over a fence."
{"events":["A dog runs across a yard","The dog jumps over a fence"]}
Rules:
1. Split multi-action or multi-sentence queries into 2 to 6 concise chronological visual phrases (5-22 words each) in exact time order (invert "after"/"sau khi" clauses so the earlier event comes first); use 1 item only for single-action queries.
2. Preserve key actors/objects/negation and resolve pronouns briefly ("the man", "the woman").
3. Output ONLY {"events":[...]} as valid JSON, no markdown fences, no extra keys."""

EVENT_CHUNK_ALIGNED_V2_SYSTEM_PROMPT = """Rewrite each numbered sentence from a video description into a clean, self-contained visual event phrase.
Output ONLY compact single-line JSON: {"events":["event 1",...,"event K"]}
Example:
Input:
1. A man stands behind a couch.
2. He covers it with plastic.
{"events":["A man stands behind a couch","The man covers the couch with plastic"]}
Rules:
1. Return EXACTLY the same number of strings in "events" as the number of numbered input sentences (1..K), in the exact same order. Never split one sentence into two or merge two sentences into one.
2. Briefly resolve pronouns ("he", "she", "it", "they") using earlier context and trim filler ("is seen", "leads into") while preserving key actions/objects (5-26 words per item).
3. Output ONLY {"events":[...]} as valid JSON, no numbering prefixes, no markdown fences, no extra keys."""


def get_system_prompt_for_version(prompt_version: str = "compact-v1") -> str:
    """Return the system prompt corresponding to the given prompt_version."""
    if prompt_version == "event-chunk-aligned-v2":
        return EVENT_CHUNK_ALIGNED_V2_SYSTEM_PROMPT
    if prompt_version == "event-chunk-v1":
        return EVENT_CHUNK_V1_SYSTEM_PROMPT
    if prompt_version == "extractive-v2" or prompt_version.startswith(("extractive-", "lora-")):
        return EXTRACTIVE_V2_SYSTEM_PROMPT
    return COMPACT_WIRE_SYSTEM_PROMPT


_GENERIC_PLACEHOLDER_CLAUSES: frozenset[str] = frozenset(
    {
        "visual action clause",
        "visual clause",
        "action clause",
        "scene description",
        "visual scene",
        "action description",
        "scene",
        "event",
        "description",
        "placeholder",
        "exact visual words from query",
        "visual words from query",
    }
)
_GENERIC_EVENT_NUM_RE = re.compile(r"^event\s*\d+$")
_PLACEHOLDER_BRACKET_RE = re.compile(r"^[<\[][^>\]]+[>\]]$")
_GROUNDING_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "in", "on", "at", "of", "to", "for", "with", "by",
        "is", "are", "was", "were", "be", "and", "or", "as", "from", "that",
        "this", "it", "into", "about", "there", "who", "which",
        "va", "cua", "la", "co", "mot", "nhung", "cac", "dang", "da", "se",
        "trong", "tren", "duoi", "voi", "cho", "tu", "den", "khi", "roi",
        "nay", "kia", "do", "nguoi",
    }
)


def is_generic_placeholder_clause(clause: str) -> bool:
    """Return True if a visual clause is empty or a generic prompt template placeholder."""
    raw = unicodedata.normalize("NFC", str(clause or "")).strip()
    if not raw:
        return True
    if _PLACEHOLDER_BRACKET_RE.fullmatch(raw):
        return True
    normalized = _normalize_for_grounding(raw)
    if not normalized:
        return True
    if normalized in _GENERIC_PLACEHOLDER_CLAUSES:
        return True
    if _GENERIC_EVENT_NUM_RE.fullmatch(normalized):
        return True
    return False


def _meaningful_grounding_tokens(text: str) -> set[str]:
    """Extract diacritic-folded non-stopword tokens (>=2 chars) for extractive lexical overlap."""
    folded = fold_diacritics(_normalize_for_grounding(text))
    return {tok for tok in folded.split() if len(tok) >= 2 and tok not in _GROUNDING_STOPWORDS}


_CLAUSE_QUOTE_SPLIT_RE = re.compile(r'("[^"]*"|(?:^|(?<!\w))\'[^\']*\'(?!\w))')
_CLAUSE_TOKEN_RE = re.compile(r"[\w%]+(?:'[\w%]+)*")
_EN_ARTICLES: frozenset[str] = frozenset({"a", "an", "the"})
_LABEL_BEFORE_A: frozenset[str] = frozenset({
    "grade", "type", "part", "option", "plan", "vitamin", "level", "group", "class", "section", "category",
})


def canonical_clause_key(text: str, *, strip_articles: bool = True) -> tuple[str, ...]:
    """Build an order- and multiplicity-preserving token key for conservative clause dedup.

    Normalizes NFC, case, whitespace and outer punctuation, keeps quoted literals verbatim,
    and optionally removes unquoted English articles when safe while preserving order,
    repetitions, numbers, and negation tokens.
    """
    nfc = unicodedata.normalize("NFC", str(text or "")).strip().lower()
    nfc = re.sub(r"\s+", " ", nfc).strip(".,!?;:")
    if not nfc:
        return ()

    tokens: list[str] = []
    for segment in _CLAUSE_QUOTE_SPLIT_RE.split(nfc):
        if not segment:
            continue
        if len(segment) >= 2 and (
            (segment.startswith('"') and segment.endswith('"'))
            or (segment.startswith("'") and segment.endswith("'"))
        ):
            inner = re.sub(r"\s+", " ", segment[1:-1].strip())
            if inner:
                tokens.append(f"__quote__:{inner}")
            continue
        raw_toks = _CLAUSE_TOKEN_RE.findall(segment)
        for idx, tok in enumerate(raw_toks):
            if strip_articles and tok in _EN_ARTICLES:
                if tok == "a" and idx > 0 and raw_toks[idx - 1] in _LABEL_BEFORE_A:
                    tokens.append(tok)
                elif idx == len(raw_toks) - 1 and tok == "a" and len(raw_toks) >= 2:
                    tokens.append(tok)
                continue
            tokens.append(tok)
    return tuple(tokens)


def is_redundant_visual_clause(clause: str, original_query: str) -> bool:
    """Return True iff `clause` is equivalent to `original_query` under conservative normalization."""
    c_clean = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(clause or "")).strip().lower()).strip(".,!?;:")
    q_clean = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(original_query or "")).strip().lower()).strip(".,!?;:")
    if not c_clean:
        return True
    if c_clean == q_clean:
        return True
    c_key = canonical_clause_key(c_clean, strip_articles=True)
    q_key = canonical_clause_key(q_clean, strip_articles=True)
    return bool(c_key and c_key == q_key)

_VALID_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_QUOTED_RE = re.compile(r'["\']([^"\']+)["\']')
_NEGATION_RE = re.compile(
    r"\b(không|chưa|chẳng|đừng|without|not|no|never|didn't|doesn't|don't|cannot|can't)\b",
    re.IGNORECASE,
)
_TEMPORAL_CLAUSE_RE = re.compile(
    r"\b(sau khi|trước khi|sau đó|trong lúc|khi đang|kế tiếp|tiếp theo|rồi|after|before|and then|then|while|meanwhile|followed by)\b",
    re.IGNORECASE,
)
_EXPLICIT_MODAL_CUE_RE = re.compile(
    r"\b(chữ|biển|tiêu đề|logo|text|sign|caption|subtitle|title|nói|hét|kể|phỏng vấn|giảng|say|says|said|speak|speaking|talk|talking|"
    r"bên trái|bên phải|phía trên|phía dưới|bên trong|phía sau|đằng sau|phía trước|left of|right of|above|below|inside|behind|in front of)\b",
    re.IGNORECASE,
)
_FAST_BYPASS_MODAL_RE = re.compile(
    r"\b(chữ|biển|tiêu đề|logo|text|sign|caption|subtitle|title|nói|hét|kể|phỏng vấn|giảng|say|says|said|speak|speaking|talk|talking)\b",
    re.IGNORECASE,
)
_ACRONYM_OR_NUMBER_RE = re.compile(r"(?:\b[A-Z]{2,}[0-9]*\b|\d+%?)")


def _is_proper_noun_token(word: str) -> bool:
    clean = word.strip(".,!?;:\"'()[]{}")
    return len(clean) >= 2 and clean[0].isupper() and any(ch.islower() for ch in clean[1:])

# Minimal bilingual bridge for lexical grounding check of translated OCR/ASR phrases
_BILINGUAL_GROUNDING_SYNONYMS: dict[str, tuple[str, ...]] = {
    "weather": ("thời tiết", "thoi tiet"),
    "thời tiết": ("weather",),
    "hello": ("xin chào", "xin chao"),
    "xin chào": ("hello", "hi"),
    "sale": ("giảm giá", "giam gia", "khuyến mãi"),
    "breaking news": ("tin nóng", "tin mới"),
    "news": ("tin tức", "tin tuc", "bản tin"),
}


def _sanitize_id(raw_id: Any, prefix: str = "e") -> str:
    text = str(raw_id or "").strip().lower()
    text = re.sub(r"[^a-z0-9_]", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text or not text[0].isalpha():
        text = f"{prefix}_{text}" if text else f"{prefix}_1"
    if not _VALID_ID_RE.match(text):
        return f"{prefix}_1"
    return text


_RECONCILE_AFTER_RE = re.compile(r"\b(?:after|sau\s+khi)\b", flags=re.IGNORECASE)
_RECONCILE_AFTER_FORWARD_RE = re.compile(
    r"\b(?:after\s+that|afterwards?|sau\s+đó|sau\s+nay)\b",
    flags=re.IGNORECASE,
)
_RECONCILE_WHILE_RE = re.compile(
    r"\b(?:while|meanwhile|trong\s+lúc|trong\s+khi|khi\s+đang)\b",
    flags=re.IGNORECASE,
)
_RECONCILE_SEQ_CUE_RE = re.compile(
    r"\b(?:then|and\s+then|next|finally|sau\s+đó|rồi|cuối\s+cùng)\b",
    flags=re.IGNORECASE,
)


def _locate_chunk_span_in_query(
    chunk: str,
    q_low: str,
    *,
    shared_stems: set[str] | None = None,
) -> tuple[int, int] | None:
    """Locate approximate `(start_char, end_char)` span of `chunk` inside `q_low`."""
    toks = [t for t in _meaningful_grounding_tokens(chunk) if len(t) >= 3]
    if not toks:
        return None
    unique_toks = [t for t in toks if not shared_stems or t[:4] not in shared_stems]
    cand_toks = unique_toks if unique_toks else toks
    hits: list[tuple[int, int]] = []
    for tok in cand_toks:
        m = re.search(rf"\b{re.escape(tok[:4])}\w*", q_low)
        if m:
            hits.append((m.start(), m.end()))
    if not hits:
        return None
    starts = sorted(h[0] for h in hits)
    ends = sorted(h[1] for h in hits)
    return int(starts[0]), int(ends[-1])


def _reconcile_llm_chunk_order_and_relations(
    chunks: list[str],
    norm_query: str,
) -> tuple[list[str], list[str]]:
    """Reconcile surface-order 'B after A' inversions and preserve 'while' simultaneous relations."""
    if len(chunks) <= 1:
        return list(chunks), []
    q_low = unicodedata.normalize("NFC", str(norm_query or "")).lower()
    ordered = list(chunks)
    stem_counts: dict[str, int] = {}
    for ch in ordered:
        for st in {t[:4] for t in _meaningful_grounding_tokens(ch) if len(t) >= 3}:
            stem_counts[st] = stem_counts.get(st, 0) + 1
    shared_stems = {st for st, cnt in stem_counts.items() if cnt > 1}
    spans = [_locate_chunk_span_in_query(ch, q_low, shared_stems=shared_stems) for ch in ordered]
    ops = ["before"] * (len(ordered) - 1)

    for i in range(len(ordered) - 1):
        sp_a, sp_b = spans[i], spans[i + 1]
        if sp_a is None or sp_b is None:
            continue
        # Only inspect pairs that still follow surface query order (avoid double-swapping already inverted pairs)
        med_a = 0.5 * (sp_a[0] + sp_a[1])
        med_b = 0.5 * (sp_b[0] + sp_b[1])
        if med_a >= med_b:
            continue
        gap_s = min(sp_a[1], sp_b[0])
        gap_e = max(sp_a[1], sp_b[0])
        between = q_low[gap_s:gap_e] if gap_e > gap_s else q_low[sp_a[0] : sp_b[1]]
        if _RECONCILE_AFTER_RE.search(between) and not _RECONCILE_AFTER_FORWARD_RE.search(between):
            ordered[i], ordered[i + 1] = ordered[i + 1], ordered[i]
            spans[i], spans[i + 1] = spans[i + 1], spans[i]
            ops[i] = "before"
        elif _RECONCILE_WHILE_RE.search(between) and not _RECONCILE_SEQ_CUE_RE.search(between):
            ops[i] = "simultaneous"

    return ordered, ops


def _extract_json_block(raw_response: str) -> str:
    text = raw_response.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _strip_quoted_segments(query: str) -> str:
    return _QUOTED_RE.sub(" ", query)


def _normalize_for_grounding(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower().strip()
    cleaned = re.sub(r"[^\w\s%]", " ", nfc)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_xanh_ambiguous(query: str, color_val: str | None = None) -> bool:
    q_low = unicodedata.normalize("NFC", query).lower()
    disambiguated = any(
        term in q_low
        for term in ("xanh dương", "xanh nước biển", "xanh da trời", "xanh lá", "xanh lục")
    )
    if disambiguated:
        return False
    if color_val and color_val.strip().lower() == "xanh":
        return True
    return bool(re.search(r"\bxanh\b", q_low))


_FALLBACK_EVENT_SPLIT_RE = re.compile(
    r"(?:\s*;\s*"
    r"|(?:,\s*|\s+)(?:"
    r"and\s+then|then|next|afterwards?|finally|followed\s+by|at\s+the\s+end|midway(?:\s+through)?|meanwhile"
    r"|sau\s+đó|tiếp\s+theo|tiếp\s+đó|rồi\s+sau\s+đó|rồi|cuối\s+cùng|sau\s+khi|khi\s+kết\s+thúc|đầu\s+tiên|trong\s+khi"
    r")\b[\s,]*)",
    flags=re.IGNORECASE | re.UNICODE,
)


def split_fallback_event_clauses(query: str, max_clauses: int = 16) -> list[str]:
    """Deterministic multi-event splitter for EN/VI run-on queries when LLM parser falls back."""
    chain, _ = split_event_clauses_with_relations(query, max_clauses=max_clauses)
    return [ec.text for ec in chain]


def _ground_span(candidate: str, original_query: str) -> str:
    """Return an exact substring of original_query matching candidate, or '' if paraphrased/translated."""
    if not candidate:
        return ""
    if candidate in original_query:
        return candidate
    idx = original_query.lower().find(candidate.lower())
    if idx != -1:
        return original_query[idx : idx + len(candidate)]
    return ""


@dataclass(frozen=True)
class ComplexityDecision:
    """Output of QueryComplexityGate classifying a query into short/medium/long tiers."""

    tier: str  # "short", "medium", "long"
    routing_mode: str  # "fast_rule", "tri_modal_broadcast", "llm_compact"
    word_count: int
    temporal_clause_count: int
    has_tri_modal_signals: bool


class QueryComplexityGate:
    """Classifies queries into short (1-4w), medium (5-18w), or long (>18w or >=2 temporal clauses)."""

    def classify(self, query: str) -> ComplexityDecision:
        norm = normalize_text(query)
        words = norm.split()
        word_count = len(words)
        temporal_matches = _TEMPORAL_CLAUSE_RE.findall(norm)
        temporal_count = len(temporal_matches)

        if word_count > 18 or temporal_count >= 2:
            return ComplexityDecision(
                tier="long",
                routing_mode="llm_compact",
                word_count=word_count,
                temporal_clause_count=temporal_count,
                has_tri_modal_signals=False,
            )

        if word_count <= 4 and temporal_count == 0:
            has_quotes = bool(_QUOTED_RE.search(norm))
            has_acronym_or_num = bool(_ACRONYM_OR_NUMBER_RE.search(norm))
            has_modal_cue = bool(_EXPLICIT_MODAL_CUE_RE.search(norm))
            # Check proper nouns: any mid-sentence capitalized word OR >=2 capitalized words
            cap_words = [w for w in words if _is_proper_noun_token(w)]
            mid_cap = any(_is_proper_noun_token(w) for w in words[1:]) if len(words) > 1 else False
            has_proper_noun = mid_cap or len(cap_words) >= 2

            has_tri_modal = has_quotes or has_acronym_or_num or has_modal_cue or has_proper_noun
            routing_mode = "tri_modal_broadcast" if has_tri_modal else "fast_rule"
            return ComplexityDecision(
                tier="short",
                routing_mode=routing_mode,
                word_count=word_count,
                temporal_clause_count=temporal_count,
                has_tri_modal_signals=has_tri_modal,
            )

        return ComplexityDecision(
            tier="medium",
            routing_mode="llm_compact",
            word_count=word_count,
            temporal_clause_count=temporal_count,
            has_tri_modal_signals=False,
        )


class DeadlineStoppingCriteria:
    """Stop HuggingFace generation at the current token once monotonic time reaches deadline."""

    def __init__(self, deadline_monotonic: float) -> None:
        self.deadline_monotonic = float(deadline_monotonic)

    def __call__(self, input_ids: Any, scores: Any = None, **kwargs: Any) -> Any:
        is_done = time.monotonic() >= self.deadline_monotonic
        if hasattr(input_ids, "shape") and hasattr(input_ids, "device"):
            import torch  # type: ignore

            return torch.full((input_ids.shape[0],), is_done, device=input_ids.device, dtype=torch.bool)
        return bool(is_done)


class LocalSmallLLMBackend:
    """Lazy-loading local Small-LLM adapter (llama_cpp GGUF or transformers) with hard deadline_ms guard."""

    DEFAULT_MODELS_DIR = Path("models/llm")
    DEFAULT_MODEL_REVISION = "qwen2.5-1.5b-instruct"
    DEFAULT_CUDA_DEADLINE_MS = 250
    DEFAULT_CPU_DEADLINE_MS = 5000
    DEFAULT_MAX_NEW_TOKENS = 96

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch  # type: ignore

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def __init__(
        self,
        model_path: str | Path | None = None,
        backend: str = "auto",
        model_revision: str | None = None,
        deadline_ms: int | None = None,
        enabled: bool | None = None,
        generate_fn: Callable[[str], str] | None = None,
        n_ctx: int = 512,
        n_threads: int | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        prompt_version: str = "compact-v1",
        quant: str = "auto",
        n_gpu_layers: int | None = None,
        attn_implementation: str | None = "sdpa",
    ):
        env_path = os.environ.get("VIDENTRA_LLM_MODEL_PATH")
        resolved_path = model_path if model_path is not None else env_path
        self.model_path: Path | None = Path(resolved_path) if resolved_path else None
        self.backend = backend
        self.prompt_version = prompt_version
        env_quant = os.environ.get("VIDENTRA_LLM_QUANT", "").strip().lower()
        q_raw = str(quant or env_quant or "auto").strip().lower()
        if q_raw not in ("auto", "nf4_4bit", "fp16"):
            q_raw = "auto"
        self.quant: str = q_raw
        self.n_gpu_layers: int = (
            int(n_gpu_layers)
            if n_gpu_layers is not None
            else (-1 if self._has_cuda() else 0)
        )
        self.attn_implementation: str | None = (
            str(attn_implementation).strip() if attn_implementation else None
        )
        self._loaded_quant: str | None = None
        self._model_revision_is_default = model_revision is None
        if model_revision is not None:
            self.model_revision = model_revision
        else:
            discovered = self._discover_model_path()
            if discovered is not None:
                self.model_revision = discovered.stem if discovered.is_file() else discovered.name
            else:
                self.model_revision = self.DEFAULT_MODEL_REVISION

        if deadline_ms is not None:
            self.deadline_ms = max(1, int(deadline_ms))
        else:
            env_deadline = os.environ.get("VIDENTRA_LLM_DEADLINE_MS", "").strip()
            if env_deadline:
                self.deadline_ms = max(1, int(env_deadline))
            else:
                self.deadline_ms = (
                    self.DEFAULT_CUDA_DEADLINE_MS if self._has_cuda() else self.DEFAULT_CPU_DEADLINE_MS
                )

        if enabled is not None:
            self.enabled = bool(enabled)
        elif generate_fn is not None:
            self.enabled = True
        else:
            env_enabled = os.environ.get("VIDENTRA_LLM_ENABLED", "").strip().lower()
            if env_enabled in ("1", "true", "yes", "on"):
                self.enabled = True
            elif env_enabled in ("0", "false", "no", "off"):
                self.enabled = False
            else:
                # Auto-enable on CUDA when local weights are present; fall back to rules on CPU.
                self.enabled = bool(self._has_cuda() and self._discover_model_path() is not None)
        self.generate_fn = generate_fn
        self.n_ctx = n_ctx
        self.n_threads = (
            max(1, int(n_threads))
            if n_threads is not None
            else max(2, min(4, (os.cpu_count() or 4) // 2))
        )
        self.max_new_tokens = max(1, int(max_new_tokens))

        self._loaded_backend: str | None = None
        self._llama_model: Any = None
        self._hf_tokenizer: Any = None
        self._hf_model: Any = None
        self._load_attempted: bool = False
        self._available: bool = False
        self._infer_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="videntra-llm")

    def _discover_model_path(self) -> Path | None:
        if self.model_path is not None:
            return self.model_path if self.model_path.exists() else None
        if not self.DEFAULT_MODELS_DIR.exists():
            return None
        patterns = (
            ("*qwen2.5*1.5b*.gguf", "*.gguf", "*qwen2.5*1.5b*", "*qwen2.5*0.5b*", "*")
            if self.backend in ("auto", "llama_cpp")
            else ("*qwen2.5*1.5b*", "*qwen2.5*0.5b*", "*.gguf", "*")
        )
        for pattern in patterns:
            matches = [
                m
                for m in sorted(self.DEFAULT_MODELS_DIR.glob(pattern))
                if not m.name.startswith(".")
            ]
            if matches:
                return matches[0]
        return None

    def _ensure_loaded(self) -> bool:
        if self.generate_fn is not None:
            self._available = True
            self._loaded_backend = "custom"
            return True
        if self._load_attempted:
            return self._available

        self._load_attempted = True
        discovered = self._discover_model_path()
        if discovered is None:
            self._available = False
            return False
        if self._model_revision_is_default:
            self.model_revision = discovered.stem if discovered.is_file() else discovered.name

        # Try llama_cpp first for GGUF files
        if self.backend in ("auto", "llama_cpp") and discovered.is_file() and discovered.suffix.lower() == ".gguf":
            try:
                from llama_cpp import Llama  # type: ignore

                llama_kw: dict[str, Any] = {
                    "model_path": str(discovered),
                    "n_ctx": self.n_ctx,
                    "n_threads": self.n_threads,
                    "n_gpu_layers": self.n_gpu_layers,
                    "verbose": False,
                }
                self._llama_model = Llama(**llama_kw)
                self._loaded_backend = "llama_cpp"
                self._loaded_quant = "gguf_gpu" if self.n_gpu_layers != 0 else "gguf_cpu"
                self._available = True
                return True
            except Exception:
                pass

        # Try transformers for HuggingFace directory
        if self.backend in ("auto", "transformers") and discovered.is_dir():
            try:
                import torch  # type: ignore
                from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

                self._hf_tokenizer = AutoTokenizer.from_pretrained(str(discovered), local_files_only=True)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                use_nf4 = False
                if device == "cuda":
                    if self.quant == "nf4_4bit":
                        use_nf4 = True
                    elif self.quant == "auto":
                        try:
                            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
                            use_nf4 = vram_gb <= 8.5
                        except Exception:
                            use_nf4 = False

                attn_kw = (
                    {"attn_implementation": self.attn_implementation}
                    if (device == "cuda" and self.attn_implementation)
                    else {}
                )
                model = None
                if use_nf4:
                    try:
                        from transformers import BitsAndBytesConfig  # type: ignore

                        bnb_cfg = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_use_double_quant=True,
                        )
                        try:
                            model = AutoModelForCausalLM.from_pretrained(
                                str(discovered),
                                local_files_only=True,
                                quantization_config=bnb_cfg,
                                device_map="cuda:0",
                                **attn_kw,
                            )
                        except TypeError:
                            model = AutoModelForCausalLM.from_pretrained(
                                str(discovered),
                                local_files_only=True,
                                quantization_config=bnb_cfg,
                                device_map="cuda:0",
                            )
                        self._loaded_quant = "nf4_4bit"
                    except Exception:
                        model = None

                if model is None:
                    dtype = torch.float16 if device == "cuda" else torch.float32
                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            str(discovered),
                            local_files_only=True,
                            torch_dtype=dtype,
                            **attn_kw,
                        ).to(device)
                    except TypeError:
                        model = AutoModelForCausalLM.from_pretrained(
                            str(discovered),
                            local_files_only=True,
                            torch_dtype=dtype,
                        ).to(device)
                    if device == "cpu":
                        model = self._quantize_cpu_model(model, torch)
                        self._loaded_quant = "int8_cpu"
                    else:
                        self._loaded_quant = "fp16"

                model.eval()
                self._hf_model = model
                self._loaded_backend = "transformers"
                self._available = True
                return True
            except Exception:
                pass

        self._available = False
        return False

    @property
    def is_loaded(self) -> bool:
        """Return True once LLM weights or custom generate_fn are ready in memory."""
        return bool(
            self._available
            and (
                self._hf_model is not None
                or self._llama_model is not None
                or self.generate_fn is not None
            )
        )

    def preload(self) -> bool:
        """Eagerly load LLM weights into memory when enabled."""
        if not self.enabled:
            return False
        return bool(self._ensure_loaded())

    @staticmethod
    def _quantize_cpu_model(model: Any, torch_module: Any) -> Any:
        """Apply dynamic int8 quantization on CPU Linear layers with safe fallback."""
        try:
            ao_quant = getattr(getattr(torch_module, "ao", None), "quantization", None)
            if ao_quant is not None and hasattr(ao_quant, "quantize_dynamic"):
                return ao_quant.quantize_dynamic(
                    model,
                    {torch_module.nn.Linear},
                    dtype=torch_module.qint8,
                )
            legacy_quant = getattr(torch_module, "quantization", None)
            if legacy_quant is not None and hasattr(legacy_quant, "quantize_dynamic"):
                return legacy_quant.quantize_dynamic(
                    model,
                    {torch_module.nn.Linear},
                    dtype=torch_module.qint8,
                )
        except Exception:
            pass
        return model

    def _invoke_sync(
        self,
        prompt: str,
        deadline_monotonic: float | None = None,
        system_prompt: str | None = None,
    ) -> str:
        if self.generate_fn is not None:
            return self.generate_fn(prompt)

        resolved_system_prompt = (
            system_prompt
            if system_prompt is not None
            else get_system_prompt_for_version(self.prompt_version)
        )

        if self._loaded_backend == "llama_cpp" and self._llama_model is not None:
            chat_kw: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": resolved_system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": self.max_new_tokens,
                "response_format": {"type": "json_object"},
            }
            try:
                res = self._llama_model.create_chat_completion(**chat_kw)
            except TypeError:
                chat_kw.pop("response_format", None)
                res = self._llama_model.create_chat_completion(**chat_kw)
            return res["choices"][0]["message"]["content"]

        if self._loaded_backend == "transformers" and self._hf_model is not None and self._hf_tokenizer is not None:
            import torch  # type: ignore

            messages = [
                {"role": "system", "content": resolved_system_prompt},
                {"role": "user", "content": prompt},
            ]
            text = self._hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._hf_tokenizer([text], return_tensors="pt").to(self._hf_model.device)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
            }
            if deadline_monotonic is not None:
                from transformers import StoppingCriteriaList  # type: ignore

                gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [DeadlineStoppingCriteria(deadline_monotonic)]
                )
            eos_id = getattr(self._hf_tokenizer, "eos_token_id", None)
            if eos_id is not None:
                gen_kwargs["pad_token_id"] = eos_id
            with torch.no_grad():
                outputs = self._hf_model.generate(**inputs, **gen_kwargs)
            gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
            return self._hf_tokenizer.decode(gen_ids, skip_special_tokens=True)

        raise RuntimeError("No LLM backend loaded")

    def generate(
        self,
        prompt: str,
        deadline_ms: int | None = None,
        system_prompt: str | None = None,
    ) -> str | None:
        """Run inference with hard deadline_ms timeout guard. Returns None if disabled/unavailable."""
        if not self.enabled:
            return None
        if not self._ensure_loaded():
            return None

        eff_deadline_ms = self.deadline_ms if deadline_ms is None else max(1, int(deadline_ms))
        if not self._infer_lock.acquire(blocking=False):
            raise TimeoutError(
                f"LocalSmallLLMBackend is busy with an in-flight request (deadline_ms={eff_deadline_ms})"
            )

        soft_deadline_ms = eff_deadline_ms - 150 if eff_deadline_ms >= 500 else eff_deadline_ms
        deadline_monotonic = time.monotonic() + (soft_deadline_ms / 1000.0)

        def _run_guarded() -> str:
            try:
                return self._invoke_sync(
                    prompt,
                    deadline_monotonic=deadline_monotonic,
                    system_prompt=system_prompt,
                )
            finally:
                self._infer_lock.release()

        try:
            future = self._executor.submit(_run_guarded)
        except Exception:
            self._infer_lock.release()
            raise

        try:
            return future.result(timeout=eff_deadline_ms / 1000.0)
        except FuturesTimeoutError as exc:
            raise TimeoutError(f"LocalSmallLLMBackend exceeded deadline_ms={eff_deadline_ms}") from exc

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        system_prompts: Sequence[str] | None = None,
        batch_size: int = 4,
        max_new_tokens: int | None = None,
    ) -> list[str | None]:
        """Run left-padded batched generation on transformers backend with OOM step-down."""
        if not prompts:
            return []
        if not self.enabled or not self._ensure_loaded():
            return [None] * len(prompts)

        eff_max_tokens = self.max_new_tokens if max_new_tokens is None else max(1, int(max_new_tokens))
        sys_list = (
            [str(s) for s in system_prompts]
            if system_prompts is not None
            else [get_system_prompt_for_version(self.prompt_version)] * len(prompts)
        )
        if self._loaded_backend != "transformers" or self._hf_model is None or self._hf_tokenizer is None:
            out: list[str | None] = []
            for p, sp in zip(prompts, sys_list):
                try:
                    out.append(self.generate(p, system_prompt=sp))
                except Exception:
                    out.append(None)
            return out

        import torch  # type: ignore

        tok = self._hf_tokenizer
        orig_side = getattr(tok, "padding_side", "right")
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token = tok.eos_token
        results: list[str | None] = [None] * len(prompts)
        eff_bs = max(1, int(batch_size))
        eos_id = getattr(tok, "eos_token_id", None)

        def _run_slice(indices: list[int]) -> list[str]:
            texts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_list[i]}, {"role": "user", "content": prompts[i]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for i in indices
            ]
            tok.padding_side = "left"
            inputs = tok(texts, padding=True, return_tensors="pt").to(self._hf_model.device)
            in_len = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {"max_new_tokens": eff_max_tokens, "do_sample": False}
            if eos_id is not None:
                gen_kwargs["pad_token_id"] = eos_id
            with torch.inference_mode():
                outputs = self._hf_model.generate(**inputs, **gen_kwargs)
            return [tok.decode(outputs[row_i, in_len:], skip_special_tokens=True) for row_i in range(len(indices))]

        try:
            with self._infer_lock:
                idx_cursor = 0
                while idx_cursor < len(prompts):
                    sub = list(range(idx_cursor, min(len(prompts), idx_cursor + eff_bs)))
                    try:
                        sub_out = _run_slice(sub)
                        for idx_i, txt in zip(sub, sub_out):
                            results[idx_i] = txt
                        idx_cursor += len(sub)
                    except Exception as exc:
                        if "out of memory" in str(exc).lower() and len(sub) > 1:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            eff_bs = max(1, len(sub) // 2)
                            continue
                        if len(sub) > 1:
                            eff_bs = 1
                            continue
                        results[sub[0]] = None
                        idx_cursor += 1
        finally:
            tok.padding_side = orig_side
        return results

    def unload(self) -> None:
        """Release loaded LLM weights and reclaim CUDA VRAM."""
        import gc

        self._llama_model = None
        self._hf_model = None
        self._hf_tokenizer = None
        self._loaded_backend = None
        self._load_attempted = False
        self._available = False
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def close(self) -> None:
        """Shut down the single reusable inference executor and unload model weights."""
        self.unload()
        self._executor.shutdown(wait=False)


def _topological_event_order(
    event_ids: list[str],
    temporal_edges: list[tuple[str, str]],
) -> list[str]:
    """Return event_ids sorted topologically by `before` edges; raises ValueError on cycle."""
    if not event_ids:
        return []
    id_set = set(event_ids)
    adj: dict[str, list[str]] = {eid: [] for eid in event_ids}
    indeg: dict[str, int] = {eid: 0 for eid in event_ids}

    for first, second in temporal_edges:
        if first in id_set and second in id_set and first != second:
            if second not in adj[first]:
                adj[first].append(second)
                indeg[second] += 1
        elif first == second and first in id_set:
            raise ValueError(f"Self-loop temporal cycle on event {first}")

    # Preserve original relative order for tie-breaking
    order_idx = {eid: idx for idx, eid in enumerate(event_ids)}
    ready = sorted((eid for eid, deg in indeg.items() if deg == 0), key=lambda x: order_idx[x])
    queue = deque(ready)
    sorted_ids: list[str] = []

    while queue:
        curr = queue.popleft()
        sorted_ids.append(curr)
        newly_ready: list[str] = []
        for nxt in adj[curr]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                newly_ready.append(nxt)
        for nxt in sorted(newly_ready, key=lambda x: order_idx[x]):
            queue.append(nxt)

    if len(sorted_ids) != len(event_ids):
        raise ValueError("Temporal DAG cycle detected")
    return sorted_ids


_VALID_COCO_CLASSES: frozenset[str] = VALID_COCO_CLASSES
_resolve_coco_class = resolve_coco_class


def expand_compact_wire_to_query_graph(
    compact: CompactDecomposedQuery | dict[str, Any],
    original_query: str,
    model_revision: str | None = None,
    prompt_version: str = "compact-v1",
    query_length_tier: str = "medium",
    routing_mode: str = "llm_compact",
) -> tuple[QueryGraph, ModalityRoutingPlan]:
    """Deterministically expand ~60-100 token Compact Wire JSON into QueryGraph v1 + ModalityRoutingPlan."""
    wire = compact if isinstance(compact, CompactDecomposedQuery) else CompactDecomposedQuery.from_dict(compact)

    lang = wire.lang if wire.lang in ("vi", "en", "mixed", "unknown") else (
        "vi" if has_vietnamese_diacritics(original_query) else "en"
    )

    entities: list[Entity] = []
    seen_entity_ids: set[str] = set()
    raw_object_requirements: list[dict[str, Any]] = []
    ambiguities: list[str] = []

    predicates: list[Predicate] = []
    event_primary_pred: dict[str, str] = {}
    event_visual_clause: dict[str, str] = {}
    raw_event_ids: list[str] = []
    ocr_phrases: list[str] = []
    asr_phrases: list[str] = []

    for ev_idx, ev in enumerate(wire.events, start=1):
        ev_id = _sanitize_id(ev.get("id") or f"e{ev_idx}", prefix="e")
        while ev_id in event_primary_pred:
            ev_id = f"{ev_id}_{ev_idx}"
        raw_event_ids.append(ev_id)

        pol_raw = str(ev.get("pol", "pos")).lower()
        pol = "negative" if pol_raw in ("neg", "negative") else "positive"

        ev_entity_ids: list[str] = []
        for obj_idx, obj in enumerate(ev.get("objs") or [], start=1):
            if not isinstance(obj, dict):
                continue
            ent_id = _sanitize_id(obj.get("id") or f"obj_{ev_idx}_{obj_idx}", prefix="o")
            raw_cls = str(obj.get("cls", "object")).strip().lower()
            coco_cls = resolve_coco_class(raw_cls)
            display_cls = coco_cls or COCO_SYNONYM_MAP.get(raw_cls, raw_cls)
            span = _ground_span(str(obj.get("span") or display_cls), original_query)
            ent_type = "person" if coco_cls == "person" else "object"
            cnt = int(obj.get("cnt", 1) or 1)
            color_raw = str(obj.get("color") or "").strip()

            attrs: list[EntityAttribute] = []
            uncertainty: list[str] = []
            if cnt > 1:
                attrs.append(EntityAttribute(name="cardinality", value=str(cnt), source_span=span))
            if color_raw:
                can_color = canonicalize_color(color_raw)
                attrs.append(EntityAttribute(name="color", value=can_color, source_span=span))
                if _is_xanh_ambiguous(original_query, color_raw):
                    uncertainty.append("blue_or_green")
                    if "blue_or_green" not in ambiguities:
                        ambiguities.append("blue_or_green")

            if ent_id not in seen_entity_ids:
                seen_entity_ids.add(ent_id)
                entities.append(
                    Entity(
                        id=ent_id,
                        type=ent_type,
                        mention=span,
                        attributes=attrs,
                        coreference_of=None,
                        uncertainty=uncertainty,
                    )
                )
                raw_object_requirements.append(
                    {
                        "id": ent_id,
                        "class": raw_cls,
                        "count": cnt,
                        "color": color_raw,
                        "span": span,
                    }
                )
            ev_entity_ids.append(ent_id)

        vis_text = str(ev.get("vis") or "").strip()
        if vis_text:
            vis_pred_id = _sanitize_id(f"{ev_id}_vis", prefix="p")
            roles: dict[str, str] = {}
            if ev_entity_ids:
                roles["subject"] = ev_entity_ids[0]
            if len(ev_entity_ids) > 1:
                roles["object"] = ev_entity_ids[1]
            predicates.append(
                Predicate(
                    id=vis_pred_id,
                    kind="action",
                    operator="visual_event",
                    roles=roles,
                    value=vis_text,
                    source_span=_ground_span(str(ev.get("span") or vis_text), original_query),
                    polarity=pol,
                    modality_options=[["visual"]],
                )
            )
            event_primary_pred[ev_id] = vis_pred_id
            event_visual_clause[ev_id] = vis_text

        for ocr_idx, ocr_val in enumerate(ev.get("ocr") or [], start=1):
            ocr_str = str(ocr_val).strip()
            if not ocr_str:
                continue
            ocr_phrases.append(ocr_str)
            ocr_pred_id = _sanitize_id(f"{ev_id}_ocr_{ocr_idx}", prefix="p")
            predicates.append(
                Predicate(
                    id=ocr_pred_id,
                    kind="ocr",
                    operator="exact_text",
                    roles={},
                    value=ocr_str,
                    source_span=_ground_span(ocr_str, original_query),
                    polarity=pol,
                    modality_options=[["ocr"]],
                )
            )
            event_primary_pred.setdefault(ev_id, ocr_pred_id)

        for asr_idx, asr_val in enumerate(ev.get("asr") or [], start=1):
            asr_str = str(asr_val).strip()
            if not asr_str:
                continue
            asr_phrases.append(asr_str)
            asr_pred_id = _sanitize_id(f"{ev_id}_asr_{asr_idx}", prefix="p")
            predicates.append(
                Predicate(
                    id=asr_pred_id,
                    kind="asr",
                    operator="semantic_phrase",
                    roles={},
                    value=asr_str,
                    source_span=_ground_span(asr_str, original_query),
                    polarity=pol,
                    modality_options=[["asr", "audio_visual"]],
                )
            )
            event_primary_pred.setdefault(ev_id, asr_pred_id)

    has_spatial = False
    for sp_idx, sp in enumerate(wire.spatial, start=1):
        op_raw = str(sp.get("op") or "").strip()
        if not op_raw:
            continue
        has_spatial = True
        can_op = canonicalize_spatial(op_raw)
        subj = _sanitize_id(sp.get("subj") or "", prefix="o") if sp.get("subj") else ""
        obj = _sanitize_id(sp.get("obj") or "", prefix="o") if sp.get("obj") else ""
        roles = {}
        if subj and subj in seen_entity_ids:
            roles["subject"] = subj
        if obj and obj in seen_entity_ids:
            roles["object"] = obj
        pol = "negative" if str(sp.get("pol", "pos")).lower() in ("neg", "negative") else "positive"
        predicates.append(
            Predicate(
                id=_sanitize_id(f"spatial_{sp_idx}", prefix="s"),
                kind="spatial",
                operator=can_op,
                roles=roles,
                value=None,
                source_span=_ground_span(str(sp.get("span") or ""), original_query),
                polarity=pol,
                modality_options=[["visual"]],
            )
        )

    temporal_edges: list[tuple[str, str]] = []
    has_temporal_preds = False
    for t_idx, tm in enumerate(wire.temporal, start=1):
        first_raw = _sanitize_id(tm.get("first") or "", prefix="e")
        second_raw = _sanitize_id(tm.get("second") or "", prefix="e")
        op_raw = str(tm.get("op") or "before").strip().lower()
        if op_raw == "after":
            first_raw, second_raw = second_raw, first_raw
            norm_op = "before"
        elif op_raw in ("before", "then", "followed_by", "next", "precedes"):
            norm_op = "before"
        elif op_raw in ("simultaneous", "while", "meanwhile", "during", "concurrent", "at_the_same_time"):
            norm_op = "simultaneous"
        else:
            norm_op = "unknown"

        if norm_op == "before":
            temporal_edges.append((first_raw, second_raw))

        ev_a = event_primary_pred.get(first_raw)
        ev_b = event_primary_pred.get(second_raw)
        if ev_a and ev_b:
            has_temporal_preds = True
            predicates.append(
                Predicate(
                    id=_sanitize_id(f"temporal_{t_idx}", prefix="t"),
                    kind="temporal",
                    operator=norm_op,
                    roles={"event_a": ev_a, "event_b": ev_b},
                    value=None,
                    source_span=_ground_span(str(tm.get("span") or ""), original_query),
                    polarity="positive",
                    modality_options=[["visual"]],
                )
            )

    # Order visual clauses chronologically if temporal edges form a valid DAG
    try:
        ordered_ev_ids = _topological_event_order(raw_event_ids, temporal_edges)
    except ValueError:
        ordered_ev_ids = raw_event_ids

    visual_clauses = tuple(
        event_visual_clause[eid] for eid in ordered_ev_ids if eid in event_visual_clause
    )
    if not visual_clauses:
        visual_clauses = (original_query,)

    if not predicates:
        predicates.append(
            Predicate(
                id="action_main",
                kind="action",
                operator="generic_action",
                roles={},
                value=original_query,
                source_span=original_query,
                polarity="positive",
                modality_options=[["visual"]],
            )
        )

    root_node = LogicNode(
        id="node_root",
        op="AND",
        children=[p.id for p in predicates],
    )
    meta = ParserMetadata(
        status="validated",
        model_revision=model_revision,
        prompt_version=prompt_version,
        confidence_kind="uncalibrated",
    )
    qg = QueryGraph(
        original_query=original_query,
        language=lang,
        entities=entities,
        predicates=predicates,
        logic=[root_node],
        root_id="node_root",
        ambiguities=ambiguities,
        residual_constraints=[],
        parser=meta,
        schema_version="1.0",
    )

    object_requirements = normalize_object_requirements(raw_object_requirements)
    plan = ModalityRoutingPlan(
        original_query=original_query,
        query_length_tier=query_length_tier,
        visual_clauses=visual_clauses,
        ocr_phrases=tuple(dict.fromkeys(ocr_phrases)),
        asr_phrases=tuple(dict.fromkeys(asr_phrases)),
        object_requirements=tuple(object_requirements),
        has_explicit_ocr_intent=bool(ocr_phrases),
        has_explicit_asr_intent=bool(asr_phrases),
        has_spatial_constraints=has_spatial,
        has_temporal_constraints=has_temporal_preds or bool(temporal_edges),
        query_graph=qg,
        routing_mode=routing_mode,
    )
    return qg, plan


_EXTRACTIVE_AUX_WORDS: frozenset[str] = frozenset(
    {"a", "an", "the", "is", "are", "was", "were", "be", "being", "been"}
)
_EXTRACTIVE_MODAL_BRIDGE_WORDS: frozenset[str] = frozenset(
    {
        "say", "says", "said", "saying", "speak", "speaks", "speaking",
        "read", "reads", "reading", "with", "text", "sign", "caption", "subtitle", "title",
        "nói", "kể", "hét", "đọc", "chữ", "biển", "tiêu", "đề",
    }
)
_CARDINALITY_WORDS: frozenset[str] = frozenset(
    {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "several", "many", "multiple", "couple", "pair", "both",
        "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười", "nhiều", "vài", "cặp", "đôi",
    }
)
_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "without", "neither", "nor", "none",
        "didn't", "doesn't", "don't", "cannot", "can't", "won't", "isn't", "aren't", "wasn't", "weren't",
        "không", "chưa", "chẳng", "đừng", "chớ",
    }
)


_EXTRACTIVE_TOKEN_RE = re.compile(r"[\w%]+(?:'[\w%]+)*")
_QUOTED_SPAN_RE = re.compile(r'"[^"]*"|(?:^|(?<!\w))\'[^\']*\'(?!\w)')
_CLAUSE_PUNCT_CHARS: frozenset[str] = frozenset({",", ";", ".", "!", "?", ":"})
_CLAUSE_BOUNDARY_WORDS: frozenset[str] = frozenset(
    {
        "but", "and", "or", "while", "whereas", "however", "although", "though", "yet", "then",
        "nhưng", "mà", "còn", "và", "hoặc", "hay", "rồi",
    }
)
_NP_CARDINALITY_BARRIERS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "be", "being", "been",
        "has", "have", "had", "do", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "in", "on", "at", "of", "to", "for", "with", "by", "from", "into", "onto",
        "near", "beside", "behind", "under", "over", "above", "below", "inside", "outside",
        "around", "through", "across", "toward", "towards", "about", "against", "between", "among",
        "who", "which", "that", "whom", "whose", "where", "when",
        "he", "she", "it", "they", "we", "you", "i",
        "đang", "đã", "sẽ", "vẫn", "cũng", "thì", "là", "bị", "được",
        "trong", "trên", "dưới", "bên", "cạnh", "gần", "sau", "trước", "vào", "ra",
        "tới", "đến", "với", "của", "từ", "qua", "theo", "giữa", "cho", "về", "ở", "tại",
        "họ", "nó",
        "points", "point", "pointing", "holds", "hold", "holding",
        "sees", "see", "seeing", "watches", "watch", "watching",
        "looks", "look", "looking", "walks", "walk", "walking",
        "runs", "run", "running", "sits", "sit", "sitting",
        "stands", "stand", "standing", "carries", "carry", "carrying",
        "wears", "wear", "wearing", "eats", "eat", "eating",
        "drinks", "drink", "drinking", "plays", "play", "playing",
        "chases", "chase", "chasing", "throws", "throw", "throwing",
        "catches", "catch", "catching",
        "nhìn", "chỉ", "cầm", "giữ", "chạy", "đi", "đứng", "ngồi",
        "ăn", "uống", "chơi", "đuổi", "ném", "bắt",
    }
)
_MAX_NP_MODIFIER_GAP = 5


@dataclass(frozen=True)
class _ExtractiveTokenContext:
    token: str
    in_quotes: bool
    clause_id: int


def _extractive_tokens(text: str) -> list[str]:
    """Tokenize text after NFC + lowercase normalization while preserving diacritics."""
    nfc = unicodedata.normalize("NFC", str(text or "")).lower().strip()
    return _EXTRACTIVE_TOKEN_RE.findall(nfc)


def _tokenize_extractive_with_context(text: str) -> list[_ExtractiveTokenContext]:
    """Tokenize text with quote-span membership and clause boundary IDs."""
    nfc = unicodedata.normalize("NFC", str(text or "")).lower().strip()
    quoted_ranges = [(m.start(), m.end()) for m in _QUOTED_SPAN_RE.finditer(nfc)]

    def _is_in_quotes(pos: int) -> bool:
        return any(q_start <= pos < q_end for q_start, q_end in quoted_ranges)

    contexts: list[_ExtractiveTokenContext] = []
    clause_id = 0
    prev_end = 0
    for match in _EXTRACTIVE_TOKEN_RE.finditer(nfc):
        start, end = match.start(), match.end()
        if prev_end < start:
            for char_idx in range(prev_end, start):
                if nfc[char_idx] in _CLAUSE_PUNCT_CHARS and not _is_in_quotes(char_idx):
                    clause_id += 1
                    break
        tok = match.group(0)
        in_quotes = _is_in_quotes(start)
        if not in_quotes and tok in _CLAUSE_BOUNDARY_WORDS:
            clause_id += 1
            contexts.append(_ExtractiveTokenContext(token=tok, in_quotes=False, clause_id=clause_id))
            clause_id += 1
        else:
            contexts.append(_ExtractiveTokenContext(token=tok, in_quotes=in_quotes, clause_id=clause_id))
        prev_end = end
    return contexts


def _match_extractive_span(
    vis_tokens: list[str],
    query_tokens: list[str],
    skippable_modal_tokens: set[str] | None = None,
) -> tuple[int, int] | None:
    """Match vis_tokens as a contiguous or aux/modal-gapped ordered span in query_tokens."""
    if not vis_tokens or not query_tokens or len(vis_tokens) > len(query_tokens):
        return None
    # 1. Exact contiguous token slice
    span_len = len(vis_tokens)
    for start in range(len(query_tokens) - span_len + 1):
        if query_tokens[start : start + span_len] == vis_tokens:
            return start, start + span_len - 1
    # 2. Ordered subsequence allowing only auxiliary/article (and event-extracted modal) gaps
    allowed_gaps = _EXTRACTIVE_AUX_WORDS | (skippable_modal_tokens or set())
    for start in range(len(query_tokens)):
        if query_tokens[start] != vis_tokens[0]:
            continue
        q_idx = start
        v_idx = 0
        valid = True
        while v_idx < span_len and q_idx < len(query_tokens):
            if query_tokens[q_idx] == vis_tokens[v_idx]:
                v_idx += 1
                q_idx += 1
            elif query_tokens[q_idx] in allowed_gaps and query_tokens[q_idx] not in _NEGATION_TOKENS:
                q_idx += 1
            else:
                valid = False
                break
        if valid and v_idx == span_len:
            return start, q_idx - 1
    return None


class SemanticDecomposerValidator:
    """5-step anti-hallucination & guardrail validator (<0.5 ms) for Compact Wire & QueryGraph."""

    @staticmethod
    def is_span_grounded(span: str, original_query: str) -> bool:
        """Step 1: Verify OCR/ASR span is lexically grounded in original_query (or configured synonym)."""
        norm_span = _normalize_for_grounding(span)
        if not norm_span:
            return False
        norm_q = _normalize_for_grounding(original_query)
        folded_span = fold_diacritics(norm_span)
        folded_q = fold_diacritics(norm_q)

        if norm_span in norm_q or folded_span in folded_q:
            return True

        for syn in _BILINGUAL_GROUNDING_SYNONYMS.get(norm_span, ()):
            if syn in norm_q or fold_diacritics(syn) in folded_q:
                return True

        # Token-level check for multi-word spans (all non-trivial tokens must appear in query)
        tokens = [t for t in folded_span.split() if len(t) >= 2]
        if tokens and all(tok in folded_q for tok in tokens):
            return True
        return False

    def filter_hallucinated_compact(
        self, compact: CompactDecomposedQuery, original_query: str
    ) -> CompactDecomposedQuery:
        """Strip ungrounded OCR/ASR spans from CompactDecomposedQuery before expansion."""
        cleaned_events: list[dict[str, Any]] = []
        for ev in compact.events:
            ev_copy = dict(ev)
            ev_copy["ocr"] = [
                s for s in (ev.get("ocr") or []) if self.is_span_grounded(str(s), original_query)
            ]
            ev_copy["asr"] = [
                s for s in (ev.get("asr") or []) if self.is_span_grounded(str(s), original_query)
            ]
            cleaned_events.append(ev_copy)
        return CompactDecomposedQuery(
            lang=compact.lang,
            events=tuple(cleaned_events),
            spatial=compact.spatial,
            temporal=compact.temporal,
        )

    @staticmethod
    def check_temporal_dag(compact: CompactDecomposedQuery) -> None:
        """Step 3: Reject temporal cycles in compact wire."""
        event_ids = [_sanitize_id(e.get("id") or f"e{i}", prefix="e") for i, e in enumerate(compact.events, start=1)]
        edges: list[tuple[str, str]] = []
        for tm in compact.temporal:
            first_raw = _sanitize_id(tm.get("first") or "", prefix="e")
            second_raw = _sanitize_id(tm.get("second") or "", prefix="e")
            op_raw = str(tm.get("op") or "before").strip().lower()
            if op_raw == "after":
                first_raw, second_raw = second_raw, first_raw
            edges.append((first_raw, second_raw))
        if edges:
            _topological_event_order(event_ids, edges)

    @staticmethod
    def preserve_negation(graph: QueryGraph, original_query: str) -> None:
        """Step 2: Preserve negation_scope_unresolved if query negates outside quotes without negative polarity."""
        unquoted = _strip_quoted_segments(original_query)
        if _NEGATION_RE.search(unquoted):
            has_negative_pred = any(p.polarity == "negative" for p in graph.predicates)
            if not has_negative_pred:
                if "negation_scope_unresolved" not in graph.ambiguities:
                    graph.ambiguities.append("negation_scope_unresolved")
                for pred in graph.predicates:
                    if "negation_scope_unresolved" not in pred.uncertainty:
                        pred.uncertainty.append("negation_scope_unresolved")

    @staticmethod
    def enforce_coco_and_color_ambiguity(graph: QueryGraph, original_query: str) -> None:
        """Step 4: Normalize COCO classes and annotate 'xanh' -> blue_or_green ambiguity."""
        xanh_ambiguous = _is_xanh_ambiguous(original_query)
        for ent in graph.entities:
            if ent.type == "object":
                low_mention = ent.mention.lower().strip()
                if low_mention in COCO_SYNONYM_MAP:
                    ent.type = "person" if COCO_SYNONYM_MAP[low_mention] == "person" else "object"
            for attr in ent.attributes:
                if attr.name == "color" and (attr.value == "xanh" or xanh_ambiguous):
                    attr.value = canonicalize_color(attr.value)
                    if xanh_ambiguous and "blue_or_green" not in ent.uncertainty:
                        ent.uncertainty.append("blue_or_green")
                        if "blue_or_green" not in graph.ambiguities:
                            graph.ambiguities.append("blue_or_green")

    @staticmethod
    def validate_extractive_events(compact: CompactDecomposedQuery, original_query: str) -> None:
        """Reject generic placeholders and ungrounded or meaning-breaking visual clauses in extractive mode."""
        query_tokens = _meaningful_grounding_tokens(original_query)
        token_contexts = _tokenize_extractive_with_context(original_query)
        raw_query_tokens = [tc.token for tc in token_contexts]
        matched_spans: list[tuple[int, int]] = []
        for idx, ev in enumerate(compact.events, start=1):
            vis = str(ev.get("vis") or "").strip()
            if is_generic_placeholder_clause(vis):
                raise ValueError(f"Generic placeholder visual clause in event {idx}: {vis!r}")
            vis_tokens = _meaningful_grounding_tokens(vis)
            if not vis_tokens:
                raise ValueError(f"Visual clause in event {idx} has no meaningful tokens: {vis!r}")
            if query_tokens and not (vis_tokens & query_tokens):
                raise ValueError(
                    f"Ungrounded visual clause in event {idx} (no lexical overlap with query): {vis!r}"
                )
            raw_vis_tokens = _extractive_tokens(vis)
            modal_tokens: set[str] = set()
            for modal_field in ("ocr", "asr"):
                for phrase in ev.get(modal_field) or []:
                    modal_tokens.update(_extractive_tokens(str(phrase)))
            if modal_tokens:
                modal_tokens.update(_EXTRACTIVE_MODAL_BRIDGE_WORDS)
            span = _match_extractive_span(raw_vis_tokens, raw_query_tokens, skippable_modal_tokens=modal_tokens)
            if span is None:
                raise ValueError(
                    f"Ungrounded visual clause in event {idx} (not an ordered grounded span of query): {vis!r}"
                )
            start_idx, _end_idx = span
            if start_idx > 0:
                span_clause_id = token_contexts[start_idx].clause_id
                # 1. Clause-scoped negation check (across auxiliaries/adverbs, ignoring quotes/other clauses)
                for k in range(start_idx):
                    ctx = token_contexts[k]
                    if ctx.in_quotes or ctx.clause_id != span_clause_id:
                        continue
                    if ctx.token in _NEGATION_TOKENS:
                        raise ValueError(
                            f"Visual clause in event {idx} drops preceding negation {ctx.token!r}: {vis!r}"
                        )

                # 2. NP-scoped cardinality check (across classifiers/adjectives, stopping at barriers/clauses)
                first_vis_tok = token_contexts[start_idx].token
                if first_vis_tok not in _CARDINALITY_WORDS and not first_vis_tok.isdigit():
                    np_steps = 0
                    for k in range(start_idx - 1, -1, -1):
                        ctx = token_contexts[k]
                        if ctx.clause_id != span_clause_id:
                            break
                        if ctx.in_quotes:
                            continue
                        if ctx.token in _CARDINALITY_WORDS or ctx.token.isdigit():
                            raise ValueError(
                                f"Visual clause in event {idx} drops preceding cardinality {ctx.token!r}: {vis!r}"
                            )
                        if ctx.token in _NP_CARDINALITY_BARRIERS or ctx.token in _NEGATION_TOKENS:
                            break
                        np_steps += 1
                        if np_steps > _MAX_NP_MODIFIER_GAP:
                            break
            matched_spans.append(span)

        if len(matched_spans) >= 2 and not compact.temporal:
            for prev_span, next_span in zip(matched_spans, matched_spans[1:]):
                if next_span[0] < prev_span[0]:
                    raise ValueError(
                        "Visual clauses in extractive mode are out of temporal order without temporal edges"
                    )

    def validate_and_expand(
        self,
        compact: CompactDecomposedQuery | dict[str, Any],
        original_query: str,
        query_length_tier: str = "medium",
        routing_mode: str = "llm_compact",
        model_revision: str | None = None,
        prompt_version: str = "compact-v1",
        reject_generic_clauses: bool | None = None,
    ) -> tuple[QueryGraph, ModalityRoutingPlan]:
        """Run all 5 guardrail steps and return validated (QueryGraph, ModalityRoutingPlan)."""
        wire = compact if isinstance(compact, CompactDecomposedQuery) else CompactDecomposedQuery.from_dict(compact)

        enforce_extractive = (
            bool(reject_generic_clauses)
            if reject_generic_clauses is not None
            else (
                prompt_version in ("extractive-v2", "lora-sft-v1")
                or prompt_version.startswith(("extractive-", "lora-"))
            )
        )
        if enforce_extractive:
            self.validate_extractive_events(wire, original_query)
        elif prompt_version in ("event-chunk-v1", "event-chunk-aligned-v2"):
            q_tokens = _meaningful_grounding_tokens(original_query)
            if not wire.events:
                raise ValueError(f"{prompt_version} requires at least one event")
            for idx, ev in enumerate(wire.events, start=1):
                vis = str(ev.get("vis") or "").strip()
                if is_generic_placeholder_clause(vis):
                    raise ValueError(f"Generic placeholder visual clause in event {idx}: {vis!r}")
                vis_tokens = _meaningful_grounding_tokens(vis)
                if len(q_tokens) >= 3 and vis_tokens and not (vis_tokens & q_tokens):
                    raise ValueError(f"Unanchored visual clause in event {idx}: {vis!r}")

        # Step 3 (pre-expansion): Temporal DAG cycle check
        self.check_temporal_dag(wire)

        # Step 1: Anti-hallucination lexical grounding check for OCR/ASR
        grounded_wire = self.filter_hallucinated_compact(wire, original_query)

        # Expand to QueryGraph v1 + ModalityRoutingPlan
        graph, plan = expand_compact_wire_to_query_graph(
            grounded_wire,
            original_query=original_query,
            model_revision=model_revision,
            prompt_version=prompt_version,
            query_length_tier=query_length_tier,
            routing_mode=routing_mode,
        )

        # Step 2: Negation preservation
        self.preserve_negation(graph, original_query)

        # Step 4: COCO & color ambiguity
        self.enforce_coco_and_color_ambiguity(graph, original_query)

        # Step 5: Official JSON Schema validation
        validate("query_graph", graph.to_dict())
        return graph, plan


class AdaptiveQueryDecomposer:
    """Adaptive query decomposer with RAM + disk JSONL cache, ComplexityGate, Small-LLM, and <1ms fallback."""

    DEFAULT_CACHE_PATH = Path("data/cache/query_plans/query_decomposition_plans.jsonl")

    def __init__(
        self,
        llm_backend: LocalSmallLLMBackend | None = None,
        complexity_gate: QueryComplexityGate | None = None,
        validator: SemanticDecomposerValidator | None = None,
        rule_parser: RuleBasedQueryParser | None = None,
        cache_path: str | Path | None = None,
        model_revision: str | None = None,
        prompt_version: str = "compact-v1",
        query_plan_prompt_version: str | None = None,
        enable_disk_cache: bool = True,
        query_plan_cache: str | Path | None = None,
        query_plan_revision: str | None = None,
        rules_only: bool = False,
        target_datasets: Sequence[str] | set[str] | None = None,
        fast_sentence_bypass: bool = False,
    ):
        if (query_plan_cache is None) != (query_plan_revision is None):
            raise ValueError("query_plan_cache and query_plan_revision must be provided together")
        if rules_only and query_plan_cache is not None:
            raise ValueError("rules_only and query_plan_cache are mutually exclusive")
        if query_plan_prompt_version is not None:
            if prompt_version != "compact-v1" and prompt_version != query_plan_prompt_version:
                raise ValueError(
                    f"prompt_version ({prompt_version!r}) does not match query_plan_prompt_version ({query_plan_prompt_version!r})"
                )
            resolved_prompt_version = str(query_plan_prompt_version)
        else:
            resolved_prompt_version = str(prompt_version)
        if not resolved_prompt_version.strip():
            raise ValueError("query_plan_prompt_version must be non-empty")

        self.fast_sentence_bypass: bool = bool(fast_sentence_bypass)

        self.complexity_gate = complexity_gate or QueryComplexityGate()
        self.validator = validator or SemanticDecomposerValidator()
        self.rule_parser = rule_parser or RuleBasedQueryParser()
        self.prompt_version = resolved_prompt_version
        self.rules_only = bool(rules_only)
        self.frozen_cache_path: Path | None = Path(query_plan_cache) if query_plan_cache is not None else None
        self.frozen_cache_revision: str | None = str(query_plan_revision) if query_plan_revision is not None else None
        self.target_datasets: frozenset[str] | None = (
            frozenset(str(d) for d in target_datasets) if target_datasets is not None else None
        )

        if self.frozen_cache_path is not None and self.frozen_cache_revision is not None:
            if not self.frozen_cache_revision.strip():
                raise ValueError("query_plan_revision must be non-empty")
            if model_revision is not None and model_revision != self.frozen_cache_revision:
                raise ValueError(
                    f"model_revision ({model_revision!r}) does not match query_plan_revision ({self.frozen_cache_revision!r})"
                )
            self.model_revision = self.frozen_cache_revision
            self.llm_backend = LocalSmallLLMBackend(enabled=False, model_revision=self.model_revision)
            self.enable_disk_cache = False
        elif self.rules_only:
            fallback_rev = (
                model_revision
                if model_revision is not None
                else (llm_backend.model_revision if llm_backend is not None else LocalSmallLLMBackend.DEFAULT_MODEL_REVISION)
            )
            self.model_revision = fallback_rev
            self.llm_backend = LocalSmallLLMBackend(enabled=False, model_revision=self.model_revision)
            self.enable_disk_cache = False
        else:
            self.llm_backend = llm_backend or LocalSmallLLMBackend(
                model_revision=model_revision,
                prompt_version=self.prompt_version,
            )
            self.model_revision = model_revision if model_revision is not None else self.llm_backend.model_revision
            self.enable_disk_cache = enable_disk_cache

        self.cache_path = Path(cache_path) if cache_path is not None else self.DEFAULT_CACHE_PATH
        self._ram_cache: dict[str, ModalityRoutingPlan] = {}
        self._disk_loaded = False
        self._stats: dict[str, int] = {
            "total_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "llm_live_calls": 0,
            "rule_tier_count": 0,
            "fallback_count": 0,
            "non_target_dataset_count": 0,
            "rules_only_count": 0,
        }

        if self.frozen_cache_path is not None and self.frozen_cache_revision is not None:
            self._load_frozen_llm_cache(self.frozen_cache_path, self.frozen_cache_revision)

    def get_stats(self) -> dict[str, int]:
        """Return a snapshot of cache hit, fallback, and rule-tier counters."""
        return dict(self._stats)

    def reset_stats(self) -> None:
        """Reset all decomposer counters to zero."""
        for key in self._stats:
            self._stats[key] = 0

    @property
    def is_llm_loaded(self) -> bool:
        """Return True when the underlying Small-LLM backend is resident in memory."""
        return bool(self.llm_backend is not None and getattr(self.llm_backend, "is_loaded", False))

    def preload(self) -> bool:
        """Eagerly load underlying Small-LLM backend if enabled."""
        if self.rules_only or self.llm_backend is None:
            return False
        return bool(self.llm_backend.preload())

    def unload(self) -> None:
        """Release underlying small-LLM VRAM/RAM resources."""
        self.llm_backend.unload()

    def _load_frozen_llm_cache(self, cache_path: Path, model_revision: str) -> None:
        if not cache_path.exists():
            raise FileNotFoundError(f"Frozen query plan cache not found: {cache_path}")
        with cache_path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: malformed JSON") from exc
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("key"), str)
                    or not record["key"]
                    or not isinstance(record.get("plan"), dict)
                ):
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: missing key or plan")
                data = record["plan"]
                routing_mode = data.get("routing_mode")
                if not routing_mode:
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: missing routing_mode")
                if routing_mode != "llm_compact":
                    continue
                if record.get("model_revision") is not None and record.get("model_revision") != model_revision:
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: model_revision mismatch")
                if record.get("prompt_version") is not None and record.get("prompt_version") != self.prompt_version:
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: prompt_version mismatch")
                try:
                    plan = self._plan_from_dict(data)
                except Exception as exc:
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: {exc}") from exc
                parser = plan.query_graph.parser
                key = self._make_cache_key(plan.original_query)
                if (
                    parser.status != "validated"
                    or parser.model_revision != model_revision
                    or parser.prompt_version != self.prompt_version
                    or plan.original_query != plan.query_graph.original_query
                    or record["key"] != key
                    or key in self._ram_cache
                ):
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}")
                if record.get("query_text_sha256") is not None:
                    expected_q_sha = hashlib.sha256(plan.original_query.encode("utf-8")).hexdigest()
                    if str(record["query_text_sha256"]) != expected_q_sha:
                        raise ValueError(
                            f"Invalid frozen LLM plan at {cache_path}:{line_no}: query_text_sha256 mismatch"
                        )
                try:
                    validate("query_graph", plan.query_graph.to_dict())
                except Exception as exc:
                    raise ValueError(f"Invalid frozen LLM plan at {cache_path}:{line_no}: {exc}") from exc
                self._ram_cache[key] = plan
        if not self._ram_cache:
            raise ValueError(f"No validated LLM plans for {model_revision} in {cache_path}")
        self._disk_loaded = True

    @classmethod
    def from_frozen_llm_cache(
        cls,
        cache_path: Path | str,
        model_revision: str,
        target_datasets: Sequence[str] | set[str] | None = None,
        query_plan_prompt_version: str | None = None,
        prompt_version: str = "compact-v1",
    ) -> AdaptiveQueryDecomposer:
        """Replay only validated plans from the pinned model and prompt_version, with rule fallback."""
        if query_plan_prompt_version is not None:
            if prompt_version != "compact-v1" and prompt_version != query_plan_prompt_version:
                raise ValueError(
                    f"prompt_version ({prompt_version!r}) does not match query_plan_prompt_version ({query_plan_prompt_version!r})"
                )
            resolved_pv = query_plan_prompt_version
        else:
            resolved_pv = prompt_version
        return cls(
            query_plan_cache=cache_path,
            query_plan_revision=model_revision,
            query_plan_prompt_version=resolved_pv,
            enable_disk_cache=False,
            target_datasets=target_datasets,
        )

    def _make_cache_key(self, query: str) -> str:
        nfc = unicodedata.normalize("NFC", query.strip())
        raw = f"{nfc}|{self.model_revision}|{self.prompt_version}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _plan_from_dict(data: dict[str, Any]) -> ModalityRoutingPlan:
        qg_data = data["query_graph"]
        entities = [
            Entity(
                id=e["id"],
                type=e["type"],
                mention=e["mention"],
                attributes=[EntityAttribute(**a) for a in e.get("attributes", [])],
                coreference_of=e.get("coreference_of"),
                uncertainty=e.get("uncertainty", []),
            )
            for e in qg_data["entities"]
        ]
        predicates = [
            Predicate(
                id=p["id"],
                kind=p["kind"],
                operator=p["operator"],
                roles=p["roles"],
                value=p.get("value"),
                source_span=p.get("source_span", ""),
                polarity=p.get("polarity", "positive"),
                modality_options=p.get("modality_options", [["visual"]]),
                scope=PredicateScope(**p["scope"]) if p.get("scope") else None,
                confidence=p.get("confidence"),
                uncertainty=p.get("uncertainty", []),
            )
            for p in qg_data["predicates"]
        ]
        logic = [LogicNode(id=l["id"], op=l["op"], children=l["children"]) for l in qg_data["logic"]]
        parser_meta = ParserMetadata(**qg_data["parser"])
        qg = QueryGraph(
            original_query=qg_data["original_query"],
            language=qg_data["language"],
            entities=entities,
            predicates=predicates,
            logic=logic,
            root_id=qg_data["root_id"],
            ambiguities=qg_data.get("ambiguities", []),
            residual_constraints=qg_data.get("residual_constraints", []),
            parser=parser_meta,
            schema_version=qg_data.get("schema_version", "1.0"),
        )
        return ModalityRoutingPlan(
            original_query=data["original_query"],
            query_length_tier=data["query_length_tier"],
            visual_clauses=tuple(data["visual_clauses"]),
            ocr_phrases=tuple(data["ocr_phrases"]),
            asr_phrases=tuple(data["asr_phrases"]),
            object_requirements=tuple(data.get("object_requirements", [])),
            has_explicit_ocr_intent=bool(data["has_explicit_ocr_intent"]),
            has_explicit_asr_intent=bool(data["has_explicit_asr_intent"]),
            has_spatial_constraints=bool(data["has_spatial_constraints"]),
            has_temporal_constraints=bool(data["has_temporal_constraints"]),
            query_graph=qg,
            routing_mode=data.get("routing_mode", "llm_compact"),
            cache_hit=True,
            decomposer_latency_ms=0.0,
        )

    def _load_disk_cache(self) -> None:
        if self._disk_loaded or not self.enable_disk_cache:
            self._disk_loaded = True
            return
        self._disk_loaded = True
        if not self.cache_path.exists():
            return
        try:
            with self.cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    key = rec.get("key")
                    plan_dict = rec.get("plan")
                    if key and isinstance(plan_dict, dict):
                        self._ram_cache[key] = self._plan_from_dict(plan_dict)
        except Exception:
            pass

    def _save_to_cache(self, key: str, plan: ModalityRoutingPlan) -> None:
        self._ram_cache[key] = plan
        if not self.enable_disk_cache:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "plan": plan.to_dict()}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _build_plan_from_rule_graph(
        self,
        graph: QueryGraph,
        original_query: str,
        tier: str,
        routing_mode: str,
        latency_ms: float,
    ) -> ModalityRoutingPlan:
        ocr_phrases = tuple(
            dict.fromkeys(p.value for p in graph.predicates if p.kind == "ocr" and p.value)
        )
        asr_phrases = tuple(
            dict.fromkeys(p.value for p in graph.predicates if p.kind == "asr" and p.value)
        )
        if routing_mode == "tri_modal_broadcast":
            visual_clauses = (original_query,)
            ocr_phrases = tuple(dict.fromkeys((original_query, *ocr_phrases)))
            asr_phrases = tuple(dict.fromkeys((original_query, *asr_phrases)))
            has_ocr = True
            has_asr = True
        elif routing_mode == "fast_rule":
            visual_clauses = (original_query,)
            ocr_phrases = ()
            asr_phrases = ()
            has_ocr = False
            has_asr = False
        else:
            vis = [
                p.value or p.source_span
                for p in graph.predicates
                if p.kind in ("action", "attribute") and (p.value or p.source_span)
            ]
            if len(vis) == 1:
                v_tokens = _meaningful_grounding_tokens(vis[0])
                q_tokens_rule = _meaningful_grounding_tokens(original_query)
                if len(v_tokens) < 2 or (
                    len(q_tokens_rule) >= 4
                    and (len(v_tokens & q_tokens_rule) / float(len(q_tokens_rule))) < 0.50
                ):
                    vis = []
            visual_clauses = tuple(dict.fromkeys(vis)) if vis else (original_query,)
            has_ocr = bool(ocr_phrases)
            has_asr = bool(asr_phrases)

            if routing_mode == "fallback":
                fb_chain, fb_edges = split_event_clauses_with_relations(original_query, max_clauses=16)
                if len(fb_chain) >= 2:
                    visual_clauses = tuple(ec.text for ec in fb_chain)
                    oq = graph.original_query or original_query
                    existing_temporals = [
                        p for p in graph.predicates
                        if p.kind == "temporal" and p.id == "temporal_order"
                    ]
                    referenced_by_temporal = {
                        role_target
                        for p in existing_temporals
                        for role_key, role_target in p.roles.items()
                        if role_key in ("event_a", "event_b")
                    }
                    preserved = [
                        p for p in graph.predicates
                        if p.kind not in ("action", "temporal")
                        or p.id in referenced_by_temporal
                        or p in existing_temporals
                    ]
                    existing_ids = {p.id for p in preserved} | {e.id for e in graph.entities} | {l.id for l in graph.logic}
                    fb_actions: list[Predicate] = []
                    for idx, ec in enumerate(fb_chain):
                        pid = ec.clause_id or f"e{idx}"
                        while pid in existing_ids:
                            pid = f"{pid}_x"
                        existing_ids.add(pid)
                        fb_actions.append(
                            Predicate(
                                id=pid,
                                kind="action",
                                operator="generic_action",
                                roles={},
                                value=ec.text,
                                source_span=_ground_span(ec.source_span or ec.text, oq),
                                polarity=ec.polarity if ec.polarity in ("positive", "negative") else "positive",
                                modality_options=[["visual"]],
                            )
                        )
                    fb_temporals: list[Predicate] = []
                    for idx, (src_i, dst_i, rel_op, rel_span) in enumerate(fb_edges, start=1):
                        if not (0 <= src_i < len(fb_actions) and 0 <= dst_i < len(fb_actions) and src_i != dst_i):
                            continue
                        tid = f"fb_temporal_{idx}"
                        while tid in existing_ids:
                            tid = f"{tid}_x"
                        existing_ids.add(tid)
                        fb_temporals.append(
                            Predicate(
                                id=tid,
                                kind="temporal",
                                operator=rel_op if rel_op in ("before", "after", "simultaneous", "unknown") else "unknown",
                                roles={"event_a": fb_actions[src_i].id, "event_b": fb_actions[dst_i].id},
                                value=None,
                                source_span=_ground_span(rel_span, oq),
                                polarity="positive",
                                modality_options=[["visual"]],
                            )
                        )
                    max_predicates = 32
                    if len(preserved) + len(fb_actions) > max_predicates:
                        fb_actions = fb_actions[: max(1, max_predicates - len(preserved))]
                    max_fb_temp = max(0, max_predicates - len(preserved) - len(fb_actions))
                    graph.predicates = preserved + fb_actions + fb_temporals[:max_fb_temp]
                    if graph.logic:
                        root_node = next((l for l in graph.logic if l.id == graph.root_id), graph.logic[0])
                        root_node.children = [p.id for p in graph.predicates]
                    else:
                        graph.logic = [LogicNode(id=graph.root_id, op="AND", children=[p.id for p in graph.predicates])]
                    validate("query_graph", graph.to_dict())

        obj_reqs = tuple(
            {
                "id": e.id,
                "class": COCO_SYNONYM_MAP.get(e.mention.lower().strip(), e.type),
                "count": next((int(a.value) for a in e.attributes if a.name == "cardinality" and a.value.isdigit()), 1),
                "color": next((a.value for a in e.attributes if a.name == "color"), None),
            }
            for e in graph.entities
        )
        has_spatial = any(p.kind == "spatial" for p in graph.predicates)
        has_temporal = any(p.kind == "temporal" for p in graph.predicates)

        return ModalityRoutingPlan(
            original_query=original_query,
            query_length_tier=tier,
            visual_clauses=visual_clauses,
            ocr_phrases=ocr_phrases,
            asr_phrases=asr_phrases,
            object_requirements=obj_reqs,
            has_explicit_ocr_intent=has_ocr,
            has_explicit_asr_intent=has_asr,
            has_spatial_constraints=has_spatial,
            has_temporal_constraints=has_temporal,
            query_graph=graph,
            routing_mode=routing_mode,
            cache_hit=False,
            decomposer_latency_ms=latency_ms,
        )

    @staticmethod
    def _sanitize_rule_graph(graph: QueryGraph, norm_query: str) -> QueryGraph:
        """Sanitize RuleBasedQueryParser outputs so entity/predicate spans and roles pass QueryGraph v1 contracts."""
        oq = graph.original_query or norm_query
        for ent in graph.entities:
            ent.mention = _ground_span(ent.mention, oq)
            for attr in ent.attributes:
                attr.source_span = _ground_span(attr.source_span, oq)

        valid_ent_ids = {e.id for e in graph.entities}
        valid_pred_ids = {p.id for p in graph.predicates}
        cleaned_preds: list[Predicate] = []
        for p in graph.predicates:
            p.source_span = _ground_span(p.source_span, oq)
            p.roles = {
                r: t
                for r, t in p.roles.items()
                if t in (valid_pred_ids if r in ("event_a", "event_b") else valid_ent_ids)
            }
            if p.kind == "temporal" and ("event_a" not in p.roles or "event_b" not in p.roles):
                continue
            cleaned_preds.append(p)

        if not cleaned_preds:
            cleaned_preds = [
                Predicate(
                    id="action_main",
                    kind="action",
                    operator="generic_action",
                    roles={},
                    value=norm_query,
                    source_span=oq,
                    polarity="positive",
                    modality_options=[["visual"]],
                )
            ]

        graph.predicates = cleaned_preds
        kept_ids = {p.id for p in cleaned_preds}
        for node in graph.logic:
            node.children = [c for c in node.children if c in kept_ids or any(l.id == c for l in graph.logic)]
            if not node.children:
                node.children = [cleaned_preds[0].id]
        return graph

    def _decompose_via_rules(
        self,
        norm_query: str,
        t0: float,
        mode: str | None = None,
        save_short_to_cache: bool = False,
        cache_key: str | None = None,
    ) -> ModalityRoutingPlan:
        """Route query deterministically through ComplexityGate short-tier or RuleBasedQueryParser fallback."""
        decision = self.complexity_gate.classify(norm_query)
        if decision.tier == "short" and mode != "force_llm":
            rule_graph = self._sanitize_rule_graph(self.rule_parser.parse(norm_query), norm_query)
            validate("query_graph", rule_graph.to_dict())
            latency_ms = (time.perf_counter() - t0) * 1000.0
            plan = self._build_plan_from_rule_graph(
                rule_graph,
                original_query=norm_query,
                tier="short",
                routing_mode=decision.routing_mode,
                latency_ms=latency_ms,
            )
            self._stats["rule_tier_count"] += 1
            if save_short_to_cache and cache_key is not None:
                self._save_to_cache(cache_key, plan)
            return plan

        fb_graph = self._sanitize_rule_graph(self.rule_parser.parse(norm_query), norm_query)
        fb_graph.parser = ParserMetadata(
            status="fallback",
            model_revision=self.model_revision,
            prompt_version=self.prompt_version,
            confidence_kind="uncalibrated",
        )
        validate("query_graph", fb_graph.to_dict())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._stats["fallback_count"] += 1
        fb_plan = self._build_plan_from_rule_graph(
            fb_graph,
            original_query=norm_query,
            tier=decision.tier,
            routing_mode="fallback",
            latency_ms=latency_ms,
        )
        if cache_key is not None:
            if len(self._ram_cache) >= 2048:
                try:
                    self._ram_cache.pop(next(iter(self._ram_cache)))
                except StopIteration:
                    pass
            self._ram_cache[cache_key] = fb_plan
        return fb_plan

    def _prepare_llm_prompt(self, norm_query: str) -> tuple[str, str | None, int]:
        """Build `(user_prompt, system_prompt, expected_k)` for configured `prompt_version`."""
        if self.prompt_version == "compact-v1":
            return norm_query, None, 0
        if self.prompt_version == "event-chunk-aligned-v2":
            sents = split_query_sentences(norm_query)
            if len(sents) >= 2:
                numbered = "\n".join(f"{idx}. {s}" for idx, s in enumerate(sents, start=1))
                return numbered, EVENT_CHUNK_ALIGNED_V2_SYSTEM_PROMPT, len(sents)
            return norm_query, EVENT_CHUNK_V1_SYSTEM_PROMPT, 0
        return norm_query, get_system_prompt_for_version(self.prompt_version), 0

    def _expand_llm_response(
        self,
        raw_resp: str,
        norm_query: str,
        tier: str,
        t0: float,
        expected_k: int = 0,
    ) -> ModalityRoutingPlan:
        json_str = _extract_json_block(raw_resp)
        data = json.loads(json_str)
        if self.prompt_version in ("event-chunk-v1", "event-chunk-aligned-v2"):
            raw_chunks = (
                data
                if isinstance(data, list)
                else (data.get("events") if isinstance(data, dict) else None)
            )
            if isinstance(raw_chunks, str) and raw_chunks.strip():
                raw_chunks = [p.strip() for p in re.split(r"\s*[;\n]+\s*|\s*,\s*(?=[A-Za-zÀ-ỹ])", raw_chunks) if p.strip()]
            if isinstance(raw_chunks, list) and raw_chunks and all(isinstance(x, str) for x in raw_chunks):
                chunks = [
                    re.sub(r"^\d+[\).\s:-]+", "", str(c).strip()).strip()
                    for c in raw_chunks
                ]
                chunks = [c for c in chunks if c][:24]
                if (
                    len(chunks) >= 2
                    and expected_k == 0
                    and len(norm_query.split()) <= 22
                    and len(split_query_sentences(norm_query)) <= 1
                    and not _TEMPORAL_CLAUSE_RE.search(norm_query)
                    and "," not in norm_query
                    and ";" not in norm_query
                    and not re.search(
                        r"\b(?:and|while|then|after|before|until|once)\b",
                        norm_query,
                        flags=re.IGNORECASE,
                    )
                ):
                    chunks = [norm_query]
                if len(norm_query.split()) >= 5 and any(
                    len(_meaningful_grounding_tokens(ch)) == 0 or len(ch.split()) < 2
                    for ch in chunks
                ):
                    raise ValueError("Degenerate single-word or stopword-only LLM chunk")
                q_tokens = _meaningful_grounding_tokens(norm_query)
                if len(q_tokens) >= 6:
                    c_tokens: set[str] = set()
                    for ch in chunks:
                        c_tokens.update(_meaningful_grounding_tokens(ch))
                    c_prefixes = {tok[:4] for tok in c_tokens if len(tok) >= 4}
                    matched = sum(
                        1
                        for tok in q_tokens
                        if (tok in c_tokens) or (len(tok) >= 4 and tok[:4] in c_prefixes)
                    )
                    coverage = matched / float(len(q_tokens))
                    if coverage < 0.82:
                        raise ValueError(
                            f"Low LLM chunk content coverage ({coverage:.2f} < 0.82)"
                        )
                if expected_k >= 2 and len(chunks) != expected_k:
                    raise ValueError(f"Expected {expected_k} aligned events, got {len(chunks)}")
                chunks, temporal_ops = _reconcile_llm_chunk_order_and_relations(chunks, norm_query)
                data = {
                    "lang": "vi" if has_vietnamese_diacritics(norm_query) else "en",
                    "events": [
                        {"id": f"e{idx}", "vis": ch, "ocr": [], "asr": [], "objs": [], "pol": "pos"}
                        for idx, ch in enumerate(chunks, start=1)
                    ],
                    "spatial": [],
                    "temporal": [
                        {
                            "first": f"e{idx}",
                            "op": temporal_ops[idx - 1] if (idx - 1) < len(temporal_ops) else "before",
                            "second": f"e{idx + 1}",
                        }
                        for idx in range(1, len(chunks))
                    ],
                }
            elif expected_k >= 2:
                raise ValueError("Aligned chunking response missing string list")
        graph, plan = self.validator.validate_and_expand(
            data,
            original_query=norm_query,
            query_length_tier=tier,
            routing_mode="llm_compact",
            model_revision=self.model_revision,
            prompt_version=self.prompt_version,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ModalityRoutingPlan(
            original_query=plan.original_query,
            query_length_tier=plan.query_length_tier,
            visual_clauses=plan.visual_clauses,
            ocr_phrases=plan.ocr_phrases,
            asr_phrases=plan.asr_phrases,
            object_requirements=plan.object_requirements,
            has_explicit_ocr_intent=plan.has_explicit_ocr_intent,
            has_explicit_asr_intent=plan.has_explicit_asr_intent,
            has_spatial_constraints=plan.has_spatial_constraints,
            has_temporal_constraints=plan.has_temporal_constraints,
            query_graph=graph,
            routing_mode="llm_compact",
            cache_hit=False,
            decomposer_latency_ms=latency_ms,
        )

    def decompose_batch(
        self,
        queries: Sequence[str],
        *,
        mode: str | None = None,
        batch_size: int = 4,
    ) -> list[ModalityRoutingPlan]:
        """Decompose a sequence of queries using batched LLM inference on cache misses."""
        if not queries:
            return []
        self._load_disk_cache()
        plans_out: list[ModalityRoutingPlan | None] = [None] * len(queries)
        miss_indices: list[int] = []
        miss_norm: list[str] = []
        miss_tiers: list[str] = []
        miss_keys: list[str] = []
        miss_prompts: list[str] = []
        miss_sys: list[str] = []
        miss_expected_k: list[int] = []

        for idx, query in enumerate(queries):
            t0 = time.perf_counter()
            self._stats["total_queries"] += 1
            norm_q = unicodedata.normalize("NFC", str(query).strip())
            if self.rules_only:
                self._stats["rules_only_count"] += 1
                plans_out[idx] = self._decompose_via_rules(norm_q, t0=t0, mode=mode)
                continue
            key = self._make_cache_key(norm_q)
            if key in self._ram_cache:
                cached = self._ram_cache[key]
                self._stats["cache_hits"] += 1
                plans_out[idx] = ModalityRoutingPlan(
                    original_query=cached.original_query,
                    query_length_tier=cached.query_length_tier,
                    visual_clauses=cached.visual_clauses,
                    ocr_phrases=cached.ocr_phrases,
                    asr_phrases=cached.asr_phrases,
                    object_requirements=cached.object_requirements,
                    has_explicit_ocr_intent=cached.has_explicit_ocr_intent,
                    has_explicit_asr_intent=cached.has_explicit_asr_intent,
                    has_spatial_constraints=cached.has_spatial_constraints,
                    has_temporal_constraints=cached.has_temporal_constraints,
                    query_graph=cached.query_graph,
                    routing_mode=cached.routing_mode,
                    cache_hit=True,
                    decomposer_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                continue
            decision = self.complexity_gate.classify(norm_q)
            if decision.tier == "short" and mode != "force_llm":
                plans_out[idx] = self._decompose_via_rules(
                    norm_q,
                    t0=t0,
                    mode=mode,
                    save_short_to_cache=(self.frozen_cache_path is None),
                    cache_key=key,
                )
                continue
            self._stats["cache_misses"] += 1
            if self.frozen_cache_path is not None:
                plans_out[idx] = self._decompose_via_rules(norm_q, t0=t0, mode=mode)
                continue
            u_prompt, s_prompt, exp_k = self._prepare_llm_prompt(norm_q)
            miss_indices.append(idx)
            miss_norm.append(norm_q)
            miss_tiers.append(decision.tier)
            miss_keys.append(key)
            miss_prompts.append(u_prompt)
            miss_sys.append(s_prompt if s_prompt is not None else get_system_prompt_for_version(self.prompt_version))
            miss_expected_k.append(exp_k)

        if miss_indices:
            t_batch0 = time.perf_counter()
            raw_outputs = self.llm_backend.generate_batch(
                miss_prompts,
                system_prompts=miss_sys,
                batch_size=batch_size,
            )
            per_item_ms = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, len(miss_indices))
            for pos, orig_idx in enumerate(miss_indices):
                norm_q = miss_norm[pos]
                tier = miss_tiers[pos]
                key = miss_keys[pos]
                exp_k = miss_expected_k[pos]
                raw_resp = raw_outputs[pos]
                parsed_plan: ModalityRoutingPlan | None = None
                for attempt in range(2):
                    cand_raw = raw_resp if attempt == 0 else None
                    if attempt == 1:
                        try:
                            cand_raw = self.llm_backend.generate(
                                miss_prompts[pos],
                                system_prompt=miss_sys[pos],
                            )
                        except Exception:
                            cand_raw = None
                    if cand_raw is None:
                        continue
                    try:
                        parsed_plan = self._expand_llm_response(cand_raw, norm_q, tier, time.perf_counter() - per_item_ms / 1000.0, expected_k=exp_k)
                        break
                    except Exception:
                        parsed_plan = None
                if parsed_plan is not None:
                    self._stats["llm_live_calls"] += 1
                    self._save_to_cache(key, parsed_plan)
                    plans_out[orig_idx] = parsed_plan
                else:
                    fb_t0 = time.perf_counter()
                    fb_graph = self._sanitize_rule_graph(self.rule_parser.parse(norm_q), norm_q)
                    fb_graph.parser = ParserMetadata(
                        status="fallback",
                        model_revision=self.model_revision,
                        prompt_version=self.prompt_version,
                        confidence_kind="uncalibrated",
                    )
                    validate("query_graph", fb_graph.to_dict())
                    self._stats["fallback_count"] += 1
                    plans_out[orig_idx] = self._build_plan_from_rule_graph(
                        fb_graph,
                        original_query=norm_q,
                        tier=tier,
                        routing_mode="fallback",
                        latency_ms=(time.perf_counter() - fb_t0) * 1000.0,
                    )

        return [p for p in plans_out if p is not None]

    _FAST_BYPASS_GUARD_RE = re.compile(
        r"\b(?:not|no|never|without|left of|right of|above|below|behind|in front of)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _can_fast_bypass_punctuated_sentences(cls, norm_query: str) -> list[str] | None:
        """Return clean multi-sentence clauses if English query can bypass LLM chunking safely."""
        if not norm_query or has_vietnamese_diacritics(norm_query):
            return None
        if _QUOTED_RE.search(norm_query) or _FAST_BYPASS_MODAL_RE.search(norm_query):
            return None
        if cls._FAST_BYPASS_GUARD_RE.search(norm_query):
            return None
        sents = split_query_sentences(norm_query)
        if len(sents) < 2:
            return None
        return sents

    def _build_fast_sentence_plan(
        self,
        sents: Sequence[str],
        *,
        norm_query: str,
        tier: str,
        t0: float,
    ) -> ModalityRoutingPlan:
        """Construct validated multi-event QueryGraph + ModalityRoutingPlan directly from sentences."""
        data = {
            "lang": "en",
            "events": [
                {"id": f"e{idx}", "vis": ch, "ocr": [], "asr": [], "objs": [], "pol": "pos"}
                for idx, ch in enumerate(sents, start=1)
            ],
            "spatial": [],
            "temporal": [
                {"first": f"e{idx}", "op": "before", "second": f"e{idx + 1}"}
                for idx in range(1, len(sents))
            ],
        }
        graph, plan = self.validator.validate_and_expand(
            data,
            original_query=norm_query,
            query_length_tier=tier,
            routing_mode="fast_sentence_split",
            model_revision="rule_split_v1",
            prompt_version=self.prompt_version,
        )
        return ModalityRoutingPlan(
            original_query=plan.original_query,
            query_length_tier=plan.query_length_tier,
            visual_clauses=plan.visual_clauses,
            ocr_phrases=plan.ocr_phrases,
            asr_phrases=plan.asr_phrases,
            object_requirements=plan.object_requirements,
            has_explicit_ocr_intent=plan.has_explicit_ocr_intent,
            has_explicit_asr_intent=plan.has_explicit_asr_intent,
            has_spatial_constraints=plan.has_spatial_constraints,
            has_temporal_constraints=plan.has_temporal_constraints,
            query_graph=graph,
            routing_mode="fast_sentence_split",
            cache_hit=False,
            decomposer_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def decompose(self, query: str, mode: str | None = None, dataset: str | None = None) -> ModalityRoutingPlan:
        """Decompose query into validated QueryGraph v1 + ModalityRoutingPlan with <1ms fallback."""
        t0 = time.perf_counter()
        self._stats["total_queries"] += 1
        norm_query = unicodedata.normalize("NFC", query.strip())

        if self.rules_only:
            self._stats["rules_only_count"] += 1
            return self._decompose_via_rules(norm_query, t0=t0, mode=mode)

        if self.target_datasets is not None and dataset is not None and dataset not in self.target_datasets:
            self._stats["non_target_dataset_count"] += 1
            return self._decompose_via_rules(norm_query, t0=t0, mode=mode)

        cache_key = self._make_cache_key(norm_query)
        self._load_disk_cache()
        if cache_key in self._ram_cache:
            cached = self._ram_cache[cache_key]
            self._stats["cache_hits"] += 1
            return ModalityRoutingPlan(
                original_query=cached.original_query,
                query_length_tier=cached.query_length_tier,
                visual_clauses=cached.visual_clauses,
                ocr_phrases=cached.ocr_phrases,
                asr_phrases=cached.asr_phrases,
                object_requirements=cached.object_requirements,
                has_explicit_ocr_intent=cached.has_explicit_ocr_intent,
                has_explicit_asr_intent=cached.has_explicit_asr_intent,
                has_spatial_constraints=cached.has_spatial_constraints,
                has_temporal_constraints=cached.has_temporal_constraints,
                query_graph=cached.query_graph,
                routing_mode=cached.routing_mode,
                cache_hit=True,
                decomposer_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        decision = self.complexity_gate.classify(norm_query)

        # Short query fast paths (< 1 ms)
        if decision.tier == "short" and mode != "force_llm":
            return self._decompose_via_rules(
                norm_query,
                t0=t0,
                mode=mode,
                save_short_to_cache=(self.frozen_cache_path is None),
                cache_key=cache_key,
            )

        # Punctuated clean English multi-sentence bypass (< 2 ms, skips heavy LLM call)
        if self.fast_sentence_bypass and mode != "force_llm":
            fast_sents = self._can_fast_bypass_punctuated_sentences(norm_query)
            if fast_sents is not None:
                try:
                    fast_plan = self._build_fast_sentence_plan(
                        fast_sents,
                        norm_query=norm_query,
                        tier=decision.tier,
                        t0=t0,
                    )
                    self._stats["rule_tier_count"] += 1
                    self._ram_cache[cache_key] = fast_plan
                    return fast_plan
                except Exception:
                    pass

        self._stats["cache_misses"] += 1

        # Medium / Long query -> Small-LLM Compact Wire JSON + 5-step Validator
        if self.frozen_cache_path is None:
            try:
                u_prompt, s_prompt, exp_k = self._prepare_llm_prompt(norm_query)
                if s_prompt is None:
                    raw_resp = self.llm_backend.generate(u_prompt)
                else:
                    raw_resp = self.llm_backend.generate(u_prompt, system_prompt=s_prompt)
                if raw_resp is not None:
                    final_plan = self._expand_llm_response(raw_resp, norm_query, decision.tier, t0, expected_k=exp_k)
                    self._stats["llm_live_calls"] += 1
                    self._save_to_cache(cache_key, final_plan)
                    return final_plan
            except Exception:
                pass

        # Deterministic <1ms RuleBasedQueryParser fallback
        fb_graph = self._sanitize_rule_graph(self.rule_parser.parse(norm_query), norm_query)

        fb_graph.parser = ParserMetadata(
            status="fallback",
            model_revision=self.model_revision,
            prompt_version=self.prompt_version,
            confidence_kind="uncalibrated",
        )
        validate("query_graph", fb_graph.to_dict())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._stats["fallback_count"] += 1
        fb_plan = self._build_plan_from_rule_graph(
            fb_graph,
            original_query=norm_query,
            tier=decision.tier,
            routing_mode="fallback",
            latency_ms=latency_ms,
        )
        if cache_key is not None:
            if len(self._ram_cache) >= 2048:
                try:
                    self._ram_cache.pop(next(iter(self._ram_cache)))
                except StopIteration:
                    pass
            self._ram_cache[cache_key] = fb_plan
        return fb_plan

    def parse(self, query: str) -> QueryGraph:
        """Convenience wrapper returning QueryGraph directly."""
        return self.decompose(query).query_graph
