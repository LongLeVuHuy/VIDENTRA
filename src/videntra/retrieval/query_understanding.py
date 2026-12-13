"""Query lexical tokenization, FTS5 routing, modality classification, and event-chain extraction."""
from __future__ import annotations

import re
from typing import Any, Mapping

from videntra.indexing.text_store import (
    ALL_STOPWORDS,
    GENERIC_VISUAL_WORDS,
    build_fts5_query,
    split_compound_tokens,
)
from videntra.query.llm import is_redundant_visual_clause
from videntra.query.rules import (
    COCO_SYNONYM_MAP,
    EventClause,
    decompose_query_event_chain,
)
from videntra.query.schemas import ModalityRoutingPlan

__all__ = [
    "DOMAIN_LEXICAL_SYNONYMS",
    "_SPEECH_ONLY_CUE_WORDS",
    "_VISUAL_ONLY_CUE_WORDS",
    "_MID_SENTENCE_COMMON_WORDS",
    "_COMMON_INITIAL_OPENERS",
    "_HUMAN_SUBJECT_LOW_WORDS",
    "_COCO_VOCAB_WORDS",
    "_VALID_COCO_CLASSES",
    "apply_domain_synonyms",
    "filter_fts5_cue_tokens",
    "build_routed_fts5_queries",
    "is_common_sentence_initial_word",
    "generate_morphological_stems",
    "analyze_query_lexical_tokens",
    "prepare_fts5_query_and_tokens_text",
    "normalize_temporal_operator",
    "extract_event_chain_from_plan",
    "classify_modality_intent",
]

# Optional caller-supplied domain synonym table (empty by default; no dataset-specific shortcuts).
DOMAIN_LEXICAL_SYNONYMS: dict[str, dict[str, Any]] = {}

_SPEECH_ONLY_CUE_WORDS: frozenset[str] = frozenset({
    "said", "says", "saying", "told", "tells", "speaking", "speaks",
    "asked", "asks", "talking", "talks", "nói", "kể", "hỏi",
})

_VISUAL_ONLY_CUE_WORDS: frozenset[str] = frozenset({
    "wearing", "wears", "holding", "holds", "standing", "sitting",
    "looking", "showing", "shown", "written", "displayed",
    "mặc", "cầm", "đứng", "ngồi", "hiển",
})

_MID_SENTENCE_COMMON_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "two", "three", "four", "five", "one", "several", "multiple", "some",
    "woman", "women", "man", "men", "girl", "girls", "boy", "boys", "person", "people",
    "kid", "kids", "child", "children", "close", "view", "clip", "video", "young", "old",
    "group", "someone", "somebody", "something", "asian", "indian", "american", "black", "white",
    "smiling", "standing", "sitting", "walking", "talking", "eating", "cooking", "playing",
    "daily", "show", "night", "news", "late", "live", "today", "world", "morning", "evening",
    "chef", "doctor", "teacher", "student", "officer", "player", "driver", "singer", "speaker",
})

_COMMON_INITIAL_OPENERS: frozenset[str] = _MID_SENTENCE_COMMON_WORDS | frozenset({
    "six", "seven", "eight", "nine", "ten", "many", "various", "different", "other", "another",
    "baby", "toddler", "infant", "teen", "teenager", "couple", "family", "crowd", "audience",
    "team", "players", "athletes", "students", "clips", "videos", "footage", "scene", "scenes",
    "movie", "film", "trailer", "commercial", "advertisement", "cartoon", "animation", "animated",
    "documentary", "tutorial", "review", "interview", "highlight", "highlights", "gameplay",
    "older", "elderly", "little", "small", "large", "big", "tiny", "huge", "female", "male",
    "red", "blue", "green", "yellow", "running", "singing", "dancing", "driving", "riding",
    "baking", "drawing", "music", "song", "sports", "basketball", "soccer", "football",
    "baseball", "tennis", "golf", "hockey", "boxing", "wrestling", "recipe", "kitchen",
    "police", "soldiers", "animals", "birds", "fish", "horse", "horses", "dogs", "cats",
    "cars", "planes", "trains", "bikes",
})

_HUMAN_SUBJECT_LOW_WORDS: frozenset[str] = frozenset({
    "man", "men", "woman", "women", "girl", "girls", "boy", "boys",
    "person", "people", "kid", "kids", "child", "children", "guy", "guys",
    "baby", "someone", "somebody", "crowd", "audience", "group", "family",
})

_COCO_VOCAB_WORDS: frozenset[str] = frozenset(
    set(COCO_SYNONYM_MAP.keys()) | set(COCO_SYNONYM_MAP.values())
)
_VALID_COCO_CLASSES: frozenset[str] = frozenset(COCO_SYNONYM_MAP.values())


def apply_domain_synonyms(
    token: str,
    cand_tokens: list[str],
    high_spec_tokens: set[str],
    low_spec_tokens: set[str],
    proper_nouns_lower: set[str],
    synonyms_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Expand token using explicit config-driven synonyms_map when contextual preconditions hold."""
    active_map = synonyms_map if synonyms_map is not None else DOMAIN_LEXICAL_SYNONYMS
    spec = active_map.get(token)
    if spec is None:
        return
    req_high = spec.get("required_high", ())
    req_low = spec.get("required_low", ())
    if req_high and not all(t in high_spec_tokens for t in req_high):
        return
    if req_low and not all(t in low_spec_tokens for t in req_low):
        return
    cand_tokens.extend(spec.get("fts_tokens", ()))
    high_spec_tokens.update(spec.get("high_spec", ()))
    proper_nouns_lower.update(spec.get("proper_nouns", ()))


def filter_fts5_cue_tokens(fts_query: str, cue_words: frozenset[str]) -> str:
    """Remove modality-exclusive cue tokens from an FTS5 OR query."""
    if not fts_query:
        return ""
    parts = [p.strip() for p in fts_query.split(" OR ") if p.strip()]
    kept = []
    for part in parts:
        cleaned = part.strip('"').rstrip("*").lower()
        if cleaned and cleaned not in cue_words:
            kept.append(part)
    return " OR ".join(kept)


def build_routed_fts5_queries(
    base_fts: str,
    routing_plan: ModalityRoutingPlan | None,
) -> tuple[str, str]:
    """Build channel-specific OCR and ASR FTS5 queries from ModalityRoutingPlan."""
    if routing_plan is None or routing_plan.routing_mode != "llm_compact":
        return base_fts, base_fts

    orig_norm = routing_plan.original_query.strip().lower()
    ocr_parts: list[str] = []
    for phrase in routing_plan.ocr_phrases:
        if phrase.strip().lower() == orig_norm:
            continue
        pq = build_fts5_query(phrase, enable_prefix=True)
        if pq:
            ocr_parts.append(pq)
    filtered_ocr_base = filter_fts5_cue_tokens(base_fts, _SPEECH_ONLY_CUE_WORDS)
    if filtered_ocr_base:
        ocr_parts.append(filtered_ocr_base)
    fts_ocr = " OR ".join(dict.fromkeys(ocr_parts)) if ocr_parts else base_fts

    asr_parts: list[str] = []
    for phrase in routing_plan.asr_phrases:
        if phrase.strip().lower() == orig_norm:
            continue
        pq = build_fts5_query(phrase, enable_prefix=True)
        if pq:
            asr_parts.append(pq)
    filtered_asr_base = filter_fts5_cue_tokens(base_fts, _VISUAL_ONLY_CUE_WORDS)
    if filtered_asr_base:
        asr_parts.append(filtered_asr_base)
    fts_asr = " OR ".join(dict.fromkeys(asr_parts)) if asr_parts else base_fts

    return fts_ocr, fts_asr


def is_common_sentence_initial_word(w_lower: str) -> bool:
    """Return True when a sentence-initial capitalized word is likely a common English opener."""
    if w_lower in _COMMON_INITIAL_OPENERS or w_lower in GENERIC_VISUAL_WORDS or w_lower in _COCO_VOCAB_WORDS:
        return True
    if len(w_lower) >= 5 and w_lower.endswith(("ing", "ed", "ly")):
        return True
    if len(w_lower) >= 4 and w_lower.endswith("s"):
        singular = w_lower[:-1]
        if singular in _COMMON_INITIAL_OPENERS or singular in GENERIC_VISUAL_WORDS or singular in _COCO_VOCAB_WORDS:
            return True
    return False


def generate_morphological_stems(token: str) -> list[str]:
    """Generate conservative English root stems for long content tokens (len >= 8) to avoid over-stemming."""
    t = token.lower().strip()
    if len(t) < 8 or not t.isalpha() or t in GENERIC_VISUAL_WORDS:
        return []

    stems: list[str] = []
    if t.endswith("ologists") and len(t) >= 10:
        root = t[:-4]
        stems.append(root)
        if root.startswith("ph") and len(root) >= 6:
            stems.append(f"f{root[2:]}")
    elif t.endswith("ologist") and len(t) >= 9:
        root = t[:-3]
        stems.append(root)
        if root.startswith("ph") and len(root) >= 6:
            stems.append(f"f{root[2:]}")
    elif t.endswith("ing"):
        base = t[:-3]
        stems.append(base)
        if len(base) >= 4 and base[-1] == base[-2]:
            stems.append(base[:-1])

    seen: set[str] = set()
    clean_stems: list[str] = []
    for s in stems:
        if len(s) >= 4 and s != t and s not in ALL_STOPWORDS and s not in GENERIC_VISUAL_WORDS and s not in seen:
            seen.add(s)
            clean_stems.append(s)
    return clean_stems


def analyze_query_lexical_tokens(raw_query: str) -> tuple[list[str], set[str], set[str], set[str]]:
    """Extract quoted phrases, proper nouns, and partition query tokens into high-spec and low-spec."""
    quoted_phrases = re.findall(r'["\']([^"\']+)["\']', raw_query)

    clean_text = split_compound_tokens(raw_query)
    tokens = re.findall(r'\b[a-z0-9à-ỹ]+\b', clean_text.lower())

    raw_words = re.findall(r'\b[A-Za-z0-9à-ỹÀ-Ỹ]+\b', raw_query)
    words_in_q = clean_text.strip().split()
    first_word_clean = words_in_q[0].lower() if words_in_q else ""

    proper_nouns: set[str] = set()
    for idx, w in enumerate(raw_words):
        w_lower = w.lower()
        if w_lower in ALL_STOPWORDS or len(w_lower) <= 1:
            continue
        if not w[0].isupper():
            continue
        next_is_cap = (
            idx + 1 < len(raw_words)
            and raw_words[idx + 1][0].isupper()
            and raw_words[idx + 1].lower() not in ALL_STOPWORDS
            and not is_common_sentence_initial_word(raw_words[idx + 1].lower())
        )
        if idx == 0 or w_lower == first_word_clean:
            if (w.isupper() and len(w) >= 2) or next_is_cap or not is_common_sentence_initial_word(w_lower):
                proper_nouns.add(w)
        else:
            if w_lower not in GENERIC_VISUAL_WORDS and w_lower not in _MID_SENTENCE_COMMON_WORDS:
                proper_nouns.add(w)

    high_spec_tokens: set[str] = set()
    low_spec_tokens: set[str] = set()

    for t in tokens:
        if t in ALL_STOPWORDS or len(t) <= 1:
            continue
        if t in GENERIC_VISUAL_WORDS:
            low_spec_tokens.add(t)
        else:
            high_spec_tokens.add(t)

    for pn in proper_nouns:
        pn_lower = pn.lower()
        if pn_lower not in ALL_STOPWORDS and len(pn_lower) > 1:
            low_spec_tokens.discard(pn_lower)
            high_spec_tokens.add(pn_lower)

    for qp in quoted_phrases:
        qp_tokens = re.findall(r'\b[a-z0-9à-ỹ]+\b', split_compound_tokens(qp).lower())
        for qt in qp_tokens:
            if qt not in ALL_STOPWORDS and len(qt) > 1:
                low_spec_tokens.discard(qt)
                high_spec_tokens.add(qt)

    proper_nouns_lower = {pn.lower() for pn in proper_nouns if len(pn) > 1 and pn.lower() not in ALL_STOPWORDS}
    return quoted_phrases, high_spec_tokens, low_spec_tokens, proper_nouns_lower


def prepare_fts5_query_and_tokens_text(
    query: str,
    *,
    synonyms_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, list[str], set[str], set[str], set[str]]:
    """Generate specificity-sorted FTS5 query capped at 14 tokens."""
    quoted_phrases, high_spec_tokens, low_spec_tokens, proper_nouns_lower = analyze_query_lexical_tokens(query)
    base_fts = build_fts5_query(query, enable_prefix=True)

    cand_tokens: list[str] = []
    stem_tokens: list[str] = []
    active_syn = synonyms_map if synonyms_map is not None else DOMAIN_LEXICAL_SYNONYMS

    for qp in quoted_phrases:
        for w in re.findall(r'\b[a-zA-Z0-9à-ỹÀ-Ỹ]+\b', qp):
            w_l = w.lower()
            if w_l not in ALL_STOPWORDS and len(w_l) >= 3:
                cand_tokens.append(f'"{w}"')
                if len(w_l) >= 5:
                    cand_tokens.append(f'{w_l}*')

    for pn in list(proper_nouns_lower):
        if pn not in ALL_STOPWORDS and len(pn) >= 3:
            cand_tokens.append(f'"{pn}"')
            if len(pn) >= 5:
                cand_tokens.append(f'{pn}*')
            apply_domain_synonyms(
                pn, cand_tokens, high_spec_tokens, low_spec_tokens, proper_nouns_lower,
                synonyms_map=active_syn,
            )

    sorted_high = sorted(high_spec_tokens, key=lambda t: len(t), reverse=True)
    for ht in list(sorted_high):
        if ht not in proper_nouns_lower and len(ht) >= 3:
            cand_tokens.append(f'"{ht}"')
            if len(ht) >= 5:
                cand_tokens.append(f'{ht}*')
            apply_domain_synonyms(
                ht, cand_tokens, high_spec_tokens, low_spec_tokens, proper_nouns_lower,
                synonyms_map=active_syn,
            )
        if ht.isalpha() and len(ht) >= 8 and ht not in ALL_STOPWORDS:
            for st in generate_morphological_stems(ht):
                if len(stem_tokens) >= 2:
                    break
                if len(st) >= 5:
                    stem_tokens.append(f"{st}*")

    ordered_words = re.findall(r'\b[a-z0-9à-ỹ]+\b', split_compound_tokens(query).lower())
    compound_tokens: list[str] = []
    for w1, w2 in zip(ordered_words, ordered_words[1:]):
        if (
            len(w1) >= 3
            and len(w2) >= 3
            and w1 not in ALL_STOPWORDS
            and w2 not in ALL_STOPWORDS
            and (w1 in high_spec_tokens or w2 in high_spec_tokens)
        ):
            joined = f"{w1}{w2}"
            if len(joined) >= 6:
                compound_tokens.append(f'"{joined}"')
                if len(compound_tokens) >= 2:
                    break

    low_tokens: list[str] = [
        f'{lt}*'
        for lt in low_spec_tokens
        if lt not in ALL_STOPWORDS and len(lt) >= 4
    ]

    dedup_tokens = list(dict.fromkeys(cand_tokens + stem_tokens[:2] + low_tokens + compound_tokens[:2]))
    selected_tokens = dedup_tokens[:14]
    fts_query = " OR ".join(selected_tokens) if selected_tokens else base_fts
    return fts_query, quoted_phrases, high_spec_tokens, low_spec_tokens, proper_nouns_lower


def normalize_temporal_operator(op: str | None) -> str:
    """Normalize temporal predicate operator into canonical grounder vocabulary."""
    raw = str(op or "").strip().lower()
    if raw in ("before", "then", "followed_by", "next", "precedes"):
        return "before"
    if raw in ("after",):
        return "after"
    if raw in ("simultaneous", "while", "meanwhile", "during", "concurrent", "at_the_same_time"):
        return "simultaneous"
    if raw in ("start", "unknown"):
        return raw
    return "unknown"


def extract_event_chain_from_plan(
    query: str,
    routing_plan: ModalityRoutingPlan | None,
    *,
    ablation_config: str = "A5",
) -> tuple[list[EventClause], list[dict[str, Any]], str]:
    """Extract one authoritative `(event_chain, temporal_edges, source)` from routing_plan or rules."""
    if ablation_config in ("A0", "A1"):
        return [], [], "disabled"

    plan_modes = ("llm_compact", "fast_sentence_split", "canonical_clauses", "fallback")
    if (
        routing_plan is not None
        and routing_plan.routing_mode in plan_modes
        and bool(routing_plan.visual_clauses)
    ):
        raw_clauses = [str(c).strip() for c in routing_plan.visual_clauses if str(c).strip()][:24]
        source = f"routing_plan:{routing_plan.routing_mode}"
        if len(raw_clauses) == 1 and (
            is_redundant_visual_clause(raw_clauses[0], query)
            or (len(raw_clauses[0].split()) <= 2 and len(query.split()) >= 5)
        ):
            return [], [], source

        qg = getattr(routing_plan, "query_graph", None)
        preds = list(getattr(qg, "predicates", []) or []) if qg is not None else []
        action_preds = [p for p in preds if getattr(p, "kind", None) == "action"]
        clause_ids: list[str] = [f"e{i}" for i in range(len(raw_clauses))]
        pid_to_idx: dict[str, int] = {}
        norm_to_idx: dict[str, int] = {}
        for i, c in enumerate(raw_clauses):
            norm_to_idx.setdefault(c.lower(), i)
        unmatched_preds: list[tuple[int, Any]] = []
        matched_indices: set[int] = set()
        for p_idx, p in enumerate(action_preds):
            pid = str(getattr(p, "id", "") or "")
            val = str(getattr(p, "value", "") or getattr(p, "source_span", "") or "").strip().lower()
            if pid and val in norm_to_idx and norm_to_idx[val] not in matched_indices:
                idx_m = norm_to_idx[val]
                pid_to_idx[pid] = idx_m
                matched_indices.add(idx_m)
            else:
                unmatched_preds.append((p_idx, p))
        free_indices = [i for i in range(len(raw_clauses)) if i not in matched_indices]
        for (_, p), idx_m in zip(unmatched_preds, free_indices):
            pid = str(getattr(p, "id", f"e{idx_m}") or f"e{idx_m}")
            pid_to_idx[pid] = idx_m

        temporal_preds = [p for p in preds if getattr(p, "kind", None) == "temporal"]
        temporal_edges: list[dict[str, Any]] = []
        edge_map: dict[tuple[int, int], str] = {}
        for p in temporal_preds:
            roles = getattr(p, "roles", {}) or {}
            sid = str(roles.get("event_a", "") or "")
            did = str(roles.get("event_b", "") or "")
            s_idx = pid_to_idx.get(sid)
            d_idx = pid_to_idx.get(did)
            if s_idx is None or d_idx is None or s_idx == d_idx:
                continue
            op = normalize_temporal_operator(getattr(p, "operator", None))
            edge_map[(s_idx, d_idx)] = op
            temporal_edges.append({
                "src_idx": int(s_idx),
                "dst_idx": int(d_idx),
                "src_id": clause_ids[s_idx],
                "dst_id": clause_ids[d_idx],
                "src_pred_id": sid,
                "dst_pred_id": did,
                "operator": op,
                "polarity": str(getattr(p, "polarity", "positive") or "positive"),
                "source_span": str(getattr(p, "source_span", "") or ""),
            })

        has_any_temporal = bool(temporal_edges)
        chain: list[EventClause] = []
        for i, txt in enumerate(raw_clauses):
            if i == 0:
                rel = "start"
            elif (i - 1, i) in edge_map:
                rel = edge_map[(i - 1, i)]
            elif (i, i - 1) in edge_map:
                rev_op = edge_map[(i, i - 1)]
                if rev_op == "before":
                    rel = "after"
                elif rev_op == "after":
                    rel = "before"
                else:
                    rel = rev_op
            elif not has_any_temporal and routing_plan.routing_mode in ("canonical_clauses", "fast_sentence_split"):
                rel = "before"
            else:
                rel = "unknown"
            chain.append(EventClause(clause_id=clause_ids[i], text=txt, relation_to_prev=rel))
        return chain, temporal_edges, source

    event_chain_raw = decompose_query_event_chain(query)
    filtered_ec = [
        ec for ec in event_chain_raw if not is_redundant_visual_clause(ec.text, query)
    ][:24]
    chain = [
        EventClause(
            clause_id=ec.clause_id,
            text=ec.text,
            relation_to_prev="start" if i == 0 else normalize_temporal_operator(ec.relation_to_prev),
        )
        for i, ec in enumerate(filtered_ec)
    ]
    rule_edges = [
        {
            "src_idx": i - 1,
            "dst_idx": i,
            "src_id": chain[i - 1].clause_id,
            "dst_id": chain[i].clause_id,
            "operator": chain[i].relation_to_prev,
            "polarity": "positive",
            "source_span": "",
        }
        for i in range(1, len(chain))
    ]
    return chain, rule_edges, "rule_event_chain"


def classify_modality_intent(
    query: str,
    routing_plan: ModalityRoutingPlan | None,
    quoted_phrases: list[str],
) -> str:
    """Classify query modality intent into explicit_ocr, explicit_asr, mixed_multimodal, or pure_visual."""
    q_pad = f" {query.lower().strip()} "
    ocr_cues = (
        " whiteboard ", " blackboard ", " on board ", " subtitle ",
        " subtitles ", " written ", " reads ", " slide ", " slides ",
        " title ", " logo ", " on screen ", " text ", " displayed ",
    )
    asr_cues = (
        " explaining ", " caption ", " captions ", " said ", " says ",
        " saying ", " told ", " tells ", " speaking ", " speaks ",
        " asked ", " asks ", " talking ", " talks ",
    )
    has_ocr = bool(quoted_phrases) or any(cue in q_pad for cue in ocr_cues)
    has_asr = any(cue in q_pad for cue in asr_cues)
    if routing_plan is not None:
        if routing_plan.has_explicit_ocr_intent or bool(routing_plan.ocr_phrases):
            has_ocr = True
        if routing_plan.has_explicit_asr_intent or bool(routing_plan.asr_phrases):
            has_asr = True
    if has_ocr and has_asr:
        return "mixed_multimodal"
    if has_ocr:
        return "explicit_ocr"
    if has_asr:
        return "explicit_asr"
    return "pure_visual"
