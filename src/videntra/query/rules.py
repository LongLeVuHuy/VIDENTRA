"""Deterministic rule-based query parser mapping natural language to QueryGraph with multi-clause decomposition and 80 COCO synonyms."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from videntra.evidence.normalize import has_vietnamese_diacritics
from .schemas import (
    QueryGraph,
    Entity,
    EntityAttribute,
    Predicate,
    LogicNode,
    ParserMetadata,
)
from .canonicalize import canonicalize_action, canonicalize_spatial, canonicalize_color

# Full bilingual COCO 80 Class Synonyms Map
COCO_SYNONYM_MAP: dict[str, str] = {
    # Person
    "person": "person", "man": "person", "woman": "person", "boy": "person", "girl": "person",
    "guy": "person", "lady": "person", "people": "person", "child": "person", "kid": "person",
    "baby": "person", "player": "person", "chef": "person", "speaker": "person", "someone": "person",
    "children": "person", "men": "person", "women": "person",
    "người": "person", "đàn ông": "person", "phụ nữ": "person", "cô gái": "person", "chàng trai": "person",
    "em bé": "person", "đứa trẻ": "person", "cầu thủ": "person", "đầu bếp": "person",
    # Vehicles
    "bicycle": "bicycle", "bike": "bicycle", "cyclist": "bicycle", "xe đạp": "bicycle",
    "car": "car", "automobile": "car", "sedan": "car", "suv": "car", "van": "car", "ô tô": "car", "xe hơi": "car",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "motorcyclist": "motorcycle", "xe máy": "motorcycle",
    "airplane": "airplane", "plane": "airplane", "máy bay": "airplane",
    "bus": "bus", "xe buýt": "bus",
    "train": "train", "tàu hỏa": "train", "xe lửa": "train",
    "truck": "truck", "xe tải": "truck",
    "boat": "boat", "ship": "boat", "thuyền": "boat", "tàu thủy": "boat",
    # Outdoor & Traffic
    "traffic light": "traffic light", "đèn giao thông": "traffic light",
    "fire hydrant": "fire hydrant", "trụ cứu hỏa": "fire hydrant",
    "stop sign": "stop sign", "biển dừng": "stop sign",
    "parking meter": "parking meter", "đồng hồ đỗ xe": "parking meter",
    "bench": "bench", "ghế dài": "bench", "ghế công viên": "bench",
    # Animals
    "bird": "bird", "chim": "bird",
    "cat": "cat", "kitten": "cat", "mèo": "cat",
    "dog": "dog", "puppy": "dog", "hound": "dog", "chó": "dog",
    "horse": "horse", "ngựa": "horse",
    "sheep": "sheep", "cừu": "sheep",
    "cow": "cow", "bò": "cow",
    "elephant": "elephant", "voi": "elephant",
    "bear": "bear", "gấu": "bear",
    "zebra": "zebra", "ngựa vằn": "zebra",
    "giraffe": "giraffe", "hươu cao cổ": "giraffe",
    # Accessories
    "backpack": "backpack", "rucksack": "backpack", "ba lô": "backpack",
    "umbrella": "umbrella", "ô": "umbrella", "dù": "umbrella",
    "handbag": "handbag", "purse": "handbag", "bag": "handbag", "túi xách": "handbag", "túi": "handbag",
    "tie": "tie", "necktie": "tie", "cà vạt": "tie",
    "suitcase": "suitcase", "luggage": "suitcase", "vali": "suitcase",
    # Sports
    "frisbee": "frisbee", "đĩa bay": "frisbee",
    "skis": "skis", "skier": "skis", "ván trượt tuyết": "skis",
    "snowboard": "snowboard", "ván trượt tuyết đơn": "snowboard",
    "sports ball": "sports ball", "ball": "sports ball", "ping pong": "sports ball",
    "soccer ball": "sports ball", "basketball": "sports ball", "football": "sports ball", "quả bóng": "sports ball", "bóng": "sports ball",
    "kite": "kite", "diều": "kite",
    "baseball bat": "baseball bat", "gậy bóng chày": "baseball bat",
    "baseball glove": "baseball glove", "găng tay bóng chày": "baseball glove",
    "skateboard": "skateboard", "skater": "skateboard", "ván trượt": "skateboard",
    "surfboard": "surfboard", "surfer": "surfboard", "ván lướt sóng": "surfboard",
    "tennis racket": "tennis racket", "vợt tennis": "tennis racket",
    # Kitchen & Food
    "bottle": "bottle", "water bottle": "bottle", "chai": "bottle", "bình nước": "bottle",
    "wine glass": "wine glass", "ly rượu": "wine glass",
    "cup": "cup", "mug": "cup", "glass": "cup", "cốc": "cup", "ly": "cup", "tách": "cup",
    "fork": "fork", "dĩa": "fork", "nĩa": "fork",
    "knife": "knife", "dao": "knife",
    "spoon": "spoon", "thìa": "spoon", "muỗng": "spoon",
    "bowl": "bowl", "bát": "bowl", "tô": "bowl", "chén": "bowl",
    "banana": "banana", "chuối": "banana",
    "apple": "apple", "táo": "apple",
    "sandwich": "sandwich", "bánh mì kẹp": "sandwich",
    "orange": "orange", "cam": "orange",
    "broccoli": "broccoli", "súp lơ": "broccoli",
    "carrot": "carrot", "cà rốt": "carrot",
    "hot dog": "hot dog", "bánh mì xúc xích": "hot dog",
    "pizza": "pizza", "bánh pizza": "pizza",
    "donut": "donut", "bánh donut": "donut",
    "cake": "cake", "bánh ngọt": "cake", "bánh kem": "cake",
    # Furniture
    "chair": "chair", "seat": "chair", "ghế": "chair",
    "couch": "couch", "sofa": "couch", "ghế sofa": "couch",
    "potted plant": "potted plant", "plant": "potted plant", "chậu cây": "potted plant", "cây cảnh": "potted plant",
    "bed": "bed", "giường": "bed",
    "dining table": "dining table", "table": "dining table", "desk": "dining table", "bàn": "dining table",
    "toilet": "toilet", "bồn cầu": "toilet",
    # Electronics
    "tv": "tv", "television": "tv", "monitor": "tv", "screen": "tv",
    "flat screen": "tv", "tv screen": "tv", "television screen": "tv",
    "tivi": "tv", "màn hình": "tv",
    "laptop": "laptop", "computer": "laptop", "pc": "laptop", "máy tính": "laptop",
    "mouse": "mouse", "mice": "mouse", "chuột máy tính": "mouse",
    "remote": "remote", "điều khiển": "remote",
    "keyboard": "keyboard", "bàn phím": "keyboard",
    "cell phone": "cell phone", "phone": "cell phone", "smartphone": "cell phone", "điện thoại": "cell phone",
    # Appliances & Indoor
    "microwave": "microwave", "lò vi sóng": "microwave",
    "oven": "oven", "lò nướng": "oven",
    "toaster": "toaster", "máy nướng bánh mì": "toaster",
    "sink": "sink", "bồn rửa": "sink",
    "refrigerator": "refrigerator", "fridge": "refrigerator", "tủ lạnh": "refrigerator",
    "book": "book", "sách": "book", "cuốn sách": "book",
    "clock": "clock", "watch": "clock", "đồng hồ": "clock",
    "vase": "vase", "lọ hoa": "vase", "bình hoa": "vase",
    "scissors": "scissors", "kéo": "scissors",
    "teddy bear": "teddy bear", "gấu bông": "teddy bear",
    "hair drier": "hair drier", "máy sấy tóc": "hair drier",
    "toothbrush": "toothbrush", "bàn chải đánh răng": "toothbrush",
}

NUMBER_WORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "single": 1, "một": 1,
    "two": 2, "pair of": 2, "couple of": 2, "hai": 2,
    "three": 3, "ba": 3,
    "four": 4, "bốn": 4,
    "five": 5, "năm": 5,
    "six": 6, "sáu": 6,
    "seven": 7, "bảy": 7,
    "eight": 8, "tám": 8,
    "nine": 9, "chín": 9,
    "ten": 10, "mười": 10,
    "multiple": 2, "several": 2, "many": 2, "group of": 2, "nhiều": 2, "nhóm": 2,
}


INHERENT_PLURAL_NOUNS: set[str] = {
    "people",
    "children",
    "men",
    "women",
    "mice",
}

IRREGULAR_PLURAL_MAP: dict[str, str] = {
    "people": "person",
    "peoples": "person",
    "children": "child",
    "childrens": "child",
    "men": "man",
    "mans": "man",
    "women": "woman",
    "womens": "woman",
    "mice": "mouse",
}


def _singularize_coco_token(word: str) -> str:
    """Normalize English plural nouns (-s, -es, -ies, -ves, irregulars) to singular form."""
    w = word.lower().strip()
    if w in IRREGULAR_PLURAL_MAP:
        return IRREGULAR_PLURAL_MAP[w]
    if w in COCO_SYNONYM_MAP:
        return w
    # 1. -ies -> -y (e.g. puppies -> puppy, parties -> party)
    if w.endswith("ies") and len(w) > 4:
        cand = w[:-3] + "y"
        if cand in COCO_SYNONYM_MAP:
            return cand
    # 2. -ves -> -fe or -f (e.g. knives -> knife, wolves -> wolf)
    if w.endswith("ves") and len(w) > 4:
        cand_fe = w[:-3] + "fe"
        if cand_fe in COCO_SYNONYM_MAP:
            return cand_fe
        cand_f = w[:-3] + "f"
        if cand_f in COCO_SYNONYM_MAP:
            return cand_f
    # 3. -es -> "" or -e (e.g. couches -> couch, buses -> bus, glasses -> glass, horses -> horse)
    if w.endswith("es") and len(w) > 3:
        cand_base = w[:-2]
        if cand_base in COCO_SYNONYM_MAP:
            return cand_base
        cand_e = w[:-1]
        if cand_e in COCO_SYNONYM_MAP:
            return cand_e
    # 4. -s -> "" (e.g. laptops -> laptop, cups -> cup, dogs -> dog)
    if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
        cand = w[:-1]
        if cand in COCO_SYNONYM_MAP:
            return cand
    return w


VALID_COCO_CLASSES: frozenset[str] = frozenset(COCO_SYNONYM_MAP.values())

_ALLOWED_TV_SCREEN_MODIFIERS: frozenset[str] = frozenset({
    "flat", "tv", "television", "wide", "big", "large", "lcd", "led", "plasma", "oled", "qled",
})


def resolve_coco_class(raw_cls: str) -> str | None:
    """Resolve a raw object label to a canonical COCO-80 class, checking phrase aliases before head noun."""
    cleaned = " ".join(str(raw_cls or "").strip().lower().replace("_", " ").split())
    if not cleaned:
        return None
    if cleaned in COCO_SYNONYM_MAP:
        return COCO_SYNONYM_MAP[cleaned]
    if cleaned in VALID_COCO_CLASSES:
        return cleaned

    words = cleaned.split()
    sing_last = _singularize_coco_token(words[-1])
    normalized_words = words[:-1] + [sing_last]
    normalized_phrase = " ".join(normalized_words)
    if normalized_phrase in COCO_SYNONYM_MAP:
        return COCO_SYNONYM_MAP[normalized_phrase]
    if normalized_phrase in VALID_COCO_CLASSES:
        return normalized_phrase

    if len(normalized_words) >= 2:
        bigram = f"{normalized_words[-2]} {normalized_words[-1]}"
        if bigram in COCO_SYNONYM_MAP:
            return COCO_SYNONYM_MAP[bigram]

    head = normalized_words[-1]
    if head in COCO_SYNONYM_MAP:
        mapped = COCO_SYNONYM_MAP[head]
        if head in ("screen", "monitor"):
            modifier = normalized_words[-2] if len(normalized_words) >= 2 else ""
            if modifier and modifier not in _ALLOWED_TV_SCREEN_MODIFIERS:
                return None
        return mapped
    return None


def _get_noun_plural_regex(noun: str) -> str:
    """Generate regex pattern matching singular and inflected plural forms of a noun."""
    words = noun.split()
    if not words:
        return re.escape(noun)
    lead = " ".join(words[:-1]) + " " if len(words) > 1 else ""
    last = words[-1]

    cand_forms = [last]
    if last.endswith("y") and len(last) > 2 and last[-2] not in "aeiou":
        cand_forms.append(last[:-1] + "ies")
    elif last.endswith("fe"):
        cand_forms.append(last[:-2] + "ves")
        cand_forms.append(last + "s")
    elif last.endswith("f") and not last.endswith("ff"):
        cand_forms.append(last[:-1] + "ves")
        cand_forms.append(last + "s")
    elif last.endswith(("s", "sh", "ch", "x", "z")):
        cand_forms.append(last + "es")
        cand_forms.append(last + "s")
    else:
        cand_forms.append(last + "s")
        cand_forms.append(last + "es")

    unique_forms = sorted(set(cand_forms), key=len, reverse=True)
    inner = "|".join(re.escape(f) for f in unique_forms)
    return re.escape(lead) + rf'(?:{inner})'


_PRECOMPILED_COCO_PATTERNS: list[tuple[str, str, re.Pattern[str], set[str]]] = []
for _noun, _coco_class in sorted(COCO_SYNONYM_MAP.items(), key=lambda x: len(x[0]), reverse=True):
    _pat_str = rf'\b(?:(a|an|one|two|three|four|five|six|seven|eight|nine|ten|multiple|several|many|group of|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|nhiều)\s+)?(?:(?!and\b|or\b)[\w-]+\s+)?{_get_noun_plural_regex(_noun)}\b'
    _last_w = _noun.split()[-1]
    _forms = {_last_w, _last_w + "s", _last_w + "es"}
    if _last_w.endswith("y") and len(_last_w) > 2:
        _forms.add(_last_w[:-1] + "ies")
    elif _last_w.endswith("fe"):
        _forms.add(_last_w[:-2] + "ves")
    elif _last_w.endswith("f"):
        _forms.add(_last_w[:-1] + "ves")
    _PRECOMPILED_COCO_PATTERNS.append((_noun, _coco_class, re.compile(_pat_str), _forms))

_BRAND_APPLE_RE = re.compile(r'\bapple\s+(?:store|watch|tv|mac|iphone|ipad|inc)\b')
_TWO_PERSONS_RE = re.compile(
    r'\b(?:a|an|one|the)\s+(?:person|man|woman|boy|girl|guy|lady|child|kid|baby|player|chef|speaker)\s+(?:and|with)\s+(?:a|an|one|the|another)\s+(?:person|man|woman|boy|girl|guy|lady|child|kid|baby|player|chef|speaker)\b'
)
_EN_TOKEN_RE = re.compile(r'\b[a-zA-Z]+\b')
_VI_WORD_RE = re.compile(r'\b[\wà-ỹ]+\b')


@dataclass(frozen=True)
class EventClause:
    """Single decomposed event clause with deterministic ID and temporal relation to previous event."""

    clause_id: str
    text: str
    relation_to_prev: str = "start"  # "start" | "before" | "after" | "simultaneous" | "unknown"
    source_span: str = ""
    polarity: str = "positive"


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|;")
_AFTER_SPLIT_RE = re.compile(r"\b(?:after\s+(?!that\b|which\b)|sau\s+khi\b)", flags=re.IGNORECASE)
_LEADING_AFTER_RE = re.compile(r"^(?:after\s+(?!that\b|which\b)|sau\s+khi\b)\s*", flags=re.IGNORECASE)
_LEADING_BEFORE_RE = re.compile(r"^(?:before\s+(?!that\b)|trước\s+khi\b|truoc\s+khi\b)\s*", flags=re.IGNORECASE)
_SIMULTANEOUS_MARKER_RE = re.compile(
    r"^(?:meanwhile|at\s+the\s+same\s+time|simultaneously|while|trong\s+khi|trong\s+lúc|trong\s+luc|khi\s+đang|khi\s+dang|cùng\s+lúc|cung\s+luc)\b[\s,:-]*",
    flags=re.IGNORECASE,
)
_SEQUENTIAL_MARKER_RE = re.compile(
    r"^(?:and\s+leads\s+into|leading\s+into|followed\s+by|and\s+then|after\s+that|"
    r"then|next(?!\s+to\b)|finally|before|afterward|afterwards|midway(?:\s+through)?|at\s+the\s+end|"
    r"trước\s+khi|truoc\s+khi|sau\s+đó|sau\s+do|rồi\s+sau\s+đó|roi\s+sau\s+do|rồi|roi|tiếp\s+theo|tiep\s+theo|tiếp\s+đó|tiep\s+do|kế\s+tiếp|ke\s+tiep|cuối\s+cùng|cuoi\s+cung|khi\s+kết\s+thúc|đầu\s+tiên|dau\s+tien)\b[\s,:-]*",
    flags=re.IGNORECASE,
)
_FORWARD_SPLIT_RE = re.compile(
    r"(\b(?:and\s+leads\s+into|leading\s+into|followed\s+by|and\s+then|after\s+that|"
    r"at\s+the\s+same\s+time|simultaneously|meanwhile|while|afterwards?|then|next(?!\s+to\b)|finally|"
    r"before|midway(?:\s+through)?|at\s+the\s+end|trước\s+khi|truoc\s+khi|sau\s+đó|sau\s+do|rồi\s+sau\s+đó|roi\s+sau\s+do|"
    r"rồi|roi|tiếp\s+theo|tiep\s+theo|tiếp\s+đó|tiep\s+do|kế\s+tiếp|ke\s+tiep|cuối\s+cùng|cuoi\s+cung|khi\s+kết\s+thúc|trong\s+khi|trong\s+lúc|trong\s+luc|khi\s+đang|khi\s+dang|cùng\s+lúc|cung\s+luc|and(?=\s+\w+ing))\b)",
    flags=re.IGNORECASE,
)
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:không|chưa|chẳng|đừng|chớ|without|not|no|never|didn't|doesn't|don't|cannot|can't|won't|isn't|aren't)\b",
    re.IGNORECASE,
)
_QUOTED_TEXT_RE = re.compile(r'"[^"]*"|“[^”]*”|„[^“”]*“|«[^»]*»|(?<!\w)\'[^\']*\'(?!\w)')
_QUOTED_LITERAL_RE = re.compile(
    r'("[^"\n]+"|“[^”\n]+”|„[^“”\n]+“|«[^»\n]+»|(?<!\w)\'[^\'\n]+\'(?!\w))'
)


def _mask_quoted_literals(text: str) -> tuple[str, dict[str, str]]:
    """Replace quoted literals with opaque placeholders so temporal/clause splitters never inspect quote contents."""
    mapping: dict[str, str] = {}
    if not text:
        return text, mapping

    def _repl(match: re.Match[str]) -> str:
        idx = len(mapping)
        token = f"VIDENTRAQUOTED{idx}X"
        while token in text:
            idx += 1
            token = f"VIDENTRAQUOTED{idx}X"
        mapping[token] = match.group(0)
        return token

    masked = _QUOTED_LITERAL_RE.sub(_repl, text)
    return masked, mapping


def _unmask_quoted_literals(text: str, mapping: dict[str, str]) -> str:
    """Restore masked quoted literals back into a clause fragment."""
    if not mapping or not text:
        return text
    out = text
    for token, literal in mapping.items():
        if token in out:
            out = out.replace(token, literal)
    return out


def _find_source_span(candidate: str, original_query: str) -> str:
    if not candidate:
        return ""
    if candidate in original_query:
        return candidate
    idx = original_query.lower().find(candidate.lower())
    if idx != -1:
        return original_query[idx : idx + len(candidate)]
    return ""


def _detect_clause_polarity(text: str) -> str:
    unquoted = _QUOTED_TEXT_RE.sub(" ", text)
    return "negative" if _CLAUSE_NEGATION_RE.search(unquoted) else "positive"


def _split_unquoted_commas(fragment: str) -> list[str]:
    """Split a long clause on commas outside quotes when both sides look like full clauses (>=3 words)."""
    if "," not in fragment or len(fragment.split()) < 7:
        return [fragment]
    parts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    for ch in fragment:
        if ch in ('"', "'"):
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
        if ch == "," and in_quote is None:
            parts.append("".join(buf).strip(" .,;:!?"))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip(" .,;:!?"))
    parts = [p for p in parts if p]
    if len(parts) >= 2 and all(len(p.split()) >= 3 for p in parts):
        return parts
    return [fragment]


def split_query_sentences(query: str) -> list[str]:
    """Split query on sentence punctuation while keeping intra-sentence clauses intact."""
    raw = str(query or "").strip()
    if not raw:
        return []
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
    return parts if len(parts) >= 2 else [raw]


_TRAILING_CONJ_RE = re.compile(
    r"(?:,\s*|\s+)(?:and|và|or|but|rồi|then)\s*$",
    flags=re.IGNORECASE,
)
_POST_AFTER_SEQ_RE = re.compile(
    r"(?:,\s*(?:and\s+)?(?:then|afterwards|later|next|finally|sau\s+đó|tiếp\s+theo)\b|;\s*)",
    flags=re.IGNORECASE,
)


def _normalize_clause_fragment(fragment: str) -> tuple[str, str]:
    """Strip edge punctuation & discourse connectives, returning (cleaned_text, relation_hint)."""
    text = fragment.strip().strip(".,;:!?").strip()
    relation = "before"
    if _SIMULTANEOUS_MARKER_RE.match(text):
        relation = "simultaneous"
        text = _SIMULTANEOUS_MARKER_RE.sub("", text).strip(".,;:!? ").strip()
    elif _SEQUENTIAL_MARKER_RE.match(text):
        text = _SEQUENTIAL_MARKER_RE.sub("", text).strip(".,;:!? ").strip()
    elif re.match(r"^(?:and|và|thì)\s+", text, flags=re.IGNORECASE):
        text = re.sub(r"^(?:and|và|thì)\s+", "", text, flags=re.IGNORECASE).strip(".,;:!? ").strip()
    text = _TRAILING_CONJ_RE.sub("", text).strip(".,;:!? ").strip()
    return text, relation


def _split_forward_tokens(text: str, initial_rel: str) -> list[tuple[str, str]]:
    """Split a clause fragment on forward sequential/simultaneous connectives and unquoted commas."""
    tokens = _FORWARD_SPLIT_RE.split(text)
    pairs: list[tuple[str, str]] = []
    next_rel = initial_rel
    for tok in tokens:
        if tok is None or not tok.strip():
            continue
        tok_s = tok.strip()
        if _FORWARD_SPLIT_RE.fullmatch(tok_s):
            if _SIMULTANEOUS_MARKER_RE.match(tok_s):
                next_rel = "simultaneous"
            else:
                next_rel = "before"
            continue

        frag, frag_rel = _normalize_clause_fragment(tok_s)
        if not frag or len(frag.split()) < 2:
            continue
        eff_rel = "simultaneous" if ("simultaneous" in (frag_rel, next_rel)) else next_rel
        sub_frags = _split_unquoted_commas(frag)
        for s_idx, sub in enumerate(sub_frags):
            sub_clean, sub_hint = _normalize_clause_fragment(sub)
            if len(sub_clean.split()) < 2:
                continue
            if s_idx == 0:
                pairs.append((sub_clean, eff_rel))
            else:
                # Comma without explicit connective: keep "unknown" rather than fabricating "before"
                pairs.append((sub_clean, "simultaneous" if sub_hint == "simultaneous" else "unknown"))
        next_rel = "before"
    return pairs


def split_event_clauses_with_relations(
    query: str,
    *,
    max_clauses: int = 32,
) -> tuple[list[EventClause], list[tuple[int, int, str, str]]]:
    """Decompose query into chronological `EventClause` steps and directed `(src, dst, op, span)` edges."""
    raw = query.strip()
    if not raw:
        return [], []

    masked_raw, quote_map = _mask_quoted_literals(raw)
    raw_norm = raw.strip().strip(".,;:!?").strip()
    sentence_parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(masked_raw) if s.strip()]
    if not sentence_parts:
        sentence_parts = [masked_raw]

    ordered_pairs: list[tuple[str, str]] = []
    first_subject = ""

    if len(sentence_parts) >= 2:
        # Preserve 1 sentence = 1 EventClause so GT multi-sentence clause IDs stay aligned.
        for s_idx, sent in enumerate(sentence_parts):
            frag, frag_rel = _normalize_clause_fragment(sent)
            if not frag:
                frag = sent.strip().strip(".,;:!?").strip()
            if not frag:
                continue
            words = frag.split()
            if s_idx == 0 and len(words) >= 2 and words[0].lower() in (
                "a", "an", "the", "two", "three", "four", "five", "multiple"
            ):
                first_subject = f"{words[0]} {words[1]}"
            elif first_subject and words and words[0].lower().endswith("ing") and s_idx > 0:
                frag = f"{first_subject} {frag}"
            ordered_pairs.append((frag, "start" if s_idx == 0 else frag_rel))
    else:
        for sent in sentence_parts:
            sent_trimmed = sent.strip().strip(".,;:!?").strip()
            if not sent_trimmed:
                continue

            if _LEADING_AFTER_RE.match(sent_trimmed):
                rest_after = _LEADING_AFTER_RE.sub("", sent_trimmed, count=1).strip()
                if "," in rest_after:
                    first_b, second_a = [p.strip() for p in rest_after.split(",", 1)]
                    b_pairs = _split_forward_tokens(first_b, "before")
                    a_pairs = _split_forward_tokens(second_a, "before")
                    if b_pairs and a_pairs:
                        ordered_pairs.extend(b_pairs)
                        ordered_pairs.extend(a_pairs)
                        continue

            if _LEADING_BEFORE_RE.match(sent_trimmed):
                rest_before = _LEADING_BEFORE_RE.sub("", sent_trimmed, count=1).strip()
                if "," in rest_before:
                    later_a, earlier_b = [p.strip() for p in rest_before.split(",", 1)]
                    b_pairs = _split_forward_tokens(earlier_b, "before")
                    a_pairs = _split_forward_tokens(later_a, "before")
                    if b_pairs and a_pairs:
                        ordered_pairs.extend(b_pairs)
                        ordered_pairs.extend(a_pairs)
                        continue

            sent_clean, sent_rel = _normalize_clause_fragment(sent_trimmed)
            if not sent_clean:
                continue

            if _AFTER_SPLIT_RE.search(sent_clean):
                sub_parts = _AFTER_SPLIT_RE.split(sent_clean, maxsplit=1)
                if len(sub_parts) == 2:
                    head_clean, _ = _normalize_clause_fragment(sub_parts[0])
                    tail_raw = sub_parts[1]
                    m_seq = _POST_AFTER_SEQ_RE.search(tail_raw)
                    if m_seq is not None:
                        b_raw = tail_raw[: m_seq.start()].strip()
                        c_raw = tail_raw[m_seq.end() :].strip()
                        b_pairs = _split_forward_tokens(b_raw, sent_rel)
                        c_pairs = _split_forward_tokens(c_raw, "before") if c_raw else []
                    else:
                        b_pairs = _split_forward_tokens(tail_raw, sent_rel)
                        c_pairs = []
                    if len(head_clean.split()) >= 2 and b_pairs:
                        # "A after B1 and B2[, then C]" -> chronologically [B1, B2] before A [before C]
                        ordered_pairs.extend(b_pairs)
                        ordered_pairs.append((head_clean, "before"))
                        ordered_pairs.extend(c_pairs)
                        continue

            local_pairs = _split_forward_tokens(sent_clean, sent_rel)
            for local_idx, (frag, eff_rel) in enumerate(local_pairs):
                words = frag.split()
                if not ordered_pairs and local_idx == 0:
                    if words[0].lower() in ("a", "an", "the", "two", "three", "four", "five", "multiple"):
                        first_subject = f"{words[0]} {words[1]}"
                elif first_subject and words[0].lower().endswith("ing") and (local_idx > 0 or ordered_pairs):
                    frag = f"{first_subject} {frag}"
                ordered_pairs.append((frag, eff_rel))

    deduped: list[tuple[str, str]] = []
    for raw_txt, rel in ordered_pairs:
        txt = _unmask_quoted_literals(raw_txt, quote_map)
        if txt.lower() == raw_norm.lower() and len(ordered_pairs) > 1:
            continue
        if deduped and deduped[-1][0].lower() == txt.lower():
            continue
        deduped.append((txt, rel))

    if len(deduped) < 2:
        single = EventClause(
            clause_id="e0",
            text=raw,
            relation_to_prev="start",
            source_span=raw,
            polarity=_detect_clause_polarity(raw),
        )
        return [single], []

    deduped = deduped[: max(2, int(max_clauses))]
    chain: list[EventClause] = []
    edges: list[tuple[int, int, str, str]] = []
    for idx, (txt, rel) in enumerate(deduped):
        eff_rel = "start" if idx == 0 else rel
        chain.append(
            EventClause(
                clause_id=f"e{idx}",
                text=txt,
                relation_to_prev=eff_rel,
                source_span=_find_source_span(txt, raw),
                polarity=_detect_clause_polarity(txt),
            )
        )
        if idx > 0:
            edges.append((idx - 1, idx, eff_rel, ""))
    return chain, edges


def decompose_query_event_chain(query: str) -> list[EventClause]:
    """Decompose multi-sentence or multi-clause descriptions into ordered `EventClause` steps (>=4 supported)."""
    chain, _ = split_event_clauses_with_relations(query, max_clauses=32)
    return chain


def decompose_query_clauses(query: str) -> list[str]:
    """Preserve `[original_query, clause_0, clause_1, ...]` with no 3-clause truncation."""
    raw = query.strip()
    if not raw:
        return []
    chain = decompose_query_event_chain(raw)
    result = [raw]
    if len(chain) >= 2:
        for ec in chain:
            if ec.text not in result and ec.text.lower() != raw.lower():
                result.append(ec.text)
    return result


def extract_object_requirements(query: str) -> list[dict[str, Any]]:
    low = query.lower()
    # Exclude brand names before matching objects
    if "apple" in low:
        low = _BRAND_APPLE_RE.sub(' ', low)
    class_to_req: dict[str, dict[str, Any]] = {}
    query_words = set(_VI_WORD_RE.findall(low))

    # Pass 1: Fast pre-compiled regex matching for nouns in COCO_SYNONYM_MAP
    for noun, coco_class, compiled_pat, trig_forms in _PRECOMPILED_COCO_PATTERNS:
        if not (query_words & trig_forms):
            continue
        match = compiled_pat.search(low)
        if match:
            num_word = match.group(1)
            matched_text = match.group(0).strip()
            if num_word:
                cardinality = NUMBER_WORDS.get(num_word, 1)
                has_explicit_num = True
            else:
                last_word = matched_text.split()[-1]
                is_plural = (
                    last_word in INHERENT_PLURAL_NOUNS
                    or noun in INHERENT_PLURAL_NOUNS
                    or last_word.endswith(("ies", "ves"))
                    or (last_word.endswith("es") and not noun.endswith("es"))
                    or (last_word.endswith("s") and not noun.endswith("s"))
                )
                cardinality = 2 if is_plural else 1
                has_explicit_num = False

            new_req = {
                "class_name": coco_class,
                "cardinality": cardinality,
                "count": cardinality,
                "mention": matched_text,
                "_has_num": has_explicit_num,
            }

            if coco_class not in class_to_req:
                class_to_req[coco_class] = new_req
            else:
                old_req = class_to_req[coco_class]
                if cardinality > old_req["cardinality"]:
                    class_to_req[coco_class] = new_req
                elif cardinality == old_req["cardinality"] and has_explicit_num and not old_req["_has_num"]:
                    class_to_req[coco_class] = new_req

    # Pass 2: Fallback single-token singularization for any plural nouns missed
    for tok in _EN_TOKEN_RE.findall(low):
        sing = _singularize_coco_token(tok)
        if sing in COCO_SYNONYM_MAP:
            coco_class = COCO_SYNONYM_MAP[sing]
            num_pattern = rf'\b(a|an|one|two|three|four|five|six|seven|eight|nine|ten|multiple|several|many|group of|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|nhiều)\s+(?:(?!and\b|or\b)[\w-]+\s+)?{re.escape(tok)}\b'
            num_match = re.search(num_pattern, low)
            num_word = num_match.group(1) if num_match else None
            is_plural_tok = (tok != sing) or (tok in INHERENT_PLURAL_NOUNS)
            cardinality = NUMBER_WORDS.get(num_word, 2 if is_plural_tok else 1) if num_word else (2 if is_plural_tok else 1)
            new_req = {
                "class_name": coco_class,
                "cardinality": cardinality,
                "count": cardinality,
                "mention": num_match.group(0).strip() if num_match else tok,
                "_has_num": bool(num_word),
            }
            if coco_class not in class_to_req:
                class_to_req[coco_class] = new_req
            else:
                old_req = class_to_req[coco_class]
                if cardinality > old_req["cardinality"]:
                    class_to_req[coco_class] = new_req
                elif cardinality == old_req["cardinality"] and bool(num_word) and not old_req["_has_num"]:
                    class_to_req[coco_class] = new_req

    results = []
    # Check if two distinct singular person mentions are joined by "and" or "with" (e.g. "a lady and a man", "a man and a woman")
    if "person" in class_to_req and class_to_req["person"]["cardinality"] == 1:
        if _TWO_PERSONS_RE.search(low):
            class_to_req["person"]["cardinality"] = 2
            class_to_req["person"]["count"] = 2

    for req in class_to_req.values():
        req.pop("_has_num", None)
        results.append(req)
    return results


def normalize_object_requirements(
    raw_requirements: list[dict[str, Any]] | tuple[dict[str, Any], ...] | Any,
) -> list[dict[str, Any]]:
    """Normalize detector requirements to canonical COCO-80 entries while preserving span, color, and count."""
    if not raw_requirements:
        return []

    normalized_by_class: dict[str, dict[str, Any]] = {}
    ordered_classes: list[str] = []

    def _upsert(req: dict[str, Any]) -> None:
        canon = req["canonical_class"]
        if canon not in normalized_by_class:
            normalized_by_class[canon] = req
            ordered_classes.append(canon)
            return
        existing = normalized_by_class[canon]
        if int(req["cardinality"]) > int(existing["cardinality"]):
            normalized_by_class[canon]["cardinality"] = int(req["cardinality"])
            normalized_by_class[canon]["count"] = int(req["cardinality"])
        if req.get("color") and not existing.get("color"):
            existing["color"] = req["color"]
        if req.get("span") and not existing.get("span"):
            existing["span"] = req["span"]
            existing["mention"] = req["span"]

    for item in raw_requirements:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("class_name") or item.get("class") or item.get("cls")
        if not raw_name:
            continue
        cls_str = str(raw_name).strip().lower()
        canonical_cls = resolve_coco_class(cls_str)
        raw_count = item.get("cardinality") or item.get("count") or item.get("cnt") or 1
        try:
            count_val = max(1, int(raw_count))
        except (ValueError, TypeError):
            count_val = 1
        raw_color = str(item.get("color") or "").strip()
        canon_color = canonicalize_color(raw_color) if raw_color else None
        raw_span = str(item.get("span") or item.get("mention") or "").strip()

        if canonical_cls is not None and canonical_cls in VALID_COCO_CLASSES:
            entry: dict[str, Any] = {
                **item,
                "class": canonical_cls,
                "class_name": canonical_cls,
                "canonical_class": canonical_cls,
                "cardinality": count_val,
                "count": count_val,
                "color": canon_color,
            }
            if raw_span:
                entry["span"] = raw_span
                entry["mention"] = raw_span
            _upsert(entry)
        else:
            for ext_req in extract_object_requirements(cls_str):
                ext_cls = resolve_coco_class(str(ext_req.get("canonical_class") or ext_req.get("class_name") or ""))
                if ext_cls is None or ext_cls not in VALID_COCO_CLASSES:
                    continue
                ext_cnt = max(count_val, int(ext_req.get("cardinality") or ext_req.get("count") or 1))
                entry = {
                    **ext_req,
                    "class": ext_cls,
                    "class_name": ext_cls,
                    "canonical_class": ext_cls,
                    "cardinality": ext_cnt,
                    "count": ext_cnt,
                    "color": canon_color,
                }
                if raw_span or ext_req.get("mention"):
                    span_val = raw_span or str(ext_req.get("mention"))
                    entry["span"] = span_val
                    entry["mention"] = span_val
                _upsert(entry)

    return [normalized_by_class[c] for c in ordered_classes]


class RuleBasedQueryParser:
    """Parses Vietnamese and English natural language queries into valid QueryGraph schemas."""

    def decompose(self, query: str) -> list[str]:
        return decompose_query_clauses(query)

    def extract_objects(self, query: str) -> list[dict[str, Any]]:
        return extract_object_requirements(query)

    def parse(self, query: str) -> QueryGraph:
        raw_query = query.strip()
        low = raw_query.lower()

        is_vi = has_vietnamese_diacritics(raw_query) or any(
            w in low for w in ("người", "tìm", "sau đó", "áo", "chữ", "nói", "không")
        )
        lang = "vi" if is_vi else "en"

        entities: list[Entity] = []
        predicates: list[Predicate] = []
        ambiguities: list[str] = []
        entity_ids = set()

        def add_entity(e_id: str, e_type: str, mention_span: str, attrs=None, unc=None) -> str:
            if e_id in entity_ids:
                return e_id
            entities.append(
                Entity(
                    id=e_id,
                    type=e_type,
                    mention=mention_span,
                    attributes=attrs or [],
                    uncertainty=unc or [],
                )
            )
            entity_ids.add(e_id)
            return e_id

        # Polarity detection
        # Quoted content is evidence text, not a negation/temporal operator in the query.
        query_without_quotes = _QUOTED_LITERAL_RE.sub(lambda m: " " * len(m.group(0)), raw_query)
        neg_m = re.search(r'\b(không|chưa|không có|not|no|without|never)\b', query_without_quotes, re.IGNORECASE)
        default_polarity = "negative" if neg_m else "positive"

        # 1. OCR text literal extraction
        quote_m = _QUOTED_LITERAL_RE.search(raw_query)
        ocr_entity_id = None
        if quote_m:
            full_span = quote_m.group(0)
            val = full_span[1:-1]
            ocr_entity_id = add_entity("sign", "text_region", full_span)
            predicates.append(
                Predicate(
                    id="sale_ocr",
                    kind="ocr",
                    operator="exact_text",
                    roles={"text_entity": ocr_entity_id},
                    value=val,
                    source_span=full_span,
                    polarity=default_polarity,
                    modality_options=[["ocr"]],
                )
            )
        else:
            kw_m = re.search(r'\b(chữ|biển|sign|text)\s+([A-Za-z0-9_%]+)\b', raw_query, re.IGNORECASE)
            if kw_m:
                full_span = kw_m.group(0)
                val = kw_m.group(2)
                ocr_entity_id = add_entity("sign", "text_region", full_span)
                predicates.append(
                    Predicate(
                        id="sale_ocr",
                        kind="ocr",
                        operator="exact_text",
                        roles={"text_entity": ocr_entity_id},
                        value=val,
                        source_span=full_span,
                        polarity=default_polarity,
                        modality_options=[["ocr"]],
                    )
                )

        # 2. Persons and clothing colors
        person_spans = []
        for m in re.finditer(r'(?:người\s+áo\s+(\w+)|person\s+in\s+(\w+))', raw_query, re.IGNORECASE):
            full_span = m.group(0)
            color_word = (m.group(1) or m.group(2)).lower()
            st_idx = m.start(1) if m.group(1) else m.start(2)
            end_idx = m.end(1) if m.group(1) else m.end(2)
            exact_color_span = raw_query[st_idx:end_idx]

            p_id = f"person_{len(person_spans) + 1}"
            person_spans.append(p_id)

            can_color = canonicalize_color(color_word)
            unc = []
            if color_word == "xanh":
                unc.append("áo xanh có thể blue hoặc green; cần giữ alternative nếu người dùng chưa xác định")
                ambiguities.append("áo xanh chưa phân biệt blue/green")

            attr = EntityAttribute(
                name="clothing_color",
                value=can_color,
                source_span=exact_color_span,
            )
            add_entity(p_id, "person", full_span, attrs=[attr], unc=unc)

        if not person_spans:
            generic_p = re.search(r'\b(người|someone|person|man|woman|girl|boy|lady|guy|people|children|men|women)\b', raw_query, re.IGNORECASE)
            if generic_p:
                p_id = "person_main"
                person_spans.append(p_id)
                add_entity(p_id, "person", generic_p.group(0))

        # 3. Object detection via COCO synonym map
        obj_entity_id = None
        extracted_objs = extract_object_requirements(raw_query)
        for idx, obj_req in enumerate(extracted_objs):
            if obj_req["class_name"] != "person":
                o_id = f"obj_{idx + 1}"
                if obj_entity_id is None:
                    obj_entity_id = o_id
                attrs = [
                    EntityAttribute(name="cardinality", value=str(obj_req["cardinality"]), source_span=obj_req["mention"]),
                    EntityAttribute(name="object_class", value=obj_req["class_name"], source_span=obj_req["mention"]),
                ]
                add_entity(o_id, "object", obj_req["mention"], attrs=attrs)

        # 4. Action detection
        action_m = re.search(r'\b(đưa|trao|tặng|gives?|hands?|chạy|runs?|đi bộ|walks?|nấu|cooks?|ăn|eats?|ngồi|sits?|cắt|cuts?)\b', raw_query, re.IGNORECASE)
        action_pred_id = None
        if action_m:
            act_word = action_m.group(1).lower()
            can_act = canonicalize_action(act_word)
            action_pred_id = "action_main"
            roles = {}
            if person_spans:
                roles["subject"] = person_spans[0]
            if obj_entity_id:
                roles["object"] = obj_entity_id
            if len(person_spans) > 1:
                roles["recipient"] = person_spans[1]

            predicates.append(
                Predicate(
                    id=action_pred_id,
                    kind="action",
                    operator=can_act,
                    roles=roles,
                    source_span=action_m.group(0),
                    polarity=default_polarity,
                    modality_options=[["visual"]],
                )
            )

        # 5. ASR speech detection
        asr_m = re.search(r'\b(nói|kêu|hét|says?|speaking|discussing)\s+([^,.;]+)', raw_query, re.IGNORECASE)
        asr_pred_id = None
        if asr_m:
            full_asr_span = asr_m.group(0)
            speech_val = asr_m.group(2).strip()
            asr_pred_id = "speak_asr"
            roles = {}
            if len(person_spans) > 1:
                roles["speaker"] = person_spans[1]
            elif person_spans:
                roles["speaker"] = person_spans[0]

            predicates.append(
                Predicate(
                    id=asr_pred_id,
                    kind="asr",
                    operator="semantic_phrase",
                    roles=roles,
                    value=speech_val,
                    source_span=full_asr_span,
                    polarity=default_polarity,
                    modality_options=[["asr", "audio_visual"]],
                )
            )

        # 6. Spatial relation detection
        sp_m = re.search(
            r'\b('
            r'to the left of|on the left of|left of|'
            r'to the right of|on the right of|right of|'
            r'in front of|next to|close to|on top of|'
            r'beside|near|above|below|underneath|beneath|under|inside|within|behind|'
            r'phía bên trái|ở bên trái|bên trái|'
            r'phía bên phải|ở bên phải|bên phải|'
            r'phía sau|đằng sau|ở sau|phía trước|đằng trước|'
            r'bên cạnh|kế bên|ở gần|gần|'
            r'phía trên|bên trên|ở trên|'
            r'phía dưới|bên dưới|ở dưới|'
            r'ở bên trong|bên trong|ở trong'
            r')\b',
            raw_query,
            re.IGNORECASE,
        )
        if sp_m:
            sp_phrase = sp_m.group(1).lower()
            can_sp = canonicalize_spatial(sp_phrase)
            if can_sp == "behind":
                ambiguities.append("phía sau chưa chỉ rõ sau người nào hay nền cảnh; không chốt 3D behind")

            roles: dict[str, str] = {}
            sp_start, sp_end = sp_m.start(), sp_m.end()
            pre_ent: tuple[int, str] | None = None
            post_ent: tuple[int, str] | None = None
            for ent in entities:
                mention_low = ent.mention.strip().lower()
                if not mention_low:
                    continue
                search_pos = 0
                while True:
                    idx = low.find(mention_low, search_pos)
                    if idx == -1:
                        break
                    m_end = idx + len(mention_low)
                    if m_end <= sp_start:
                        if pre_ent is None or m_end > pre_ent[0]:
                            pre_ent = (m_end, ent.id)
                    elif idx >= sp_end:
                        if post_ent is None or idx < post_ent[0]:
                            post_ent = (idx, ent.id)
                    search_pos = idx + 1

            if pre_ent and post_ent and pre_ent[1] != post_ent[1]:
                roles["subject"] = pre_ent[1]
                roles["object"] = post_ent[1]
            elif pre_ent:
                roles["subject"] = pre_ent[1]
                fallback_ref = next(
                    (e.id for e in entities if e.id != pre_ent[1]),
                    None,
                )
                if fallback_ref:
                    roles["object"] = fallback_ref
            elif post_ent:
                roles["object"] = post_ent[1]
                fallback_subj = next(
                    (e.id for e in entities if e.id != post_ent[1]),
                    None,
                )
                if fallback_subj:
                    roles["subject"] = fallback_subj
            else:
                if ocr_entity_id:
                    roles["subject"] = ocr_entity_id
                elif obj_entity_id:
                    roles["subject"] = obj_entity_id

                if person_spans:
                    roles["reference"] = person_spans[0]

            predicates.append(
                Predicate(
                    id="spatial_rel",
                    kind="spatial",
                    operator=can_sp,
                    roles=roles,
                    source_span=sp_m.group(0),
                    polarity=default_polarity,
                    modality_options=[["visual"]],
                )
            )

        # 7. Temporal ordering (canonicalized to operator="before")
        temp_m = re.search(
            r'\b(sau khi|after|trước khi|before|sau đó|rồi|and then|then)\b',
            query_without_quotes,
            re.IGNORECASE,
        )
        if temp_m:
            cue = temp_m.group(1).lower()
            event_preds = [p for p in predicates if p.kind in ("action", "ocr", "asr")]
            event_preds.sort(
                key=lambda p: (
                    low.find(p.source_span.lower())
                    if p.source_span and low.find(p.source_span.lower()) >= 0
                    else len(low)
                )
            )
            if len(event_preds) >= 2:
                ev1_id, ev2_id = event_preds[0].id, event_preds[1].id
                ev1_pos = (
                    low.find(event_preds[0].source_span.lower())
                    if event_preds[0].source_span
                    else -1
                )
            else:
                ev1_id = action_pred_id or "action_main"
                ev2_id = asr_pred_id or "speak_asr"
                ev1_pos = -1

            is_prefix = ev1_pos >= 0 and temp_m.start() < ev1_pos
            if cue in ("after", "sau khi"):
                # "A after B" -> B before A; "after B, A" -> B (ev1) before A (ev2)
                role_a, role_b = (ev1_id, ev2_id) if is_prefix else (ev2_id, ev1_id)
            elif cue in ("before", "trước khi") and is_prefix:
                # "before B, A" -> A (ev2) before B (ev1)
                role_a, role_b = ev2_id, ev1_id
            else:
                # "A before B", "A then B", "A sau đó B", "A rồi B" -> A before B
                role_a, role_b = ev1_id, ev2_id

            predicates.append(
                Predicate(
                    id="temporal_order",
                    kind="temporal",
                    operator="before",
                    roles={"event_a": role_a, "event_b": role_b},
                    source_span=temp_m.group(0),
                    polarity="positive",
                    modality_options=[["visual"]],
                )
            )

        # Build LogicNode tree compliant with QueryGraph schema
        p_ids = [p.id for p in predicates]
        if not p_ids:
            # Fallback action
            p_fallback = Predicate(
                id="action_main",
                kind="action",
                operator="generic_action",
                roles={"subject": person_spans[0]} if person_spans else {},
                source_span=raw_query,
                polarity=default_polarity,
            )
            predicates.append(p_fallback)
            p_ids.append("action_main")

        if neg_m and len(predicates) > 1:
            # The rule parser cannot safely bind a negative operator to one of
            # several predicates. Keep the graph but abstain on their polarity.
            ambiguities.append("negation_scope_unresolved")
            for predicate in predicates:
                predicate.uncertainty.append("negation_scope_unresolved")

        root_node = LogicNode(
            id="node_root",
            op="AND",
            children=p_ids,
        )

        meta = ParserMetadata(
            status="validated",
            model_revision="rule-based-2.0",
            prompt_version="qg-v1",
            confidence_kind="uncalibrated",
        )

        qg = QueryGraph(
            original_query=raw_query,
            language=lang,
            entities=entities,
            predicates=predicates,
            logic=[root_node],
            root_id="node_root",
            ambiguities=ambiguities,
            parser=meta,
            schema_version="1.0",
        )
        return qg
