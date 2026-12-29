"""Vietnamese-to-English query translation for VIDENTRA open-vocabulary video search."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence

from videntra.evidence.normalize import has_vietnamese_diacritics

OPUS_MT_VI_EN_MODEL_ID = "Helsinki-NLP/opus-mt-vi-en"
OPUS_MT_VI_EN_REVISION = "c8d2853e77f51aa6cb4c6d56f97ca36718a52c61"
VINAI_VI2EN_V2_MODEL_ID = "vinai/vinai-translate-vi2en-v2"
VINAI_VI2EN_V2_REVISION = "ae7baa85da07dbe8e23ac26a9f5ef560c17e2138"

_VI_ASCII_HINT_WORDS: frozenset[str] = frozenset({
    # Pronouns, classifiers, quantifiers & function words (strictly excluding EN word collisions)
    "nguoi", "dan", "ong", "phu", "nu", "tre", "em", "nhom", "mot", "hai", "bon", "nam",
    "sau", "bay", "tam", "chin", "muoi", "cac", "nhung", "nhieu", "vai", "cua", "cho", "voi",
    "va", "nhung", "roi", "thi", "ma", "nhu", "khi", "luc", "cung", "deu", "khong", "chua",
    "duoc", "dang", "se", "da", "bi", "tai", "tu", "den", "qua", "ve", "ra", "vao", "len",
    "xuong", "trong", "ngoai", "tren", "duoi", "truoc", "ben", "canh", "giua", "gan", "xa",
    "nay", "kia", "day", "do", "ay", "de", "bang", "vi",
    # Common actions & scene nouns
    "mac", "ao", "quan", "mu", "non", "giay", "dep", "kinh", "tui", "cam", "nam", "dat",
    "cat", "xem", "choi", "di", "chay", "nhay", "hat", "cuoi", "khoc", "noi", "chuyen",
    "dung", "ngoi", "nam", "buoc", "quay", "xoay", "nang", "ha", "day", "keo", "nem",
    "bat", "danh", "da", "sut", "boi", "cheo", "thuyen", "luot", "song", "leo", "truot",
    "nau", "xao", "ran", "chien", "nuong", "luoc", "hap", "nhao", "bot", "can", "tron",
    "do", "rot", "muc", "an", "uong", "nha", "bep", "phong", "tap", "san", "cong", "vien",
    "duong", "pho", "bai", "bien", "nuoc", "lua", "khoi", "cay", "co", "hoa", "xe", "may",
    "oto", "dap", "cho", "meo", "con", "qua", "bong", "banh", "chao", "noi", "bat", "dia",
    "thot", "dao", "muong", "dua", "ghe", "ban", "cua", "guong", "den",
    # Colors & modifiers
    "mau", "xanh", "duong", "vang", "trang", "tim", "hong", "nau", "xam", "lon", "nho",
    "nhanh", "cham", "manh", "nhe", "cao", "thap", "dai", "ngan", "mong", "day",
    # Sports / fitness / cooking terms
    "van", "dong", "vien", "thanh", "sao", "xanh", "thai", "cuc", "quyen", "vot", "luoi",
    "bong", "chuyen", "ro", "ban", "tinh", "inox", "go", "nhua", "thuy",
}) - frozenset({"can", "ban", "man", "do", "go", "van", "bat", "cat", "bay", "hay", "may", "an", "den", "nam", "co", "da", "de", "di", "ra", "so", "to", "ma"})

_VI_ASCII_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("van", "dong"), ("dong", "vien"), ("cu", "ta"), ("xanh", "la"), ("xanh", "duong"),
    ("phong", "tap"), ("qua", "dau"), ("nguoi", "dan"), ("dan", "ong"), ("phu", "nu"),
    ("sau", "do"), ("sau", "khi"), ("truoc", "khi"), ("trong", "khi"), ("trong", "luc"),
    ("mac", "ao"), ("di", "bo"), ("nau", "an"), ("choi", "bong"), ("bong", "chuyen"),
    ("bai", "bien"), ("nhao", "bot"), ("nuong", "banh"), ("chao", "den"), ("con", "cho"),
    ("con", "meo"), ("cay", "lan"), ("bat", "inox"), ("nhay", "sao"), ("luot", "song"),
    ("cheo", "thuyen"), ("thai", "cuc"), ("cuc", "quyen"), ("cong", "vien"), ("noi", "chuyen"),
    ("mot", "nhom"), ("hai", "nguoi"), ("ngoai", "troi"), ("can", "mong"), ("thanh", "ta"),
})

_EN_STOPWORDS: frozenset[str] = frozenset({
    "the", "is", "are", "was", "were", "with", "from", "that", "this", "they", "their",
    "into", "onto", "while", "after", "before", "under", "above", "wearing", "playing",
    "holding", "doing", "showing", "walking", "running", "cooking", "between", "through",
})

_WORD_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹ]+")


@dataclass(frozen=True)
class TranslationResult:
    original_text: str
    translated_text: str
    source_lang: str
    applied: bool
    backend: str
    latency_ms: float = 0.0
    cache_hit: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "source_lang": self.source_lang,
            "applied": self.applied,
            "backend": self.backend,
            "latency_ms": round(float(self.latency_ms), 2),
            "cache_hit": self.cache_hit,
            "error": self.error,
        }


_ALLOWED_DOUBLE_WORDS = frozenset({"had", "bye", "very", "really", "that"})
_CONSEC_REPEAT_RE = re.compile(r"\b([A-Za-z]+)(?:\s+\1\b)+", flags=re.IGNORECASE)
_TRANS_QUOTED_RE = re.compile(r'("[^"\n]+"|“[^”\n]+”|„[^“”\n]+“|«[^»\n]+»|(?<!\w)\'[^\'\n]+\'(?!\w))')
_REL_CONNECTOR_MAP: dict[str, str] = {
    "before": ", then ",
    "after": ", after ",
    "simultaneous": ", while ",
    "unknown": "; ",
}
DEFAULT_DIACRITICS_MODEL_DIR = Path("models/translation/vit5-vietnamese-diacritics")


def _mask_literals_for_translation(text: str) -> tuple[str, dict[str, str]]:
    """Mask quoted OCR/ASR literals with quoted numeric sentinels so seq2seq models keep them intact."""
    mapping: dict[str, str] = {}
    if not text:
        return text, mapping

    def _repl(match: re.Match[str]) -> str:
        idx = len(mapping)
        num_code = str(99100 + idx)
        while num_code in text:
            idx += 1
            num_code = str(99100 + idx)
        mapping[num_code] = match.group(0)
        return f'"{num_code}"'

    return _TRANS_QUOTED_RE.sub(_repl, text), mapping


def _unmask_literals_from_translation(text: str, mapping: dict[str, str]) -> str:
    """Restore masked quoted literals verbatim from quoted/unquoted numeric sentinels without stray quotes."""
    if not mapping or not text:
        return text
    out = text
    for num_code, literal in mapping.items():
        # Match sentinel including optional doubled quotes and American-style trailing punctuation inside quotes
        q_pat = re.compile(
            rf'(?:["\'“”‘’«»]\s*)*(?<!\d){re.escape(num_code)}(?!\d)(?P<punct>\s*[.,;!?])?(?:\s*["\'“”‘’«»])*'
        )
        if q_pat.search(out):
            def _restore(m: re.Match[str], lit: str = literal) -> str:
                punct = (m.group("punct") or "").strip()
                return f" {lit}{punct} "

            out = q_pat.sub(_restore, out)
            out = re.sub(r"\s+", " ", out).strip()
            out = re.sub(r"\s+([.,;!?])", r"\1", out)
    return out


def _collapse_consecutive_word_repeats(text: str) -> str:
    """Collapse unintended consecutive word repetitions from seq2seq decoding."""

    def _repl(match: re.Match[str]) -> str:
        word = match.group(1)
        tokens = match.group(0).split()
        if len(tokens) == 2 and word.lower() in _ALLOWED_DOUBLE_WORDS:
            return match.group(0)
        return word

    return _CONSEC_REPEAT_RE.sub(_repl, str(text or ""))


class VietnameseDiacriticRestorer:
    """Lazy CPU seq2seq restorer (`hao0256/vit5-vietnamese-diacritics`) for unaccented Vietnamese."""

    def __init__(self, model_dir: Path | str | None = None, *, max_new_tokens: int = 96) -> None:
        env_dir = os.environ.get("VIDENTRA_DIACRITICS_MODEL_DIR")
        if model_dir is not None:
            self.model_dir = Path(model_dir)
        elif env_dir:
            self.model_dir = Path(env_dir)
        else:
            repo_root = Path(__file__).resolve().parents[3]
            cand = repo_root / DEFAULT_DIACRITICS_MODEL_DIR
            self.model_dir = cand if cand.exists() else DEFAULT_DIACRITICS_MODEL_DIR
        self.max_new_tokens = max(32, int(max_new_tokens))
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return self.model_dir.exists() and (self.model_dir / "config.json").exists()

    def _ensure_loaded(self) -> bool:
        if self._model is not None and self._tokenizer is not None:
            return True
        if not self.is_available():
            return False
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return True
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir), local_files_only=True)
            self._model.eval()
            return True

    def restore(self, text: str) -> str:
        raw = str(text or "").strip()
        if not raw or not self._ensure_loaded():
            return raw
        import torch

        with self._lock:
            inputs = self._tokenizer(raw, return_tensors="pt", truncation=True, max_length=128)
            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            restored = str(self._tokenizer.decode(out_ids[0], skip_special_tokens=True)).strip()
            return restored or raw


def detect_query_language(text: str) -> str:
    """Detect whether a query is Vietnamese (`vi`, accented or unaccented) or English (`en`)."""
    raw = str(text or "").strip()
    if not raw:
        return "en"
    if has_vietnamese_diacritics(raw):
        return "vi"
    tokens = [t.lower() for t in _WORD_RE.findall(raw)]
    if len(tokens) >= 3:
        vi_hits = sum(1 for t in tokens if t in _VI_ASCII_HINT_WORDS)
        bigram_hits = sum(1 for a, b in zip(tokens, tokens[1:]) if (a, b) in _VI_ASCII_BIGRAMS)
        en_stops = sum(1 for t in tokens if t in _EN_STOPWORDS)
        vi_score = vi_hits + 2 * bigram_hits
        if (en_stops == 0 or vi_score >= 3 * en_stops) and (
            vi_score >= 3 or (vi_score >= 2 and (vi_score / float(len(tokens))) >= 0.25)
        ):
            return "vi"
    return "en"


def resolve_local_translation_dir(backend: str, model_dir: Path | str | None = None) -> Path | None:
    """Locate local model snapshot directory for the requested translation backend."""
    candidates: list[Path] = []
    if model_dir is not None:
        candidates.append(Path(model_dir))
    env_var = {
        "opus_mt": os.environ.get("VIDENTRA_OPUS_VI_EN_DIR"),
        "vinai_v2": os.environ.get("VIDENTRA_VINAI_VI_EN_DIR"),
        "qwen_llm": os.environ.get("VIDENTRA_LLM_MODEL_DIR"),
    }.get(backend)
    if env_var:
        candidates.append(Path(env_var))

    if backend == "opus_mt":
        candidates.extend([
            Path("models/translation/opus-mt-vi-en"),
            Path("models/hf_cache/hf/models--Helsinki-NLP--opus-mt-vi-en"),
        ])
    elif backend == "vinai_v2":
        candidates.extend([
            Path("models/translation/vinai-translate-vi2en-v2"),
            Path("models/hf_cache/hf/models--vinai--vinai-translate-vi2en-v2"),
        ])
    elif backend == "qwen_llm":
        candidates.append(Path("models/llm/qwen2.5-1.5b-instruct"))

    for cand in candidates:
        if (cand / "config.json").is_file():
            return cand
        snaps = cand / "snapshots"
        if snaps.is_dir():
            for child in sorted(snaps.iterdir()):
                if (child / "config.json").is_file():
                    return child
    return None


class VietnameseToEnglishTranslator:
    """Low-latency local VI->EN query translator with LRU cache & zero mutation of English inputs."""

    SUPPORTED_BACKENDS = ("opus_mt", "vinai_v2", "qwen_llm", "off")

    def __init__(
        self,
        *,
        backend: str = "opus_mt",
        device: str = "auto",
        model_dir: Path | str | None = None,
        translate_fn: Callable[[str], str] | None = None,
        unaccented_fallback_fn: Callable[[str], str] | None = None,
        diacritic_restorer: Any | None = None,
        shared_llm_backend: Any | None = None,
        cache_size: int = 512,
        max_new_tokens: int = 160,
        structure_preserving: bool = False,
    ) -> None:
        bk = str(backend or "off").strip().lower()
        if bk == "auto":
            bk = "opus_mt"
        if bk not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported translator backend: {backend}")
        self.backend = bk
        self.device_pref = str(device or "auto").strip().lower()
        self.model_dir = (
            resolve_local_translation_dir(self.backend, model_dir)
            if (translate_fn is None and shared_llm_backend is None)
            else (Path(model_dir) if model_dir is not None else None)
        )
        self._translate_fn = translate_fn
        self.unaccented_fallback_fn = unaccented_fallback_fn
        self._diacritic_restorer = diacritic_restorer
        self._shared_llm_backend = shared_llm_backend
        self.cache_size = max(0, int(cache_size))
        self.max_new_tokens = max(32, int(max_new_tokens))
        self.structure_preserving = bool(structure_preserving)
        self._cache: OrderedDict[tuple[str, bool], tuple[str, str]] = OrderedDict()
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._loaded_device: str | None = None

    @property
    def is_loaded(self) -> bool:
        if self._translate_fn is not None:
            return True
        if self.backend == "qwen_llm" and self._shared_llm_backend is not None:
            return bool(getattr(self._shared_llm_backend, "enabled", True))
        return self._model is not None and self._tokenizer is not None

    def _ensure_loaded(self) -> bool:
        if self.backend == "off":
            return False
        if self._translate_fn is not None:
            return True
        if self.backend == "qwen_llm" and self._shared_llm_backend is not None:
            if hasattr(self._shared_llm_backend, "preload"):
                return bool(self._shared_llm_backend.preload())
            return bool(getattr(self._shared_llm_backend, "enabled", True))
        if self._model is not None and self._tokenizer is not None:
            return True
        if self.model_dir is None or not (self.model_dir / "config.json").is_file():
            return False

        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        use_cuda = (self.device_pref in ("auto", "cuda")) and torch.cuda.is_available()
        dev = "cuda:0" if use_cuda else "cpu"
        src = str(self.model_dir)
        dtype = torch.float16 if use_cuda else torch.float32

        if self.backend == "opus_mt":
            self._tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                src, torch_dtype=dtype, local_files_only=True
            ).eval().to(dev)
        elif self.backend == "vinai_v2":
            self._tokenizer = AutoTokenizer.from_pretrained(
                src, src_lang="vi_VN", local_files_only=True
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                src, torch_dtype=dtype, local_files_only=True
            ).eval().to(dev)
        elif self.backend == "qwen_llm":
            self._tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
            load_kw: dict[str, Any] = {"local_files_only": True}
            if use_cuda:
                try:
                    from transformers import BitsAndBytesConfig

                    load_kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                    load_kw["device_map"] = {"": 0}
                except Exception:
                    load_kw["torch_dtype"] = torch.float16
            else:
                load_kw["torch_dtype"] = torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(src, **load_kw).eval()
            if not use_cuda:
                self._model = self._model.to("cpu")

        self._loaded_device = dev
        return True

    def preload(self) -> bool:
        with self._lock:
            return self._ensure_loaded()

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._loaded_device = None

    def _run_model(self, text: str) -> str:
        if self._translate_fn is not None:
            return str(self._translate_fn(text)).strip()
        if not self._ensure_loaded():
            raise RuntimeError(f"Translation model unavailable for backend={self.backend}")

        import torch

        dev = self._loaded_device or "cpu"
        if self.backend in ("opus_mt", "vinai_v2"):
            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            )
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            gen_kw: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "num_beams": 2,
                "no_repeat_ngram_size": 3,
                "repetition_penalty": 1.18,
            }
            if hasattr(self._model, "generation_config") and getattr(self._model.generation_config, "max_length", None) is not None:
                self._model.generation_config.max_length = None
            if self.backend == "vinai_v2":
                en_id = None
                if hasattr(self._tokenizer, "lang_code_to_id") and "en_XX" in self._tokenizer.lang_code_to_id:
                    en_id = int(self._tokenizer.lang_code_to_id["en_XX"])
                elif hasattr(self._tokenizer, "convert_tokens_to_ids"):
                    cand_id = int(self._tokenizer.convert_tokens_to_ids("en_XX"))
                    if cand_id != int(getattr(self._tokenizer, "unk_token_id", -1)):
                        en_id = cand_id
                if en_id is not None:
                    gen_kw["decoder_start_token_id"] = en_id
            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, **gen_kw)
            decoded = str(self._tokenizer.decode(out_ids[0], skip_special_tokens=True)).strip()
            return _collapse_consecutive_word_repeats(decoded)

        # Qwen2.5-1.5B shared or standalone backend
        if self.backend == "qwen_llm" and self._shared_llm_backend is not None:
            sys_prompt = (
                "Translate the Vietnamese text literally and faithfully into natural English. "
                "Preserve every object, color, action, and sequence exactly without inventing or changing details. "
                "Output ONLY the English translation."
            )
            out = self._shared_llm_backend.generate(
                str(text or "").strip(),
                deadline_ms=4500,
                system_prompt=sys_prompt,
            )
            return _collapse_consecutive_word_repeats(str(out or "").strip())

        messages = [
            {
                "role": "system",
                "content": "Translate the Vietnamese video search description into concise, natural English. Output ONLY the English translation.",
            },
            {"role": "user", "content": text},
        ]
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        model_dev = next(self._model.parameters()).device
        inputs = {k: v.to(model_dev) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_toks = out_ids[0, inputs["input_ids"].shape[1]:]
        return str(self._tokenizer.decode(gen_toks, skip_special_tokens=True)).strip()

    def _translate_preserving_structure(
        self,
        work_text: str,
        translate_clause_fn: Callable[[str], str],
    ) -> str:
        from videntra.query.rules import _CLAUSE_NEGATION_RE, decompose_query_event_chain

        chain = decompose_query_event_chain(work_text)
        if len(chain) < 2:
            return str(translate_clause_fn(work_text) or "").strip()

        pieces: list[str] = []
        rels: list[str] = []
        for ec in chain:
            c_raw = str(ec.text or "").strip()
            t_c = str(translate_clause_fn(c_raw) or "").strip()
            # Strip trailing punctuation outside or just inside a closing quote (e.g., `"99100."` -> `"99100"`)
            t_c = re.sub(r'([.,;!?]+)(?=["\'”»]?\s*$)', "", t_c).rstrip(".,;!? ").strip()
            if not t_c:
                t_c = c_raw.rstrip(".,;!? ").strip()
            if len(t_c.split()) == 1 and t_c.isalpha():
                t_c = f"they {t_c}"
            if ec.polarity == "negative" and not _CLAUSE_NEGATION_RE.search(t_c):
                t_c = f"without {t_c}"
            pieces.append(t_c)
            rels.append(str(ec.relation_to_prev or "before"))

        joined = pieces[0]
        for idx in range(1, len(pieces)):
            conn = _REL_CONNECTOR_MAP.get(rels[idx], ", then ")
            joined = f"{joined}{conn}{pieces[idx]}"
        if work_text.rstrip().endswith((".", "!", "?")) and not joined.endswith((".", "!", "?")):
            joined = f"{joined}."
        return joined

    def translate_query(
        self,
        query: str,
        *,
        structure_preserving: bool | None = None,
    ) -> TranslationResult:
        """Translate Vietnamese query to English while preserving English inputs, literals, and chronology."""
        raw = str(query or "").strip()
        src_lang = detect_query_language(raw)
        if not raw or src_lang != "vi" or self.backend == "off":
            return TranslationResult(
                original_text=raw,
                translated_text=raw,
                source_lang=src_lang,
                applied=False,
                backend=self.backend,
                latency_ms=0.0,
            )

        use_struct = self.structure_preserving if structure_preserving is None else bool(structure_preserving)
        cache_key = (raw, use_struct)
        t0 = time.perf_counter()
        is_unaccented_vi = (not has_vietnamese_diacritics(raw)) and (self.backend in ("opus_mt", "vinai_v2", "qwen_llm"))

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                c_text, c_backend = cached
                self._cache.move_to_end(cache_key)
                return TranslationResult(
                    original_text=raw,
                    translated_text=c_text,
                    source_lang="vi",
                    applied=True,
                    backend=c_backend,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=True,
                )

            try:
                eff_backend = self.backend
                masked_raw, lit_map = _mask_literals_for_translation(raw)
                if is_unaccented_vi and self.unaccented_fallback_fn is not None:
                    fb_fn = self.unaccented_fallback_fn
                    translated = (
                        self._translate_preserving_structure(masked_raw, fb_fn)
                        if use_struct
                        else str(fb_fn(masked_raw) or "").strip()
                    )
                    eff_backend = "qwen_unaccented_fallback"
                elif is_unaccented_vi:
                    if self._diacritic_restorer is None and self._translate_fn is None:
                        cand_restorer = VietnameseDiacriticRestorer()
                        if cand_restorer.is_available():
                            self._diacritic_restorer = cand_restorer
                    restored = (
                        str(self._diacritic_restorer.restore(masked_raw) or "").strip()
                        if self._diacritic_restorer is not None
                        else ""
                    )
                    if not restored or not has_vietnamese_diacritics(restored):
                        return TranslationResult(
                            original_text=raw,
                            translated_text=raw,
                            source_lang="vi",
                            applied=False,
                            backend=self.backend,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    translated = (
                        self._translate_preserving_structure(restored, self._run_model)
                        if use_struct
                        else self._run_model(restored)
                    )
                    eff_backend = f"vit5_diacritics+{self.backend}"
                else:
                    translated = (
                        self._translate_preserving_structure(masked_raw, self._run_model)
                        if use_struct
                        else self._run_model(masked_raw)
                    )
                if use_struct:
                    eff_backend = f"{eff_backend}+struct"
                translated = _unmask_literals_from_translation(translated, lit_map)
                if not translated:
                    translated = raw
                if self.cache_size > 0 and translated != raw:
                    self._cache[cache_key] = (translated, eff_backend)
                    self._cache.move_to_end(cache_key)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                return TranslationResult(
                    original_text=raw,
                    translated_text=translated,
                    source_lang="vi",
                    applied=(translated != raw),
                    backend=eff_backend,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=False,
                )
            except Exception as exc:
                return TranslationResult(
                    original_text=raw,
                    translated_text=raw,
                    source_lang="vi",
                    applied=False,
                    backend=self.backend,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error=str(exc),
                )

    def translate_batch(self, queries: Sequence[str]) -> list[TranslationResult]:
        return [self.translate_query(q) for q in queries]


def translate_unaccented_vi_with_llm(llm_backend: Any, text: str) -> str:
    """Translate unaccented Vietnamese video search queries using an already-loaded LocalSmallLLMBackend."""
    if llm_backend is None or not getattr(llm_backend, "enabled", False):
        return ""
    sys_prompt = (
        "You translate Vietnamese (including unaccented Vietnamese without diacritics) "
        "video search descriptions into concise, natural English. "
        "Output ONLY the English translation sentence, with no quotes or explanation."
    )
    out = llm_backend.generate(str(text or "").strip(), deadline_ms=4500, system_prompt=sys_prompt)
    return str(out or "").strip()
