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
    "nguoi", "dan", "ong", "phu", "nu", "mac", "ao", "quan", "dang", "di",
    "bo", "chay", "nhay", "hat", "nau", "an", "uong", "trong", "ngoai", "nha",
    "duong", "xe", "may", "oto", "cho", "meo", "con", "mot", "hai", "ba",
    "sau", "do", "roi", "khi", "luc", "cung", "ben", "canh", "tren", "duoi",
    "noi", "chuyen", "cuoi", "khoc", "cam", "dat", "cat", "xem", "choi",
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
        if vi_hits >= 3 or (vi_hits >= 2 and (vi_hits / float(len(tokens))) >= 0.30):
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
        cache_size: int = 512,
        max_new_tokens: int = 160,
    ) -> None:
        bk = str(backend or "off").strip().lower()
        if bk == "auto":
            bk = "opus_mt"
        if bk not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported translator backend: {backend}")
        self.backend = bk
        self.device_pref = str(device or "auto").strip().lower()
        self.model_dir = resolve_local_translation_dir(self.backend, model_dir) if translate_fn is None else (
            Path(model_dir) if model_dir is not None else None
        )
        self._translate_fn = translate_fn
        self.cache_size = max(0, int(cache_size))
        self.max_new_tokens = max(32, int(max_new_tokens))
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._loaded_device: str | None = None

    @property
    def is_loaded(self) -> bool:
        return (self._translate_fn is not None) or (self._model is not None and self._tokenizer is not None)

    def _ensure_loaded(self) -> bool:
        if self.backend == "off":
            return False
        if self._translate_fn is not None:
            return True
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
            gen_kw: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "num_beams": 2}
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
            return str(self._tokenizer.decode(out_ids[0], skip_special_tokens=True)).strip()

        # Qwen2.5-1.5B fallback/ablation backend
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

    def translate_query(self, query: str) -> TranslationResult:
        """Translate Vietnamese query to English while preserving English inputs untouched."""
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

        t0 = time.perf_counter()
        with self._lock:
            cached = self._cache.get(raw)
            if cached is not None:
                self._cache.move_to_end(raw)
                return TranslationResult(
                    original_text=raw,
                    translated_text=cached,
                    source_lang="vi",
                    applied=True,
                    backend=self.backend,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=True,
                )

            try:
                translated = self._run_model(raw)
                if not translated:
                    translated = raw
                if self.cache_size > 0:
                    self._cache[raw] = translated
                    self._cache.move_to_end(raw)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                return TranslationResult(
                    original_text=raw,
                    translated_text=translated,
                    source_lang="vi",
                    applied=(translated != raw),
                    backend=self.backend,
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
