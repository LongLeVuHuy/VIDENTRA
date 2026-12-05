"""Speech transcription interfaces with PhoWhisper and deterministic mock implementations."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any
import numpy as np

from videntra.evidence.normalize import normalize_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    confidence: float
    language: str = "vi"
    status: str = "ok"


class ASRTranscriber:
    """Base speech-to-text transcriber interface."""

    def transcribe_chunk(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        raise NotImplementedError


class MockASRTranscriber(ASRTranscriber):
    """Deterministic ASR transcriber for test cases and fast pipelines."""

    def __init__(self, default_text: str = "Cảm ơn bạn rất nhiều", confidence: float = 0.94, language: str = "vi"):
        self.default_text = default_text
        self.confidence = confidence
        self.language = language

    def transcribe_chunk(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        return TranscriptResult(
            text=normalize_text(self.default_text),
            confidence=self.confidence,
            language=self.language,
        )


class PhoWhisperTranscriber(ASRTranscriber):
    """Vietnamese specialist ASR model using PhoWhisper-small (vinai/PhoWhisper-small)."""

    DEFAULT_MODEL_ID = "vinai/PhoWhisper-small"

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = None,
        local_files_only: bool = True,
    ):
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self.model_id = model_id
        self.revision = revision
        self.local_files_only = local_files_only
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        env_asr = os.environ.get("VIDENTRA_ASR_MODEL_DIR")
        candidate_paths = [
            self.model_path,
            Path(env_asr) if env_asr else None,
            Path("models/asr/phowhisper_small"),
        ]
        target_path = None
        for c in candidate_paths:
            if c and c.is_dir() and (c / "config.json").exists():
                target_path = c
                break

        from transformers import WhisperProcessor, WhisperForConditionalGeneration

        if target_path is not None:
            self._processor = WhisperProcessor.from_pretrained(str(target_path), local_files_only=True)
            self._model = WhisperForConditionalGeneration.from_pretrained(
                str(target_path), local_files_only=True
            ).to(self.device)
        elif not self.local_files_only and self.model_id:
            kwargs = {"revision": self.revision} if self.revision else {}
            self._processor = WhisperProcessor.from_pretrained(self.model_id, **kwargs)
            self._model = WhisperForConditionalGeneration.from_pretrained(self.model_id, **kwargs).to(self.device)
        else:
            raise FileNotFoundError("PhoWhisper model checkpoint directory not found")

        self._model.eval()

    def transcribe_chunk(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        """Transcribe single-channel float32 audio chunk."""
        if audio_chunk is None or len(audio_chunk) == 0:
            return TranscriptResult(text="", confidence=0.0, language="vi", status="empty")

        try:
            self._ensure_loaded()
            import torch

            inputs = self._processor(
                audio_chunk,
                sampling_rate=sample_rate,
                return_tensors="pt"
            )
            input_features = inputs.input_features.to(self.device)

            with torch.no_grad():
                predicted_ids = self._model.generate(input_features, language="vi", task="transcribe")

            transcription = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            clean_text = normalize_text(transcription)

            return TranscriptResult(
                text=clean_text,
                confidence=0.90,
                language="vi",
                status="ok",
            )
        except Exception as exc:
            logger.warning("PhoWhisper transcription failed: %s", exc)
            return TranscriptResult(
                text="",
                confidence=0.0,
                language="vi",
                status="error",
            )


def detect_non_latin_script_drift(
    text: str,
    *,
    expected_lang: str | None = None,
    min_alpha_chars: int = 4,
    non_latin_ratio_thresh: float = 0.25,
) -> bool:
    """Detect ASR script hallucinations (e.g. Devanagari/CJK drift) when expecting Latin-script output."""
    if expected_lang is not None and str(expected_lang).strip().lower() not in ("", "en", "vi", "auto"):
        return False
    import unicodedata

    alpha_total = 0
    non_latin = 0
    for ch in str(text or ""):
        if ch.isalpha():
            alpha_total += 1
            uname = unicodedata.name(ch, "")
            if not uname.startswith("LATIN"):
                non_latin += 1
    if alpha_total < int(min_alpha_chars):
        return False
    return (non_latin / float(alpha_total)) >= float(non_latin_ratio_thresh)


class FasterWhisperTranscriber:
    """Faster-Whisper ASR wrapper with automatic non-Latin script-drift retry to English."""

    def __init__(
        self,
        model_dir: str | Path = "models/asr/faster-whisper-small",
        *,
        device: str = "auto",
        compute_type: str | None = None,
        local_files_only: bool = True,
        model: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device_pref = str(device or "auto").lower()
        self.compute_type = compute_type
        self.local_files_only = bool(local_files_only)
        self._model = model
        self.device_used: str = "custom" if model is not None else "unloaded"

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        use_cuda = False
        if self.device_pref in ("auto", "cuda"):
            try:
                import torch
                use_cuda = bool(torch.cuda.is_available())
            except Exception:
                use_cuda = False
        attempts = (
            [("cuda", self.compute_type or "float16"), ("cuda", "int8_float16"), ("cpu", "int8")]
            if use_cuda
            else [("cpu", self.compute_type or "int8")]
        )
        for dev_try, ct_try in attempts:
            try:
                self._model = WhisperModel(
                    str(self.model_dir),
                    device=dev_try,
                    compute_type=ct_try,
                    local_files_only=self.local_files_only,
                )
                self.device_used = f"{dev_try}:{ct_try}"
                return self._model
            except Exception:
                self._model = None
        raise RuntimeError(f"Failed to load Faster-Whisper model from {self.model_dir}")

    def _collect_segments(self, segs_iter: Any, det_lang: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s_idx, seg in enumerate(segs_iter):
            txt = normalize_text(getattr(seg, "text", ""))
            st_ms = int(round(float(getattr(seg, "start", 0.0)) * 1000.0))
            et_ms = int(round(float(getattr(seg, "end", 0.0)) * 1000.0))
            if txt and et_ms > st_ms:
                out.append(
                    {
                        "seg_idx": s_idx,
                        "start_ms": st_ms,
                        "end_ms": et_ms,
                        "raw_text": txt,
                        "language": det_lang,
                        "confidence": round(float(getattr(seg, "avg_logprob", -0.5)), 4),
                    }
                )
        return out

    def transcribe_array(
        self,
        audio_arr: np.ndarray,
        *,
        expected_lang: str | None = "en",
        beam_size: int = 1,
        vad_filter: bool = True,
    ) -> tuple[list[dict[str, Any]], str, float]:
        """Transcribe 16kHz mono float32 audio and retry with `language='en'` if script drift occurs."""
        model = self._ensure_loaded()
        segs_iter, info = model.transcribe(
            audio_arr,
            beam_size=beam_size,
            vad_filter=vad_filter,
            temperature=0.0,
        )
        det_lang = str(getattr(info, "language", "unknown") or "unknown")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        segs = self._collect_segments(segs_iter, det_lang)
        joined = " ".join(s["raw_text"] for s in segs)
        has_drift = detect_non_latin_script_drift(
            joined, expected_lang=expected_lang, non_latin_ratio_thresh=0.05
        ) or any(
            detect_non_latin_script_drift(s["raw_text"], expected_lang=expected_lang)
            for s in segs
        )
        if det_lang not in ("en", "vi") and has_drift:
            segs_en_iter, info_en = model.transcribe(
                audio_arr,
                language="en",
                beam_size=beam_size,
                vad_filter=vad_filter,
                temperature=0.0,
            )
            det_lang = str(getattr(info_en, "language", "en") or "en")
            lang_prob = float(getattr(info_en, "language_probability", lang_prob) or lang_prob)
            segs = self._collect_segments(segs_en_iter, det_lang)
        return segs, det_lang, lang_prob

    def unload(self) -> None:
        self._model = None
