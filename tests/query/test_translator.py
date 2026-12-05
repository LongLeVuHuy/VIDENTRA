"""TDD tests for Vietnamese-to-English query translation and language routing."""
from __future__ import annotations

from videntra.query.translator import (
    TranslationResult,
    VietnameseToEnglishTranslator,
    detect_query_language,
)


def test_detect_query_language_identifies_vi_and_en() -> None:
    assert detect_query_language("A man walks into a kitchen and fries vegetables.") == "en"
    assert detect_query_language("một người đàn ông bước vào bếp và xào rau") == "vi"
    assert detect_query_language("nguoi dan ong mac ao do dang di bo tren duong") == "vi"
    assert detect_query_language("   ") == "en"


def test_translator_preserves_original_query_and_uses_lru_cache() -> None:
    calls: list[str] = []

    def _mock_translate(text: str) -> str:
        calls.append(text)
        return "a man chops vegetables on a wooden board"

    tr = VietnameseToEnglishTranslator(backend="opus_mt", translate_fn=_mock_translate, cache_size=32)

    vi_q = "một người đàn ông thái rau trên thớt gỗ"
    res1 = tr.translate_query(vi_q)
    assert isinstance(res1, TranslationResult)
    assert res1.original_text == vi_q
    assert res1.translated_text == "a man chops vegetables on a wooden board"
    assert res1.source_lang == "vi"
    assert res1.applied is True
    assert len(calls) == 1

    # Second call hits cache with 0 backend invocations
    res2 = tr.translate_query(vi_q)
    assert res2.translated_text == res1.translated_text
    assert res2.cache_hit is True
    assert len(calls) == 1

    # English query bypasses translator cleanly
    en_q = "a dog catches a red ball in the park"
    res_en = tr.translate_query(en_q)
    assert res_en.original_text == en_q
    assert res_en.translated_text == en_q
    assert res_en.source_lang == "en"
    assert res_en.applied is False
    assert len(calls) == 1


def test_translator_off_mode_is_safe_passthrough() -> None:
    tr = VietnameseToEnglishTranslator(backend="off")
    vi_q = "người phụ nữ chơi đàn piano"
    res = tr.translate_query(vi_q)
    assert res.original_text == vi_q
    assert res.translated_text == vi_q
    assert res.applied is False
