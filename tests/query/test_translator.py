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


def test_unaccented_vietnamese_routes_to_fallback_not_opus_mt() -> None:
    opus_calls: list[str] = []
    llm_calls: list[str] = []

    def _opus_fn(text: str) -> str:
        opus_calls.append(text)
        return "The bee always goes through the cans."

    def _llm_fb(text: str) -> str:
        llm_calls.append(text)
        return "a man surfs in the sea then rides inside a big wave"

    tr = VietnameseToEnglishTranslator(
        backend="opus_mt",
        translate_fn=_opus_fn,
        unaccented_fallback_fn=_llm_fb,
    )
    q_no_acc = "nguoi dan ong luot van tren bien roi chui vao trong con song lon"
    res = tr.translate_query(q_no_acc)
    assert opus_calls == []
    assert llm_calls == [q_no_acc]
    assert res.applied is True
    assert res.backend == "qwen_unaccented_fallback"
    assert "surfs" in res.translated_text

    # Without fallback fn, unaccented VI must still NOT be sent to opus_mt
    tr_no_fb = VietnameseToEnglishTranslator(backend="opus_mt", translate_fn=_opus_fn)
    res_no_fb = tr_no_fb.translate_query(q_no_acc)
    assert opus_calls == []
    assert res_no_fb.applied is False
    assert res_no_fb.translated_text == q_no_acc


def test_opus_mt_generate_uses_repetition_guards() -> None:
    gen_kwargs_seen: list[dict] = []

    class _FakeTok:
        def __call__(self, text, **kw):
            return {"input_ids": [[1, 2]]}

        def decode(self, ids, skip_special_tokens=True):
            return "the man covered the plastic on the couch"

    class _FakeTensorDict(dict):
        def to(self, dev):
            return self

    class _FakeTok2(_FakeTok):
        def __call__(self, text, **kw):
            import torch

            return _FakeTensorDict({"input_ids": torch.tensor([[1, 2]])})

    class _FakeModel:
        def generate(self, **kw):
            gen_kwargs_seen.append(kw)
            return [[1, 2, 3]]

    tr = VietnameseToEnglishTranslator(backend="opus_mt")
    tr._tokenizer = _FakeTok2()
    tr._model = _FakeModel()
    tr._loaded_device = "cpu"
    out = tr._run_model("người thợ phủ tấm nilon lên ghế")
    assert "plastic" in out
    assert gen_kwargs_seen
    assert gen_kwargs_seen[0].get("no_repeat_ngram_size", 0) >= 2
    assert gen_kwargs_seen[0].get("repetition_penalty", 1.0) > 1.0


def test_collapse_consecutive_word_repeats_handles_triplication() -> None:
    from videntra.query.translator import _collapse_consecutive_word_repeats

    assert (
        _collapse_consecutive_word_repeats("then covered the plastic plastic plastic on the couch")
        == "then covered the plastic on the couch"
    )
    assert (
        _collapse_consecutive_word_repeats("The man smoked and smoked again")
        == "The man smoked and smoked again"
    )
    assert (
        _collapse_consecutive_word_repeats("she had had enough already")
        == "she had had enough already"
    )


def test_unaccented_vietnamese_uses_diacritic_restorer_then_opus_mt() -> None:
    opus_calls: list[str] = []
    restorer_calls: list[str] = []

    class _FakeRestorer:
        def restore(self, text: str) -> str:
            restorer_calls.append(text)
            return "người đàn ông lướt ván trên biển rồi chui vào trong con sóng lớn"

    tr = VietnameseToEnglishTranslator(
        backend="opus_mt",
        device="cpu",
        translate_fn=lambda q: (
            opus_calls.append(q)
            or "A man surfs on the sea and then dives into a big wave."
        ),
        diacritic_restorer=_FakeRestorer(),
    )
    raw = "nguoi dan ong luot van tren bien roi chui vao trong con song lon"
    res = tr.translate_query(raw)
    assert res.applied is True
    assert res.backend == "vit5_diacritics+opus_mt"
    assert "surfs" in res.translated_text
    assert restorer_calls == [raw]
    assert opus_calls == ["người đàn ông lướt ván trên biển rồi chui vào trong con sóng lớn"]

    class _NoopRestorer:
        def restore(self, text: str) -> str:
            return text

    tr_fail = VietnameseToEnglishTranslator(
        backend="opus_mt",
        device="cpu",
        translate_fn=lambda q: "Should not run",
        diacritic_restorer=_NoopRestorer(),
    )
    res_fail = tr_fail.translate_query(raw)
    assert res_fail.applied is False
    assert res_fail.translated_text == raw
