"""TDD tests for structure-preserving VI->EN translation & literal protection (Phase 7)."""
from __future__ import annotations

from videntra.query.rules import RuleBasedQueryParser, decompose_query_event_chain
from videntra.query.translator import VietnameseToEnglishTranslator


def test_structure_preserving_translation_keeps_multi_event_k_for_roi_and_simultaneous() -> None:
    """Pipeline B+E must decompose VI connectives (`rồi`, `trong khi`) before translation so English doesn't collapse to K=1."""
    def _mock_opus(text: str) -> str:
        low = text.lower().strip().rstrip(".")
        if low == "một người đàn ông chạy rồi uống nước":
            # Pipeline A failure mode documented in audit: collapses `rồi` into English `and`
            return "A man runs and drinks water."
        if low == "một người đàn ông chạy":
            return "A man runs."
        if low == "uống nước":
            return "drinks water."
        if low == "một người phụ nữ hát trong khi người khác chơi đàn guitar":
            return "A woman sings and another person plays guitar."
        if low == "một người phụ nữ hát":
            return "A woman sings."
        if low == "người khác chơi đàn guitar":
            return "another person plays guitar."
        return text

    # Pipeline A (legacy full-query) collapses K=2 -> K=1
    tr_a = VietnameseToEnglishTranslator(backend="opus_mt", translate_fn=_mock_opus, structure_preserving=False)
    res_a = tr_a.translate_query("Một người đàn ông chạy rồi uống nước.")
    assert len(decompose_query_event_chain(res_a.translated_text)) == 1

    # Pipeline B+E (structure_preserving=True) preserves K=2 and relation
    tr_b = VietnameseToEnglishTranslator(backend="opus_mt", translate_fn=_mock_opus, structure_preserving=True)
    res_b = tr_b.translate_query("Một người đàn ông chạy rồi uống nước.")
    chain_b = decompose_query_event_chain(res_b.translated_text)
    assert len(chain_b) == 2
    assert chain_b[1].relation_to_prev == "before"

    res_sim = tr_b.translate_query("Một người phụ nữ hát trong khi người khác chơi đàn guitar.")
    chain_sim = decompose_query_event_chain(res_sim.translated_text)
    assert len(chain_sim) == 2
    assert chain_sim[1].relation_to_prev == "simultaneous"


def test_literal_protection_preserves_quoted_ocr_verbatim_across_translation() -> None:
    seen_inputs: list[str] = []

    def _aggressive_translator(text: str) -> str:
        seen_inputs.append(text)
        # Even if translator tries to alter words inside input, quoted literal must stay masked away from it
        return text.replace("TRƯỚC VÀ SAU", "CORRUPTED_TRANSLATION").replace("Một người giơ tấm biển ghi", "A person holds a sign reading").replace("bước đi", "walks away")

    tr = VietnameseToEnglishTranslator(backend="opus_mt", translate_fn=_aggressive_translator, structure_preserving=True)
    q = 'Một người giơ tấm biển ghi "TRƯỚC VÀ SAU" rồi bước đi.'
    res = tr.translate_query(q)

    # Translator never saw the raw quoted literal
    assert all("TRƯỚC VÀ SAU" not in inp for inp in seen_inputs)
    # Restored output preserves exact quoted literal and K=2 chronology
    assert '"TRƯỚC VÀ SAU"' in res.translated_text
    chain = decompose_query_event_chain(res.translated_text)
    assert len(chain) == 2
    qg = RuleBasedQueryParser().parse(res.translated_text)
    assert any(p.kind == "ocr" and p.value == "TRƯỚC VÀ SAU" for p in qg.predicates)


def test_structure_preserving_unaccented_vi_and_reverse_chronology() -> None:
    class _MockRestorer:
        def restore(self, text: str) -> str:
            return (
                text.replace("Sau khi da bong vao luoi", "Sau khi đá bóng vào lưới")
                .replace("cau thu gio tay an mung", "cầu thủ giơ tay ăn mừng")
            )

    def _mock_tr(text: str) -> str:
        low = text.lower()
        if "đá bóng" in low:
            return "kicks the ball into the net"
        if "ăn mừng" in low:
            return "raises arms to celebrate"
        return text

    tr = VietnameseToEnglishTranslator(
        backend="opus_mt",
        translate_fn=_mock_tr,
        diacritic_restorer=_MockRestorer(),
        structure_preserving=True,
    )
    q = "Sau khi da bong vao luoi, cau thu gio tay an mung."
    res = tr.translate_query(q)
    chain = decompose_query_event_chain(res.translated_text)
    assert len(chain) == 2
    assert "kicks" in chain[0].text.lower()
    assert "celebrate" in chain[1].text.lower()
    assert chain[1].relation_to_prev == "before"
