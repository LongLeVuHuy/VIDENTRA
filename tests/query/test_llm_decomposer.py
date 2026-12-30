"""Unit tests for Phase 7.2 Small-LLM Query Decomposer, Modality Router, and Semantic Validator."""
import json
import time
from pathlib import Path

import pytest

from videntra.contracts import validate
from videntra.query.llm import (
    AdaptiveQueryDecomposer,
    DeadlineStoppingCriteria,
    EXTRACTIVE_V2_SYSTEM_PROMPT,
    LocalSmallLLMBackend,
    QueryComplexityGate,
    SemanticDecomposerValidator,
    expand_compact_wire_to_query_graph,
    get_system_prompt_for_version,
    is_generic_placeholder_clause,
)
from videntra.query.schemas import CompactDecomposedQuery, ModalityRoutingPlan


# ---------------------------------------------------------------------------
# 1. QueryComplexityGate (Short / Medium / Long + Tri-Modal Broadcast)
# ---------------------------------------------------------------------------


def test_complexity_gate_short_visual_vs_tri_modal():
    gate = QueryComplexityGate()

    # Simple visual short queries (1-4 words, no proper noun/number/acronym/modal cue)
    d1 = gate.classify("người đi xe đạp")
    assert d1.tier == "short"
    assert d1.routing_mode == "fast_rule"

    d2 = gate.classify("a dog catching frisbee")
    assert d2.tier == "short"
    assert d2.routing_mode == "fast_rule"

    # Short queries with proper noun, number/percentage, or acronym -> Tri-Modal Broadcast
    d3 = gate.classify("Gordon Ramsay")
    assert d3.tier == "short"
    assert d3.routing_mode == "tri_modal_broadcast"

    d4 = gate.classify("chữ SALE 50%")
    assert d4.tier == "short"
    assert d4.routing_mode == "tri_modal_broadcast"


def test_complexity_gate_medium_and_long():
    gate = QueryComplexityGate()

    medium = gate.classify("Người phụ nữ mặc áo đỏ đứng bên trái chiếc ô tô")
    assert medium.tier == "medium"
    assert medium.routing_mode == "llm_compact"

    long_words = gate.classify(
        "Đầu tiên một đầu bếp đang thái hành tây trên thớt gỗ rồi cho hành vào chảo xào "
        "sau đó anh ấy cầm đĩa thức ăn đặt lên bàn"
    )
    assert long_words.tier == "long"
    assert long_words.routing_mode == "llm_compact"

    # >= 2 temporal clauses also triggers long tier even if <= 18 words
    multi_temporal = gate.classify("Người đàn ông tắt đèn sau khi đóng cửa rồi ngồi xuống ghế")
    assert multi_temporal.tier == "long"
    assert multi_temporal.temporal_clause_count >= 2


# ---------------------------------------------------------------------------
# 2. Short Query Routing in AdaptiveQueryDecomposer (Vi & En)
# ---------------------------------------------------------------------------


def test_short_visual_query_uses_fast_rule_without_calling_llm(tmp_path: Path):
    llm_called = False

    def fail_if_called(_prompt: str) -> str:
        nonlocal llm_called
        llm_called = True
        return "{}"

    backend = LocalSmallLLMBackend(generate_fn=fail_if_called)
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )

    plan = decomposer.decompose("a dog catching frisbee")
    assert isinstance(plan, ModalityRoutingPlan)
    assert llm_called is False
    assert plan.query_length_tier == "short"
    assert plan.routing_mode == "fast_rule"
    assert plan.visual_clauses == ("a dog catching frisbee",)
    assert plan.ocr_phrases == ()
    assert plan.asr_phrases == ()
    assert plan.has_explicit_ocr_intent is False
    assert plan.has_explicit_asr_intent is False
    validate("query_graph", plan.query_graph.to_dict())


def test_short_proper_noun_triggers_tri_modal_broadcast(tmp_path: Path):
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(enabled=False),
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )
    plan = decomposer.decompose("Gordon Ramsay")
    assert plan.query_length_tier == "short"
    assert plan.routing_mode == "tri_modal_broadcast"
    assert "Gordon Ramsay" in plan.visual_clauses
    assert "Gordon Ramsay" in plan.ocr_phrases
    assert "Gordon Ramsay" in plan.asr_phrases
    assert plan.has_explicit_ocr_intent is True
    assert plan.has_explicit_asr_intent is True


# ---------------------------------------------------------------------------
# 3. Medium Query Compact Wire Expansion & Modality Routing
# ---------------------------------------------------------------------------


def test_medium_query_compact_wire_decomposition_vi_en(tmp_path: Path):
    query = (
        "Người phụ nữ mặc áo đỏ bên trái ô tô nói thời tiết có chữ BREAKING NEWS"
    )
    compact_wire = {
        "lang": "vi",
        "events": [
            {
                "id": "e1",
                "vis": "woman in red shirt standing left of a car",
                "ocr": ["BREAKING NEWS"],
                "asr": ["thời tiết", "weather"],
                "objs": [
                    {"id": "p1", "cls": "phụ nữ", "cnt": 1, "color": "đỏ", "span": "Người phụ nữ mặc áo đỏ"},
                    {"id": "o1", "cls": "ô tô", "cnt": 1, "color": "", "span": "ô tô"},
                ],
                "pol": "pos",
            }
        ],
        "spatial": [{"subj": "p1", "op": "left_of", "obj": "o1", "pol": "pos"}],
        "temporal": [],
    }

    backend = LocalSmallLLMBackend(generate_fn=lambda _q: f"```json\n{json.dumps(compact_wire)}\n```")
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )

    plan = decomposer.decompose(query)
    assert plan.query_length_tier == "medium"
    assert plan.routing_mode == "llm_compact"
    assert plan.query_graph.parser.status == "validated"
    assert plan.visual_clauses == ("woman in red shirt standing left of a car",)
    assert plan.ocr_phrases == ("BREAKING NEWS",)
    assert set(plan.asr_phrases) == {"thời tiết", "weather"}
    assert plan.has_explicit_ocr_intent is True
    assert plan.has_explicit_asr_intent is True
    assert plan.has_spatial_constraints is True
    assert plan.has_temporal_constraints is False
    assert any(obj["class"] == "person" and obj["color"] == "red" for obj in plan.object_requirements)
    assert any(obj["class"] == "car" for obj in plan.object_requirements)
    validate("query_graph", plan.query_graph.to_dict())


# ---------------------------------------------------------------------------
# 4. Long Query & Temporal Inversion ("sau khi", "trước khi", "after")
# ---------------------------------------------------------------------------


def test_long_query_temporal_inversion_chronological_order(tmp_path: Path):
    query = (
        "Người đàn ông mở cửa phòng sau khi tắt đèn và trước khi bước ra ngoài "
        "thì anh ấy quay lại nói tạm biệt với mọi người"
    )
    # Events listed in surface order (open door -> turn off light -> step out),
    # while temporal edges specify actual chronological order: e2 -> e1 -> e3.
    compact_wire = {
        "lang": "vi",
        "events": [
            {"id": "e1", "vis": "man opening the door", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
            {"id": "e2", "vis": "man turning off the light", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
            {"id": "e3", "vis": "man stepping outside saying goodbye", "ocr": [], "asr": ["tạm biệt"], "objs": [], "pol": "pos"},
        ],
        "spatial": [],
        "temporal": [
            {"first": "e1", "op": "after", "second": "e2"},   # Inverted: e2 before e1
            {"first": "e1", "op": "before", "second": "e3"},
        ],
    }

    backend = LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(compact_wire))
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )

    plan = decomposer.decompose(query)
    assert plan.query_length_tier == "long"
    assert plan.has_temporal_constraints is True
    assert plan.visual_clauses == (
        "man turning off the light",
        "man opening the door",
        "man stepping outside saying goodbye",
    )
    temporal_preds = [p for p in plan.query_graph.predicates if p.kind == "temporal"]
    assert len(temporal_preds) == 2
    assert all(p.operator == "before" for p in temporal_preds)
    assert temporal_preds[0].roles == {"event_a": "e2_vis", "event_b": "e1_vis"}


# ---------------------------------------------------------------------------
# 5. SemanticDecomposerValidator: Anti-Hallucination, Negation, DAG, Color
# ---------------------------------------------------------------------------


def test_validator_filters_hallucinated_ocr_asr_spans():
    validator = SemanticDecomposerValidator()
    query = "Cô gái cầm cốc cà phê và trên biển có chữ OPEN"
    compact = CompactDecomposedQuery.from_dict(
        {
            "lang": "vi",
            "events": [
                {
                    "id": "e1",
                    "vis": "girl holding coffee cup",
                    "ocr": ["OPEN", "SUBSCRIBE NOW"],
                    "asr": ["buy bitcoin", "cà phê"],
                    "objs": [{"id": "p1", "cls": "girl", "cnt": 1}],
                    "pol": "pos",
                }
            ],
        }
    )

    graph, plan = validator.validate_and_expand(compact, original_query=query)
    assert plan.ocr_phrases == ("OPEN",)
    assert plan.asr_phrases == ("cà phê",)
    validate("query_graph", graph.to_dict())


def test_validator_rejects_temporal_dag_cycle_and_decomposer_falls_back(tmp_path: Path):
    validator = SemanticDecomposerValidator()
    cyclic_wire = {
        "lang": "en",
        "events": [
            {"id": "e1", "vis": "person enters room", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
            {"id": "e2", "vis": "person sits down", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
        ],
        "spatial": [],
        "temporal": [
            {"first": "e1", "op": "before", "second": "e2"},
            {"first": "e2", "op": "before", "second": "e1"},
        ],
    }

    with pytest.raises(ValueError, match="cycle"):
        validator.validate_and_expand(cyclic_wire, original_query="person enters room then sits down")

    backend = LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(cyclic_wire))
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )
    plan = decomposer.decompose("person enters room and then sits down on a chair")
    assert plan.routing_mode == "fallback"
    assert plan.query_graph.parser.status == "fallback"
    validate("query_graph", plan.query_graph.to_dict())


def test_validator_preserves_negation_and_xanh_color_ambiguity():
    validator = SemanticDecomposerValidator()
    query = "Người đàn ông mặc áo xanh không đội mũ bảo hiểm"
    wire = {
        "lang": "vi",
        "events": [
            {
                "id": "e1",
                "vis": "man in blue or green shirt without helmet",
                "ocr": [],
                "asr": [],
                "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": "xanh", "span": "Người đàn ông mặc áo xanh"}],
                "pol": "pos",  # LLM forgot to mark negative polarity
            }
        ],
    }

    graph, _plan = validator.validate_and_expand(wire, original_query=query)
    assert "negation_scope_unresolved" in graph.ambiguities
    assert "blue_or_green" in graph.ambiguities
    assert "blue_or_green" in graph.entities[0].uncertainty
    assert all("negation_scope_unresolved" in p.uncertainty for p in graph.predicates)

    # Negation inside quotes should NOT trigger negation_scope_unresolved
    quoted_query = 'Biển báo trên tường có ghi chữ "không hút thuốc"'
    quoted_wire = {
        "lang": "vi",
        "events": [{"id": "e1", "vis": "sign on wall", "ocr": ["không hút thuốc"], "asr": [], "objs": [], "pol": "pos"}],
    }
    q_graph, _ = validator.validate_and_expand(quoted_wire, original_query=quoted_query)
    assert "negation_scope_unresolved" not in q_graph.ambiguities


# ---------------------------------------------------------------------------
# 6. <1ms Fallback on Disabled / Timed-out LLM & RAM + Disk JSONL Cache
# ---------------------------------------------------------------------------


def test_disabled_llm_fast_fallback_under_5ms(tmp_path: Path):
    backend = LocalSmallLLMBackend(enabled=False)
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )

    query = "Người đàn ông mặc áo đỏ đang đi bộ bên cạnh chiếc xe hơi"
    t0 = time.perf_counter()
    plan = decomposer.decompose(query)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert plan.routing_mode == "fallback"
    assert plan.query_graph.parser.status == "fallback"
    assert elapsed_ms < 25.0  # Rule fallback itself is < 1 ms (generous CI margin)
    assert plan.decomposer_latency_ms < 25.0
    validate("query_graph", plan.query_graph.to_dict())


def test_timeout_llm_triggers_zero_crash_fallback(tmp_path: Path):
    def slow_llm(_prompt: str) -> str:
        time.sleep(0.15)
        return "{}"

    backend = LocalSmallLLMBackend(generate_fn=slow_llm, deadline_ms=25)
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )

    plan = decomposer.decompose("A woman in a red coat walking past a bakery shop")
    assert plan.routing_mode == "fallback"
    assert plan.query_graph.parser.status == "fallback"
    validate("query_graph", plan.query_graph.to_dict())


def test_ram_and_disk_jsonl_cache_hit(tmp_path: Path):
    cache_file = tmp_path / "query_decomposition_cache.jsonl"
    calls = 0

    def counting_llm(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return json.dumps(
            {
                "lang": "en",
                "events": [
                    {"id": "e1", "vis": "chef slicing onions on wooden board", "ocr": [], "asr": [], "objs": [], "pol": "pos"}
                ],
            }
        )

    d1 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=counting_llm),
        cache_path=cache_file,
        enable_disk_cache=True,
    )
    query = "A chef slicing onions on a wooden cutting board"
    p1 = d1.decompose(query)
    assert calls == 1
    assert p1.cache_hit is False
    assert cache_file.exists()

    # Second call on same instance hits RAM cache
    p2 = d1.decompose(query)
    assert calls == 1
    assert p2.cache_hit is True

    # New instance with disabled LLM hits disk JSONL cache
    d2 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(enabled=False),
        cache_path=cache_file,
        enable_disk_cache=True,
    )
    p3 = d2.decompose(query)
    assert p3.cache_hit is True
    assert p3.routing_mode == "llm_compact"
    assert p3.visual_clauses == ("chef slicing onions on wooden board",)

    before = cache_file.read_bytes()
    assert p1.query_graph.parser.model_revision is not None
    frozen = AdaptiveQueryDecomposer.from_frozen_llm_cache(cache_file, p1.query_graph.parser.model_revision)
    assert frozen.decompose(query).routing_mode == "llm_compact"
    assert frozen.decompose(query).cache_hit is True
    assert frozen.decompose("Someone chopping carrots on a board").routing_mode == "fallback"
    assert frozen.llm_backend.enabled is False
    assert cache_file.read_bytes() == before
    with pytest.raises(ValueError, match="Invalid frozen LLM plan"):
        AdaptiveQueryDecomposer.from_frozen_llm_cache(cache_file, "different-revision")


def test_fallback_sanitizes_dangling_temporal_only_rule_graph(tmp_path: Path):
    """Regression: queries yielding only a dangling temporal_order predicate in RuleBasedQueryParser must not crash."""
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(enabled=False),
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )
    plan = decomposer.decompose("something happens and then another thing disappears quickly")
    assert plan.routing_mode == "fallback"
    assert plan.query_graph.parser.status == "fallback"
    assert len(plan.query_graph.predicates) >= 1
    validate("query_graph", plan.query_graph.to_dict())


def test_fallback_sanitizes_case_mismatched_entity_mentions(tmp_path: Path):
    """Regression: capitalized/case-mismatched entity mentions from RuleBasedQueryParser must pass QueryGraph v1."""
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(enabled=False),
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )
    # Uppercase/Titlecase nouns can produce lowercase entity.mention in RuleBasedQueryParser
    plan = decomposer.decompose("A MAN IN A RED SHIRT IS TALKING ABOUT FOOTBALL ON STAGE")
    assert plan.routing_mode == "fallback"
    assert plan.query_graph.parser.status == "fallback"
    validate("query_graph", plan.query_graph.to_dict())


# ---------------------------------------------------------------------------
# 7. VIDENTRA_LLM_DEADLINE_MS & 1.5B Model Discovery
# ---------------------------------------------------------------------------


def test_deadline_ms_env_var_and_cuda_cpu_defaults(monkeypatch):
    monkeypatch.delenv("VIDENTRA_LLM_DEADLINE_MS", raising=False)

    monkeypatch.setattr(LocalSmallLLMBackend, "_has_cuda", staticmethod(lambda: False))
    cpu_backend = LocalSmallLLMBackend(enabled=False)
    assert cpu_backend.deadline_ms == 5000

    monkeypatch.setattr(LocalSmallLLMBackend, "_has_cuda", staticmethod(lambda: True))
    cuda_backend = LocalSmallLLMBackend(enabled=False)
    assert cuda_backend.deadline_ms == 250

    monkeypatch.setenv("VIDENTRA_LLM_DEADLINE_MS", "1234")
    env_backend = LocalSmallLLMBackend(enabled=False)
    assert env_backend.deadline_ms == 1234

    # Explicit deadline_ms always overrides env var and defaults
    explicit_backend = LocalSmallLLMBackend(enabled=False, deadline_ms=42)
    assert explicit_backend.deadline_ms == 42


def test_discover_model_path_prefers_1_5b_and_reflects_model_revision(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models" / "llm"
    models_dir.mkdir(parents=True)
    (models_dir / ".gitkeep").write_text("", encoding="utf-8")
    (models_dir / "qwen2.5-0.5b-instruct").mkdir()
    (models_dir / "qwen2.5-1.5b-instruct").mkdir()

    monkeypatch.delenv("VIDENTRA_LLM_MODEL_PATH", raising=False)
    monkeypatch.setattr(LocalSmallLLMBackend, "DEFAULT_MODELS_DIR", models_dir)

    backend = LocalSmallLLMBackend(enabled=False)
    discovered = backend._discover_model_path()
    assert discovered is not None
    assert discovered.name == "qwen2.5-1.5b-instruct"
    assert backend.model_revision == "qwen2.5-1.5b-instruct"

    # Explicit model_revision is preserved
    custom_backend = LocalSmallLLMBackend(enabled=False, model_revision="custom-rev")
    assert custom_backend.model_revision == "custom-rev"


# ---------------------------------------------------------------------------
# 8. DeadlineStoppingCriteria, Single Executor Lock, & CPU Dynamic Quantization
# ---------------------------------------------------------------------------


def test_deadline_stopping_criteria_stops_after_deadline(monkeypatch):
    import torch

    now = [100.0]
    monkeypatch.setattr("videntra.query.llm.time.monotonic", lambda: now[0])

    criteria = DeadlineStoppingCriteria(deadline_monotonic=105.0)
    input_ids = torch.zeros((2, 4), dtype=torch.long)

    before = criteria(input_ids, scores=None)
    assert isinstance(before, torch.BoolTensor)
    assert before.shape == (2,)
    assert not bool(before.any())

    now[0] = 105.0
    at_deadline = criteria(input_ids, scores=None)
    assert isinstance(at_deadline, torch.BoolTensor)
    assert bool(at_deadline.all())

    # Scalar fallback when input_ids has no tensor shape/device
    assert criteria([[1, 2, 3]], scores=None) is True


def test_hf_invoke_sync_passes_stopping_criteria_and_max_new_tokens():
    import torch
    from transformers import StoppingCriteriaList

    captured_kwargs: dict = {}

    class DummyInputs(dict):
        def to(self, _device):
            return self

    class DummyTokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, texts, return_tensors="pt"):
            return DummyInputs({"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)})

        def decode(self, gen_ids, skip_special_tokens=True):
            return '{"lang":"en","events":[]}'

    class DummyModel:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    backend = LocalSmallLLMBackend(enabled=True, max_new_tokens=96)
    backend._loaded_backend = "transformers"
    backend._hf_tokenizer = DummyTokenizer()
    backend._hf_model = DummyModel()

    deadline = time.monotonic() + 5.0
    out = backend._invoke_sync("test prompt", deadline_monotonic=deadline)
    assert out == '{"lang":"en","events":[]}'
    assert captured_kwargs["max_new_tokens"] == 96
    assert isinstance(captured_kwargs["stopping_criteria"], StoppingCriteriaList)
    assert len(captured_kwargs["stopping_criteria"]) == 1
    assert isinstance(captured_kwargs["stopping_criteria"][0], DeadlineStoppingCriteria)
    assert captured_kwargs["stopping_criteria"][0].deadline_monotonic == pytest.approx(deadline)
    backend.close()


def test_single_executor_and_busy_infer_lock_prevents_zombie_threads(tmp_path: Path):
    import threading

    started = threading.Event()
    release = threading.Event()
    seen_threads: list[int] = []

    def blocking_llm(_prompt: str) -> str:
        seen_threads.append(threading.get_ident())
        started.set()
        release.wait(timeout=2.0)
        return json.dumps(
            {
                "lang": "en",
                "events": [
                    {"id": "e1", "vis": "person walking", "ocr": [], "asr": [], "objs": [], "pol": "pos"}
                ],
            }
        )

    backend = LocalSmallLLMBackend(generate_fn=blocking_llm, deadline_ms=500)
    try:
        executor_ref = backend._executor
        results: list[str | None] = []

        def first_call():
            results.append(backend.generate("query 1", deadline_ms=500))

        t1 = threading.Thread(target=first_call)
        t1.start()
        assert started.wait(timeout=1.0)

        # While first call holds _infer_lock, second call must fail fast with TimeoutError
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError, match="busy"):
            backend.generate("query 2", deadline_ms=500)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 100.0

        # AdaptiveQueryDecomposer also falls back cleanly when backend is busy
        decomposer = AdaptiveQueryDecomposer(
            llm_backend=backend,
            cache_path=tmp_path / "cache.jsonl",
            enable_disk_cache=False,
        )
        plan = decomposer.decompose("A woman in a red coat walking past a bakery shop")
        assert plan.routing_mode == "fallback"

        release.set()
        t1.join(timeout=2.0)
        assert len(results) == 1 and results[0] is not None

        # After release, subsequent call reuses the exact same executor and worker thread
        out2 = backend.generate("query 3", deadline_ms=500)
        assert out2 is not None
        assert backend._executor is executor_ref
        assert len(seen_threads) == 2
        assert seen_threads[0] == seen_threads[1]
    finally:
        release.set()
        backend.close()


def test_cpu_transformers_preserves_fp32_logits(tmp_path, monkeypatch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # A small logit gap and an outlier make accidental requantization visible.
    model = torch.nn.Sequential(torch.nn.Linear(2, 4, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[0.01, 0], [0.02, 0], [0, 100], [0, -100]]))
    inputs = torch.tensor([[1.0, 0.0]])
    reference = model(inputs).detach().clone()

    def load_model(*args, **kwargs):
        assert kwargs.get("dtype", kwargs.get("torch_dtype")) == torch.float32
        return model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    backend = LocalSmallLLMBackend(model_path=tmp_path, backend="transformers", enabled=True)
    assert backend.preload()
    output = backend._hf_model(inputs)
    assert output.shape == (1, 4)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    assert output.argmax().item() == 1
    assert backend._loaded_quant == "fp32"


@pytest.mark.parametrize("raw", [
    "1. A dog runs across a yard.\n2. The dog jumps over a fence.",
    '{"events":["A dog runs across a yard","The dog jumps over a fence"]}',
])
def test_unrelated_prompt_example_never_reaches_search_or_disk_cache(tmp_path, raw):
    query = "A man opens the door. He picks up a red bag and walks outside."
    cache = tmp_path / "plans.jsonl"
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _: raw),
        prompt_version="event-chunk-v1", enable_disk_cache=True, cache_path=cache,
    )
    plan = decomposer.decompose(query, mode="force_llm")
    assert plan.routing_mode == "fallback"
    assert plan.original_query == query
    assert "red bag" in " ".join(plan.visual_clauses)
    assert "dog" not in " ".join(plan.visual_clauses)
    assert not cache.exists()


# ---------------------------------------------------------------------------
# 6. Frozen Query Plan Cache, Revision/SHA Verification, Rules-Only & Stats
# ---------------------------------------------------------------------------


def _build_sample_cache_record(
    query: str,
    revision: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    include_sha: bool = True,
) -> dict:
    import hashlib

    compact_wire = {
        "lang": "en",
        "events": [
            {
                "id": "e1",
                "vis": "a chef slicing onions on a wooden cutting board",
                "ocr": [],
                "asr": [],
                "objs": [],
                "pol": "pos",
            }
        ],
        "spatial": [],
        "temporal": [],
    }
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(compact_wire)),
        model_revision=revision,
        enable_disk_cache=False,
    )
    plan = decomposer.decompose(query)
    key = decomposer._make_cache_key(query)
    rec: dict = {"key": key, "plan": plan.to_dict()}
    if include_sha:
        rec["query_text_sha256"] = hashlib.sha256(query.encode("utf-8")).hexdigest()
    return rec


def test_frozen_cache_hit_and_stats_tracking(tmp_path: Path):
    rev = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    query = "A chef slicing onions on a wooden cutting board"
    cache_file = tmp_path / "query_plan_cache.jsonl"
    rec = _build_sample_cache_record(query, revision=rev, include_sha=True)
    cache_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    decomposer = AdaptiveQueryDecomposer(
        query_plan_cache=cache_file,
        query_plan_revision=rev,
        target_datasets={"msrvtt"},
    )
    assert decomposer.llm_backend.enabled is False

    # 1. Frozen cache hit on target dataset
    p_hit = decomposer.decompose(query, dataset="msrvtt")
    assert p_hit.cache_hit is True
    assert p_hit.routing_mode == "llm_compact"
    assert p_hit.query_graph.parser.model_revision == rev

    # 2. Short query goes to rule-tier (not cache miss)
    p_short = decomposer.decompose("a dog running")
    assert p_short.routing_mode == "fast_rule"
    assert p_short.cache_hit is False

    # 3. Medium/long cache miss falls back to rules
    p_miss = decomposer.decompose("A woman in a blue jacket walking across a busy street")
    assert p_miss.routing_mode == "fallback"
    assert p_miss.cache_hit is False

    # 4. Non-target dataset query falls back to rules even if query text matches cache
    p_nontarget = decomposer.decompose(query, dataset="qvhighlights")
    assert p_nontarget.routing_mode == "fallback"
    assert p_nontarget.cache_hit is False

    stats = decomposer.get_stats()
    assert stats["total_queries"] == 4
    assert stats["cache_hits"] == 1
    assert stats["rule_tier_count"] == 1
    assert stats["cache_misses"] == 1
    assert stats["fallback_count"] == 2
    assert stats["non_target_dataset_count"] == 1
    assert stats["llm_live_calls"] == 0


def test_frozen_cache_rejects_invalid_revision_corrupted_json_and_sha_mismatch(tmp_path: Path):
    rev = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    query = "A chef slicing onions on a wooden cutting board"
    rec = _build_sample_cache_record(query, revision=rev, include_sha=True)

    # 1. Revision mismatch
    cache_file = tmp_path / "rev.jsonl"
    cache_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid frozen LLM plan"):
        AdaptiveQueryDecomposer(query_plan_cache=cache_file, query_plan_revision="wrong-rev")

    # 2. Corrupted JSON line
    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid frozen LLM plan"):
        AdaptiveQueryDecomposer(query_plan_cache=bad_json, query_plan_revision=rev)

    # 3. query_text_sha256 mismatch
    bad_sha_rec = dict(rec)
    bad_sha_rec["query_text_sha256"] = "0" * 64
    bad_sha = tmp_path / "bad_sha.jsonl"
    bad_sha.write_text(json.dumps(bad_sha_rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="query_text_sha256 mismatch"):
        AdaptiveQueryDecomposer(query_plan_cache=bad_sha, query_plan_revision=rev)

    # 4. Invalid query_graph schema
    bad_qg_rec = json.loads(json.dumps(rec))
    bad_qg_rec["plan"]["query_graph"]["root_id"] = ""
    bad_qg = tmp_path / "bad_qg.jsonl"
    bad_qg.write_text(json.dumps(bad_qg_rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid frozen LLM plan"):
        AdaptiveQueryDecomposer(query_plan_cache=bad_qg, query_plan_revision=rev)


def test_rules_only_override_skips_llm_and_disk_cache(tmp_path: Path):
    query = "A chef slicing onions on a wooden cutting board"
    cache_file = tmp_path / "disk_cache.jsonl"
    rec = _build_sample_cache_record(query, include_sha=False)
    cache_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    llm_called = False

    def fail_if_called(_prompt: str) -> str:
        nonlocal llm_called
        llm_called = True
        return "{}"

    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=fail_if_called),
        cache_path=cache_file,
        enable_disk_cache=True,
        rules_only=True,
    )
    assert decomposer.llm_backend.enabled is False

    p_med = decomposer.decompose(query)
    assert llm_called is False
    assert p_med.cache_hit is False
    assert p_med.routing_mode == "fallback"

    p_short = decomposer.decompose("a dog running")
    assert p_short.routing_mode == "fast_rule"

    stats = decomposer.get_stats()
    assert stats["rules_only_count"] == 2
    assert stats["fallback_count"] == 1
    assert stats["rule_tier_count"] == 1
    assert stats["cache_hits"] == 0

    with pytest.raises(ValueError, match="mutually exclusive"):
        AdaptiveQueryDecomposer(
            query_plan_cache=cache_file,
            query_plan_revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            rules_only=True,
        )


def test_unified_pipeline_query_plan_cache_and_rules_only_wiring(tmp_path: Path):
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    rev = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    query = "A chef slicing onions on a wooden cutting board"
    cache_file = tmp_path / "query_plan_cache.jsonl"
    rec = _build_sample_cache_record(query, revision=rev, include_sha=True)
    cache_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    p_frozen = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        query_plan_cache=cache_file,
        query_plan_revision=rev,
    )
    plan = p_frozen.query_decomposer.decompose(query)
    assert plan.cache_hit is True
    assert plan.routing_mode == "llm_compact"

    p_rules = UnifiedMultimodalSearchPipeline(lazy_load=True, rules_only=True)
    plan_r = p_rules.query_decomposer.decompose(query)
    assert plan_r.cache_hit is False
    assert plan_r.routing_mode == "fallback"

    with pytest.raises(ValueError, match="must be provided together"):
        UnifiedMultimodalSearchPipeline(lazy_load=True, query_plan_cache=cache_file)

    with pytest.raises(ValueError, match="mutually exclusive"):
        UnifiedMultimodalSearchPipeline(
            lazy_load=True,
            query_plan_cache=cache_file,
            query_plan_revision=rev,
            rules_only=True,
        )


# ---------------------------------------------------------------------------
# 6. Extractive-v2 Prompt & Generic Placeholder Guardrail
# ---------------------------------------------------------------------------


def test_extractive_v2_prompt_has_no_generic_placeholders():
    lowered = EXTRACTIVE_V2_SYSTEM_PROMPT.lower()
    for bad_placeholder in (
        "visual action clause",
        "visual clause",
        "action clause",
        "scene description",
        "event 1",
    ):
        assert bad_placeholder not in lowered
    assert get_system_prompt_for_version("extractive-v2") == EXTRACTIVE_V2_SYSTEM_PROMPT
    assert get_system_prompt_for_version("compact-v1") != EXTRACTIVE_V2_SYSTEM_PROMPT


def test_is_generic_placeholder_clause():
    assert is_generic_placeholder_clause("visual action clause") is True
    assert is_generic_placeholder_clause("Visual Clause") is True
    assert is_generic_placeholder_clause("action clause") is True
    assert is_generic_placeholder_clause("scene description") is True
    assert is_generic_placeholder_clause("event 1") is True
    assert is_generic_placeholder_clause("") is True
    assert is_generic_placeholder_clause("<exact visual words from query>") is True
    assert is_generic_placeholder_clause("a chef slicing onions on a wooden cutting board") is False
    assert is_generic_placeholder_clause("người phụ nữ mặc áo đỏ") is False


def test_validator_extractive_v2_rejects_placeholders_and_ungrounded_clauses():
    validator = SemanticDecomposerValidator()
    query = "A chef slicing onions on a wooden cutting board in the kitchen"

    for bad_vis in ("visual action clause", "action clause", "scene description", "event 1", "astronaut walking on mars"):
        bad_wire = {
            "lang": "en",
            "events": [
                {
                    "id": "e1",
                    "vis": bad_vis,
                    "ocr": [],
                    "asr": [],
                    "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": ""}],
                    "pol": "pos",
                }
            ],
            "spatial": [],
            "temporal": [],
        }
        with pytest.raises(ValueError):
            validator.validate_and_expand(
                bad_wire,
                original_query=query,
                prompt_version="extractive-v2",
            )

    good_wire = {
        "lang": "en",
        "events": [
            {
                "id": "e1",
                "vis": "chef slicing onions on a wooden cutting board",
                "ocr": [],
                "asr": [],
                "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": ""}],
                "pol": "pos",
            }
        ],
        "spatial": [],
        "temporal": [],
    }
    graph, plan = validator.validate_and_expand(
        good_wire,
        original_query=query,
        prompt_version="extractive-v2",
    )
    assert plan.visual_clauses == ("chef slicing onions on a wooden cutting board",)
    assert graph.parser.prompt_version == "extractive-v2"


def test_adaptive_decomposer_extractive_v2_falls_back_on_placeholder(tmp_path: Path):
    query = "A chef slicing onions on a wooden cutting board in the kitchen"
    bad_wire = {
        "lang": "en",
        "events": [
            {
                "id": "e1",
                "vis": "visual action clause",
                "ocr": [],
                "asr": [],
                "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": ""}],
                "pol": "pos",
            }
        ],
        "spatial": [],
        "temporal": [],
    }
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(bad_wire)),
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
        prompt_version="extractive-v2",
    )
    plan = decomposer.decompose(query)
    assert plan.routing_mode == "fallback"
    assert plan.query_graph.parser.status == "fallback"
    assert plan.query_graph.parser.prompt_version == "extractive-v2"
    assert decomposer.get_stats()["fallback_count"] == 1
    assert "visual action clause" not in plan.visual_clauses

    good_wire = {
        "lang": "en",
        "events": [
            {
                "id": "e1",
                "vis": "chef slicing onions on a wooden cutting board",
                "ocr": [],
                "asr": [],
                "objs": [{"id": "p1", "cls": "person", "cnt": 1, "color": ""}],
                "pol": "pos",
            }
        ],
        "spatial": [],
        "temporal": [],
    }
    good_decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(good_wire)),
        cache_path=tmp_path / "cache_good.jsonl",
        enable_disk_cache=False,
        prompt_version="extractive-v2",
    )
    good_plan = good_decomposer.decompose(query)
    assert good_plan.routing_mode == "llm_compact"
    assert good_plan.query_graph.parser.status == "validated"
    assert good_plan.visual_clauses == ("chef slicing onions on a wooden cutting board",)


# ---------------------------------------------------------------------------
# 8. Bug 1, Bug 2, Bug 4 Acceptance Tests
# ---------------------------------------------------------------------------


def test_local_llm_backend_auto_enables_on_cuda_and_respects_overrides(monkeypatch, tmp_path: Path):
    models_dir = tmp_path / "models" / "llm"
    (models_dir / "qwen2.5-1.5b-instruct").mkdir(parents=True)
    monkeypatch.delenv("VIDENTRA_LLM_ENABLED", raising=False)
    monkeypatch.setattr(LocalSmallLLMBackend, "DEFAULT_MODELS_DIR", models_dir)

    # CPU-only default -> disabled even when local weights exist
    monkeypatch.setattr(LocalSmallLLMBackend, "_has_cuda", staticmethod(lambda: False))
    assert LocalSmallLLMBackend().enabled is False

    # CUDA + local weights -> auto-enabled when unset or "auto"
    monkeypatch.setattr(LocalSmallLLMBackend, "_has_cuda", staticmethod(lambda: True))
    assert LocalSmallLLMBackend().enabled is True
    monkeypatch.setenv("VIDENTRA_LLM_ENABLED", "auto")
    assert LocalSmallLLMBackend().enabled is True

    # Explicit "0" disables even on CUDA with weights
    monkeypatch.setenv("VIDENTRA_LLM_ENABLED", "0")
    assert LocalSmallLLMBackend().enabled is False

    # CUDA without discovered weights -> disabled unless explicit "1"
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir(parents=True)
    monkeypatch.setattr(LocalSmallLLMBackend, "DEFAULT_MODELS_DIR", empty_models)
    monkeypatch.delenv("VIDENTRA_LLM_ENABLED", raising=False)
    assert LocalSmallLLMBackend().enabled is False
    monkeypatch.setenv("VIDENTRA_LLM_ENABLED", "1")
    assert LocalSmallLLMBackend().enabled is True


@pytest.mark.parametrize("prompt_ver", ["compact-v1", "extractive-v2", "lora-sft-v1"])
def test_frozen_cache_prompt_version_hit_miss_and_mismatch_rejection(tmp_path: Path, prompt_ver: str):
    import hashlib
    import unicodedata

    rev = "rev-test-123"
    query = "a dog is swimming in a pool in the backyard"
    wire = {
        "lang": "en",
        "events": [{"id": "e1", "vis": "a dog is swimming in a pool", "ocr": [], "asr": [], "objs": [], "pol": "pos"}],
        "spatial": [],
        "temporal": [],
    }
    _, plan = SemanticDecomposerValidator().validate_and_expand(
        wire,
        original_query=query,
        query_length_tier="medium",
        routing_mode="llm_compact",
        model_revision=rev,
        prompt_version=prompt_ver,
    )
    nfc = unicodedata.normalize("NFC", query.strip())
    key = hashlib.sha256(f"{nfc}|{rev}|{prompt_ver}".encode("utf-8")).hexdigest()
    cache_file = tmp_path / f"cache_{prompt_ver}.jsonl"
    cache_file.write_text(
        json.dumps(
            {
                "key": key,
                "model_revision": rev,
                "prompt_version": prompt_ver,
                "query_text_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "plan": plan.to_dict(),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    decomposer = AdaptiveQueryDecomposer.from_frozen_llm_cache(
        cache_file,
        model_revision=rev,
        query_plan_prompt_version=prompt_ver,
    )
    hit_plan = decomposer.decompose(query)
    assert hit_plan.cache_hit is True
    assert hit_plan.routing_mode == "llm_compact"
    assert hit_plan.query_graph.parser.prompt_version == prompt_ver

    miss_plan = decomposer.decompose("a cat is sleeping on a sofa in the room")
    assert miss_plan.cache_hit is False
    assert miss_plan.routing_mode == "fallback"
    assert decomposer.get_stats()["llm_live_calls"] == 0

    wrong_pv = "extractive-v2" if prompt_ver != "extractive-v2" else "compact-v1"
    with pytest.raises(ValueError, match="prompt_version|Invalid frozen LLM plan"):
        AdaptiveQueryDecomposer.from_frozen_llm_cache(
            cache_file,
            model_revision=rev,
            query_plan_prompt_version=wrong_pv,
        )

    with pytest.raises(ValueError, match="model_revision|Invalid frozen LLM plan"):
        AdaptiveQueryDecomposer.from_frozen_llm_cache(
            cache_file,
            model_revision="wrong-rev",
            query_plan_prompt_version=prompt_ver,
        )


@pytest.mark.parametrize("prompt_ver", ["extractive-v2", "lora-sft-v1"])
def test_validator_extractive_rejects_single_word_overlap_hallucination_and_preserves_meaning(
    tmp_path: Path, prompt_ver: str
):
    validator = SemanticDecomposerValidator()

    def make_wire(vis_list, temporal=None):
        return {
            "lang": "en",
            "events": [
                {"id": f"e{i}", "vis": v, "ocr": [], "asr": [], "objs": [], "pol": "pos"}
                for i, v in enumerate(vis_list, start=1)
            ],
            "spatial": [],
            "temporal": temporal or [],
        }

    # 1. Single-word overlap hallucination: "dog" overlaps, "flies an airplane" is fabricated
    q1 = "a dog is swimming in a pool"
    with pytest.raises(ValueError):
        validator.validate_and_expand(make_wire(["a dog flies an airplane"]), original_query=q1, prompt_version=prompt_ver)
    _, ok_plan = validator.validate_and_expand(
        make_wire(["a dog is swimming in a pool"]), original_query=q1, prompt_version=prompt_ver
    )
    assert ok_plan.visual_clauses == ("a dog is swimming in a pool",)

    # 2. Vietnamese with diacritics
    q_vi = "Người phụ nữ mặc áo đỏ đứng bên trái ô tô"
    _, ok_vi = validator.validate_and_expand(
        make_wire(["người phụ nữ mặc áo đỏ"]), original_query=q_vi, prompt_version=prompt_ver
    )
    assert ok_vi.visual_clauses == ("người phụ nữ mặc áo đỏ",)
    with pytest.raises(ValueError):
        validator.validate_and_expand(
            make_wire(["nguoi phu nu mac ao do"]), original_query=q_vi, prompt_version=prompt_ver
        )

    # 3. OCR/ASR with quotes
    q_ocr = 'A man holding a sign that says "OPEN NOW" walks into a store'
    _, ok_ocr = validator.validate_and_expand(
        make_wire(['holding a sign that says "OPEN NOW"']), original_query=q_ocr, prompt_version=prompt_ver
    )
    assert ok_ocr.visual_clauses == ('holding a sign that says "OPEN NOW"',)

    # 4. Cardinality ("two dogs") + Negation ("not swimming")
    q_neg = "two dogs are not swimming in a pool"
    _, ok_neg = validator.validate_and_expand(
        make_wire(["two dogs are not swimming"]), original_query=q_neg, prompt_version=prompt_ver
    )
    assert ok_neg.visual_clauses == ("two dogs are not swimming",)
    for bad_neg in ("two dogs are swimming", "dogs are not swimming", "swimming in a pool"):
        with pytest.raises(ValueError):
            validator.validate_and_expand(make_wire([bad_neg]), original_query=q_neg, prompt_version=prompt_ver)

    # 5. Two ordered actions
    q_ord = "A man opens the door and then sits on a chair"
    _, ok_ord = validator.validate_and_expand(
        make_wire(["a man opens the door", "sits on a chair"], temporal=[{"first": "e1", "op": "before", "second": "e2"}]),
        original_query=q_ord,
        prompt_version=prompt_ver,
    )
    assert ok_ord.visual_clauses == ("a man opens the door", "sits on a chair")
    with pytest.raises(ValueError):
        validator.validate_and_expand(
            make_wire(["sits on a chair", "a man opens the door"]),
            original_query=q_ord,
            prompt_version=prompt_ver,
        )

    # 6. Decomposer fallback on rejected plan
    decomposer = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(make_wire(["a dog flies an airplane"]))),
        cache_path=tmp_path / f"fb_{prompt_ver}.jsonl",
        enable_disk_cache=False,
        query_plan_prompt_version=prompt_ver,
    )
    fb_plan = decomposer.decompose(q1)
    assert fb_plan.routing_mode == "fallback"
    assert fb_plan.query_graph.parser.status == "fallback"
    assert decomposer.get_stats()["fallback_count"] == 1


@pytest.mark.parametrize("prompt_ver", ["extractive-v2", "lora-sft-v1"])
def test_validator_extractive_clause_and_np_scoped_negation_cardinality(prompt_ver: str):
    validator = SemanticDecomposerValidator()

    def make_wire(vis_list, temporal=None, ocr=None, asr=None):
        return {
            "lang": "en",
            "events": [
                {
                    "id": f"e{i}",
                    "vis": v,
                    "ocr": ocr if (ocr and i == 1) else [],
                    "asr": asr if (asr and i == 1) else [],
                    "objs": [],
                    "pol": "pos",
                }
                for i, v in enumerate(vis_list, start=1)
            ],
            "spatial": [],
            "temporal": temporal or [],
        }

    # Case 1: Negation across auxiliary + adverb ("is not really swimming")
    q_neg_adv = "the dog is not really swimming in the pool"
    with pytest.raises(ValueError, match="negation"):
        validator.validate_and_expand(
            make_wire(["swimming in the pool"]), original_query=q_neg_adv, prompt_version=prompt_ver
        )
    _, ok_neg_adv = validator.validate_and_expand(
        make_wire(["the dog is not really swimming in the pool"]),
        original_query=q_neg_adv,
        prompt_version=prompt_ver,
    )
    assert ok_neg_adv.visual_clauses == ("the dog is not really swimming in the pool",)

    # Case 2: Cardinality across intervening adjective ("two brown dogs" and "2 brown dogs")
    for q_card, kept in (
        ("two brown dogs are swimming in the pool", "two brown dogs are swimming in the pool"),
        ("2 brown dogs are swimming in the pool", "2 brown dogs are swimming in the pool"),
    ):
        with pytest.raises(ValueError, match="cardinality"):
            validator.validate_and_expand(
                make_wire(["dogs are swimming in the pool"]), original_query=q_card, prompt_version=prompt_ver
            )
        _, ok_card = validator.validate_and_expand(
            make_wire([kept]), original_query=q_card, prompt_version=prompt_ver
        )
        assert ok_card.visual_clauses == (kept,)

    # Case 3: Vietnamese cardinality across classifier ("hai con chó nâu")
    q_vi_card = "hai con chó nâu đang bơi trong hồ"
    with pytest.raises(ValueError, match="cardinality"):
        validator.validate_and_expand(
            make_wire(["chó nâu đang bơi trong hồ"]), original_query=q_vi_card, prompt_version=prompt_ver
        )
    _, ok_vi_card = validator.validate_and_expand(
        make_wire(["hai con chó nâu đang bơi trong hồ"]), original_query=q_vi_card, prompt_version=prompt_ver
    )
    assert ok_vi_card.visual_clauses == ("hai con chó nâu đang bơi trong hồ",)

    # Case 4: Vietnamese negation across adverb ("không hề bơi")
    q_vi_neg = "con chó thật ra không hề bơi trong hồ"
    with pytest.raises(ValueError, match="negation"):
        validator.validate_and_expand(
            make_wire(["bơi trong hồ"]), original_query=q_vi_neg, prompt_version=prompt_ver
        )
    _, ok_vi_neg = validator.validate_and_expand(
        make_wire(["không hề bơi trong hồ"]), original_query=q_vi_neg, prompt_version=prompt_ver
    )
    assert ok_vi_neg.visual_clauses == ("không hề bơi trong hồ",)

    # Case 5: Clause boundary (", but") prevents negation leakage across clauses
    q_clauses = "a man is not swimming, but a woman is running"
    _, ok_second_only = validator.validate_and_expand(
        make_wire(["a woman is running"]), original_query=q_clauses, prompt_version=prompt_ver
    )
    assert ok_second_only.visual_clauses == ("a woman is running",)
    with pytest.raises(ValueError):
        validator.validate_and_expand(
            make_wire(["swimming", "a woman is running"]), original_query=q_clauses, prompt_version=prompt_ver
        )
    _, ok_both = validator.validate_and_expand(
        make_wire(["a man is not swimming", "a woman is running"]),
        original_query=q_clauses,
        prompt_version=prompt_ver,
    )
    assert ok_both.visual_clauses == ("a man is not swimming", "a woman is running")

    # Case 6: Multiple object cardinalities in one clause + OCR/ASR quoted digit/negation isolation
    q_multi_card = "one person points at two brown dogs"
    _, ok_multi = validator.validate_and_expand(
        make_wire(["one person points at two brown dogs"]),
        original_query=q_multi_card,
        prompt_version=prompt_ver,
    )
    assert ok_multi.visual_clauses == ("one person points at two brown dogs",)
    _, ok_obj_np = validator.validate_and_expand(
        make_wire(["two brown dogs"]), original_query=q_multi_card, prompt_version=prompt_ver
    )
    assert ok_obj_np.visual_clauses == ("two brown dogs",)
    with pytest.raises(ValueError, match="cardinality"):
        validator.validate_and_expand(
            make_wire(["brown dogs"]), original_query=q_multi_card, prompt_version=prompt_ver
        )

    q_ocr_quote = 'A man holding a sign that says "NO SWIMMING 2" walks into a store'
    _, ok_ocr_quote = validator.validate_and_expand(
        make_wire(["walks into a store"], ocr=["NO SWIMMING 2"]),
        original_query=q_ocr_quote,
        prompt_version=prompt_ver,
    )
    assert ok_ocr_quote.visual_clauses == ("walks into a store",)

    q_asr_quote = "A woman reading a book titled 'not 3 cats' sits on a bench"
    _, ok_asr_quote = validator.validate_and_expand(
        make_wire(["sits on a bench"], asr=["not 3 cats"]),
        original_query=q_asr_quote,
        prompt_version=prompt_ver,
    )
    assert ok_asr_quote.visual_clauses == ("sits on a bench",)


def test_is_redundant_visual_clause_preserves_word_order_multiplicity_and_quotes():
    from videntra.query.llm import is_redundant_visual_clause

    assert (
        is_redundant_visual_clause(
            "comedy show with baseball player in sony channel",
            "a comedy show with a baseball player in a sony channel",
        )
        is True
    )
    assert (
        is_redundant_visual_clause(
            "man kisses woman after woman hits man",
            "woman hits man after man kisses woman",
        )
        is False
    )
    assert (
        is_redundant_visual_clause(
            "a dog chases",
            "a dog chases a dog",
        )
        is False
    )
    assert (
        is_redundant_visual_clause(
            'person holds sign saying "end"',
            'person holds sign saying "the end"',
        )
        is False
    )


def test_resolve_coco_class_and_normalize_object_requirements():
    from videntra.query.rules import normalize_object_requirements, resolve_coco_class

    assert resolve_coco_class("flat screen") == "tv"
    assert resolve_coco_class("tv screen") == "tv"
    assert resolve_coco_class("television screen") == "tv"
    assert resolve_coco_class("phone screen") is None
    assert resolve_coco_class("laptop screen") is None

    normalized = normalize_object_requirements([
        {"cls": "flat screen", "cnt": 1},
        {"cls": "touch screen", "cnt": 1},
        {"cls": "sofa", "cnt": 2, "color": "blue"},
        {"cls": "water", "cnt": 1},
    ])
    assert [(r["class_name"], r["cardinality"]) for r in normalized] == [
        ("tv", 1),
        ("couch", 2),
    ]


def test_local_small_llm_backend_quant_nf4_and_preload_contract():
    from videntra.query.llm import AdaptiveQueryDecomposer, LocalSmallLLMBackend

    backend = LocalSmallLLMBackend(enabled=True, quant="nf4_4bit", generate_fn=lambda _p: "{}")
    assert backend.quant == "nf4_4bit"
    assert backend.is_loaded is False
    assert backend.preload() is True
    assert backend.is_loaded is True

    decomp = AdaptiveQueryDecomposer(llm_backend=backend, enable_disk_cache=False)
    assert decomp.is_llm_loaded is True
    assert decomp.preload() is True

    disabled_backend = LocalSmallLLMBackend(enabled=False, quant="nf4_4bit")
    assert disabled_backend.preload() is False
    assert disabled_backend.is_loaded is False


def test_fast_sentence_bypass_and_llama_cpp_gpu_grammar(tmp_path, monkeypatch):
    import sys
    import types
    from videntra.query.llm import AdaptiveQueryDecomposer, LocalSmallLLMBackend

    llm_calls: list[str] = []

    def fake_gen(prompt: str) -> str:
        llm_calls.append(prompt)
        return '{"lang":"en","events":[{"id":"e1","vis":"woman walks in"},{"id":"e2","vis":"sits down"}],"spatial":[],"temporal":[{"first":"e1","op":"before","second":"e2"}]}'

    backend = LocalSmallLLMBackend(enabled=True, generate_fn=fake_gen)
    decomp = AdaptiveQueryDecomposer(
        llm_backend=backend,
        enable_disk_cache=False,
        fast_sentence_bypass=True,
    )

    plan_fast = decomp.decompose("A chef chops vegetables. Then he fries them in a pan.")
    assert plan_fast.routing_mode == "fast_sentence_split"
    assert plan_fast.query_graph.parser.status == "validated"
    assert len(plan_fast.visual_clauses) == 2
    assert len(llm_calls) == 0

    decomp.decompose("a woman walks in picks up a guitar then sits down")
    assert len(llm_calls) == 1

    decomp.decompose("Một người đàn ông bước vào phòng. Sau đó anh ta ngồi xuống.")
    assert len(llm_calls) == 2

    decomp.decompose('A man holds a sign saying "EXIT". Then he leaves.')
    assert len(llm_calls) == 3

    gguf = tmp_path / "tiny.gguf"
    gguf.write_bytes(b"GGUF")
    init_calls: list[dict] = []
    chat_calls: list[dict] = []

    class FakeLlama:
        def __init__(self, **kwargs):
            init_calls.append(kwargs)

        def create_chat_completion(self, **kwargs):
            chat_calls.append(kwargs)
            return {"choices": [{"message": {"content": '{"events":["step 1"]}'}}]}

    fake_mod = types.ModuleType("llama_cpp")
    fake_mod.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_mod)

    gguf_backend = LocalSmallLLMBackend(
        model_path=gguf,
        backend="llama_cpp",
        enabled=True,
        n_gpu_layers=-1,
    )
    out = gguf_backend.generate("hello")
    assert out == '{"events":["step 1"]}'
    assert init_calls and init_calls[0]["n_gpu_layers"] == -1
    assert chat_calls and chat_calls[0].get("response_format") == {"type": "json_object"}


def test_fallback_multievent_splits_en_runon_and_vi_queries():
    """When live LLM times out or returns None, fallback must still split multi-event EN/VI chains."""
    class _TimeoutLLM(LocalSmallLLMBackend):
        def __init__(self):
            super().__init__(enabled=True)

        def generate(self, prompt: str, deadline_ms=None, system_prompt=None):
            raise TimeoutError("simulated deadline exceeded")

    decomp = AdaptiveQueryDecomposer(
        llm_backend=_TimeoutLLM(),
        rules_only=False,
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
        fast_sentence_bypass=True,
    )

    en_runon = (
        "a boy eats a thin waffle then an older woman drinks water from a small glass "
        "next a young boy eats a parfait and finally a boy eats a spoonful of milkshake"
    )
    plan_en = decomp.decompose(en_runon, mode="accurate")
    assert plan_en.routing_mode == "fallback"
    assert plan_en.query_graph.parser.status == "fallback"
    assert len(plan_en.visual_clauses) >= 4
    assert plan_en.has_temporal_constraints is True

    vi_multi = (
        "nhiều người mặc đồ tập bước lên xuống trên bục tập, sau đó xoay người nhảy nhanh hơn, "
        "tiếp theo huấn luyện viên bước xuống đi quanh lớp rồi cuối cùng họ cất bục tập sát tường"
    )
    plan_vi = decomp.decompose(vi_multi, mode="accurate")
    assert plan_vi.routing_mode == "fallback"
    assert plan_vi.query_graph.parser.status == "fallback"
    assert len(plan_vi.visual_clauses) >= 4
    assert plan_vi.has_temporal_constraints is True

    single_short = "a dog running on green grass"
    plan_single = decomp.decompose(single_short, mode="accurate")
    assert len(plan_single.visual_clauses) == 1


@pytest.mark.parametrize("use_timeout", [True, False])
def test_conjunction_semantics_and_direction_preserved_en_vi(tmp_path: Path, use_timeout: bool):
    """EN/VI simultaneous, reverse-after, unknown, negation, and OCR must survive fallback & LLM parse."""
    from videntra.query.rules import decompose_query_event_chain

    class _TimeoutLLM(LocalSmallLLMBackend):
        def __init__(self):
            super().__init__(enabled=True)

        def generate(self, prompt: str, deadline_ms=None, system_prompt=None):
            raise TimeoutError("simulated timeout")

    if use_timeout:
        decomp = AdaptiveQueryDecomposer(
            llm_backend=_TimeoutLLM(),
            rules_only=False,
            cache_path=tmp_path / "cache.jsonl",
            enable_disk_cache=False,
            prompt_version="compact-v1",
        )
    else:
        decomp = AdaptiveQueryDecomposer(
            llm_backend=LocalSmallLLMBackend(enabled=False),
            rules_only=True,
            cache_path=tmp_path / "cache.jsonl",
            enable_disk_cache=False,
        )

    # 1. "A trong khi B, rồi C" & EN "A while B, then C": A simultaneous B, C before-after B
    for q in (
        "Người đàn ông cắt bánh mì trong khi người phụ nữ rót cà phê, rồi hai người ngồi xuống bàn",
        "A man slices bread while a woman pours coffee, then both sit down at the table",
    ):
        plan = decomp.decompose(q, mode="accurate")
        assert len(plan.visual_clauses) == 3
        t_preds = [p for p in plan.query_graph.predicates if p.kind == "temporal"]
        ops = [p.operator for p in t_preds]
        assert "simultaneous" in ops
        assert "before" in ops
        assert ops[0] == "simultaneous"

    # 2. "A sau khi B" vs "sau khi B, A" (EN & VI) -> both encode identical chronological direction: B before A
    for q_post, q_lead in (
        ("Anh ấy mở cửa sau khi tắt đèn trong phòng", "Sau khi tắt đèn trong phòng, anh ấy mở cửa"),
        ("He opens the door after turning off the room light", "After turning off the room light, he opens the door"),
    ):
        p_post = decomp.decompose(q_post, mode="accurate")
        p_lead = decomp.decompose(q_lead, mode="accurate")
        assert len(p_post.visual_clauses) == 2
        assert len(p_lead.visual_clauses) == 2
        assert "tắt đèn" in p_post.visual_clauses[0].lower() or "turning off" in p_post.visual_clauses[0].lower()
        assert "tắt đèn" in p_lead.visual_clauses[0].lower() or "turning off" in p_lead.visual_clauses[0].lower()
        assert all(p.operator == "before" for p in p_post.query_graph.predicates if p.kind == "temporal")
        assert all(p.operator == "before" for p in p_lead.query_graph.predicates if p.kind == "temporal")

    # Direct rule chain must match for both forms as well
    c_lead = decompose_query_event_chain("Sau khi tắt đèn trong phòng, anh ấy mở cửa")
    assert len(c_lead) == 2
    assert "tắt đèn" in c_lead[0].text.lower()
    assert c_lead[1].relation_to_prev == "before"

    # 3. Negation, OCR, and unknown relation preservation in fallback
    q_neg_ocr = 'Người đàn ông không đội mũ đứng cạnh biển "EXIT", một chiếc xe đi ngang qua'
    p_neg = decomp.decompose(q_neg_ocr, mode="accurate")
    assert p_neg.ocr_phrases == ("EXIT",)
    assert any(p.polarity == "negative" for p in p_neg.query_graph.predicates if p.kind == "action")
    t_ops = [p.operator for p in p_neg.query_graph.predicates if p.kind == "temporal"]
    if t_ops:
        assert "unknown" in t_ops


def test_validated_llm_compact_preserves_simultaneous_unknown_and_nonadjacent_edges(tmp_path: Path):
    """Validated Compact Wire parse must keep simultaneous/unknown operators and non-adjacent edges."""
    query = "A man cooks dinner while a dog sleeps on the rug and a clock hangs above before guests arrive"
    wire = {
        "lang": "en",
        "events": [
            {"id": "e1", "vis": "man cooks dinner", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
            {"id": "e2", "vis": "dog sleeps on rug", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
            {"id": "e3", "vis": "guests arrive", "ocr": [], "asr": [], "objs": [], "pol": "pos"},
        ],
        "spatial": [],
        "temporal": [
            {"first": "e1", "op": "simultaneous", "second": "e2", "span": "while"},
            {"first": "e1", "op": "before", "second": "e3", "span": "before"},
            {"first": "e2", "op": "unknown", "second": "e3"},
        ],
    }
    backend = LocalSmallLLMBackend(generate_fn=lambda _q: json.dumps(wire))
    decomp = AdaptiveQueryDecomposer(
        llm_backend=backend,
        cache_path=tmp_path / "cache.jsonl",
        enable_disk_cache=False,
    )
    plan = decomp.decompose(query, mode="accurate")
    t_preds = [p for p in plan.query_graph.predicates if p.kind == "temporal"]
    assert [p.operator for p in t_preds] == ["simultaneous", "before", "unknown"]
    assert t_preds[0].roles == {"event_a": "e1_vis", "event_b": "e2_vis"}
    assert t_preds[1].roles == {"event_a": "e1_vis", "event_b": "e3_vis"}
    assert t_preds[2].roles == {"event_a": "e2_vis", "event_b": "e3_vis"}


def test_fast_bypass_allows_prepositional_inside_but_blocks_strict_cues() -> None:
    q03 = (
        "A surfer waits on his board in the sea. "
        "Next he leaps over an approaching wave. "
        "Finally he rides inside the barrel of another wave."
    )
    bypassed = AdaptiveQueryDecomposer._can_fast_bypass_punctuated_sentences(q03)
    assert bypassed is not None
    assert len(bypassed) == 3

    assert (
        AdaptiveQueryDecomposer._can_fast_bypass_punctuated_sentences(
            'A man walks in. Next a sign saying "EXIT" appears.'
        )
        is None
    )
    assert (
        AdaptiveQueryDecomposer._can_fast_bypass_punctuated_sentences(
            "A cat sits on a rug. A dog stands left of the sofa."
        )
        is None
    )
    assert (
        AdaptiveQueryDecomposer._can_fast_bypass_punctuated_sentences(
            "A man enters the room. He does not speak."
        )
        is None
    )


def test_llm_response_coverage_guard_and_single_clause_oversplit(tmp_path: Path) -> None:
    q16 = (
        "The athlete crashes hard onto the ground after spinning around several times "
        "and throwing a heavy ball inside a green netted circle"
    )
    trunc_resp = json.dumps(
        [
            "The athlete spins around several times",
            "The athlete throws a heavy ball inside a green netted circle",
        ]
    )
    decomp_trunc = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: trunc_resp),
        cache_path=tmp_path / "cache_trunc.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    plan_q16 = decomp_trunc.decompose(q16, mode="accurate")
    assert plan_q16.routing_mode == "fallback"
    assert any("crashes" in c.lower() for c in plan_q16.visual_clauses)

    valid_inflected_resp = json.dumps(
        [
            "The athlete spins around several times",
            "The athlete throws a heavy ball inside a green netted circle",
            "The athlete crashes hard onto the ground",
        ]
    )
    decomp_ok = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: valid_inflected_resp),
        cache_path=tmp_path / "cache_ok.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    plan_ok = decomp_ok.decompose(q16, mode="accurate")
    assert plan_ok.routing_mode == "llm_compact"
    assert len(plan_ok.visual_clauses) == 3

    q01 = "mounted policeman slowly patrolling a city street on horseback"
    oversplit_resp = json.dumps(["mounted policeman", "slowly patrolling a city street on horseback"])
    decomp_q01 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: oversplit_resp),
        cache_path=tmp_path / "cache_q01.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    plan_q01 = decomp_q01.decompose(q01, mode="accurate")
    assert len(plan_q01.visual_clauses) == 1
    assert "mounted policeman" in plan_q01.visual_clauses[0].lower()


def test_rule_fallback_spatial_preposition_does_not_truncate_visual_clause(tmp_path: Path) -> None:
    """Issue #2: NQ13 rule/fallback path must never reduce query to bare spatial preposition 'under'."""
    q13 = "a KCCI 8 news broadcast shows people exercising on indoor spin bikes under blue and purple lights"
    decomp_rules = AdaptiveQueryDecomposer(rules_only=True, enable_disk_cache=False)
    plan_rules = decomp_rules.decompose(q13, mode="accurate")
    assert plan_rules.visual_clauses == (q13,)

    decomp_fb = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: "not json"),
        cache_path=tmp_path / "cache_q13.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    plan_fb = decomp_fb.decompose(q13, mode="accurate")
    assert plan_fb.visual_clauses == (q13,)


def test_single_clause_over_splitting_guard_handles_15_word_sentence(tmp_path: Path) -> None:
    """Issue #2: NQ03 15-word single-action sentence without conjunctions must collapse to K=1."""
    q03 = "the blue inflatable raft flips completely upside down in whitewater rapids showing its yellow bottom"
    oversplit_resp = json.dumps([
        "The blue inflatable raft flips completely upside down",
        "The blue inflatable raft shows its yellow bottom",
    ])
    decomp = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: oversplit_resp),
        cache_path=tmp_path / "cache_nq03.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    plan = decomp.decompose(q03, mode="accurate")
    assert len(plan.visual_clauses) == 1
    assert "raft" in plan.visual_clauses[0].lower()


def test_llm_rejects_degenerate_single_word_chunk(tmp_path: Path) -> None:
    """Issue #2: Degenerate 1-word LLM chunk ('under') must be rejected and fall back to full query."""
    q_long = "people exercising on indoor spin bikes under blue and purple lights"
    bad_resp = json.dumps({"events": ["under"]})
    decomp = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: bad_resp),
        cache_path=tmp_path / "cache_bad1w.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    plan = decomp.decompose(q_long, mode="accurate")
    assert plan.visual_clauses == (q_long,)


def test_llm_reconciles_uninverted_after_clause_and_simultaneous_while_relations(tmp_path: Path) -> None:
    """Issue #4: Reconcile surface-order 'B after A' to [A, B] and preserve 'while' as simultaneous."""
    # Case 1: NQ11 surface order returned by LLM -> must invert to [knit, cheer] with op='before'
    q11 = "students cheer while holding balls of yarn in a classroom after a blonde girl knits red yarn"
    uninverted_resp = json.dumps([
        "Students cheer while holding balls of yarn in a classroom",
        "A blonde girl knits red yarn",
    ])
    d1 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: uninverted_resp),
        cache_path=tmp_path / "c1.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    p1 = d1.decompose(q11, mode="accurate")
    assert len(p1.visual_clauses) == 2
    assert "knits" in p1.visual_clauses[0].lower()
    assert "cheer" in p1.visual_clauses[1].lower()
    t1 = [p for p in p1.query_graph.predicates if p.kind == "temporal"]
    assert len(t1) == 1 and t1[0].operator == "before"

    # Case 2: Already-inverted LLM response -> must NOT double-swap
    inverted_resp = json.dumps([
        "A blonde girl knits red yarn",
        "Students cheer while holding balls of yarn in a classroom",
    ])
    d2 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: inverted_resp),
        cache_path=tmp_path / "c2.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    p2 = d2.decompose(q11, mode="accurate")
    assert "knits" in p2.visual_clauses[0].lower()
    assert "cheer" in p2.visual_clauses[1].lower()

    # Case 3: Forward "after that" must NOT swap
    q_fwd = "a man cooks eggs in a frying pan and after that eats breakfast at the table"
    fwd_resp = json.dumps([
        "A man cooks eggs in a frying pan",
        "The man eats breakfast at the table",
    ])
    d3 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: fwd_resp),
        cache_path=tmp_path / "c3.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    p3 = d3.decompose(q_fwd, mode="accurate")
    assert "cooks" in p3.visual_clauses[0].lower()
    assert "eats" in p3.visual_clauses[1].lower()

    # Case 4: NQ12 simultaneous 'while' -> temporal edge must be 'simultaneous'
    q12 = "one remaining paddler tries to steer a blue raft through foaming rapids while water splashes heavily over the bow"
    while_resp = json.dumps([
        "One remaining paddler tries to steer a blue raft through foaming rapids",
        "Water splashes heavily over the bow",
    ])
    d4 = AdaptiveQueryDecomposer(
        llm_backend=LocalSmallLLMBackend(generate_fn=lambda _q, **_kw: while_resp),
        cache_path=tmp_path / "c4.jsonl",
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
    )
    p4 = d4.decompose(q12, mode="accurate")
    t4 = [p for p in p4.query_graph.predicates if p.kind == "temporal"]
    assert len(t4) == 1 and t4[0].operator == "simultaneous"

