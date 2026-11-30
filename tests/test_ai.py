from types import SimpleNamespace

import pytest
from conftest import FakeLLM

from sheetauto.ai import ai_mapping
from sheetauto.categorize import CATEGORIES, Categorizer, rule_category
from sheetauto.config import Settings, load_settings
from sheetauto.llm import ClaudeLLM, LLMError, OpenAICompatibleLLM, get_llm, parse_json


def test_rule_categories_cover_sample_terms():
    assert rule_category("2x4x10 lumber") == "Lumber & Framing"
    assert rule_category("ele junction") == "Electrical"
    assert rule_category("Calk") == "Paint & Finishing"
    assert rule_category("diesel for generator") == "Other"


def test_categorizer_uses_llm_and_falls_back_per_item():
    def answer(system, user, schema):
        assert schema["properties"]["items"]["items"]["properties"]["category"]["enum"] == CATEGORIES
        return {"items": [{"id": 0, "category": "Flooring"}, {"id": 1, "category": "Not a category"}]}

    cat = Categorizer(FakeLLM(answer))
    out = cat.categorize(["Kajaria tiles 600x600", "PVC pipe", "PVC pipe"])
    assert out["Kajaria tiles 600x600"] == ("Flooring", "llm")
    assert out["PVC pipe"] == ("Plumbing", "rules")  # invalid AI answer -> rules


def test_categorizer_survives_llm_errors():
    cat = Categorizer(FakeLLM(LLMError("boom")))
    assert cat.categorize(["Shingles"]) == {"Shingles": ("Roofing & Siding", "rules")}
    assert cat.errors == ["boom"]


def test_ai_mapping_validates_every_pick(sample_prices, sample_purchases):
    llm = FakeLLM({
        "price_book": {"key": "ID", "unit_price": "Item Size", "item": None, "category": None},
        "purchases": {"key": "ID", "quantity": "MATERIAL", "item": "MATERIAL", "date": None, "site": None, "billed_price": None},
    })
    m = ai_mapping(llm, sample_prices, sample_purchases)
    assert m.source == "ai:fake"
    assert m.prices["unit_price"] == "Item Size"  # numeric, so allowed (the AI's call)
    assert m.purchases["quantity"] == "PURCHASED AMOUNT"  # text column rejected, rules used
    assert any("ignored AI pick 'MATERIAL'" in n for n in m.notes)
    assert '"key_overlap_evidence"' in llm.prompts[0][1]


def test_ai_mapping_falls_back_to_rules_on_failure(sample_prices, sample_purchases):
    m = ai_mapping(FakeLLM(RuntimeError("down")), sample_prices, sample_purchases)
    assert m.source == "rules" and m.purchases["quantity"] == "PURCHASED AMOUNT"


class _FakeAnthropic:
    def __init__(self, text, stop="end_turn"):
        self.calls = []
        response = SimpleNamespace(
            stop_reason=stop,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=120, output_tokens=30),
        )
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: self.calls.append(kw) or response))


def test_claude_client_sends_structured_output_request():
    fake = _FakeAnthropic('{"items": []}')
    llm = ClaudeLLM("claude-opus-5-5", client=fake)
    assert llm.complete_json("sys", "user", {"type": "object"}) == {"items": []}
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert llm.usage.calls == 1 and llm.usage.input_tokens == 120


def test_claude_refusal_raises():
    with pytest.raises(LLMError, match="declined"):
        ClaudeLLM("m", client=_FakeAnthropic("", stop="refusal")).complete_json("s", "u", {})


def test_openai_compatible_client_parses_fenced_json():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='```json\n{"a": 1}\n```'))],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2))
    calls = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: calls.append(kw) or response)))
    llm = OpenAICompatibleLLM("http://x", "k", "m", client=client)
    assert llm.complete_json("sys", "u", {"type": "object"}) == {"a": 1}
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_parse_json_errors():
    assert parse_json('prose {"x": 2} more') == {"x": 2}
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_provider_selection(monkeypatch):
    for var in ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "SHEETAUTO_LLM_API_KEY", "SHEETAUTO_LLM_PROVIDER"]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("sheetauto.config._load_dotenv", lambda: None)
    assert load_settings().provider == "none"
    assert get_llm(Settings(provider="none")) is None
    monkeypatch.setenv("SHEETAUTO_LLM_API_KEY", "x")
    assert load_settings().provider == "openai"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert load_settings().provider == "anthropic"
    monkeypatch.setenv("SHEETAUTO_LLM_PROVIDER", "bogus")
    with pytest.raises(ValueError):
        load_settings()
