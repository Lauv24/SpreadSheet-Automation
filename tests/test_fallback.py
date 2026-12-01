"""Fallback chains across free providers (FreeLLMAPI, OmniRoute, Groq, Gemini). Offline."""

from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import openai
import pytest

try:  # openai >= 3 / anthropic >= 2 build their errors on httpx2; older versions on httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

from sheetauto.config import load_settings
from sheetauto.llm import (
    FallbackLLM,
    LLMError,
    OpenAICompatibleLLM,
    Usage,
    get_llm,
    is_provider_failure,
    preset_settings,
)

ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "SHEETAUTO_LLM_API_KEY", "SHEETAUTO_LLM_PROVIDER",
       "SHEETAUTO_LLM_FALLBACKS", "FREELLMAPI_KEY", "FREELLMAPI_URL", "OMNIROUTE_API_KEY", "OMNIROUTE_URL",
       "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "SHEETAUTO_OMNIROUTE_MODEL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))  # no FreeLLMAPI desktop config
    monkeypatch.setattr("sheetauto.config._load_dotenv", lambda: None)


def _response(code):
    request = httpx.Request("POST", "http://test/v1")
    return httpx.Response(code, request=request, json={"error": {"message": "nope"}})


class Fake:
    def __init__(self, name, outcome):
        self.name, self.outcome, self.usage, self.calls = name, outcome, Usage(), 0

    def complete_json(self, system, user, schema):
        self.calls += 1
        self.usage.calls += 1
        self.usage.input_tokens += 7
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_which_errors_fall_back():
    assert is_provider_failure(openai.RateLimitError("x", response=_response(429), body=None))
    assert is_provider_failure(anthropic.RateLimitError("x", response=_response(429), body=None))
    assert is_provider_failure(anthropic.InternalServerError("x", response=_response(529), body=None))  # overloaded
    assert is_provider_failure(openai.APIConnectionError(request=httpx.Request("POST", "http://x")))
    assert is_provider_failure(LLMError("broken JSON"))  # another model may answer properly
    assert not is_provider_failure(openai.BadRequestError("x", response=_response(400), body=None))
    assert not is_provider_failure(ValueError("x"))


def test_chain_falls_through_sticks_and_totals_usage():
    claude = Fake("claude:opus", anthropic.RateLimitError("x", response=_response(429), body=None))
    free = Fake("freellmapi:auto", {"mapping": {}})
    omni = Fake("omniroute:auto/best-chat", {"unused": True})
    chain = FallbackLLM([claude, free, omni])
    assert chain.complete_json("s", "u", {}) == {"mapping": {}}
    assert chain.name == "freellmapi:auto"
    chain.complete_json("s", "u", {})
    assert (claude.calls, free.calls, omni.calls) == (1, 2, 0)
    assert (chain.usage.calls, chain.usage.input_tokens) == (3, 21)
    assert chain.describe() == "claude:opus -> freellmapi:auto -> omniroute:auto/best-chat"


def test_request_errors_and_last_failure_are_raised():
    bad = openai.BadRequestError("x", response=_response(400), body=None)
    with pytest.raises(openai.BadRequestError):
        FallbackLLM([Fake("a", bad), Fake("b", {})]).complete_json("s", "u", {})
    with pytest.raises(LLMError):
        FallbackLLM([Fake("a", LLMError("x")), Fake("b", LLMError("y"))]).complete_json("s", "u", {})


def test_presets(monkeypatch, tmp_path):
    (tmp_path / "FreeLLMAPI").mkdir()
    (tmp_path / "FreeLLMAPI" / "config.json").write_text(json.dumps({"port": 31415}))
    monkeypatch.setenv("FREELLMAPI_KEY", "f")
    assert preset_settings("freellmapi") == ("http://127.0.0.1:31415/v1", "f", "auto")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    monkeypatch.setenv("SHEETAUTO_OMNIROUTE_MODEL", "auto/best-coding")
    assert preset_settings("omniroute") == ("http://127.0.0.1:20128/v1", "o", "auto/best-coding")
    with pytest.raises(ValueError, match="Unknown provider"):
        preset_settings("nope")


def test_get_llm_shapes(monkeypatch):
    assert get_llm(load_settings()) is None  # nothing configured: rules only, as before
    monkeypatch.setenv("SHEETAUTO_LLM_FALLBACKS", "freellmapi,omniroute")
    monkeypatch.setenv("FREELLMAPI_KEY", "f")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    chain = get_llm(load_settings())  # routers alone
    assert isinstance(chain, FallbackLLM)
    assert [m.name for m in chain.members] == ["freellmapi:auto", "omniroute:auto/best-chat"]
    assert [m.strict_json for m in chain.members] == [False, True]
    monkeypatch.setenv("SHEETAUTO_LLM_API_KEY", "gsk")  # Groq primary, then routers
    assert [m.name for m in get_llm(load_settings()).members][0] == "openai-compatible:openai/gpt-oss-20b"
    monkeypatch.setenv("SHEETAUTO_LLM_PROVIDER", "none")  # explicit off wins over everything
    assert get_llm(load_settings()) is None


def test_strict_json_off_drops_response_format():
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"a": 1}'))], usage=None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: calls.append(kw) or response)))
    llm = OpenAICompatibleLLM("http://x", "k", "auto", client=client, label="freellmapi", strict_json=False)
    assert llm.complete_json("s", "u", {}) == {"a": 1}
    assert "response_format" not in calls[0]
    assert llm.name == "freellmapi:auto"
