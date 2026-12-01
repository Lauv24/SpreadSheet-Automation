"""LLM clients that return JSON objects: Claude (default) or any OpenAI-compatible endpoint.

Both clients expose `complete_json(system, user, schema) -> dict` and count their usage, so
the rest of the code (and the tests, which use a fake) never touch a vendor SDK directly.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from sheetauto.config import Settings, load_settings


class LLMError(RuntimeError):
    """The model could not produce a usable answer."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    name: str
    usage: Usage

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...


class ClaudeLLM:
    """Claude via the official Anthropic SDK, with structured JSON output.

    Uses the server-side refusal fallback so a declined request is retried on another model
    inside the same call. Classification and column mapping are simple, so effort is low.
    """

    def __init__(self, model: str, client: Any = None, effort: str = "low"):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.effort = effort
        self.name = f"claude:{model}"
        self.usage = Usage()

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        self.usage.calls += 1
        self.usage.input_tokens += response.usage.input_tokens or 0
        self.usage.output_tokens += response.usage.output_tokens or 0
        if response.stop_reason == "refusal":
            raise LLMError("The model declined this request")
        if response.stop_reason == "max_tokens":
            raise LLMError("The model ran out of output tokens")
        text = next((b.text for b in response.content if b.type == "text"), "")
        return parse_json(text)


class OpenAICompatibleLLM:
    """Groq, OpenAI, OpenRouter, Ollama... anything that speaks the chat-completions API."""

    def __init__(self, base_url: str, api_key: str, model: str, client: Any = None, *,
                 label: str = "openai-compatible", max_retries: int = 5, strict_json: bool = True):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, max_retries=max_retries)
        self._client = client
        self.model = model
        self.name = f"{label}:{model}"
        self.usage = Usage()
        # strict_json=False: don't send response_format. Routers like FreeLLMAPI can't honor it on most
        # free models; the prompt already asks for JSON and parse_json tolerates loose output.
        self.strict_json = strict_json

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        prompt = f"{system}\n\nReply with one JSON object only, matching this JSON schema:\n{json.dumps(schema)}"
        extra: dict[str, Any] = {"response_format": {"type": "json_object"}} if self.strict_json else {}
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user}],
            temperature=0,
            **extra,
        )
        self.usage.calls += 1
        if response.usage is not None:
            self.usage.input_tokens += response.usage.prompt_tokens or 0
            self.usage.output_tokens += response.usage.completion_tokens or 0
        return parse_json(response.choices[0].message.content or "")


# --- free providers and fallback chains ---------------------------------------------------------

logger = logging.getLogger("sheetauto.llm")


@dataclass(frozen=True)
class Preset:
    """A free provider that speaks the OpenAI chat-completions API."""

    base_url: str
    key_envs: tuple[str, ...]
    model: str
    url_env: str | None = None
    model_env: str | None = None
    strict_json: bool = True


PRESETS: dict[str, Preset] = {
    # Local router pooling hundreds of free models (https://github.com/tashfeenahmed/freellmapi).
    # The desktop app's port is read from its config file; the server install uses :3001.
    "freellmapi": Preset("http://localhost:3001/v1", ("FREELLMAPI_KEY",), "auto",
                         "FREELLMAPI_URL", "SHEETAUTO_FREELLMAPI_MODEL", strict_json=False),
    # Local router over the providers you connect (https://github.com/cheaper-inference/OmniRoute).
    "omniroute": Preset("http://127.0.0.1:20128/v1", ("OMNIROUTE_API_KEY",), "auto/best-chat",
                        "OMNIROUTE_URL", "SHEETAUTO_OMNIROUTE_MODEL"),
    "groq": Preset("https://api.groq.com/openai/v1", ("GROQ_API_KEY",), "openai/gpt-oss-20b",
                   None, "SHEETAUTO_GROQ_MODEL"),
    "gemini": Preset("https://generativelanguage.googleapis.com/v1beta/openai/",
                     ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini-flash-latest", None, "SHEETAUTO_GEMINI_MODEL"),
}


def _freellmapi_desktop_port() -> int | None:
    """The FreeLLMAPI desktop app keeps its port in config.json (31415 by default)."""
    for path in (
        os.path.join(os.environ.get("APPDATA", ""), "FreeLLMAPI", "config.json"),
        os.path.expanduser("~/Library/Application Support/FreeLLMAPI/config.json"),
        os.path.expanduser("~/.config/FreeLLMAPI/config.json"),
    ):
        try:
            with open(path, encoding="utf-8") as fh:
                port = json.load(fh).get("port")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(port, int):
            return port
    return None


def preset_settings(name: str) -> tuple[str, str | None, str]:
    """(base_url, api_key or None, model) for a preset, read from the environment."""
    if name not in PRESETS:
        raise ValueError(f"Unknown provider {name!r} in SHEETAUTO_LLM_FALLBACKS. Choose from: {', '.join(PRESETS)}")
    p = PRESETS[name]
    url = (os.getenv(p.url_env) if p.url_env else None) or None
    if url is None and name == "freellmapi":
        port = _freellmapi_desktop_port()
        url = f"http://127.0.0.1:{port}/v1" if port else None
    key = next((os.getenv(k) for k in p.key_envs if os.getenv(k)), None)
    model = (os.getenv(p.model_env) if p.model_env else None) or p.model
    return url or p.base_url, key, model


_NON_FALLBACK_STATUS = {400, 422}  # the request itself is wrong; another provider won't help


def is_provider_failure(exc: BaseException) -> bool:
    """True when another provider might succeed: busy, rate-limited, unreachable, bad key, retired
    model, or an answer this one couldn't make usable (refusal, broken JSON)."""
    if isinstance(exc, LLMError):
        return True
    for module_name in ("openai", "anthropic"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        if isinstance(exc, module.APIConnectionError):  # includes timeouts
            return True
        if isinstance(exc, module.APIStatusError):
            return exc.status_code not in _NON_FALLBACK_STATUS
    return False


class FallbackLLM:
    """Several LLMs in order. When one fails with a provider error, the next one answers and the
    chain stays on it. Usage is the total across all providers."""

    def __init__(self, members: list[LLM]):
        if not members:
            raise ValueError("FallbackLLM needs at least one LLM")
        self.members = members
        self._active = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.members[self._active].name

    @property
    def usage(self) -> Usage:
        total = Usage()
        for m in self.members:
            total.calls += m.usage.calls
            total.input_tokens += m.usage.input_tokens
            total.output_tokens += m.usage.output_tokens
        return total

    def describe(self) -> str:
        return " -> ".join(m.name for m in self.members)

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        start = self._active
        for i in range(start, len(self.members)):
            llm = self.members[i]
            try:
                answer = llm.complete_json(system, user, schema)
            except Exception as exc:
                if i == len(self.members) - 1 or not is_provider_failure(exc):
                    raise
                logger.warning("%s failed (%s: %s); switching to %s", llm.name, exc.__class__.__name__,
                               str(exc).splitlines()[0][:150] if str(exc) else "", self.members[i + 1].name)
                continue
            if i != start:
                with self._lock:
                    self._active = max(self._active, i)  # only ever step down the chain
            return answer
        raise AssertionError("unreachable")


def get_llm(settings: Settings | None = None) -> LLM | None:
    """Build the configured client (with any fallback providers), or None when no provider is
    configured or AI is switched off (SHEETAUTO_LLM_PROVIDER=none)."""
    s = settings or load_settings()
    if s.ai_disabled:
        return None
    members: list[LLM] = []
    if s.provider == "anthropic":
        members.append(ClaudeLLM(s.claude_model))
    elif s.provider == "openai" and s.openai_api_key:
        retries = 2 if s.fallbacks else 5  # with fallbacks, don't spend minutes on a rate-limited primary
        members.append(OpenAICompatibleLLM(s.openai_base_url, s.openai_api_key, s.openai_model,
                                           max_retries=retries))
    for i, name in enumerate(s.fallbacks):
        url, key, model = preset_settings(name)
        if not key:
            logger.warning("skipping fallback provider %s: set %s", name, " or ".join(PRESETS[name].key_envs))
            continue
        last = i == len(s.fallbacks) - 1
        members.append(OpenAICompatibleLLM(url, key, model, label=name, max_retries=5 if last else 2,
                                           strict_json=PRESETS[name].strict_json))
    if not members:
        return None
    return members[0] if len(members) == 1 else FallbackLLM(members)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences and stray prose."""
    cleaned = _FENCE.sub("", _THINK.sub("", text).strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"No JSON object in model output: {text[:200]!r}") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"Invalid JSON in model output: {text[:200]!r}") from exc
    if not isinstance(value, dict):
        raise LLMError(f"Expected a JSON object, got {type(value).__name__}")
    return value
