"""LLM clients that return JSON objects: Claude (default) or any OpenAI-compatible endpoint.

Both clients expose `complete_json(system, user, schema) -> dict` and count their usage, so
the rest of the code (and the tests, which use a fake) never touch a vendor SDK directly.
"""

from __future__ import annotations

import json
import re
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

    def __init__(self, base_url: str, api_key: str, model: str, client: Any = None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, max_retries=5)
        self._client = client
        self.model = model
        self.name = f"openai-compatible:{model}"
        self.usage = Usage()

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        prompt = f"{system}\n\nReply with one JSON object only, matching this JSON schema:\n{json.dumps(schema)}"
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        self.usage.calls += 1
        if response.usage is not None:
            self.usage.input_tokens += response.usage.prompt_tokens or 0
            self.usage.output_tokens += response.usage.completion_tokens or 0
        return parse_json(response.choices[0].message.content or "")


def get_llm(settings: Settings | None = None) -> LLM | None:
    """Build the configured client, or None when no provider is configured."""
    s = settings or load_settings()
    if s.provider == "anthropic":
        return ClaudeLLM(s.claude_model)
    if s.provider == "openai" and s.openai_api_key:
        return OpenAICompatibleLLM(s.openai_base_url, s.openai_api_key, s.openai_model)
    return None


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
