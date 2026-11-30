"""Settings read from environment variables (and a local .env file, if python-dotenv is installed)."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OPENAI_MODEL = "openai/gpt-oss-20b"


@dataclass(frozen=True)
class Settings:
    provider: str  # "anthropic", "openai" (any OpenAI-compatible endpoint) or "none"
    claude_model: str = DEFAULT_CLAUDE_MODEL
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL
    openai_api_key: str | None = None
    openai_model: str = DEFAULT_OPENAI_MODEL


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


def load_settings() -> Settings:
    """Pick the LLM provider.

    SHEETAUTO_LLM_PROVIDER may be "anthropic", "openai", "none" or "auto" (default). Auto uses
    Claude when Anthropic credentials are present, otherwise an OpenAI-compatible endpoint
    (Groq by default) when SHEETAUTO_LLM_API_KEY is set, otherwise no LLM: every AI step then
    falls back to deterministic rules.
    """
    _load_dotenv()
    env = os.environ
    choice = env.get("SHEETAUTO_LLM_PROVIDER", "auto").strip().lower()
    has_claude = bool(env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN"))
    openai_key = env.get("SHEETAUTO_LLM_API_KEY") or None
    if choice == "auto":
        choice = "anthropic" if has_claude else "openai" if openai_key else "none"
    if choice not in {"anthropic", "openai", "none"}:
        raise ValueError(f"SHEETAUTO_LLM_PROVIDER must be anthropic, openai, none or auto, not {choice!r}")
    return Settings(
        provider=choice,
        claude_model=env.get("SHEETAUTO_CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
        openai_base_url=env.get("SHEETAUTO_LLM_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        openai_api_key=openai_key,
        openai_model=env.get("SHEETAUTO_LLM_MODEL", DEFAULT_OPENAI_MODEL),
    )
