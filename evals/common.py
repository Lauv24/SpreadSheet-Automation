"""Shared helpers for the eval scripts: results file and LLM selection."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.json"
sys.path.insert(0, str(ROOT.parent))


def save(section: str, payload: dict) -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    payload = {"run_date": date.today().isoformat(), **payload}
    # Keep results for models measured in earlier runs (e.g. a second LLM), replace the rest.
    old_methods = data.get(section, {}).get("methods", {})
    if "methods" in payload:
        payload["methods"] = {**old_methods, **payload["methods"]}
    data[section] = payload
    RESULTS.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved '{section}' to {RESULTS}")


def llm_or_none():
    from sheetauto.llm import get_llm

    llm = get_llm()
    if llm is None:
        print("No LLM configured (set ANTHROPIC_API_KEY or SHEETAUTO_LLM_API_KEY); running rules only.")
    return llm
