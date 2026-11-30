from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sheetauto.loader import load_table

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="session")
def sample_prices() -> pd.DataFrame:
    return load_table(SAMPLE / "PriceBook.xlsx")


@pytest.fixture(scope="session")
def sample_purchases() -> pd.DataFrame:
    return load_table(SAMPLE / "Purchases - Home B.xlsx")


class FakeLLM:
    """Returns canned JSON, records prompts. `answer` may be a dict, a callable or an exception."""

    name = "fake"

    def __init__(self, answer):
        from sheetauto.llm import Usage

        self.answer = answer
        self.usage = Usage()
        self.prompts: list[tuple[str, str, dict]] = []

    def complete_json(self, system, user, schema):
        self.prompts.append((system, user, schema))
        self.usage.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer(system, user, schema) if callable(self.answer) else self.answer
