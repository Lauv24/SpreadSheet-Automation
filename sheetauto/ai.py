"""LLM-assisted column mapping.

The model sees each column's header, inferred type and sample values (plus key-overlap evidence
computed in code) and picks a column per role. Every pick is checked against the column's actual
values; anything invalid falls back to the rule-based mapping, so a bad answer can't break a run.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from sheetauto.llm import LLM
from sheetauto.mapping import (
    PRICE_ROLES,
    PURCHASE_ROLES,
    ROLE_HELP,
    Mapping,
    is_date,
    is_integer_like,
    is_numeric,
    key_values,
    rule_mapping,
    sample_rows,
    type_ok,
)

_SYSTEM = (
    "You map spreadsheet columns to roles for a purchase reconciliation tool. Table A is a price "
    "book (one row per item with its agreed unit price). Table B is a purchase log (one row per "
    "purchase line). For each role pick the single best column from that table, or null if no "
    "column fits. A column can fill only one role. Totals, tax, discount and line-value columns "
    "are never unit prices or quantities. A count of units is a quantity even if the header says "
    "'amount'."
)


def _profile(df: pd.DataFrame) -> list[dict[str, Any]]:
    cols = []
    for c in df.columns:
        s = df[c]
        kind = "date" if is_date(s) else "integer" if is_integer_like(s) else "number" if is_numeric(s) else "text"
        samples = [str(v)[:40] for v in s.dropna().drop_duplicates().head(5).tolist()]
        cols.append({"column": str(c), "type": kind, "distinct": int(s.nunique()), "samples": samples})
    return cols


def _overlaps(prices: pd.DataFrame, purchases: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for pc in prices.columns:
        pset = set(key_values(prices[pc]).dropna())
        if not pset:
            continue
        for uc in purchases.columns:
            uvals = set(key_values(purchases[uc]).dropna())
            if uvals:
                share = len(uvals & pset) / len(uvals)
                if share >= 0.3:
                    out.append({"price_book_column": str(pc), "purchase_column": str(uc), "share_of_purchase_values_found": round(share, 2)})
    return sorted(out, key=lambda r: -r["share_of_purchase_values_found"])[:8]


def _schema(prices: pd.DataFrame, purchases: pd.DataFrame) -> dict[str, Any]:
    def table(df: pd.DataFrame, roles: dict[str, bool]) -> dict[str, Any]:
        enum = [str(c) for c in df.columns]
        return {
            "type": "object",
            "properties": {r: {"anyOf": [{"type": "string", "enum": enum}, {"type": "null"}]} for r in roles},
            "required": list(roles),
            "additionalProperties": False,
        }

    return {
        "type": "object",
        "properties": {"price_book": table(prices, PRICE_ROLES), "purchases": table(purchases, PURCHASE_ROLES)},
        "required": ["price_book", "purchases"],
        "additionalProperties": False,
    }


def ai_mapping(llm: LLM, prices: pd.DataFrame, purchases: pd.DataFrame) -> Mapping:
    """Ask the LLM for a mapping, validate each choice, and fill gaps from the rule-based mapping."""
    base = rule_mapping(prices, purchases)
    prices, purchases = sample_rows(prices, 20000), sample_rows(purchases)
    roles_text = "\n".join(f"- {r}: {ROLE_HELP[r]}" for r in {**PRICE_ROLES, **PURCHASE_ROLES})
    user = json.dumps(
        {
            "roles": roles_text,
            "price_book_roles": list(PRICE_ROLES),
            "purchase_roles": list(PURCHASE_ROLES),
            "price_book_columns": _profile(prices),
            "purchase_columns": _profile(purchases),
            "key_overlap_evidence": _overlaps(prices, purchases),
        },
        ensure_ascii=False,
    )
    try:
        answer = llm.complete_json(_SYSTEM, user, _schema(prices, purchases))
    except Exception as exc:  # provider down, refusal, bad JSON: keep the rule-based answer
        base.notes.append(f"AI mapping unavailable ({type(exc).__name__}); used rules")
        return base

    notes = list(base.notes)
    result = Mapping(prices={}, purchases={}, source=f"ai:{llm.name}", notes=notes)
    for label, df, roles, picked, fallback, target in [
        ("price book", prices, PRICE_ROLES, answer.get("price_book") or {}, base.prices, result.prices),
        ("purchases", purchases, PURCHASE_ROLES, answer.get("purchases") or {}, base.purchases, result.purchases),
    ]:
        used: set[str] = set()
        for role in roles:
            col = picked.get(role) if isinstance(picked, dict) else None
            if col is not None and (col not in df.columns or col in used or not type_ok(df[col], role)):
                notes.append(f"{label}: ignored AI pick '{col}' for {role} (does not fit); used rules")
                col = fallback.get(role) if fallback.get(role) not in used else None
            if col is None and roles[role] and fallback.get(role) and fallback[role] not in used:
                col = fallback[role]
            target[role] = col
            if col:
                used.add(col)
    return result
