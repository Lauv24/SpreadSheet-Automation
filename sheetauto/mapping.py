"""Work out which column plays which role (item key, unit price, quantity...) in each table.

The rule-based mapper uses header synonyms, value types and, for the join key, how many
purchase keys actually appear in the price book. `sheetauto.ai` can refine it with an LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

# role -> required?
PRICE_ROLES: dict[str, bool] = {"key": True, "unit_price": True, "item": False, "category": False}
PURCHASE_ROLES: dict[str, bool] = {
    "key": True,
    "quantity": True,
    "item": False,
    "date": False,
    "site": False,
    "billed_price": False,
}

ROLE_HELP = {
    "key": "identifier that links a purchase line to its price book entry (ID, SKU, item code)",
    "unit_price": "agreed price for one unit in the price book",
    "item": "human-readable item name or description",
    "category": "item category or group",
    "quantity": "number of units bought on the purchase line",
    "date": "date of the purchase, order or invoice",
    "site": "site, project, branch or location that made the purchase",
    "billed_price": "unit price actually charged on the purchase line or invoice",
}

_SYNONYMS: dict[str, list[str]] = {
    "key": ["id", "sku", "code", "item id", "item code", "product id", "product code", "part no",
            "part number", "material id", "material code", "article", "item no", "item number", "key"],
    "unit_price": ["price", "unit price", "rate", "unit cost", "cost", "list price", "contract price",
                   "price per unit", "unit rate"],
    "item": ["item", "material", "product", "description", "name", "item name", "item description",
             "product name", "material name", "particulars", "material description"],
    "category": ["category", "group", "class", "family", "segment", "type"],
    "quantity": ["qty", "quantity", "units", "purchased amount", "count", "pcs", "nos", "volume",
                 "amount purchased", "ordered", "qty ordered", "quantity ordered", "no of units"],
    "date": ["date", "dt", "order date", "invoice date", "po date", "purchase date", "txn date", "month", "day"],
    "site": ["site", "project", "location", "store", "branch", "warehouse", "plant", "job"],
    "billed_price": ["billed", "invoice price", "invoice rate", "billed price", "charged", "paid price",
                     "price", "rate", "unit price", "unit cost", "cost"],
}
_NEGATIVE: dict[str, list[str]] = {
    "key": ["name", "description", "date"],
    "unit_price": ["total", "tax", "discount", "pct", "percent", "gst", "qty", "quantity"],
    "billed_price": ["total", "tax", "discount", "pct", "percent", "gst", "qty", "quantity"],
    "quantity": ["price", "cost", "rate", "total", "value", "tax", "id", "code"],
    "item": ["id", "code", "date"],
    "site": ["id", "date"],
    "date": [],
    "category": ["id"],
}
_ORDER = ["key", "unit_price", "quantity", "billed_price", "date", "site", "item", "category"]


class MappingError(ValueError):
    """Required roles could not be mapped."""


@dataclass
class Mapping:
    prices: dict[str, str | None]
    purchases: dict[str, str | None]
    source: str = "rules"
    notes: list[str] = field(default_factory=list)

    def missing(self) -> list[str]:
        out = [f"price book: {r}" for r, req in PRICE_ROLES.items() if req and not self.prices.get(r)]
        out += [f"purchases: {r}" for r, req in PURCHASE_ROLES.items() if req and not self.purchases.get(r)]
        return out

    def require_complete(self) -> None:
        if gaps := self.missing():
            raise MappingError(
                "Could not find these columns: " + ", ".join(gaps)
                + ". Name them explicitly (CLI: --map purchases.quantity=\"Qty\")."
            )

    def as_dict(self) -> dict:
        return {"prices": dict(self.prices), "purchases": dict(self.purchases), "source": self.source}


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def name_score(header: str, role: str) -> int:
    h = norm(header)
    tokens = set(h.split())
    if any(neg in tokens or (" " in neg and neg in h) for neg in _NEGATIVE.get(role, [])):
        return -2
    best = 0
    for syn in _SYNONYMS[role]:
        if h == syn:
            return 3
        if (" " in syn and syn in h) or syn in tokens:
            best = 2
    return best


def is_numeric(s: pd.Series) -> bool:
    vals = s.dropna()
    if vals.empty or pd.api.types.is_bool_dtype(vals):
        return False
    return bool(pd.to_numeric(vals, errors="coerce").notna().mean() >= 0.9)


def is_integer_like(s: pd.Series) -> bool:
    if not is_numeric(s):
        return False
    nums = pd.to_numeric(s.dropna(), errors="coerce").dropna()
    return bool(((nums % 1) == 0).mean() >= 0.95)


def is_date(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    vals = s.dropna()
    if vals.empty or is_numeric(vals):
        return False
    parsed = pd.to_datetime(vals.astype(str), errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= 0.9)


def is_text(s: pd.Series) -> bool:
    vals = s.dropna()
    return not vals.empty and not is_numeric(vals) and not is_date(vals)


def type_ok(s: pd.Series, role: str) -> bool:
    if role in {"unit_price", "billed_price", "quantity"}:
        return is_numeric(s)
    if role == "date":
        return is_date(s)
    if role in {"item", "site", "category"}:
        return is_text(s)
    if role == "key":
        return is_text(s) or is_integer_like(s)
    return True


def key_values(s: pd.Series) -> pd.Series:
    """Normalise join-key values so 101, 101.0 and ' 101 ' all match."""
    def one(v: object) -> str | None:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        text = str(v).strip()
        return text.upper() or None
    return s.map(one)


def _code_like(s: pd.Series) -> float:
    """Share of values that look like codes: no spaces and at most 20 characters."""
    text = s.dropna().astype(str).head(200)
    if text.empty:
        return 0.0
    return float((~text.str.contains(" ") & (text.str.len() <= 20)).mean())


def _best_key_pair(prices: pd.DataFrame, purchases: pd.DataFrame) -> tuple[str, str, float] | None:
    best: tuple[str, str, float] | None = None
    for pc in prices.columns:
        ps = prices[pc]
        if not type_ok(ps, "key"):
            continue
        pvals = key_values(ps).dropna()
        if pvals.empty:
            continue
        uniqueness = pvals.nunique() / len(pvals)
        if uniqueness < 0.9:
            continue
        pset = set(pvals)
        for uc in purchases.columns:
            us = purchases[uc]
            if not type_ok(us, "key"):
                continue
            uvals = set(key_values(us).dropna())
            if not uvals:
                continue
            contain = len(uvals & pset) / len(uvals)
            if contain < 0.3:
                continue
            score = contain * uniqueness + 0.1 * (max(name_score(pc, "key"), 0) + max(name_score(uc, "key"), 0))
            score += 0.05 * _code_like(ps)  # on a tie, prefer codes ("MAT-1001") over descriptions
            if best is None or score > best[2]:
                best = (pc, uc, score)
    return best


def _assign(df: pd.DataFrame, roles: dict[str, bool], fixed: dict[str, str], notes: list[str], label: str) -> dict[str, str | None]:
    out: dict[str, str | None] = {r: None for r in roles}
    out.update(fixed)
    used = set(fixed.values())
    for role in [r for r in _ORDER if r in roles and r not in fixed]:
        cands = [(name_score(c, role), i, c) for i, c in enumerate(df.columns)
                 if c not in used and type_ok(df[c], role)]
        named = [c for c in cands if c[0] > 0]
        if named:
            pick = max(named, key=lambda t: (t[0], -t[1]))[2]
        else:
            pick = _type_fallback(df, role, [c for s, _, c in cands if s >= 0])
            if pick:
                notes.append(f"{label}: guessed '{pick}' as {role} from its values only")
        if pick:
            out[role] = pick
            used.add(pick)
    return out


def _type_fallback(df: pd.DataFrame, role: str, cols: list[str]) -> str | None:
    if not cols:
        return None
    if role == "quantity":
        ints = [c for c in cols if is_integer_like(df[c])]
        return ints[0] if ints else None
    if role == "unit_price":
        return cols[0]
    if role == "date":
        return cols[0] if len(cols) == 1 else None  # a lone date column is unambiguous
    if role == "item":
        return max(cols, key=lambda c: df[c].nunique())
    if role == "site":
        # A short list of repeated labels (sites, projects) rather than free text.
        small = [c for c in cols if 1 < df[c].nunique() <= max(30, len(df) // 20)]
        return min(small, key=lambda c: df[c].nunique()) if small else None
    return None


def sample_rows(df: pd.DataFrame, n: int = 5000) -> pd.DataFrame:
    """Column roles are inferred from a fixed random sample: type checks on a million rows add nothing."""
    return df if len(df) <= n else df.sample(n, random_state=0)


def rule_mapping(prices: pd.DataFrame, purchases: pd.DataFrame) -> Mapping:
    """Map columns with header synonyms, value types and key overlap. Never calls an LLM."""
    notes: list[str] = []
    prices, purchases = sample_rows(prices, 20000), sample_rows(purchases)
    pair = _best_key_pair(prices, purchases)
    fixed_p, fixed_u = {}, {}
    if pair:
        fixed_p["key"], fixed_u["key"] = pair[0], pair[1]
    else:
        notes.append("No column pair shares enough values to act as the join key")
    return Mapping(
        prices=_assign(prices, PRICE_ROLES, fixed_p, notes, "price book"),
        purchases=_assign(purchases, PURCHASE_ROLES, fixed_u, notes, "purchases"),
        source="rules",
        notes=notes,
    )


def apply_overrides(mapping: Mapping, overrides: dict[str, str], prices: pd.DataFrame, purchases: pd.DataFrame) -> Mapping:
    """Apply user overrides such as {"purchases.quantity": "Qty"}."""
    for spec, col in overrides.items():
        table, _, role = spec.partition(".")
        frame, roles, target = {
            "prices": (prices, PRICE_ROLES, mapping.prices),
            "purchases": (purchases, PURCHASE_ROLES, mapping.purchases),
        }.get(table, (None, None, None))
        if frame is None or role not in roles:
            raise MappingError(f"Unknown mapping target '{spec}'. Use prices.<role> or purchases.<role>.")
        if col and col not in frame.columns:
            raise MappingError(f"Column '{col}' not found in {table}. Columns: {', '.join(map(str, frame.columns))}")
        target[role] = col or None
    mapping.source = mapping.source if mapping.source.endswith("+user") else mapping.source + "+user"
    return mapping
