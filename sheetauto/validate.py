"""Turn raw tables into clean canonical tables and record every data-quality problem found."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from sheetauto.mapping import Mapping, key_values


@dataclass
class Issue:
    severity: str  # "error", "warning" or "info"
    table: str
    check: str
    message: str
    rows: int = 0


@dataclass
class Prepared:
    prices: pd.DataFrame  # key, unit_price, item, category
    purchases: pd.DataFrame  # line_no, key, quantity, item, date, site, billed_price
    issues: list[Issue] = field(default_factory=list)


def _col(df: pd.DataFrame, name: str | None) -> pd.Series:
    if name and name in df.columns:
        return df[name]
    return pd.Series([None] * len(df), index=df.index, dtype="object")


def _text(s: pd.Series) -> pd.Series:
    return s.map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip() or None)


def prepare(prices_raw: pd.DataFrame, purchases_raw: pd.DataFrame, mapping: Mapping) -> Prepared:
    mapping.require_complete()
    issues: list[Issue] = []
    mp, mu = mapping.prices, mapping.purchases

    # Price book
    prices = pd.DataFrame({
        "key": key_values(_col(prices_raw, mp["key"])),
        "unit_price": pd.to_numeric(_col(prices_raw, mp["unit_price"]), errors="coerce"),
        "item": _text(_col(prices_raw, mp.get("item"))),
        "category": _text(_col(prices_raw, mp.get("category"))),
    })
    if n := int(prices["key"].isna().sum()):
        issues.append(Issue("warning", "price book", "missing_key", f"{n} price book rows have no item key and were skipped", n))
    if n := int((prices["key"].notna() & prices["unit_price"].isna()).sum()):
        issues.append(Issue("warning", "price book", "bad_price", f"{n} price book rows have a missing or non-numeric price and were skipped", n))
    if n := int((prices["unit_price"] < 0).sum()):
        issues.append(Issue("warning", "price book", "negative_price", f"{n} price book rows have a negative price and were skipped", n))
    prices = prices[prices["key"].notna() & prices["unit_price"].notna() & (prices["unit_price"] >= 0)]

    dup = prices[prices.duplicated("key", keep=False)]
    if not dup.empty:
        conflicting = dup.groupby("key")["unit_price"].nunique()
        conflicting = conflicting[conflicting > 1]
        if len(conflicting):
            sample = ", ".join(conflicting.index[:5])
            issues.append(Issue("warning", "price book", "conflicting_prices",
                                f"{len(conflicting)} keys have more than one price (kept the first): {sample}", len(conflicting)))
        n = len(dup) - dup["key"].nunique()
        issues.append(Issue("info", "price book", "duplicate_keys", f"{n} duplicate price book rows removed", n))
        prices = prices.drop_duplicates("key", keep="first")
    prices = prices.reset_index(drop=True)

    # Purchases
    purchases = pd.DataFrame({
        "line_no": range(1, len(purchases_raw) + 1),
        "key": key_values(_col(purchases_raw, mu["key"])).values,
        "quantity": pd.to_numeric(_col(purchases_raw, mu["quantity"]), errors="coerce").values,
        "item": _text(_col(purchases_raw, mu.get("item"))).values,
        "site": _text(_col(purchases_raw, mu.get("site"))).values,
        "billed_price": pd.to_numeric(_col(purchases_raw, mu.get("billed_price")), errors="coerce").astype("float64").values,
    })
    raw_dates = _col(purchases_raw, mu.get("date"))
    if mu.get("date"):
        dates = pd.to_datetime(raw_dates, errors="coerce", format="mixed")
        if n := int((dates.isna() & raw_dates.notna()).sum()):
            issues.append(Issue("warning", "purchases", "bad_date", f"{n} purchase dates could not be read", n))
        purchases["date"] = dates.values
    else:
        purchases["date"] = pd.NaT

    if n := int(purchases["key"].isna().sum()):
        issues.append(Issue("warning", "purchases", "missing_key", f"{n} purchase lines have no item key and were skipped", n))
    if n := int((purchases["key"].notna() & purchases["quantity"].isna()).sum()):
        issues.append(Issue("warning", "purchases", "bad_quantity", f"{n} purchase lines have a missing or non-numeric quantity and were skipped", n))
    purchases = purchases[purchases["key"].notna() & purchases["quantity"].notna()].reset_index(drop=True)

    known = set(prices["key"])
    unmatched = ~purchases["key"].isin(known)
    if n := int(unmatched.sum()):
        keys = ", ".join(purchases.loc[unmatched, "key"].drop_duplicates().head(5))
        issues.append(Issue("warning", "purchases", "unknown_key",
                            f"{n} purchase lines use item keys missing from the price book (e.g. {keys})", n))
    if n := int((purchases["quantity"] <= 0).sum()):
        issues.append(Issue("warning", "purchases", "non_positive_quantity", f"{n} purchase lines have zero or negative quantity", n))
    unused = len(known - set(purchases["key"]))
    if unused:
        issues.append(Issue("info", "price book", "unused_items", f"{unused} price book items were never purchased", unused))
    return Prepared(prices=prices, purchases=purchases, issues=issues)
