"""Flag purchase lines that need a human look, each with a plain-language reason."""

from __future__ import annotations

import numpy as np
import pandas as pd

FLAGS = {
    "unknown_item": "Item key is not in the price book",
    "price_variance": "Billed unit price differs from the price book",
    "quantity_spike": "Quantity far above this item's usual order size",
    "duplicate_line": "Same item, quantity, price, site and date as an earlier line",
    "non_positive_quantity": "Quantity is zero or negative",
}


def detect(lines: pd.DataFrame, tolerance: float = 0.05, z_threshold: float = 3.5, min_history: int = 8) -> pd.DataFrame:
    """Add `flags` (semicolon-separated codes), `flag_count` and `flag_detail` columns.

    Quantity spikes are scored against each item's own history (at least `min_history` lines).
    Expects the joined line table from `pipeline.analyze` (key, quantity, unit_price,
    billed_price, date, site, category).
    """
    out = lines.copy()
    flags: dict[str, pd.Series] = {}
    detail = pd.Series("", index=out.index, dtype="object")

    def add(code: str, mask: pd.Series, text: pd.Series | str) -> None:
        mask = mask.fillna(False).astype(bool)
        flags[code] = mask
        nonlocal detail
        piece = text if isinstance(text, pd.Series) else pd.Series(text, index=out.index)
        detail = detail.where(~mask, detail.where(detail == "", detail + "; ") + piece.astype(str))

    add("unknown_item", out["unit_price"].isna(), "key " + out["key"].astype(str) + " not in price book")

    pct = out["billed_price"] / out["unit_price"] - 1
    add("price_variance", pct.abs() > tolerance,
        "billed " + out["billed_price"].round(2).astype(str) + " vs book " + out["unit_price"].round(2).astype(str)
        + " (" + (pct * 100).round(1).map(lambda v: f"{v:+.1f}") + "%)")

    positive = out["quantity"] > 0
    pos = out.loc[positive, ["key", "quantity"]].copy()
    pos["logq"] = np.log1p(pos["quantity"])
    g = pos.groupby("key")["logq"]
    pos["n"] = g.transform("size")
    pos["med"] = g.transform("median")
    pos["dev"] = (pos["logq"] - pos["med"]).abs()
    pos["mad"] = pos.groupby("key")["dev"].transform("median")
    # When over half an item's orders share one size, MAD is 0; use the mean absolute deviation instead.
    mean_dev = (pos["logq"] - g.transform("mean")).abs().groupby(pos["key"]).transform("mean") / 0.7979
    pos["mad"] = pos["mad"].where(pos["mad"] > 0, mean_dev)
    scored = pos[(pos["n"] >= min_history) & (pos["mad"] > 0)]
    z = (0.6745 * (scored["logq"] - scored["med"]) / scored["mad"]).reindex(out.index)
    typical = pos.loc[scored.index].groupby("key")["quantity"].transform("median").reindex(out.index)
    # Items with too little history are not scored: comparing different items' quantities
    # (bags of cement vs water heaters) would flag normal bulk items.
    spike = (z > z_threshold) & (out["quantity"] >= 3 * typical)
    add("quantity_spike", spike,
        "qty " + out["quantity"].map(lambda v: f"{v:g}") + " vs usual " + typical.map(lambda v: f"{v:g}"))

    dup_cols = [c for c in ["key", "quantity", "billed_price", "site", "date"] if c in out.columns]
    dupes = out.duplicated(subset=dup_cols, keep="first")
    first_line = out.groupby(dup_cols, dropna=False)["line_no"].transform("first")
    add("duplicate_line", dupes, "repeats line " + first_line.astype(str))

    add("non_positive_quantity", out["quantity"] <= 0, "quantity " + out["quantity"].map(lambda v: f"{v:g}"))

    joined = pd.Series("", index=out.index, dtype="object")
    for code, mask in flags.items():
        joined = joined.where(~mask, joined + code + "; ")
    out["flags"] = joined.str.rstrip("; ")
    out["flag_count"] = pd.DataFrame(flags).sum(axis=1).astype(int)
    out["flag_detail"] = detail
    out["quantity_z"] = z.round(2)
    return out
