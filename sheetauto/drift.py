"""Population Stability Index (PSI): has this month's purchasing pattern moved away from the baseline?"""

from __future__ import annotations

import numpy as np
import pandas as pd

STABLE, WATCH = 0.10, 0.25


def psi(expected: np.ndarray | pd.Series, actual: np.ndarray | pd.Series, bins: int = 5) -> float:
    """PSI with quantile bins taken from the expected (baseline) sample."""
    e = np.asarray(pd.Series(expected).dropna(), dtype=float)
    a = np.asarray(pd.Series(actual).dropna(), dtype=float)
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_pct = np.histogram(e, edges)[0] / len(e)
    a_pct = np.histogram(a, edges)[0] / len(a)
    e_pct = np.clip(e_pct, 1e-4, None)
    a_pct = np.clip(a_pct, 1e-4, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def status(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return "stable" if value < STABLE else "watch" if value < WATCH else "shifted"


def monthly_psi(lines: pd.DataFrame, baseline_months: int = 3, by: str | None = "category",
                value: str = "quantity", min_lines: int = 100, bins: int = 5) -> pd.DataFrame:
    """PSI of log(value) per month against the first `baseline_months` months.

    With `by`, PSI is computed within each group too (e.g. per category), because a shift in one
    category is easily averaged away in the overall mix. Five bins and at least 100 lines per
    month keep sampling noise low (tuned on synthetic data, seed 7). Returns long-format rows:
    group, month, lines, psi, status.
    """
    df = lines[lines["date"].notna() & (lines[value] > 0)].copy()
    if df.empty:
        return pd.DataFrame(columns=["group", "month", "lines", "psi", "status"])
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())
    if len(months) <= baseline_months:
        return pd.DataFrame(columns=["group", "month", "lines", "psi", "status"])
    base_months = set(months[:baseline_months])
    df["logv"] = np.log(df[value].astype(float))

    groups = [("All lines", df)]
    if by and by in df.columns:
        groups += [(str(g), sub) for g, sub in df.groupby(by, dropna=False)]
    rows = []
    for name, sub in groups:
        base = sub[sub["month"].isin(base_months)]["logv"]
        if len(base) < min_lines:
            continue
        for m in months[baseline_months:]:
            cur = sub[sub["month"] == m]["logv"]
            if len(cur) < min_lines:
                continue
            v = psi(base, cur, bins=bins)
            rows.append({"group": name, "month": str(m), "lines": len(cur), "psi": round(v, 4), "status": status(v)})
    return pd.DataFrame(rows)
