"""End-to-end analysis: map -> validate -> join and aggregate in SQL -> categorise -> flag -> drift."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import duckdb
import pandas as pd

from sheetauto import anomaly, drift
from sheetauto.categorize import Categorizer
from sheetauto.llm import LLM
from sheetauto.mapping import Mapping, rule_mapping
from sheetauto.validate import Issue, prepare

# Text columns are cast explicitly: a column that is entirely empty (no categories, no sites)
# would otherwise be typed as a number by some DuckDB versions.
_LINES_SQL = """
SELECT
    u.line_no, u.date, CAST(u.site AS VARCHAR) AS site, CAST(u.key AS VARCHAR) AS key,
    COALESCE(CAST(p.item AS VARCHAR), CAST(u.item AS VARCHAR)) AS item,
    u.quantity,
    p.unit_price,
    u.billed_price,
    COALESCE(u.billed_price, p.unit_price)         AS charged_price,
    u.quantity * COALESCE(u.billed_price, p.unit_price) AS spend,
    u.quantity * p.unit_price                      AS expected_spend,
    CASE WHEN u.billed_price IS NOT NULL AND p.unit_price IS NOT NULL
         THEN u.quantity * (u.billed_price - p.unit_price) END AS overcharge,
    CAST(p.category AS VARCHAR)                    AS book_category
FROM purchases u
LEFT JOIN prices p USING (key)
ORDER BY u.line_no
"""

_KPI_SQL = """
SELECT
    COUNT(*)                                        AS lines,
    COUNT(unit_price)                               AS matched_lines,
    COUNT(DISTINCT CASE WHEN unit_price IS NOT NULL THEN key END) AS items,
    COUNT(DISTINCT CASE WHEN unit_price IS NULL THEN key END) AS unknown_items,
    COUNT(DISTINCT site)                            AS sites,
    COALESCE(SUM(spend), 0)                         AS total_spend,
    COALESCE(SUM(expected_spend), 0)                AS expected_spend,
    COALESCE(SUM(CASE WHEN overcharge > 0 THEN overcharge END), 0) AS overcharge,
    SUM(CASE WHEN flag_count > 0 THEN 1 ELSE 0 END) AS flagged_lines,
    COALESCE(SUM(CASE WHEN flag_count > 0 THEN spend END), 0) AS flagged_spend,
    MIN(date)                                       AS first_date,
    MAX(date)                                       AS last_date
FROM lines
"""

_CATEGORY_SQL = """
SELECT category, COUNT(*) AS lines, SUM(quantity) AS quantity, SUM(spend) AS spend,
       SUM(spend) / NULLIF(SUM(SUM(spend)) OVER (), 0) AS share
FROM lines WHERE spend IS NOT NULL
GROUP BY category ORDER BY spend DESC
"""

_ITEM_SQL = """
WITH t AS (
    SELECT key, ANY_VALUE(item) AS item, ANY_VALUE(category) AS category,
           COUNT(*) AS lines, SUM(quantity) AS quantity, SUM(spend) AS spend
    FROM lines WHERE spend IS NOT NULL GROUP BY key
)
SELECT *, spend / NULLIF(SUM(spend) OVER (), 0) AS share,
       SUM(spend) OVER (ORDER BY spend DESC, key ROWS UNBOUNDED PRECEDING)
           / NULLIF(SUM(spend) OVER (), 0) AS cumulative_share
FROM t ORDER BY spend DESC, key
"""

_MONTH_SQL = """
SELECT strftime(date_trunc('month', date), '%Y-%m') AS month, COUNT(*) AS lines, SUM(spend) AS spend,
       SUM(CASE WHEN flag_count > 0 THEN 1 ELSE 0 END) AS flagged_lines
FROM lines WHERE date IS NOT NULL AND spend IS NOT NULL
GROUP BY 1 ORDER BY 1
"""

_SITE_SQL = """
SELECT site, COUNT(*) AS lines, SUM(spend) AS spend,
       SUM(CASE WHEN flag_count > 0 THEN 1 ELSE 0 END) AS flagged_lines,
       COALESCE(SUM(CASE WHEN overcharge > 0 THEN overcharge END), 0) AS overcharge
FROM lines WHERE site IS NOT NULL AND spend IS NOT NULL
GROUP BY site ORDER BY spend DESC
"""


@dataclass
class Result:
    mapping: Mapping
    issues: list[Issue]
    lines: pd.DataFrame
    kpis: dict[str, Any]
    by_category: pd.DataFrame
    by_item: pd.DataFrame
    by_month: pd.DataFrame
    by_site: pd.DataFrame
    drift: pd.DataFrame
    categories: dict[str, tuple[str, str]] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    ai_errors: list[str] = field(default_factory=list)

    @property
    def anomalies(self) -> pd.DataFrame:
        return self.lines[self.lines["flag_count"] > 0]


def analyze(
    prices_raw: pd.DataFrame,
    purchases_raw: pd.DataFrame,
    mapping: Mapping | None = None,
    *,
    llm: LLM | None = None,
    use_ai_mapping: bool = True,
    tolerance: float = 0.05,
    z_threshold: float = 3.5,
    baseline_months: int = 3,
) -> Result:
    """Run the whole analysis. With `llm`, column mapping and categorisation use it; otherwise rules."""
    t: dict[str, float] = {}
    start = time.perf_counter()

    if mapping is None:
        if llm is not None and use_ai_mapping:
            from sheetauto.ai import ai_mapping

            mapping = ai_mapping(llm, prices_raw, purchases_raw)
        else:
            mapping = rule_mapping(prices_raw, purchases_raw)
    t["mapping"] = time.perf_counter() - start

    s = time.perf_counter()
    prep = prepare(prices_raw, purchases_raw, mapping)
    t["validate"] = time.perf_counter() - s

    s = time.perf_counter()
    con = duckdb.connect()
    con.register("prices", prep.prices)
    con.register("purchases", prep.purchases)
    lines = con.execute(_LINES_SQL).df()
    t["join"] = time.perf_counter() - s

    s = time.perf_counter()
    categorizer = Categorizer(llm)
    missing = lines["book_category"].isna()
    names = lines.loc[missing, "item"].fillna(lines.loc[missing, "key"]).astype(str)
    cats = categorizer.categorize(names.unique())
    lines["category"] = lines["book_category"].astype("object")
    lines.loc[missing, "category"] = names.map(lambda n: cats.get(n, ("Other", "rules"))[0])
    lines = lines.drop(columns=["book_category"])
    t["categorize"] = time.perf_counter() - s

    s = time.perf_counter()
    lines = anomaly.detect(lines, tolerance=tolerance, z_threshold=z_threshold)
    t["anomalies"] = time.perf_counter() - s

    s = time.perf_counter()
    con.register("lines", lines)
    kpis = con.execute(_KPI_SQL).df().iloc[0].to_dict()
    kpis["match_rate"] = kpis["matched_lines"] / kpis["lines"] if kpis["lines"] else 0.0
    by_category = con.execute(_CATEGORY_SQL).df()
    by_item = con.execute(_ITEM_SQL).df()
    by_month = con.execute(_MONTH_SQL).df()
    by_site = con.execute(_SITE_SQL).df()
    con.close()
    reach = by_item[by_item["cumulative_share"] >= 0.8]
    kpis["items_for_80pct_spend"] = int(reach.index[0] + 1) if len(reach) else len(by_item)
    kpis["top_category"] = by_category["category"].iloc[0] if len(by_category) else None
    t["aggregate"] = time.perf_counter() - s

    s = time.perf_counter()
    drift_table = drift.monthly_psi(lines, baseline_months=baseline_months)
    t["drift"] = time.perf_counter() - s
    t["total"] = time.perf_counter() - start

    return Result(
        mapping=mapping,
        issues=prep.issues,
        lines=lines,
        kpis=kpis,
        by_category=by_category,
        by_item=by_item,
        by_month=by_month,
        by_site=by_site,
        drift=drift_table,
        categories=cats,
        timings={k: round(v, 3) for k, v in t.items()},
        ai_errors=categorizer.errors,
    )
