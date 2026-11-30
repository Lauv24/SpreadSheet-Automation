"""Write the analysis as a formatted Excel workbook (with native charts) and a standalone HTML report."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd

from sheetauto.anomaly import FLAGS
from sheetauto.pipeline import Result

LINE_COLUMNS = ["line_no", "date", "site", "key", "item", "category", "quantity", "unit_price", "billed_price",
                "spend", "expected_spend", "overcharge", "flags", "flag_detail"]
MONEY = {"unit_price", "billed_price", "charged_price", "spend", "expected_spend", "overcharge", "flagged_spend",
         "total_spend"}
PCT = {"share", "cumulative_share", "match_rate"}


def kpi_rows(result: Result) -> list[tuple[str, object, str]]:
    k = result.kpis
    rows: list[tuple[str, object, str]] = [
        ("Total spend", k["total_spend"], "money"),
        ("Purchase lines", int(k["lines"]), "int"),
        ("Lines matched to price book", k["match_rate"], "pct"),
        ("Price book items bought", int(k["items"]), "int"),
        ("Items making up 80% of spend", int(k["items_for_80pct_spend"]), "int"),
        ("Top category", k.get("top_category") or "-", "text"),
        ("Lines flagged for review", int(k["flagged_lines"]), "int"),
        ("Spend on flagged lines", k["flagged_spend"], "money"),
    ]
    if result.lines["billed_price"].notna().any():
        rows.insert(1, ("Overcharge vs price book", k["overcharge"], "money"))
    if pd.notna(k.get("first_date")):
        rows.append(("Period", f"{pd.Timestamp(k['first_date']):%d %b %Y} to {pd.Timestamp(k['last_date']):%d %b %Y}", "text"))
    if int(k.get("sites") or 0):
        rows.append(("Sites", int(k["sites"]), "int"))
    return rows


def _flag_counts(result: Result) -> pd.DataFrame:
    rows = []
    for code, text in FLAGS.items():
        hits = result.lines["flags"].str.contains(code, regex=False)
        if hits.any():
            rows.append({"check": code, "meaning": text, "lines": int(hits.sum()),
                         "spend": float(result.lines.loc[hits, "spend"].fillna(0).sum())})
    return pd.DataFrame(rows, columns=["check", "meaning", "lines", "spend"])


def write_excel(result: Result, path: str | Path, sources: tuple[str, str] = ("", "")) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = result.lines[[c for c in LINE_COLUMNS if c in result.lines.columns]].copy()
    if lines["date"].isna().all():
        lines = lines.drop(columns=["date"])
    for col in ["site", "billed_price", "overcharge"]:
        if col in lines and lines[col].isna().all():
            lines = lines.drop(columns=[col])
    anomalies = lines[result.lines["flag_count"].values > 0]
    issues = pd.DataFrame([vars(i) for i in result.issues], columns=["severity", "table", "check", "message", "rows"])
    mapping = pd.DataFrame(
        [("price book", r, c) for r, c in result.mapping.prices.items()]
        + [("purchases", r, c) for r, c in result.mapping.purchases.items()],
        columns=["table", "role", "column"],
    )

    with pd.ExcelWriter(path, engine="xlsxwriter", datetime_format="dd mmm yyyy", date_format="dd mmm yyyy") as xw:
        wb = xw.book
        f_title = wb.add_format({"bold": True, "font_size": 16, "font_color": "#1F2A44"})
        f_sub = wb.add_format({"font_color": "#5B6475"})
        f_head = wb.add_format({"bold": True, "bg_color": "#1F2A44", "font_color": "#FFFFFF", "border": 0})
        f_label = wb.add_format({"font_color": "#5B6475"})
        f_money = wb.add_format({"num_format": "#,##0.00"})
        f_int = wb.add_format({"num_format": "#,##0"})
        f_pct = wb.add_format({"num_format": "0.0%"})
        f_kmoney = wb.add_format({"num_format": "#,##0", "bold": True, "font_size": 12})
        f_kint = wb.add_format({"num_format": "#,##0", "bold": True, "font_size": 12})
        f_kpct = wb.add_format({"num_format": "0.0%", "bold": True, "font_size": 12})
        f_ktext = wb.add_format({"bold": True, "font_size": 12})
        f_flag = wb.add_format({"bg_color": "#FDECEA"})

        # Summary
        ws = wb.add_worksheet("Summary")
        xw.sheets["Summary"] = ws
        ws.hide_gridlines(2)
        ws.set_column("A:A", 32)
        ws.set_column("B:B", 26)
        ws.write("A1", "Spend reconciliation report", f_title)
        ws.write("A2", f"Generated {datetime.now():%d %b %Y %H:%M}  |  column mapping: {result.mapping.source}", f_sub)
        if any(sources):
            ws.write("A3", f"Price book: {sources[0]}  |  Purchases: {sources[1]}", f_sub)
        row = 4
        fmt = {"money": f_kmoney, "int": f_kint, "pct": f_kpct, "text": f_ktext}
        for label, value, kind in kpi_rows(result):
            ws.write(row, 0, label, f_label)
            ws.write(row, 1, value, fmt[kind])
            row += 1
        row += 1
        flag_counts = _flag_counts(result)
        ws.write(row, 0, "Review queue", f_head)
        ws.write(row, 1, "Lines", f_head)
        ws.write(row, 2, "Spend", f_head)
        for _, r in flag_counts.iterrows():
            row += 1
            ws.write(row, 0, r["meaning"])
            ws.write(row, 1, r["lines"], f_int)
            ws.write(row, 2, r["spend"], f_money)
        ws.set_column("C:C", 16)

        def table(df: pd.DataFrame, name: str, widths: dict[str, int] | None = None) -> None:
            df.to_excel(xw, sheet_name=name, index=False)
            sh = xw.sheets[name]
            sh.freeze_panes(1, 0)
            if len(df.columns):
                sh.autofilter(0, 0, max(len(df), 1), len(df.columns) - 1)
            for i, col in enumerate(df.columns):
                sh.write(0, i, col.replace("_", " ").capitalize(), f_head)
                width = (widths or {}).get(col) or min(max(12, len(col) + 2, int(df[col].astype(str).str.len().quantile(0.9)) + 2 if len(df) else 12), 60)
                cell = f_money if col in MONEY else f_pct if col in PCT else f_int if col in {"quantity", "lines", "line_no"} else None
                sh.set_column(i, i, width, cell)

        table(result.by_category, "By Category")
        table(result.by_item, "By Item")
        if len(result.by_month):
            table(result.by_month, "By Month")
        if len(result.by_site):
            table(result.by_site, "By Site")
        table(anomalies, "Review Queue", {"flag_detail": 50})
        table(lines, "Line Items", {"flag_detail": 50})
        li = xw.sheets["Line Items"]
        if len(lines):
            flag_col = lines.columns.get_loc("flags")
            col_letter = chr(ord("A") + flag_col)
            li.conditional_format(1, 0, len(lines), len(lines.columns) - 1,
                                  {"type": "formula", "criteria": f'=LEN(${col_letter}2)>0', "format": f_flag})
        if len(result.drift):
            table(result.drift, "Drift (PSI)")
            dr = xw.sheets["Drift (PSI)"]
            dr.conditional_format(1, 3, len(result.drift), 3, {"type": "3_color_scale", "min_type": "num", "min_value": 0,
                                  "mid_type": "num", "mid_value": 0.1, "max_type": "num", "max_value": 0.25,
                                  "min_color": "#E8F5E9", "mid_color": "#FFF3CD", "max_color": "#F8D7DA"})
        table(issues, "Data Quality", {"message": 90})
        table(mapping, "Column Mapping")

        # Native Excel charts on the summary sheet
        n_cat = len(result.by_category)
        if n_cat:
            ch = wb.add_chart({"type": "bar"})
            ch.add_series({"name": "Spend", "categories": ["By Category", 1, 0, n_cat, 0],
                           "values": ["By Category", 1, 3, n_cat, 3], "fill": {"color": "#3D5A99"}})
            ch.set_title({"name": "Spend by category"})
            ch.set_legend({"none": True})
            ch.set_y_axis({"reverse": True})
            ch.set_size({"width": 620, "height": 380})
            ws.insert_chart("E2", ch)
        n_m = len(result.by_month)
        if n_m:
            ch = wb.add_chart({"type": "column"})
            ch.add_series({"name": "Spend", "categories": ["By Month", 1, 0, n_m, 0],
                           "values": ["By Month", 1, 2, n_m, 2], "fill": {"color": "#3D5A99"}})
            ch.set_title({"name": "Spend by month"})
            ch.set_legend({"none": True})
            ch.set_size({"width": 620, "height": 300})
            ws.insert_chart("E22", ch)
    return path


_CSS = """
:root { --ink:#1f2a44; --muted:#5b6475; --line:#e3e6ec; --bg:#ffffff; --panel:#f6f7f9; --accent:#3d5a99; --warn:#b3261e; }
@media (prefers-color-scheme: dark) { :root { --ink:#e8eaf0; --muted:#a3a9b6; --line:#2c3140; --bg:#14161b; --panel:#1c1f27; --accent:#8fa8e0; --warn:#f2b8b5; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:1100px; margin:0 auto; padding:32px 16px 64px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:18px; margin:36px 0 12px; }
.sub { color:var(--muted); margin:0 0 24px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:12px; }
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
.kpi .label { color:var(--muted); font-size:13px; } .kpi .value { font-size:20px; font-weight:600; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color:var(--muted); font-weight:600; } td.num { text-align:right; font-variant-numeric:tabular-nums; }
.scroll { overflow-x:auto; } .warn { color:var(--warn); } .tag { font-size:12px; color:var(--muted); }
"""


def _fmt(value: object, col: str) -> tuple[str, bool]:
    try:
        if value is None or pd.isna(value):
            return "", False
    except (TypeError, ValueError):  # non-scalar values
        pass
    if col in PCT:
        return f"{float(value):.1%}", True
    if col in MONEY or col == "psi":
        return (f"{float(value):,.2f}" if col != "psi" else f"{float(value):.3f}"), True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}", True
    if isinstance(value, pd.Timestamp):
        return f"{value:%d %b %Y}", False
    return str(value), False


def _html_table(df: pd.DataFrame, limit: int = 200) -> str:
    if df.empty:
        return "<p class='tag'>Nothing to show.</p>"
    head = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in df.columns)
    body = []
    for _, r in df.head(limit).iterrows():
        cells = []
        for c in df.columns:
            text, num = _fmt(r[c], c)
            cells.append(f"<td class='num'>{html.escape(text)}</td>" if num else f"<td>{html.escape(text)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = f"<p class='tag'>Showing {limit} of {len(df):,} rows. The Excel report has all of them.</p>" if len(df) > limit else ""
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>{more}"


def write_html(result: Result, path: str | Path, sources: tuple[str, str] = ("", "")) -> Path:
    import plotly.express as px

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    charts = []
    layout = {"margin": {"l": 10, "r": 10, "t": 40, "b": 10}, "height": 380, "paper_bgcolor": "rgba(0,0,0,0)",
              "plot_bgcolor": "rgba(0,0,0,0)", "font": {"color": "#7a8191"}}
    if len(result.by_category):
        fig = px.bar(result.by_category.sort_values("spend"), x="spend", y="category", orientation="h",
                     title="Spend by category", color_discrete_sequence=["#3d5a99"])
        fig.update_layout(**layout, xaxis_title=None, yaxis_title=None)
        charts.append(fig)
    if len(result.by_month):
        fig = px.bar(result.by_month, x="month", y="spend", title="Spend by month", color_discrete_sequence=["#3d5a99"])
        fig.update_layout(**layout, xaxis_title=None, yaxis_title=None)
        charts.append(fig)
    if len(result.drift):
        d = result.drift[result.drift["group"] != "All lines"]
        if len(d):
            fig = px.line(d, x="month", y="psi", color="group", markers=True, title="Order-size drift by category (PSI vs baseline)")
            fig.add_hline(y=0.25, line_dash="dot", line_color="#b3261e")
            fig.add_hline(y=0.10, line_dash="dot", line_color="#c69026")
            fig.update_layout(**layout, xaxis_title=None, yaxis_title="PSI", legend_title=None)
            charts.append(fig)
    chart_html = "".join(f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False) for i, f in enumerate(charts))

    kpis = "".join(
        f"<div class='kpi'><div class='label'>{html.escape(label)}</div><div class='value'>"
        f"{html.escape(f'{v:,.0f}' if kind in {'money', 'int'} else f'{v:.1%}' if kind == 'pct' else str(v))}</div></div>"
        for label, v, kind in kpi_rows(result)
    )
    review_cols = [c for c in ["line_no", "date", "site", "key", "item", "quantity", "unit_price", "billed_price", "spend", "flags", "flag_detail"]
                   if c in result.lines.columns and not result.lines[c].isna().all()]
    review = result.anomalies[review_cols].sort_values("spend", ascending=False, na_position="first")
    issues = pd.DataFrame([vars(i) for i in result.issues], columns=["severity", "table", "check", "message", "rows"])
    drift_alerts = result.drift[result.drift["status"] != "stable"] if len(result.drift) else result.drift
    src = f" | price book: {html.escape(sources[0])}, purchases: {html.escape(sources[1])}" if any(sources) else ""

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spend reconciliation report</title><style>{_CSS}</style></head><body><main>
<h1>Spend reconciliation report</h1>
<p class="sub">Generated {datetime.now():%d %b %Y %H:%M} | column mapping: {html.escape(result.mapping.source)}{src}</p>
<div class="kpis">{kpis}</div>
<h2>Charts</h2>{chart_html}
<h2>Review queue</h2>{_html_table(_flag_counts(result))}
<h2>Flagged lines</h2>{_html_table(review)}
<h2>Top items</h2>{_html_table(result.by_item.head(25))}
<h2>Drift alerts</h2>{_html_table(drift_alerts) if len(result.drift) else "<p class='tag'>Needs dated purchases spanning more than the baseline months.</p>"}
<h2>Data quality</h2>{_html_table(issues)}
</main></body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path
