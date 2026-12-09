"""Streamlit front end: upload a price book and a purchase log (or use sample data), review, download."""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ledger as lg  # noqa: E402

# Streamlit re-reads this script on every run but keeps imported modules cached, so a deploy that only
# changes ledger.py would keep serving the old one until a reboot. Reload it when the file changes.
_ledger_mtime = Path(lg.__file__).stat().st_mtime
if getattr(lg, "_loaded_mtime", None) != _ledger_mtime:  # also true for a copy cached before this check existed
    lg = importlib.reload(lg)
lg._loaded_mtime = _ledger_mtime

from sheetauto.anomaly import FLAGS  # noqa: E402
from sheetauto.loader import InputError, load_table  # noqa: E402
from sheetauto.mapping import PRICE_ROLES, PURCHASE_ROLES, ROLE_HELP, Mapping, MappingError, rule_mapping  # noqa: E402
from sheetauto.pipeline import analyze  # noqa: E402
from sheetauto.report import write_excel, write_html  # noqa: E402
from sheetauto.synth import generate  # noqa: E402

st.set_page_config(page_title="Spend Reconciliation", layout="wide")
st.html(lg.CSS)
st.html(lg.MOTION, unsafe_allow_javascript=True)  # page motion; our own code, no user input

LLM_SETTINGS = ("ANTHROPIC_API_KEY", "SHEETAUTO_LLM_API_KEY", "SHEETAUTO_LLM_MODEL", "SHEETAUTO_LLM_PROVIDER")

# Streamlit Cloud keeps keys in st.secrets; the library reads environment variables. Copy them on
# every run so a secret added or changed while the app is running takes effect without a reboot.
try:
    for key in LLM_SETTINGS:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:  # no secrets file locally
    pass

SAMPLE_SYNTH = "Synthetic: 12 months, 5 sites, 20,000 lines"
SAMPLE_ORIGINAL = "Original sample: one house build, 37 lines"
UPLOAD = "Upload my own files"


@st.cache_data(show_spinner=False)
def synthetic() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = generate(lines=20000, seed=7)
    return d.prices, d.purchases


@st.cache_data(show_spinner=False)
def read_upload(data: bytes, name: str) -> pd.DataFrame:
    return load_table(io.BytesIO(data), name=name)


@st.cache_resource(show_spinner=False)
def _llm_for(fingerprint: str):
    from sheetauto.llm import get_llm

    try:
        return get_llm()
    except Exception:
        return None


def llm_client():
    """The configured LLM client, rebuilt whenever the LLM settings change (keyed by a hash, not the key)."""
    raw = "|".join(os.environ.get(k, "") for k in LLM_SETTINGS)
    return _llm_for(hashlib.sha256(raw.encode()).hexdigest())


@st.cache_data(show_spinner=False, max_entries=8)
def run(prices: pd.DataFrame, purchases: pd.DataFrame, roles: dict, tolerance: float, use_ai: bool):
    mapping = Mapping(prices=dict(roles["prices"]), purchases=dict(roles["purchases"]), source=roles["source"])
    llm = llm_client() if use_ai else None
    return analyze(prices, purchases, mapping, llm=llm, tolerance=tolerance)


@st.cache_data(show_spinner=False)
def detect_mapping(prices: pd.DataFrame, purchases: pd.DataFrame, use_ai: bool) -> dict:
    llm = llm_client() if use_ai else None
    if llm is not None:
        from sheetauto.ai import ai_mapping

        m = ai_mapping(llm, prices, purchases)
    else:
        m = rule_mapping(prices, purchases)
    return {"prices": m.prices, "purchases": m.purchases, "source": m.source, "notes": m.notes}


def report_bytes(result, kind: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"report.{kind}"
        (write_excel if kind == "xlsx" else write_html)(result, path)
        return path.read_bytes()


# Sidebar: the ledger's cloth binding
st.sidebar.html(lg.sidebar_label())
st.sidebar.html(lg.sidebar_heading("Data"))
source = st.sidebar.radio("Source", [SAMPLE_SYNTH, SAMPLE_ORIGINAL, UPLOAD], label_visibility="collapsed")
prices = purchases = None
try:
    if source == SAMPLE_SYNTH:
        prices, purchases = synthetic()
    elif source == SAMPLE_ORIGINAL:
        prices = load_table(ROOT / "data" / "sample" / "PriceBook.xlsx")
        purchases = load_table(ROOT / "data" / "sample" / "Purchases - Home B.xlsx")
    else:
        up_p = st.sidebar.file_uploader("Price book (.xlsx or .csv)", type=["xlsx", "xls", "csv"])
        up_u = st.sidebar.file_uploader("Purchase log (.xlsx or .csv)", type=["xlsx", "xls", "csv"])
        if up_p and up_u:
            prices = read_upload(up_p.getvalue(), up_p.name)
            purchases = read_upload(up_u.getvalue(), up_u.name)
except InputError as exc:
    st.sidebar.error(str(exc))

st.sidebar.html(lg.sidebar_heading("Settings"))
tolerance = st.sidebar.slider("Price tolerance", 0.0, 0.20, 0.05, 0.01, format="%.2f",
                              help="Billed prices within this fraction of the price book are accepted.")
unit = st.sidebar.selectbox("Amounts in", list(lg.UNITS), format_func=lg.UNITS.get,
                            help="The samples are in rupees. Pick plain numbers for files in another currency.")
ai_available = llm_client() is not None
use_ai = st.sidebar.toggle("AI column mapping and categories", value=ai_available, disabled=not ai_available,
                           help=None if ai_available else "No LLM key is configured on this server, so rules are used.")
if not ai_available:
    st.sidebar.caption("Running on rules only. Locally, set ANTHROPIC_API_KEY (or a Groq key) to turn on AI.")
st.sidebar.html(lg.sidebar_credit())

if prices is None or purchases is None:
    st.html(lg.header({"lines": 0, "sites": 0}).replace("0 LINES", "NO FILES YET"))
    st.info("Upload a price book and a purchase log in the sidebar, or pick a sample.")
    st.stop()

head_slot = st.empty()  # the header goes above the column mapping, but needs the analysed result
detected = detect_mapping(prices, purchases, use_ai)
found = sum(v is not None for v in detected["prices"].values()) + sum(v is not None for v in detected["purchases"].values())
by = detected["source"]
how = f"by AI ({by.split(':')[-1]})" if by.startswith("ai") else "by rules"
with st.expander(f"Columns matched {how}: {found} of {len(PRICE_ROLES) + len(PURCHASE_ROLES)} fields found",
                 expanded=source == UPLOAD, icon=":material/check:"):
    st.caption("Detected automatically. Change any column that looks wrong.")
    roles = {"prices": {}, "purchases": {}, "source": detected["source"]}
    cols = st.columns(2)
    for col, (table, frame, spec, label) in zip(cols, [("prices", prices, PRICE_ROLES, "Price book"),
                                                      ("purchases", purchases, PURCHASE_ROLES, "Purchase log")], strict=True):
        with col:
            st.markdown(f"**{label}**")
            options = ["(none)"] + [str(c) for c in frame.columns]
            for role, required in spec.items():
                current = detected[table].get(role)
                pick = st.selectbox(f"{role.replace('_', ' ')}{' (required)' if required else ''}", options,
                                    index=options.index(current) if current in options else 0,
                                    help=ROLE_HELP[role], key=f"{source}-{table}-{role}")
                roles[table][role] = None if pick == "(none)" else pick
                if pick != (current or "(none)"):
                    roles["source"] = detected["source"].split("+")[0] + "+user"
    for note in detected["notes"]:
        st.caption(note)

try:
    with st.spinner("Reconciling..."):
        result = run(prices, purchases, roles, tolerance, use_ai)
except MappingError as exc:
    st.error(str(exc))
    st.stop()

# Header, reconciliation statement, review stamp and figures
head_slot.html(lg.header(result.kpis))
run_html = lg.audit_run(result, unit)
if run_html:
    st.html(run_html)
st.html(lg.top_block(result, unit))

money_div, money_label = lg.table_scale(unit)
fmt_money = "%,.1f" if unit == "inr" else "%,.0f"


def money_cols(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c] / money_div
    return out


flagged = result.anomalies
tab_overview, tab_review, tab_drift, tab_quality, tab_download = st.tabs(
    ["Overview", f"Review queue · {len(flagged):,}", "Drift", "Data quality", "Download"])

with tab_overview:
    left, right = st.columns(2, gap="large")
    with left:
        cat = result.by_category.sort_values("spend")
        div, label = lg.chart_scale(cat["spend"], unit)
        top = cat.iloc[-1] if len(cat) else None
        st.html(lg.chart_title("Spend by category", f"{label}. " + (
            f"{top['category']} is {top['share']:.0%} of spend." if top is not None else "")))
        colors = [lg.GREEN if i == len(cat) - 1 else lg.INK for i in range(len(cat))]
        fig = go.Figure(go.Bar(x=cat["spend"] / div, y=cat["category"], orientation="h", marker_color=colors,
                               text=(cat["spend"] / div).map(("{:,.1f}" if div > 1 else "{:,.0f}").format), textposition="outside",
                               cliponaxis=False, hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
        fig.update_xaxes(range=[0, float((cat["spend"] / div).max()) * 1.14])
        st.plotly_chart(lg.style_figure(fig), width="stretch", config=lg.CHART_CONFIG, key="lg-hbar-cat")
    with right:
        if len(result.by_month):
            mon = result.by_month
            div, label = lg.chart_scale(mon["spend"], unit)
            avg = mon["spend"].mean()
            st.html(lg.chart_title("Spend by month",
                                   f"{label}. Dashed red line: the monthly average. Months above it are green."))
            colors = [lg.GREEN if v > avg else lg.INK for v in mon["spend"]]
            fig = go.Figure(go.Bar(x=mon["month"], y=mon["spend"] / div, marker_color=colors,
                                   hovertemplate="%{x|%b %Y}: %{y:,.2f}<extra></extra>"))
            fig.add_hline(y=avg / div, line_dash="dash", line_color=lg.RED, line_width=1.5,
                          annotation_text=f"monthly average {avg / div:,.2f}", annotation_position="top left",
                          annotation_font={"color": lg.RED, "family": lg.MONO, "size": 11})
            fig.update_xaxes(tickformat="%b", tickangle=0)
        else:
            items = result.by_item.head(15).sort_values("spend")
            div, label = lg.chart_scale(items["spend"], unit)
            st.html(lg.chart_title("Top items by spend", f"{label}. The 15 largest items in this file."))
            fig = go.Figure(go.Bar(x=items["spend"] / div, y=items["item"], orientation="h", marker_color=lg.INK,
                                   hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
        st.plotly_chart(lg.style_figure(fig), width="stretch", config=lg.CHART_CONFIG,
                        key="lg-hbar-items" if not len(result.by_month) else "lg-month")

    st.html(f'<p class="lg-say"><b>{result.kpis["items_for_80pct_spend"]} of {len(result.by_item)}</b> '
            "items make up 80% of spend.</p>")
    st.dataframe(money_cols(result.by_item.head(50), ["spend"]), hide_index=True, width="stretch",
                 column_config={"key": "Code", "item": "Item", "category": "Category", "lines": "Lines",
                                "quantity": st.column_config.NumberColumn("Quantity", format="%,d"),
                                "spend": st.column_config.NumberColumn("Spend" + money_label, format=fmt_money),
                                "share": st.column_config.ProgressColumn("Share", format="percent", min_value=0,
                                                                         max_value=float(result.by_item["share"].max() or 1)),
                                "cumulative_share": st.column_config.NumberColumn("Running total", format="percent")})
    if len(result.by_site):
        st.html('<p class="lg-h" style="margin-top:22px">By site</p>')
        st.dataframe(money_cols(result.by_site, ["spend", "overcharge"]), hide_index=True, width="stretch",
                     column_config={"site": "Site", "lines": st.column_config.NumberColumn("Lines", format="%,d"),
                                    "spend": st.column_config.NumberColumn("Spend" + money_label, format=fmt_money),
                                    "flagged_lines": st.column_config.NumberColumn("Flagged lines", format="%,d"),
                                    "overcharge": st.column_config.NumberColumn("Overcharge" + money_label,
                                                                                format=fmt_money)})

with tab_review:
    if flagged.empty:
        st.success("No lines need review.")
    else:
        counts = {code: int(flagged["flags"].str.contains(code, regex=False).sum()) for code in FLAGS}
        pick = st.segmented_control("Check", [c for c, n in counts.items() if n],
                                    format_func=lambda c: f"{FLAGS[c]} ({counts[c]})", selection_mode="single")
        view = flagged if not pick else flagged[flagged["flags"].str.contains(pick, regex=False)]
        show = [c for c in ["line_no", "date", "site", "key", "item", "quantity", "unit_price", "billed_price",
                            "spend", "flag_detail"] if c in view.columns and not view[c].isna().all()]
        st.dataframe(view[show].sort_values("spend", ascending=False), hide_index=True, width="stretch",
                     column_config={"line_no": st.column_config.NumberColumn("Line", format="%d"),
                                    "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                                    "site": "Site", "key": "Code", "item": "Item",
                                    "quantity": st.column_config.NumberColumn("Qty", format="%,d"),
                                    "unit_price": st.column_config.NumberColumn("Book price", format="%,.2f"),
                                    "billed_price": st.column_config.NumberColumn("Billed price", format="%,.2f"),
                                    "spend": st.column_config.NumberColumn("Spend", format="%,.0f"),
                                    "flag_detail": st.column_config.TextColumn("Why it was flagged", width="large")})

with tab_drift:
    if result.drift.empty:
        st.info("Drift needs dated purchases covering more than the 3 baseline months.")
    else:
        st.html(lg.chart_title("How order sizes shifted, month by month",
                               "Population Stability Index against the first 3 months. Below 0.10 stable, "
                               "0.10 to 0.25 watch, above 0.25 shifted."))
        heat = result.drift.pivot(index="group", columns="month", values="psi")
        fig = px.imshow(heat, color_continuous_scale=["#fbf9f1", "#e9d9a6", "#d98f6f", "#b3261e"], zmin=0, zmax=0.5,
                        aspect="auto", text_auto=".2f")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(side="top")
        st.plotly_chart(lg.style_figure(fig, height=520), width="stretch", config=lg.CHART_CONFIG)

with tab_quality:
    issues = pd.DataFrame([vars(i) for i in result.issues])
    if issues.empty:
        st.success("No data quality issues found.")
    else:
        st.dataframe(issues, hide_index=True, width="stretch",
                     column_config={"severity": "Severity", "table": "File", "check": "Check", "message": "Finding",
                                    "rows": st.column_config.NumberColumn("Rows", format="%,d")})
    if result.ai_errors:
        st.warning(f"AI categorisation fell back to rules for some items ({len(result.ai_errors)} errors).")

with tab_download:
    st.html(lg.chart_title("Take the audit with you",
                           "A formatted Excel workbook with native charts, the review queue and every line, "
                           "or a standalone HTML report."))
    c1, c2 = st.columns(2)
    c1.download_button("Excel workbook", report_bytes(result, "xlsx"), "spend_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch",
                       icon=":material/table:")
    c2.download_button("HTML report", report_bytes(result, "html"), "spend_report.html", "text/html",
                       width="stretch", icon=":material/description:")
