"""Streamlit front end: upload a price book and a purchase log (or use sample data), review, download."""

from __future__ import annotations

import hashlib
import io
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sheetauto.anomaly import FLAGS  # noqa: E402
from sheetauto.loader import InputError, load_table  # noqa: E402
from sheetauto.mapping import PRICE_ROLES, PURCHASE_ROLES, ROLE_HELP, Mapping, MappingError, rule_mapping  # noqa: E402
from sheetauto.pipeline import analyze  # noqa: E402
from sheetauto.report import kpi_rows, write_excel, write_html  # noqa: E402
from sheetauto.synth import generate  # noqa: E402

st.set_page_config(page_title="Spend Reconciliation", layout="wide")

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


# Sidebar
st.sidebar.header("Data")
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

st.sidebar.header("Settings")
tolerance = st.sidebar.slider("Price tolerance", 0.0, 0.20, 0.05, 0.01, format="%.2f",
                              help="Billed prices within this fraction of the price book are accepted.")
ai_available = llm_client() is not None
use_ai = st.sidebar.toggle("AI column mapping and categories", value=ai_available, disabled=not ai_available,
                           help=None if ai_available else "No LLM key is configured on this server, so rules are used.")
if not ai_available:
    st.sidebar.caption("Running on rules only. Locally, set ANTHROPIC_API_KEY (or a Groq key) to turn on AI.")

st.title("Spend reconciliation")
st.caption("Match purchases to the price book, find overcharges, unusual orders and duplicates, and track drift.")

if prices is None or purchases is None:
    st.info("Upload a price book and a purchase log in the sidebar, or pick a sample.")
    st.stop()

detected = detect_mapping(prices, purchases, use_ai)
with st.expander(f"Column mapping ({detected['source']})", expanded=source == UPLOAD):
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
    with st.spinner("Analysing..."):
        result = run(prices, purchases, roles, tolerance, use_ai)
except MappingError as exc:
    st.error(str(exc))
    st.stop()

# KPIs: numbers in a grid (large amounts shortened so they fit narrow screens), text facts below.


def compact(value: float) -> str:
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e5, "K")):
        if abs(value) >= size:
            scaled = value / size
            return f"{scaled:,.0f}{suffix}" if abs(scaled) >= 100 else f"{scaled:,.1f}{suffix}"
    return f"{value:,.0f}"


cards = kpi_rows(result)
numbers = [c for c in cards if c[2] != "text"][:8]
grid = st.columns(4)
for i, (label, value, kind) in enumerate(numbers):
    shown = compact(value) if kind == "money" else f"{value:,.0f}" if kind == "int" else f"{value:.1%}"
    grid[i % 4].metric(label, shown, help=f"{value:,.2f}" if kind == "money" else None)
st.caption("  |  ".join(f"{label}: {value}" for label, value, kind in cards if kind == "text"))

tab_overview, tab_review, tab_drift, tab_quality, tab_download = st.tabs(
    ["Overview", "Review queue", "Drift", "Data quality", "Download"])

with tab_overview:
    left, right = st.columns(2)
    with left:
        fig = px.bar(result.by_category.sort_values("spend"), x="spend", y="category", orientation="h",
                     title="Spend by category")
        fig.update_layout(height=420, margin={"l": 0, "r": 0, "t": 40, "b": 0}, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with right:
        if len(result.by_month):
            fig = px.bar(result.by_month, x="month", y="spend", title="Spend by month")
        else:
            top = result.by_item.head(15).sort_values("spend")
            fig = px.bar(top, x="spend", y="item", orientation="h", title="Top 15 items by spend")
        fig.update_layout(height=420, margin={"l": 0, "r": 0, "t": 40, "b": 0}, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    st.markdown(f"**{result.kpis['items_for_80pct_spend']} of {len(result.by_item)} items** make up 80% of spend.")
    st.dataframe(result.by_item.head(50), hide_index=True, width="stretch",
                 column_config={"spend": st.column_config.NumberColumn(format="%,.0f"),
                                "share": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                                "cumulative_share": st.column_config.NumberColumn(format="%.3f")})
    if len(result.by_site):
        st.subheader("By site")
        st.dataframe(result.by_site, hide_index=True, width="stretch")

with tab_review:
    flagged = result.anomalies
    if flagged.empty:
        st.success("No lines need review.")
    else:
        counts = {code: int(flagged["flags"].str.contains(code, regex=False).sum()) for code in FLAGS}
        pick = st.segmented_control("Check", [c for c, n in counts.items() if n],
                                    format_func=lambda c: f"{FLAGS[c]} ({counts[c]})", selection_mode="single")
        view = flagged if not pick else flagged[flagged["flags"].str.contains(pick, regex=False)]
        show = [c for c in ["line_no", "date", "site", "key", "item", "quantity", "unit_price", "billed_price",
                            "spend", "flags", "flag_detail"] if c in view.columns and not view[c].isna().all()]
        st.dataframe(view[show].sort_values("spend", ascending=False), hide_index=True, width="stretch",
                     column_config={"date": st.column_config.DateColumn(format="DD MMM YYYY"),
                                    "spend": st.column_config.NumberColumn(format="%,.0f"),
                                    "flag_detail": st.column_config.TextColumn(width="large")})

with tab_drift:
    if result.drift.empty:
        st.info("Drift needs dated purchases covering more than the 3 baseline months.")
    else:
        st.caption("Population Stability Index of order sizes per month against the first 3 months. "
                   "Below 0.10 stable, 0.10 to 0.25 watch, above 0.25 shifted.")
        heat = result.drift.pivot(index="group", columns="month", values="psi")
        fig = px.imshow(heat, color_continuous_scale=["#e8f5e9", "#fff3cd", "#f8d7da"], zmin=0, zmax=0.5,
                        aspect="auto", text_auto=".2f")
        fig.update_layout(height=520, margin={"l": 0, "r": 0, "t": 10, "b": 0}, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

with tab_quality:
    issues = pd.DataFrame([vars(i) for i in result.issues])
    if issues.empty:
        st.success("No data quality issues found.")
    else:
        st.dataframe(issues, hide_index=True, width="stretch")
    if result.ai_errors:
        st.warning(f"AI categorisation fell back to rules for some items ({len(result.ai_errors)} errors).")

with tab_download:
    st.write("Formatted Excel workbook with native charts, review queue and every line, or a standalone HTML report.")
    c1, c2 = st.columns(2)
    c1.download_button("Excel report", report_bytes(result, "xlsx"), "spend_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c2.download_button("HTML report", report_bytes(result, "html"), "spend_report.html", "text/html",
                       width="stretch")
