"""Ledger look for the Streamlit app: money formatting, the reconciliation statement and chart styling.

The theme colours and fonts live in .streamlit/config.toml. This module adds what the theme can't do:
the statement on ruled paper, the review stamp, the figures block, ledger-style tabs and Plotly styling.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from html import escape

import pandas as pd

INK, GREEN, RED, SOFT, FAINT, RULE, PAPER = "#1d2a3a", "#2f6b4f", "#b3261e", "#56606a", "#8a8f8a", "#cfdccf", "#fbf9f1"
MONO = "IBM Plex Mono, monospace"
COND = "IBM Plex Sans Condensed, sans-serif"

UNITS = {"inr": "Rupees (lakh, crore)", "plain": "Plain numbers"}


# ---------- money ----------

def money_parts(value: float, unit: str = "inr") -> tuple[str, str, str]:
    """(prefix, number, suffix), so the suffix can be set smaller. 4.54e8 -> ("₹", "45.37", "Cr")."""
    sign = "−" if value < 0 else ""
    a = abs(float(value))
    if unit == "inr":
        if a >= 1e7:
            return f"{sign}₹", f"{a / 1e7:,.2f}", "Cr"
        if a >= 1e5:
            return f"{sign}₹", f"{a / 1e5:,.1f}", "L"
        return f"{sign}₹", f"{a:,.0f}", ""
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= size:
            return sign, f"{a / size:,.2f}", suffix
    return sign, f"{a:,.0f}", ""


def money(value: float, unit: str = "inr") -> str:
    prefix, number, suffix = money_parts(value, unit)
    return f"{prefix}{number}" + (f" {suffix}" if suffix else "")


def table_scale(unit: str) -> tuple[float, str]:
    """Divisor and column suffix for money columns in tables: rupees are shown in lakh."""
    return (1e5, " (₹ lakh)") if unit == "inr" else (1.0, "")


def chart_scale(values: pd.Series, unit: str) -> tuple[float, str]:
    big = values.abs().max()
    if unit == "inr":
        return (1e7, "₹ crore") if big >= 1e7 else (1e5, "₹ lakh") if big >= 1e5 else (1.0, "₹")
    return (1e6, "millions") if big >= 1e6 else (1e3, "thousands") if big >= 1e3 else (1.0, "")


def _odo(number: str, key: str) -> str:
    """A number the page rolls into place digit by digit (plain text until the script takes over)."""
    return f'<span class="lg-odo" data-k="{key}" data-v="{escape(number)}">{escape(number)}</span>'


def _fig(value: float, unit: str, key: str = "") -> str:
    prefix, number, suffix = money_parts(value, unit)
    shown = _odo(number, key) if key else number
    return f"{escape(prefix)}{shown}" + (f"<small>{suffix}</small>" if suffix else "")


# ---------- page furniture (HTML blocks) ----------

CSS = """
<style>
.block-container{padding-top:4.25rem;max-width:1240px}  /* clears Streamlit Cloud's top bar */
[data-testid="stSidebar"]{box-shadow:inset -6px 0 8px -6px rgba(0,0,0,.35)}
.lg-label{border:1px solid rgba(233,228,210,.35);padding:12px 14px;margin:2px 0 6px}
.lg-label small{display:block;font:500 10.5px IBM Plex Mono,monospace;letter-spacing:2px;color:#a9b8a8}
.lg-label b{font:600 19px/1.2 IBM Plex Sans Condensed,sans-serif;color:#e9e4d2}
.lg-sh{font:500 10.5px IBM Plex Mono,monospace;letter-spacing:2px;color:#a9b8a8;margin:14px 0 -4px}
.lg-by{font-size:12px;color:#a9b8a8;border-top:1px solid rgba(233,228,210,.2);padding-top:12px;margin-top:10px}
.lg-by a{color:#e9e4d2}

.lg-head{display:flex;align-items:flex-end;justify-content:space-between;gap:30px;padding-bottom:18px;border-bottom:1px solid #cfdccf}
.lg-file{font:500 11px IBM Plex Mono,monospace;letter-spacing:2px;color:#2f6b4f;margin-bottom:6px}
.lg-head h1{font:600 clamp(32px,4vw,48px)/1 IBM Plex Sans Condensed,sans-serif!important;margin:0!important;padding:0!important;letter-spacing:-.4px;color:#1d2a3a}
.lg-head p{max-width:400px;color:#56606a;font-size:14px;margin:0}

.lg-top{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:34px;margin:4px 0 10px}
.lg-st{background:#fbf9f1;border:1px solid #cfdccf;position:relative;padding:20px 24px 16px 50px;
  background-image:repeating-linear-gradient(#fbf9f1 0 33px,#e3ebe1 33px 34px)}
.lg-st:before{content:"";position:absolute;top:0;bottom:0;left:32px;width:3px;border-left:1px solid #e2a9a2;border-right:1px solid #e2a9a2}
.lg-st h4{font:600 12px IBM Plex Mono,monospace!important;letter-spacing:2px;color:#56606a;margin:0 0 9px!important;padding:0!important}
.lg-row{display:flex;justify-content:space-between;align-items:baseline;gap:16px;min-height:34px;font-size:14.5px;
  opacity:0;animation:lg-fade .6s cubic-bezier(.2,.75,.2,1) forwards}
.lg-row:nth-of-type(2){animation-delay:.15s}.lg-row:nth-of-type(3){animation-delay:.3s}
.lg-row>span{color:#56606a}
.lg-row b{font:500 19px IBM Plex Mono,monospace;white-space:nowrap;color:#1d2a3a}
.lg-sum{border-top:1px solid #1d2a3a;margin-top:4px;padding-top:6px;position:relative}
.lg-sum:after{content:"";position:absolute;right:0;width:160px;bottom:-5px;border-bottom:3px double #1d2a3a;
  transform:scaleX(0);transform-origin:right;animation:lg-draw .7s .9s cubic-bezier(.2,.75,.2,1) forwards}
.lg-sum>span{color:#1d2a3a;font-weight:600}
.lg-sum b{font-size:24px}.lg-sum b.bad{color:#b3261e}.lg-sum b.ok{color:#2f6b4f}
.lg-note{font-size:12.5px;color:#7a7f7a;margin-top:12px;line-height:1.5}

.lg-side{display:flex;flex-direction:column;gap:18px}
.lg-stamp{align-self:flex-start;border:2.5px solid #b3261e;color:#b3261e;padding:10px 18px 8px;transform:rotate(-3deg);
  font:600 13px IBM Plex Mono,monospace;letter-spacing:2px;background:rgba(246,227,223,.35);
  opacity:0;animation:lg-stamp .42s 1.1s cubic-bezier(.5,0,.75,0) forwards}
.lg-stamp.ok{border-color:#2f6b4f;color:#2f6b4f;background:rgba(229,239,233,.5)}
.lg-stamp b{display:block;font:600 40px/1 IBM Plex Sans Condensed,sans-serif;letter-spacing:0}
.lg-facts{display:grid;grid-template-columns:1fr 1fr;border-top:2px solid #1d2a3a}
.lg-facts div{padding:10px 12px 10px 0;border-bottom:1px solid #cfdccf;opacity:0;animation:lg-fade .6s .5s forwards}
.lg-facts div:nth-child(even){padding-left:14px;border-left:1px solid #cfdccf}
.lg-facts b{display:block;font:500 22px IBM Plex Mono,monospace;color:#1d2a3a}
.lg-facts b small,.lg-row b small{font-size:.7em;margin-left:3px}
.lg-facts div>span{font-size:12.5px;color:#56606a}

[role="tablist"]:has([data-testid="stTab"]){gap:4px;border-bottom:2px solid #2f6b4f;box-shadow:none}
[data-testid="stTab"]{padding:7px 16px 6px!important;background:#e8e4d4;border:1px solid #cfdccf;border-bottom:0;
  transition:background .25s,color .25s}
[data-testid="stTab"] p{font-size:13.5px!important;color:#56606a}
[data-testid="stTab"]:hover{background:#efe9da}
[data-testid="stTab"][aria-selected="true"]{background:#2f6b4f;border-color:#2f6b4f}
[data-testid="stTab"][aria-selected="true"] p{color:#fff}
[data-testid="stTab"] .react-aria-SelectionIndicator{display:none}
[data-testid="stTabPanel"]{background:#fbf9f1;border:1px solid #cfdccf;border-top:0;padding:22px 24px 26px!important;
  animation:lg-turn .55s cubic-bezier(.2,.75,.2,1)}
[data-testid="stExpander"] details{background:#fbf9f1}

.lg-h{font:600 18px IBM Plex Sans Condensed,sans-serif;color:#1d2a3a;margin:0}
.lg-cap{font-size:12.5px;color:#7a7f7a;margin:2px 0 4px}
.lg-say{font-size:15px;margin:18px 0 8px}.lg-say b{font:500 15px IBM Plex Mono,monospace;color:#2f6b4f}

@keyframes lg-fade{to{opacity:1}}
@keyframes lg-turn{from{opacity:0;transform:perspective(1400px) translateX(46px) rotateY(-9deg)}to{opacity:1;transform:none}}@keyframes lg-draw{to{transform:scaleX(1)}}
@keyframes lg-stamp{0%{opacity:0;transform:rotate(-9deg) scale(2.6)}70%{opacity:1}100%{opacity:1;transform:rotate(-3deg) scale(1)}}
@media (prefers-reduced-motion:reduce){.lg-row,.lg-facts div,.lg-stamp,[data-testid="stTabPanel"]{animation:none;opacity:1}.lg-sum:after{animation:none;transform:none}}
@media (max-width:760px){
  .block-container{padding-top:4.5rem}
  .lg-head{flex-direction:column;align-items:flex-start;gap:10px}
  .lg-top{grid-template-columns:minmax(0,1fr);gap:22px}
  .lg-st{padding:18px 14px 14px 38px}.lg-st:before{left:22px}
  .lg-st{background-image:none}.lg-row{font-size:12.5px;padding:6px 0;border-bottom:1px solid #e3ebe1}.lg-row b{font-size:15px}.lg-sum b{font-size:20px}
  [data-testid="stTabPanel"]{padding:16px 10px!important}
}
</style>
"""


def sidebar_label() -> str:
    return '<div class="lg-label"><small>AUDIT FILE</small><b>Spend reconciliation</b></div>'


def sidebar_heading(text: str) -> str:
    return f'<div class="lg-sh">{escape(text.upper())}</div>'


def sidebar_credit() -> str:
    return ('<div class="lg-by">Built by Manav Gandhi · '
            '<a href="https://github.com/Lauv24/SpreadSheet-Automation">Code</a> · '
            '<a href="https://manavhdgandhi.vercel.app">Portfolio</a></div>')


def header(kpis: dict) -> str:
    bits = []
    if pd.notna(kpis.get("first_date")) and pd.notna(kpis.get("last_date")):
        first, last = pd.Timestamp(kpis["first_date"]), pd.Timestamp(kpis["last_date"])
        bits.append(f"{first:%b %Y}" if (first.year, first.month) == (last.year, last.month)
                    else f"{first:%b %Y} to {last:%b %Y}")
    if int(kpis.get("sites") or 0):
        bits.append(f"{int(kpis['sites'])} site" + ("s" if int(kpis["sites"]) != 1 else ""))
    bits.append(f"{int(kpis['lines']):,} lines")
    return ('<div class="lg-head"><div>'
            f'<div class="lg-file">{escape(" · ".join(bits).upper())}</div><h1>Spend reconciliation</h1></div>'
            '<p>Every purchase line is checked against the price book. Where the bill and the book disagree, '
            'the difference is entered here and the line goes to review.</p></div>')


def statement(result, unit: str) -> str:
    lines, k = result.lines, result.kpis
    matched = lines[lines["unit_price"].notna()]
    unmatched = lines[lines["unit_price"].isna()]
    n_unmatched, unmatched_spend = len(unmatched), float(unmatched["spend"].fillna(0).sum())
    unmatched_note = (f"{n_unmatched:,} line{'s' if n_unmatched != 1 else ''} ({money(unmatched_spend, unit)}) "
                      "had no price-book match and are listed under Data quality."
                      if n_unmatched else "Every line matched a price-book item.")

    if lines["billed_price"].notna().any():
        billed = float(matched["spend"].sum())
        book = float(matched["expected_spend"].sum())
        diff = billed - book
        over = float(k["overcharge"])
        under = float(-matched.loc[matched["overcharge"] < 0, "overcharge"].sum())
        sign = "+" if diff > 0 else ""
        rows = [("Billed on lines matched to the price book", _fig(billed, unit, "billed")),
                ("Same lines at price-book rates", _fig(book, unit, "book"))]
        total = ("Difference", f"{sign}{_fig(diff, unit, 'diff')}", "bad" if diff > 0 else "ok")
        note = (f"Billed above the book: {money(over, unit)}. Below the book: {money(under, unit)}. "
                + unmatched_note)
    else:
        rows = [("Purchase lines valued at price-book rates", _fig(float(k["total_spend"]), unit, "valued"))]
        total = ("Total spend", _fig(float(k["total_spend"]), unit, "total"), "ok")
        note = ("This purchase log has no billed prices, so there is no bill to check against the book. "
                "Lines are still checked for unknown items, unusual quantities and duplicates. " + unmatched_note)

    body = "".join(f'<div class="lg-row"><span>{escape(label)}</span><b>{value}</b></div>' for label, value in rows)
    body += f'<div class="lg-row lg-sum"><span>{total[0]}</span><b class="{total[2]}">{total[1]}</b></div>'
    return f'<div class="lg-st"><h4>RECONCILIATION STATEMENT</h4>{body}<div class="lg-note">{escape(note)}</div></div>'


def stamp_and_facts(result, unit: str) -> str:
    k = result.kpis
    flagged = int(k["flagged_lines"] or 0)
    stamp = (f'<div class="lg-stamp"><b>{_odo(f"{flagged:,}", "flagged")}</b>LINE{"S" if flagged != 1 else ""} TO REVIEW</div>' if flagged
             else '<div class="lg-stamp ok"><b>0</b>NOTHING TO REVIEW</div>')
    match = f"{float(k['match_rate']) * 100:.1f}"
    facts = [(_fig(float(k["total_spend"]), unit, "spend"), "total spend, all lines"),
             (_fig(float(k["flagged_spend"]), unit, "fspend"), "spend on flagged lines"),
             (f"{_odo(str(int(k['items_for_80pct_spend'])), 'items')} <small>of {len(result.by_item)}</small>",
              "items make 80% of spend"),
             (f"{_odo(match, 'match')}%", "lines matched to the book")]
    cells = "".join(f"<div><b>{value}</b><span>{escape(label)}</span></div>" for value, label in facts)
    return f'<div class="lg-side">{stamp}<div class="lg-facts">{cells}</div></div>'


def top_block(result, unit: str) -> str:
    return f'<div class="lg-top">{statement(result, unit)}{stamp_and_facts(result, unit)}</div>'


def chart_title(title: str, caption: str) -> str:
    return f'<p class="lg-h">{escape(title)}</p><p class="lg-cap">{escape(caption)}</p>'


# ---------- charts ----------

def style_figure(fig, height: int = 420):
    fig.update_layout(
        height=height, margin={"l": 0, "r": 8, "t": 6, "b": 0}, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": MONO, "size": 11, "color": SOFT},
        hoverlabel={"font": {"family": MONO}, "bgcolor": PAPER, "bordercolor": RULE},
        xaxis={"title": None, "gridcolor": RULE, "zeroline": False, "linecolor": RULE},
        yaxis={"title": None, "gridcolor": RULE, "zeroline": False, "linecolor": RULE},
        bargap=0.32,
    )
    return fig


CHART_CONFIG = {"displayModeBar": False}

# ---------- the audit run: a sample of real lines checked on screen ----------

AUDIT_FLAGS = ["price_variance", "quantity_spike", "duplicate_line", "unknown_item", "non_positive_quantity"]


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def _text(v) -> str:
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def _why(code: str, row: pd.Series) -> str:
    detail = _text(row.get("flag_detail"))
    if code == "price_variance":
        pct = float(row["billed_price"]) / float(row["unit_price"]) - 1
        return f"billed {abs(pct):.1%} {'above' if pct > 0 else 'below'} the book"
    if code == "quantity_spike":
        usual = re.search(r"vs usual ([\d.e+]+)", detail)
        if usual and float(usual.group(1)) > 0:
            u = float(usual.group(1))
            return f"{float(row['quantity']) / u:,.0f}× the usual order of {u:,.0f}"
        return "far above the usual order"
    if code == "duplicate_line":
        first = re.search(r"repeats line (\d+)", detail)
        return f"repeats line {first.group(1)}" if first else "repeats an earlier line"
    if code == "unknown_item":
        return f"code {_text(row.get('key'))} is not in the book"
    return "quantity is zero or negative"


def audit_sample(lines: pd.DataFrame, size: int = 8) -> list[dict]:
    """Up to `size` real lines: one per kind of problem found (at most half), the rest clean, interleaved."""
    flagged: list[tuple[str, pd.Series]] = []
    for code in AUDIT_FLAGS:
        hit = lines[lines["flags"].str.contains(code, regex=False)]
        if hit.empty:
            continue
        solo = hit[hit["flag_count"] == 1]
        hit = (solo if len(solo) else hit).sort_values("spend", ascending=False, na_position="last")
        flagged.append((code, hit.iloc[min(1, len(hit) - 1)]))
        if len(flagged) == size // 2:
            break
    clean = lines[lines["flag_count"] == 0]
    n_clean = min(len(clean), size - len(flagged))
    clean_rows = [("", r) for _, r in clean.sample(n_clean, random_state=2).iterrows()] if n_clean else []

    picked = []
    for i in range(max(len(clean_rows), len(flagged))):
        picked += clean_rows[i:i + 1] + flagged[i:i + 1]

    out = []
    for code, row in picked:
        billed, book, qty = _num(row.get("billed_price")), _num(row.get("unit_price")), _num(row.get("quantity"))
        date = row.get("date")
        over = qty * (billed - book) if code == "price_variance" and billed and book and qty and billed > book else 0.0
        out.append({"line": int(row["line_no"]), "date": "" if pd.isna(date) else f"{pd.Timestamp(date):%d %b}",
                    "site": _text(row.get("site")), "item": _text(row.get("item")) or _text(row.get("key")),
                    "qty": qty, "billed": billed, "book": book, "flag": code,
                    "why": _why(code, row) if code else "", "over": round(over, 2)})
    return out


def audit_run(result, unit: str) -> str:
    sample = audit_sample(result.lines)
    if not sample:
        return ""
    cfg = {"unit": unit, "lines": sample, "date": any(s["date"] for s in sample),
           "site": any(s["site"] for s in sample), "billed": any(s["billed"] is not None for s in sample)}
    sig = hashlib.sha1(json.dumps(sample, sort_keys=True).encode()).hexdigest()[:12]
    n_flag = sum(1 for s in sample if s["flag"])
    heads = ["LINE"] + (["DATE"] if cfg["date"] else []) + (["SITE"] if cfg["site"] else []) + ["ITEM"]
    th = "".join(f'<th class="{"hp" if h in ("DATE", "SITE") else ""}">{h}</th>' for h in heads)
    th += '<th class="n">QTY</th>' + ('<th class="n">BILLED</th>' if cfg["billed"] else "") + '<th class="n">BOOK</th><th class="v">CHECK</th>'
    stamp = (f'<div class="lg-rstamp"><b>{n_flag}</b>LINE{"S" if n_flag != 1 else ""} TO REVIEW</div>' if n_flag
             else '<div class="lg-rstamp ok"><b>0</b>NOTHING TO REVIEW</div>')
    over = ('<div class="lg-tot red lg-over"><span>OVERCHARGED IN THIS SAMPLE</span><b>'
            f'{"₹" if unit == "inr" else ""}0</b></div>') if cfg["billed"] else ""
    total = int(result.kpis["lines"])
    return (f'<section class="lg-run" data-sig="{sig}" data-lines="{escape(json.dumps(cfg))}">'
            f'<div class="lg-run-top"><h4>AUDIT RUN · {len(sample)} OF {total:,} LINES</h4>'
            '<div class="lg-live"><i></i><span>READY</span></div><button class="lg-replay" type="button">RUN AGAIN</button></div>'
            f'<div class="lg-sheet"><div class="lg-scan"></div><table><thead><tr>{th}</tr></thead><tbody></tbody></table></div>'
            f'<div class="lg-run-foot"><div class="lg-cap">{len(sample)} real lines from this file, picked to show each '
            'check. The full run checks every line the same way.</div>'
            f'<div class="lg-tot lg-flagged"><span>FLAGGED</span><b>0</b></div>{over}</div>{stamp}</section>')


# Motion layer. One script for the whole page, rendered once with st.html(..., unsafe_allow_javascript=True).
# It watches the page for ledger blocks and charts as Streamlit draws them, so reruns need no extra calls.
# Everything respects prefers-reduced-motion, and nothing is hidden unless this script is running.
MOTION = r"""
<style>
.stElementContainer:has(.lg-boot){display:none}
/* sidebar: a stitched spine sews itself down the cloth */
[data-testid="stSidebarContent"]{position:relative}
[data-testid="stSidebarContent"]:after{content:"";position:absolute;right:9px;top:0;bottom:0;width:2px;pointer-events:none;
  background:repeating-linear-gradient(#a9b8a8 0 8px,transparent 8px 16px);opacity:.4;transform:scaleY(0);transform-origin:top;
  animation:lg-sew 1.6s .2s cubic-bezier(.2,.75,.2,1) forwards}
.lg-label{animation:lg-rise .8s .3s cubic-bezier(.2,.75,.2,1) both}
/* the page margin: a red rule that fills as you scroll */
.lg-margin{position:fixed;top:0;bottom:0;width:4px;z-index:99;pointer-events:none}
.lg-margin:before,.lg-margin:after{content:"";position:absolute;top:0;width:1px;height:100%;background:#e2a9a2;opacity:.35}
.lg-margin:after{left:3px}
.lg-margin i{position:absolute;left:0;top:0;width:4px;height:100%;background:#b3261e;transform:scaleY(0);transform-origin:top;will-change:transform}
/* header: title letters spring up; the kicker types itself */
.lg-head h1 .lt{display:inline-block;opacity:0;transform:translateY(.55em) rotate(6deg);animation:lg-letter .7s cubic-bezier(.3,1.6,.5,1) forwards}
.lg-file .caret{display:inline-block;width:7px;height:12px;background:#2f6b4f;vertical-align:-1px;margin-left:2px;animation:lg-blink .8s steps(1) infinite}
.lg-head:after{content:"";display:block}
/* blocks wait off-stage until they scroll into view */
html.lg-js .lg-top:not(.lg-seen) .lg-row,html.lg-js .lg-top:not(.lg-seen) .lg-sum:after,html.lg-js .lg-top:not(.lg-seen) .lg-stamp,
html.lg-js .lg-top:not(.lg-seen) .lg-facts div{animation-play-state:paused}
html.lg-js .lg-top,html.lg-js .lg-run{transition:opacity .9s cubic-bezier(.2,.75,.2,1),transform .9s cubic-bezier(.2,.75,.2,1)}
html.lg-js .lg-top:not(.lg-seen),html.lg-js .lg-run:not(.lg-seen){opacity:0;transform:translateY(36px)}
/* rolling numbers */
.lg-odo.on{display:inline-flex;overflow:hidden;height:1.2em;line-height:1.2em;vertical-align:bottom}
.lg-odo .d{display:inline-block;transition:transform 1.4s cubic-bezier(.2,.75,.2,1);will-change:transform}
.lg-odo .d span{display:block;height:1.2em}
/* statement: tilts toward the cursor, with a sheen */
.lg-top{perspective:1200px}
.lg-st{transition:transform .5s cubic-bezier(.2,.75,.2,1);box-shadow:0 10px 30px -20px rgba(29,42,58,.4);overflow:hidden}
.lg-st.tilting{transition:transform .12s linear;will-change:transform}
.lg-sheen{position:absolute;left:0;top:0;width:640px;height:640px;margin:-320px 0 0 -320px;pointer-events:none;opacity:0;transition:opacity .4s;
  background:radial-gradient(circle,rgba(255,255,255,.55),rgba(255,255,255,0) 60%);will-change:transform}
.lg-st.tilting .lg-sheen{opacity:1}
.lg-row{position:relative}
.lg-row:hover:before{content:"";position:absolute;left:-16px;right:-10px;top:3px;bottom:1px;background:rgba(47,107,79,.08);border-left:2px solid #2f6b4f}
.lg-stamp{cursor:default;transition:transform .35s cubic-bezier(.3,1.6,.5,1)}
.lg-stamp:hover{transform:rotate(-1deg) scale(1.06)!important}
.lg-top.lg-seen .lg-side{animation:lg-jolt .35s 1.48s}
.lg-facts div{transition:background .3s}.lg-facts div:hover{background:rgba(47,107,79,.06)}
/* tabs lift like ledger dividers */
[data-testid="stTab"]{transition:transform .3s cubic-bezier(.3,1.6,.5,1),background .25s,color .25s!important;transform-origin:bottom}
[data-testid="stTab"]:hover{transform:translateY(-3px)}
[data-testid="stTab"][aria-selected="true"]{transform:translateY(-2px)}
/* charts: bars grow from the axis one after another; labels and the average line follow */
html.lg-js [data-testid="stPlotlyChart"] .barlayer .point path{transform-box:fill-box;transform-origin:bottom;transition:transform 1s cubic-bezier(.2,.75,.2,1),filter .2s}
html.lg-js [class*="st-key-lg-hbar"] [data-testid="stPlotlyChart"] .barlayer .point path{transform-origin:left}
html.lg-js [data-testid="stPlotlyChart"]:not(.lg-seen) .barlayer .point path{transform:scaleY(0)}
html.lg-js [class*="st-key-lg-hbar"] [data-testid="stPlotlyChart"]:not(.lg-seen) .barlayer .point path{transform:scaleX(0)}
html.lg-js [data-testid="stPlotlyChart"] .barlayer .point text{transition:opacity .5s .9s}
html.lg-js [data-testid="stPlotlyChart"]:not(.lg-seen) .barlayer .point text{opacity:0}
[data-testid="stPlotlyChart"] .barlayer .point path:hover{filter:brightness(1.4)}
html.lg-js [data-testid="stPlotlyChart"] .shapelayer,html.lg-js [data-testid="stPlotlyChart"] .annotation{transition:clip-path 1.2s 1s cubic-bezier(.2,.75,.2,1),opacity .6s 1.6s}
html.lg-js [data-testid="stPlotlyChart"]:not(.lg-seen) .shapelayer{clip-path:inset(0 100% 0 0)}
html.lg-js [data-testid="stPlotlyChart"]:not(.lg-seen) .annotation{opacity:0}
html.lg-js [data-testid="stPlotlyChart"] .heatmaplayer{transition:opacity 1s .2s,clip-path 1.2s cubic-bezier(.2,.75,.2,1)}
html.lg-js [data-testid="stPlotlyChart"]:not(.lg-seen) .heatmaplayer{opacity:0;clip-path:inset(0 0 100% 0)}
__DELAYS__
/* the audit run */
.lg-run{margin:22px 0 30px;background:#fbf9f1;border:1px solid #cfdccf;position:relative;overflow:hidden;box-shadow:0 18px 40px -24px rgba(29,42,58,.35)}
.lg-run-top{display:flex;align-items:center;gap:16px;padding:14px 22px 12px 58px;border-bottom:2px solid #1d2a3a}
.lg-run-top h4{font:600 12px IBM Plex Mono,monospace!important;letter-spacing:2px;margin:0!important;padding:0!important;color:#56606a}
.lg-live{display:flex;align-items:center;gap:7px;font:500 11px IBM Plex Mono,monospace;color:#2f6b4f;letter-spacing:1px}
.lg-live i{width:7px;height:7px;border-radius:50%;background:#2f6b4f;animation:lg-pulse 1.2s infinite}
.lg-live.done{color:#56606a}.lg-live.done i{animation:none;background:#8a8f8a}
.lg-replay{margin-left:auto;border:1px solid #1d2a3a;background:transparent;font:500 12px IBM Plex Mono,monospace;letter-spacing:1px;padding:6px 12px;cursor:pointer;
  color:#1d2a3a;transition:background .25s,color .25s,transform .25s cubic-bezier(.3,1.6,.5,1)}
.lg-replay:hover{background:#1d2a3a;color:#fbf9f1;transform:translateY(-1px)}
.lg-sheet{position:relative;padding-left:58px}
.lg-sheet:before{content:"";position:absolute;top:0;bottom:0;left:38px;width:3px;border-left:1px solid #e2a9a2;border-right:1px solid #e2a9a2}
.lg-sheet table{width:100%;border-collapse:collapse;font:13.5px IBM Plex Mono,monospace;position:relative;border:0;margin:0}
.lg-sheet th{text-align:left;font:500 10.5px IBM Plex Mono,monospace;letter-spacing:1.3px;color:#8a8f8a;padding:10px 10px 8px;border:0;border-bottom:1px solid #cfdccf;background:none}
.lg-sheet th.n,.lg-sheet td.n{text-align:right}
.lg-sheet td{padding:0 10px;height:44px;border:0;border-bottom:1px solid #e3ebe1;white-space:nowrap;position:relative;color:#1d2a3a;background:none}
.lg-sheet td.it{font-family:IBM Plex Sans,sans-serif;font-size:14px;white-space:normal}
.lg-sheet tr{opacity:0}.lg-sheet tr.in{opacity:1}
.lg-sheet tr.in td.t{clip-path:inset(0 100% 0 0);animation:lg-type .5s steps(18) forwards}
.lg-sheet tr.in td.t:nth-child(2){animation-delay:.04s}.lg-sheet tr.in td.t:nth-child(3){animation-delay:.08s}
.lg-sheet tr.in td.t:nth-child(4){animation-delay:.12s}.lg-sheet tr.in td.t:nth-child(5){animation-delay:.16s}.lg-sheet tr.in td.t:nth-child(6){animation-delay:.2s}
.lg-sheet tr.fast td.t{animation:none;clip-path:none}
.lg-sheet td.bk{color:#8a8f8a}
.lg-sheet td.bk b{display:inline-block;font-weight:400;opacity:0;transform:translateY(-70%) rotateX(80deg)}
.lg-sheet tr.checked td.bk b{animation:lg-flip .45s cubic-bezier(.3,1.6,.5,1) forwards}
.lg-sheet tr.fast td.bk b{animation:none;opacity:1;transform:none}
.lg-sheet .v{width:230px}
.lg-sheet .why{font:italic 13px IBM Plex Sans,sans-serif;opacity:0;transform:translateX(-8px);display:inline-block;transition:all .4s cubic-bezier(.2,.75,.2,1);margin-left:30px}
.lg-sheet tr.judged .why{opacity:1;transform:none}
.lg-sheet tr.bad .why{color:#b3261e}.lg-sheet tr.good .why{color:#2f6b4f}
.lg-sheet tr.bad{background:linear-gradient(90deg,rgba(246,227,223,.6),transparent 70%)}
.lg-sheet tr.dup td:not(.v){color:#8a8f8a}
.lg-pen{fill:none;stroke-linecap:round;stroke-linejoin:round}
.lg-pen.red{stroke:#b3261e;stroke-width:2.2}.lg-pen.green{stroke:#2f6b4f;stroke-width:2.6}
.lg-scan{position:absolute;left:58px;right:0;height:44px;pointer-events:none;opacity:0;z-index:1;will-change:transform,opacity;
  background:linear-gradient(90deg,transparent,rgba(47,107,79,.12) 40%,rgba(47,107,79,.2) 60%,transparent);
  border-top:1px solid rgba(47,107,79,.4);border-bottom:1px solid rgba(47,107,79,.4)}
.lg-strike{position:absolute;height:2px;background:#b3261e;transform-origin:left;transition:transform .5s cubic-bezier(.4,0,.2,1);z-index:2}
.lg-flyer{will-change:transform,opacity;position:fixed;left:0;top:0;z-index:1000;font:600 14px IBM Plex Mono,monospace;color:#b3261e;background:#f6e3df;border:1px solid #b3261e;padding:2px 8px;pointer-events:none;white-space:nowrap}
.lg-run-foot{display:flex;justify-content:flex-end;gap:34px;align-items:center;padding:14px 22px 16px 58px;border-top:2px solid #1d2a3a;min-height:76px}
.lg-cap{font-size:12.5px;color:#8a8f8a;margin-right:auto;transition:opacity .3s;max-width:420px}
.lg-run.stamped .lg-cap{opacity:0}
.lg-tot{text-align:right}
.lg-tot span{display:block;font:500 10.5px IBM Plex Mono,monospace;letter-spacing:1.5px;color:#56606a}
.lg-tot b{font:500 24px IBM Plex Mono,monospace;color:#1d2a3a;display:inline-block;transition:transform .3s cubic-bezier(.3,1.6,.5,1),color .3s}
.lg-tot b.hit{transform:scale(1.18);color:#b3261e}
.lg-tot.red b{color:#b3261e}
.lg-rstamp{will-change:transform,opacity;position:absolute;left:52px;bottom:10px;border:3px solid #b3261e;color:#b3261e;padding:10px 20px 8px;font:600 14px IBM Plex Mono,monospace;letter-spacing:2px;
  background:rgba(246,227,223,.55);transform:rotate(-8deg) scale(3);opacity:0;pointer-events:none;z-index:4}
.lg-rstamp.ok{border-color:#2f6b4f;color:#2f6b4f;background:rgba(229,239,233,.6)}
.lg-rstamp b{display:block;font:600 46px/1 IBM Plex Sans Condensed,sans-serif;letter-spacing:0}
.lg-rstamp.slam{animation:lg-slam .42s cubic-bezier(.5,0,.75,0) forwards}
.lg-rstamp.shown{opacity:1;transform:rotate(-6deg)}
.lg-run.jolt{animation:lg-jolt .35s .38s}
.lg-run.lg-seen{will-change:transform}  /* own layer from the start, so the stamp's jolt never repaints the sheet */
.lg-ink{will-change:transform,opacity;position:absolute;border-radius:50%;background:#b3261e;pointer-events:none;z-index:3}
@keyframes lg-sew{to{transform:scaleY(1)}}
@keyframes lg-rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes lg-letter{to{opacity:1;transform:none}}
@keyframes lg-blink{50%{opacity:0}}
@keyframes lg-type{to{clip-path:inset(0 0 0 0)}}
@keyframes lg-flip{to{opacity:1;transform:none}}
@keyframes lg-pulse{50%{opacity:.25;transform:scale(.7)}}
@keyframes lg-slam{0%{opacity:0;transform:rotate(-8deg) scale(3)}70%{opacity:1}100%{opacity:1;transform:rotate(-6deg) scale(1)}}
@keyframes lg-jolt{0%,100%{transform:none}25%{transform:translate(2px,3px) rotate(.25deg)}50%{transform:translate(-2px,-1px)}75%{transform:translate(1px,1px)}}
@media (max-width:760px){
  .lg-margin{display:none}
  .lg-run-top{padding-left:16px;gap:10px;flex-wrap:wrap}.lg-sheet{padding-left:0}.lg-sheet:before{display:none}.lg-scan{left:0}
  .lg-sheet .hp{display:none}.lg-sheet td{height:52px;padding:0 6px}.lg-sheet td.it{font-size:13px}.lg-sheet .v{width:auto}.lg-sheet .why{display:none}
  .lg-run-foot{flex-direction:column;align-items:flex-end;padding:12px 16px 14px 20px;gap:10px;min-height:150px}.lg-cap{display:none}
  .lg-rstamp{left:14px;top:auto;bottom:auto;margin-top:-148px;padding:7px 11px 5px;font-size:10.5px}.lg-rstamp b{font-size:28px}
  .lg-run-foot{padding-left:150px}
}
@media (prefers-reduced-motion:reduce){
  .lg-run *,.lg-label,.lg-head h1 .lt,[data-testid="stSidebarContent"]:after{animation-duration:.01ms!important;animation-delay:0s!important;transition-duration:.01ms!important}
  html.lg-js .lg-top,html.lg-js .lg-run{transition:none}
}
</style>
<span class="lg-boot"></span>
<script>
(function () {
  const V = "4";
  if (window.__lg && window.__lg.v === V) { window.__lg.scan(); return; }
  if (window.__lg) window.__lg.stop();
  const R = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const root = document.documentElement;
  root.classList.add("lg-js");
  const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const raf2 = f => requestAnimationFrame(() => requestAnimationFrame(f));
  const prev = window.__lgPrev || (window.__lgPrev = {});

  /* ---------- the red margin that fills as you scroll ---------- */
  let margin = document.querySelector(".lg-margin");
  if (!margin) { margin = document.createElement("div"); margin.className = "lg-margin"; margin.innerHTML = "<i></i>"; document.body.appendChild(margin); }
  const bar = margin.firstChild;
  let scroller = null, maxScroll = 0, ticking = false;
  function measure() {            // layout reads: only on resize and when Streamlit adds content
    const main = document.querySelector('[data-testid="stMain"]') || document.querySelector(".block-container");
    if (main) margin.style.left = (main.getBoundingClientRect().left + 14) + "px";
    if (!scroller || !scroller.isConnected) {
      let s = document.querySelector(".block-container");
      while (s && s.parentElement && s.scrollHeight <= s.clientHeight) s = s.parentElement;
      scroller = s;
    }
    if (scroller) { maxScroll = scroller.scrollHeight - scroller.clientHeight; paint(); }
  }
  function paint() {
    ticking = false;
    if (!scroller) return;
    maxScroll = scroller.scrollHeight - scroller.clientHeight;  // read at frame start, before any write
    bar.style.transform = `scaleY(${maxScroll > 0 ? Math.min(1, scroller.scrollTop / maxScroll) : 0})`;
  }
  const onScroll = e => {
    const t = e.target === document ? document.scrollingElement : e.target;
    if (t !== scroller) { if (!(t && t.querySelector && t.querySelector(".block-container"))) return; scroller = t; maxScroll = t.scrollHeight - t.clientHeight; }
    tiltRect = null;
    if (!ticking) { ticking = true; requestAnimationFrame(paint); }
  };
  document.addEventListener("scroll", onScroll, {capture: true, passive: true});
  const onResize = () => { tiltRect = null; measure(); };
  window.addEventListener("resize", onResize, {passive: true});

  /* ---------- header ---------- */
  async function head(h) {
    const kick = h.querySelector(".lg-file"), h1 = h.querySelector("h1");
    if (h1 && !sessionStorage.getItem("lg-intro")) {
      sessionStorage.setItem("lg-intro", "1");
      h1.innerHTML = [...h1.textContent].map((c, i) =>
        `<span class="lt" style="animation-delay:${(.2 + i * .028).toFixed(3)}s">${c === " " ? "&nbsp;" : esc(c)}</span>`).join("");
    }
    if (!kick) return;
    const t = kick.textContent;
    if (R || window.__lgKick === t) return;
    window.__lgKick = t;
    for (let i = 0; i <= t.length; i++) {
      if (!kick.isConnected) return;
      kick.innerHTML = esc(t.slice(0, i)) + '<span class="caret"></span>';
      await new Promise(r => setTimeout(r, 22));
    }
    setTimeout(() => { if (kick.isConnected) kick.textContent = t; }, 1600);
  }

  /* ---------- rolling numbers: from 0 the first time, from the old value after a change ---------- */
  function odo(o) {
    const v = o.dataset.v, k = o.dataset.k, was = prev[k];
    prev[k] = v;
    if (R || was === v) return;
    const old = was && was.length === v.length ? was : null;
    o.setAttribute("aria-label", v);
    o.classList.add("on");
    o.innerHTML = "";
    [...v].forEach((ch, i) => {
      if (!/\d/.test(ch)) { const s = document.createElement("span"); s.textContent = ch; s.setAttribute("aria-hidden", "true"); o.appendChild(s); return; }
      const d = document.createElement("span");
      d.className = "d"; d.setAttribute("aria-hidden", "true");
      d.innerHTML = Array.from({length: 20}, (_, j) => `<span>${j % 10}</span>`).join("");
      const from = old && /\d/.test(old[i]) ? +old[i] : 0, to = +ch;
      const end = old ? (to >= from ? to : to + 10) : to + 10;
      d.style.transition = "none"; d.style.transform = `translateY(-${from * 1.2}em)`;
      o.appendChild(d);
      raf2(() => { d.style.transition = ""; d.style.transitionDelay = (i * .06) + "s"; d.style.transform = `translateY(-${end * 1.2}em)`; });
    });
  }

  /* ---------- statement tilt ---------- */
  let tiltEl = null, tiltRect = null, tiltEv = null, tiltQueued = false;
  const canHover = !R && matchMedia("(hover: hover)").matches;
  function tiltFrame() {
    tiltQueued = false;
    const e = tiltEv, st = e && e.target.closest ? e.target.closest(".lg-st") : null;
    if (tiltEl && tiltEl !== st) { tiltEl.classList.remove("tilting"); tiltEl.style.transform = ""; tiltEl = null; }
    if (!st) return;
    if (st !== tiltEl) {
      tiltEl = st; tiltRect = null; st.classList.add("tilting");
      if (!st.querySelector(".lg-sheen")) { const g = document.createElement("div"); g.className = "lg-sheen"; st.prepend(g); }
    }
    if (!tiltRect) tiltRect = st.getBoundingClientRect();
    const r = tiltRect, px = e.clientX - r.left, py = e.clientY - r.top, x = px / r.width, y = py / r.height;
    st.style.transform = `perspective(1200px) rotateY(${((x - .5) * 7).toFixed(2)}deg) rotateX(${((.5 - y) * 6).toFixed(2)}deg)`;
    st.firstChild.style.transform = `translate(${px.toFixed(0)}px,${py.toFixed(0)}px)`;
  }
  function tilt(e) {
    if (!canHover) return;
    tiltEv = e;
    if (!tiltQueued) { tiltQueued = true; requestAnimationFrame(tiltFrame); }
  }
  document.addEventListener("mousemove", tilt, {passive: true});

  /* ---------- the audit run ---------- */
  function pen(td, kind, fast) {
    const w = td.offsetWidth, h = td.offsetHeight, NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("width", w); svg.setAttribute("height", h);
    Object.assign(svg.style, {position: "absolute", left: 0, top: 0, overflow: "visible", pointerEvents: "none"});
    let d, cls = "lg-pen red";
    if (kind === "circle") d = `M${w*.62},${h*.12} C${w*1.05},${h*.05} ${w*1.04},${h*.95} ${w*.5},${h*.92} C${w*.02},${h*.9} 0,${h*.15} ${w*.48},${h*.1} C${w*.6},${h*.08} ${w*.7},${h*.12} ${w*.74},${h*.18}`;
    if (kind === "wave") { d = `M${w*.1},${h*.8}`; for (let x = .1; x < .98; x += .08) d += ` q${w*.02},${h*.12} ${w*.04},0 q${w*.02},${-h*.12} ${w*.04},0`; }
    if (kind === "tick") { d = `M8,${h*.52} L16,${h*.7} L30,${h*.28}`; cls = "lg-pen green"; }
    if (kind === "q") d = `M${w*.5-6},${h*.3} q6,-8 12,0 q2,6 -6,10 l0,4 M${w*.5},${h*.82} l0,1`;
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", d); p.setAttribute("class", cls); svg.appendChild(p); td.appendChild(svg);
    const L = p.getTotalLength();
    p.style.strokeDasharray = L; p.style.strokeDashoffset = L;
    p.animate([{strokeDashoffset: L}, {strokeDashoffset: 0}], {duration: fast ? 1 : (kind === "tick" ? 260 : 520), easing: "cubic-bezier(.4,0,.2,1)", fill: "forwards"});
  }
  function strike(tr, sheet, fast) {
    const r = tr.getBoundingClientRect(), w = sheet.getBoundingClientRect(), v = tr.querySelector(".v");
    const line = document.createElement("div");
    line.className = "lg-strike";
    Object.assign(line.style, {left: (r.left - w.left + 6) + "px", top: (r.top - w.top + r.height / 2) + "px",
      width: (r.width - (v && getComputedStyle(v.querySelector(".why")).display !== "none" ? v.offsetWidth : 0) - 12) + "px",
      transform: fast ? "none" : "scaleX(0)"});
    sheet.appendChild(line);
    if (!fast) raf2(() => line.style.transform = "scaleX(1)");
  }
  function count(el, from, to, fmt, fast) {
    const t0 = performance.now(), dur = fast ? 1 : 700;
    (function f(t) { const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3); el.textContent = fmt(from + (to - from) * e); if (k < 1) requestAnimationFrame(f); })(t0);
    if (!fast) { el.classList.add("hit"); setTimeout(() => el.classList.remove("hit"), 380); }
  }
  async function fly(from, to, text) {
    const a = from.getBoundingClientRect(), b = to.getBoundingClientRect(), f = document.createElement("div");
    f.className = "lg-flyer"; f.textContent = text; document.body.appendChild(f);
    const x0 = a.left, y0 = a.top + 8, x1 = b.left, y1 = b.top;
    await f.animate([
      {transform: `translate(${x0}px,${y0}px) scale(1)`, opacity: 0},
      {transform: `translate(${x0 + 30}px,${y0 - 30}px) scale(1.15)`, opacity: 1, offset: .2},
      {transform: `translate(${(x0 + x1) / 2 + 40}px,${Math.min(y0, y1) - 80}px) scale(1.1)`, opacity: 1, offset: .6},
      {transform: `translate(${x1}px,${y1}px) scale(.6)`, opacity: 0}], {duration: 950, easing: "cubic-bezier(.45,0,.2,1)"}).finished;
    f.remove();
  }
  function splatter(run, stamp) {
    const s = stamp.getBoundingClientRect(), R0 = run.getBoundingClientRect(), red = !stamp.classList.contains("ok");
    for (let i = 0; i < 14; i++) {
      const d = document.createElement("div"), sz = 2 + Math.random() * 6, ang = Math.random() * 6.28, dist = 60 + Math.random() * 70;
      d.className = "lg-ink";
      Object.assign(d.style, {width: sz + "px", height: sz + "px", left: (s.left - R0.left + s.width / 2) + "px", top: (s.top - R0.top + s.height / 2) + "px", background: red ? "#b3261e" : "#2f6b4f"});
      run.appendChild(d);
      d.animate([{transform: "translate(0,0)", opacity: .9}, {transform: `translate(${Math.cos(ang) * dist}px,${Math.sin(ang) * dist * .6}px)`, opacity: .5}],
        {duration: 380, easing: "cubic-bezier(.2,.8,.2,1)", fill: "forwards"});
    }
  }
  async function play(run, fast) {
    if (run.__running) return;
    run.__running = true;
    const cfg = JSON.parse(run.dataset.lines), loc = cfg.unit === "inr" ? "en-IN" : "en-US";
    const S = ms => new Promise(r => setTimeout(r, fast ? 0 : ms));
    const num = v => v == null ? "—" : Number.isInteger(v) ? v.toLocaleString(loc) : v.toLocaleString(loc, {minimumFractionDigits: 2, maximumFractionDigits: 2});
    const cur = v => (cfg.unit === "inr" ? "₹" : "") + Math.round(v).toLocaleString(loc);
    const tb = run.querySelector("tbody"), sheet = run.querySelector(".lg-sheet"), scan = run.querySelector(".lg-scan");
    const stamp = run.querySelector(".lg-rstamp"), live = run.querySelector(".lg-live");
    const flagB = run.querySelector(".lg-flagged b"), overB = run.querySelector(".lg-over b");
    tb.innerHTML = "";
    sheet.querySelectorAll(".lg-strike").forEach(x => x.remove());
    run.querySelectorAll(".lg-ink").forEach(x => x.remove());
    stamp.classList.remove("slam", "shown"); run.classList.remove("stamped", "jolt");
    live.classList.remove("done"); live.querySelector("span").textContent = "CHECKING";
    let over = 0, nf = 0;
    flagB.textContent = "0"; if (overB) overB.textContent = cur(0);
    for (const L of cfg.lines) {
      if (!run.isConnected) return;
      const tr = document.createElement("tr");
      let h = `<td class="t">${L.line}</td>`;
      if (cfg.date) h += `<td class="t hp">${esc(L.date)}</td>`;
      if (cfg.site) h += `<td class="t hp">${esc(L.site)}</td>`;
      h += `<td class="t it">${esc(L.item)}</td><td class="t n q">${num(L.qty)}</td>`;
      if (cfg.billed) h += `<td class="t n b">${num(L.billed)}</td>`;
      h += `<td class="n bk"><b>${num(L.book)}</b></td><td class="v"><span class="why"></span></td>`;
      tr.innerHTML = h; tb.appendChild(tr);
      if (fast) tr.classList.add("in", "checked", "fast");
      else {
        await S(30); tr.classList.add("in"); await S(380);
        const a = tr.getBoundingClientRect(), b = sheet.getBoundingClientRect();
        scan.style.top = (a.top - b.top) + "px"; scan.style.height = a.height + "px";
        scan.animate([{opacity: 0, transform: "translateX(-30%)"}, {opacity: 1, offset: .3}, {opacity: 0, transform: "translateX(10%)"}], {duration: 520, easing: "ease-out"});
        await S(240); tr.classList.add("checked"); await S(260);
      }
      const v = tr.querySelector(".v"), why = v.querySelector(".why");
      if (!L.flag) { tr.classList.add("good"); pen(v, "tick", fast); why.textContent = "matches the book"; }
      else {
        tr.classList.add("bad"); nf++; count(flagB, nf - 1, nf, x => Math.round(x).toString(), fast);
        why.textContent = L.why;
        if (L.flag === "price_variance" && cfg.billed) {
          pen(tr.querySelector(".b"), "circle", fast);
          if (L.over > 0 && overB) {
            const base = over; over += L.over;
            if (fast) overB.textContent = cur(over);
            else { await S(350); fly(tr.querySelector(".b"), overB, "+" + cur(L.over)).then(() => count(overB, base, base + L.over, cur, false)); }
          }
        }
        if (L.flag === "quantity_spike") pen(tr.querySelector(".q"), "wave", fast);
        if (L.flag === "non_positive_quantity") pen(tr.querySelector(".q"), "circle", fast);
        if (L.flag === "duplicate_line") { tr.classList.add("dup"); strike(tr, sheet, fast); }
        if (L.flag === "unknown_item") pen(tr.querySelector(".bk"), "q", fast);
      }
      tr.classList.add("judged");
      await S(L.flag ? 520 : 200);
    }
    await S(900);
    run.classList.add("stamped");
    if (fast) stamp.classList.add("shown");
    else {
      stamp.classList.add("slam");
      run.classList.remove("jolt"); void run.offsetWidth; run.classList.add("jolt");
      setTimeout(() => splatter(run, stamp), 380);
    }
    live.classList.add("done"); live.querySelector("span").textContent = "DONE";
    run.__running = false;
  }
  function startRun(run) {
    const key = "lg-run:" + run.dataset.sig, fast = R || !!sessionStorage.getItem(key);
    sessionStorage.setItem(key, "1");
    play(run, fast);
  }
  const onClick = e => {
    const b = e.target.closest && e.target.closest(".lg-replay");
    if (!b) return;
    document.querySelectorAll(".lg-flyer").forEach(f => f.remove());
    play(b.closest(".lg-run"), R);
  };
  document.addEventListener("click", onClick);

  /* ---------- reveal on scroll ---------- */
  function waitBars(el, n) {
    if (el.querySelector(".barlayer .point path, .heatmaplayer") || n > 60) { raf2(() => el.classList.add("lg-seen")); return; }
    setTimeout(() => waitBars(el, n + 1), 50);
  }
  function seen(el) {
    if (el.matches('[data-testid="stPlotlyChart"]')) { waitBars(el, 0); return; }
    el.classList.add("lg-seen");
    el.querySelectorAll(".lg-odo").forEach(odo);
    if (el.classList.contains("lg-run")) startRun(el);
  }
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.unobserve(e.target); seen(e.target); } }), {threshold: .15});
  function scan() {
    document.querySelectorAll('.lg-head:not([data-lg])').forEach(h => { h.dataset.lg = 1; head(h); });
    document.querySelectorAll('.lg-top:not([data-lg]),.lg-run:not([data-lg]),[data-testid="stPlotlyChart"]:not([data-lg]),[data-testid="stDataFrame"]:not([data-lg])')
      .forEach(el => { el.dataset.lg = 1; if (R) { seen(el); return; } io.observe(el); });
    requestAnimationFrame(measure);  // read layout at the start of a frame, not mid-script
  }
  const ours = n => n.nodeType !== 1 || n.closest(".lg-run,.lg-odo,.lg-file,.lg-head h1,.lg-st,.lg-margin") || n.classList.contains("lg-flyer");
  let queued = false;
  const mo = new MutationObserver(list => {
    if (queued || !list.some(m => !ours(m.target) && [...m.addedNodes].some(n => n.nodeType === 1 && !ours(n)))) return;
    queued = true;
    setTimeout(() => { queued = false; scan(); }, 120);
  });
  mo.observe(document.body, {childList: true, subtree: true});
  scan();

  window.__lg = {v: V, scan, stop() {
    mo.disconnect(); io.disconnect();
    document.removeEventListener("scroll", onScroll, {capture: true});
    window.removeEventListener("resize", onResize);
    document.removeEventListener("mousemove", tilt);
    document.removeEventListener("click", onClick);
  }};
})();
</script>
"""
_DELAYS = "\n".join(
    f'html.lg-js [data-testid="stPlotlyChart"] .barlayer .point:nth-child({i}) path{{transition-delay:{(i - 1) * 0.05:.2f}s}}'
    for i in range(1, 25))
MOTION = MOTION.replace("__DELAYS__", _DELAYS)


def _pack_script(page: str) -> str:
    """Ship the script base64-encoded. Streamlit's sanitizer drops any <script> whose text contains HTML tags,
    and this one builds table rows from tag strings, so the page decodes and runs it instead."""
    head, rest = page.split("<script>", 1)
    code, tail = rest.split("</script>", 1)
    packed = base64.b64encode(code.encode("utf-8")).decode("ascii")
    loader = (f'<script>new Function(new TextDecoder().decode(Uint8Array.from(atob("{packed}"), '
              'c => c.charCodeAt(0))))();</script>')
    return head + loader + tail


MOTION = _pack_script(MOTION)
