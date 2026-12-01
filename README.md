# SpreadSheet Automation: spend reconciliation

Drop in a **price book** and a **purchase log** (Excel or CSV, any column names). It works out which column is which, checks the data, works out spend in SQL, and flags what needs a human look: overcharges, unusual order sizes, duplicate lines and unknown items. It also tracks how buying patterns drift month to month, then writes a formatted Excel workbook and an HTML report.

**Live demo: [spend-reconciliation.streamlit.app](https://spend-reconciliation.streamlit.app)** (sample data built in, or upload your own files; AI mapping and categories run on Groq's free tier and fall back to rules if its daily limit is reached)

![Demo](docs/demo.gif)

[![ci](https://github.com/Lauv24/SpreadSheet-Automation/actions/workflows/ci.yml/badge.svg)](https://github.com/Lauv24/SpreadSheet-Automation/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3d5a99)
![license](https://img.shields.io/badge/license-MIT-3d5a99)

## Results

All numbers are measured by the scripts in [`evals/`](evals) and stored in [`evals/results.json`](evals/results.json).

| What is measured | Method | Result |
|---|---|---|
| Anomaly checks, 5 held-out synthetic datasets (101,000 lines, 4,000 planted problems) | rules + robust statistics | **99.1% precision, 99.3% recall** |
| Price variance, duplicate lines, unknown items | exact checks | 100% precision and recall each |
| Quantity spikes | per-item robust z-score | 96.5% precision, 97.0% recall |
| Drift in order sizes (390 category-months, 24 truly drifted) | PSI, alert at 0.25 | 24 of 24 found, 1 false alarm |
| Column mapping, 41 cases with renamed, reordered and distractor columns | rules | 68% of cases fully right |
| | AI (Groq `gpt-oss-20b`) | **85% fully right**, 100% when headers are words |
| Item categorisation, 118 messy hand-labelled names | keyword rules | 59% |
| | AI (Groq `gpt-oss-120b`) | **92%** |
| Runtime, full pipeline | 1,010,000 purchase lines | 13 s on a laptop |

Details and caveats are in [How it was evaluated](#how-it-was-evaluated). Every AI result above was measured on Groq's free tier, so you can reproduce it at no cost. Claude is also supported if you have a paid Anthropic key.

## What it does

1. **Maps columns automatically.** It finds the join key, unit price, quantity, date, site and billed price, whatever the headers say ("PURCHASED AMOUNT", "Qty Ordered", "Inv. Rate", even "Column A"). The rules use header synonyms, value types and how many purchase keys actually appear in the price book. With an LLM key, an AI mapper looks at headers, types, sample values and that overlap evidence. Each AI pick is checked against the column's real values and falls back to the rules if it doesn't fit, so a bad answer cannot break a run. You can always override a column (`--map` in the CLI, dropdowns in the app).
2. **Validates the data.** It handles missing or non-numeric keys, prices and quantities, conflicting duplicate prices, unreadable dates, item keys missing from the price book, and price book items never bought. Every issue is reported with a row count, and nothing is dropped silently.
3. **Joins and aggregates in SQL** (DuckDB). This gives line spend, expected spend at book price, overcharge, spend by category, item, month and site, and how many items make up 80% of spend.
4. **Categorises items** into 13 spend categories with keyword rules, or with an LLM that copes with trade names and abbreviations ("Kajaria tiles", "RCCB 63A", "fevicol SH").
5. **Flags lines for review**, each with a plain-language reason:
   - `price_variance`: the billed unit price is outside the tolerance of the price book (default 5%).
   - `quantity_spike`: the order size is far above that item's own history (robust z-score on log quantities).
   - `duplicate_line`: same item, quantity, price, site and date as an earlier line.
   - `unknown_item`: the item key is not in the price book.
   - `non_positive_quantity`: the quantity is zero or negative.
6. **Monitors drift** with the Population Stability Index. Each month's order sizes, per category, are compared with a 3-month baseline. The same method is used to monitor feature drift in fraud models.
7. **Reports.** It writes an Excel workbook with a KPI summary, native Excel charts, a review queue, every line (flagged rows highlighted), drift, data quality and the column mapping used. It also writes a standalone HTML report and prints a terminal summary.

| Review queue | Drift heatmap | HTML report |
|---|---|---|
| ![Review queue](docs/app_review.png) | ![Drift](docs/app_drift.png) | ![HTML report](docs/html_report.png) |

## Quick start

```bash
git clone https://github.com/Lauv24/SpreadSheet-Automation.git
cd SpreadSheet-Automation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app]"

# The original sample files (one house build, 37 lines)
sheetauto run data/sample/PriceBook.xlsx "data/sample/Purchases - Home B.xlsx"

# A realistic year of purchases with planted problems
sheetauto generate --out data/synthetic --lines 20000
sheetauto run data/synthetic/price_book.xlsx data/synthetic/purchases.xlsx

# Web app
streamlit run app/streamlit_app.py
```

Terminal output for the sample files:

```
Column mapping (rules):
  price book: key='ID', unit_price='Price'
  purchases: key='ID', quantity='PURCHASED AMOUNT', item='MATERIAL'

  Total spend                     27,378.00
  Purchase lines                  37
  Lines matched to price book     100.0%
  Price book items bought         37
  Items making up 80% of spend    8
  Top category                    Lumber & Framing
  Lines flagged for review        0
```

Useful options: `--map purchases.quantity="Qty"` (override a column, repeatable), `--tolerance 0.03`, `--format xlsx`, `--no-ai`, `--prices-sheet NAME`.

### Turning on AI (optional)

Copy `.env.example` to `.env` and set one key. Without one, everything runs on rules.

| Provider | Cost | Variable | Default model |
|---|---|---|---|
| Groq, or any OpenAI-compatible endpoint | free tier ([get a key](https://console.groq.com/keys)) | `SHEETAUTO_LLM_API_KEY` | `openai/gpt-oss-20b` (`SHEETAUTO_LLM_MODEL=openai/gpt-oss-120b` gave the best categorisation) |
| Claude (used first when its key is set) | paid | `ANTHROPIC_API_KEY` | `claude-opus-5-5` (low effort, structured JSON output, server-side refusal fallback) |

AI is used for two narrow, checkable jobs only: column mapping and item categorisation. Arithmetic, joins, flags and drift are deterministic, so the numbers in a report never depend on a model.

#### Fallback providers: never stuck on a rate limit

Free tiers run out. Add a fallback chain and, when the provider above is busy, rate-limited, unreachable, out of quota or returns an unusable answer, the next one takes over (and the run stays on it):

```bash
SHEETAUTO_LLM_FALLBACKS=freellmapi,omniroute
```

| Name | What it is | Key variable | Default model |
|---|---|---|---|
| `freellmapi` | [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi): local router pooling hundreds of free models (desktop app's port found automatically) | `FREELLMAPI_KEY` | `auto` |
| `omniroute` | [OmniRoute](https://github.com/cheaper-inference/OmniRoute): local router over the providers you connect | `OMNIROUTE_API_KEY` | `auto/best-chat` |
| `groq` | Groq free tier | `GROQ_API_KEY` | `openai/gpt-oss-20b` |
| `gemini` | Gemini free tier | `GEMINI_API_KEY` | `gemini-flash-latest` |

With no Claude or `SHEETAUTO_LLM_API_KEY` set, the fallbacks are the whole chain; `SHEETAUTO_LLM_PROVIDER=none` still switches AI off entirely. Override a model with `SHEETAUTO_<NAME>_MODEL`. FreeLLMAPI is never sent `response_format` (most of its free models can't honor it); the JSON prompt and tolerant parser cover it. The CLI's usage line totals calls and tokens across every provider used.

Tested live on the sample files: with FreeLLMAPI and OmniRoute alone, columns were mapped by FreeLLMAPI and 100% of purchase lines matched the price book; with a broken primary endpoint the run switched to FreeLLMAPI automatically, and when that free model suggested a wrong column ("Item Size" as the item name) the validation step rejected it and used the rules, as designed.

## How it works

```
 price book ─┐                         ┌─> KPIs, by category / item / month / site ─┐
             ├─> map ─> validate ─> join (DuckDB SQL) ─> categorise ─> flag ─────┼─> Excel + HTML report
 purchases ──┘   rules or AI    issues                  rules or AI   checks     └─> PSI drift per category
```

```
sheetauto/
  loader.py      read xlsx / csv, clean headers
  mapping.py     rule-based column mapping (synonyms, types, key overlap)
  ai.py          LLM column mapping, validated against the data
  llm.py         Claude and OpenAI-compatible clients, structured JSON output
  validate.py    canonical tables + data quality issues
  pipeline.py    DuckDB SQL joins and aggregates, orchestration, timings
  categorize.py  keyword rules + LLM categoriser with per-item fallback
  anomaly.py     review flags with reasons
  drift.py       Population Stability Index
  report.py      Excel (xlsxwriter, native charts) and HTML (Plotly) reports
  synth.py       synthetic data generator with ground truth
  cli.py         `sheetauto run` and `sheetauto generate`
app/streamlit_app.py   upload, adjust mapping, review, download
evals/                 reproducible measurements, results.json
tests/                 pytest suite (LLMs replaced by fakes), runs in CI on 3.10 and 3.12
```

## How it was evaluated

- **Detection.** `evals/run_detection.py` generates purchase logs with known planted problems:
  - 1.5% overcharges of 8-45%
  - 1% quantity spikes of 6-15x
  - 0.5% unknown item codes
  - 1% exact duplicate lines
  - a real change in buying pattern: Lumber and Concrete order sizes grow 1.9x from October

  The PSI settings (5 bins, at least 100 lines per category-month) were tuned on seed 7. Scores are reported on seeds 11-15, so they don't come from the data used for tuning. The generator makes sure no clean line is accidentally identical to another. So the duplicate check scores perfectly here, but on real data two genuinely identical orders on the same day would also be flagged (by design, as a "possible duplicate").
- **Column mapping.** `evals/run_mapping.py` builds 40 cases from synthetic data. Each case renames columns from realistic alias pools, shuffles them and adds distractors (line totals, PO numbers, tax %, supplier). Every fifth case replaces all headers with "Column A", "Column B"... The original sample files are case 41. In the AI run, 3 of 41 calls hit the free-tier rate limit and fell back to rules, and those cases are counted as they came out. Opaque headers stay hard for both methods (12.5% rules, 25% AI).
- **Categorisation.** `evals/data/item_labels.csv` holds 155 hand-labelled names: the 37 from the sample file and 118 messy real-world spellings. The keyword rules were written after seeing the 37 sample names, so the 118 messy names are the fair comparison. Some labels are judgement calls (is a door closer "Hardware" or "Windows & Doors"?).
- **Runtime.** For 10k / 101k / 1.01M lines the run takes 0.6 s / 1.8 s / 13.2 s. Column roles are inferred from a fixed 5,000-row sample.

Reproduce: `python evals/run_detection.py`, `python evals/run_mapping.py`, `python evals/run_categorize.py` (add `--no-ai` for rules only).

## Background

This started in 2024 as a 20-line script that asked for two file paths and column names with `input()`, merged them and drew a pie chart of unit prices. That chart left out the quantity bought, so it didn't show spend. The original sample files are kept in `data/sample/`, and the tests check that the new pipeline computes their spend correctly (27,378).

## Licence

MIT
