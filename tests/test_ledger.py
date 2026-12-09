"""Money formatting and the reconciliation statement used by the Streamlit app."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import ledger as lg  # noqa: E402

from sheetauto.mapping import rule_mapping  # noqa: E402
from sheetauto.pipeline import analyze  # noqa: E402
from sheetauto.synth import generate  # noqa: E402


def test_rupees_use_crore_and_lakh():
    assert lg.money(453_665_736) == "₹45.37 Cr"
    assert lg.money(1_589_325) == "₹15.9 L"
    assert lg.money(48_250) == "₹48,250"
    assert lg.money(-100_829) == "−₹1.0 L"


def test_plain_numbers_use_k_m_b():
    assert lg.money(453_665_736, "plain") == "453.67 M"
    assert lg.money(2_500, "plain") == "2.50 K"
    assert lg.money(999, "plain") == "999"


def test_statement_reconciles_matched_lines():
    d = generate(lines=2000, seed=3)
    result = analyze(d.prices, d.purchases, rule_mapping(d.prices, d.purchases), llm=None)
    html = lg.statement(result, "inr")
    assert "RECONCILIATION STATEMENT" in html and "Difference" in html
    matched = result.lines[result.lines["unit_price"].notna()]
    diff = matched["spend"].sum() - matched["expected_spend"].sum()
    assert lg._fig(diff, "inr", "diff") in html


def test_statement_without_billed_prices_says_so():
    d = generate(lines=500, seed=1)
    purchases = d.purchases.drop(columns=["Invoice Rate"])
    result = analyze(d.prices, purchases, rule_mapping(d.prices, purchases), llm=None)
    assert result.lines["billed_price"].isna().all()
    assert "no billed prices" in lg.statement(result, "inr")


def test_audit_sample_shows_each_problem_and_clean_lines():
    d = generate(lines=4000, seed=7)
    result = analyze(d.prices, d.purchases, rule_mapping(d.prices, d.purchases), llm=None)
    sample = lg.audit_sample(result.lines)
    flags = [s["flag"] for s in sample if s["flag"]]
    assert len(sample) == 8 and len(flags) == len(set(flags)) == 4
    assert all(s["why"] for s in sample if s["flag"])
    price = next(s for s in sample if s["flag"] == "price_variance")
    assert price["over"] == round(price["qty"] * (price["billed"] - price["book"]), 2)
    html = lg.audit_run(result, "inr")
    assert 'class="lg-run"' in html and "LINES TO REVIEW" in html


def test_audit_sample_with_no_problems_is_all_clean():
    d = generate(lines=500, seed=1)
    result = analyze(d.prices, d.purchases, rule_mapping(d.prices, d.purchases), llm=None)
    clean = result.lines[result.lines["flag_count"] == 0].copy()
    assert all(not s["flag"] for s in lg.audit_sample(clean))
