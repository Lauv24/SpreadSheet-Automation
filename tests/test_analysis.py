import numpy as np
import pandas as pd
import pytest

from sheetauto import anomaly, drift
from sheetauto.pipeline import analyze
from sheetauto.synth import ANOMALY_TYPES, generate


def test_sample_spend_is_quantity_times_price(sample_prices, sample_purchases):
    r = analyze(sample_prices, sample_purchases)
    expected = sample_purchases.merge(sample_prices, on="ID")
    assert r.kpis["total_spend"] == pytest.approx((expected["PURCHASED AMOUNT"] * expected["Price"]).sum())
    assert r.kpis["total_spend"] == 27378
    assert r.kpis["lines"] == 37 and r.kpis["match_rate"] == 1.0
    assert r.by_category["spend"].sum() == pytest.approx(r.kpis["total_spend"])
    assert r.by_item["cumulative_share"].iloc[-1] == pytest.approx(1.0)
    assert r.anomalies.empty  # a clean single snapshot has nothing to flag
    assert r.drift.empty  # no dates, no drift table


def _line(**kw):
    base = {"line_no": 1, "date": pd.Timestamp("2025-01-01"), "site": "S1", "key": "K", "item": "x", "quantity": 10.0,
            "unit_price": 100.0, "billed_price": 100.0, "category": "Other"}
    return {**base, **kw}


def test_each_check_fires_on_its_own_case():
    history = [_line(line_no=i, date=pd.Timestamp("2025-01-01") + pd.Timedelta(days=i), quantity=10.0 + (i % 3))
               for i in range(1, 13)]
    cases = [
        _line(line_no=20, key="NEW", unit_price=np.nan, date=pd.Timestamp("2025-02-01")),
        _line(line_no=21, billed_price=112.0, date=pd.Timestamp("2025-02-02")),
        _line(line_no=22, quantity=150.0, date=pd.Timestamp("2025-02-03")),
        _line(line_no=23, quantity=11.0, date=pd.Timestamp("2025-01-02")),  # copy of line 1? no: line 1 has qty 11
        _line(line_no=24, quantity=0.0, date=pd.Timestamp("2025-02-05")),
    ]
    df = pd.DataFrame(history + cases)
    out = anomaly.detect(df).set_index("line_no")
    assert out.loc[20, "flags"] == "unknown_item"
    assert out.loc[21, "flags"] == "price_variance" and "+12.0%" in out.loc[21, "flag_detail"]
    assert out.loc[22, "flags"] == "quantity_spike"
    assert out.loc[23, "flags"] == "duplicate_line" and "repeats line 1" in out.loc[23, "flag_detail"]
    assert out.loc[24, "flags"] == "non_positive_quantity"
    assert (out.loc[1:12, "flag_count"] == 0).all()


def test_price_within_tolerance_is_not_flagged():
    df = pd.DataFrame([_line(billed_price=104.0)])
    assert anomaly.detect(df, tolerance=0.05)["flag_count"].iloc[0] == 0
    assert anomaly.detect(df, tolerance=0.03)["flags"].iloc[0] == "price_variance"


def test_psi_is_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert drift.psi(base, rng.normal(0, 1, 5000)) < 0.02
    assert drift.psi(base, rng.normal(1.0, 1, 5000)) > 0.25
    assert drift.status(0.05) == "stable" and drift.status(0.2) == "watch" and drift.status(0.4) == "shifted"


def test_synthetic_run_finds_planted_anomalies_and_drift():
    d = generate(lines=16000, seed=5)
    r = analyze(d.prices, d.purchases)
    lines = r.lines.merge(d.truth, on="line_no")
    for t in ANOMALY_TYPES:
        true = lines["injected"] == t
        found = lines.loc[true, "flags"].str.contains(t, regex=False).mean()
        assert found >= 0.9, t
    shifted = r.drift[(r.drift["status"] == "shifted") & (r.drift["group"] != "All lines")]
    assert set(shifted["group"]) >= {"Lumber & Framing"}
    assert r.kpis["overcharge"] > 0 and r.kpis["sites"] == 5


def test_generator_is_deterministic_and_truth_lines_up():
    a, b = generate(lines=1000, seed=9), generate(lines=1000, seed=9)
    pd.testing.assert_frame_equal(a.purchases, b.purchases)
    assert len(a.truth) == len(a.purchases)
    assert (a.truth["injected"] == "duplicate_line").sum() == 10
