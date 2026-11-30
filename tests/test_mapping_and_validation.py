import pandas as pd
import pytest

from sheetauto.loader import InputError, load_table
from sheetauto.mapping import MappingError, apply_overrides, key_values, rule_mapping
from sheetauto.synth import generate
from sheetauto.validate import prepare


def test_loader_reads_csv_and_rejects_bad_input(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text("Code,Rate\nA1,10\n,\nA2,12\n", encoding="utf-8")
    df = load_table(path)
    assert list(df.columns) == ["Code", "Rate"] and len(df) == 2
    with pytest.raises(InputError, match="not found"):
        load_table(tmp_path / "missing.xlsx")
    (tmp_path / "x.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(InputError, match="Unsupported"):
        load_table(tmp_path / "x.txt")


def test_rule_mapping_on_original_sample(sample_prices, sample_purchases):
    m = rule_mapping(sample_prices, sample_purchases)
    assert m.prices["key"] == "ID" and m.prices["unit_price"] == "Price"
    assert m.purchases["key"] == "ID"
    assert m.purchases["quantity"] == "PURCHASED AMOUNT"  # a unit count despite the word "amount"
    assert m.purchases["item"] == "MATERIAL"
    assert m.purchases["billed_price"] is None


def test_rule_mapping_on_synthetic_headers():
    d = generate(lines=500, seed=3)
    m = rule_mapping(d.prices, d.purchases)
    assert m.prices == {"key": "Item Code", "unit_price": "Unit Price", "item": "Description", "category": None}
    assert m.purchases == {"key": "Item Code", "quantity": "Qty", "item": "Item", "date": "PO Date",
                           "site": "Site", "billed_price": "Invoice Rate"}


def test_overrides_and_missing_roles(sample_prices, sample_purchases):
    m = rule_mapping(sample_prices, sample_purchases)
    apply_overrides(m, {"purchases.quantity": ""}, sample_prices, sample_purchases)
    with pytest.raises(MappingError, match="purchases: quantity"):
        m.require_complete()
    with pytest.raises(MappingError, match="not found"):
        apply_overrides(m, {"purchases.quantity": "Nope"}, sample_prices, sample_purchases)
    with pytest.raises(MappingError, match="Unknown mapping target"):
        apply_overrides(m, {"orders.quantity": "ID"}, sample_prices, sample_purchases)


def test_key_values_normalise_numbers_and_text():
    out = key_values(pd.Series([101, 101.0, " 101 ", "mat-7", None])).tolist()
    assert out[:4] == ["101", "101", "101", "MAT-7"] and pd.isna(out[4])


def test_prepare_reports_quality_issues():
    prices = pd.DataFrame({"code": ["A", "B", "B", "C", None, "D"], "price": [10, 20, 25, "n/a", 5, 7]})
    purchases = pd.DataFrame({"code": ["A", "B", "Z", None, "A"], "qty": [2, 1, 4, 1, "x"]})
    m = rule_mapping(prices, purchases)
    m.prices.update(key="code", unit_price="price")
    m.purchases.update(key="code", quantity="qty")
    prep = prepare(prices, purchases, m)
    checks = {i.check: i for i in prep.issues}
    assert checks["conflicting_prices"].rows == 1  # B has two prices
    assert checks["bad_price"].rows == 1  # C
    assert checks["missing_key"].rows == 1
    assert checks["unknown_key"].rows == 1  # Z
    assert checks["bad_quantity"].rows == 1
    assert prep.prices.set_index("key").loc["B", "unit_price"] == 20  # first price kept
    assert sorted(prep.purchases["key"]) == ["A", "B", "Z"]
