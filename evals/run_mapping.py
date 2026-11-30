"""Column-mapping accuracy: rules vs AI on messy, renamed, reordered and opaque headers.

Builds 40 cases from synthetic data (seeded, reproducible) plus the original sample files.
Each case renames columns from realistic alias pools, shuffles their order and adds distractor
columns (line totals, PO numbers, tax %), and 8 cases replace every header with "Column A",
"Column B"... so only the values can tell the roles apart.

    python evals/run_mapping.py [--cases 40] [--no-ai]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from common import llm_or_none, save

from sheetauto.ai import ai_mapping
from sheetauto.loader import load_table
from sheetauto.mapping import PRICE_ROLES, PURCHASE_ROLES, rule_mapping
from sheetauto.synth import generate

ROOT_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"

ALIASES = {
    ("prices", "key"): ["Item Code", "SKU", "Material ID", "Part No", "Product Code", "Article", "Ref", "Code"],
    ("prices", "unit_price"): ["Unit Price", "Rate", "Contract Price", "Price (INR)", "Cost/Unit", "Agreed Rate", "Std Cost", "Basic Rate"],
    ("prices", "item"): ["Description", "Item Name", "Material", "Product", "Particulars", "Item Description"],
    ("purchases", "key"): ["Item Code", "SKU", "Mat. No.", "Part No", "Product Code", "Article", "Ref", "Code"],
    ("purchases", "quantity"): ["Qty", "Quantity", "Units", "PURCHASED AMOUNT", "Nos", "Qty Ordered", "Received Qty", "Count"],
    ("purchases", "item"): ["Item", "Material", "Description", "Particulars", "Material Description"],
    ("purchases", "date"): ["PO Date", "Invoice Date", "Date", "Txn Date", "Order Dt"],
    ("purchases", "site"): ["Site", "Project", "Location", "Branch", "Job Site", "Plant"],
    ("purchases", "billed_price"): ["Invoice Rate", "Billed Price", "Rate", "Unit Cost", "Price Charged", "Inv. Rate"],
}


def make_case(seed: int, opaque: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    rng = np.random.default_rng(seed)
    d = generate(lines=300, seed=seed)
    src_p = {"key": "Item Code", "unit_price": "Unit Price", "item": "Description"}
    src_u = {"key": "Item Code", "quantity": "Qty", "item": "Item", "date": "PO Date", "site": "Site", "billed_price": "Invoice Rate"}

    keep_u = {r: c for r, c in src_u.items() if r in ("key", "quantity") or rng.random() < 0.75}
    keep_p = {r: c for r, c in src_p.items() if r != "item" or rng.random() < 0.8}
    prices = pd.DataFrame({r: d.prices[c].to_numpy() for r, c in keep_p.items()})
    purchases = pd.DataFrame({r: d.purchases[c].to_numpy() for r, c in keep_u.items()})

    # Distractors
    if rng.random() < 0.6:
        prices["GST %"] = rng.choice([5, 12, 18, 28], len(prices))
    if rng.random() < 0.5:
        prices["Min Order Qty"] = rng.integers(1, 50, len(prices))
    if rng.random() < 0.4:
        prices["Supplier"] = rng.choice(["Shree Traders", "Om Hardware", "Metro Build"], len(prices))
    if rng.random() < 0.6 and "billed_price" in purchases:
        purchases["Line Total"] = (purchases["quantity"] * purchases["billed_price"]).round(2)
    if rng.random() < 0.6:
        purchases["PO Number"] = np.arange(450000, 450000 + len(purchases))
    if rng.random() < 0.4:
        purchases["Discount %"] = rng.choice([0, 2.5, 5], len(purchases))
    if rng.random() < 0.4:
        purchases["Remarks"] = rng.choice(["", "urgent", "partial delivery", "ok"], len(purchases))

    def rename(df: pd.DataFrame, table: str) -> tuple[pd.DataFrame, dict]:
        df = df[list(rng.permutation(df.columns))]
        names, truth, taken = {}, {}, set()
        for col in df.columns:
            if (table, col) in ALIASES:
                pool = [a for a in ALIASES[(table, col)] if a not in taken]
                new = str(rng.choice(pool))
                truth[col] = new
            else:
                new = col
            names[col] = new
            taken.add(new)
        df = df.rename(columns=names)
        if opaque:
            letters = {c: f"Column {chr(65 + i)}" for i, c in enumerate(df.columns)}
            df = df.rename(columns=letters)
            truth = {r: letters[c] for r, c in truth.items()}
        return df, truth

    prices, tp = rename(prices, "prices")
    purchases, tu = rename(purchases, "purchases")
    return prices, purchases, tp, tu


def score(mapping, tp: dict, tu: dict) -> dict:
    roles = [("p", r, mapping.prices.get(r), tp.get(r), req) for r, req in PRICE_ROLES.items()]
    roles += [("u", r, mapping.purchases.get(r), tu.get(r), req) for r, req in PURCHASE_ROLES.items()]
    correct = sum(got == want for _, _, got, want, _ in roles)
    req = [(got == want) for _, _, got, want, r in roles if r]
    return {"roles": len(roles), "correct": correct, "required_ok": all(req), "exact": correct == len(roles),
            "errors": [f"{t}.{r}: got {got!r}, want {want!r}" for t, r, got, want, _ in roles if got != want]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--no-ai", action="store_true")
    args = ap.parse_args()
    llm = None if args.no_ai else llm_or_none()

    cases = []
    sample_p = load_table(ROOT_SAMPLE / "PriceBook.xlsx")
    sample_u = load_table(ROOT_SAMPLE / "Purchases - Home B.xlsx")
    cases.append(("original sample", sample_p, sample_u, {"key": "ID", "unit_price": "Price"},
                  {"key": "ID", "quantity": "PURCHASED AMOUNT", "item": "MATERIAL"}))
    for i in range(args.cases):
        opaque = i % 5 == 4
        p, u, tp, tu = make_case(1000 + i, opaque)
        cases.append((f"case {i + 1}{' (opaque headers)' if opaque else ''}", p, u, tp, tu))

    methods = {"rules": lambda p, u: rule_mapping(p, u)}
    if llm is not None:
        methods[llm.name] = lambda p, u: ai_mapping(llm, p, u)

    summary = {}
    for name, fn in methods.items():
        rows, started = [], time.perf_counter()
        for label, p, u, tp, tu in cases:
            s = score(fn(p, u), tp, tu)
            rows.append({"case": label, "opaque": "opaque" in label, **s})
            if s["errors"]:
                print(f"[{name}] {label}: " + "; ".join(s["errors"]))
        df = pd.DataFrame(rows)
        named, opaque = df[~df.opaque], df[df.opaque]
        summary[name] = {
            "cases": len(df),
            "role_accuracy": round(float(df.correct.sum() / df.roles.sum()), 4),
            "required_roles_all_correct": round(float(df.required_ok.mean()), 4),
            "exact_match": round(float(df.exact.mean()), 4),
            "exact_match_named_headers": round(float(named.exact.mean()), 4),
            "exact_match_opaque_headers": round(float(opaque.exact.mean()), 4) if len(opaque) else None,
            "seconds": round(time.perf_counter() - started, 1),
        }
        if name != "rules":
            u = llm.usage
            summary[name].update({"successful_llm_calls": u.calls, "fell_back_to_rules": len(cases) - u.calls,
                                  "input_tokens": u.input_tokens, "output_tokens": u.output_tokens})
        print(name, summary[name])
    save("mapping", {"cases": len(cases), "methods": summary})


if __name__ == "__main__":
    main()
