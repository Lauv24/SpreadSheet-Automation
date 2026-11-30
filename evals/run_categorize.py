"""Categorisation accuracy: keyword rules vs AI on 155 hand-labelled item names.

37 names come from the original sample file; the rest are messy real-world spellings
(abbreviations, brand names, Indian trade terms, typos). The keyword rules were written
after seeing the 37 sample names, so the messy-name score is the fair comparison.

    python evals/run_categorize.py [--no-ai]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from common import ROOT, llm_or_none, save

from sheetauto.categorize import Categorizer


def accuracy(df: pd.DataFrame, col: str) -> dict:
    ok = df[col] == df["category"]
    return {
        "accuracy": round(float(ok.mean()), 4),
        "accuracy_sample_names": round(float(ok[df.source == "sample"].mean()), 4),
        "accuracy_messy_names": round(float(ok[df.source == "messy"].mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ai", action="store_true")
    args = ap.parse_args()
    labels = pd.read_csv(ROOT / "data" / "item_labels.csv")
    llm = None if args.no_ai else llm_or_none()

    results = {}
    started = time.perf_counter()
    rules = Categorizer(None).categorize(labels["name"])
    labels["rules"] = labels["name"].map(lambda n: rules[n][0])
    results["rules"] = {**accuracy(labels, "rules"), "seconds": round(time.perf_counter() - started, 2)}

    if llm is not None:
        started = time.perf_counter()
        cat = Categorizer(llm)
        ai = cat.categorize(labels["name"])
        labels["ai"] = labels["name"].map(lambda n: ai[n][0])
        from_llm = sum(1 for v in ai.values() if v[1] == "llm")
        u = llm.usage
        results[llm.name] = {**accuracy(labels, "ai"), "answered_by_llm": from_llm, "fell_back_to_rules": len(ai) - from_llm,
                             "llm_calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                             "seconds": round(time.perf_counter() - started, 1)}
        if cat.errors:
            for err in cat.errors:
                print(f"[llm error] {err[:300]}")
            raise SystemExit("LLM calls failed; not saving a score that would really be the rules' score.")
        wrong = labels[labels["ai"] != labels["category"]]
        for _, r in wrong.iterrows():
            print(f"[ai] {r['name']!r}: got {r['ai']}, want {r['category']}")

    for _, r in labels[labels["rules"] != labels["category"]].iterrows():
        print(f"[rules] {r['name']!r}: got {r['rules']}, want {r['category']}")
    for name, res in results.items():
        print(name, res)
    save("categorize", {"items": len(labels), "methods": results})


if __name__ == "__main__":
    main()
