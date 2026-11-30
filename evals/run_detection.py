"""Anomaly and drift detection quality on synthetic data with planted ground truth, plus runtime.

Thresholds were tuned on seed 7; the scores reported here come from held-out seeds 11-15
(20,000 purchase lines each) so they are not measured on the data used for tuning.

    python evals/run_detection.py [--lines 20000] [--bench 10000,100000,1000000]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from common import save

from sheetauto.pipeline import analyze
from sheetauto.synth import ANOMALY_TYPES, DRIFT_CATEGORIES, generate

SEEDS = [11, 12, 13, 14, 15]


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=20000)
    ap.add_argument("--bench", default="10000,100000,1000000")
    args = ap.parse_args()

    counts = {t: [0, 0, 0] for t in ANOMALY_TYPES}
    any_flag = [0, 0, 0]
    drift_rows = []
    for seed in SEEDS:
        d = generate(lines=args.lines, seed=seed)
        r = analyze(d.prices, d.purchases)
        lines = r.lines.merge(d.truth, on="line_no", how="left")
        for t in ANOMALY_TYPES:
            pred = lines["flags"].str.contains(t, regex=False)
            true = lines["injected"] == t
            counts[t][0] += int((pred & true).sum())
            counts[t][1] += int((pred & ~true).sum())
            counts[t][2] += int((~pred & true).sum())
        pred = lines["flag_count"] > 0
        true = lines["injected"] != ""
        any_flag[0] += int((pred & true).sum())
        any_flag[1] += int((pred & ~true).sum())
        any_flag[2] += int((~pred & true).sum())
        cat = r.drift[r.drift["group"] != "All lines"].copy()
        cat["truth"] = cat["group"].isin(DRIFT_CATEGORIES) & (cat["month"] >= d.drift_from)
        cat["seed"] = seed
        drift_rows.append(cat)
        print(f"seed {seed}: {len(lines):,} lines, {int(pred.sum())} flagged")

    detection = {t: prf(*c) for t, c in counts.items()}
    detection["any_check"] = prf(*any_flag)
    dr = pd.concat(drift_rows)
    drift_scores = {}
    for label, threshold in [("watch_or_shifted (PSI >= 0.10)", 0.10), ("shifted (PSI >= 0.25)", 0.25)]:
        pred = dr["psi"] >= threshold
        drift_scores[label] = prf(int((pred & dr.truth).sum()), int((pred & ~dr.truth).sum()), int((~pred & dr.truth).sum()))
    drift_scores["category_months_scored"] = len(dr)
    drift_scores["mean_psi_drifted"] = round(float(dr[dr.truth].psi.mean()), 3)
    drift_scores["mean_psi_not_drifted"] = round(float(dr[~dr.truth].psi.mean()), 3)

    bench = []
    for n in [int(x) for x in args.bench.split(",") if x]:
        d = generate(lines=n, seed=21)
        started = time.perf_counter()
        r = analyze(d.prices, d.purchases)
        wall = time.perf_counter() - started
        bench.append({"lines": len(d.purchases), "seconds": round(wall, 2), "lines_per_second": int(len(d.purchases) / wall),
                      "stages": r.timings})
        print(f"benchmark {len(d.purchases):,} lines: {wall:.2f}s {r.timings}")

    for k, v in detection.items():
        print(k, v)
    print(drift_scores)
    save("detection", {"seeds": SEEDS, "lines_per_seed": args.lines, "checks": detection, "drift": drift_scores, "benchmark": bench})


if __name__ == "__main__":
    main()
