"""Command line: `sheetauto run PRICES PURCHASES`, `sheetauto generate`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sheetauto.loader import InputError, load_table
from sheetauto.mapping import MappingError, apply_overrides, rule_mapping


def _parse_map(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        target, sep, col = item.partition("=")
        if not sep:
            raise MappingError(f"--map expects table.role=Column, got '{item}'")
        out[target.strip()] = col.strip()
    return out


def cmd_run(args: argparse.Namespace) -> int:
    from sheetauto.llm import get_llm
    from sheetauto.pipeline import analyze
    from sheetauto.report import kpi_rows, write_excel, write_html

    prices = load_table(args.prices, sheet=args.prices_sheet)
    purchases = load_table(args.purchases, sheet=args.purchases_sheet)
    llm = None if args.no_ai else get_llm()

    mapping = None
    if args.map:
        if llm is not None:
            from sheetauto.ai import ai_mapping

            mapping = ai_mapping(llm, prices, purchases)
        else:
            mapping = rule_mapping(prices, purchases)
        mapping = apply_overrides(mapping, _parse_map(args.map), prices, purchases)

    result = analyze(prices, purchases, mapping, llm=llm, tolerance=args.tolerance)
    out = Path(args.out)
    stem = args.name
    sources = (Path(args.prices).name, Path(args.purchases).name)
    written = []
    if "xlsx" in args.format:
        written.append(write_excel(result, out / f"{stem}.xlsx", sources))
    if "html" in args.format:
        written.append(write_html(result, out / f"{stem}.html", sources))

    print(f"Column mapping ({result.mapping.source}):")
    for table, roles in [("price book", result.mapping.prices), ("purchases", result.mapping.purchases)]:
        used = ", ".join(f"{r}={c!r}" for r, c in roles.items() if c)
        print(f"  {table}: {used}")
    for note in result.mapping.notes:
        print(f"  note: {note}")
    print()
    for label, value, kind in kpi_rows(result):
        shown = f"{value:,.2f}" if kind == "money" else f"{value:.1%}" if kind == "pct" else f"{value:,}" if kind == "int" else value
        print(f"  {label:<32}{shown}")
    warnings = [i for i in result.issues if i.severity != "info"]
    if warnings:
        print("\nData quality:")
        for i in warnings:
            print(f"  [{i.severity}] {i.message}")
    if result.ai_errors:
        print(f"\nAI categorisation fell back to rules for some items ({len(result.ai_errors)} errors).")
    if llm is not None:
        u = llm.usage
        print(f"\nLLM: {llm.name}, {u.calls} calls, {u.input_tokens:,} input / {u.output_tokens:,} output tokens")
    print("\nWrote: " + ", ".join(str(p) for p in written))
    print(f"Finished in {result.timings['total']:.2f}s")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from sheetauto.synth import generate

    data = generate(lines=args.lines, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data.prices.to_excel(out / "price_book.xlsx", index=False)
    if args.lines > 200_000:
        data.purchases.to_csv(out / "purchases.csv", index=False)
        target = "purchases.csv"
    else:
        data.purchases.to_excel(out / "purchases.xlsx", index=False)
        target = "purchases.xlsx"
    data.truth.to_csv(out / "ground_truth.csv", index=False)
    print(f"Wrote {out / 'price_book.xlsx'}, {out / target} ({len(data.purchases):,} lines) and ground_truth.csv")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sheetauto", description="Reconcile purchases against a price book and report spend, anomalies and drift.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="analyse a price book and a purchase log")
    r.add_argument("prices", help="price book (.xlsx, .xls or .csv)")
    r.add_argument("purchases", help="purchase log (.xlsx, .xls or .csv)")
    r.add_argument("--out", default="reports", help="output folder (default: reports)")
    r.add_argument("--name", default="spend_report", help="output file name without extension")
    r.add_argument("--format", default="xlsx,html", help="comma-separated: xlsx, html")
    r.add_argument("--map", action="append", default=[], metavar="TABLE.ROLE=COLUMN",
                   help='override a column, e.g. --map purchases.quantity="Qty" (repeatable)')
    r.add_argument("--tolerance", type=float, default=0.05, help="allowed billed vs book price difference (default 0.05 = 5%%)")
    r.add_argument("--no-ai", action="store_true", help="use rules only, even if an LLM key is configured")
    r.add_argument("--prices-sheet", default=None, help="sheet name in the price book workbook")
    r.add_argument("--purchases-sheet", default=None, help="sheet name in the purchases workbook")
    r.set_defaults(func=cmd_run)

    g = sub.add_parser("generate", help="write a synthetic price book and purchase log with planted anomalies")
    g.add_argument("--out", default="data/synthetic")
    g.add_argument("--lines", type=int, default=20000)
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(func=cmd_generate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (InputError, MappingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
