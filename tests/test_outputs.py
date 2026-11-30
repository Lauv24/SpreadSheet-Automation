from openpyxl import load_workbook

from sheetauto.cli import main
from sheetauto.pipeline import analyze
from sheetauto.report import write_excel, write_html
from sheetauto.synth import generate

SAMPLE_ARGS = ["data/sample/PriceBook.xlsx", "data/sample/Purchases - Home B.xlsx"]


def test_excel_and_html_reports(tmp_path):
    d = generate(lines=3000, seed=4)
    r = analyze(d.prices, d.purchases)
    xlsx = write_excel(r, tmp_path / "r.xlsx", ("p.xlsx", "u.xlsx"))
    wb = load_workbook(xlsx)
    assert wb.sheetnames[:3] == ["Summary", "By Category", "By Item"]
    assert {"Review Queue", "Line Items", "Drift (PSI)", "Data Quality", "Column Mapping"} <= set(wb.sheetnames)
    assert wb["Summary"]["A5"].value == "Total spend"
    assert len(wb["Summary"]._charts) == 2
    assert wb["Review Queue"].max_row == len(r.anomalies) + 1
    page = write_html(r, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Spend reconciliation report" in page and "Review queue" in page and "plotly" in page


def test_cli_run_on_sample(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(__import__("pathlib").Path(__file__).resolve().parents[1])
    code = main(["run", *SAMPLE_ARGS, "--no-ai", "--out", str(tmp_path), "--name", "rep"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "27,378.00" in printed and "quantity='PURCHASED AMOUNT'" in printed
    assert (tmp_path / "rep.xlsx").exists() and (tmp_path / "rep.html").exists()


def test_cli_override_and_errors(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(__import__("pathlib").Path(__file__).resolve().parents[1])
    assert main(["run", *SAMPLE_ARGS, "--no-ai", "--out", str(tmp_path), "--format", "xlsx",
                 "--map", "purchases.quantity=Nope"]) == 2
    assert "Column 'Nope' not found" in capsys.readouterr().err
    assert main(["run", "missing.xlsx", SAMPLE_ARGS[1], "--no-ai"]) == 2


def test_cli_generate_then_run_from_files(tmp_path):
    data = tmp_path / "data"
    assert main(["generate", "--out", str(data), "--lines", "3000"]) == 0
    assert {p.name for p in data.iterdir()} == {"price_book.xlsx", "purchases.xlsx", "ground_truth.csv"}
    # Reading back from Excel brings nullable values (pd.NA) that the in-memory frames don't have.
    assert main(["run", str(data / "price_book.xlsx"), str(data / "purchases.xlsx"), "--no-ai", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "spend_report.html").stat().st_size > 10_000
