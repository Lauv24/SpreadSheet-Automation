"""Read Excel or CSV files into DataFrames with clean headers."""

from __future__ import annotations

from pathlib import Path
from typing import IO

import pandas as pd

EXCEL = {".xlsx", ".xlsm", ".xls"}
SUPPORTED = EXCEL | {".csv"}


class InputError(ValueError):
    """A file could not be read or has no usable data."""


def load_table(source: str | Path | IO[bytes], name: str | None = None, sheet: str | int | None = None) -> pd.DataFrame:
    """Load the first (or named) sheet of an Excel file, or a CSV file.

    `source` may be a path or a file-like object (for uploads); pass `name` with a file-like
    object so the format can be told from its extension.
    """
    label = name or (str(source) if isinstance(source, (str, Path)) else "upload")
    ext = Path(label).suffix.lower()
    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise InputError(f"File not found: {source}")
    if ext not in SUPPORTED:
        raise InputError(f"Unsupported file type '{ext or label}'. Use one of: {', '.join(sorted(SUPPORTED))}")
    try:
        if ext == ".csv":
            df = pd.read_csv(source)
        else:
            df = pd.read_excel(source, sheet_name=0 if sheet is None else sheet)
    except (ValueError, OSError) as exc:
        raise InputError(f"Could not read {Path(label).name}: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    unnamed = [c for c in df.columns if c.startswith("Unnamed:") and df[c].isna().all()]
    df = df.drop(columns=unnamed)
    if df.empty or len(df.columns) == 0:
        raise InputError(f"{Path(label).name} has no data rows")
    return df
