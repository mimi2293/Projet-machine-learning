"""Shared data loading for the AI4I 2020 project.

One place to read the CSV, harmonise column names and check the schema,
so every notebook (M1-M4) starts from the same table.
"""
from pathlib import Path

import pandas as pd

# Same renaming as the M3 notebook: the local CSV has units in brackets,
# the UCI loader used in M2 does not. We keep the short names everywhere.
COLUMN_ALIASES = {
    "UDI": "UID",
    "Air temperature [K]": "Air temperature",
    "Process temperature [K]": "Process temperature",
    "Rotational speed [rpm]": "Rotational speed",
    "Torque [Nm]": "Torque",
    "Tool wear [min]": "Tool wear",
}

TARGET = "Machine failure"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # never used as inputs (leakage)
IDENTIFIERS = ["UID", "Product ID"]                  # never used as inputs
NUMERICAL_FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]
CATEGORICAL_FEATURES = ["Type"]
RAW_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

EXPECTED_ROWS = 10_000
EXPECTED_FAILURES = 339


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: current folder) until data/ai4i2020.csv is found.

    This lets the same code run from the project root or from notebooks/.
    """
    start = Path.cwd() if start is None else Path(start)
    for folder in [start, *start.parents]:
        if (folder / "data" / "ai4i2020.csv").exists():
            return folder
    raise FileNotFoundError(
        "data/ai4i2020.csv not found. Run from the project root or from notebooks/."
    )


def load_ai4i(csv_path: Path) -> pd.DataFrame:
    """Read the CSV, rename columns and fail loudly if the data is not the expected file."""
    df = pd.read_csv(csv_path).rename(columns=COLUMN_ALIASES)

    expected_columns = IDENTIFIERS + RAW_FEATURES + [TARGET] + FAILURE_MODES
    missing = set(expected_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")
    if df.isna().any().any():
        raise ValueError("Unexpected missing values")
    if int(df[TARGET].sum()) != EXPECTED_FAILURES:
        raise ValueError(f"Expected {EXPECTED_FAILURES} failures, got {int(df[TARGET].sum())}")
    return df
