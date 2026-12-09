"""
Step 2 - Dataset identification and collection: audit of AI4I 2020.

Reproduces every figure quoted in the Step 2 section of the report.
Usage:  python notebooks/M1_Data_Audit_Elie.py [path/to/ai4i2020.csv]
        (works from any folder: without argument, data/ai4i2020.csv is found
         by walking up from this script's folder)
Only pandas is required. The script is deterministic (no random component).
"""
import sys
from pathlib import Path

import pandas as pd


def default_csv_path() -> Path:
    """data/ai4i2020.csv located from this script's folder, not from the current folder."""
    script_dir = Path(__file__).resolve().parent
    for folder in [script_dir, *script_dir.parents]:
        candidate = folder / "data" / "ai4i2020.csv"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("data/ai4i2020.csv not found above " + str(script_dir))


CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else default_csv_path()

TARGET = "Machine failure"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]       # failure modes (leakage!)
IDS = ["UDI", "Product ID"]                        # identifiers, no predictive value
NUM_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CAT_FEATURES = ["Type"]


def section(title: str) -> None:
    print(f"\n=== {title} ===")


df = pd.read_csv(CSV_PATH)

# ---------------------------------------------------------------- 1. Structure
section("1. Structure and quality")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(df.dtypes.to_string())
print(f"Missing values (total): {int(df.isna().sum().sum())}")
print(f"UDI unique: {df['UDI'].is_unique} | Product ID unique: {df['Product ID'].is_unique}")
print(f"Duplicated rows: {int(df.duplicated().sum())}")

# ---------------------------------------------------------------- 2. Features
section("2. Features")
print("Type distribution (count / share):")
vc = df["Type"].value_counts()
print(pd.concat([vc, (vc / len(df)).round(3)], axis=1, keys=["count", "share"]).to_string())
print("\nNumeric features (min / max / mean / std):")
print(df[NUM_FEATURES].agg(["min", "max", "mean", "std"]).T.round(2).to_string())

# ---------------------------------------------------------------- 3. Target
section("3. Target and class imbalance")
n_pos = int(df[TARGET].sum())
n = len(df)
print(f"Failures: {n_pos} / {n} = {n_pos / n:.2%}")
print(f"Healthy per failure: {(n - n_pos) / n_pos:.1f}")
print(f"Accuracy of a constant 'no failure' classifier: {(n - n_pos) / n:.2%}")
print("\nFailure rate by Type:")
print(df.groupby("Type")[TARGET].agg(["sum", "mean"]).round(4).to_string())

# ---------------------------------------------------------------- 4. Modes / leakage
section("4. Failure modes (leakage risk) and label consistency")
print("Positives per mode:")
print(df[MODES].sum().to_string())
any_mode = df[MODES].sum(axis=1) > 0
fail = df[TARGET] == 1
print(f"\nRows with at least one mode flag      : {int(any_mode.sum())}")
print(f"Rows with Machine failure = 1         : {int(fail.sum())}")
print(f"Mode flag but Machine failure = 0     : {int((any_mode & ~fail).sum())}")
print(f"  -> breakdown by mode: {df.loc[any_mode & ~fail, MODES].sum().to_dict()}")
print(f"Machine failure = 1 but no mode flag  : {int((~any_mode & fail).sum())}")
print(f"RNF = 1 and Machine failure = 1       : {int(((df['RNF'] == 1) & fail).sum())}")

# Why the modes must be excluded: the target is (almost) their logical OR.
print(f"\nShare of failures explained by >=1 mode flag: {(any_mode & fail).sum() / fail.sum():.2%}")

# ---------------------------------------------------------------- 5. Final feature set
section("5. Feature set retained for modelling")
FEATURES = CAT_FEATURES + NUM_FEATURES
print(f"X columns ({len(FEATURES)}): {FEATURES}")
print(f"Dropped identifiers: {IDS}")
print(f"Dropped for leakage: {MODES}")
print(f"y column: {TARGET}")
assert not set(FEATURES) & set(MODES + IDS + [TARGET]), "leakage in feature set"
