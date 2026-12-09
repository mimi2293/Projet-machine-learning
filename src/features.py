"""Physics-based features, computed row by row.

These use only the values of the same row, with fixed formulas and no
fitted parameter, so they cannot leak information between train and test.
Formulas are identical to the M3 notebook.
"""
import numpy as np
import pandas as pd

PHYSICAL_FEATURES = [
    "Temperature difference [K]",
    "Mechanical power [W]",
    "Wear-torque indicator [min*Nm]",
]


def add_physical_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `raw` with the three physical features added."""
    return raw.assign(**{
        # Heat dissipation failures (HDF) depend on this gap.
        "Temperature difference [K]": raw["Process temperature"] - raw["Air temperature"],
        # Power = torque x angular speed (rpm -> rad/s). Linked to power failures (PWF).
        "Mechanical power [W]": raw["Torque"] * 2 * np.pi * raw["Rotational speed"] / 60,
        # Overstrain failures (OSF) depend on wear x torque.
        "Wear-torque indicator [min*Nm]": raw["Tool wear"] * raw["Torque"],
    })
