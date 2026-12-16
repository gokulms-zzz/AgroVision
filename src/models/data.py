"""Dataset loading and validation for the legacy v1 model.

The cleaning rules are intentionally identical to the original ``app.py`` so
that offline-trained artifacts reproduce the Phase 1 baseline exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.schema import FEATURES, TARGET


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load and clean ``Crop_recommendation.csv``.

    Raises the same user-facing errors as the pre-refactor implementation:
    a missing file, missing columns, no usable rows, too few crops, or a crop
    with too few examples for the stratified split and 5-fold KNN tuning.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            "Crop_recommendation.csv was not found. Keep it in the same folder as app.py."
        )

    data = pd.read_csv(path)
    required_columns = FEATURES + [TARGET]
    missing_columns = [name for name in required_columns if name not in data.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing_columns)
        )

    # Keep only the columns the model needs and clean any invalid rows.
    data = data[required_columns].copy()
    for name in FEATURES:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    data[TARGET] = data[TARGET].astype("string").str.strip()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=required_columns)

    if data.empty:
        raise ValueError("The CSV does not contain any complete, usable rows.")
    if data[TARGET].nunique() < 3:
        raise ValueError(
            "At least three different crop labels are needed for top-three results."
        )
    if data[TARGET].value_counts().min() < 5:
        raise ValueError(
            "Each crop needs enough examples for the stratified split and 5-fold KNN tuning."
        )

    return data
