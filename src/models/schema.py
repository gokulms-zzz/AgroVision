"""Shared schema constants for the legacy v1 crop-recommendation models.

These names must stay in sync with ``Crop_recommendation.csv``.  They are kept
in one place so training, evaluation, prediction, and the Streamlit UI all use
exactly the same feature order.
"""

from __future__ import annotations

FEATURES: list[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]
TARGET: str = "label"
INTEGER_FEATURES: set[str] = {"N", "P", "K"}

# Reproducibility settings from the original notebook/app.
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
KNN_K_VALUES: list[int] = list(range(1, 21))
KNN_CV_FOLDS: int = 5

MODEL_NAMES: tuple[str, ...] = ("Decision Tree", "KNN", "SVM", "Random Forest")
