"""Schema and artifact constants for the Phase 4 core-suitability model.

The model predicts one of the canonical ``core.parquet`` crops from
pre-sowing soil/climate inputs.  Optional categorical inputs may be supplied;
the pipeline always accepts a frame that omits them by filling them with
missing values, which the preprocessing imputer handles.
"""

from __future__ import annotations

from pathlib import Path

from src.data.schema import CORE_FEATURES, D_LEAKAGE_COLUMNS, PROCESSED_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_PATH = PROJECT_ROOT / "configs" / "tuning.yaml"
CORE_PATH = PROCESSED_DIR / "core.parquet"

NUMERIC_FEATURES: list[str] = list(CORE_FEATURES)
OPTIONAL_FEATURES: list[str] = ["soil_type", "season", "water_source"]
CATEGORICAL_FEATURES: list[str] = list(OPTIONAL_FEATURES)
FEATURE_SETS: tuple[str, ...] = ("numeric", "numeric_optional")

TARGET: str = "crop"
RANDOM_STATE: int = 42

# The feature list must never contain a D outcome column or the label itself.
FORBIDDEN_FEATURES: set[str] = set(D_LEAKAGE_COLUMNS) | {
    "crop",
    "crop_raw",
    "crop_type",
    "source",
    "source_row_id",
    "rainfall_available",
    "rainfall_basis",
}

MODEL_KEYS: tuple[str, ...] = (
    "decision_tree",
    "random_forest",
    "knn",
    "svm",
    "logistic_regression",
    "gaussian_nb",
    "lightgbm",
    "xgboost",
    "mlp",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "svm": "SVM (RBF)",
    "logistic_regression": "Logistic Regression",
    "gaussian_nb": "Gaussian Naive Bayes",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "mlp": "MLP",
}

SCALED_MODEL_KEYS: set[str] = {
    "knn",
    "svm",
    "logistic_regression",
    "mlp",
}

# Canonical aliases accepted by ``predict_core.predict_top_k``.
INPUT_ALIASES: dict[str, str] = {
    "pH": "ph",
    "PH": "ph",
    "ph_h2o": "ph",
    "temperature_c": "temperature",
    "temp": "temperature",
    "humidity_pct": "humidity",
    "rainfall_mm": "rainfall",
    "soil": "soil_type",
    "water": "water_source",
}

BEST_SINGLE_FILENAME = "core_best_single.joblib"
BEST_ENSEMBLE_FILENAME = "core_best_ensemble.joblib"
MODEL_CARD_FILENAME = "model_card.json"


def feature_columns(feature_set: str) -> list[str]:
    """Return the ordered model input columns for a named feature set."""
    if feature_set == "numeric":
        return list(NUMERIC_FEATURES)
    if feature_set == "numeric_optional":
        return list(NUMERIC_FEATURES) + list(OPTIONAL_FEATURES)
    raise ValueError(f"Unknown feature set: {feature_set!r}")


def validate_feature_set(feature_set: str) -> None:
    """Raise if a feature set would introduce a forbidden/leaky column."""
    columns = feature_columns(feature_set)
    bad = sorted(set(columns) & FORBIDDEN_FEATURES)
    if bad:
        raise ValueError(f"Leakage/label columns in feature set {feature_set}: {bad}")
