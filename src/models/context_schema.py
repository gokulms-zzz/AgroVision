"""Schema constants for the Phase 5 Stage 2 district-context prior.

``context.parquet`` intentionally contains no crop outcome.  Phase 3 removed
``dominant_crop`` and every other D outcome so it could not leak into a feature
frame.  Phase 5 therefore keeps that table as the feature source and joins the
canonical ``dominant_crop`` label from raw D only when building the supervised
training view.
"""

from __future__ import annotations

from pathlib import Path

from src.data.schema import (
    D_CLIMATE_COLUMNS,
    D_LEAKAGE_COLUMNS,
    D_SOIL_030_COLUMNS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_FILES,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_PATH = PROJECT_ROOT / "configs" / "phase5.yaml"
CONTEXT_PATH = PROCESSED_DIR / "context.parquet"
RAW_D_PATH = PROJECT_ROOT / RAW_FILES["D"]

# All 0-5 cm and 0-30 cm soil columns requested for Stage 2.
SOIL_0_5_COLUMNS: list[str] = [
    "soil_ph_h2o_0_5cm",
    "soil_total_n_g_kg_0_5cm",
    "soil_soc_g_kg_0_5cm",
    "soil_cec_cmol_kg_0_5cm",
    "soil_clay_pct_0_5cm",
    "soil_sand_pct_0_5cm",
    "soil_silt_pct_0_5cm",
    "soil_bulk_density_kg_dm3_0_5cm",
    "soil_org_c_density_kg_m3_0_5cm",
    "soil_coarse_frag_pct_0_5cm",
]
SOIL_COLUMNS: list[str] = SOIL_0_5_COLUMNS + list(D_SOIL_030_COLUMNS)

# Exactly the requested weather/climate block, including annual normals.  The
# rain-day proxy and the soil-fill provenance flag are metadata, not features.
CLIMATE_COLUMNS: list[str] = [
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "humidity_pct",
    "rainfall_mm",
    "solar_mj_m2_day",
    "wind_m_s",
    "annual_rainfall_mm",
    "annual_temp_mean_c",
    "annual_humidity_pct",
]
# Keep the import used by downstream audits explicit.
assert set(CLIMATE_COLUMNS).issubset(set(D_CLIMATE_COLUMNS))

CONTEXT_NUMERIC_FEATURES: list[str] = [
    "centroid_lat",
    "centroid_lon",
    "elevation_m",
] + SOIL_COLUMNS + CLIMATE_COLUMNS
CONTEXT_CATEGORICAL_FEATURES: list[str] = ["season"]
CONTEXT_FEATURES: list[str] = (
    CONTEXT_NUMERIC_FEATURES + CONTEXT_CATEGORICAL_FEATURES
)

TARGET: str = "dominant_crop"
GROUP_KEY: str = "district_key"
YEAR_COLUMN: str = "crop_year"
SEASON_COLUMN: str = "season"
RARE_LABEL: str = "Other"
RANDOM_STATE: int = 42

# Identifiers, the group key, the year and every D outcome are forbidden as
# model inputs.  Latitude/longitude are allowed because they are requested
# context features, not row identifiers.
FORBIDDEN_CONTEXT_FEATURES: set[str] = set(D_LEAKAGE_COLUMNS) | {
    "district_key",
    "Dist_LGD",
    "state",
    "district",
    "crop_year",
    "source",
    "crop",
    "crop_raw",
    "crop_type",
    "soil_filled_from_nearest",
    "rain_days_proxy_mm_per_day",
}

MODEL_KEYS: tuple[str, ...] = (
    "lightgbm",
    "random_forest",
    "logistic_regression",
    "soft_voting",
)
DISPLAY_NAMES: dict[str, str] = {
    "baseline": "District+season mode baseline",
    "lightgbm": "LightGBM",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "soft_voting": "Soft-voting ensemble",
}

CONTEXT_MODEL_FILENAME = "context_model.joblib"
MODEL_CARD_FILENAME = "model_card.json"

# Common alternate API keys.  Canonical names are used internally.
INPUT_ALIASES: dict[str, str] = {
    "lat": "centroid_lat",
    "latitude": "centroid_lat",
    "lon": "centroid_lon",
    "lng": "centroid_lon",
    "longitude": "centroid_lon",
    "elevation": "elevation_m",
    "temp_mean": "temp_mean_c",
    "temperature": "temp_mean_c",
    "temp_max": "temp_max_c",
    "temp_min": "temp_min_c",
    "humidity": "humidity_pct",
    "rainfall": "rainfall_mm",
    "solar": "solar_mj_m2_day",
    "wind": "wind_m_s",
    "annual_rainfall": "annual_rainfall_mm",
    "annual_temp": "annual_temp_mean_c",
    "annual_humidity": "annual_humidity_pct",
}


def validate_context_features(columns: list[str] | None = None) -> None:
    """Raise if a feature list contains an identifier, year or D outcome."""
    selected = CONTEXT_FEATURES if columns is None else list(columns)
    bad = sorted(set(selected) & FORBIDDEN_CONTEXT_FEATURES)
    if bad:
        raise ValueError(f"Leakage/label columns in context features: {bad}")
    missing = sorted(set(CONTEXT_FEATURES) - set(selected))
    if missing:
        raise ValueError(f"Context feature list is missing required columns: {missing}")
