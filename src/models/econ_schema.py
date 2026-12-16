"""Schema constants for the Phase 5 Stage 3 relative-economics table.

Only relative percentiles, sample counts and High/Medium/Low bands leave this
layer.  Absolute C profit, revenue, cost and margin values are never written to
the model-facing table or returned by the lookup API.
"""

from __future__ import annotations

from pathlib import Path

from src.data.schema import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_PATH = PROJECT_ROOT / "configs" / "phase5.yaml"

ECON_TABLE_FILENAME = "econ_table.parquet"
YIELD_MODEL_FILENAME = "econ_yield_model.joblib"

ECON_TABLE_COLUMNS: list[str] = [
    "crop",
    "state",
    "season",
    "profit_percentile",
    "risk_percentile",
    "profit_band",
    "risk_band",
    "sample_count",
    "comparison_size",
    "single_crop_group",
    "small_sample",
    "relative_only",
    "source",
]

# Column names that would indicate an absolute currency value escaped Stage 3.
FORBIDDEN_ECON_COLUMNS: set[str] = {
    "profit_per_ha",
    "median_profit_per_ha",
    "median_revenue_per_ha",
    "median_total_cost_per_ha",
    "profit_margin_pct",
    "median_profit_margin_pct",
    "profit_rs",
    "revenue_rs",
    "total_cost_rs",
    "rupees",
    "inr",
}

INDICATIVE_BANDS: tuple[str, ...] = ("Low", "Medium", "High")
DEFAULT_NEUTRAL_PERCENTILE: float = 50.0
DEFAULT_PROFIT_HIGH: float = 66.6666667
DEFAULT_PROFIT_LOW: float = 33.3333333
DEFAULT_RISK_HIGH: float = 66.6666667
DEFAULT_RISK_LOW: float = 33.3333333
DEFAULT_SMALL_SAMPLE_ROWS: int = 30


def band_for_percentile(
    value: float,
    *,
    high: float,
    low: float,
    labels: tuple[str, str, str] = INDICATIVE_BANDS,
) -> str:
    """Map a 0-100 percentile to Low/Medium/High with explicit thresholds.

    Percentiles from a three-row group are 33.333..., 66.666... and 100.  A
    tiny tolerance keeps those exact tertile values on the intended side of the
    threshold despite floating-point representation.
    """
    tolerance = 1e-6
    if value >= float(high) - tolerance:
        return labels[2]
    if value <= float(low) + tolerance:
        return labels[0]
    return labels[1]


def risk_band_for_percentile(
    value: float,
    *,
    high: float = DEFAULT_RISK_HIGH,
    low: float = DEFAULT_RISK_LOW,
) -> str:
    """Risk percentile rises with risk, so High means high risk."""
    return band_for_percentile(value, high=high, low=low)


def profit_band_for_percentile(
    value: float,
    *,
    high: float = DEFAULT_PROFIT_HIGH,
    low: float = DEFAULT_PROFIT_LOW,
) -> str:
    """Profit percentile rises with relative profit."""
    return band_for_percentile(value, high=high, low=low)


def validate_no_absolute_currency(columns: list[str]) -> None:
    """Raise when a table column looks like an absolute rupee/return field."""
    lowered = {str(column).strip().lower() for column in columns}
    bad = sorted(lowered & FORBIDDEN_ECON_COLUMNS)
    if bad:
        raise ValueError(f"Absolute economics columns are forbidden: {bad}")
