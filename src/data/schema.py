"""Canonical schema and leakage rules for the Phase 3 data layer.

The constants here are deliberately shared by the audit, build script and
tests so a feature cannot silently enter a model-facing table.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_FILES: dict[str, str] = {
    "K": "Crop_recommendation.csv",
    "B": "Crop recommendation dataset.csv",
    "C": "indian_agriculture_realistic_dataset.csv",
    "D": "india_district_crop_dataset_1997_2015.csv",
}

# Seven pre-sowing inputs used by the existing crop recommendation model.
CORE_FEATURES: list[str] = [
    "N",
    "P",
    "K",
    "ph",
    "temperature",
    "humidity",
    "rainfall",
]
CORE_FEATURE_UNITS: dict[str, str] = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "ph": "pH",
    "temperature": "degC",
    "humidity": "%",
    "rainfall": "mm per crop season",
}

CORE_ID_COLUMNS: list[str] = ["source", "source_row_id"]
CORE_LABEL_COLUMNS: list[str] = ["crop", "crop_raw", "crop_type"]
CORE_METADATA_COLUMNS: list[str] = [
    "season",
    "water_requirement_mm",
    "rainfall_available",
    "rainfall_basis",
    "nutrient_basis",
    "harmonisation",
    "soil_type",
    "water_source",
    "crop_duration_days",
]
CORE_COLUMNS: list[str] = (
    CORE_ID_COLUMNS + CORE_LABEL_COLUMNS + CORE_FEATURES + CORE_METADATA_COLUMNS
)

# D contains crop-composition and yield fields.  They describe the outcome we
# want to predict and therefore must never become model features.
D_LEAKAGE_COLUMNS: list[str] = [
    "dominant_crop",
    "dominant_share",
    "dominant_yield",
    "top3_crops",
    "crops_share_ge_10pct",
    "n_crops",
    "total_area_ha",
]

D_ID_COLUMNS: list[str] = [
    "district_key",
    "Dist_LGD",
    "state",
    "district",
    "crop_year",
    "season",
    "centroid_lat",
    "centroid_lon",
    "elevation_m",
]

# Soil properties are physical measurements, not yield/crop outcomes.
D_SOIL_030_COLUMNS: list[str] = [
    "soil_ph_h2o_0_30cm",
    "soil_total_n_g_kg_0_30cm",
    "soil_soc_g_kg_0_30cm",
    "soil_cec_cmol_kg_0_30cm",
    "soil_clay_pct_0_30cm",
    "soil_sand_pct_0_30cm",
    "soil_silt_pct_0_30cm",
    "soil_bulk_density_kg_dm3_0_30cm",
    "soil_org_c_density_kg_m3_0_30cm",
    "soil_coarse_frag_pct_0_30cm",
]

D_CLIMATE_COLUMNS: list[str] = [
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "humidity_pct",
    "rainfall_mm",
    "rain_days_proxy_mm_per_day",
    "solar_mj_m2_day",
    "wind_m_s",
    "annual_rainfall_mm",
    "annual_temp_mean_c",
    "annual_humidity_pct",
]

# Every non-leaking D column that may be retained in context.parquet.
D_CONTEXT_COLUMNS: list[str] = [
    column for column in (
        D_ID_COLUMNS
        + D_SOIL_030_COLUMNS
        + [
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
            "soil_filled_from_nearest",
        ]
        + D_CLIMATE_COLUMNS
    )
    if column not in D_LEAKAGE_COLUMNS
]

# C has many post-harvest or disease/health outcomes.  These are not inputs;
# they are either economics outputs or leakage for a suitability/econ model.
C_OUTCOME_COLUMNS: list[str] = [
    "Yield_tonnes_ha",
    "Yield_Unit",
    "Market_Price_Rs_per_unit",
    "Labor_Cost_Rs",
    "Fertilizer_Cost_Rs",
    "Irrigation_Cost_Rs",
    "Seed_Cost_Rs",
    "Machinery_Cost_Rs",
    "Pesticide_Cost_Rs",
    "Total_Cost_Rs",
    "Revenue_Rs",
    "Profit_Rs",
    "Profit_Margin_pct",
    "Pest_Pressure",
    "Pest_Status",
    "Disease_Risk",
    "Disease_Status",
    "Crop_Health_Score",
    "Crop_Health",
    "Risk_Score",
    "Risk_Level",
    "Water_Use_Efficiency",
    "Fertilizer_Productivity",
]

C_INPUT_CANDIDATES: list[str] = [
    "Soil_pH",
    "Organic_Carbon_pct",
    "Nitrogen_kg_ha",
    "Phosphorus_kg_ha",
    "Potassium_kg_ha",
    "Rainfall_mm",
    "Temperature_C",
    "Humidity_pct",
]

ECON_GROUP_COLUMNS: list[str] = ["crop", "state", "season"]

DISTRICT_PROFILE_GROUP_COLUMNS: list[str] = ["district_key", "season"]
