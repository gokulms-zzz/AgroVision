"""Build harmonised core, context, economics and district-profile tables."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.aliases import canonicalize, load_aliases
from src.data.schema import (
    CORE_COLUMNS,
    CORE_FEATURES,
    D_CLIMATE_COLUMNS,
    D_CONTEXT_COLUMNS,
    D_LEAKAGE_COLUMNS,
    D_SOIL_030_COLUMNS,
    DISTRICT_PROFILE_GROUP_COLUMNS,
    ECON_GROUP_COLUMNS,
    PROCESSED_DIR,
    RAW_FILES,
    REPORTS_DIR,
)

SEASON_ORDER = {
    "Kharif": 1,
    "Rabi": 2,
    "Summer": 3,
    "Autumn": 4,
    "Winter": 5,
    "Whole Year": 6,
    "Year-round": 7,
    "Perennial": 8,
}


def normalise_season(value: object) -> str | None:
    """Return a stable display label for every season spelling in the sources."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    key = text.lower().replace("_", " ").replace("-", " ")
    mapping = {
        "kharif": "Kharif",
        "rabi": "Rabi",
        "zaid": "Zaid",
        "summer": "Summer",
        "autumn": "Autumn",
        "winter": "Winter",
        "whole year": "Whole Year",
        "year round": "Year-round",
        "year-round": "Year-round",
        "perennial": "Perennial",
    }
    return mapping.get(key, text.title())


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def load_raw_frames(root: Path) -> dict[str, pd.DataFrame]:
    """Load all four raw datasets without altering them."""
    frames = {}
    for dataset, filename in RAW_FILES.items():
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing raw dataset {dataset}: {path}")
        frames[dataset] = _read_csv(path)
    return frames


def _source_ids(count: int, prefix: str) -> list[str]:
    return [f"{prefix}_{index:06d}" for index in range(1, count + 1)]


def build_core(
    frames: dict[str, pd.DataFrame],
    aliases: pd.DataFrame,
) -> pd.DataFrame:
    """Build K+B core rows; C is deliberately excluded (see schema_map.yaml).

    K and B share the same soil-nutrient basis for N/P/K.  B has no rainfall
    column, so rainfall is null and explicitly flagged, never imputed here.
    """
    k = canonicalize(frames["K"], "K", "label", aliases)
    b = canonicalize(frames["B"], "B", "CROPS", aliases)

    k_core = pd.DataFrame(
        {
            "source": "K",
            "source_row_id": _source_ids(len(k), "K"),
            "crop": k["crop"],
            "crop_raw": k["crop_raw"],
            "crop_type": k["crop_type"],
            "season": None,
            "N": pd.to_numeric(k["N"], errors="coerce"),
            "P": pd.to_numeric(k["P"], errors="coerce"),
            "K": pd.to_numeric(k["K"], errors="coerce"),
            "ph": pd.to_numeric(k["ph"], errors="coerce"),
            "temperature": pd.to_numeric(k["temperature"], errors="coerce"),
            "humidity": pd.to_numeric(k["humidity"], errors="coerce"),
            "rainfall": pd.to_numeric(k["rainfall"], errors="coerce"),
            "water_requirement_mm": np.nan,
            "rainfall_available": True,
            "rainfall_basis": "seasonal_total_mm",
            "nutrient_basis": "soil_available_kg_ha",
            "harmonisation": "none",
            "soil_type": None,
            "water_source": None,
            "crop_duration_days": np.nan,
        }
    )

    b_core = pd.DataFrame(
        {
            "source": "B",
            "source_row_id": _source_ids(len(b), "B"),
            "crop": b["crop"],
            "crop_raw": b["crop_raw"],
            "crop_type": b["crop_type"],
            "season": b["SEASON"].map(normalise_season),
            "N": pd.to_numeric(b["N"], errors="coerce"),
            "P": pd.to_numeric(b["P"], errors="coerce"),
            "K": pd.to_numeric(b["K"], errors="coerce"),
            "ph": pd.to_numeric(b["SOIL_PH"], errors="coerce"),
            "temperature": pd.to_numeric(b["TEMP"], errors="coerce"),
            "humidity": pd.to_numeric(b["RELATIVE_HUMIDITY"], errors="coerce"),
            "rainfall": np.nan,
            "water_requirement_mm": pd.to_numeric(b["WATERREQUIRED"], errors="coerce"),
            "rainfall_available": False,
            "rainfall_basis": "not_reported",
            "nutrient_basis": "soil_available_kg_ha",
            "harmonisation": "none",
            "soil_type": b["SOIL"].astype(str).str.strip(),
            "water_source": b["WATER_SOURCE"].astype(str).str.strip(),
            "crop_duration_days": pd.to_numeric(b["CROPDURATION"], errors="coerce"),
        }
    )

    core = pd.concat([k_core, b_core], ignore_index=True)
    core = core[CORE_COLUMNS]

    if core["crop"].isna().any():
        raise ValueError("Core table contains a missing crop label.")
    missing_features = [
        column for column in CORE_FEATURES if column not in core.columns
    ]
    if missing_features:
        raise ValueError(f"Core table is missing features: {missing_features}")
    return core


def build_context(d: pd.DataFrame) -> pd.DataFrame:
    """Keep D's district/climate/soil context and remove all outcome leakage."""
    missing = [column for column in D_CONTEXT_COLUMNS if column not in d.columns]
    if missing:
        raise ValueError(f"D is missing context columns: {missing}")
    context = d.loc[:, D_CONTEXT_COLUMNS].copy()
    context["season"] = context["season"].map(normalise_season)
    context["crop_year"] = pd.to_numeric(context["crop_year"], errors="coerce").astype("Int64")
    context["source"] = "D"

    leaked = [column for column in D_LEAKAGE_COLUMNS if column in context.columns]
    if leaked:
        raise ValueError(f"Leakage columns survived into context: {leaked}")
    return context


def build_econ(c: pd.DataFrame, aliases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise C yields/economics and aggregate by crop, state, season.

    Returns ``(aggregate, row_level)``.  Absolute profit values are retained for
    traceability but explicitly flagged as synthetic/non-bankable because C's
    margins, implied prices and profit identity are not economically credible.
    """
    c = canonicalize(c, "C", "Crop", aliases)
    c = c.rename(
        columns={
            "State": "state",
            "District": "district",
            "Year": "crop_year",
            "Month": "month",
        }
    )
    c["source"] = "C"
    c["season"] = c["Crop_Season"].map(normalise_season)
    c["yield_unit"] = c["Yield_Unit"].astype(str).str.strip()
    c["yield_comparable"] = c["yield_unit"].isin(["tonnes/ha", "kg/ha"])
    c["yield_t_ha"] = np.select(
        [
            c["yield_unit"].eq("tonnes/ha"),
            c["yield_unit"].eq("kg/ha"),
        ],
        [
            pd.to_numeric(c["Yield_tonnes_ha"], errors="coerce"),
            pd.to_numeric(c["Yield_tonnes_ha"], errors="coerce") / 1000.0,
        ],
        default=np.nan,
    )
    c["yield_raw"] = pd.to_numeric(c["Yield_tonnes_ha"], errors="coerce")
    c["farm_size_ha"] = pd.to_numeric(c["Farm_Size_ha"], errors="coerce")
    c["profit_per_ha"] = pd.to_numeric(c["Profit_Rs"], errors="coerce") / c["farm_size_ha"]
    c["revenue_per_ha"] = pd.to_numeric(c["Revenue_Rs"], errors="coerce") / c["farm_size_ha"]
    c["total_cost_per_ha"] = (
        pd.to_numeric(c["Total_Cost_Rs"], errors="coerce") / c["farm_size_ha"]
    )
    c["profit_margin_pct"] = pd.to_numeric(c["Profit_Margin_pct"], errors="coerce")
    c["risk_score"] = pd.to_numeric(c["Risk_Score"], errors="coerce")
    c["risk_level"] = c["Risk_Level"].astype(str).str.strip()

    # C's Profit_Rs is not always Revenue_Rs - Total_Cost_Rs.  Preserve both the
    # farm-level and per-hectare discrepancy as first-class flags instead of
    # "fixing" either column.  The consistency tolerance is applied at farm
    # level because that is the unit in which the three source values are given.
    c["profit_identity_error_farm_rs"] = (
        pd.to_numeric(c["Revenue_Rs"], errors="coerce")
        - pd.to_numeric(c["Total_Cost_Rs"], errors="coerce")
        - pd.to_numeric(c["Profit_Rs"], errors="coerce")
    )
    c["profit_identity_ok"] = c["profit_identity_error_farm_rs"].abs() <= 1.0
    c["profit_identity_error_per_ha_rs"] = (
        c["profit_identity_error_farm_rs"] / c["farm_size_ha"]
    )
    c["profit_identity_status"] = np.where(
        c["profit_identity_ok"], "consistent", "inconsistent_gt_1_rs"
    )
    c["economics_quality"] = np.where(
        c["profit_margin_pct"] > 90.0,
        "synthetic_margin_gt_90pct",
        "review_margin",
    )
    c["profit_comparable_across_crops"] = c["yield_comparable"]

    row_columns = [
        "source",
        "Farm_ID",
        "crop",
        "crop_raw",
        "crop_type",
        "state",
        "district",
        "season",
        "crop_year",
        "month",
        "yield_raw",
        "yield_unit",
        "yield_t_ha",
        "yield_comparable",
        "farm_size_ha",
        "profit_per_ha",
        "revenue_per_ha",
        "total_cost_per_ha",
        "profit_margin_pct",
        "risk_score",
        "risk_level",
        "profit_identity_error_farm_rs",
        "profit_identity_error_per_ha_rs",
        "profit_identity_ok",
        "profit_identity_status",
        "economics_quality",
        "profit_comparable_across_crops",
    ]
    econ_rows = c[row_columns].copy()

    grouped = c.groupby(ECON_GROUP_COLUMNS, dropna=False)
    aggregate = grouped.agg(
        source=("source", "first"),
        n_rows=("Farm_ID", "size"),
        n_yield_comparable=("yield_comparable", "sum"),
        n_districts=("district", "nunique"),
        n_crop_years=("crop_year", "nunique"),
        yield_units=("yield_unit", lambda values: ", ".join(sorted(set(values.dropna())))),
        median_yield_t_ha=("yield_t_ha", "median"),
        median_profit_per_ha=("profit_per_ha", "median"),
        median_revenue_per_ha=("revenue_per_ha", "median"),
        median_total_cost_per_ha=("total_cost_per_ha", "median"),
        median_profit_margin_pct=("profit_margin_pct", "median"),
        median_risk_score=("risk_score", "median"),
        risk_level_mode=(
            "risk_level",
            lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown",
        ),
        crop_type=("crop_type", "first"),
        profit_identity_consistent=("profit_identity_ok", "all"),
        n_profit_identity_inconsistent=(
            "profit_identity_ok",
            lambda values: int((~values).sum()),
        ),
        max_profit_identity_error_farm_rs=(
            "profit_identity_error_farm_rs",
            lambda values: float(values.abs().max()),
        ),
        max_profit_identity_error_per_ha_rs=(
            "profit_identity_error_per_ha_rs",
            lambda values: float(values.abs().max()),
        ),
    ).reset_index()

    aggregate["n_noncomparable_yield"] = (
        aggregate["n_rows"] - aggregate["n_yield_comparable"]
    )
    aggregate["yield_comparable"] = aggregate["n_yield_comparable"] > 0
    aggregate["small_sample"] = aggregate["n_rows"] < 5
    aggregate["yield_unit_mixed"] = aggregate["yield_units"].str.contains(",")
    aggregate["economics_quality"] = np.where(
        aggregate["median_profit_margin_pct"] > 90.0,
        "synthetic_margin_gt_90pct",
        "review_margin",
    )
    aggregate["profit_interpretation"] = np.where(
        aggregate["economics_quality"].eq("synthetic_margin_gt_90pct"),
        "relative_only",
        "review_before_use",
    )
    aggregate["profit_comparable_across_crops"] = aggregate["yield_comparable"]

    for metric, source in [
        ("yield_pct_rank", "median_yield_t_ha"),
        ("profit_pct_rank", "median_profit_per_ha"),
        ("risk_pct_rank", "median_risk_score"),
    ]:
        aggregate[metric] = aggregate[source].rank(pct=True, method="average") * 100.0

    for suffix, group_columns in [
        ("within_crop", ["crop"]),
        ("within_state_season", ["state", "season"]),
    ]:
        for metric, source in [
            ("yield_pct_rank", "median_yield_t_ha"),
            ("profit_pct_rank", "median_profit_per_ha"),
            ("risk_pct_rank", "median_risk_score"),
        ]:
            aggregate[f"{metric}_{suffix}"] = aggregate.groupby(group_columns)[
                source
            ].transform(lambda values: values.rank(pct=True, method="average") * 100.0)

    aggregate["risk_safety_pct"] = 100.0 - aggregate["risk_pct_rank"]
    aggregate["risk_safety_pct_within_state_season"] = (
        100.0 - aggregate["risk_pct_rank_within_state_season"]
    )
    aggregate = aggregate.sort_values(
        ["crop", "state", "season"], kind="stable"
    ).reset_index(drop=True)
    econ_rows = econ_rows.sort_values(
        ["crop", "state", "season"], kind="stable"
    ).reset_index(drop=True)
    return aggregate, econ_rows


def build_district_profile(d: pd.DataFrame, core: pd.DataFrame) -> pd.DataFrame:
    """Build district × season soil/climate normals plus input priors.

    D supplies pH and climate normals.  It does not contain compatible P/K and
    only total (not plant-available) N, so N/P/K auto-fill values are pooled
    K+B medians, explicitly labelled as priors rather than district soil tests.
    """
    soil_columns = list(D_SOIL_030_COLUMNS)
    static_columns = [
        "state",
        "district",
        "centroid_lat",
        "centroid_lon",
        "elevation_m",
    ]
    soil = d.groupby("district_key", dropna=False).agg(
        **{column: (column, "mean") for column in soil_columns},
        **{column: (column, "first") for column in static_columns},
        soil_fill_note=(
            "soil_filled_from_nearest",
            lambda values: (
                str(values.dropna().iloc[0]) if values.notna().any() else "native"
            ),
        ),
    ).reset_index()

    climate = d.groupby(DISTRICT_PROFILE_GROUP_COLUMNS, dropna=False).agg(
        temperature=("temp_mean_c", "median"),
        temp_max=("temp_max_c", "median"),
        temp_min=("temp_min_c", "median"),
        humidity=("humidity_pct", "median"),
        rainfall=("rainfall_mm", "median"),
        rain_days_proxy=("rain_days_proxy_mm_per_day", "median"),
        solar_mj_m2_day=("solar_mj_m2_day", "median"),
        wind_m_s=("wind_m_s", "median"),
        annual_rainfall_mm=("annual_rainfall_mm", "median"),
        annual_temp_mean_c=("annual_temp_mean_c", "median"),
        annual_humidity_pct=("annual_humidity_pct", "median"),
        climate_rows=("temp_mean_c", "size"),
        climate_years=("crop_year", "nunique"),
    ).reset_index()
    climate["season"] = climate["season"].map(normalise_season)

    profile = climate.merge(soil, on="district_key", how="left", validate="many_to_one")
    profile["ph"] = profile["soil_ph_h2o_0_30cm"]
    profile["lat"] = profile["centroid_lat"]
    profile["lon"] = profile["centroid_lon"]
    profile["season_order"] = profile["season"].map(SEASON_ORDER).fillna(99).astype(int)
    profile["profile_source"] = "D"
    profile["ph_source"] = "soil_ph_h2o_0_30cm"

    pooled = core[["N", "P", "K"]].median(numeric_only=True)
    profile["N_prior"] = float(pooled["N"])
    profile["P_prior"] = float(pooled["P"])
    profile["K_prior"] = float(pooled["K"])
    profile["N_prior_source"] = "K+B pooled median; D has only total N, not plant-available N"
    profile["P_prior_source"] = "K+B pooled median; D has no P measurement"
    profile["K_prior_source"] = "K+B pooled median; D has no K measurement"
    profile["autofill_fields"] = (
        "ph,temperature,humidity,rainfall,N_prior,P_prior,K_prior"
    )
    profile["autofill_caveat"] = (
        "N/P/K are priors, not district soil tests; replace with a soil test "
        "or crop-specific recommendation when available."
    )
    profile = profile.sort_values(
        ["state", "district", "season_order"], kind="stable"
    ).reset_index(drop=True)
    return profile


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write a deterministic, compressed parquet table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    if not path.exists() or path.stat().st_size == 0:
        raise OSError(f"Parquet write failed: {path}")


def build_all(root: Path) -> dict[str, Any]:
    """Load raw data, build all four outputs and write a manifest."""
    frames = load_raw_frames(root)
    aliases = load_aliases(root / "configs" / "crop_aliases.csv")

    core = build_core(frames, aliases)
    context = build_context(frames["D"])
    econ, econ_rows = build_econ(frames["C"], aliases)
    profile = build_district_profile(frames["D"], core)

    outputs = {
        "core": PROCESSED_DIR / "core.parquet",
        "context": PROCESSED_DIR / "context.parquet",
        "econ": PROCESSED_DIR / "econ.parquet",
        "district_profile": PROCESSED_DIR / "district_profile.parquet",
        "econ_rows": PROCESSED_DIR / "econ_rows.parquet",
    }
    for name, path in outputs.items():
        frame = {
            "core": core,
            "context": context,
            "econ": econ,
            "district_profile": profile,
            "econ_rows": econ_rows,
        }[name]
        write_parquet(frame, path)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alias_rows": int(len(aliases)),
        "canonical_crops": int(aliases["canonical_name"].nunique()),
        "review_alias_rows": int(aliases["review_needed"].sum()),
        "core": {
            "rows": int(len(core)),
            "by_source": {
                str(key): int(value) for key, value in core["source"].value_counts().items()
            },
            "canonical_crops": int(core["crop"].nunique()),
            "columns": int(core.shape[1]),
            "features": CORE_FEATURES,
            "rainfall_null_rows": int(core["rainfall"].isna().sum()),
            "c_excluded": {
                "rows": int(len(frames["C"])),
                "reason": (
                    "C N/P/K are near-constant across crops/states and are not "
                    "compatible with K/B soil-available nutrients; no defensible "
                    "conversion was applied."
                ),
            },
        },
        "context": {
            "rows": int(len(context)),
            "districts": int(context["district_key"].nunique()),
            "leakage_columns_dropped": D_LEAKAGE_COLUMNS,
        },
        "econ": {
            "aggregate_rows": int(len(econ)),
            "row_level_rows": int(len(econ_rows)),
            "yield_noncomparable_rows": int((~econ_rows["yield_comparable"]).sum()),
            "groups_with_noncomparable_yield": int((~econ["yield_comparable"]).sum()),
            "groups_relative_only": int(econ["profit_interpretation"].eq("relative_only").sum()),
            "groups_review_before_use": int(
                econ["profit_interpretation"].eq("review_before_use").sum()
            ),
            "groups_profit_identity_inconsistent": int(
                (~econ["profit_identity_consistent"]).sum()
            ),
            "rows_profit_identity_inconsistent": int(
                (~econ_rows["profit_identity_ok"]).sum()
            ),
            "max_profit_identity_error_per_ha_rs": float(
                econ["max_profit_identity_error_per_ha_rs"].max()
            ),
            "max_profit_identity_error_farm_rs": float(
                econ["max_profit_identity_error_farm_rs"].max()
            ),
            "crops_absent_from_core": sorted(set(econ["crop"]) - set(core["crop"])),
        },
        "district_profile": {
            "rows": int(len(profile)),
            "districts": int(profile["district_key"].nunique()),
            "seasons": sorted(profile["season"].dropna().unique().tolist()),
        },
        "files": {
            name: {
                "path": str(path.relative_to(root)).replace("\\", "/"),
                "rows": int(len({
                    "core": core,
                    "context": context,
                    "econ": econ,
                    "district_profile": profile,
                    "econ_rows": econ_rows,
                }[name])),
                "columns": int({
                    "core": core,
                    "context": context,
                    "econ": econ,
                    "district_profile": profile,
                    "econ_rows": econ_rows,
                }[name].shape[1]),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
            for name, path in outputs.items()
        },
    }
    manifest_path = REPORTS_DIR / "data_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
