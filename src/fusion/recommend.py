"""Phase 6 fusion engine, explanations and fertilizer guidance.

The public entry point is :func:`recommend`.  It combines three independent
signals:

* ``P_core`` from the Phase 4 core-suitability model,
* ``P_context`` from the Phase 5 Stage 2 district-context prior,
* a relative-economics term derived from the Stage 3 percentile table.

Missing user inputs are filled from ``district_profile.parquet`` (district,
then state, then national medians).  The response never contains an absolute
rupee value; economics is exposed only as percentiles and High/Medium/Low
indicative bands.
"""

from __future__ import annotations

import copy
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.aliases import normalise_crop_name
from src.data.build import normalise_season
from src.data.schema import PROCESSED_DIR, PROJECT_ROOT, RAW_FILES
from src.models.context_schema import CONTEXT_FEATURES
from src.models.core_schema import NUMERIC_FEATURES, OPTIONAL_FEATURES
from src.models.econ_table import (
    load_econ_table,
    lookup_economics,
)
from src.models.predict_context import load_context_bundle
from src.models.predict_core import load_core_bundle

PROFILE_PATH = PROCESSED_DIR / "district_profile.parquet"
ECON_TABLE_PATH = PROJECT_ROOT / "models" / "econ_table.parquet"
CORE_PATH = PROCESSED_DIR / "core.parquet"
CONTEXT_PATH = PROCESSED_DIR / "context.parquet"
RAW_D_PATH = PROJECT_ROOT / RAW_FILES["D"]
CONFIG_PATH = PROJECT_ROOT / "configs" / "fusion.yaml"

ALL_SEASONS: tuple[str, ...] = (
    "Kharif",
    "Rabi",
    "Summer",
    "Autumn",
    "Winter",
    "Whole Year",
)
YEAR_ROUND_SEASONS: frozenset[str] = frozenset(
    {"Whole Year", "Year-round", "Perennial"}
)
ECON_YEAR_ROUND_SEASONS: tuple[str, ...] = ("Year-round", "Perennial")
NUMERIC_FIELDS: tuple[str, ...] = tuple(NUMERIC_FEATURES)
FIELD_LABELS: dict[str, str] = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "ph": "pH",
    "temperature": "Temperature",
    "humidity": "Humidity",
    "rainfall": "Rainfall",
}
FIELD_UNITS: dict[str, str] = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "ph": "",
    "temperature": "°C",
    "humidity": "%",
    "rainfall": "mm",
}

# Case-insensitive input aliases.  The canonical names are the seven Phase 4
# numeric fields plus the optional categoricals and the location/context keys.
INPUT_ALIASES: dict[str, str] = {
    "n": "N",
    "nitrogen": "N",
    "p": "P",
    "phosphorus": "P",
    "k": "K",
    "potassium": "K",
    "ph": "ph",
    "soil_ph": "ph",
    "soil ph": "ph",
    "temperature": "temperature",
    "temp": "temperature",
    "temp_mean": "temperature",
    "mean_temp": "temperature",
    "humidity": "humidity",
    "rainfall": "rainfall",
    "rain": "rainfall",
    "soil_type": "soil_type",
    "soil": "soil_type",
    "soil type": "soil_type",
    "season": "season",
    "water_source": "water_source",
    "water": "water_source",
    "water source": "water_source",
    "state": "state",
    "district": "district",
    "district_key": "district_key",
    "lat": "centroid_lat",
    "latitude": "centroid_lat",
    "lon": "centroid_lon",
    "lng": "centroid_lon",
    "longitude": "centroid_lon",
    "elevation": "elevation_m",
    "elevation_m": "elevation_m",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "fusion": {
        "weights": {"core": 0.45, "context": 0.40, "econ": 0.15},
        "lambda_risk": 0.50,
        "top_k": 5,
        "season_filter": True,
        "confidence": {
            "high_margin": 0.06,
            "low_margin": 0.02,
            "high_agreement": 0.67,
            "low_agreement": 0.34,
        },
        "disclaimer": (
            "Indicative decision support only. It is not a field trial, a yield "
            "forecast, or a substitute for local agronomic advice."
        ),
    },
    "tuning": {
        "validation_years": [2009, 2010],
        "validation_context_train_end": 2008,
        "test_years": [2011, 2015],
        "test_context_train_end": 2010,
        "w_core_min": 0.40,
        "w_context_min": 0.10,
        "w_econ_min": 0.10,
        "grid_step": 0.05,
        "lambda_values": [0.0, 0.25, 0.5, 0.75, 1.0],
    },
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_fusion_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load ``configs/fusion.yaml`` with defaults for a missing file."""
    import yaml

    path = Path(path)
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Fusion config must be a mapping: {path}")
    return _deep_merge(DEFAULT_CONFIG, loaded)


def _text_key(value: Any) -> str:
    text = str(value).strip().casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    number = _as_float(value)
    if number is None:
        return None
    return round(number, digits)


def _safe_median(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns or frame.empty:
        return None
    series = pd.to_numeric(frame[column], errors="coerce")
    if series.notna().sum() == 0:
        return None
    return float(series.median())


def _mode(values: Iterable[Any]) -> str | None:
    series = pd.Series([str(value) for value in values if value is not None])
    if series.empty:
        return None
    modes = series.mode(dropna=True)
    return str(modes.iloc[0]) if not modes.empty else None


def normalise_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return canonical input keys and parsed numeric values.

    Unknown keys are ignored rather than echoed, so a caller cannot smuggle an
    arbitrary field into the model frames.
    """
    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping of field names to values")
    numeric_context = set(CONTEXT_FEATURES) - {"season"}
    allowed = (
        set(NUMERIC_FIELDS)
        | set(OPTIONAL_FEATURES)
        | set(CONTEXT_FEATURES)
        | {
            "centroid_lat",
            "centroid_lon",
            "elevation_m",
            "state",
            "district",
            "district_key",
        }
    )
    values: dict[str, Any] = {}
    for raw_key, raw_value in inputs.items():
        key = str(raw_key).strip()
        canonical = INPUT_ALIASES.get(key.casefold(), key)
        if canonical not in allowed:
            continue
        if (
            canonical in NUMERIC_FIELDS
            or canonical in numeric_context
            or canonical
            in {
                "centroid_lat",
                "centroid_lon",
                "elevation_m",
            }
        ):
            parsed = _as_float(raw_value)
            if parsed is not None:
                values[canonical] = parsed
        else:
            text = _clean_text(raw_value)
            if text is not None:
                values[canonical] = text
    return values


# ---------------------------------------------------------------------------
# District-profile filling
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _load_profile_cached(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(
            f"District profile not found: {path}. Run scripts/build_datasets.py first."
        )
    return pd.read_parquet(path)


def load_district_profile(path: str | Path = PROFILE_PATH) -> pd.DataFrame:
    return _load_profile_cached(str(Path(path)))


@lru_cache(maxsize=2)
def _load_raw_d_seasons_cached(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Raw D file not found: {path}")
    return pd.read_csv(
        path,
        usecols=["district_key", "state", "district", "season"],
    )


def load_raw_d_seasons(path: str | Path = RAW_D_PATH) -> pd.DataFrame:
    return _load_raw_d_seasons_cached(str(Path(path)))


@lru_cache(maxsize=2)
def _load_crop_ranges_cached() -> dict[tuple[str, str], tuple[float, float]]:
    return build_crop_ranges(context_frame=_load_context_frame_cached())


@lru_cache(maxsize=2)
def _load_season_map_cached() -> dict[str, list[str]]:
    return build_season_map(
        context_frame=_load_context_frame_cached(),
        econ_table=load_econ_table(ECON_TABLE_PATH),
    )


@lru_cache(maxsize=2)
def _load_context_frame_cached() -> pd.DataFrame:
    from src.models.context_pipeline import load_context_training_frame

    frame, _ = load_context_training_frame(CONTEXT_PATH, RAW_D_PATH)
    return frame


def _select_location(
    profile: pd.DataFrame,
    values: Mapping[str, Any],
) -> dict[str, Any]:
    """Select the most specific profile rows available for the inputs."""
    state = _clean_text(values.get("state"))
    district = _clean_text(values.get("district"))
    district_key = _clean_text(values.get("district_key"))
    frame = profile
    level = "national"
    note = None

    if district_key:
        matched = profile[profile["district_key"].astype(str).eq(district_key)]
        if not matched.empty:
            frame = matched
            level = "district"
            state = str(matched.iloc[0]["state"])
            district = str(matched.iloc[0]["district"])
        else:
            note = f"district_key {district_key!r} was not in the profile; used broader fallback"

    if level == "national" and district:
        matched = profile[
            profile["district"].map(_text_key).eq(_text_key(district))
        ]
        if not matched.empty:
            if state:
                state_match = matched[
                    matched["state"].map(_text_key).eq(_text_key(state))
                ]
                if not state_match.empty:
                    matched = state_match
                else:
                    note = f"state {state!r} did not match district {district!r}; used district rows"
            if matched["state"].map(_text_key).nunique() > 1:
                counts = matched["state"].value_counts()
                chosen_state = str(counts.index[0])
                matched = matched[
                    matched["state"].map(_text_key).eq(_text_key(chosen_state))
                ]
                note = (
                    f"district {district!r} occurs in multiple states; "
                    f"used {chosen_state!r}"
                )
            frame = matched
            level = "district"
            state = str(matched.iloc[0]["state"])
            district = str(matched.iloc[0]["district"])

    if level == "national" and state:
        matched = profile[profile["state"].map(_text_key).eq(_text_key(state))]
        if not matched.empty:
            frame = matched
            level = "state"
            state = str(matched.iloc[0]["state"])
            district = None
            district_key = None
        else:
            note = f"state {state!r} was not in the profile; used national fallback"

    if frame.empty:
        frame = profile
        state = None
        district = None
        district_key = None
        level = "national"

    if level == "district":
        district_key = str(frame.iloc[0]["district_key"])
    elif level == "state":
        district_key = None

    return {
        "frame": frame,
        "state": state,
        "district": district,
        "district_key": district_key,
        "level": level,
        "note": note,
    }


def infer_season(
    profile: pd.DataFrame,
    location: Mapping[str, Any],
    season_source: pd.DataFrame | None = None,
) -> tuple[str | None, str | None]:
    """Infer a missing season from D's district/state season frequencies."""
    source = season_source
    if source is None:
        try:
            source = load_raw_d_seasons()
        except FileNotFoundError:
            source = None

    district_key = location.get("district_key")
    state = location.get("state")
    district = location.get("district")

    if source is not None and not source.empty:
        if district_key:
            matched = source[
                source["district_key"].astype(str).eq(str(district_key))
            ]
            if not matched.empty:
                season = _mode(matched["season"])
                if season:
                    return normalise_season(season), "district_profile_seasons"
        if district:
            matched = source[source["district"].map(_text_key).eq(_text_key(district))]
            if state:
                state_match = matched[
                    matched["state"].map(_text_key).eq(_text_key(state))
                ]
                if not state_match.empty:
                    matched = state_match
            if not matched.empty:
                season = _mode(matched["season"])
                if season:
                    return normalise_season(season), "district_season_mode"
        if state:
            matched = source[source["state"].map(_text_key).eq(_text_key(state))]
            if not matched.empty:
                season = _mode(matched["season"])
                if season:
                    return normalise_season(season), "state_season_mode"
        season = _mode(source["season"])
        if season:
            return normalise_season(season), "national_season_mode"

    # Last resort: the profile's own season column.
    season = _mode(profile["season"]) if "season" in profile.columns else None
    if season:
        return normalise_season(season), "profile_season_mode"
    return None, None


def _profile_fill(
    profile: pd.DataFrame,
    location: Mapping[str, Any],
    season: str | None,
) -> tuple[dict[str, Any], str, int, str | None]:
    """Return medians and the level used for each profile feature."""
    base = location["frame"]
    state = location.get("state")
    district = location.get("district")
    district_key = location.get("district_key")

    levels: list[tuple[pd.DataFrame, str]] = []
    if district_key and season:
        levels.append(
            (
                base[
                    base["district_key"].astype(str).eq(str(district_key))
                    & base["season"].astype(str).eq(str(season))
                ],
                "district_season_profile",
            )
        )
    if state and season:
        levels.append(
            (
                profile[
                    profile["state"].map(_text_key).eq(_text_key(state))
                    & profile["season"].astype(str).eq(str(season))
                ],
                "state_season_median",
            )
        )
    if district_key:
        levels.append(
            (
                base[base["district_key"].astype(str).eq(str(district_key))],
                "district_all_seasons_median",
            )
        )
    if state:
        levels.append(
            (
                profile[profile["state"].map(_text_key).eq(_text_key(state))],
                "state_median",
            )
        )
    if season:
        levels.append(
            (
                profile[profile["season"].astype(str).eq(str(season))],
                "national_season_median",
            )
        )
    levels.append((profile, "national_median"))

    column_map: dict[str, str] = {
        "N": "N_prior",
        "P": "P_prior",
        "K": "K_prior",
        "ph": "ph",
        "temperature": "temperature",
        "humidity": "humidity",
        "rainfall": "rainfall",
        "centroid_lat": "centroid_lat",
        "centroid_lon": "centroid_lon",
        "elevation_m": "elevation_m",
        "temp_max_c": "temp_max",
        "temp_min_c": "temp_min",
        "solar_mj_m2_day": "solar_mj_m2_day",
        "wind_m_s": "wind_m_s",
        "annual_rainfall_mm": "annual_rainfall_mm",
        "annual_temp_mean_c": "annual_temp_mean_c",
        "annual_humidity_pct": "annual_humidity_pct",
        "soil_ph_h2o_0_30cm": "soil_ph_h2o_0_30cm",
        "soil_total_n_g_kg_0_30cm": "soil_total_n_g_kg_0_30cm",
        "soil_soc_g_kg_0_30cm": "soil_soc_g_kg_0_30cm",
        "soil_cec_cmol_kg_0_30cm": "soil_cec_cmol_kg_0_30cm",
        "soil_clay_pct_0_30cm": "soil_clay_pct_0_30cm",
        "soil_sand_pct_0_30cm": "soil_sand_pct_0_30cm",
        "soil_silt_pct_0_30cm": "soil_silt_pct_0_30cm",
        "soil_bulk_density_kg_dm3_0_30cm": "soil_bulk_density_kg_dm3_0_30cm",
        "soil_org_c_density_kg_m3_0_30cm": "soil_org_c_density_kg_m3_0_30cm",
        "soil_coarse_frag_pct_0_30cm": "soil_coarse_frag_pct_0_30cm",
    }

    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for frame, level in levels:
        if frame.empty:
            continue
        for key, column in column_map.items():
            if key in values and values[key] is not None:
                continue
            value = _safe_median(frame, column)
            if value is not None:
                values[key] = value
                sources[key] = level

    chosen_level = "national_median"
    for level in (
        "district_season_profile",
        "state_season_median",
        "district_all_seasons_median",
        "state_median",
        "national_season_median",
        "national_median",
    ):
        if level in sources.values():
            chosen_level = level
            break

    note = None
    for frame, _ in levels:
        if not frame.empty and "autofill_caveat" in frame.columns:
            notes = frame["autofill_caveat"].dropna()
            if not notes.empty:
                note = str(notes.iloc[0])
                break

    return values, chosen_level, int(len(location["frame"])), note


def derive_soil_type(
    clay_pct: float | None, sand_pct: float | None
) -> str | None:
    """Map profile texture to one of the core model's broad soil classes."""
    if clay_pct is None and sand_pct is None:
        return None
    if clay_pct is not None and clay_pct >= 35.0:
        return "Clay soil"
    if sand_pct is not None and sand_pct >= 45.0:
        return "Sandy soil"
    return "Loamy soil"


def derive_water_source(
    annual_rainfall_mm: float | None,
    seasonal_rainfall_mm: float | None,
) -> str | None:
    """Use a conservative rainfall rule when irrigation is not supplied."""
    annual = annual_rainfall_mm
    seasonal = seasonal_rainfall_mm
    if annual is None and seasonal is None:
        return None
    if (annual is not None and annual >= 800.0) or (
        seasonal is not None and seasonal >= 600.0
    ):
        return "rainfed"
    return "irrigated"


def _season_for_context(season: str | None) -> str | None:
    if season is None:
        return None
    normalised = normalise_season(season)
    if normalised in {"Zaid", "Summer"}:
        return "Summer"
    if normalised in {"Perennial", "Year-round"}:
        return "Whole Year"
    return normalised


def _season_for_core(season: str | None) -> str | None:
    if season is None:
        return None
    normalised = normalise_season(season)
    if normalised in {"Zaid", "Summer"}:
        return "Zaid"
    return normalised


def _build_context_row(
    filled: Mapping[str, Any],
    profile_values: Mapping[str, Any],
    supplied: Mapping[str, Any],
) -> pd.DataFrame:
    row: dict[str, Any] = {}
    user_context = {
        "centroid_lat",
        "centroid_lon",
        "elevation_m",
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
    }
    for feature in CONTEXT_FEATURES:
        if feature == "season":
            row[feature] = _season_for_context(filled.get("season"))
        elif feature == "temp_mean_c":
            row[feature] = filled.get("temperature")
        elif feature == "humidity_pct":
            row[feature] = filled.get("humidity")
        elif feature == "rainfall_mm":
            row[feature] = filled.get("rainfall")
        elif feature in user_context and feature in supplied:
            row[feature] = supplied.get(feature)
        elif feature in supplied:
            row[feature] = supplied.get(feature)
        else:
            row[feature] = profile_values.get(feature)
    return pd.DataFrame([row], columns=list(CONTEXT_FEATURES))


def _build_core_row(filled: Mapping[str, Any]) -> pd.DataFrame:
    row = {
        "N": filled.get("N"),
        "P": filled.get("P"),
        "K": filled.get("K"),
        "ph": filled.get("ph"),
        "temperature": filled.get("temperature"),
        "humidity": filled.get("humidity"),
        "rainfall": filled.get("rainfall"),
        "soil_type": filled.get("soil_type"),
        "season": _season_for_core(filled.get("season")),
        "water_source": filled.get("water_source"),
    }
    return pd.DataFrame([row], columns=list(NUMERIC_FIELDS) + list(OPTIONAL_FEATURES))


def resolve_inputs(
    inputs: Mapping[str, Any],
    *,
    profile: pd.DataFrame | None = None,
    season_source: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Resolve user inputs into model frames plus an explicit assumption list."""
    profile = load_district_profile() if profile is None else profile
    supplied = normalise_inputs(inputs)
    location = _select_location(profile, supplied)

    season = supplied.get("season")
    season_source_label = "user"
    if season:
        season = normalise_season(season)
    else:
        season, season_source_label = infer_season(
            profile, location, season_source=season_source
        )

    if season in {"Zaid"}:
        season = "Summer"
    if season in {"Perennial", "Year-round"}:
        season = "Whole Year"

    profile_values, profile_level, profile_rows, profile_note = _profile_fill(
        profile, location, season
    )

    filled: dict[str, Any] = {}
    assumed: list[dict[str, Any]] = []
    for field in NUMERIC_FIELDS:
        value = supplied.get(field)
        if value is not None:
            filled[field] = float(value)
        else:
            value = profile_values.get(field)
            filled[field] = value
            assumed.append(
                {
                    "field": field,
                    "value": _round(value),
                    "source": profile_level,
                    "note": (
                        "Filled from district_profile.parquet; N/P/K are pooled "
                        "priors, not a district soil test."
                        if field in {"N", "P", "K"}
                        else "Filled from district_profile.parquet."
                    ),
                }
            )

    soil_type = supplied.get("soil_type")
    if soil_type:
        filled["soil_type"] = soil_type
    else:
        soil_type = derive_soil_type(
            profile_values.get("soil_clay_pct_0_30cm"),
            profile_values.get("soil_sand_pct_0_30cm"),
        )
        filled["soil_type"] = soil_type
        assumed.append(
            {
                "field": "soil_type",
                "value": soil_type,
                "source": "district_profile_texture",
                "note": (
                    "Derived from profile clay/sand texture; a field soil test "
                    "would be more reliable."
                ),
            }
        )

    water_source = supplied.get("water_source")
    if water_source:
        filled["water_source"] = water_source
    else:
        water_source = derive_water_source(
            profile_values.get("annual_rainfall_mm"),
            profile_values.get("rainfall"),
        )
        filled["water_source"] = water_source
        assumed.append(
            {
                "field": "water_source",
                "value": water_source,
                "source": "district_profile_rainfall_rule",
                "note": (
                    "Inferred from profile rainfall because irrigation source "
                    "is not recorded in the district profile."
                ),
            }
        )

    if supplied.get("state") is None and location.get("state") is not None:
        assumed.append(
            {
                "field": "state",
                "value": location.get("state"),
                "source": "district_profile",
                "note": "Resolved from the supplied district/profile.",
            }
        )
    if supplied.get("district") is None and location.get("district") is not None:
        assumed.append(
            {
                "field": "district",
                "value": location.get("district"),
                "source": "district_profile",
                "note": "Resolved from the supplied location/profile.",
            }
        )
    if supplied.get("season") is None:
        assumed.append(
            {
                "field": "season",
                "value": season,
                "source": season_source_label or "default",
                "note": "Inferred from district/state season frequencies in D.",
            }
        )

    filled["state"] = location.get("state")
    filled["district"] = location.get("district")
    filled["district_key"] = location.get("district_key")
    filled["season"] = season

    context_row = _build_context_row(filled, profile_values, supplied)
    core_row = _build_core_row(filled)

    return {
        "values": filled,
        "supplied": supplied,
        "assumed_inputs": assumed,
        "location": location,
        "profile_values": profile_values,
        "profile_level": profile_level,
        "profile_rows": profile_rows,
        "profile_note": profile_note,
        "context_row": context_row,
        "core_row": core_row,
    }


# ---------------------------------------------------------------------------
# Candidate universe, season compatibility, scoring
# ---------------------------------------------------------------------------


def candidate_crops(
    core_bundle: Mapping[str, Any],
    context_bundle: Mapping[str, Any],
    econ_table: pd.DataFrame,
) -> list[str]:
    crops = {str(crop) for crop in core_bundle.get("classes", [])}
    crops |= {str(crop) for crop in context_bundle.get("classes", [])}
    crops |= {str(crop) for crop in econ_table["crop"].dropna().unique()}
    crops.discard("Other")
    return sorted(crops)


def build_season_map(
    *,
    core: pd.DataFrame | None = None,
    context_frame: pd.DataFrame | None = None,
    econ_table: pd.DataFrame | None = None,
    cutoff_year: int | None = None,
) -> dict[str, list[str]]:
    """Combine core, D and economics season evidence for each crop."""
    season_map: dict[str, set[str]] = {}

    def add(crop: Any, season: Any) -> None:
        name = normalise_crop_name(crop)
        if not name:
            return
        normalised = normalise_season(season)
        if not normalised:
            return
        if normalised == "Zaid":
            normalised = "Summer"
        season_map.setdefault(name, set()).add(str(normalised))

    if core is None:
        core = pd.read_parquet(CORE_PATH)
    for crop, group in core.groupby("crop"):
        for season in group["season"].dropna().unique():
            add(crop, season)

    if context_frame is not None:
        frame = context_frame
        if cutoff_year is not None:
            frame = frame[frame["crop_year"] <= int(cutoff_year)]
        for crop, group in frame.groupby("dominant_crop"):
            if str(crop) == "Other":
                continue
            for season in group["season"].dropna().unique():
                add(crop, season)

    if econ_table is not None:
        for crop, group in econ_table.groupby("crop"):
            for season in group["season"].dropna().unique():
                add(crop, season)

    result: dict[str, list[str]] = {}
    for crop, seasons in season_map.items():
        if seasons & YEAR_ROUND_SEASONS:
            result[crop] = list(ALL_SEASONS)
        else:
            result[crop] = sorted(seasons)
    return result


def suitable_seasons(crop: str, season_map: Mapping[str, Sequence[str]]) -> list[str]:
    seasons = season_map.get(normalise_crop_name(crop), [])
    return sorted(set(str(season) for season in seasons))


def is_season_compatible(
    crop: str,
    season: str | None,
    season_map: Mapping[str, Sequence[str]],
) -> bool:
    if not season:
        return True
    seasons = set(suitable_seasons(crop, season_map))
    if not seasons:
        return True
    if seasons & YEAR_ROUND_SEASONS:
        return True
    return str(season) in seasons


def filter_candidates_by_season(
    crops: Iterable[str],
    season: str | None,
    season_map: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[str], list[str]]:
    kept: list[str] = []
    filtered: list[str] = []
    unknown: list[str] = []
    for crop in crops:
        seasons = suitable_seasons(crop, season_map)
        if not seasons:
            unknown.append(crop)
            kept.append(crop)
        elif is_season_compatible(crop, season, season_map):
            kept.append(crop)
        else:
            filtered.append(crop)
    return kept, filtered, unknown


def econ_component(
    profit_percentile: Any,
    risk_percentile: Any,
    lambda_risk: float,
) -> float:
    """Map profit/risk percentiles to a bounded [0, 1] utility."""
    profit = _as_float(profit_percentile)
    risk = _as_float(risk_percentile)
    if profit is None or risk is None:
        profit = risk = 50.0
    profit = min(100.0, max(0.0, profit)) / 100.0
    risk = min(100.0, max(0.0, risk)) / 100.0
    lam = max(0.0, float(lambda_risk))
    value = (profit - lam * risk + lam) / (1.0 + lam)
    return float(min(1.0, max(0.0, value)))


def lookup_fusion_economics(
    table: pd.DataFrame,
    crop: Any,
    state: Any,
    season: Any,
) -> dict[str, Any]:
    """Look up economics, matching ``Whole Year`` to year-round/perennial rows.

    ``district_profile.parquet`` and D use ``Whole Year`` while the Stage 3
    table keeps the source spellings ``Year-round`` and ``Perennial``.  Without
    this bridge, coconut/arecanut/banana/tea/sugarcane would incorrectly show a
    neutral ``no_data`` fallback for a Whole-Year request.
    """
    econ = lookup_economics(table, crop, state, season)
    if econ.get("fallback") != "no_data" or season != "Whole Year":
        return econ

    alternatives: list[tuple[str, dict[str, Any]]] = []
    for alternate in ECON_YEAR_ROUND_SEASONS:
        candidate = lookup_economics(table, crop, state, alternate)
        if candidate.get("fallback") != "no_data":
            alternatives.append((alternate, candidate))
    if not alternatives:
        return econ

    alternatives.sort(
        key=lambda item: (
            item[1].get("fallback") != "state_season",
            -float(item[1].get("profit_percentile") or 0.0),
        )
    )
    alternate, chosen = alternatives[0]
    chosen = dict(chosen)
    chosen["season"] = season
    chosen["matched_season"] = alternate
    chosen["requested"] = {
        "crop": str(crop),
        "state": str(state),
        "season": str(season),
    }
    chosen["fallback_note"] = (
        f"Whole Year matched the crop's {alternate} economics row."
    )
    return chosen


def _topk_mapping(
    mapping: Mapping[str, float],
    allowed: Iterable[str],
    k: int,
) -> list[dict[str, Any]]:
    allowed_set = {normalise_crop_name(crop) for crop in allowed}
    rows = [
        (str(crop), float(probability))
        for crop, probability in mapping.items()
        if str(crop) != "Other"
        and normalise_crop_name(crop) in allowed_set
        and math.isfinite(float(probability))
    ]
    rows.sort(key=lambda item: (-item[1], item[0]))
    return [
        {"rank": index, "crop": crop, "probability": round(probability, 6)}
        for index, (crop, probability) in enumerate(rows[:k], start=1)
    ]


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------


def _range_for(
    ranges: Mapping[tuple[str, str], Sequence[float]],
    crop: str,
    field: str,
) -> tuple[float, float] | None:
    key = (normalise_crop_name(crop), field)
    value = ranges.get(key)
    if value is None:
        return None
    p10, p90 = float(value[0]), float(value[1])
    if not (math.isfinite(p10) and math.isfinite(p90)):
        return None
    return p10, p90


def build_crop_ranges(
    *,
    core: pd.DataFrame | None = None,
    context_frame: pd.DataFrame | None = None,
    cutoff_year: int | None = None,
) -> dict[tuple[str, str], tuple[float, float]]:
    """P10-P90 ranges used by the rule-based explanation layer."""
    if core is None:
        core = pd.read_parquet(CORE_PATH)
    ranges: dict[tuple[str, str], tuple[float, float]] = {}
    for crop, group in core.groupby("crop"):
        for field in NUMERIC_FIELDS:
            if field not in group.columns:
                continue
            quantiles = pd.to_numeric(group[field], errors="coerce").quantile(
                [0.10, 0.90]
            )
            p10, p90 = float(quantiles.iloc[0]), float(quantiles.iloc[1])
            if math.isfinite(p10) and math.isfinite(p90):
                ranges[(normalise_crop_name(crop), field)] = (p10, p90)

    if context_frame is not None:
        frame = context_frame
        if cutoff_year is not None:
            frame = frame[frame["crop_year"] <= int(cutoff_year)]
        context_fields = {
            "temperature": "temp_mean_c",
            "humidity": "humidity_pct",
            "rainfall": "rainfall_mm",
            "ph": "soil_ph_h2o_0_30cm",
        }
        for crop, group in frame.groupby("dominant_crop"):
            if str(crop) == "Other":
                continue
            name = normalise_crop_name(crop)
            for field, column in context_fields.items():
                if column not in group.columns:
                    continue
                quantiles = pd.to_numeric(
                    group[column], errors="coerce"
                ).quantile([0.10, 0.90])
                p10, p90 = float(quantiles.iloc[0]), float(quantiles.iloc[1])
                if not (math.isfinite(p10) and math.isfinite(p90)):
                    continue
                existing = ranges.get((name, field))
                if existing is None or not all(
                    math.isfinite(value) for value in existing
                ):
                    ranges[(name, field)] = (p10, p90)
    return ranges


def _fmt_value(value: float, field: str) -> str:
    unit = FIELD_UNITS.get(field, "")
    rounded = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{rounded} {unit}".strip()


def parameter_fit_reasons(
    crop: str,
    values: Mapping[str, Any],
    ranges: Mapping[tuple[str, str], Sequence[float]],
) -> list[dict[str, Any]]:
    """Compare each supplied/fillable input with the crop's P10-P90 range."""
    reasons: list[dict[str, Any]] = []
    for field in NUMERIC_FIELDS:
        value = _as_float(values.get(field))
        label = FIELD_LABELS[field]
        unit = FIELD_UNITS.get(field, "")
        rng = _range_for(ranges, crop, field)
        if value is None or rng is None:
            reasons.append(
                {
                    "field": field,
                    "label": label,
                    "value": _round(value),
                    "ideal_range": None,
                    "range_text": None,
                    "status": "unknown",
                    "message": (
                        f"{label} was not compared because no crop-specific "
                        "P10-P90 range is available in the training data."
                    ),
                }
            )
            continue
        p10, p90 = rng
        span = max(1e-9, p90 - p10)
        tolerance = 0.10 * span
        if p10 <= value <= p90:
            status = "in-range"
        elif p10 - tolerance <= value <= p90 + tolerance:
            status = "borderline"
        else:
            status = "out-of-range"
        range_text = (
            f"{_fmt_value(p10, field)}–{_fmt_value(p90, field)}"
            if unit
            else f"{p10:.2f}–{p90:.2f}"
        )
        messages = {
            "in-range": f"{label} is within this crop's typical P10-P90 range ({range_text}).",
            "borderline": (
                f"{label} is borderline for this crop; the typical P10-P90 range "
                f"is {range_text}."
            ),
            "out-of-range": (
                f"{label} is outside this crop's typical P10-P90 range "
                f"({range_text})."
            ),
        }
        reasons.append(
            {
                "field": field,
                "label": label,
                "value": _round(value),
                "ideal_range": [round(p10, 4), round(p90, 4)],
                "range_text": range_text,
                "status": status,
                "message": messages[status],
            }
        )
    return reasons


def fertilizer_advice(
    crop: str,
    values: Mapping[str, Any],
    ranges: Mapping[tuple[str, str], Sequence[float]],
) -> list[str]:
    """Plain-language N/P/K/pH guidance with no product doses."""
    reasons = {
        reason["field"]: reason
        for reason in parameter_fit_reasons(crop, values, ranges)
    }
    advice: list[str] = []
    for field in ("N", "P", "K", "ph"):
        reason = reasons.get(field)
        if reason is None:
            continue
        label = FIELD_LABELS[field]
        status = reason["status"]
        range_text = reason["range_text"]
        if status == "unknown":
            advice.append(
                f"No crop-specific {label} reference is available in the "
                "training data; use a soil test before adjusting it."
            )
        elif field == "ph":
            if status == "out-of-range" and float(values.get("ph", 7.0)) < float(
                reason["ideal_range"][0]
            ):
                advice.append(
                    f"pH is low for this crop (typical range {range_text}); "
                    "consider soil amendments such as agricultural lime, based "
                    "on a soil test."
                )
            elif status == "out-of-range":
                advice.append(
                    f"pH is high for this crop (typical range {range_text}); "
                    "consider soil amendments such as gypsum or organic matter, "
                    "based on a soil test."
                )
            elif status == "borderline":
                advice.append(
                    f"pH is slightly outside this crop's typical range "
                    f"({range_text}); confirm with a soil test before amending."
                )
            else:
                advice.append(
                    f"pH is within this crop's typical range ({range_text})."
                )
        elif status == "out-of-range":
            value = float(values.get(field, 0.0))
            p10, p90 = reason["ideal_range"]
            if value < p10:
                advice.append(
                    f"{label} is low for this crop (typical range {range_text}); "
                    f"consider adding a {label.split(' ')[0].lower()} source."
                )
            else:
                advice.append(
                    f"{label} is high for this crop (typical range {range_text}); "
                    "avoid excess application and confirm with a soil test."
                )
        elif status == "borderline":
            advice.append(
                f"{label} is slightly outside this crop's typical range "
                f"({range_text}); monitor it and confirm with a soil test."
            )
        else:
            advice.append(
                f"{label} is within this crop's typical range ({range_text})."
            )
    advice.append(
        "Indicative only. Confirm with a local soil testing lab / agriculture "
        "officer before applying fertilizer or amendments."
    )
    return advice


def _feature_display_name(name: str) -> str:
    text = str(name).replace("\u00a0", " ").strip()
    if text.startswith("missingindicator_"):
        return f"{text.removeprefix('missingindicator_')} (missing-value flag)"
    for prefix in ("soil_type_", "season_", "water_source_"):
        if text.startswith(prefix):
            return f"{prefix[:-1].replace('_', ' ')}: {text[len(prefix):]}"
    return text


def _shap_explainer(model: Any) -> Any:
    # The core bundle is cached by predict_core, so id(model) is stable for the
    # process and the tree explainer can be reused across sanity-case requests.
    cache_key = id(model)
    cache = getattr(_shap_explainer, "_cache", None)
    if cache is None:
        cache = {}
        _shap_explainer._cache = cache  # type: ignore[attr-defined]
    if cache_key not in cache:
        import shap

        cache[cache_key] = shap.TreeExplainer(model)
    return cache[cache_key]


def compute_shap_data(
    core_row: pd.DataFrame,
    core_bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a one-row multi-class SHAP matrix for the core tree model."""
    try:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import Pipeline

        from src.models.core_pipeline import transformed_feature_names

        bundle = core_bundle or load_core_bundle("single")
        estimator = bundle["estimator"]
        if isinstance(estimator, CalibratedClassifierCV):
            if not estimator.calibrated_classifiers_:
                raise ValueError("Calibrated core estimator has no fitted calibrators")
            base_pipeline = estimator.calibrated_classifiers_[0].estimator
        elif isinstance(estimator, Pipeline):
            base_pipeline = estimator
        else:
            raise ValueError(f"Unsupported core estimator: {type(estimator)!r}")

        if not isinstance(base_pipeline, Pipeline):
            raise ValueError("Core SHAP helper expected a fitted Pipeline")
        preprocess = base_pipeline.named_steps["preprocess"]
        model = base_pipeline.named_steps["model"]
        transformed = preprocess.transform(core_row)
        names = transformed_feature_names(base_pipeline)
        if len(names) != transformed.shape[1]:
            names = [f"feature_{index}" for index in range(transformed.shape[1])]

        explainer = _shap_explainer(model)
        values = explainer.shap_values(transformed, check_additivity=False)
        if isinstance(values, list):
            array = np.stack([np.asarray(part) for part in values], axis=-1)
        else:
            array = np.asarray(values)
        if array.ndim == 3:
            array = array[0]
        elif array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2:
            raise ValueError(f"Unexpected SHAP shape: {array.shape}")
        if array.shape[0] != len(names) and array.shape[1] == len(names):
            array = array.T
        return {
            "feature_names": names,
            "values": array,
            "classes": [str(label) for label in getattr(model, "classes_", [])],
        }
    except Exception as exc:  # pragma: no cover - fallback path is environment-specific
        return {"error": f"{type(exc).__name__}: {exc}"}


def shap_reasons(
    crop: str,
    shap_data: Mapping[str, Any] | None,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    if not shap_data:
        return [
            {
                "status": "unavailable",
                "message": "SHAP explanations were not requested for this response.",
            }
        ]
    if "error" in shap_data:
        return [
            {
                "status": "unavailable",
                "message": f"SHAP explanation unavailable: {shap_data['error']}",
            }
        ]
    classes = [str(label) for label in shap_data.get("classes", [])]
    if normalise_crop_name(crop) not in classes:
        return [
            {
                "status": "unavailable",
                "message": (
                    "The core model does not cover this crop, so no core SHAP "
                    "values are available. This crop is marked limited_data."
                ),
            }
        ]
    class_index = classes.index(normalise_crop_name(crop))
    values = np.asarray(shap_data["values"])
    if values.ndim != 2 or class_index >= values.shape[1]:
        return [
            {
                "status": "unavailable",
                "message": "Unexpected SHAP matrix shape; explanation omitted.",
            }
        ]
    names = list(shap_data.get("feature_names", []))
    vector = values[:, class_index]
    order = np.argsort(-np.abs(vector))[: int(top_n)]
    reasons: list[dict[str, Any]] = []
    for index in order:
        name = names[index] if index < len(names) else f"feature_{index}"
        impact = float(vector[index])
        reasons.append(
            {
                "feature": _feature_display_name(str(name)),
                "impact": round(impact, 6),
                "direction": "supports" if impact > 0 else "argues_against",
                "message": (
                    f"{_feature_display_name(str(name))} "
                    f"{'supports' if impact > 0 else 'argues against'} this crop "
                    "in the core model."
                ),
            }
        )
    return reasons


# ---------------------------------------------------------------------------
# Individual algorithms and confidence
# ---------------------------------------------------------------------------


def _mapping_from_estimator(
    estimator: Any,
    frame: pd.DataFrame,
    labels: Sequence[str] | None = None,
) -> dict[str, float]:
    probabilities = np.asarray(estimator.predict_proba(frame)[0], dtype=float)
    classes = (
        [str(label) for label in labels]
        if labels is not None
        else [str(label) for label in getattr(estimator, "classes_", [])]
    )
    if len(classes) != probabilities.shape[0]:
        raise ValueError("Estimator probability columns do not match classes_")
    return {
        crop: float(probability)
        for crop, probability in zip(classes, probabilities, strict=True)
    }


def _context_mappings(
    bundle: Mapping[str, Any],
    context_row: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Return the soft-voting mapping and each member's mapping.

    The saved context ensemble is an unweighted soft-voting average of the
    three named members.  Computing the members once and averaging them gives
    exactly the same probabilities as ``VotingClassifier.predict_proba`` while
    avoiding a second pass over the same three estimators when the Compare
    models panel is also requested.
    """
    voting = bundle["estimator"]
    named = getattr(voting, "named_estimators_", {}) or {}
    labels = [
        str(label)
        for label in getattr(voting, "classes_", bundle.get("classes", []))
    ]
    members: dict[str, dict[str, float]] = {}
    for member in ("lightgbm", "random_forest", "logistic_regression"):
        estimator = named.get(member)
        if estimator is not None:
            members[member] = _mapping_from_estimator(
                estimator, context_row, labels=labels
            )
    if members and len(members) == len(named):
        mapping = {
            crop: sum(values.get(crop, 0.0) for values in members.values())
            / len(members)
            for crop in labels
        }
    else:
        mapping = _mapping_from_estimator(voting, context_row)
    return mapping, members


def _core_kind_name(kind: str, bundle: Mapping[str, Any]) -> str:
    prefix = "Core" if kind == "single" else "Core ensemble"
    return f"{prefix} — {bundle.get('display_name', kind)}"


def individual_algorithms(
    *,
    core_row: pd.DataFrame,
    context_row: pd.DataFrame,
    econ_table: pd.DataFrame,
    allowed: Sequence[str],
    state: str | None,
    season: str | None,
    lambda_risk: float = 0.75,
    core_bundle: Mapping[str, Any] | None = None,
    core_ensemble_bundle: Mapping[str, Any] | None = None,
    context_bundle: Mapping[str, Any] | None = None,
    core_mapping: Mapping[str, float] | None = None,
    core_ensemble_mapping: Mapping[str, float] | None = None,
    context_mapping: Mapping[str, float] | None = None,
    context_member_mappings: Mapping[str, Mapping[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Return each underlying algorithm's top-3 for the same input.

    ``recommend`` already computes the selected core and context mappings, so
    it can pass them (and the preloaded bundles) here to avoid running the same
    ``predict_proba`` calls twice.  Reusing the three context member outputs
    also gives the soft-voting probabilities, because the saved ensemble is an
    unweighted soft-voting average of those members.
    """
    output: list[dict[str, Any]] = []

    for kind in ("single", "ensemble"):
        try:
            bundle = (
                (core_bundle if kind == "single" else core_ensemble_bundle)
                or load_core_bundle(kind)
            )
            if kind == "single" and core_mapping is not None:
                mapping = {str(crop): float(prob) for crop, prob in core_mapping.items()}
            elif kind == "ensemble" and core_ensemble_mapping is not None:
                mapping = {
                    str(crop): float(prob)
                    for crop, prob in core_ensemble_mapping.items()
                }
            else:
                mapping = _mapping_from_estimator(bundle["estimator"], core_row)
            output.append(
                {
                    "key": f"core_{kind}",
                    "name": _core_kind_name(kind, bundle),
                    "kind": "core",
                    "top3": _topk_mapping(mapping, allowed, 3),
                }
            )
        except Exception as exc:  # pragma: no cover - artifact-specific
            output.append(
                {
                    "key": f"core_{kind}",
                    "name": f"Core {kind}",
                    "kind": "core",
                    "top3": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    try:
        bundle = context_bundle or load_context_bundle()
        voting = bundle["estimator"]
        named = getattr(voting, "named_estimators_", {})
        voting_labels = [
            str(label)
            for label in getattr(voting, "classes_", bundle.get("classes", []))
        ]
        member_mappings: dict[str, dict[str, float]] = {}
        for member in ("lightgbm", "random_forest", "logistic_regression"):
            if context_member_mappings and member in context_member_mappings:
                mapping = {
                    str(crop): float(prob)
                    for crop, prob in context_member_mappings[member].items()
                }
            else:
                estimator = named.get(member)
                if estimator is None:
                    continue
                # VotingClassifier trains its members on LabelEncoder-encoded
                # integers; the member's own classes_ are therefore 0..n-1.
                mapping = _mapping_from_estimator(
                    estimator, context_row, labels=voting_labels
                )
            member_mappings[member] = mapping
            output.append(
                {
                    "key": f"context_{member}",
                    "name": f"Context — {member.replace('_', ' ').title()}",
                    "kind": "context",
                    "top3": _topk_mapping(mapping, allowed, 3),
                }
            )
        if context_mapping is not None:
            voting_mapping = {
                str(crop): float(prob) for crop, prob in context_mapping.items()
            }
        elif len(member_mappings) == len(named) and member_mappings:
            voting_mapping = {
                str(crop): sum(
                    mapping.get(crop, 0.0) for mapping in member_mappings.values()
                )
                / len(member_mappings)
                for crop in voting_labels
            }
        else:
            voting_mapping = _mapping_from_estimator(voting, context_row)
        output.append(
            {
                "key": "context_soft_voting",
                "name": f"Context — {bundle.get('display_name', 'soft voting')}",
                "kind": "context",
                "top3": _topk_mapping(voting_mapping, allowed, 3),
            }
        )
    except Exception as exc:  # pragma: no cover - artifact-specific
        output.append(
            {
                "key": "context_soft_voting",
                "name": "Context soft voting",
                "kind": "context",
                "top3": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    if state and season:
        econ_rows: list[tuple[float, dict[str, Any]]] = []
        for crop in allowed:
            row = lookup_fusion_economics(econ_table, crop, state, season)
            utility = econ_component(
                row.get("profit_percentile"),
                row.get("risk_percentile"),
                lambda_risk,
            )
            econ_rows.append((utility, row))
        econ_rows.sort(
            key=lambda item: (
                -item[0],
                -float(item[1].get("profit_percentile") or 0.0),
                float(item[1].get("risk_percentile") or 0.0),
                str(item[1].get("crop")),
            )
        )
        output.append(
            {
                "key": "econ_profit_risk",
                "name": (
                    "Relative economics — profit percentile − "
                    f"{lambda_risk:.2f}·risk percentile"
                ),
                "kind": "econ",
                "top3": [
                    {
                        "rank": index,
                        "crop": row["crop"],
                        "profit_percentile": row["profit_percentile"],
                        "risk_percentile": row["risk_percentile"],
                        "indicative_profit": row["indicative_profit"],
                        "indicative_risk": row["indicative_risk"],
                        "econ_utility": round(float(utility), 6),
                        "fallback": row["fallback"],
                        "matched_season": row.get("matched_season", season),
                    }
                    for index, (utility, row) in enumerate(econ_rows[:3], start=1)
                ],
            }
        )
    return output


def _confidence(
    crop: str,
    ranked: Sequence[Mapping[str, Any]],
    stage_top3_sets: Sequence[set[str]],
    algorithm_top3_sets: Sequence[set[str]],
    limited_data: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    position = next(
        (
            index
            for index, row in enumerate(ranked)
            if str(row.get("crop")) == str(crop)
        ),
        0,
    )
    top_score = float(ranked[position]["score"]) if ranked else 0.0
    next_score = (
        float(ranked[position + 1]["score"])
        if position + 1 < len(ranked)
        else 0.0
    )
    margin = max(0.0, top_score - next_score)
    stage_agreement = (
        sum(crop in stage_set for stage_set in stage_top3_sets)
        / len(stage_top3_sets)
        if stage_top3_sets
        else 0.0
    )
    algorithm_agreement = (
        sum(crop in algorithm_set for algorithm_set in algorithm_top3_sets)
        / len(algorithm_top3_sets)
        if algorithm_top3_sets
        else 0.0
    )
    agreement = (stage_agreement + algorithm_agreement) / 2.0
    high_margin = float(config.get("high_margin", 0.06))
    low_margin = float(config.get("low_margin", 0.02))
    high_agreement = float(config.get("high_agreement", 0.67))
    low_agreement = float(config.get("low_agreement", 0.34))

    limited = set(limited_data)
    if {"core", "context"}.issubset(limited):
        label = "Low"
        reason = "Both the core and context stages lack this crop's signal."
    elif margin >= high_margin and agreement >= high_agreement and not limited:
        label = "High"
        reason = "Clear score margin and strong agreement across stages/models."
    elif margin < low_margin or agreement < low_agreement:
        label = "Low"
        reason = "Small score margin or weak agreement across stages/models."
    else:
        label = "Medium"
        reason = "Moderate margin or agreement, or some stage data is limited."
    if limited and label == "High":
        label = "Medium"
        reason = "Capped at Medium because at least one stage is limited_data."
    return {
        "label": label,
        "score_margin": round(margin, 6),
        "stage_agreement": round(stage_agreement, 4),
        "algorithm_agreement": round(algorithm_agreement, 4),
        "agreement": round(agreement, 4),
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def recommend(
    inputs: Mapping[str, Any],
    *,
    top_k: int | None = None,
    include_shap: bool = True,
    config: Mapping[str, Any] | None = None,
    profile: pd.DataFrame | None = None,
    season_source: pd.DataFrame | None = None,
    econ_table: pd.DataFrame | None = None,
    core_bundle: Mapping[str, Any] | None = None,
    core_ensemble_bundle: Mapping[str, Any] | None = None,
    context_bundle: Mapping[str, Any] | None = None,
    crop_ranges: Mapping[tuple[str, str], Sequence[float]] | None = None,
    season_map: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Recommend crops from any subset of soil, climate and location inputs.

    The response is JSON-friendly and deliberately omits absolute currency
    values.  Missing inputs are filled and listed in ``assumed_inputs``.
    """
    loaded_config = load_fusion_config()
    if config:
        loaded_config = _deep_merge(loaded_config, config)
    fusion_config = loaded_config["fusion"]
    weights_raw = fusion_config.get("weights", {})
    weights = {
        "core": max(0.0, float(weights_raw.get("core", 0.45))),
        "context": max(0.0, float(weights_raw.get("context", 0.40))),
        "econ": max(0.0, float(weights_raw.get("econ", 0.15))),
    }
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("Fusion weights must sum to a positive value")
    weights = {key: value / weight_sum for key, value in weights.items()}
    lambda_risk = max(0.0, float(fusion_config.get("lambda_risk", 0.5)))

    resolved = resolve_inputs(
        inputs, profile=profile, season_source=season_source
    )
    values = resolved["values"]
    state = values.get("state")
    district = values.get("district")
    season = values.get("season")

    core_bundle = core_bundle or load_core_bundle("single")
    context_bundle = context_bundle or load_context_bundle()
    econ_table = econ_table if econ_table is not None else load_econ_table(ECON_TABLE_PATH)
    crop_ranges = crop_ranges if crop_ranges is not None else _load_crop_ranges_cached()
    season_map = season_map if season_map is not None else _load_season_map_cached()

    candidates = candidate_crops(core_bundle, context_bundle, econ_table)
    if fusion_config.get("season_filter", True):
        allowed, filtered, unknown_season = filter_candidates_by_season(
            candidates, season, season_map
        )
    else:
        allowed, filtered, unknown_season = list(candidates), [], []
    if not allowed:
        allowed = list(candidates)
        filtered = []

    core_mapping = _mapping_from_estimator(
        core_bundle["estimator"], resolved["core_row"]
    )
    context_mapping, context_members = _context_mappings(
        context_bundle, resolved["context_row"]
    )
    core_ensemble_bundle = core_ensemble_bundle or load_core_bundle("ensemble")
    core_ensemble_mapping = _mapping_from_estimator(
        core_ensemble_bundle["estimator"], resolved["core_row"]
    )
    core_neutral = 1.0 / max(1, len(core_mapping))
    context_neutral = 1.0 / max(1, len(context_mapping))

    econ_by_crop: dict[str, dict[str, Any]] = {}
    econ_components: dict[str, float] = {}
    for crop in allowed:
        econ = lookup_fusion_economics(econ_table, crop, state, season)
        econ_by_crop[crop] = econ
        econ_components[crop] = econ_component(
            econ.get("profit_percentile"),
            econ.get("risk_percentile"),
            lambda_risk,
        )

    stage_top3_sets: list[set[str]] = []
    core_top3 = _topk_mapping(core_mapping, allowed, 3)
    context_top3 = _topk_mapping(context_mapping, allowed, 3)
    econ_top3 = _topk_mapping(econ_components, allowed, 3)
    stage_top3_sets.extend(
        [
            {row["crop"] for row in core_top3},
            {row["crop"] for row in context_top3},
            {row["crop"] for row in econ_top3},
        ]
    )

    ranked: list[dict[str, Any]] = []
    for crop in allowed:
        p_core = float(core_mapping.get(crop, core_neutral))
        p_context = float(context_mapping.get(crop, context_neutral))
        econ = econ_by_crop[crop]
        econ_score = econ_components[crop]
        score = (
            weights["core"] * p_core
            + weights["context"] * p_context
            + weights["econ"] * econ_score
        )
        score = float(min(1.0, max(0.0, score)))
        limited: list[str] = []
        if crop not in core_mapping:
            limited.append("core")
        if crop not in context_mapping:
            limited.append("context")
        if econ.get("fallback") == "no_data":
            limited.append("econ")
        elif econ.get("fallback") == "all_india":
            limited.append("econ_all_india")
        if crop in unknown_season:
            limited.append("season")
        ranked.append(
            {
                "crop": crop,
                "score": score,
                "p_core": p_core,
                "p_context": p_context,
                "econ_score": econ_score,
                "econ": econ,
                "limited_data": limited,
                "suitable_seasons": suitable_seasons(crop, season_map),
                "season_compatible": is_season_compatible(
                    crop, season, season_map
                ),
            }
        )
    ranked.sort(key=lambda row: (-row["score"], -row["p_core"], row["crop"]))

    requested_top_k = int(top_k if top_k is not None else fusion_config.get("top_k", 5))
    requested_top_k = max(1, min(requested_top_k, len(ranked)))
    selected = ranked[:requested_top_k]

    shap_data = (
        compute_shap_data(resolved["core_row"], core_bundle)
        if include_shap
        else None
    )
    individual = individual_algorithms(
        core_row=resolved["core_row"],
        context_row=resolved["context_row"],
        econ_table=econ_table,
        allowed=allowed,
        state=state,
        season=season,
        lambda_risk=lambda_risk,
        core_bundle=core_bundle,
        core_ensemble_bundle=core_ensemble_bundle,
        context_bundle=context_bundle,
        core_mapping=core_mapping,
        core_ensemble_mapping=core_ensemble_mapping,
        context_mapping=context_mapping,
        context_member_mappings=context_members,
    )
    algorithm_top3_sets = [
        {row["crop"] for row in algorithm["top3"]}
        for algorithm in individual
        if algorithm.get("top3")
    ]

    recommendations: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        crop = row["crop"]
        confidence = _confidence(
            crop,
            ranked,
            stage_top3_sets,
            algorithm_top3_sets,
            row["limited_data"],
            fusion_config.get("confidence", {}),
        )
        econ = row["econ"]
        recommendations.append(
            {
                "rank": index,
                "crop": crop,
                "score": round(float(row["score"]), 6),
                "stage_scores": {
                    "core": round(float(row["p_core"]), 6),
                    "context": round(float(row["p_context"]), 6),
                    "econ": round(float(row["econ_score"]), 6),
                },
                "stage_probabilities": {
                    "core": round(float(row["p_core"]), 6),
                    "context": round(float(row["p_context"]), 6),
                    "econ": round(float(row["econ_score"]), 6),
                },
                "stage_availability": {
                    "core": crop in core_mapping,
                    "context": crop in context_mapping,
                    "econ": econ.get("fallback") != "no_data",
                },
                "limited_data": list(row["limited_data"]),
                "confidence": confidence["label"],
                "confidence_detail": confidence,
                "indicative_profit": econ.get("indicative_profit"),
                "indicative_risk": econ.get("indicative_risk"),
                "profit_percentile": econ.get("profit_percentile"),
                "risk_percentile": econ.get("risk_percentile"),
                "econ_fallback": econ.get("fallback"),
                "suitable_seasons": list(row["suitable_seasons"]),
                "season_compatible": bool(row["season_compatible"]),
                "reasons": {
                    "parameter_fit": parameter_fit_reasons(
                        crop, values, crop_ranges
                    ),
                    "shap_core": shap_reasons(crop, shap_data, top_n=3),
                },
                "fertilizer_advice": fertilizer_advice(
                    crop, values, crop_ranges
                ),
            }
        )

    return {
        "version": "fusion_v1",
        "inputs": {
            key: _round(value) if isinstance(value, (int, float)) else value
            for key, value in values.items()
        },
        "resolved": {
            "state": state,
            "district": district,
            "district_key": values.get("district_key"),
            "season": season,
            "profile_level": resolved["profile_level"],
            "profile_rows": resolved["profile_rows"],
        },
        "assumed_inputs": resolved["assumed_inputs"],
        "candidate_count": len(candidates),
        "season_filter": {
            "requested": season,
            "kept": len(allowed),
            "filtered_out": [
                {"crop": crop, "suitable_seasons": suitable_seasons(crop, season_map)}
                for crop in filtered
            ],
            "unknown_season_crops": unknown_season,
        },
        "recommendations": recommendations,
        "individual_algorithms": individual,
        "disclaimer": fusion_config.get("disclaimer", DEFAULT_CONFIG["fusion"]["disclaimer"]),
        "no_absolute_currency": True,
        "notes": [
            resolved.get("profile_note")
            or "Missing inputs were filled from district_profile.parquet, then state/national medians.",
            "Economics is relative only: percentiles and High/Medium/Low bands, never rupees.",
            "SHAP values explain the core tree model; crops absent from that model are marked limited_data.",
        ],
    }


def clear_caches() -> None:
    """Clear process-level profile/config caches (used by tests)."""
    _load_profile_cached.cache_clear()
    _load_raw_d_seasons_cached.cache_clear()
    _load_crop_ranges_cached.cache_clear()
    _load_season_map_cached.cache_clear()
    _load_context_frame_cached.cache_clear()
    cache = getattr(_shap_explainer, "_cache", None)
    if cache is not None:
        cache.clear()
