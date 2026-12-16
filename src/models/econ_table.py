"""Build and query the Phase 5 Stage 3 relative-economics table.

The table's unit of analysis is canonical crop x state x season.  It stores
percentiles and counts only, plus an explicit all-India fallback.  A lookup that
has no state row and no all-India row returns a neutral 0.5 percentile marked
``no_data``; it never invents an absolute return.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from src.data.aliases import normalise_crop_name
from src.data.build import normalise_season
from src.models.econ_schema import (
    DEFAULT_NEUTRAL_PERCENTILE,
    DEFAULT_PROFIT_HIGH,
    DEFAULT_PROFIT_LOW,
    DEFAULT_RISK_HIGH,
    DEFAULT_RISK_LOW,
    DEFAULT_SMALL_SAMPLE_ROWS,
    ECON_TABLE_COLUMNS,
    INDICATIVE_BANDS,
    profit_band_for_percentile,
    risk_band_for_percentile,
    validate_no_absolute_currency,
)

STATE_FALLBACK = "ALL_INDIA"
STATE_SOURCE = "state_season"
INDIA_SOURCE = "all_india"
NO_DATA_SOURCE = "no_data"


def _band(value: float, high: float, low: float) -> str:
    return profit_band_for_percentile(value, high=high, low=low)


def build_econ_table(
    econ: pd.DataFrame,
    *,
    profit_high_threshold: float = DEFAULT_PROFIT_HIGH,
    profit_low_threshold: float = DEFAULT_PROFIT_LOW,
    risk_high_threshold: float = DEFAULT_RISK_HIGH,
    risk_low_threshold: float = DEFAULT_RISK_LOW,
    small_sample_rows: int = DEFAULT_SMALL_SAMPLE_ROWS,
) -> pd.DataFrame:
    """Build the crop x state x season percentile table with all-India rows.

    State rows reuse Phase 3's within-state-season percentile ranks.  All-India
    fallback rows rank the season-level median profit/risk across crops.  The
    absolute reference columns exist only transiently and are dropped before the
    table is returned.
    """
    required = {
        "crop",
        "state",
        "season",
        "n_rows",
        "profit_pct_rank_within_state_season",
        "risk_pct_rank_within_state_season",
        "median_profit_per_ha",
        "median_risk_score",
    }
    missing = sorted(required - set(econ.columns))
    if missing:
        raise ValueError(f"econ.parquet is missing required columns: {missing}")

    base = econ.copy()
    base["season"] = base["season"].map(normalise_season)
    base["crop"] = base["crop"].map(normalise_crop_name)
    base["state"] = base["state"].astype(str).str.strip()

    comparison_size = (
        base.groupby(["state", "season"], dropna=False)["crop"]
        .transform("nunique")
        .astype(int)
    )
    state_rows = pd.DataFrame(
        {
            "crop": base["crop"],
            "state": base["state"],
            "season": base["season"],
            "profit_percentile": pd.to_numeric(
                base["profit_pct_rank_within_state_season"], errors="coerce"
            ),
            "risk_percentile": pd.to_numeric(
                base["risk_pct_rank_within_state_season"], errors="coerce"
            ),
            "sample_count": pd.to_numeric(base["n_rows"], errors="coerce")
            .fillna(0)
            .astype(int),
            "comparison_size": comparison_size,
            "source": STATE_SOURCE,
        }
    )

    india = (
        base.groupby(["crop", "season"], dropna=False)
        .agg(
            profit_reference=("median_profit_per_ha", "median"),
            risk_reference=("median_risk_score", "median"),
            sample_count=("n_rows", "sum"),
        )
        .reset_index()
    )
    india["profit_percentile"] = (
        india.groupby("season", dropna=False)["profit_reference"]
        .rank(pct=True, method="average")
        .mul(100.0)
    )
    india["risk_percentile"] = (
        india.groupby("season", dropna=False)["risk_reference"]
        .rank(pct=True, method="average")
        .mul(100.0)
    )
    india["comparison_size"] = (
        india.groupby("season", dropna=False)["crop"]
        .transform("nunique")
        .astype(int)
    )
    india["state"] = STATE_FALLBACK
    india["source"] = INDIA_SOURCE
    india = india[
        [
            "crop",
            "state",
            "season",
            "profit_percentile",
            "risk_percentile",
            "sample_count",
            "comparison_size",
            "source",
        ]
    ]

    table = pd.concat([state_rows, india], ignore_index=True)
    table["profit_percentile"] = (
        pd.to_numeric(table["profit_percentile"], errors="coerce")
        .fillna(DEFAULT_NEUTRAL_PERCENTILE)
        .clip(0.0, 100.0)
    )
    table["risk_percentile"] = (
        pd.to_numeric(table["risk_percentile"], errors="coerce")
        .fillna(DEFAULT_NEUTRAL_PERCENTILE)
        .clip(0.0, 100.0)
    )
    table["profit_band"] = [
        _band(value, profit_high_threshold, profit_low_threshold)
        for value in table["profit_percentile"]
    ]
    table["risk_band"] = [
        risk_band_for_percentile(
            value, high=risk_high_threshold, low=risk_low_threshold
        )
        for value in table["risk_percentile"]
    ]
    table["sample_count"] = table["sample_count"].fillna(0).astype(int)
    table["comparison_size"] = table["comparison_size"].fillna(1).astype(int)
    table["single_crop_group"] = table["comparison_size"] <= 1
    table["small_sample"] = table["sample_count"] < int(small_sample_rows)
    table["relative_only"] = True
    table = table[ECON_TABLE_COLUMNS].sort_values(
        ["crop", "state", "season"], kind="stable"
    )
    table = table.reset_index(drop=True)
    validate_no_absolute_currency(list(table.columns))
    return table


def save_econ_table(table: pd.DataFrame, path: str | Path) -> Path:
    validate_no_absolute_currency(list(table.columns))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path


def load_econ_table(path: str | Path) -> pd.DataFrame:
    table = pd.read_parquet(path)
    validate_no_absolute_currency(list(table.columns))
    return table


def _key(value: Any) -> str:
    return normalise_crop_name(value).casefold()


def _state_key(value: Any) -> str:
    return str(value).strip().casefold()


def _season_key(value: Any) -> str:
    normalised = normalise_season(value)
    return str(normalised).strip().casefold()


def _keyed_rows(table: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Return an O(1) lookup index for the immutable economics table.

    The shipped table is static for the lifetime of the process, but a naive
    lookup rebuilt three normalised columns and copied the whole frame for
    every one of the ~84 candidate crops.  Building the index once turns that
    repeated work into a handful of dictionary lookups.
    """
    cached = table.attrs.get("_agrovision_keyed_rows")
    if isinstance(cached, dict):
        return cached
    keyed = table.copy()
    keyed["_crop_key"] = keyed["crop"].map(_key)
    keyed["_state_key"] = keyed["state"].map(_state_key)
    keyed["_season_key"] = keyed["season"].map(_season_key)
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in keyed.to_dict("records"):
        key = (
            str(record["_crop_key"]),
            str(record["_state_key"]),
            str(record["_season_key"]),
        )
        rows.setdefault(key, record)
    table.attrs["_agrovision_keyed_rows"] = rows
    return rows


def _row_payload(
    row: Mapping[str, Any],
    *,
    fallback: str,
    requested_crop: Any,
    requested_state: Any,
    requested_season: Any,
) -> dict[str, Any]:
    return {
        "crop": str(row["crop"]),
        "state": str(row["state"]),
        "season": str(row["season"]),
        "profit_percentile": round(float(row["profit_percentile"]), 4),
        "risk_percentile": round(float(row["risk_percentile"]), 4),
        "profit_band": str(row["profit_band"]),
        "risk_band": str(row["risk_band"]),
        "indicative_profit": str(row["profit_band"]),
        "indicative_risk": str(row["risk_band"]),
        "sample_count": int(row["sample_count"]),
        "comparison_size": int(row["comparison_size"]),
        "single_crop_group": bool(row["single_crop_group"]),
        "small_sample": bool(row["small_sample"]),
        "relative_only": True,
        "fallback": fallback,
        "has_data": True,
        "requested": {
            "crop": str(requested_crop),
            "state": str(requested_state),
            "season": str(requested_season),
        },
        "note": (
            "Relative percentile only; no absolute currency value is returned. "
            "Indicative profit is High/Medium/Low for comparison, not a forecast."
        ),
    }


def lookup_economics(
    table: pd.DataFrame,
    crop: Any,
    state: Any,
    season: Any,
    *,
    neutral_percentile: float = DEFAULT_NEUTRAL_PERCENTILE,
) -> dict[str, Any]:
    """Look up one crop's relative economics with explicit fallbacks.

    Order: exact state+season -> all-India crop+season -> neutral 0.5 marked
    ``no_data``.  The neutral row is a placeholder, not an estimate.
    """
    validate_no_absolute_currency(list(table.columns))
    crop_key = _key(crop)
    state_key = _state_key(state)
    season_key = _season_key(season)

    rows = _keyed_rows(table)
    row = rows.get((crop_key, state_key, season_key))
    if row is not None:
        fallback = (
            INDIA_SOURCE
            if state_key == STATE_FALLBACK.casefold()
            else STATE_SOURCE
        )
        return _row_payload(
            row,
            fallback=fallback,
            requested_crop=crop,
            requested_state=state,
            requested_season=season,
        )

    if state_key != STATE_FALLBACK.casefold():
        row = rows.get((crop_key, STATE_FALLBACK.casefold(), season_key))
        if row is not None:
            return _row_payload(
                row,
                fallback=INDIA_SOURCE,
                requested_crop=crop,
                requested_state=state,
                requested_season=season,
            )

    neutral = float(neutral_percentile)
    return {
        "crop": str(crop),
        "state": str(state),
        "season": str(season),
        "profit_percentile": neutral,
        "risk_percentile": neutral,
        "profit_band": _band(neutral, DEFAULT_PROFIT_HIGH, DEFAULT_PROFIT_LOW),
        "risk_band": risk_band_for_percentile(neutral),
        "indicative_profit": _band(
            neutral, DEFAULT_PROFIT_HIGH, DEFAULT_PROFIT_LOW
        ),
        "indicative_risk": risk_band_for_percentile(neutral),
        "sample_count": 0,
        "comparison_size": 0,
        "single_crop_group": False,
        "small_sample": True,
        "relative_only": True,
        "fallback": NO_DATA_SOURCE,
        "has_data": False,
        "requested": {
            "crop": str(crop),
            "state": str(state),
            "season": str(season),
        },
        "note": (
            "No state or all-India row; neutral 0.5 is a placeholder marked "
            "no_data, not an estimate. No absolute currency value is returned."
        ),
    }


def rank_crops(
    table: pd.DataFrame,
    crops: Iterable[Any],
    state: Any,
    season: Any,
) -> list[dict[str, Any]]:
    """Rank candidate crops by relative profit, then lower risk."""
    rows = [
        lookup_economics(table, crop, state, season) for crop in crops
    ]
    rows.sort(
        key=lambda row: (
            -float(row["profit_percentile"]),
            float(row["risk_percentile"]),
            str(row["crop"]),
        )
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def table_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Return compact diagnostics for reports and the model card."""
    state_rows = table[table["source"].eq(STATE_SOURCE)]
    india_rows = table[table["source"].eq(INDIA_SOURCE)]
    return {
        "rows": int(len(table)),
        "crops": int(table["crop"].nunique()),
        "states": int(state_rows["state"].nunique()),
        "seasons": sorted(table["season"].dropna().unique().tolist()),
        "state_season_rows": int(len(state_rows)),
        "all_india_rows": int(len(india_rows)),
        "single_crop_groups": int(table["single_crop_group"].sum()),
        "small_sample_rows": int(table["small_sample"].sum()),
        "profit_band_counts": {
            band: int((table["profit_band"] == band).sum())
            for band in INDICATIVE_BANDS
        },
        "risk_band_counts": {
            band: int((table["risk_band"] == band).sum())
            for band in INDICATIVE_BANDS
        },
        "percentile_range": [
            float(np.nanmin(table["profit_percentile"])),
            float(np.nanmax(table["profit_percentile"])),
        ],
    }
