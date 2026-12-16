"""Phase 5 Stage 3 relative-economics table, API and report contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models.econ_schema import (
    ECON_TABLE_COLUMNS,
    FORBIDDEN_ECON_COLUMNS,
    INDICATIVE_BANDS,
    profit_band_for_percentile,
    risk_band_for_percentile,
)
from src.models.econ_table import (
    lookup_economics,
    rank_crops,
    table_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLE_PATH = MODELS_DIR / "econ_table.parquet"
MODEL_CARD = MODELS_DIR / "model_card.json"
ECON_JSON = REPORTS_DIR / "econ_metrics.json"
ECON_MD = REPORTS_DIR / "econ_metrics.md"
YIELD_ARTIFACT = MODELS_DIR / "econ_yield_model.joblib"

FORBIDDEN_KEYS = {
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


def _card() -> dict:
    return json.loads(MODEL_CARD.read_text(encoding="utf-8"))


def _config() -> dict:
    return yaml.safe_load(
        (PROJECT_ROOT / "configs" / "phase5.yaml").read_text(encoding="utf-8")
    )


def _table() -> pd.DataFrame:
    assert TABLE_PATH.exists(), "Run scripts/train_phase5.py first"
    return pd.read_parquet(TABLE_PATH)


def _walk_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(str(key).lower())
            keys |= _walk_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            keys |= _walk_keys(item)
    return keys


# ---------------------------------------------------------------------------
# Table contract
# ---------------------------------------------------------------------------


def test_econ_table_contract_and_relative_only_columns() -> None:
    table = _table()
    assert list(table.columns) == ECON_TABLE_COLUMNS
    assert not set(table.columns) & FORBIDDEN_ECON_COLUMNS
    assert len(table) == 122
    state_rows = table.loc[table["source"].eq("state_season")]
    india_rows = table.loc[table["source"].eq("all_india")]
    assert len(state_rows) == 95
    assert len(india_rows) == 27
    assert table["crop"].nunique() == 27
    assert state_rows["state"].nunique() == 16
    assert set(table["season"]) == {"Kharif", "Perennial", "Rabi", "Year-round"}
    assert not table.duplicated(["crop", "state", "season"]).any()
    assert table["profit_percentile"].between(0.0, 100.0).all()
    assert table["risk_percentile"].between(0.0, 100.0).all()
    assert set(table["profit_band"]).issubset(set(INDICATIVE_BANDS))
    assert set(table["risk_band"]).issubset(set(INDICATIVE_BANDS))
    assert (table["sample_count"] >= 0).all()
    assert (table["comparison_size"] >= 1).all()
    assert table["relative_only"].all()
    assert (
        table.loc[table["comparison_size"].eq(1), "single_crop_group"].all()
    )
    assert table.loc[table["source"].eq("all_india"), "state"].eq("ALL_INDIA").all()

    summary = table_summary(table)
    assert summary["rows"] == 122
    assert summary["crops"] == 27
    assert summary["states"] == 16
    assert summary["state_season_rows"] == 95
    assert summary["all_india_rows"] == 27
    assert summary["percentile_range"] == [pytest.approx(8.333333), pytest.approx(100.0)]


def test_econ_bands_follow_the_declared_thresholds() -> None:
    config = _config()["econ"]
    table = _table()
    for row in table.itertuples(index=False):
        assert row.profit_band == profit_band_for_percentile(
            row.profit_percentile,
            high=config["profit_high_threshold"],
            low=config["profit_low_threshold"],
        )
        assert row.risk_band == risk_band_for_percentile(
            row.risk_percentile,
            high=config["risk_high_threshold"],
            low=config["risk_low_threshold"],
        )


# ---------------------------------------------------------------------------
# Lookup and fallbacks
# ---------------------------------------------------------------------------


def test_lookup_exact_row_and_all_india_fallback() -> None:
    table = _table()
    state_row = table.loc[table["source"].eq("state_season")].iloc[0]
    exact = lookup_economics(
        table, state_row["crop"], state_row["state"], state_row["season"]
    )
    assert exact["fallback"] == "state_season"
    assert exact["has_data"] is True
    assert exact["crop"] == state_row["crop"]
    assert exact["sample_count"] == int(state_row["sample_count"])
    assert exact["profit_band"] == state_row["profit_band"]
    assert exact["profit_percentile"] == pytest.approx(
        float(state_row["profit_percentile"]), abs=1e-4
    )

    india_row = table.loc[table["source"].eq("all_india")].iloc[0]
    fallback = lookup_economics(
        table, india_row["crop"], "Not A Real State", india_row["season"]
    )
    assert fallback["fallback"] == "all_india"
    assert fallback["has_data"] is True
    assert fallback["crop"] == india_row["crop"]
    assert fallback["sample_count"] == int(india_row["sample_count"])


def test_lookup_neutral_no_data_is_flagged_not_an_estimate() -> None:
    table = _table()
    result = lookup_economics(table, "not a canonical crop", "Punjab", "Kharif")
    assert result["fallback"] == "no_data"
    assert result["has_data"] is False
    assert result["profit_percentile"] == pytest.approx(50.0)
    assert result["risk_percentile"] == pytest.approx(50.0)
    assert result["profit_band"] == "Medium"
    assert result["risk_band"] == "Medium"
    assert result["sample_count"] == 0
    assert result["indicative_profit"] in INDICATIVE_BANDS
    assert result["indicative_risk"] in INDICATIVE_BANDS
    assert "placeholder" in result["note"].lower()
    assert "no_data" in result["note"]


def test_econ_lookup_never_exposes_absolute_currency_fields() -> None:
    table = _table()
    for row in table.head(12).itertuples(index=False):
        payload = lookup_economics(table, row.crop, row.state, row.season)
        keys = _walk_keys(payload)
        assert not keys & FORBIDDEN_KEYS
        assert not keys & FORBIDDEN_ECON_COLUMNS
        assert "median_profit_per_ha" not in keys
        assert "revenue" not in keys
        assert "cost" not in keys
        # The only numeric payload fields are relative percentiles and counts.
        for key, value in payload.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and key not in {
                "profit_percentile",
                "risk_percentile",
                "sample_count",
                "comparison_size",
            }:
                raise AssertionError((key, value))


def test_rank_crops_is_ordered_by_relative_profit_then_risk() -> None:
    table = _table()
    season = "Kharif"
    candidates = (
        table.loc[
            table["source"].eq("all_india") & table["season"].eq(season), "crop"
        ]
        .drop_duplicates()
        .tolist()
    )
    assert len(candidates) >= 3
    ranked = rank_crops(table, candidates, "Not A Real State", season)
    assert len(ranked) == len(candidates)
    assert [row["rank"] for row in ranked] == list(range(1, len(ranked) + 1))
    keys = [
        (-row["profit_percentile"], row["risk_percentile"], row["crop"])
        for row in ranked
    ]
    assert keys == sorted(keys)
    assert all(row["indicative_profit"] in INDICATIVE_BANDS for row in ranked)


# ---------------------------------------------------------------------------
# Reports, yield model and model card
# ---------------------------------------------------------------------------


def test_yield_model_is_reported_honestly_and_dropped_if_weak() -> None:
    payload = json.loads(ECON_JSON.read_text(encoding="utf-8"))
    yield_model = payload["yield_model"]
    assert yield_model["status"] in {"kept", "dropped_weak_signal"}
    assert yield_model["group_key"] == "district"
    assert yield_model["cv_folds"] == 5
    assert "within crop" in yield_model["target"]
    assert len(yield_model["per_fold"]) == 5
    for key in ["mae_z", "r2", "rmse_z", "baseline_mae_z", "raw_mae_t_ha"]:
        assert np.isfinite(float(yield_model["metrics"][key])), key
    assert "gate_min_r2" in yield_model
    if yield_model["status"] == "dropped_weak_signal":
        assert yield_model["artifact"] is None
        assert not YIELD_ARTIFACT.exists()
        assert "does not clear" in yield_model["reason"]
    else:
        assert yield_model["artifact"] is not None
        assert YIELD_ARTIFACT.exists()
        assert "clears" in yield_model["reason"]


def test_econ_report_states_output_contract_and_honesty_note() -> None:
    text = ECON_MD.read_text(encoding="utf-8")
    for phrase in [
        "# Phase 5 Stage 3 relative economics",
        "High/Medium/Low",
        "no absolute",
        "no_data",
        "GroupKFold",
        "R2",
        "Honesty note",
        "synthetic",
        "not a recommendation",
    ]:
        assert phrase in text, phrase

    payload = json.loads(ECON_JSON.read_text(encoding="utf-8"))
    assert payload["output_policy"]["absolute_currency_exported"] is False
    assert payload["output_policy"]["user_facing_field"] == (
        "Indicative profit: High/Medium/Low"
    )
    assert payload["table"]["relative_only"] is True
    assert payload["table"]["fallback_order"] == [
        "state_season",
        "all_india_crop_season",
        "neutral_0.5_no_data",
    ]
    serialised = json.dumps(payload)
    for forbidden in [
        "median_profit_per_ha",
        "median_revenue_per_ha",
        "median_total_cost_per_ha",
        "profit_margin_pct",
        "Profit_Rs",
        "Revenue_Rs",
        "Total_Cost_Rs",
    ]:
        assert forbidden not in serialised, forbidden


def test_econ_model_card_preserves_legacy_core_and_context_sections() -> None:
    card = _card()
    assert card["model_family"] == "agrovision_legacy_v1"
    assert card["metrics"]["best_k"] == 1
    assert "core_suitability" in card
    assert "context_prior" in card
    econ = card["relative_economics"]
    assert econ["model_family"] == "agrovision_relative_economics_v1"
    assert econ["table"]["path"].endswith("econ_table.parquet")
    assert Path(PROJECT_ROOT / econ["table"]["path"]).exists()
    assert econ["table"]["summary"]["rows"] == 122
    assert econ["output_policy"]["absolute_currency_exported"] is False
    assert econ["yield_model"]["status"] in {"kept", "dropped_weak_signal"}
    assert econ["honesty_note"]
    assert "High/Medium/Low" in econ["output_policy"]["user_facing_field"]
