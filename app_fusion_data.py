"""Cached data access and lightweight helpers for the Phase 7 dashboard.

Nothing in this module trains a model.  The Streamlit app calls the cached
loaders once per process, then passes the same in-memory objects into
``src.fusion.recommend.recommend`` on every prediction.
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_DIR / "reports"
PROFILE_PATH = PROJECT_DIR / "data" / "processed" / "district_profile.parquet"
ECON_TABLE_PATH = PROJECT_DIR / "models" / "econ_table.parquet"

AUTOFILL_FIELDS: tuple[str, ...] = (
    "N",
    "P",
    "K",
    "ph",
    "temperature",
    "humidity",
    "rainfall",
)
HISTORY_MAX = 20

# Display order and label keys for the optional categorical controls.
SOIL_TYPES: tuple[str, ...] = (
    "Clay soil",
    "Sandy soil",
    "Loamy soil",
    "Black Soil",
    "Red soil",
    "Alluvial soil",
    "Laterite soil",
)
WATER_SOURCES: tuple[str, ...] = ("irrigated", "rainfed")

SOIL_I18N: dict[str, str] = {
    "Clay soil": "soil_clay",
    "Sandy soil": "soil_sandy",
    "Loamy soil": "soil_loamy",
    "Black Soil": "soil_black",
    "Red soil": "soil_red",
    "Alluvial soil": "soil_alluvial",
    "Laterite soil": "soil_laterite",
}
WATER_I18N: dict[str, str] = {
    "irrigated": "water_irrigated",
    "rainfed": "water_rainfed",
}
SEASON_I18N: dict[str, str] = {
    "Kharif": "season_kharif",
    "Rabi": "season_rabi",
    "Summer": "season_summer",
    "Autumn": "season_autumn",
    "Winter": "season_winter",
    "Whole Year": "season_whole_year",
}


@st.cache_resource(show_spinner=False)
def load_fusion_assets() -> dict[str, Any]:
    """Load the fusion profile, tables and model bundles once per process."""
    from src.fusion.recommend import (
        _load_context_frame_cached,
        _load_crop_ranges_cached,
        _load_season_map_cached,
        load_district_profile,
        load_fusion_config,
    )
    from src.models.econ_table import load_econ_table
    from src.models.predict_context import load_context_bundle
    from src.models.predict_core import load_core_bundle

    profile = load_district_profile(PROFILE_PATH)
    state_districts: dict[str, list[str]] = {}
    for state, group in profile.groupby("state", sort=True):
        state_districts[str(state)] = sorted(
            group["district"].dropna().astype(str).unique()
        )
    seasons = [
        season
        for season in ("Kharif", "Rabi", "Summer", "Autumn", "Winter", "Whole Year")
        if season in set(profile["season"].astype(str))
    ]
    assets = {
        "config": load_fusion_config(),
        "profile": profile,
        "econ_table": load_econ_table(ECON_TABLE_PATH),
        "core_bundle": load_core_bundle("single"),
        "core_ensemble": load_core_bundle("ensemble"),
        "context_bundle": None,
        "crop_ranges": _load_crop_ranges_cached(),
        "season_map": _load_season_map_cached(),
        "context_frame": _load_context_frame_cached(),
        "state_districts": state_districts,
        "states": sorted(state_districts),
        "seasons": seasons,
    }
    try:
        assets["context_bundle"] = load_context_bundle()
    except FileNotFoundError:
        # Context-prior model (~256 MB) is deliberately not committed to GitHub
        # (100 MB file cap).  It is regenerated locally by scripts/train_phase5.py
        # and self-heals on first boot.  On Streamlit Cloud a fresh clone won't
        # have it, so we fall back to running without the context stage.
        pass
    for bundle_key in ("core_bundle", "core_ensemble"):
        _use_single_thread(assets[bundle_key].get("estimator"))
    if assets["context_bundle"] is not None:
        _use_single_thread(assets["context_bundle"].get("estimator"))
    return assets


def _use_single_thread(estimator: object, seen: set[int] | None = None) -> None:
    """Disable nested joblib workers for one-row UI predictions.

    The saved artifacts were trained with ``n_jobs=-1``.  That is ideal for
    offline training but each single-row ``predict_proba`` call would otherwise
    start and tear down process pools.  Runtime inference is faster and much
    lighter on memory with one worker; no model parameter or training result is
    changed.
    """
    if estimator is None:
        return
    if seen is None:
        seen = set()
    if id(estimator) in seen:
        return
    seen.add(id(estimator))
    if hasattr(estimator, "n_jobs"):
        try:
            estimator.n_jobs = 1  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass
    for attribute in ("named_estimators_", "named_steps"):
        children = getattr(estimator, attribute, None)
        if isinstance(children, Mapping):
            for child in children.values():
                _use_single_thread(child, seen)
    calibrators = getattr(estimator, "calibrated_classifiers_", None)
    if calibrators:
        for calibrated in calibrators:
            _use_single_thread(getattr(calibrated, "estimator", None), seen)


def profile_numeric_ranges(profile: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return widget bounds covering both the legacy CSV and district profile."""
    columns = {
        "N": "N_prior",
        "P": "P_prior",
        "K": "K_prior",
        "ph": "ph",
        "temperature": "temperature",
        "humidity": "humidity",
        "rainfall": "rainfall",
    }
    output: dict[str, dict[str, float]] = {}
    for field, column in columns.items():
        series = pd.to_numeric(profile[column], errors="coerce").dropna()
        output[field] = {
            "min": float(series.min()),
            "max": float(series.max()),
        }
    return output


def district_average(
    profile: pd.DataFrame,
    state: str,
    district: str,
    season: str,
) -> dict[str, float] | None:
    """Return the seven autofill inputs for a district+season row.

    The exact district+season rows are used when present.  If the district row
    is absent, state+season rows are mean-aggregated (never just the first row),
    mirroring the resolution hierarchy used by the fusion engine.
    """
    columns = {
        "N": "N_prior",
        "P": "P_prior",
        "K": "K_prior",
        "ph": "ph",
        "temperature": "temperature",
        "humidity": "humidity",
        "rainfall": "rainfall",
    }
    state_match = profile["state"].astype(str) == str(state)
    season_match = profile["season"].astype(str) == str(season)
    exact = profile.loc[
        state_match
        & (profile["district"].astype(str) == str(district))
        & season_match
    ]
    fallback = profile.loc[state_match & season_match]
    if exact.empty and fallback.empty:
        fallback = profile.loc[state_match]
    if exact.empty and fallback.empty:
        return None

    if not exact.empty:
        row = exact.iloc[0]
        values: dict[str, float | None] = {}
        for field, column in columns.items():
            raw = row.get(column)
            try:
                values[field] = None if pd.isna(raw) else float(raw)
            except (TypeError, ValueError):
                values[field] = None
        if any(value is None for value in values.values()):
            means = exact[list(columns.values())].mean(numeric_only=True)
            for field, column in columns.items():
                if values[field] is None and not pd.isna(means.get(column)):
                    values[field] = float(means[column])
    else:
        means = fallback[list(columns.values())].mean(numeric_only=True)
        values = {
            field: (None if pd.isna(means.get(column)) else float(means[column]))
            for field, column in columns.items()
        }
    if any(value is None or pd.isna(value) for value in values.values()):
        return None
    return {field: float(value) for field, value in values.items() if value is not None}


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_recommend(payload_items: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    from src.fusion.recommend import recommend

    assets = load_fusion_assets()
    payload = dict(payload_items)
    # SHAP is computed on demand for the visible recommendation.  Keeping it
    # out of the ranking path brings a cold prediction to roughly 0.5 s while
    # preserving identical rankings, confidence and advice.
    return recommend(
        payload,
        top_k=3,
        include_shap=False,
        config=assets["config"],
        profile=assets["profile"],
        econ_table=assets["econ_table"],
        core_bundle=assets["core_bundle"],
        core_ensemble_bundle=assets["core_ensemble"],
        context_bundle=assets["context_bundle"],
        crop_ranges=assets["crop_ranges"],
        season_map=assets["season_map"],
    )


def cached_recommend(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run the fusion engine with cached assets and cached identical inputs."""
    items = tuple(
        sorted(
            (str(key), value)
            for key, value in payload.items()
            if value is not None
        )
    )
    return _cached_recommend(items)


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_shap_values(
    payload_items: tuple[tuple[str, Any], ...],
) -> dict[str, Any]:
    from src.fusion.recommend import compute_shap_data, resolve_inputs

    assets = load_fusion_assets()
    payload = dict(payload_items)
    resolved = resolve_inputs(
        payload,
        profile=assets["profile"],
    )
    return compute_shap_data(resolved["core_row"], assets["core_bundle"])


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_shap_reasons(
    payload_items: tuple[tuple[str, Any], ...],
    crop: str,
) -> list[dict[str, Any]]:
    from src.fusion.recommend import shap_reasons

    shap_data = _cached_shap_values(payload_items)
    return shap_reasons(crop, shap_data, top_n=3)


def cached_shap_reasons(
    payload: Mapping[str, Any],
    crop: str,
) -> list[dict[str, Any]]:
    """SHAP top factors for one crop, computed outside the ranking path."""
    items = tuple(
        sorted(
            (str(key), value)
            for key, value in payload.items()
            if value is not None
        )
    )
    return _cached_shap_reasons(items, str(crop))


def build_history_item(
    payload: Mapping[str, Any],
    result: Mapping[str, Any],
    assumed_fields: Sequence[str] = (),
) -> dict[str, Any]:
    """Create one compact, JSON-friendly history entry for the sidebar."""
    recommendations = list(result.get("recommendations", []))
    top = recommendations[0] if recommendations else {}
    resolved = result.get("resolved", {}) or {}
    return {
        "id": uuid.uuid4().hex[:10],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            str(key): value
            for key, value in payload.items()
            if isinstance(value, (str, int, float)) and not isinstance(value, bool)
        },
        "assumed_fields": sorted({str(field) for field in assumed_fields}),
        "state": resolved.get("state"),
        "district": resolved.get("district"),
        "season": resolved.get("season"),
        "top": {
            "crop": top.get("crop"),
            "score": top.get("score"),
            "confidence": top.get("confidence"),
        },
        "top3": [
            {
                "crop": row.get("crop"),
                "score": row.get("score"),
                "confidence": row.get("confidence"),
            }
            for row in recommendations[:3]
        ],
    }


def append_history(
    history: list[dict[str, Any]],
    item: Mapping[str, Any],
    limit: int = HISTORY_MAX,
) -> list[dict[str, Any]]:
    """Keep the newest entries first and cap the list at ``limit``."""
    updated = [dict(item), *[dict(entry) for entry in history]]
    return updated[:limit]


def history_export_json(history: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(list(history), ensure_ascii=False, indent=2)


def history_export_csv(history: Sequence[Mapping[str, Any]]) -> str:
    rows: list[dict[str, Any]] = []
    for item in history:
        inputs = item.get("inputs", {}) or {}
        top3 = list(item.get("top3", []) or [])
        row: dict[str, Any] = {
            "id": item.get("id"),
            "timestamp": item.get("timestamp"),
            "state": item.get("state") or inputs.get("state"),
            "district": item.get("district") or inputs.get("district"),
            "season": item.get("season") or inputs.get("season"),
            "soil_type": inputs.get("soil_type"),
            "water_source": inputs.get("water_source"),
            "assumed_fields": "; ".join(item.get("assumed_fields", []) or []),
        }
        for field in AUTOFILL_FIELDS:
            row[field] = inputs.get(field)
        for index in range(3):
            entry = top3[index] if index < len(top3) else {}
            row[f"top{index + 1}_crop"] = entry.get("crop")
            row[f"top{index + 1}_score"] = entry.get("score")
            row[f"top{index + 1}_confidence"] = entry.get("confidence")
        rows.append(row)
    columns = [
        "id",
        "timestamp",
        "state",
        "district",
        "season",
        "soil_type",
        "water_source",
        *AUTOFILL_FIELDS,
        "assumed_fields",
        "top1_crop",
        "top1_score",
        "top1_confidence",
        "top2_crop",
        "top2_score",
        "top2_confidence",
        "top3_crop",
        "top3_score",
        "top3_confidence",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def load_report_data() -> dict[str, Any]:
    """Read the committed Phase 2/4/5/6 report artifacts (no retraining)."""
    def _json(name: str) -> dict[str, Any]:
        path = REPORTS_DIR / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    core_metrics = _json("core_metrics.json")
    fusion_metrics = _json("fusion_metrics.json")
    context_metrics = _json("context_metrics.json")
    legacy_metrics = _json("legacy_metrics.json")
    core_csv = pd.read_csv(REPORTS_DIR / "core_metrics.csv")
    context_csv = pd.read_csv(REPORTS_DIR / "context_metrics.csv")
    robustness = pd.read_csv(REPORTS_DIR / "core_robustness.csv")
    shap_importance = pd.read_csv(REPORTS_DIR / "core_shap_importance.csv")
    feature_importance = pd.read_csv(REPORTS_DIR / "core_feature_importance.csv")
    figures = {
        "calibration_curve": REPORTS_DIR / "core_calibration_curve.png",
        "per_crop_f1": REPORTS_DIR / "core_per_crop_f1.png",
        "shap_summary": REPORTS_DIR / "core_shap_summary.png",
        "feature_importance": REPORTS_DIR / "core_feature_importance.png",
        "learning_curves": REPORTS_DIR / "core_learning_curves.png",
        "confusion_matrix": REPORTS_DIR / "core_confusion_matrix.png",
        "top_confusions": REPORTS_DIR / "core_top_confusions.png",
        "shap_global": REPORTS_DIR / "core_shap_global.png",
    }
    return {
        "core_metrics_json": core_metrics,
        "fusion_metrics_json": fusion_metrics,
        "context_metrics_json": context_metrics,
        "legacy_metrics_json": legacy_metrics,
        "core_metrics_csv": core_csv,
        "context_metrics_csv": context_csv,
        "robustness": robustness,
        "shap_importance": shap_importance,
        "feature_importance": feature_importance,
        "figures": figures,
    }
