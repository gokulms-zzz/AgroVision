"""Tune and evaluate the Phase 6 fusion engine on D's temporal slices.

Protocol
--------
* Validation slice: D rows from 2009-2010.  The context prior used for
  validation is trained only through 2008.
* Test slice: D rows from 2011-2015.  The context prior used for testing is
  trained only through 2010, so no test-year label participates in either
  tuning or scoring.
* The core model is the fixed Phase 4 artifact; it was trained on B/K, not D.
* Stage 3 economics is the fixed Phase 5 relative table built from C.
* No random row split is used anywhere in the tuning or evaluation.

The grid maximises top-3 hit rate on the validation slice with
``w_core >= 0.4``.  The selected weights and lambda are written to
``configs/fusion.yaml``; the ablation, partial-input behaviour, sanity cases
and explanation example are written to ``reports/system_eval.md``.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data.build import normalise_season
from src.fusion.recommend import (
    DEFAULT_CONFIG,
    _season_for_core,
    _text_key,
    build_season_map,
    candidate_crops,
    is_season_compatible,
    load_district_profile,
    load_fusion_config,
    recommend,
)
from src.models.context_pipeline import (
    align_probabilities,
    build_estimator,
    load_context_training_frame,
)
from src.models.context_schema import CONTEXT_FEATURES, MODELS_DIR, TARGET, YEAR_COLUMN
from src.models.core_schema import NUMERIC_FEATURES, OPTIONAL_FEATURES
from src.models.econ_table import load_econ_table
from src.models.predict_context import load_context_bundle
from src.models.predict_core import load_core_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "fusion.yaml"
PHASE5_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase5.yaml"
REPORT_PATH = PROJECT_ROOT / "reports" / "system_eval.md"
METRICS_PATH = PROJECT_ROOT / "reports" / "fusion_metrics.json"
MODEL_CARD_PATH = PROJECT_ROOT / "models" / "model_card.json"
PROFILE_PATH = PROJECT_ROOT / "data" / "processed" / "district_profile.parquet"
CONTEXT_PATH = PROJECT_ROOT / "data" / "processed" / "context.parquet"
RAW_D_PATH = PROJECT_ROOT / "india_district_crop_dataset_1997_2015.csv"
ECON_PATH = PROJECT_ROOT / "models" / "econ_table.parquet"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rel_posix(path: str | Path) -> str:
    """Project-relative path with forward slashes (portable across OSes)."""
    return str(Path(path).relative_to(PROJECT_ROOT)).replace("\\", "/")


def _py(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _py(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(item) for item in value]
    return value


def _load_phase5_config() -> dict[str, Any]:
    if not PHASE5_CONFIG_PATH.exists():
        return {}
    loaded = yaml.safe_load(PHASE5_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return loaded if isinstance(loaded, dict) else {}


def _temporal_cache_path(train_end: int) -> Path:
    return MODELS_DIR / f"_fusion_context_temporal_{int(train_end)}.joblib"


def train_or_load_temporal_context(
    frame: pd.DataFrame,
    *,
    train_end: int,
    phase5_config: Mapping[str, Any],
    use_cache: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit the selected soft-voting context prior through ``train_end``."""
    cache_path = _temporal_cache_path(train_end)
    if use_cache and cache_path.exists():
        try:
            bundle = joblib.load(cache_path)
            if (
                isinstance(bundle, dict)
                and bundle.get("artifact_type") == "context_prior_temporal"
                and int(bundle.get("train_end", -1)) == int(train_end)
            ):
                return bundle, {
                    "path": _rel_posix(cache_path),
                    "loaded_from_cache": True,
                    "training_rows": int(bundle.get("training_rows", 0)),
                }
        except Exception:
            pass

    train = frame[frame[YEAR_COLUMN].astype(int) <= int(train_end)]
    if train.empty:
        raise ValueError(f"No D rows through {train_end} for temporal context model")
    labels = sorted(frame[TARGET].astype(str).unique().tolist())
    context_config = dict(phase5_config.get("context", {}))
    started = time.perf_counter()
    estimator = build_estimator("soft_voting", config=context_config)
    estimator.fit(train[CONTEXT_FEATURES], train[TARGET].astype(str))
    elapsed = time.perf_counter() - started
    bundle = {
        "artifact_type": "context_prior_temporal",
        "model_family": "agrovision_context_prior_temporal_v1",
        "generated_at_utc": _utc_now(),
        "model_key": "soft_voting",
        "display_name": "Soft-voting ensemble (temporal)",
        "classes": labels,
        "feature_columns": list(CONTEXT_FEATURES),
        "estimator": estimator,
        "train_end": int(train_end),
        "training_rows": int(len(train)),
        "trained_on": f"D context rows through {int(train_end)}",
        "fit_seconds": round(elapsed, 2),
        "honesty_note": (
            "Temporal context model used only for fusion tuning/evaluation. "
            "It is trained before the slice it scores and is not the deployed "
            "artifact."
        ),
    }
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, cache_path, compress=3)
    return bundle, {
        "path": _rel_posix(cache_path),
        "loaded_from_cache": False,
        "training_rows": int(len(train)),
        "fit_seconds": round(elapsed, 2),
    }


def _core_input_frame(frame: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Build the core model's seven inputs plus optional categoricals for D rows."""
    n_median = float(pd.to_numeric(profile["N_prior"], errors="coerce").median())
    p_median = float(pd.to_numeric(profile["P_prior"], errors="coerce").median())
    k_median = float(pd.to_numeric(profile["K_prior"], errors="coerce").median())
    clay = pd.to_numeric(frame["soil_clay_pct_0_30cm"], errors="coerce")
    sand = pd.to_numeric(frame["soil_sand_pct_0_30cm"], errors="coerce")
    soil_type = pd.Series(
        np.select(
            [clay >= 35.0, sand >= 45.0],
            ["Clay soil", "Sandy soil"],
            default="Loamy soil",
        ),
        index=frame.index,
        dtype=object,
    )
    soil_type = soil_type.where(~(clay.isna() & sand.isna()))
    annual = pd.to_numeric(frame["annual_rainfall_mm"], errors="coerce")
    seasonal = pd.to_numeric(frame["rainfall_mm"], errors="coerce")
    water_source = pd.Series(
        np.where(
            (annual >= 800.0) | (seasonal >= 600.0), "rainfed", "irrigated"
        ),
        index=frame.index,
        dtype=object,
    )
    water_source = water_source.where(~(annual.isna() & seasonal.isna()))
    return pd.DataFrame(
        {
            "N": n_median,
            "P": p_median,
            "K": k_median,
            "ph": pd.to_numeric(frame["soil_ph_h2o_0_30cm"], errors="coerce"),
            "temperature": pd.to_numeric(frame["temp_mean_c"], errors="coerce"),
            "humidity": pd.to_numeric(frame["humidity_pct"], errors="coerce"),
            "rainfall": seasonal,
            "soil_type": soil_type,
            "season": frame["season"].map(
                lambda value: _season_for_core(str(value))
                if pd.notna(value)
                else np.nan
            ),
            "water_source": water_source,
        },
        columns=list(NUMERIC_FEATURES) + list(OPTIONAL_FEATURES),
    )


def _candidate_matrix(
    probabilities: np.ndarray,
    model_classes: Sequence[str],
    candidates: Sequence[str],
    *,
    neutral: float,
) -> np.ndarray:
    matrix = np.full((probabilities.shape[0], len(candidates)), float(neutral))
    index = {str(crop): position for position, crop in enumerate(candidates)}
    for source_position, crop in enumerate(model_classes):
        target = index.get(str(crop))
        if target is not None:
            matrix[:, target] = probabilities[:, source_position]
    return matrix


def _core_probability_matrix(
    frame: pd.DataFrame,
    core_bundle: Mapping[str, Any],
    candidates: Sequence[str],
    profile: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    core_frame = _core_input_frame(frame, profile)
    estimator = core_bundle["estimator"]
    probabilities = np.asarray(estimator.predict_proba(core_frame), dtype=float)
    classes = [str(label) for label in getattr(estimator, "classes_", [])]
    if probabilities.shape[1] != len(classes):
        raise ValueError("Core probability columns do not match classes_")
    matrix = _candidate_matrix(
        probabilities, classes, candidates, neutral=1.0 / max(1, len(classes))
    )
    return matrix, core_frame


def _context_probability_matrix(
    frame: pd.DataFrame,
    context_bundle: Mapping[str, Any],
    candidates: Sequence[str],
) -> np.ndarray:
    estimator = context_bundle["estimator"]
    probabilities = np.asarray(
        estimator.predict_proba(frame[CONTEXT_FEATURES]), dtype=float
    )
    model_classes = [
        str(label) for label in getattr(estimator, "classes_", [])
    ]
    full_labels = [str(label) for label in context_bundle.get("classes", [])]
    aligned = align_probabilities(probabilities, model_classes, full_labels)
    non_other = [label for label in full_labels if label != "Other"]
    neutral = 1.0 / max(1, len(non_other))
    return _candidate_matrix(aligned, full_labels, candidates, neutral=neutral)


def _econ_matrix(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    econ_table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidates = [str(crop) for crop in candidates]
    crop_index = {crop: index for index, crop in enumerate(candidates)}
    state_map: dict[tuple[str, str, str], tuple[float, float]] = {}
    india_map: dict[tuple[str, str], tuple[float, float]] = {}
    year_state: dict[tuple[str, str], tuple[float, float]] = {}
    year_india: dict[str, tuple[float, float]] = {}
    for row in econ_table.itertuples(index=False):
        crop_key = str(row.crop).strip().casefold()
        state_key = _text_key(row.state)
        normalised = normalise_season(row.season)
        season_key = str(normalised or "").strip().casefold()
        payload = (float(row.profit_percentile), float(row.risk_percentile))
        if str(row.source) == "state_season":
            state_map[(state_key, season_key, crop_key)] = payload
            if normalised in {"Year-round", "Perennial"}:
                year_state.setdefault((state_key, crop_key), payload)
        elif str(row.source) == "all_india":
            india_map[(season_key, crop_key)] = payload
            if normalised in {"Year-round", "Perennial"}:
                year_india.setdefault(crop_key, payload)

    n_rows, n_crops = len(frame), len(candidates)
    profit = np.full((n_rows, n_crops), 50.0, dtype=float)
    risk = np.full((n_rows, n_crops), 50.0, dtype=float)
    has_data = np.zeros((n_rows, n_crops), dtype=bool)
    fallback = np.full((n_rows, n_crops), "no_data", dtype=object)
    for row_position, (state, season) in enumerate(
        zip(frame["state"].astype(str), frame["season"].astype(str), strict=True)
    ):
        state_key = _text_key(state)
        season_key = str(normalise_season(season) or "").strip().casefold()
        whole_year = season_key == "whole year"
        for crop in candidates:
            crop_key = crop.strip().casefold()
            payload = state_map.get((state_key, season_key, crop_key))
            if payload is not None:
                profit[row_position, crop_index[crop]] = payload[0]
                risk[row_position, crop_index[crop]] = payload[1]
                has_data[row_position, crop_index[crop]] = True
                fallback[row_position, crop_index[crop]] = "state_season"
                continue
            payload = india_map.get((season_key, crop_key))
            if payload is not None:
                profit[row_position, crop_index[crop]] = payload[0]
                risk[row_position, crop_index[crop]] = payload[1]
                has_data[row_position, crop_index[crop]] = True
                fallback[row_position, crop_index[crop]] = "all_india"
                continue
            if whole_year:
                payload = year_state.get((state_key, crop_key))
                if payload is not None:
                    profit[row_position, crop_index[crop]] = payload[0]
                    risk[row_position, crop_index[crop]] = payload[1]
                    has_data[row_position, crop_index[crop]] = True
                    fallback[row_position, crop_index[crop]] = "state_season"
                    continue
                payload = year_india.get(crop_key)
                if payload is not None:
                    profit[row_position, crop_index[crop]] = payload[0]
                    risk[row_position, crop_index[crop]] = payload[1]
                    has_data[row_position, crop_index[crop]] = True
                    fallback[row_position, crop_index[crop]] = "all_india"
    return profit, risk, has_data, fallback


def _season_allowed_matrix(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    season_map: Mapping[str, Sequence[str]],
) -> np.ndarray:
    season_values = sorted(
        {str(season) for season in frame["season"].dropna().unique()}
    )
    compatibility: dict[str, np.ndarray] = {}
    for season in season_values:
        compatibility[season] = np.asarray(
            [
                is_season_compatible(crop, season, season_map)
                for crop in candidates
            ],
            dtype=bool,
        )
    allowed = np.zeros((len(frame), len(candidates)), dtype=bool)
    for row_position, season in enumerate(frame["season"].astype(str)):
        allowed[row_position, :] = compatibility.get(
            season, np.ones(len(candidates), dtype=bool)
        )
    return allowed


def _score_matrix(
    core_matrix: np.ndarray,
    context_matrix: np.ndarray,
    profit: np.ndarray,
    risk: np.ndarray,
    *,
    weights: Mapping[str, float],
    lambda_risk: float,
) -> np.ndarray:
    profit_norm = np.clip(profit, 0.0, 100.0) / 100.0
    risk_norm = np.clip(risk, 0.0, 100.0) / 100.0
    lam = max(0.0, float(lambda_risk))
    econ_matrix = (profit_norm - lam * risk_norm + lam) / (1.0 + lam)
    econ_matrix = np.clip(econ_matrix, 0.0, 1.0)
    return (
        float(weights.get("core", 0.0)) * core_matrix
        + float(weights.get("context", 0.0)) * context_matrix
        + float(weights.get("econ", 0.0)) * econ_matrix
    )


def _metrics_for_scores(
    scores: np.ndarray,
    labels: Sequence[str],
    candidates: Sequence[str],
    allowed: np.ndarray,
) -> dict[str, Any]:
    labels = np.asarray([str(label) for label in labels], dtype=object)
    index = {str(crop): position for position, crop in enumerate(candidates)}
    mask = np.asarray([label != "Other" for label in labels], dtype=bool)
    mask &= np.asarray([label in index for label in labels], dtype=bool)
    if not mask.any():
        return {
            "rows": 0,
            "other_excluded": int(len(labels)),
            "top1": None,
            "top3": None,
            "mrr": None,
            "coverage": None,
            "true_filtered": 0,
        }
    scores = np.asarray(scores, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    scored = np.where(allowed, scores, -np.inf)
    rows = np.flatnonzero(mask)
    true_positions = np.asarray([index[label] for label in labels[rows]], dtype=int)
    true_scores = scored[rows, true_positions]
    top1_positions = scored[rows].argmax(axis=1)
    top3_positions = np.argpartition(
        -scored[rows], kth=min(2, len(candidates) - 1), axis=1
    )[:, :3]
    hit1 = top1_positions == true_positions
    hit3 = np.any(top3_positions == true_positions[:, None], axis=1)
    ranks = 1 + np.sum(scored[rows] > true_scores[:, None], axis=1)
    ranks = np.where(np.isfinite(true_scores), ranks, 0)
    reciprocal = np.where(ranks > 0, 1.0 / np.maximum(1, ranks), 0.0)
    true_allowed = allowed[rows, true_positions]
    return {
        "rows": int(len(rows)),
        "other_excluded": int(len(labels) - len(rows)),
        "top1": round(float(np.mean(hit1)), 6),
        "top3": round(float(np.mean(hit3)), 6),
        "mrr": round(float(np.mean(reciprocal)), 6),
        "coverage": round(float(np.mean(true_allowed)), 6),
        "true_filtered": int((~true_allowed).sum()),
    }


def _weight_grid(
    *,
    w_core_min: float,
    step: float,
    lambda_values: Sequence[float],
    w_context_min: float = 0.10,
    w_econ_min: float = 0.10,
) -> list[dict[str, float]]:
    combos: list[dict[str, float]] = []
    w_core_values = np.arange(w_core_min, 0.80 + step / 2.0, step)
    w_context_values = np.arange(w_context_min, 0.60 + step / 2.0, step)
    for w_core in w_core_values:
        for w_context in w_context_values:
            w_econ = 1.0 - float(w_core) - float(w_context)
            if w_econ < -1e-9 or w_econ > 0.40 + 1e-9:
                continue
            w_econ = max(0.0, float(w_econ))
            if w_econ + 1e-9 < float(w_econ_min):
                continue
            for lam in lambda_values:
                combos.append(
                    {
                        "core": round(float(w_core), 4),
                        "context": round(float(w_context), 4),
                        "econ": round(w_econ, 4),
                        "lambda_risk": round(float(lam), 4),
                    }
                )
    unique: list[dict[str, float]] = []
    seen: set[tuple[float, float, float]] = set()
    for combo in combos:
        key = (
            combo["core"],
            combo["context"],
            combo["lambda_risk"],
        )
        if key not in seen:
            seen.add(key)
            unique.append(combo)
    return unique


def tune_weights(
    *,
    core_matrix: np.ndarray,
    context_matrix: np.ndarray,
    profit: np.ndarray,
    risk: np.ndarray,
    labels: Sequence[str],
    candidates: Sequence[str],
    allowed: np.ndarray,
    tuning_config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    w_core_min = float(tuning_config.get("w_core_min", 0.40))
    step = float(tuning_config.get("grid_step", 0.05))
    lambda_values = [
        float(value)
        for value in tuning_config.get(
            "lambda_values", DEFAULT_CONFIG["tuning"]["lambda_values"]
        )
    ]
    combos = _weight_grid(
        w_core_min=w_core_min,
        step=step,
        lambda_values=lambda_values,
        w_context_min=float(tuning_config.get("w_context_min", 0.10)),
        w_econ_min=float(tuning_config.get("w_econ_min", 0.10)),
    )
    results: list[dict[str, Any]] = []
    for combo in combos:
        weights = {
            "core": combo["core"],
            "context": combo["context"],
            "econ": combo["econ"],
        }
        scores = _score_matrix(
            core_matrix,
            context_matrix,
            profit,
            risk,
            weights=weights,
            lambda_risk=combo["lambda_risk"],
        )
        metrics = _metrics_for_scores(scores, labels, candidates, allowed)
        results.append({**combo, **metrics})
    results.sort(
        key=lambda row: (
            row.get("top3") or 0.0,
            row.get("top1") or 0.0,
            row.get("mrr") or 0.0,
            row.get("econ") or 0.0,
        ),
        reverse=True,
    )
    best = results[0]
    selected = {
        "weights": {
            "core": float(best["core"]),
            "context": float(best["context"]),
            "econ": float(best["econ"]),
        },
        "lambda_risk": float(best["lambda_risk"]),
        "validation": {
            key: best.get(key)
            for key in ("top1", "top3", "mrr", "coverage", "rows", "other_excluded", "true_filtered")
        },
    }
    top_candidates = [
        {
            "weights": {
                "core": float(row["core"]),
                "context": float(row["context"]),
                "econ": float(row["econ"]),
            },
            "lambda_risk": float(row["lambda_risk"]),
            "top1": row.get("top1"),
            "top3": row.get("top3"),
            "mrr": row.get("mrr"),
        }
        for row in results[:10]
    ]
    return selected, top_candidates, len(combos)


def _ablation(
    *,
    core_matrix: np.ndarray,
    context_matrix: np.ndarray,
    profit: np.ndarray,
    risk: np.ndarray,
    labels: Sequence[str],
    candidates: Sequence[str],
    allowed: np.ndarray,
    selected_weights: Mapping[str, float],
    lambda_risk: float,
) -> dict[str, Any]:
    wc = float(selected_weights["core"])
    wx = float(selected_weights["context"])
    we = float(selected_weights["econ"])
    normaliser = max(1e-9, wc + wx)
    configurations = {
        "core_only": ({"core": 1.0, "context": 0.0, "econ": 0.0}, lambda_risk),
        "context_only": ({"core": 0.0, "context": 1.0, "econ": 0.0}, lambda_risk),
        "core_plus_context": (
            {"core": wc / normaliser, "context": wx / normaliser, "econ": 0.0},
            lambda_risk,
        ),
        "core_plus_context_plus_econ": (
            {"core": wc, "context": wx, "econ": we},
            lambda_risk,
        ),
    }
    output: dict[str, Any] = {}
    for name, (weights, lam) in configurations.items():
        scores = _score_matrix(
            core_matrix,
            context_matrix,
            profit,
            risk,
            weights=weights,
            lambda_risk=lam,
        )
        output[name] = {
            "weights": weights,
            "lambda_risk": lam,
            **_metrics_for_scores(scores, labels, candidates, allowed),
        }
    return output


def _input_label(inputs: Mapping[str, Any]) -> str:
    keys = []
    for key in (
        "state",
        "district",
        "season",
        "N",
        "P",
        "K",
        "ph",
        "temperature",
        "humidity",
        "rainfall",
        "soil_type",
        "water_source",
    ):
        if key in inputs:
            keys.append(key)
    return "+".join(keys) if keys else "no explicit inputs"


def _partial_cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "Location + season only",
            "description": "No soil, climate or nutrient inputs supplied.",
            "inputs": {
                "state": "Punjab",
                "district": "Ludhiana",
                "season": "Rabi",
            },
        },
        {
            "name": "NPK + pH only",
            "description": "No location, season or climate supplied.",
            "inputs": {"N": 90.0, "P": 42.0, "K": 43.0, "ph": 6.5},
        },
        {
            "name": "Climate only",
            "description": "No nutrients, pH, location or season supplied.",
            "inputs": {
                "temperature": 28.0,
                "humidity": 80.0,
                "rainfall": 180.0,
            },
        },
        {
            "name": "Location + soil only",
            "description": "Soil type supplied; nutrients, pH and climate filled.",
            "inputs": {
                "state": "Maharashtra",
                "district": "Akola",
                "season": "Kharif",
                "soil_type": "Black Soil",
            },
        },
        {
            "name": "Full explicit input",
            "description": "All seven numeric fields plus soil, water and location.",
            "inputs": {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "ph": 6.5,
                "temperature": 26.0,
                "humidity": 80.0,
                "rainfall": 180.0,
                "soil_type": "Clay soil",
                "water_source": "rainfed",
                "season": "Kharif",
                "state": "WEST BENGAL",
                "district": "Nadia",
            },
        },
    ]


def _sanity_cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "Warm, humid, clay — rice belt",
            "expected": ["rice", "sugarcane"],
            "note": "High rainfall, warm temperature and clay soil in eastern India.",
            "inputs": {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "ph": 6.5,
                "temperature": 26.0,
                "humidity": 80.0,
                "rainfall": 180.0,
                "soil_type": "Clay soil",
                "water_source": "rainfed",
                "season": "Kharif",
                "state": "WEST BENGAL",
                "district": "Nadia",
            },
        },
        {
            "name": "Cool, dry Rabi — wheat/gram/mustard",
            "expected": ["wheat", "chickpea", "mustard"],
            "note": "Low Rabi rainfall and cool temperature in the Punjab wheat belt.",
            "inputs": {
                "N": 90.0,
                "P": 45.0,
                "K": 45.0,
                "ph": 7.2,
                "temperature": 16.0,
                "humidity": 55.0,
                "rainfall": 60.0,
                "soil_type": "Loamy soil",
                "water_source": "irrigated",
                "season": "Rabi",
                "state": "PUNJAB",
                "district": "Ludhiana",
            },
        },
        {
            "name": "Semi-arid Kharif — pearl millet",
            "expected": ["pearl millet", "sorghum", "guar"],
            "note": "Hot, dry Kharif conditions in western Rajasthan.",
            "inputs": {
                "N": 50.0,
                "P": 25.0,
                "K": 25.0,
                "ph": 7.5,
                "temperature": 32.0,
                "humidity": 45.0,
                "rainfall": 250.0,
                "soil_type": "Sandy soil",
                "water_source": "rainfed",
                "season": "Kharif",
                "state": "RAJASTHAN",
                "district": "Jodhpur",
            },
        },
        {
            "name": "Irrigated subtropical — sugarcane",
            "expected": ["sugarcane", "rice"],
            "note": "High nutrient demand and warm, humid conditions in western UP.",
            "inputs": {
                "N": 175.0,
                "P": 80.0,
                "K": 135.0,
                "ph": 7.0,
                "temperature": 25.0,
                "humidity": 75.0,
                "rainfall": 150.0,
                "soil_type": "Loamy soil",
                "water_source": "irrigated",
                "season": "Kharif",
                "state": "UTTAR PRADESH",
                "district": "Meerut",
            },
        },
        {
            "name": "Central India Rabi — chickpea",
            "expected": ["chickpea", "wheat"],
            "note": "Cool, moderate Rabi with low nitrogen demand in Madhya Pradesh.",
            "inputs": {
                "N": 50.0,
                "P": 30.0,
                "K": 30.0,
                "ph": 6.5,
                "temperature": 22.0,
                "humidity": 60.0,
                "rainfall": 80.0,
                "soil_type": "Loamy soil",
                "water_source": "rainfed",
                "season": "Rabi",
                "state": "MADHYA PRADESH",
                "district": "Vidisha",
            },
        },
        {
            "name": "Saurashtra Kharif — groundnut",
            "expected": ["groundnut", "cotton"],
            "note": "Sandy loam, warm Kharif in Gujarat.",
            "inputs": {
                "N": 65.0,
                "P": 50.0,
                "K": 50.0,
                "ph": 6.8,
                "temperature": 28.0,
                "humidity": 65.0,
                "rainfall": 100.0,
                "soil_type": "Sandy soil",
                "water_source": "rainfed",
                "season": "Kharif",
                "state": "GUJARAT",
                "district": "Junagadh",
            },
        },
        {
            "name": "Humid eastern India — jute/rice",
            "expected": ["jute", "rice"],
            "note": "Warm, humid Kharif with moderate nutrients in West Bengal.",
            "inputs": {
                "N": 80.0,
                "P": 40.0,
                "K": 40.0,
                "ph": 6.8,
                "temperature": 30.0,
                "humidity": 85.0,
                "rainfall": 180.0,
                "soil_type": "Loamy soil",
                "water_source": "rainfed",
                "season": "Kharif",
                "state": "WEST BENGAL",
                "district": "Nadia",
            },
        },
        {
            "name": "Perennial garden — banana",
            "expected": ["banana", "sugarcane"],
            "note": "Warm, humid year-round conditions in Tamil Nadu.",
            "inputs": {
                "N": 100.0,
                "P": 80.0,
                "K": 50.0,
                "ph": 6.0,
                "temperature": 27.0,
                "humidity": 80.0,
                "rainfall": 110.0,
                "soil_type": "Loamy soil",
                "water_source": "irrigated",
                "season": "Whole Year",
                "state": "TAMIL NADU",
                "district": "Theni",
            },
        },
        {
            "name": "Coastal humid — coconut",
            "expected": ["coconut", "rice"],
            "note": "High humidity and sandy soil in Kerala.",
            "inputs": {
                "N": 20.0,
                "P": 15.0,
                "K": 30.0,
                "ph": 6.0,
                "temperature": 27.0,
                "humidity": 95.0,
                "rainfall": 180.0,
                "soil_type": "Sandy soil",
                "water_source": "rainfed",
                "season": "Whole Year",
                "state": "KERALA",
                "district": "Kozhikode",
            },
        },
        {
            "name": "Black-soil cotton belt",
            "expected": ["cotton", "sorghum", "soybean"],
            "note": "Black soil and warm Kharif in Vidarbha, Maharashtra.",
            "inputs": {
                "N": 85.0,
                "P": 45.0,
                "K": 45.0,
                "ph": 7.5,
                "temperature": 25.0,
                "humidity": 75.0,
                "rainfall": 80.0,
                "soil_type": "Black Soil",
                "water_source": "rainfed",
                "season": "Kharif",
                "state": "MAHARASHTRA",
                "district": "Akola",
            },
        },
    ]


def _result_digest(result: Mapping[str, Any], top_n: int = 3) -> dict[str, Any]:
    return {
        "top3": [
            {
                "crop": row["crop"],
                "score": row["score"],
                "confidence": row["confidence"],
                "limited_data": row["limited_data"],
                "indicative_profit": row["indicative_profit"],
                "indicative_risk": row["indicative_risk"],
            }
            for row in result["recommendations"][:top_n]
        ],
        "top1": result["recommendations"][0]["crop"] if result["recommendations"] else None,
        "assumed_count": len(result["assumed_inputs"]),
        "assumed_inputs": result["assumed_inputs"],
        "resolved": result["resolved"],
    }


def _run_partial_and_sanity(
    *,
    include_shap_detail: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    partial: list[dict[str, Any]] = []
    detailed: dict[str, Any] | None = None
    for index, case in enumerate(_partial_cases()):
        result = recommend(
            case["inputs"],
            top_k=3,
            include_shap=bool(include_shap_detail and index == 0),
        )
        if index == 0:
            detailed = result
        partial.append(
            {
                "name": case["name"],
                "description": case["description"],
                "inputs": case["inputs"],
                "digest": _result_digest(result),
            }
        )

    sanity: list[dict[str, Any]] = []
    for case in _sanity_cases():
        result = recommend(case["inputs"], top_k=3, include_shap=False)
        digest = _result_digest(result)
        top3 = [row["crop"] for row in digest["top3"]]
        hints = set(case["expected"])
        sanity.append(
            {
                "name": case["name"],
                "note": case["note"],
                "inputs": case["inputs"],
                "expected": list(case["expected"]),
                "digest": digest,
                "pass_top3": bool(hints & set(top3)),
                "pass_top1": bool(hints & {digest["top1"]}),
            }
        )
    return partial, sanity, detailed


def _format_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _detailed_markdown(detailed: Mapping[str, Any] | None) -> str:
    if not detailed:
        return "_No detailed explanation was produced._\n"
    if not detailed.get("recommendations"):
        return "_No recommendation was produced for the detailed example._\n"
    top = detailed["recommendations"][0]
    lines = [
        f"### Detailed example: {top['crop']}",
        "",
        f"Resolved location: `{detailed['resolved']['state']}` / "
        f"`{detailed['resolved']['district']}` / `{detailed['resolved']['season']}` "
        f"(profile level `{detailed['resolved']['profile_level']}`).",
        "",
        f"Top-3: {', '.join(row['crop'] for row in detailed['recommendations'])}.",
        "",
        "**Assumed inputs**",
        "",
    ]
    if detailed["assumed_inputs"]:
        lines.append(
            _format_table(
                ["field", "value", "source"],
                [
                    [
                        item["field"],
                        item["value"],
                        item["source"],
                    ]
                    for item in detailed["assumed_inputs"]
                ],
            )
        )
    else:
        lines.append("_No fields were assumed; all inputs were supplied._")
    lines += ["", "**Rule-based parameter fit (top crop)**", ""]
    lines.append(
        _format_table(
            ["field", "value", "P10-P90", "status", "message"],
            [
                [
                    reason["label"],
                    reason["value"],
                    reason["range_text"] or "n/a",
                    reason["status"],
                    reason["message"],
                ]
                for reason in top["reasons"]["parameter_fit"]
            ],
        )
    )
    lines += ["", "**Core-model SHAP top-3**", ""]
    shap_rows = top["reasons"]["shap_core"]
    if shap_rows and "feature" in shap_rows[0]:
        lines.append(
            _format_table(
                ["feature", "impact", "direction"],
                [
                    [row["feature"], row["impact"], row["direction"]]
                    for row in shap_rows
                ],
            )
        )
    else:
        lines.append(
            shap_rows[0].get("message", "SHAP explanation unavailable.")
            if shap_rows
            else "SHAP explanation unavailable."
        )
    lines += ["", "**Fertilizer and amendment guidance**", ""]
    lines.extend(f"- {item}" for item in top["fertilizer_advice"])
    return "\n".join(lines) + "\n"


def _build_report(
    *,
    selected: Mapping[str, Any],
    top_candidates: Sequence[Mapping[str, Any]],
    grid_size: int,
    ablation: Mapping[str, Any],
    partial: Sequence[Mapping[str, Any]],
    sanity: Sequence[Mapping[str, Any]],
    detailed: Mapping[str, Any] | None,
    protocol: Mapping[str, Any],
    context_info: Mapping[str, Any],
    test_info: Mapping[str, Any],
) -> str:
    weights = selected["weights"]
    validation = selected["validation"]
    lines = [
        "# AgroVision Phase 6 — Fusion, Explanations and Fertilizer Advice",
        "",
        f"Generated: {_utc_now()}",
        "",
        "## Protocol and honesty note",
        "",
        (
            "Tuning used D's **temporal validation slice 2009–2010**. The context "
            "prior for that slice was trained only through 2008. The final "
            "ablation uses D's **temporal test slice 2011–2015** with a context "
            "prior trained only through 2010. No random row split was used. "
            "The Phase 4 core model is fixed and was trained on B/K, not D; the "
            "Stage 3 economics table is fixed and built from C. Grid constraints "
            "were `w_core >= 0.40`, `w_context >= 0.10` and `w_econ >= 0.10`."
        ),
        "",
        (
            f"Temporal validation rows: {validation.get('rows')} non-Other rows "
            f"({validation.get('other_excluded')} Other rows excluded). "
            f"Context validation fit: {context_info.get('training_rows')} rows "
            f"through 2008. Test context fit: {test_info.get('training_rows')} rows "
            f"through 2010. Grid size: {grid_size} weight/lambda combinations."
        ),
        "",
        "## Selected fusion weights",
        "",
        _format_table(
            ["w_core", "w_context", "w_econ", "lambda_risk", "validation top-1", "validation top-3", "validation MRR"],
            [
                [
                    f"{weights['core']:.3f}",
                    f"{weights['context']:.3f}",
                    f"{weights['econ']:.3f}",
                    f"{selected['lambda_risk']:.3f}",
                    f"{validation.get('top1'):.4f}" if validation.get("top1") is not None else "n/a",
                    f"{validation.get('top3'):.4f}" if validation.get("top3") is not None else "n/a",
                    f"{validation.get('mrr'):.4f}" if validation.get("mrr") is not None else "n/a",
                ]
            ],
        ),
        "",
        (
            "The objective was top-3 hit rate with `w_core >= 0.4`. The grid also "
            "required every stage to contribute at least 0.10, so the recommender "
            "is a genuine three-stage fusion rather than a context-only ranker. "
            "Ties were broken by top-1, MRR, then a larger economics weight. The "
            "selected weights are stored in `configs/fusion.yaml`."
        ),
        "",
        "### Top validation candidates",
        "",
        _format_table(
            ["rank", "w_core", "w_context", "w_econ", "lambda", "top-1", "top-3", "MRR"],
            [
                [
                    index,
                    f"{row['weights']['core']:.3f}",
                    f"{row['weights']['context']:.3f}",
                    f"{row['weights']['econ']:.3f}",
                    f"{row['lambda_risk']:.3f}",
                    f"{row.get('top1'):.4f}" if row.get("top1") is not None else "n/a",
                    f"{row.get('top3'):.4f}" if row.get("top3") is not None else "n/a",
                    f"{row.get('mrr'):.4f}" if row.get("mrr") is not None else "n/a",
                ]
                for index, row in enumerate(top_candidates[:10], start=1)
            ],
        ),
        "",
        "## Ablation on D temporal test (2011–2015)",
        "",
        _format_table(
            ["configuration", "w_core", "w_context", "w_econ", "top-1", "top-3", "MRR", "true crop filtered", "rows"],
            [
                [
                    name,
                    f"{row['weights']['core']:.3f}",
                    f"{row['weights']['context']:.3f}",
                    f"{row['weights']['econ']:.3f}",
                    f"{row['top1']:.4f}" if row.get("top1") is not None else "n/a",
                    f"{row['top3']:.4f}" if row.get("top3") is not None else "n/a",
                    f"{row['mrr']:.4f}" if row.get("mrr") is not None else "n/a",
                    row.get("true_filtered"),
                    row.get("rows"),
                ]
                for name, row in ablation.items()
            ],
        ),
        "",
        (
            "`true crop filtered` counts rows where the season-compatibility filter "
            "removed the recorded crop. Those rows count as misses in the hit "
            "rates, which is the conservative choice. `core_only` is the fixed "
            "Phase 4 model on the candidate union; D-only crops have no core "
            "class and receive the neutral value. `context_only` is the temporal "
            "Phase 5 prior. `core_plus_context` renormalises the selected core/"
            "context weights with economics set to zero."
        ),
        "",
        "## Behaviour with partial inputs",
        "",
        _format_table(
            ["scenario", "supplied fields", "assumed fields", "resolved season", "top-3 (score, confidence)"],
            [
                [
                    row["name"],
                    _input_label(row["inputs"]),
                    row["digest"]["assumed_count"],
                    row["digest"]["resolved"].get("season"),
                    "; ".join(
                        f"{item['crop']} ({item['score']:.3f}, {item['confidence']})"
                        for item in row["digest"]["top3"]
                    ),
                ]
                for row in partial
            ],
        ),
        "",
        (
            "The full assumed-input list for the location+season-only case is "
            "shown in the detailed example below. Every filled value is listed "
            "with its source; N/P/K are pooled priors, not a district soil test."
        ),
        "",
        "## Ten hand-written sanity cases",
        "",
        _format_table(
            ["case", "expected", "top-1", "top-3 (score, confidence)", "top-3 pass"],
            [
                [
                    row["name"],
                    ", ".join(row["expected"]),
                    row["digest"]["top1"],
                    "; ".join(
                        f"{item['crop']} ({item['score']:.3f}, {item['confidence']})"
                        for item in row["digest"]["top3"]
                    ),
                    "yes" if row["pass_top3"] else "no",
                ]
                for row in sanity
            ],
        ),
        "",
        (
            f"Top-3 pass rate: {sum(1 for row in sanity if row['pass_top3'])}/{len(sanity)}; "
            f"top-1 pass rate: {sum(1 for row in sanity if row['pass_top1'])}/{len(sanity)}. "
            "These are hand-written qualitative checks, not a benchmark."
        ),
        "",
    ]
    for row in sanity:
        lines += [
            f"### {row['name']}",
            "",
            f"_{row['note']}_",
            "",
            f"Expected: {', '.join(row['expected'])}. "
            f"Top-3: {', '.join(item['crop'] for item in row['digest']['top3'])}.",
            "",
            "Assumed fields: "
            + (
                ", ".join(item["field"] for item in row["digest"]["assumed_inputs"])
                if row["digest"]["assumed_inputs"]
                else "none"
            )
            + ".",
            "",
        ]
    lines.append(_detailed_markdown(detailed))
    lines += [
        "",
        "## Output and safety policy",
        "",
        "- Economics is relative only: percentiles and `High`/`Medium`/`Low` bands, never rupees.",
        "- Fertilizer advice is general and rule-based; no product doses are generated.",
        "- Every fertilizer response ends with: \"Confirm with a local soil testing lab / agriculture officer\".",
        "- SHAP explanations are for the core tree model only; crops absent from that model are marked `limited_data`.",
        "",
        "## Limitations",
        "",
        "- The protocol fixes `w_core >= 0.4` so the Phase 4 stage is always represented. Because the core model was trained on B/K, whose rainfall scale and crop mix differ from D's district panel, the validation optimizer places most weight on the temporal context prior; `core_only` is reported as an ablation, not as the final engine.",
        "- D's rainfall is a seasonal total; the core model's training rainfall is a crop-season amount. The fusion layer does not hide this mismatch; it is visible in the ablation.",
        "- The Stage 3 table covers only Kharif/Rabi/Year-round/Perennial seasons and 16 C states. Other state/season combinations fall back to all-India or a neutral `no_data` percentile. Whole-Year fusion requests are explicitly matched to the crop's Year-round or Perennial row when one exists.",
        "- The sanity cases are illustrative and were written after the model was trained; they do not substitute for field validation.",
        "- No absolute currency value is stored or returned by the fusion layer.",
        "",
        "## Artifacts",
        "",
        "- `configs/fusion.yaml` — selected weights, lambda, tuning protocol and test ablation.",
        "- `reports/system_eval.md` — this report.",
        "- `reports/fusion_metrics.json` — machine-readable metrics, sanity and partial-input results.",
        "- `src/fusion/recommend.py` — recommendation, explanation and fertilizer API.",
        "- `scripts/evaluate_fusion.py` — tuning/evaluation entrypoint.",
        "",
    ]
    return "\n".join(lines)


def _write_config(
    *,
    selected: Mapping[str, Any],
    top_candidates: Sequence[Mapping[str, Any]],
    grid_size: int,
    ablation: Mapping[str, Any],
    validation: Mapping[str, Any],
    test: Mapping[str, Any],
) -> None:
    fusion = {
        "weights": selected["weights"],
        "lambda_risk": selected["lambda_risk"],
        "top_k": 5,
        "season_filter": True,
        "confidence": dict(DEFAULT_CONFIG["fusion"]["confidence"]),
        "disclaimer": DEFAULT_CONFIG["fusion"]["disclaimer"],
    }
    tuning = {
        "protocol": "temporal_validation_2009_2010_context_trained_through_2008",
        "validation_years": [2009, 2010],
        "validation_context_train_end": 2008,
        "test_years": [2011, 2015],
        "test_context_train_end": 2010,
        "w_core_min": 0.40,
        "w_context_min": 0.10,
        "w_econ_min": 0.10,
        "grid_step": 0.05,
        "lambda_values": [0.0, 0.25, 0.5, 0.75, 1.0],
        "objective": "top3_hit_rate",
        "grid_size": grid_size,
        "selected_validation": dict(validation),
        "top_candidates": list(top_candidates),
        "test_ablation": {name: dict(row) for name, row in ablation.items()},
        "notes": [
            "No random row split was used.",
            "Validation context prior trained through 2008; test context prior trained through 2010.",
            "The test slice never participated in weight tuning.",
            "Economics is relative only; absolute currency values are forbidden.",
        ],
    }
    payload = {
        "fusion": fusion,
        "tuning": tuning,
        "paths": {
            "profile": "data/processed/district_profile.parquet",
            "econ_table": "models/econ_table.parquet",
            "report": "reports/system_eval.md",
            "metrics": "reports/fusion_metrics.json",
            "model_card": "models/model_card.json",
        },
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        yaml.safe_dump(_py(payload), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _update_model_card(
    *,
    selected: Mapping[str, Any],
    ablation: Mapping[str, Any],
    sanity: Sequence[Mapping[str, Any]],
    partial: Sequence[Mapping[str, Any]],
) -> None:
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    card["fusion_engine"] = {
        "model_family": "agrovision_fusion_v1",
        "generated_at_utc": _utc_now(),
        "weights": selected["weights"],
        "lambda_risk": selected["lambda_risk"],
        "selection": {
            "protocol": "temporal_validation_2009_2010_context_trained_through_2008",
            "objective": "top3_hit_rate",
            "w_core_min": 0.4,
            "w_context_min": 0.1,
            "w_econ_min": 0.1,
            "test_slice_used_for_selection": False,
            "random_row_split_used": False,
        },
        "test_ablation_2011_2015": {
            name: {
                "top1": row.get("top1"),
                "top3": row.get("top3"),
                "mrr": row.get("mrr"),
                "true_filtered": row.get("true_filtered"),
                "rows": row.get("rows"),
            }
            for name, row in ablation.items()
        },
        "sanity_cases": {
            "count": len(sanity),
            "top3_pass": int(sum(1 for row in sanity if row["pass_top3"])),
            "top1_pass": int(sum(1 for row in sanity if row["pass_top1"])),
        },
        "partial_input_cases": len(partial),
        "artifacts": {
            "config": "configs/fusion.yaml",
            "report": "reports/system_eval.md",
            "metrics": "reports/fusion_metrics.json",
            "recommend_module": "src/fusion/recommend.py",
        },
        "output_policy": {
            "absolute_currency_values": "forbidden",
            "economics": "relative percentiles and High/Medium/Low only",
            "fertilizer": "general rule-based guidance, no product doses, local lab confirmation required",
        },
        "honesty_note": (
            "Fusion weights were tuned on D's 2009-2010 temporal validation "
            "slice using a context prior trained through 2008. The 2011-2015 "
            "test slice and its context prior (trained through 2010) were not "
            "used for selection. The core model is from B/K and the economics "
            "table is relative-only. No absolute rupee value is returned."
        ),
    }
    MODEL_CARD_PATH.write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _write_metrics(
    *,
    selected: Mapping[str, Any],
    ablation: Mapping[str, Any],
    partial: Sequence[Mapping[str, Any]],
    sanity: Sequence[Mapping[str, Any]],
    grid_size: int,
    context_info: Mapping[str, Any],
    test_info: Mapping[str, Any],
) -> None:
    payload = {
        "generated_at_utc": _utc_now(),
        "protocol": {
            "validation_years": [2009, 2010],
            "validation_context_train_end": 2008,
            "test_years": [2011, 2015],
            "test_context_train_end": 2010,
            "random_row_split_used": False,
            "objective": "top3_hit_rate",
            "w_core_min": 0.4,
            "w_context_min": 0.1,
            "w_econ_min": 0.1,
            "grid_size": grid_size,
        },
        "selected": _py(selected),
        "ablation_2011_2015": _py(ablation),
        "context_models": {
            "validation": _py(context_info),
            "test": _py(test_info),
        },
        "partial_inputs": _py(partial),
        "sanity_cases": _py(sanity),
        "sanity_summary": {
            "count": len(sanity),
            "top3_pass": int(sum(1 for row in sanity if row["pass_top3"])),
            "top1_pass": int(sum(1 for row in sanity if row["pass_top1"])),
        },
        "output_policy": {
            "absolute_currency_values": "forbidden",
            "economics": "relative percentiles and High/Medium/Low only",
            "fertilizer": "no product doses; confirm with local soil testing lab / agriculture officer",
        },
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(_py(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_evaluation(*, use_cache: bool = True) -> dict[str, Any]:
    """Tune fusion weights, evaluate on the temporal test slice and write reports."""
    phase5_config = _load_phase5_config()
    base_config = load_fusion_config()
    tuning_config = dict(base_config.get("tuning", {}))
    frame, label_policy = load_context_training_frame(CONTEXT_PATH, RAW_D_PATH)
    profile = load_district_profile(PROFILE_PATH)
    econ_table = load_econ_table(ECON_PATH)
    final_context_bundle = load_context_bundle()
    core_bundle = load_core_bundle("single")
    candidates = candidate_crops(core_bundle, final_context_bundle, econ_table)

    validation_frame = frame[frame[YEAR_COLUMN].between(2009, 2010)].reset_index(drop=True)
    test_frame = frame[frame[YEAR_COLUMN] >= 2011].reset_index(drop=True)
    if validation_frame.empty or test_frame.empty:
        raise ValueError("Temporal validation/test slices are empty")

    validation_context, validation_context_info = train_or_load_temporal_context(
        frame,
        train_end=int(tuning_config.get("validation_context_train_end", 2008)),
        phase5_config=phase5_config,
        use_cache=use_cache,
    )
    test_context, test_context_info = train_or_load_temporal_context(
        frame,
        train_end=int(tuning_config.get("test_context_train_end", 2010)),
        phase5_config=phase5_config,
        use_cache=use_cache,
    )

    core_validation_matrix, _ = _core_probability_matrix(
        validation_frame, core_bundle, candidates, profile
    )
    core_test_matrix, _ = _core_probability_matrix(
        test_frame, core_bundle, candidates, profile
    )
    context_validation_matrix = _context_probability_matrix(
        validation_frame, validation_context, candidates
    )
    context_test_matrix = _context_probability_matrix(
        test_frame, test_context, candidates
    )
    validation_profit, validation_risk, _, _ = _econ_matrix(
        validation_frame, candidates, econ_table
    )
    test_profit, test_risk, _, _ = _econ_matrix(
        test_frame, candidates, econ_table
    )

    validation_season_map = build_season_map(
        context_frame=frame,
        econ_table=econ_table,
        cutoff_year=int(tuning_config.get("validation_context_train_end", 2008)),
    )
    test_season_map = build_season_map(
        context_frame=frame,
        econ_table=econ_table,
        cutoff_year=int(tuning_config.get("test_context_train_end", 2010)),
    )
    validation_allowed = _season_allowed_matrix(
        validation_frame, candidates, validation_season_map
    )
    test_allowed = _season_allowed_matrix(
        test_frame, candidates, test_season_map
    )

    selected, top_candidates, grid_size = tune_weights(
        core_matrix=core_validation_matrix,
        context_matrix=context_validation_matrix,
        profit=validation_profit,
        risk=validation_risk,
        labels=validation_frame[TARGET].astype(str),
        candidates=candidates,
        allowed=validation_allowed,
        tuning_config=tuning_config,
    )
    ablation = _ablation(
        core_matrix=core_test_matrix,
        context_matrix=context_test_matrix,
        profit=test_profit,
        risk=test_risk,
        labels=test_frame[TARGET].astype(str),
        candidates=candidates,
        allowed=test_allowed,
        selected_weights=selected["weights"],
        lambda_risk=selected["lambda_risk"],
    )

    _write_config(
        selected=selected,
        top_candidates=top_candidates,
        grid_size=grid_size,
        ablation=ablation,
        validation=selected["validation"],
        test=ablation["core_plus_context_plus_econ"],
    )

    partial, sanity, detailed = _run_partial_and_sanity()
    report = _build_report(
        selected=selected,
        top_candidates=top_candidates,
        grid_size=grid_size,
        ablation=ablation,
        partial=partial,
        sanity=sanity,
        detailed=detailed,
        protocol={
            "validation_years": [2009, 2010],
            "test_years": [2011, 2015],
        },
        context_info=validation_context_info,
        test_info=test_context_info,
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    _write_metrics(
        selected=selected,
        ablation=ablation,
        partial=partial,
        sanity=sanity,
        grid_size=grid_size,
        context_info=validation_context_info,
        test_info=test_context_info,
    )
    _update_model_card(
        selected=selected,
        ablation=ablation,
        sanity=sanity,
        partial=partial,
    )

    summary = {
        "selected": selected,
        "ablation": ablation,
        "sanity_summary": {
            "count": len(sanity),
            "top3_pass": int(sum(1 for row in sanity if row["pass_top3"])),
            "top1_pass": int(sum(1 for row in sanity if row["pass_top1"])),
        },
        "partial_cases": len(partial),
        "grid_size": grid_size,
        "candidate_count": len(candidates),
        "label_policy": label_policy,
        "context_models": {
            "validation": validation_context_info,
            "test": test_context_info,
        },
    }
    return summary


def main() -> None:
    summary = run_evaluation()
    print("Fusion tuning/evaluation complete")
    print("Selected weights:", summary["selected"]["weights"])
    print("Selected lambda:", summary["selected"]["lambda_risk"])
    print("Validation:", summary["selected"]["validation"])
    for name, row in summary["ablation"].items():
        print(
            name,
            "top1", row.get("top1"),
            "top3", row.get("top3"),
            "mrr", row.get("mrr"),
            "rows", row.get("rows"),
            "filtered", row.get("true_filtered"),
        )
    print("Sanity:", summary["sanity_summary"])
    print("Candidates:", summary["candidate_count"])
    print("Reports: reports/system_eval.md, reports/fusion_metrics.json")
    print("Config: configs/fusion.yaml")


if __name__ == "__main__":  # pragma: no cover
    main()
