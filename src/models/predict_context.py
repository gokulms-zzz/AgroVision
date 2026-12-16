"""Lazy inference API for the Phase 5 Stage 2 context prior."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.models.context_schema import (
    CONTEXT_FEATURES,
    CONTEXT_MODEL_FILENAME,
    INPUT_ALIASES,
    MODELS_DIR,
)


def artifact_path(models_dir: str | Path = MODELS_DIR) -> Path:
    return Path(models_dir) / CONTEXT_MODEL_FILENAME


@lru_cache(maxsize=2)
def _load_bundle(path_string: str) -> dict[str, Any]:
    import joblib

    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(
            f"Context-prior artifact not found: {path}. "
            "Run scripts/train_phase5.py first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "estimator" not in bundle:
        raise ValueError(f"Unexpected context model bundle format: {path}")
    if bundle.get("artifact_type") != "context_prior":
        raise ValueError(f"Not a context-prior artifact: {path}")
    return bundle


def load_context_bundle(
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, Any]:
    """Load the saved context bundle, cached by absolute path."""
    return _load_bundle(str(artifact_path(models_dir)))


def _normalise_input(input_dict: Mapping[str, Any]) -> dict[str, Any]:
    normalised: dict[str, Any] = {}
    for raw_key, value in input_dict.items():
        key = INPUT_ALIASES.get(str(raw_key), str(raw_key))
        if key in normalised and normalised[key] is not None:
            continue
        normalised[key] = value
    return normalised


def prepare_input_frame(
    input_dict: Mapping[str, Any],
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Build a one-row frame, leaving absent physical fields as NaN."""
    if not isinstance(input_dict, Mapping):
        raise TypeError("input_dict must be a mapping of field names to values")
    values = _normalise_input(input_dict)
    columns = list(feature_columns or CONTEXT_FEATURES)
    row: dict[str, Any] = {}
    for column in columns:
        value = values.get(column, np.nan)
        if column == "season":
            row[column] = value if value is not None else np.nan
        else:
            try:
                row[column] = float(value)
            except (TypeError, ValueError):
                row[column] = np.nan
    return pd.DataFrame([row], columns=columns)


def predict_proba(
    input_dict: Mapping[str, Any],
    *,
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, float]:
    """Return a crop -> probability mapping for one context input row."""
    bundle = load_context_bundle(models_dir)
    frame = prepare_input_frame(input_dict, list(bundle["feature_columns"]))
    estimator = bundle["estimator"]
    probabilities = np.asarray(estimator.predict_proba(frame)[0], dtype=float)
    # Trust the fitted estimator's own class order, which is what produced the
    # probability columns, and verify it still matches the saved label space.
    classes = [str(label) for label in getattr(estimator, "classes_", bundle["classes"])]
    if probabilities.shape[0] != len(classes):
        raise ValueError("Saved model probability columns do not match classes")
    if set(classes) != {str(label) for label in bundle["classes"]}:
        raise ValueError("Saved estimator classes do not match the recorded label space")
    return {
        crop: float(probability)
        for crop, probability in zip(classes, probabilities, strict=True)
    }


def predict_top_k(
    input_dict: Mapping[str, Any],
    k: int = 3,
    *,
    models_dir: str | Path = MODELS_DIR,
) -> list[dict[str, Any]]:
    """Return the top ``k`` crops with descending probabilities.

    Coordinates and season are sufficient for a call; any missing physical
    context field is median-imputed by the saved pipeline.  This is deliberate:
    a caller may have district climate/soil normals but not every depth-specific
    soil measurement.
    """
    bundle = load_context_bundle(models_dir)
    classes = [str(label) for label in bundle["classes"]]
    k = int(k)
    if k < 1 or k > len(classes):
        raise ValueError(f"k must be between 1 and {len(classes)}")

    mapping = predict_proba(input_dict, models_dir=models_dir)
    ranked = sorted(mapping.items(), key=lambda item: item[1], reverse=True)[:k]
    return [
        {
            "rank": rank,
            "crop": crop,
            "probability": float(probability),
            "model": {
                "kind": "context_prior",
                "name": bundle.get(
                    "display_name", bundle.get("model_key", "context")
                ),
            },
        }
        for rank, (crop, probability) in enumerate(ranked, start=1)
    ]


def clear_cache() -> None:
    """Drop the cached bundle (used by tests after artifact changes)."""
    _load_bundle.cache_clear()
