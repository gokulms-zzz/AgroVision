"""Lazy inference API for the Phase 4 core-suitability models.

The two saved artifacts are deliberately not imported at module import time.
``predict_top_k`` loads only the requested compressed joblib bundle, then
returns ranked crop probabilities.  Missing numeric values are imputed by the
saved pipeline; this is important because rainfall is absent for B rows in the
training data and optional soil/season/water inputs may be unavailable in the
field.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.models.core_schema import (
    BEST_ENSEMBLE_FILENAME,
    BEST_SINGLE_FILENAME,
    INPUT_ALIASES,
    MODEL_CARD_FILENAME,
    MODELS_DIR,
)

MODEL_CARD_PATH = MODELS_DIR / MODEL_CARD_FILENAME


def _resolve_kind(kind: str) -> str:
    """Return ``single`` or ``ensemble`` for the requested artifact."""
    if kind in {"single", "ensemble"}:
        return kind
    if kind not in {"best", "auto"}:
        raise ValueError("model must be 'best', 'single' or 'ensemble'")

    try:
        card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        core_card = card["core_suitability"]
        selected = str(
            core_card.get("best_overall")
            or core_card["selection"]["best_overall"]
        )
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
        selected = "single"
    return "ensemble" if selected == "ensemble" else "single"


def artifact_path(kind: str = "best", models_dir: str | Path = MODELS_DIR) -> Path:
    """Resolve the compressed artifact path without loading it."""
    resolved = _resolve_kind(kind)
    filename = (
        BEST_ENSEMBLE_FILENAME if resolved == "ensemble" else BEST_SINGLE_FILENAME
    )
    return Path(models_dir) / filename


@lru_cache(maxsize=2)
def _load_bundle(path_string: str) -> dict[str, Any]:
    import joblib

    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(
            f"Core suitability artifact not found: {path}. "
            "Run scripts/train_core.py first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "estimator" not in bundle:
        raise ValueError(f"Unexpected core model bundle format: {path}")
    return bundle


def load_core_bundle(
    kind: str = "best", models_dir: str | Path = MODELS_DIR
) -> dict[str, Any]:
    """Load one saved core-suitability bundle (cached per path)."""
    return _load_bundle(str(artifact_path(kind, models_dir)))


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
    """Build a one-row model frame, filling absent optional fields with NaN."""
    if not isinstance(input_dict, Mapping):
        raise TypeError("input_dict must be a mapping of field names to values")
    values = _normalise_input(input_dict)
    from src.models.core_pipeline import input_feature_frame

    columns = list(feature_columns or input_feature_frame())
    row: dict[str, Any] = {}
    for column in columns:
        value = values.get(column, np.nan)
        if column in {
            "N",
            "P",
            "K",
            "ph",
            "temperature",
            "humidity",
            "rainfall",
        }:
            try:
                row[column] = float(value)
            except (TypeError, ValueError):
                row[column] = np.nan
        else:
            row[column] = value if value is not None else np.nan
    return pd.DataFrame([row], columns=columns)


def predict_proba(
    input_dict: Mapping[str, Any],
    *,
    model: str = "best",
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, float]:
    """Return a crop -> probability mapping for one input row."""
    bundle = load_core_bundle(model, models_dir)
    frame = prepare_input_frame(input_dict, list(bundle["feature_columns"]))
    probabilities = np.asarray(
        bundle["estimator"].predict_proba(frame)[0], dtype=float
    )
    classes = [str(label) for label in bundle["classes"]]
    if probabilities.shape[0] != len(classes):
        raise ValueError("Saved model probability columns do not match classes")
    return {
        crop: float(probability)
        for crop, probability in zip(classes, probabilities, strict=True)
    }


def predict_top_k(
    input_dict: Mapping[str, Any],
    k: int = 3,
    *,
    model: str = "best",
    models_dir: str | Path = MODELS_DIR,
) -> list[dict[str, Any]]:
    """Return the top ``k`` crops with descending probabilities.

    ``input_dict`` only needs the seven numeric inputs.  Optional soil type,
    season and water source may be supplied; if they are absent the saved
    imputer/encoder handles the missing values.  ``pH`` is accepted as an alias
    for the canonical ``ph`` field.
    """
    bundle = load_core_bundle(model, models_dir)
    classes = [str(label) for label in bundle["classes"]]
    k = int(k)
    if k < 1 or k > len(classes):
        raise ValueError(f"k must be between 1 and {len(classes)}")

    mapping = predict_proba(input_dict, model=model, models_dir=models_dir)
    ranked = sorted(mapping.items(), key=lambda item: item[1], reverse=True)[:k]
    return [
        {
            "rank": rank,
            "crop": crop,
            "probability": float(probability),
            "model": {
                "kind": bundle.get("kind", "single"),
                "name": bundle.get("display_name", bundle.get("model_key", "core")),
            },
        }
        for rank, (crop, probability) in enumerate(ranked, start=1)
    ]


def clear_cache() -> None:
    """Drop cached bundles (used by tests after artifact changes)."""
    _load_bundle.cache_clear()
