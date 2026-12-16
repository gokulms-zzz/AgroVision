"""Regression tests for the Phase 2 model layer.

These tests exercise the paths that ``app.py`` now uses: loading persisted
joblib artifacts, producing top-3 predictions through ``predict_crops``, and
the fresh-clone fallback that retrains when the artifacts are absent.  The
expected values come from the frozen Phase 1 snapshot.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.models.artifacts import (
    MODEL_CARD_FILENAME,
    artifacts_available,
    load_legacy_artifacts,
    load_or_train_legacy,
)
from src.models.predict import predict_crops
from src.models.schema import FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "Crop_recommendation.csv"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "reports" / "legacy_metrics.json"
SNAPSHOT_PATH = Path(__file__).with_name("baseline_snapshot.json")

ACCURACY_KEYS: dict[str, str] = {
    "Decision Tree": "dt_accuracy",
    "KNN": "knn_accuracy",
    "SVM": "svm_accuracy",
    "Random Forest": "rf_accuracy",
}


def _baseline() -> dict[str, Any]:
    """Load the frozen Phase 1 snapshot."""
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _assert_matches_baseline(bundle: dict) -> None:
    """Compare one bundle's metrics and five fixed top-3 results to the snapshot."""
    baseline = _baseline()
    assert int(bundle["best_k"]) == baseline["best_k"]
    assert int(bundle["training_rows"]) == baseline["training_rows"]
    assert int(bundle["testing_rows"]) == baseline["testing_rows"]

    for model_name, bundle_key in ACCURACY_KEYS.items():
        assert float(bundle[bundle_key]) == pytest.approx(
            baseline["test_accuracies"][model_name], abs=1e-6
        )

    for sample in baseline["samples"]:
        input_row = pd.DataFrame([sample["input"]], columns=FEATURES)
        prediction = predict_crops(bundle, input_row)
        actual = [
            (str(prediction["crop_names"][index]), float(prediction["probabilities"][index]))
            for index in prediction["top_indices"]
        ]
        expected = [
            (item["crop"], float(item["probability"])) for item in sample["top3"]
        ]
        assert [crop for crop, _ in actual] == [crop for crop, _ in expected]
        for (_, actual_probability), (_, expected_probability) in zip(
            actual, expected, strict=True
        ):
            assert actual_probability == pytest.approx(expected_probability, abs=1e-6)


def test_saved_artifacts_load_and_match_snapshot() -> None:
    """Saved artifacts must reproduce the baseline without retraining."""
    assert artifacts_available(MODELS_DIR, METRICS_PATH)

    bundle = load_legacy_artifacts(DATA_PATH, MODELS_DIR, METRICS_PATH)
    _assert_matches_baseline(bundle)


def test_metrics_report_supports_judges_tab() -> None:
    """The saved report must contain every table the judges' tab renders."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    model_card = json.loads(
        (MODELS_DIR / MODEL_CARD_FILENAME).read_text(encoding="utf-8")
    )

    assert len(metrics["accuracy_table"]) == 4
    assert len(metrics["knn_curve"]) == 20
    assert metrics["best_k"] == min(
        metrics["knn_curve"], key=lambda item: -float(item["cv_accuracy"])
    )["k"]
    assert len(metrics["feature_importance"]) == len(FEATURES)
    assert set(metrics["confusion_matrices"]) == set(ACCURACY_KEYS)

    labels = metrics["labels"]
    for payload in metrics["confusion_matrices"].values():
        assert payload["labels"] == labels
        assert len(payload["matrix"]) == len(labels)
        assert all(len(row) == len(labels) for row in payload["matrix"])

    assert model_card["model_family"] == "agrovision_legacy_v1"
    assert model_card["dataset"]["features"] == FEATURES
    assert model_card["dataset"]["crops"] == labels
    assert model_card["split"]["random_state"] == 42
    assert model_card["library_versions"]["scikit-learn"]
    for model_name, accuracy_pct in model_card["metrics"]["test_accuracy_pct"].items():
        assert accuracy_pct == pytest.approx(
            metrics["accuracies"][model_name] * 100.0, abs=1e-4
        )


def test_missing_artifacts_retrain_to_the_same_baseline() -> None:
    """A fresh clone without joblib files must fall back to identical training."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        assert not artifacts_available(
            temporary_path / "models", temporary_path / "legacy_metrics.json"
        )

        bundle = load_or_train_legacy(
            DATA_PATH,
            temporary_path / "models",
            temporary_path / "legacy_metrics.json",
        )
        _assert_matches_baseline(bundle)
