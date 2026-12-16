"""Persist and load the legacy v1 model bundle and judges' metrics.

The app loads five small joblib files plus a JSON metrics report.  If any
required artifact is missing (for example on a fresh clone), the caller can
fall back to ``train_legacy_models`` without changing behaviour.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.models.data import load_dataset
from src.models.schema import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE

MODEL_FILENAMES: dict[str, str] = {
    "decision_tree": "decision_tree.joblib",
    "knn": "knn.joblib",
    "svm": "svm.joblib",
    "random_forest": "random_forest.joblib",
    "scaler": "scaler.joblib",
}

LEGACY_METRICS_FILENAME = "legacy_metrics.json"
MODEL_CARD_FILENAME = "model_card.json"


def artifact_paths(models_dir: str | Path) -> dict[str, Path]:
    """Return the expected path for every persisted model object."""
    directory = Path(models_dir)
    return {
        key: directory / filename for key, filename in MODEL_FILENAMES.items()
    }


def artifacts_available(models_dir: str | Path, metrics_path: str | Path) -> bool:
    """True only when all five model files and the metrics report exist."""
    paths = artifact_paths(models_dir)
    return all(path.exists() for path in paths.values()) and Path(metrics_path).exists()


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp, second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _package_version(distribution_name: str) -> str:
    """Look up an installed package version without failing the export."""
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _accuracy_map(bundle: dict) -> dict[str, float]:
    """Raw held-out accuracies keyed by the UI model names."""
    return {
        "Decision Tree": float(bundle["dt_accuracy"]),
        "KNN": float(bundle["knn_accuracy"]),
        "SVM": float(bundle["svm_accuracy"]),
        "Random Forest": float(bundle["rf_accuracy"]),
    }


def build_metrics_payload(bundle: dict, generated_at: str | None = None) -> dict[str, Any]:
    """Build the complete judges' report, independent of Streamlit."""
    labels = [str(label) for label in bundle["random_forest"].classes_]
    confusion_matrices = {
        model_name: {
            "labels": [str(label) for label in table.index],
            "matrix": table.to_numpy().tolist(),
        }
        for model_name, table in bundle["confusion_tables"].items()
    }

    return {
        "generated_at_utc": generated_at or _utc_timestamp(),
        "features": list(FEATURES),
        "target": TARGET,
        "labels": labels,
        "dataset_rows": int(len(bundle["data"])),
        "training_rows": int(bundle["training_rows"]),
        "testing_rows": int(bundle["testing_rows"]),
        "best_k": int(bundle["best_k"]),
        "accuracy_table": bundle["model_scores"].to_dict(orient="records"),
        "accuracies": _accuracy_map(bundle),
        "knn_curve": [
            {
                "k": int(k),
                "cv_accuracy": float(score),
                "cv_accuracy_pct": round(float(score) * 100.0, 2),
            }
            for k, score in zip(bundle["k_values"], bundle["cv_scores"], strict=True)
        ],
        "feature_importance": bundle["importance_table"].to_dict(orient="records"),
        "feature_importance_index": [
            int(index) for index in bundle["importance_table"].index
        ],
        "confusion_matrices": confusion_matrices,
    }


def build_model_card(
    bundle: dict,
    data_path: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build a human-readable card describing the persisted v1 model set."""
    labels = [str(label) for label in bundle["random_forest"].classes_]
    return {
        "model_family": "agrovision_legacy_v1",
        "generated_at_utc": generated_at or _utc_timestamp(),
        "dataset": {
            "file": Path(data_path).name,
            "rows": int(len(bundle["data"])),
            "crops": labels,
            "features": list(FEATURES),
            "target": TARGET,
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "training_rows": int(bundle["training_rows"]),
            "testing_rows": int(bundle["testing_rows"]),
        },
        "metrics": {
            "test_accuracy_pct": {
                model_name: round(accuracy * 100.0, 4)
                for model_name, accuracy in _accuracy_map(bundle).items()
            },
            "best_k": int(bundle["best_k"]),
        },
        "hyperparameters": {
            "Decision Tree": {"random_state": RANDOM_STATE},
            "KNN": {
                "n_neighbors": int(bundle["best_k"]),
                "tuning": "1-20, 5-fold CV on training split",
                "scaler": "StandardScaler",
            },
            "SVM": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "scaler": "StandardScaler"},
            "Random Forest": {"n_estimators": 100, "random_state": RANDOM_STATE},
        },
        "library_versions": {
            "python": platform.python_version(),
            "streamlit": _package_version("streamlit"),
            "pandas": _package_version("pandas"),
            "numpy": _package_version("numpy"),
            "scikit-learn": _package_version("scikit-learn"),
            "joblib": _package_version("joblib"),
            "altair": _package_version("altair"),
        },
        "artifact_files": dict(MODEL_FILENAMES),
    }


def save_legacy_artifacts(
    bundle: dict,
    data_path: str | Path,
    models_dir: str | Path,
    metrics_path: str | Path,
    model_card_path: str | Path,
) -> dict[str, Any]:
    """Write five joblib artifacts, the judges' JSON, and the model card."""
    models_path = Path(models_dir)
    metrics_file = Path(metrics_path)
    card_file = Path(model_card_path)
    models_path.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    card_file.parent.mkdir(parents=True, exist_ok=True)

    for key, path in artifact_paths(models_path).items():
        joblib.dump(bundle[key], path)

    generated_at = _utc_timestamp()
    metrics_payload = build_metrics_payload(bundle, generated_at=generated_at)
    metrics_file.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    model_card = build_model_card(bundle, data_path, generated_at=generated_at)
    card_file.write_text(
        json.dumps(model_card, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return model_card


def load_legacy_artifacts(
    data_path: str | Path,
    models_dir: str | Path,
    metrics_path: str | Path,
) -> dict:
    """Reconstruct the legacy bundle from joblib files and the metrics JSON."""
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    data = load_dataset(data_path)

    models = {
        key: joblib.load(path)
        for key, path in artifact_paths(models_dir).items()
    }

    labels = [str(label) for label in metrics["labels"]]
    confusion_tables = {
        str(model_name): pd.DataFrame(
            payload["matrix"],
            index=payload["labels"],
            columns=payload["labels"],
        )
        for model_name, payload in metrics["confusion_matrices"].items()
    }
    importance_table = pd.DataFrame(
        metrics["feature_importance"],
        index=pd.Index(metrics["feature_importance_index"]),
    )
    model_scores = pd.DataFrame(metrics["accuracy_table"])

    ranges = {
        name: {
            "min": float(data[name].min()),
            "max": float(data[name].max()),
            "median": float(data[name].median()),
        }
        for name in FEATURES
    }

    accuracies = metrics["accuracies"]
    return {
        "data": data,
        "decision_tree": models["decision_tree"],
        "knn": models["knn"],
        "svm": models["svm"],
        "random_forest": models["random_forest"],
        "scaler": models["scaler"],
        "model_scores": model_scores,
        "best_k": int(metrics["best_k"]),
        "k_values": [int(item["k"]) for item in metrics["knn_curve"]],
        "cv_scores": [float(item["cv_accuracy"]) for item in metrics["knn_curve"]],
        "rf_accuracy": float(accuracies["Random Forest"]),
        "dt_accuracy": float(accuracies["Decision Tree"]),
        "knn_accuracy": float(accuracies["KNN"]),
        "svm_accuracy": float(accuracies["SVM"]),
        "importance_table": importance_table,
        "ranges": ranges,
        "confusion_tables": confusion_tables,
        "training_rows": int(metrics["training_rows"]),
        "testing_rows": int(metrics["testing_rows"]),
    }


def load_or_train_legacy(
    data_path: str | Path,
    models_dir: str | Path,
    metrics_path: str | Path,
) -> dict:
    """Load saved artifacts, or train the v1 models when they are missing."""
    if artifacts_available(models_dir, metrics_path):
        try:
            return load_legacy_artifacts(data_path, models_dir, metrics_path)
        except (FileNotFoundError, OSError, ValueError, KeyError, ImportError, AttributeError):
            # A stale or partially written artifact set should not brick the
            # app; retraining reproduces the same bundle deterministically.
            pass

    # Imported lazily so the fast load path does not import training code
    # before it is needed.
    from src.models.train_legacy import train_legacy_models

    return train_legacy_models(data_path)
