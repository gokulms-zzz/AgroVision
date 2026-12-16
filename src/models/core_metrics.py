"""Metrics used by the Phase 4 core-suitability evaluation.

The metrics deliberately include probability quality (log loss and expected
calibration error) rather than only top-1 accuracy.  A 68-class synthetic
benchmark can look acceptable on top-3 while still being badly calibrated.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)


def top_k_accuracy(
    y_true: np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str],
    k: int = 3,
) -> float:
    """Fraction of rows whose true label is in the top-k probabilities."""
    y = np.asarray(y_true, dtype=object)
    classes_array = np.asarray(classes, dtype=object)
    proba = np.asarray(probabilities, dtype=float)
    if proba.shape[0] != len(y):
        raise ValueError("y_true and probabilities have different row counts")
    k = max(1, min(int(k), proba.shape[1]))
    top_indices = np.argsort(proba, axis=1)[:, -k:]
    top_labels = classes_array[top_indices]
    return float(np.mean([label in row for label, row in zip(y, top_labels)]))


def expected_calibration_error(
    y_true: np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str],
    n_bins: int = 15,
) -> float:
    """Top-label expected calibration error over equal-width confidence bins."""
    y = np.asarray(y_true, dtype=object)
    classes_array = np.asarray(classes, dtype=object)
    proba = np.asarray(probabilities, dtype=float)
    confidence = proba.max(axis=1)
    predictions = classes_array[proba.argmax(axis=1)]
    correct = (predictions == y).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidence, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        bin_confidence = float(confidence[mask].mean())
        bin_accuracy = float(correct[mask].mean())
        ece += float(mask.mean()) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def reliability_curve(
    y_true: np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str],
    n_bins: int = 15,
) -> dict[str, list[float]]:
    """Return bin centres, empirical accuracy, confidence and counts."""
    y = np.asarray(y_true, dtype=object)
    classes_array = np.asarray(classes, dtype=object)
    proba = np.asarray(probabilities, dtype=float)
    confidence = proba.max(axis=1)
    predictions = classes_array[proba.argmax(axis=1)]
    correct = (predictions == y).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidence, bins) - 1, 0, n_bins - 1)
    centers: list[float] = []
    accuracies: list[float] = []
    confidences: list[float] = []
    counts: list[int] = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        centers.append(float((bins[bin_id] + bins[bin_id + 1]) / 2.0))
        accuracies.append(float(correct[mask].mean()))
        confidences.append(float(confidence[mask].mean()))
        counts.append(int(mask.sum()))
    return {
        "bin_center": centers,
        "accuracy": accuracies,
        "confidence": confidences,
        "count": counts,
    }


def evaluate_probabilities(
    y_true: np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str],
    *,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute the headline metrics for one probability matrix."""
    y = np.asarray(y_true, dtype=object)
    classes_array = np.asarray(classes, dtype=object)
    proba = np.asarray(probabilities, dtype=float)
    predictions = classes_array[proba.argmax(axis=1)]
    return {
        "top1": float(accuracy_score(y, predictions)),
        "top3": top_k_accuracy(y, proba, classes_array, k=3),
        "macro_f1": float(
            f1_score(y, predictions, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(y, proba, labels=list(classes_array))),
        "ece": expected_calibration_error(
            y, proba, classes_array, n_bins=n_bins
        ),
    }


def confusion_frame(
    y_true: np.ndarray | list[str],
    predictions: np.ndarray | list[str],
    classes: np.ndarray | list[str],
) -> np.ndarray:
    """Return a confusion matrix aligned to ``classes``."""
    return confusion_matrix(y_true, predictions, labels=list(classes))


def per_crop_f1(
    y_true: np.ndarray | list[str],
    predictions: np.ndarray | list[str],
    classes: np.ndarray | list[str],
) -> list[dict[str, float | int | str]]:
    """Return per-class precision/recall/F1/support in class order."""
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=list(classes),
        zero_division=0,
    )
    rows: list[dict[str, float | int | str]] = []
    for index, label in enumerate(classes):
        rows.append(
            {
                "crop": str(label),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
        )
    return rows


def inference_ms_per_row(
    estimator: Any,
    X: Any,
    *,
    warmup_rows: int = 16,
    repeats: int = 1,
) -> float:
    """Measure end-to-end ``predict_proba`` latency per input row."""
    if len(X) == 0:
        return float("nan")
    warmup = X.iloc[: min(warmup_rows, len(X))] if hasattr(X, "iloc") else X[:warmup_rows]
    estimator.predict_proba(warmup)
    timings: list[float] = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        estimator.predict_proba(X)
        timings.append(time.perf_counter() - start)
    return float(np.mean(timings) * 1000.0 / len(X))


def compressed_size_mb(estimator: Any) -> float:
    """Size of the compressed joblib artifact, in decimal megabytes."""
    with tempfile.TemporaryDirectory(prefix="agrovision-size-") as directory:
        path = Path(directory) / "model.joblib"
        joblib.dump(estimator, path, compress=3)
        return float(path.stat().st_size / 1_000_000.0)
