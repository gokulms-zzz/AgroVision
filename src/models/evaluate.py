"""Evaluation, KNN tuning, and judge-facing metric tables for v1 models.

The calculations mirror the original app exactly: 5-fold CV on the training
split only, 2-decimal accuracy table, ascending feature importance, and one
confusion matrix per model using a shared label order.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.schema import FEATURES, KNN_CV_FOLDS, KNN_K_VALUES, MODEL_NAMES


def tune_knn(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    k_values: list[int] | None = None,
    cv_folds: int = KNN_CV_FOLDS,
) -> tuple[int, list[int], list[float]]:
    """Select K for KNN with 5-fold CV on the training data only.

    A fresh scaler is fitted inside every CV fold, so validation folds never
    influence the scaling used during tuning.  Returns ``(best_k, k_values,
    cv_scores)`` exactly as the original training loop did.
    """
    candidates = list(k_values or KNN_K_VALUES)
    cv_scores: list[float] = []
    for k in candidates:
        knn_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k)),
            ]
        )
        score = cross_val_score(
            knn_pipeline,
            x_train,
            y_train,
            cv=cv_folds,
            scoring="accuracy",
            n_jobs=-1,
        ).mean()
        cv_scores.append(float(score))

    best_k = candidates[int(np.argmax(cv_scores))]
    return best_k, candidates, cv_scores


def score_predictions(y_true, predictions) -> float:
    """Return held-out accuracy as a float in ``[0, 1]``."""
    return float(accuracy_score(y_true, predictions))


def build_confusion_table(y_true, predictions, labels: list[str]) -> pd.DataFrame:
    """Build a labelled confusion-matrix DataFrame with a shared label order."""
    return pd.DataFrame(
        confusion_matrix(y_true, predictions, labels=labels),
        index=labels,
        columns=labels,
    )


def build_importance_table(importances) -> pd.DataFrame:
    """Build the ascending Random Forest feature-importance table."""
    return pd.DataFrame(
        {
            "Input": FEATURES,
            "Importance": importances,
        }
    ).sort_values("Importance", ascending=True)


def build_model_scores(accuracies: Mapping[str, float]) -> pd.DataFrame:
    """Build the judges' accuracy table (percentage, rounded to 2 decimals)."""
    rows = [
        {"Model": model_name, "Test accuracy (%)": float(accuracies[model_name]) * 100.0}
        for model_name in MODEL_NAMES
    ]
    scores = pd.DataFrame(rows)
    scores["Test accuracy (%)"] = scores["Test accuracy (%)"].round(2)
    return scores
