"""Train the four legacy v1 models exactly as the original Streamlit app did.

This module is used both by ``scripts/train.py`` (offline artifact creation) and
by the app's fallback path on a fresh clone.  It has no Streamlit dependency.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.models.data import load_dataset
from src.models.evaluate import (
    build_confusion_table,
    build_importance_table,
    build_model_scores,
    score_predictions,
    tune_knn,
)
from src.models.schema import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


def train_legacy_models(data_path: str | Path) -> dict:
    """Load the CSV, split it, train DT/KNN/SVM/RF, and collect metrics.

    Returns the same ``bundle`` shape consumed by ``app.py`` in Phase 1:
    cleaned data, fitted estimators, scaler, accuracy tables, KNN tuning curve,
    feature importances, ranges, confusion matrices, and split row counts.
    """
    data = load_dataset(data_path)
    X = data[FEATURES]
    y = data[TARGET].astype(str)

    # Same 80/20 split and random_state as the original notebook/app.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Decision Tree: unscaled inputs.
    decision_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    decision_tree.fit(X_train, y_train)
    dt_predictions = decision_tree.predict(X_test)

    # KNN: tune K on training data, then fit/evaluate on scaled features.
    best_k, k_values, cv_scores = tune_knn(X_train, y_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(X_train_scaled, y_train)
    knn_predictions = knn.predict(X_test_scaled)

    # SVM: RBF kernel on the same StandardScaler output.
    svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=RANDOM_STATE,
    )
    svm.fit(X_train_scaled, y_train)
    svm_predictions = svm.predict(X_test_scaled)

    # Random Forest: 100 trees on unscaled inputs.
    random_forest = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_forest.fit(X_train, y_train)
    rf_predictions = random_forest.predict(X_test)

    dt_accuracy = score_predictions(y_test, dt_predictions)
    knn_accuracy = score_predictions(y_test, knn_predictions)
    svm_accuracy = score_predictions(y_test, svm_predictions)
    rf_accuracy = score_predictions(y_test, rf_predictions)

    model_scores = build_model_scores(
        {
            "Decision Tree": dt_accuracy,
            "KNN": knn_accuracy,
            "SVM": svm_accuracy,
            "Random Forest": rf_accuracy,
        }
    )
    importance_table = build_importance_table(random_forest.feature_importances_)

    # Input boundaries and initial values derived from this CSV.
    ranges = {
        name: {
            "min": float(data[name].min()),
            "max": float(data[name].max()),
            "median": float(data[name].median()),
        }
        for name in FEATURES
    }

    # One shared label order for every model's confusion matrix.
    labels = list(random_forest.classes_)
    confusion_tables = {
        "Decision Tree": build_confusion_table(y_test, dt_predictions, labels),
        "KNN": build_confusion_table(y_test, knn_predictions, labels),
        "SVM": build_confusion_table(y_test, svm_predictions, labels),
        "Random Forest": build_confusion_table(y_test, rf_predictions, labels),
    }

    return {
        "data": data,
        "decision_tree": decision_tree,
        "knn": knn,
        "svm": svm,
        "random_forest": random_forest,
        "scaler": scaler,
        "model_scores": model_scores,
        "best_k": best_k,
        "k_values": k_values,
        "cv_scores": cv_scores,
        "rf_accuracy": float(rf_accuracy),
        "dt_accuracy": float(dt_accuracy),
        "knn_accuracy": float(knn_accuracy),
        "svm_accuracy": float(svm_accuracy),
        "importance_table": importance_table,
        "ranges": ranges,
        "confusion_tables": confusion_tables,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
    }
