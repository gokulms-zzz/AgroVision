"""Sklearn pipelines and search spaces for the Phase 4 suitability model.

All models are full pipelines: imputation, optional one-hot encoding and any
scaling happen inside the estimator, so a saved artifact can be applied
directly to a raw input frame.  Optional categorical columns may be absent;
callers add them as missing values and the pipeline imputer handles them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import pandas as pd

from src.models.core_schema import (
    NUMERIC_FEATURES,
    OPTIONAL_FEATURES,
    SCALED_MODEL_KEYS,
    feature_columns,
)


class OptionalColumnTransformer(TransformerMixin, BaseEstimator):
    """ColumnTransformer that fills absent optional columns with NaN.

    Scikit-learn's ColumnTransformer raises when a named column is missing.
    The Phase 4 contract says optional soil/season/water fields may be absent,
    so this wrapper adds them as missing values before delegating.  The
    imputer/encoder inside the transformer then handles them normally.
    """

    def __init__(self, transformer: ColumnTransformer, columns: list[str]) -> None:
        self.transformer = transformer
        self.columns = columns

    def _prepare(self, X):
        if not isinstance(X, pd.DataFrame):
            return X
        missing = [column for column in self.columns if column not in X.columns]
        if not missing:
            return X
        prepared = X.copy()
        for column in missing:
            prepared[column] = np.nan
        return prepared

    def fit(self, X, y=None):
        self.transformer_ = clone(self.transformer)
        self.transformer_.fit(self._prepare(X), y)
        return self

    def transform(self, X):
        return self.transformer_.transform(self._prepare(X))

    def fit_transform(self, X, y=None, **fit_params):
        self.transformer_ = clone(self.transformer)
        return self.transformer_.fit_transform(self._prepare(X), y, **fit_params)

    def get_feature_names_out(self, input_features=None):
        return self.transformer_.get_feature_names_out(input_features)



class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Wrap a classifier that requires integer labels.

    XGBoost 3.4 rejects string class labels, so the wrapper encodes the target
    internally and decodes predictions back to canonical crop names.  The
    wrapper exposes ``classes_`` and ``predict_proba`` so it behaves like any
    other sklearn classifier inside a Pipeline or ensemble.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        self.estimator_ = clone(self.estimator).fit(
            X, self.label_encoder_.transform(y)
        )
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        encoded = self.estimator_.predict(X)
        return self.label_encoder_.inverse_transform(encoded)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def _numeric_pipeline(scale_numeric: bool, add_indicator: bool) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=add_indicator,
                keep_empty_features=True,
            ),
        )
    ]
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def _categorical_pipeline(min_frequency: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )


def build_preprocessor(
    feature_set: str,
    scale_numeric: bool,
    config: dict[str, Any],
) -> OptionalColumnTransformer:
    """Build the ColumnTransformer for a feature set.

    ``numeric_optional`` adds soil type, season and water source.  The
    categorical branch treats unknown categories as all-zero after one-hot
    encoding, and missing optional values are imputed from training data.
    """
    preprocessing = config.get("preprocessing", {})
    add_indicator = bool(
        preprocessing.get("add_numeric_missing_indicator", True)
    )
    min_frequency = int(preprocessing.get("categorical_min_frequency", 10))

    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "numeric",
            _numeric_pipeline(scale_numeric, add_indicator),
            list(NUMERIC_FEATURES),
        )
    ]
    if feature_set == "numeric_optional":
        transformers.append(
            (
                "categorical",
                _categorical_pipeline(min_frequency),
                list(OPTIONAL_FEATURES),
            )
        )
    elif feature_set != "numeric":
        raise ValueError(f"Unknown feature set: {feature_set!r}")

    column_transformer = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return OptionalColumnTransformer(
        transformer=column_transformer,
        columns=feature_columns(feature_set),
    )


def _estimator(model_key: str, params: dict[str, Any], seed: int, n_jobs: int):
    """Instantiate one estimator from a clean parameter dict."""
    if model_key == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if model_key == "random_forest":
        return RandomForestClassifier(
            random_state=seed, n_jobs=n_jobs, **params
        )
    if model_key == "knn":
        return KNeighborsClassifier(n_jobs=n_jobs, **params)
    if model_key == "svm":
        return SVC(
            kernel="rbf",
            probability=True,
            random_state=seed,
            cache_size=1000,
            # Bound the libsvm solver.  A handful of 68-class Platt-scaling
            # fits were observed to run for hours without a cap; a finite
            # iteration budget keeps the search tractable while still fitting
            # the selected pipeline on all training rows later.
            max_iter=20000,
            tol=1e-3,
            **params,
        )
    if model_key == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=seed,
            **params,
        )
    if model_key == "gaussian_nb":
        return GaussianNB(**params)
    if model_key == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
            deterministic=True,
            force_row_wise=True,
            **params,
        )
    if model_key == "xgboost":
        from xgboost import XGBClassifier

        return LabelEncodedClassifier(
            XGBClassifier(
                objective="multi:softprob",
                tree_method="hist",
                random_state=seed,
                n_jobs=n_jobs,
                verbosity=0,
                **params,
            )
        )
    if model_key == "mlp":
        return MLPClassifier(
            random_state=seed,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.10,
            max_iter=300,
            **params,
        )
    raise ValueError(f"Unknown model: {model_key!r}")


def build_pipeline(
    model_key: str,
    params: dict[str, Any],
    feature_set: str,
    seed: int,
    config: dict[str, Any],
) -> Pipeline:
    """Return an unfitted sklearn Pipeline for one model and feature set."""
    scale_numeric = model_key in SCALED_MODEL_KEYS
    return Pipeline(
        [
            (
                "preprocess",
                build_preprocessor(feature_set, scale_numeric, config),
            ),
            ("model", _estimator(model_key, params, seed, n_jobs=-1)),
        ]
    )


def make_calibrated(
    pipeline: Pipeline,
    method: str,
    cv: int,
) -> CalibratedClassifierCV:
    """Wrap a tuned pipeline in probability calibration.

    The SVM wrapper uses ``probability=False`` inside the calibrator because
    CalibratedClassifierCV fits its own cross-validated probability model; the
    standalone SVM candidate still uses ``probability=True`` and is compared
    against this calibrated version.
    """
    base = clone(pipeline)
    if "model" in base.named_steps and isinstance(base.named_steps["model"], SVC):
        base.set_params(model__probability=False)
    return CalibratedClassifierCV(
        estimator=base,
        method=method,
        cv=cv,
        ensemble=True,
        n_jobs=1,
    )


def make_soft_voting(
    estimators: list[tuple[str, Any]],
) -> VotingClassifier:
    """Build an equally weighted soft-voting ensemble."""
    return VotingClassifier(
        estimators=[(name, clone(estimator)) for name, estimator in estimators],
        voting="soft",
        n_jobs=1,
    )


def make_stacking(
    estimators: list[tuple[str, Any]],
    cv: int,
    seed: int,
) -> StackingClassifier:
    """Build a logistic-regression stacked ensemble."""
    return StackingClassifier(
        estimators=[(name, clone(estimator)) for name, estimator in estimators],
        final_estimator=LogisticRegression(
            max_iter=1000,
            random_state=seed,
        ),
        cv=cv,
        stack_method="predict_proba",
        n_jobs=1,
        passthrough=False,
    )


def _feature_set_choice(trial) -> str:
    return trial.suggest_categorical(
        "feature_set", ["numeric", "numeric_optional"]
    )


def suggest_hyperparameters(model_key: str, trial) -> tuple[dict[str, Any], str]:
    """Suggest hyperparameters and a feature set for one Optuna trial."""
    feature_set = _feature_set_choice(trial)

    if model_key == "decision_tree":
        return (
            {
                "criterion": trial.suggest_categorical(
                    "criterion", ["gini", "entropy", "log_loss"]
                ),
                "max_depth": trial.suggest_int("max_depth", 4, 40),
                "min_samples_split": trial.suggest_int(
                    "min_samples_split", 2, 40
                ),
                "min_samples_leaf": trial.suggest_int(
                    "min_samples_leaf", 1, 20
                ),
                "max_features": trial.suggest_categorical(
                    "max_features", ["sqrt", "log2", "all"]
                ),
            },
            feature_set,
        )
    if model_key == "random_forest":
        max_features = trial.suggest_categorical(
            "max_features", ["sqrt", "log2", "0.3", "0.5", "0.8"]
        )
        return (
            {
                "n_estimators": trial.suggest_int(
                    "n_estimators", 150, 400, step=50
                ),
                "max_depth": trial.suggest_int("max_depth", 6, 30),
                "min_samples_split": trial.suggest_int(
                    "min_samples_split", 2, 30
                ),
                "min_samples_leaf": trial.suggest_int(
                    "min_samples_leaf", 1, 10
                ),
                "max_features": (
                    float(max_features)
                    if max_features not in {"sqrt", "log2"}
                    else max_features
                ),
                "class_weight": trial.suggest_categorical(
                    "class_weight", ["none", "balanced_subsample"]
                ),
            },
            feature_set,
        )
    if model_key == "knn":
        return (
            {
                "n_neighbors": trial.suggest_int("n_neighbors", 3, 40),
                "weights": trial.suggest_categorical(
                    "weights", ["uniform", "distance"]
                ),
                "p": trial.suggest_categorical("p", [1, 2]),
                "leaf_size": trial.suggest_int("leaf_size", 20, 60),
            },
            feature_set,
        )
    if model_key == "svm":
        gamma = trial.suggest_categorical("gamma", ["scale", "tuned"])
        params: dict[str, Any] = {
            "C": trial.suggest_float("C", 0.1, 100.0, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["none", "balanced"]
            ),
        }
        if gamma == "scale":
            params["gamma"] = "scale"
        else:
            params["gamma"] = trial.suggest_float(
                "gamma_value", 1e-4, 1.0, log=True
            )
        return params, feature_set
    if model_key == "logistic_regression":
        return (
            {
                "C": trial.suggest_float("C", 0.01, 100.0, log=True),
                "class_weight": trial.suggest_categorical(
                    "class_weight", ["none", "balanced"]
                ),
                "fit_intercept": trial.suggest_categorical(
                    "fit_intercept", [True, False]
                ),
            },
            feature_set,
        )
    if model_key == "gaussian_nb":
        return (
            {
                "var_smoothing": trial.suggest_float(
                    "var_smoothing", 1e-12, 1e-2, log=True
                )
            },
            feature_set,
        )
    if model_key == "lightgbm":
        return (
            {
                "n_estimators": trial.suggest_int(
                    "n_estimators", 100, 500, step=50
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.02, 0.2, log=True
                ),
                "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                "max_depth": trial.suggest_int("max_depth", 10, 20),
                "min_child_samples": trial.suggest_int(
                    "min_child_samples", 5, 50
                ),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree", 0.5, 1.0
                ),
                "reg_alpha": trial.suggest_float(
                    "reg_alpha", 1e-8, 1.0, log=True
                ),
                "reg_lambda": trial.suggest_float(
                    "reg_lambda", 1e-8, 10.0, log=True
                ),
                "class_weight": trial.suggest_categorical(
                    "class_weight", ["none", "balanced"]
                ),
            },
            feature_set,
        )
    if model_key == "xgboost":
        return (
            {
                "n_estimators": trial.suggest_int(
                    "n_estimators", 100, 500, step=50
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.02, 0.2, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_int(
                    "min_child_weight", 1, 20
                ),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree", 0.5, 1.0
                ),
                "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
                "reg_alpha": trial.suggest_float(
                    "reg_alpha", 1e-8, 1.0, log=True
                ),
                "reg_lambda": trial.suggest_float(
                    "reg_lambda", 1e-8, 10.0, log=True
                ),
            },
            feature_set,
        )
    if model_key == "mlp":
        architecture = trial.suggest_categorical(
            "architecture", ["64", "128", "128_64", "256_128"]
        )
        return (
            {
                "hidden_layer_sizes": tuple(
                    int(part) for part in architecture.split("_")
                ),
                "activation": trial.suggest_categorical(
                    "activation", ["relu", "tanh"]
                ),
                "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
                "learning_rate_init": trial.suggest_float(
                    "learning_rate_init", 1e-4, 1e-2, log=True
                ),
                "batch_size": trial.suggest_categorical(
                    "batch_size", [128, 256, 512]
                ),
            },
            feature_set,
        )
    raise ValueError(f"Unknown model: {model_key!r}")


def normalise_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert Optuna-friendly sentinel strings to sklearn values."""
    cleaned = dict(params)
    if cleaned.get("class_weight") == "none":
        cleaned["class_weight"] = None
    max_features = cleaned.get("max_features")
    if max_features == "all":
        cleaned["max_features"] = None
    elif isinstance(max_features, str) and max_features not in {"sqrt", "log2"}:
        # Optuna stores the RF/DT categorical choice as a string even when it
        # was suggested as a numeric fraction such as "0.5".
        try:
            cleaned["max_features"] = float(max_features)
        except ValueError:
            pass
    if "architecture" in cleaned:
        architecture = cleaned.pop("architecture")
        cleaned["hidden_layer_sizes"] = tuple(
            int(part) for part in str(architecture).split("_")
        )
    if "gamma_value" in cleaned:
        gamma_value = cleaned.pop("gamma_value")
        if cleaned.get("gamma") == "tuned":
            cleaned["gamma"] = float(gamma_value)
    return cleaned


def input_feature_frame() -> list[str]:
    """All columns a model might need, including optional categoricals."""
    return list(NUMERIC_FEATURES) + list(OPTIONAL_FEATURES)


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Return preprocessor output names, falling back to positional labels."""
    preprocessor = pipeline.named_steps.get("preprocess")
    if preprocessor is None:
        return []
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        return []


def base_estimator(estimator: Any) -> Any:
    """Return the fitted leaf estimator for importance/SHAP helpers."""
    if isinstance(estimator, CalibratedClassifierCV):
        if not estimator.calibrated_classifiers_:
            return estimator
        return base_estimator(estimator.calibrated_classifiers_[0].estimator)
    if isinstance(estimator, Pipeline):
        return base_estimator(estimator.named_steps["model"])
    if isinstance(estimator, LabelEncodedClassifier):
        return estimator.estimator_
    return estimator


def positive_class_probabilities(
    estimator: Any, X: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(classes, probabilities)`` with a consistent class order."""
    probabilities = np.asarray(estimator.predict_proba(X), dtype=float)
    classes = np.asarray(estimator.classes_, dtype=object)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("predict_proba output does not match classes_")
    row_sums = probabilities.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("predict_proba produced a row with no positive mass")
    probabilities = probabilities / row_sums
    return classes, probabilities
