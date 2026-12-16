"""Pipelines, baselines and aligned metrics for the Stage 2 context prior.

The context model predicts the recorded dominant crop for a district-season
from physical context: coordinates, elevation, all 0-5/0-30 cm soil properties,
seasonal and annual climate, and season.  District identity, year and every D
outcome are deliberately excluded from the feature frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.aliases import canonicalize, load_aliases
from src.data.build import normalise_season
from src.models.context_schema import (
    CONTEXT_CATEGORICAL_FEATURES,
    CONTEXT_FEATURES,
    CONTEXT_NUMERIC_FEATURES,
    GROUP_KEY,
    RARE_LABEL,
    SEASON_COLUMN,
    TARGET,
    YEAR_COLUMN,
)
from src.models.core_metrics import (
    expected_calibration_error,
    top_k_accuracy,
)


class MissingColumnTransformer(TransformerMixin, BaseEstimator):
    """Fill absent feature columns with NaN before a ColumnTransformer runs."""

    def __init__(self, transformer: ColumnTransformer, columns: list[str]) -> None:
        self.transformer = transformer
        self.columns = columns

    def _prepare(self, X: Any) -> Any:
        if not isinstance(X, pd.DataFrame):
            return X
        missing = [column for column in self.columns if column not in X.columns]
        if not missing:
            return X
        prepared = X.copy()
        for column in missing:
            prepared[column] = np.nan
        return prepared

    def fit(self, X: Any, y: Any = None) -> "MissingColumnTransformer":
        self.transformer_ = clone(self.transformer)
        self.transformer_.fit(self._prepare(X), y)
        return self

    def transform(self, X: Any) -> Any:
        return self.transformer_.transform(self._prepare(X))

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> Any:
        self.transformer_ = clone(self.transformer)
        return self.transformer_.fit_transform(self._prepare(X), y, **fit_params)

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        return self.transformer_.get_feature_names_out(input_features)


def build_preprocessor(*, scale_numeric: bool = False) -> MissingColumnTransformer:
    """Median-impute numeric columns and one-hot encode season."""
    numeric_steps: list[tuple[str, Any]] = [
        (
            "imputer",
            SimpleImputer(strategy="median", add_indicator=False),
        )
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformer = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(numeric_steps),
                CONTEXT_NUMERIC_FEATURES,
            ),
            (
                "season",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CONTEXT_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return MissingColumnTransformer(transformer, CONTEXT_FEATURES)


def build_estimator(
    model_key: str,
    *,
    seed: int = 42,
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Build one unfitted Stage 2 estimator, including any preprocessing."""
    config = config or {}

    if model_key == "lightgbm":
        from lightgbm import LGBMClassifier

        params = dict(config.get("lightgbm", {}))
        classifier = LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 500)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            num_leaves=int(params.get("num_leaves", 31)),
            subsample=float(params.get("subsample", 0.9)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        return Pipeline(
            [("preprocess", build_preprocessor()), ("model", classifier)]
        )

    if model_key == "random_forest":
        params = dict(config.get("random_forest", {}))
        classifier = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 500)),
            max_features=params.get("max_features", "sqrt"),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            class_weight=params.get("class_weight", "balanced_subsample"),
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline(
            [("preprocess", build_preprocessor()), ("model", classifier)]
        )

    if model_key == "logistic_regression":
        params = dict(config.get("logistic_regression", {}))
        classifier = LogisticRegression(
            C=float(params.get("C", 1.0)),
            max_iter=int(params.get("max_iter", 3000)),
            solver="lbfgs",
            random_state=seed,
        )
        return Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("model", classifier),
            ]
        )

    if model_key == "soft_voting":
        members = [
            (
                key,
                build_estimator(key, seed=seed, config=config),
            )
            for key in ("lightgbm", "random_forest", "logistic_regression")
        ]
        return VotingClassifier(
            estimators=members,
            voting="soft",
            n_jobs=1,
            weights=None,
        )

    raise ValueError(f"Unknown Stage 2 model: {model_key!r}")


def load_context_training_frame(
    context_path: Any,
    raw_d_path: Any,
    *,
    rare_crop_min_rows: int = 30,
    rare_label: str = RARE_LABEL,
    aliases_path: Any | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the supervised context view without changing context.parquet.

    The feature table remains exactly ``context.parquet``.  The canonical crop
    label is joined from raw D on ``(district_key, crop_year, season)``.  Crops
    with fewer than ``rare_crop_min_rows`` rows in the full label panel are
    grouped into ``Other`` so every reported split has a stable label space.
    """
    context = pd.read_parquet(context_path)
    raw = pd.read_csv(
        raw_d_path,
        usecols=["district_key", "crop_year", "season", "dominant_crop"],
    )
    raw = raw.copy()
    raw["season"] = raw["season"].map(normalise_season)
    raw["crop_year"] = pd.to_numeric(
        raw["crop_year"], errors="coerce"
    ).astype("Int64")

    aliases = load_aliases(aliases_path) if aliases_path else load_aliases()
    labelled = canonicalize(raw, "D", "dominant_crop", aliases)
    labelled = labelled[
        ["district_key", "crop_year", "season", "crop", "crop_raw", "crop_type"]
    ].rename(columns={"crop": TARGET})
    if labelled.duplicated(["district_key", "crop_year", "season"]).any():
        raise ValueError("D target keys are not unique; refusing an ambiguous join")

    frame = context.merge(
        labelled,
        on=["district_key", "crop_year", "season"],
        how="left",
        validate="one_to_one",
    )
    if frame[TARGET].isna().any():
        missing = int(frame[TARGET].isna().sum())
        raise ValueError(f"Missing canonical dominant_crop target for {missing} rows")

    counts = frame[TARGET].value_counts(dropna=False)
    rare_crops = sorted(counts[counts < int(rare_crop_min_rows)].index.tolist())
    frame["crop_count_before_grouping"] = frame[TARGET].map(counts).astype(int)
    frame[TARGET] = frame[TARGET].where(
        ~frame[TARGET].isin(rare_crops), rare_label
    )

    label_policy = {
        "target": TARGET,
        "source_of_labels": "raw D dominant_crop, canonicalised through configs/crop_aliases.csv",
        "min_rows": int(rare_crop_min_rows),
        "rare_label": rare_label,
        "rare_crops": rare_crops,
        "rows_grouped_into_rare_label": int(frame[TARGET].eq(rare_label).sum()),
        "classes_after_grouping": sorted(frame[TARGET].unique().tolist()),
    }
    return frame, label_policy


@dataclass
class MetricResult:
    """One aligned probability evaluation."""

    top1: float
    top3: float
    macro_f1: float
    log_loss: float
    ece: float
    rows: int
    unseen_true_rows: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "top1": self.top1,
            "top3": self.top3,
            "macro_f1": self.macro_f1,
            "log_loss": self.log_loss,
            "ece": self.ece,
            "rows": self.rows,
            "unseen_true_rows": self.unseen_true_rows,
        }


def align_probabilities(
    probabilities: np.ndarray,
    model_classes: Iterable[str],
    labels: list[str],
) -> np.ndarray:
    """Align a model's probability columns to a fixed label ordering.

    A class absent from a fold's training data receives zero probability.  If a
    row would sum to zero (possible only in a degenerate fold), a uniform
    distribution is used so it can still be scored.
    """
    proba = np.asarray(probabilities, dtype=float)
    labels = [str(label) for label in labels]
    aligned = np.zeros((proba.shape[0], len(labels)), dtype=float)
    index = {label: position for position, label in enumerate(labels)}
    for position, label in enumerate(str(item) for item in model_classes):
        target = index.get(label)
        if target is not None:
            aligned[:, target] = proba[:, position]
    sums = aligned.sum(axis=1)
    empty = sums <= 0.0
    if empty.any():
        aligned[empty, :] = 1.0 / len(labels)
    return aligned


def evaluate_aligned(
    y_true: Iterable[str],
    probabilities: np.ndarray,
    model_classes: Iterable[str],
    labels: Iterable[str],
) -> MetricResult:
    """Evaluate aligned probabilities with a finite log-loss for unseen labels."""
    y = np.asarray(list(y_true), dtype=object)
    label_list = [str(label) for label in labels]
    aligned = align_probabilities(probabilities, model_classes, label_list)
    if len(y) == 0:
        raise ValueError("Cannot evaluate an empty target vector")

    label_index = {label: position for position, label in enumerate(label_list)}
    true_positions = np.asarray(
        [label_index.get(str(label), 0) for label in y], dtype=int
    )
    model_labels = {str(label) for label in model_classes}
    unseen_mask = np.asarray(
        [str(label) not in model_labels for label in y], dtype=bool
    )
    unseen = int(unseen_mask.sum())
    p_true = aligned[np.arange(len(y)), true_positions]
    p_true[unseen_mask] = 1e-12
    p_true = np.clip(p_true, 1e-12, 1.0)
    log_loss_value = float(-np.mean(np.log(p_true)))

    predictions = np.asarray(label_list, dtype=object)[aligned.argmax(axis=1)]
    return MetricResult(
        top1=float(accuracy_score(y, predictions)),
        top3=float(top_k_accuracy(y, aligned, label_list, k=min(3, len(label_list)))),
        macro_f1=float(
            f1_score(
                y,
                predictions,
                labels=label_list,
                average="macro",
                zero_division=0,
            )
        ),
        log_loss=log_loss_value,
        ece=float(expected_calibration_error(y, aligned, label_list)),
        rows=int(len(y)),
        unseen_true_rows=unseen,
    )


class DistrictSeasonPrior(ClassifierMixin, BaseEstimator):
    """Most-frequent-crop baseline for a district+season.

    Unseen districts fall back to the most common crop in that season, then to
    the global mode.  Tiny groups use a weak global-prior smoothing so log-loss
    remains finite while the top-1 label stays the observed mode.
    """

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = float(smoothing)

    def fit(self, X: pd.DataFrame, y: Iterable[str]) -> "DistrictSeasonPrior":
        y = np.asarray([str(value) for value in y], dtype=object)
        self.classes_ = np.asarray(sorted(set(y)), dtype=object)
        class_index = {label: position for position, label in enumerate(self.classes_)}
        encoded = np.asarray([class_index[label] for label in y], dtype=int)

        def distribution(mask: np.ndarray) -> np.ndarray:
            counts = np.bincount(encoded[mask], minlength=len(self.classes_))
            return counts.astype(float) / max(1, counts.sum())

        self.global_prior_ = distribution(np.ones(len(y), dtype=bool))
        self.season_prior_ = {
            str(season): distribution(
                X[SEASON_COLUMN].astype(str).to_numpy() == str(season)
            )
            for season in pd.unique(X[SEASON_COLUMN].astype(str))
        }
        group_frame = pd.DataFrame(
            {
                GROUP_KEY: X[GROUP_KEY].astype(str).to_numpy(),
                SEASON_COLUMN: X[SEASON_COLUMN].astype(str).to_numpy(),
                "_class": encoded,
            }
        )
        self.group_prior_: dict[tuple[str, str], np.ndarray] = {}
        for (district, season), group in group_frame.groupby(
            [GROUP_KEY, SEASON_COLUMN], sort=False
        ):
            counts = np.bincount(group["_class"], minlength=len(self.classes_))
            self.group_prior_[(str(district), str(season))] = (
                counts.astype(float) / max(1, counts.sum())
            )
        return self

    def _smoothed(self, prior: np.ndarray) -> np.ndarray:
        mixed = prior + self.smoothing * self.global_prior_
        total = mixed.sum()
        return mixed / total if total > 0 else self.global_prior_.copy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rows: list[np.ndarray] = []
        for district, season in zip(
            X[GROUP_KEY].astype(str), X[SEASON_COLUMN].astype(str), strict=True
        ):
            prior = self.group_prior_.get((district, season))
            if prior is None:
                prior = self.season_prior_.get(season)
            if prior is None:
                prior = self.global_prior_
            rows.append(self._smoothed(np.asarray(prior, dtype=float)))
        return np.vstack(rows)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


def cross_validate_grouped(
    frame: pd.DataFrame,
    model_key: str,
    *,
    labels: list[str],
    folds: int = 5,
    seed: int = 42,
    config: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return out-of-fold aligned probabilities and per-fold diagnostics."""
    X = frame[CONTEXT_FEATURES]
    y = frame[TARGET].astype(str)
    groups = frame[GROUP_KEY].astype(str)
    splitter = GroupKFold(n_splits=int(folds))
    oof = np.zeros((len(frame), len(labels)), dtype=float)
    fold_rows: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups), start=1
    ):
        estimator = build_estimator(model_key, seed=seed, config=config)
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
        probabilities = estimator.predict_proba(X.iloc[test_idx])
        aligned = align_probabilities(
            probabilities, getattr(estimator, "classes_", []), labels
        )
        oof[test_idx] = aligned
        fold_result = evaluate_aligned(
            y.iloc[test_idx],
            probabilities,
            getattr(estimator, "classes_", []),
            labels,
        )
        fold_rows.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_districts": int(groups.iloc[train_idx].nunique()),
                "test_districts": int(groups.iloc[test_idx].nunique()),
                **fold_result.as_dict(),
            }
        )
    return oof, fold_rows


def cross_validate_baseline(
    frame: pd.DataFrame,
    *,
    labels: list[str],
    folds: int = 5,
    smoothing: float = 0.5,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Out-of-fold aligned probabilities for the district+season baseline."""
    X = frame[CONTEXT_FEATURES + [GROUP_KEY]]
    y = frame[TARGET].astype(str)
    groups = frame[GROUP_KEY].astype(str)
    splitter = GroupKFold(n_splits=int(folds))
    oof = np.zeros((len(frame), len(labels)), dtype=float)
    fold_rows: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups), start=1
    ):
        baseline = DistrictSeasonPrior(smoothing=smoothing)
        baseline.fit(X.iloc[train_idx], y.iloc[train_idx])
        probabilities = baseline.predict_proba(X.iloc[test_idx])
        aligned = align_probabilities(probabilities, baseline.classes_, labels)
        oof[test_idx] = aligned
        fold_result = evaluate_aligned(
            y.iloc[test_idx], probabilities, baseline.classes_, labels
        )
        fold_rows.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_districts": int(groups.iloc[train_idx].nunique()),
                "test_districts": int(groups.iloc[test_idx].nunique()),
                **fold_result.as_dict(),
            }
        )
    return oof, fold_rows


def temporal_masks(
    frame: pd.DataFrame,
    *,
    train_end: int = 2010,
    test_start: int = 2011,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for the strict early/late temporal split."""
    years = frame[YEAR_COLUMN].astype(int)
    train_mask = (years <= int(train_end)).to_numpy()
    test_mask = (years >= int(test_start)).to_numpy()
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Temporal split produced an empty train or test partition")
    if (train_mask & test_mask).any():
        raise ValueError("Temporal train and test masks overlap")
    return train_mask, test_mask


def fit_and_evaluate_temporal(
    frame: pd.DataFrame,
    model_key: str,
    *,
    labels: list[str],
    train_end: int = 2010,
    test_start: int = 2011,
    seed: int = 42,
    config: Mapping[str, Any] | None = None,
) -> tuple[Any, MetricResult, dict[str, Any]]:
    """Fit on early years, evaluate once on later years, and return the model."""
    train_mask, test_mask = temporal_masks(
        frame, train_end=train_end, test_start=test_start
    )
    X = frame[CONTEXT_FEATURES]
    y = frame[TARGET].astype(str)
    estimator = build_estimator(model_key, seed=seed, config=config)
    estimator.fit(X.loc[train_mask], y.loc[train_mask])
    probabilities = estimator.predict_proba(X.loc[test_mask])
    result = evaluate_aligned(
        y.loc[test_mask],
        probabilities,
        getattr(estimator, "classes_", []),
        labels,
    )
    details = {
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "train_years": [
            int(frame.loc[train_mask, YEAR_COLUMN].min()),
            int(frame.loc[train_mask, YEAR_COLUMN].max()),
        ],
        "test_years": [
            int(frame.loc[test_mask, YEAR_COLUMN].min()),
            int(frame.loc[test_mask, YEAR_COLUMN].max()),
        ],
        "train_districts": int(frame.loc[train_mask, GROUP_KEY].nunique()),
        "test_districts": int(frame.loc[test_mask, GROUP_KEY].nunique()),
    }
    return estimator, result, details


def fit_and_evaluate_temporal_baseline(
    frame: pd.DataFrame,
    *,
    labels: list[str],
    train_end: int = 2010,
    test_start: int = 2011,
    smoothing: float = 0.5,
) -> tuple[DistrictSeasonPrior, MetricResult, dict[str, Any]]:
    """Fit the district+season baseline on early years and score later years."""
    train_mask, test_mask = temporal_masks(
        frame, train_end=train_end, test_start=test_start
    )
    X = frame[CONTEXT_FEATURES + [GROUP_KEY]]
    y = frame[TARGET].astype(str)
    baseline = DistrictSeasonPrior(smoothing=smoothing)
    baseline.fit(X.loc[train_mask], y.loc[train_mask])
    probabilities = baseline.predict_proba(X.loc[test_mask])
    result = evaluate_aligned(
        y.loc[test_mask], probabilities, baseline.classes_, labels
    )
    details = {
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "train_years": [
            int(frame.loc[train_mask, YEAR_COLUMN].min()),
            int(frame.loc[train_mask, YEAR_COLUMN].max()),
        ],
        "test_years": [
            int(frame.loc[test_mask, YEAR_COLUMN].min()),
            int(frame.loc[test_mask, YEAR_COLUMN].max()),
        ],
        "train_districts": int(frame.loc[train_mask, GROUP_KEY].nunique()),
        "test_districts": int(frame.loc[test_mask, GROUP_KEY].nunique()),
    }
    return baseline, result, details
