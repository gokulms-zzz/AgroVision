"""Train, calibrate, ensemble and evaluate the Phase 4 suitability models.

The test split is created once and is not touched until ``_evaluate_test_block``
runs, after every hyperparameter, calibration method and ensemble has been
selected on the validation split.  Expensive search spaces are evaluated on a
stratified subsample of the training split for tractability; the selected
pipelines are refit on all training rows (and on train+validation for the two
saved artifacts).
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import random
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)

from src.models.core_metrics import (
    compressed_size_mb,
    evaluate_probabilities,
    inference_ms_per_row,
    per_crop_f1,
    reliability_curve,
)
from src.models.core_pipeline import (
    base_estimator,
    build_pipeline,
    input_feature_frame,
    make_calibrated,
    make_soft_voting,
    make_stacking,
    normalise_params,
    positive_class_probabilities,
    suggest_hyperparameters,
)
from src.models.core_schema import (
    BEST_ENSEMBLE_FILENAME,
    BEST_SINGLE_FILENAME,
    CONFIG_PATH,
    FEATURE_SETS,
    MODEL_CARD_FILENAME,
    MODEL_DISPLAY_NAMES,
    MODEL_KEYS,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    feature_columns,
    validate_feature_set,
)

LOGGER = logging.getLogger("agrovision.core_training")
PROJECT_ROOT = Path(PROJECT_ROOT)
MODEL_CARD_PATH = MODELS_DIR / MODEL_CARD_FILENAME


def _rel_posix(path: str | Path) -> str:
    """Project-relative path with forward slashes.

    ``str(Path.relative_to(...))`` yields backslashes on Windows, and a path
    such as ``models\\core_best_single.joblib`` is a single opaque file name on
    Linux, so every path stored in a JSON artifact must be POSIX-style.
    """
    return str(Path(path).relative_to(PROJECT_ROOT)).replace("\\", "/")


@dataclass
class Candidate:
    """One fitted candidate evaluated on validation data."""

    name: str
    model_key: str
    display_name: str
    estimator: Any
    feature_set: str
    params: dict[str, Any] = field(default_factory=dict)
    calibrated: bool = False
    calibration_method: str | None = None
    kind: str = "single"
    train_seconds: float = 0.0
    cv_log_loss: float | None = None
    cv_log_loss_std: float | None = None
    cv_top1: float | None = None
    n_trials: int | None = None
    val_metrics: dict[str, float] = field(default_factory=dict)
    notes: str = ""
    ensemble_members: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_key": self.model_key,
            "display_name": self.display_name,
            "kind": self.kind,
            "calibrated": self.calibrated,
            "calibration_method": self.calibration_method,
            "feature_set": self.feature_set,
            "params": _jsonable(self.params),
            "train_seconds": round(float(self.train_seconds), 3),
            "cv_log_loss": (
                None
                if self.cv_log_loss is None
                else round(float(self.cv_log_loss), 6)
            ),
            "cv_log_loss_std": (
                None
                if self.cv_log_loss_std is None
                else round(float(self.cv_log_loss_std), 6)
            ),
            "cv_top1": (
                None if self.cv_top1 is None else round(float(self.cv_top1), 6)
            ),
            "n_trials": self.n_trials,
            "val_metrics": {
                key: round(float(value), 6)
                for key, value in self.val_metrics.items()
            },
            "notes": self.notes,
            "ensemble_members": list(self.ensemble_members),
        }


def _jsonable(value: Any) -> Any:
    """Convert numpy/scikit scalar containers to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def configure_session(seed: int = RANDOM_STATE) -> None:
    """Set process-level reproducibility and quiet noisy libraries."""
    random.seed(seed)
    np.random.seed(seed)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logging.getLogger("lightgbm").setLevel(logging.ERROR)
    warnings.filterwarnings(
        "ignore", message=r".*probability.*deprecated.*", category=FutureWarning
    )
    warnings.filterwarnings(
        "ignore", message=r".*'n_jobs' has no effect.*", category=FutureWarning
    )
    warnings.filterwarnings(
        "ignore", message=r".*Stochastic Optimizer.*", category=UserWarning
    )


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML tuning configuration with minimal validation."""
    config_path = Path(path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid tuning config: {config_path}")
    for feature_set in config["features"]["feature_sets"]:
        validate_feature_set(feature_set)
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unsupported feature set in config: {feature_set}")
    fractions = config["split"]
    total = (
        float(fractions["train_fraction"])
        + float(fractions["validation_fraction"])
        + float(fractions["test_fraction"])
    )
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions do not sum to 1.0: {fractions}")
    requested_models = config.get("models", list(MODEL_KEYS))
    unknown_models = sorted(set(requested_models) - set(MODEL_KEYS))
    if unknown_models:
        raise ValueError(f"Unknown models in config: {unknown_models}")
    return config


def load_core_data(config: dict[str, Any]) -> pd.DataFrame:
    """Load and validate the Phase 3 core table."""
    path = PROJECT_ROOT / config["paths"]["core"]
    data = pd.read_parquet(path)
    required = set(input_feature_frame()) | {TARGET, "source"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"core.parquet is missing required columns: {missing}")
    data = data.copy()
    data[TARGET] = data[TARGET].astype(str)
    if data[TARGET].isna().any():
        raise ValueError("core.parquet has a null crop label")
    return data


def make_splits(
    data: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create the frozen 70/15/15 stratified train/validation/test split."""
    fractions = config["split"]
    seed = int(config["seed"])
    train_val, test = train_test_split(
        data,
        test_size=float(fractions["test_fraction"]),
        random_state=seed,
        stratify=data[TARGET],
    )
    validation_share = float(fractions["validation_fraction"]) / (
        float(fractions["train_fraction"]) + float(fractions["validation_fraction"])
    )
    train, validation = train_test_split(
        train_val,
        test_size=validation_share,
        random_state=seed,
        stratify=train_val[TARGET],
    )
    return train, validation, test


def search_sample(
    train: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Return a stratified search subsample of the training split."""
    n_rows = config["tuning"].get("search_rows")
    if not n_rows or int(n_rows) >= len(train):
        return train
    sample, _ = train_test_split(
        train,
        train_size=int(n_rows),
        random_state=int(config["seed"]),
        stratify=train[TARGET],
    )
    return sample


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[input_feature_frame()].copy(), frame[TARGET].astype(str)


def _classes_and_probabilities(
    estimator: Any, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    return positive_class_probabilities(estimator, X)


def _evaluate(estimator: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    classes, probabilities = _classes_and_probabilities(estimator, X)
    return evaluate_probabilities(y, probabilities, classes)


def tune_model(
    model_key: str,
    X_search: pd.DataFrame,
    y_search: pd.Series,
    config: dict[str, Any],
    *,
    fresh: bool = False,
) -> dict[str, Any]:
    """Run Optuna for one model and return the best validation-CV recipe."""
    tuning = config["tuning"]
    trials = int(
        tuning.get("trials", {}).get(model_key, tuning.get("default_trials", 40))
    )
    timeout = tuning.get("timeout_seconds", {}).get(model_key)
    seed = int(config["seed"])
    storage_path = PROJECT_ROOT / config["paths"]["optuna_storage"]
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{storage_path.as_posix()}"
    study_name = f"{tuning.get('study_prefix', 'core')}_{model_key}"

    if fresh:
        try:
            optuna.delete_study(study_name=study_name, storage=storage_url)
        except KeyError:
            pass
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            load_if_exists=False,
        )
    else:
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            load_if_exists=True,
        )

    cv = StratifiedKFold(
        n_splits=int(config["cv"]["folds"]),
        shuffle=bool(config["cv"].get("shuffle", True)),
        random_state=seed,
    )

    def objective(trial: optuna.Trial) -> float:
        params, feature_set = suggest_hyperparameters(model_key, trial)
        params = normalise_params(params)
        pipeline = build_pipeline(model_key, params, feature_set, seed, config)
        scores = cross_validate(
            pipeline,
            X_search,
            y_search,
            cv=cv,
            scoring={
                "log_loss": "neg_log_loss",
                "accuracy": "accuracy",
            },
            n_jobs=1,
            error_score="raise",
        )
        mean_log_loss = float(-np.mean(scores["test_log_loss"]))
        trial.set_user_attr(
            "cv_log_loss_std", float(np.std(scores["test_log_loss"]))
        )
        trial.set_user_attr(
            "cv_top1", float(np.mean(scores["test_accuracy"]))
        )
        trial.set_user_attr("feature_set", feature_set)
        trial.set_user_attr("params", _jsonable(params))
        return mean_log_loss

    # A background run can be killed mid-trial (for example by a wall-clock
    # limit).  Optuna then leaves that trial in RUNNING forever.  Fail stale
    # trials before resuming so they do not reserve the single-worker slot or
    # inflate the apparent search progress.
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.RUNNING:
            LOGGER.warning(
                "Optuna %s: marking stale RUNNING trial %d as failed",
                model_key,
                trial.number,
            )
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)

    completed_before = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    remaining = max(0, trials - len(completed_before))
    LOGGER.info(
        "Optuna %s: %d existing complete, %d target, timeout=%s",
        model_key,
        len(completed_before),
        trials,
        timeout,
    )
    if remaining:
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=timeout,
            gc_after_trial=True,
            show_progress_bar=False,
        )
    completed = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed:
        raise RuntimeError(f"Optuna produced no completed trials for {model_key}")
    best = study.best_trial
    params = normalise_params(dict(best.params))
    feature_set = params.pop("feature_set")
    LOGGER.info(
        "Optuna %s best: log_loss=%.5f feature_set=%s trials=%d",
        model_key,
        float(best.value),
        feature_set,
        len(completed),
    )
    return {
        "params": params,
        "feature_set": feature_set,
        "cv_log_loss": float(best.value),
        "cv_log_loss_std": float(best.user_attrs.get("cv_log_loss_std", np.nan)),
        "cv_top1": float(best.user_attrs.get("cv_top1", np.nan)),
        "n_trials": len(completed),
    }


def fit_candidate(
    *,
    name: str,
    model_key: str,
    display_name: str,
    estimator: Any,
    feature_set: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    calibrated: bool = False,
    calibration_method: str | None = None,
    kind: str = "single",
    cv_log_loss: float | None = None,
    cv_log_loss_std: float | None = None,
    cv_top1: float | None = None,
    n_trials: int | None = None,
    notes: str = "",
    ensemble_members: list[str] | None = None,
) -> Candidate:
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start
    metrics = _evaluate(estimator, X_val, y_val)
    LOGGER.info(
        "%-28s val top1=%.4f top3=%.4f log_loss=%.4f fit=%.1fs",
        name,
        metrics["top1"],
        metrics["top3"],
        metrics["log_loss"],
        train_seconds,
    )
    return Candidate(
        name=name,
        model_key=model_key,
        display_name=display_name,
        estimator=estimator,
        feature_set=feature_set,
        params=params,
        calibrated=calibrated,
        calibration_method=calibration_method,
        kind=kind,
        train_seconds=train_seconds,
        cv_log_loss=cv_log_loss,
        cv_log_loss_std=cv_log_loss_std,
        cv_top1=cv_top1,
        n_trials=n_trials,
        val_metrics=metrics,
        notes=notes,
        ensemble_members=list(ensemble_members or []),
    )


def fit_base_and_calibrated(
    model_key: str,
    recipe: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict[str, Any],
    *,
    fresh: bool = False,
) -> list[Candidate]:
    """Fit one tuned model, then its requested calibrated variants."""
    seed = int(config["seed"])
    params = dict(recipe["params"])
    feature_set = str(recipe["feature_set"])
    pipeline = build_pipeline(model_key, params, feature_set, seed, config)
    display_name = MODEL_DISPLAY_NAMES[model_key]
    candidates = [
        fit_candidate(
            name=model_key,
            model_key=model_key,
            display_name=display_name,
            estimator=pipeline,
            feature_set=feature_set,
            params=params,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            cv_log_loss=recipe["cv_log_loss"],
            cv_log_loss_std=recipe["cv_log_loss_std"],
            cv_top1=recipe["cv_top1"],
            n_trials=recipe["n_trials"],
            notes="Optuna best trial; uncalibrated",
        )
    ]

    calibration = config.get("calibration", {})
    if model_key in set(calibration.get("models", [])):
        for method in calibration.get("methods", []):
            calibrated = make_calibrated(
                pipeline,
                method=str(method),
                cv=int(calibration.get("cv", 3)),
            )
            candidates.append(
                fit_candidate(
                    name=f"{model_key}_calibrated_{method}",
                    model_key=model_key,
                    display_name=f"{display_name} ({method})",
                    estimator=calibrated,
                    feature_set=feature_set,
                    params=params,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    calibrated=True,
                    calibration_method=str(method),
                    cv_log_loss=recipe["cv_log_loss"],
                    cv_log_loss_std=recipe["cv_log_loss_std"],
                    cv_top1=recipe["cv_top1"],
                    n_trials=recipe["n_trials"],
                    notes=f"CalibratedClassifierCV method={method}",
                )
            )
    return candidates


def _best_by_family(candidates: list[Candidate]) -> list[Candidate]:
    """Best validation log-loss candidate for each base model family."""
    best: dict[str, Candidate] = {}
    for candidate in candidates:
        if candidate.kind != "single":
            continue
        current = best.get(candidate.model_key)
        if current is None or (
            candidate.val_metrics["log_loss"],
            -candidate.val_metrics["top1"],
        ) < (
            current.val_metrics["log_loss"],
            -current.val_metrics["top1"],
        ):
            best[candidate.model_key] = candidate
    return sorted(
        best.values(),
        key=lambda candidate: (
            candidate.val_metrics["log_loss"],
            -candidate.val_metrics["top1"],
        ),
    )


def build_ensembles(
    base_candidates: list[Candidate],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict[str, Any],
) -> list[Candidate]:
    """Fit soft-voting and logistic-stacking ensembles on the training split."""
    seed = int(config["seed"])
    ensemble_config = config.get("ensemble", {})
    ranked = _best_by_family(base_candidates)
    soft_size = min(int(ensemble_config.get("soft_vote_size", 4)), len(ranked))
    stack_size = min(int(ensemble_config.get("stacking_size", 3)), len(ranked))
    soft_members = ranked[:soft_size]
    stack_members = ranked[:stack_size]

    soft_estimators = [
        (member.model_key, member.estimator) for member in soft_members
    ]
    soft = make_soft_voting(soft_estimators)
    candidates = [
        fit_candidate(
            name="soft_voting",
            model_key="soft_voting",
            display_name="Soft-voting ensemble",
            estimator=soft,
            feature_set="mixed",
            params={},
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            kind="ensemble",
            notes="Equal-weight soft voting",
            ensemble_members=[member.name for member in soft_members],
        )
    ]

    stack_estimators = [
        (member.model_key, member.estimator) for member in stack_members
    ]
    stack = make_stacking(
        stack_estimators,
        cv=int(ensemble_config.get("stacking_cv", 3)),
        seed=seed,
    )
    candidates.append(
        fit_candidate(
            name="stacking",
            model_key="stacking",
            display_name="Stacked ensemble (LR meta)",
            estimator=stack,
            feature_set="mixed",
            params={},
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            kind="ensemble",
            notes="Logistic-regression meta-learner",
            ensemble_members=[member.name for member in stack_members],
        )
    )
    return candidates


def select_best(
    singles: list[Candidate], ensembles: list[Candidate]
) -> tuple[Candidate, Candidate, str]:
    """Choose best single/ensemble using validation log-loss only."""
    best_single = min(
        singles,
        key=lambda candidate: (
            candidate.val_metrics["log_loss"],
            -candidate.val_metrics["top1"],
        ),
    )
    best_ensemble = min(
        ensembles,
        key=lambda candidate: (
            candidate.val_metrics["log_loss"],
            -candidate.val_metrics["top1"],
        ),
    )
    if (
        best_ensemble.val_metrics["log_loss"],
        -best_ensemble.val_metrics["top1"],
    ) < (
        best_single.val_metrics["log_loss"],
        -best_single.val_metrics["top1"],
    ):
        return best_single, best_ensemble, "ensemble"
    return best_single, best_ensemble, "single"


def refit_on_train_val(
    candidate: Candidate,
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
) -> tuple[Any, float]:
    """Refit a selected candidate on all non-test rows."""
    estimator = clone(candidate.estimator)
    start = time.perf_counter()
    estimator.fit(X_train_val, y_train_val)
    return estimator, time.perf_counter() - start


def _bundle(
    *,
    kind: str,
    candidate: Candidate,
    estimator: Any,
    trained_on: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    if kind == "single":
        columns = feature_columns(candidate.feature_set)
    else:
        columns = input_feature_frame()
    return {
        "artifact_type": "core_suitability",
        "generated_at_utc": _utc_timestamp(),
        "kind": kind,
        "model_key": candidate.model_key,
        "display_name": candidate.display_name,
        "calibrated": candidate.calibrated,
        "calibration_method": candidate.calibration_method,
        "feature_set": candidate.feature_set,
        "feature_columns": columns,
        "classes": [str(label) for label in estimator.classes_],
        "estimator": estimator,
        "params": _jsonable(candidate.params),
        "trained_on": trained_on,
        "training_rows": int(
            config.get("_train_val_rows", 0)
            if trained_on == "train+validation"
            else config.get("_train_rows", 0)
        ),
        "random_state": int(config["seed"]),
        "dataset": "data/processed/core.parquet",
        "val_metrics": {
            key: round(float(value), 6)
            for key, value in candidate.val_metrics.items()
        },
        "ensemble_members": list(candidate.ensemble_members),
    }


def save_bundle(bundle: dict[str, Any], directory: Path) -> tuple[Path, float]:
    directory.mkdir(parents=True, exist_ok=True)
    filename = (
        BEST_ENSEMBLE_FILENAME
        if bundle["kind"] == "ensemble"
        else BEST_SINGLE_FILENAME
    )
    path = directory / filename
    joblib.dump(bundle, path, compress=3)
    return path, float(path.stat().st_size / 1_000_000.0)


def _evaluate_test_block(
    *,
    all_candidates: list[Candidate],
    final_single: Candidate,
    final_single_estimator: Any,
    final_single_seconds: float,
    final_ensemble: Candidate,
    final_ensemble_estimator: Any,
    final_ensemble_seconds: float,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_source: pd.Series,
    config: dict[str, Any],
    saved_sizes: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate every candidate and the two final refits on the test split once."""
    LOGGER.info("TEST EVALUATION - single use after validation-only selection")
    rows: list[dict[str, Any]] = []
    test_details: dict[str, Any] = {}

    for candidate in all_candidates:
        classes, probabilities = _classes_and_probabilities(
            candidate.estimator, X_test
        )
        metrics = evaluate_probabilities(y_test, probabilities, classes)
        rows.append(
            {
                "candidate": candidate.name,
                "display_name": candidate.display_name,
                "family": candidate.model_key,
                "kind": candidate.kind,
                "calibrated": bool(candidate.calibrated),
                "feature_set": candidate.feature_set,
                "val_top1": candidate.val_metrics["top1"],
                "val_top3": candidate.val_metrics["top3"],
                "val_macro_f1": candidate.val_metrics["macro_f1"],
                "val_log_loss": candidate.val_metrics["log_loss"],
                "val_ece": candidate.val_metrics["ece"],
                "test_top1": metrics["top1"],
                "test_top3": metrics["top3"],
                "test_macro_f1": metrics["macro_f1"],
                "test_log_loss": metrics["log_loss"],
                "test_ece": metrics["ece"],
                "cv_log_loss": candidate.cv_log_loss,
                "cv_log_loss_std": candidate.cv_log_loss_std,
                "cv_top1": candidate.cv_top1,
                "n_trials": candidate.n_trials,
                "train_seconds": candidate.train_seconds,
                "inference_ms_per_row": inference_ms_per_row(
                    candidate.estimator, X_test
                ),
                "artifact_mb": compressed_size_mb(candidate.estimator),
                "notes": candidate.notes,
            }
        )

    final_rows = [
        (
            "final_single",
            f"Saved {final_single.display_name} (train+val)",
            final_single,
            final_single_estimator,
            final_single_seconds,
            saved_sizes["single"],
        ),
        (
            "final_ensemble",
            f"Saved {final_ensemble.display_name} (train+val)",
            final_ensemble,
            final_ensemble_estimator,
            final_ensemble_seconds,
            saved_sizes["ensemble"],
        ),
    ]
    final_probabilities: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for kind, display_name, candidate, estimator, seconds, size_mb in final_rows:
        classes, probabilities = _classes_and_probabilities(estimator, X_test)
        metrics = evaluate_probabilities(y_test, probabilities, classes)
        final_probabilities[kind] = (classes, probabilities)
        rows.append(
            {
                "candidate": kind,
                "display_name": display_name,
                "family": candidate.model_key,
                "kind": kind,
                "calibrated": bool(candidate.calibrated),
                "feature_set": candidate.feature_set,
                "val_top1": candidate.val_metrics["top1"],
                "val_top3": candidate.val_metrics["top3"],
                "val_macro_f1": candidate.val_metrics["macro_f1"],
                "val_log_loss": candidate.val_metrics["log_loss"],
                "val_ece": candidate.val_metrics["ece"],
                "test_top1": metrics["top1"],
                "test_top3": metrics["top3"],
                "test_macro_f1": metrics["macro_f1"],
                "test_log_loss": metrics["log_loss"],
                "test_ece": metrics["ece"],
                "cv_log_loss": candidate.cv_log_loss,
                "cv_log_loss_std": candidate.cv_log_loss_std,
                "cv_top1": candidate.cv_top1,
                "n_trials": candidate.n_trials,
                "train_seconds": seconds,
                "inference_ms_per_row": inference_ms_per_row(estimator, X_test),
                "artifact_mb": size_mb,
                "notes": f"Final refit on train+validation; {candidate.notes}",
            }
        )

    # Kaggle-compatible slice of the main test set: same 68-class model, only K rows.
    k_mask = test_source.eq("K").to_numpy()
    k_classes, k_probabilities = final_probabilities["final_single"]
    k_metrics = evaluate_probabilities(
        y_test.to_numpy()[k_mask],
        k_probabilities[k_mask],
        k_classes,
    )
    test_details["k_rows_in_test"] = int(k_mask.sum())
    test_details["final_single_on_k_test_rows"] = k_metrics

    best_kind = "final_ensemble" if config["_best_overall"] == "ensemble" else "final_single"
    best_classes, best_probabilities = final_probabilities[best_kind]
    return (
        pd.DataFrame(rows),
        test_details,
        best_classes,
        best_probabilities,
    )


def run_robustness(
    estimator: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    importance_order: list[str],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate feature removal and Gaussian input noise on the final model."""
    robustness = config.get("robustness", {})
    classes, baseline_probabilities = _classes_and_probabilities(estimator, X_test)
    baseline = evaluate_probabilities(y_test, baseline_probabilities, classes)
    rows: list[dict[str, Any]] = [
        {
            "condition": "baseline",
            "level": 0.0,
            "detail": "",
            "top1": baseline["top1"],
            "top3": baseline["top3"],
            "macro_f1": baseline["macro_f1"],
            "log_loss": baseline["log_loss"],
            "ece": baseline["ece"],
            "top1_delta": 0.0,
            "log_loss_delta": 0.0,
        }
    ]

    dropped = [name for name in importance_order if name in X_test.columns]
    for count in robustness.get("feature_drop_counts", [1, 2, 3]):
        count = int(count)
        removed = dropped[:count]
        if not removed:
            continue
        frame = X_test.copy()
        frame[removed] = np.nan
        classes, probabilities = _classes_and_probabilities(estimator, frame)
        metrics = evaluate_probabilities(y_test, probabilities, classes)
        rows.append(
            {
                "condition": "feature_removed",
                "level": count,
                "detail": ", ".join(removed),
                "top1": metrics["top1"],
                "top3": metrics["top3"],
                "macro_f1": metrics["macro_f1"],
                "log_loss": metrics["log_loss"],
                "ece": metrics["ece"],
                "top1_delta": metrics["top1"] - baseline["top1"],
                "log_loss_delta": metrics["log_loss"] - baseline["log_loss"],
            }
        )

    numeric = [name for name in X_test.columns if name in {
        "N", "P", "K", "ph", "temperature", "humidity", "rainfall"
    }]
    stds = X_test[numeric].std(ddof=0).replace(0.0, np.nan)
    for sigma in robustness.get("noise_sigmas", [0.01, 0.05, 0.10, 0.20]):
        sigma = float(sigma)
        repeats = max(1, int(robustness.get("noise_repeats", 2)))
        collected: list[dict[str, float]] = []
        for repeat in range(repeats):
            rng = np.random.default_rng(int(config["seed"]) + repeat)
            frame = X_test.copy()
            for column in numeric:
                values = frame[column].to_numpy(dtype=float, copy=True)
                mask = ~np.isnan(values)
                values[mask] += rng.normal(
                    0.0,
                    sigma * float(stds[column]),
                    int(mask.sum()),
                )
                frame[column] = values
            classes, probabilities = _classes_and_probabilities(estimator, frame)
            collected.append(evaluate_probabilities(y_test, probabilities, classes))
        rows.append(
            {
                "condition": "gaussian_noise",
                "level": sigma,
                "detail": f"sigma=fraction of feature std; repeats={repeats}",
                "top1": float(np.mean([item["top1"] for item in collected])),
                "top3": float(np.mean([item["top3"] for item in collected])),
                "macro_f1": float(
                    np.mean([item["macro_f1"] for item in collected])
                ),
                "log_loss": float(
                    np.mean([item["log_loss"] for item in collected])
                ),
                "ece": float(np.mean([item["ece"] for item in collected])),
                "top1_delta": float(
                    np.mean([item["top1"] for item in collected])
                    - baseline["top1"]
                ),
                "log_loss_delta": float(
                    np.mean([item["log_loss"] for item in collected])
                    - baseline["log_loss"]
                ),
            }
        )
    return pd.DataFrame(rows)


def kaggle_subset_evaluation(
    core: pd.DataFrame,
    best_single: Candidate,
    k_test_metrics: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train the selected single family on K only and compare with the old app."""
    subset = config.get("kaggle_subset", {})
    source = str(subset.get("source", "K"))
    data = core.loc[core["source"].eq(source)].copy()
    X, y = _xy(data)
    seed = int(subset.get("random_state", config["seed"]))
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(subset.get("test_size", 0.20)),
        random_state=seed,
        stratify=y,
    )
    params = dict(best_single.params)
    feature_set = best_single.feature_set
    feature_set_adjusted = False
    if feature_set == "numeric_optional" and data[
        ["soil_type", "season", "water_source"]
    ].isna().all().all():
        feature_set = "numeric"
        feature_set_adjusted = True
    pipeline = build_pipeline(
        best_single.model_key, params, feature_set, seed, config
    )
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    classes, probabilities = _classes_and_probabilities(pipeline, X_test)
    metrics = evaluate_probabilities(y_test, probabilities, classes)
    legacy = json.loads(
        (REPORTS_DIR / "legacy_metrics.json").read_text(encoding="utf-8")
    )
    return {
        "source": source,
        "model_key": best_single.model_key,
        "display_name": best_single.display_name,
        "feature_set": feature_set,
        "feature_set_adjusted_for_k_only": feature_set_adjusted,
        "rows": int(len(data)),
        "crops": int(data[TARGET].nunique()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": float(subset.get("test_size", 0.20)),
        "random_state": seed,
        "test_metrics": {key: round(float(value), 6) for key, value in metrics.items()},
        "fit_seconds": round(float(fit_seconds), 3),
        "core_model_on_k_test_rows": {
            key: round(float(value), 6) for key, value in k_test_metrics.items()
        },
        "legacy_80_20_test_accuracy": {
            key: round(float(value), 6)
            for key, value in legacy["accuracies"].items()
        },
    }


def _plot_figures(
    *,
    final_estimator: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_single: Candidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    candidates: list[Candidate],
    config: dict[str, Any],
    reports_dir: Path,
    test_classes: np.ndarray,
    test_probabilities: np.ndarray,
) -> dict[str, str]:
    """Create the required confusion, F1, calibration and explainability figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    from src.models.core_schema import MODEL_KEYS as _MODEL_KEYS

    _ = _MODEL_KEYS
    figures: dict[str, str] = {}
    dpi = int(config.get("figures", {}).get("dpi", 160))
    figures_dir = reports_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    classes, probabilities = _classes_and_probabilities(final_estimator, X_test)
    predictions = classes[probabilities.argmax(axis=1)]
    from sklearn.metrics import confusion_matrix

    confusion = confusion_matrix(y_test, predictions, labels=list(classes))
    np.fill_diagonal(confusion, 0)
    top_n = int(config.get("figures", {}).get("top_confusions", 20))
    pairs = [
        (int(confusion[row, column]), str(classes[row]), str(classes[column]))
        for row in range(len(classes))
        for column in range(len(classes))
        if row != column and confusion[row, column] > 0
    ]
    pairs.sort(reverse=True)
    pairs = pairs[:top_n]
    if pairs:
        labels = [f"{true} -> {pred}" for _, true, pred in pairs][::-1]
        values = [count for count, _, _ in pairs][::-1]
        fig, axis = plt.subplots(figsize=(10, 7))
        axis.barh(labels, values, color="#b45309")
        axis.set_xlabel("Test rows")
        axis.set_title("Most frequent core-model confusions")
        fig.tight_layout()
        path = figures_dir / "core_top_confusions.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        figures["top_confusions"] = _rel_posix(path)

    full_confusion = confusion_matrix(y_test, predictions, labels=list(classes))
    support = full_confusion.sum(axis=1) + full_confusion.sum(axis=0)
    top_classes = np.argsort(support)[-20:]
    small = full_confusion[np.ix_(top_classes, top_classes)].astype(float)
    row_sums = small.sum(axis=1, keepdims=True)
    small = np.divide(small, row_sums, out=np.zeros_like(small), where=row_sums > 0)
    fig, axis = plt.subplots(figsize=(13, 11))
    image = axis.imshow(small, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(top_classes)))
    axis.set_yticks(range(len(top_classes)))
    axis.set_xticklabels([classes[index] for index in top_classes], rotation=90)
    axis.set_yticklabels([classes[index] for index in top_classes])
    axis.set_xlabel("Predicted crop")
    axis.set_ylabel("True crop")
    axis.set_title("Core confusion matrix (top 20 classes, row-normalised)")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = figures_dir / "core_confusion_matrix.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    figures["confusion_matrix"] = _rel_posix(path)

    f1_rows = per_crop_f1(y_test, predictions, classes)
    f1_frame = pd.DataFrame(f1_rows).sort_values("f1")
    fig, axis = plt.subplots(figsize=(9, max(8, 0.16 * len(f1_frame))))
    axis.barh(f1_frame["crop"], f1_frame["f1"], color="#0f766e")
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("F1 score")
    axis.set_title("Per-crop F1 on the held-out test split")
    fig.tight_layout()
    path = figures_dir / "core_per_crop_f1.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    figures["per_crop_f1"] = _rel_posix(path)

    curves: dict[str, tuple[dict[str, list[float]], float]] = {}
    for name in [best_single.name, "soft_voting", "stacking"]:
        match = next((item for item in candidates if item.name == name), None)
        if match is None:
            continue
        classes_i, probabilities_i = _classes_and_probabilities(
            match.estimator, X_test
        )
        curve = reliability_curve(y_test, probabilities_i, classes_i)
        ece = evaluate_probabilities(
            y_test, probabilities_i, classes_i
        )["ece"]
        curves[name] = (curve, ece)
    curves["saved_overall"] = (
        reliability_curve(y_test, test_probabilities, test_classes),
        evaluate_probabilities(y_test, test_probabilities, test_classes)["ece"],
    )
    if curves:
        fig, axis = plt.subplots(figsize=(7, 6))
        axis.plot([0, 1], [0, 1], "--", color="#64748b", label="perfect")
        for name, (curve, ece) in curves.items():
            axis.plot(
                curve["confidence"],
                curve["accuracy"],
                marker="o",
                linewidth=1.5,
                label=f"{name} (ECE={ece:.3f})",
            )
        axis.set_xlabel("Mean predicted confidence")
        axis.set_ylabel("Empirical accuracy")
        axis.set_title("Top-label calibration")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
        fig.tight_layout()
        path = figures_dir / "core_calibration_curve.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        figures["calibration_curve"] = _rel_posix(path)

    try:
        base_pipeline = build_pipeline(
            best_single.model_key,
            best_single.params,
            best_single.feature_set,
            int(config["seed"]),
            config,
        )
        train_sizes, train_scores, val_scores = learning_curve(
            base_pipeline,
            X_train,
            y_train,
            train_sizes=config.get("figures", {}).get(
                "learning_curve_sizes", [0.2, 0.4, 0.6, 0.8, 1.0]
            ),
            cv=StratifiedKFold(
                n_splits=int(config.get("figures", {}).get("learning_curve_cv", 3)),
                shuffle=True,
                random_state=int(config["seed"]),
            ),
            scoring="neg_log_loss",
            n_jobs=1,
        )
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(train_sizes, -train_scores.mean(axis=1), marker="o", label="train")
        axis.plot(train_sizes, -val_scores.mean(axis=1), marker="o", label="CV")
        axis.set_xlabel("Training rows")
        axis.set_ylabel("Log loss (lower is better)")
        axis.set_title(f"Learning curve: {best_single.display_name}")
        axis.legend()
        axis.grid(alpha=0.2)
        fig.tight_layout()
        path = figures_dir / "core_learning_curves.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        figures["learning_curves"] = _rel_posix(path)
    except Exception as error:  # pragma: no cover - figure best-effort
        LOGGER.warning("Learning-curve figure skipped: %s", error)

    try:
        importance = permutation_importance(
            final_estimator,
            X_val,
            y_val,
            scoring="neg_log_loss",
            n_repeats=3,
            random_state=int(config["seed"]),
            n_jobs=1,
        )
        importance_frame = pd.DataFrame(
            {
                "feature": list(X_val.columns),
                "mean": importance.importances_mean,
                "std": importance.importances_std,
            }
        ).sort_values("mean")
        importance_frame.to_csv(
            reports_dir / "core_feature_importance.csv", index=False
        )
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.barh(
            importance_frame["feature"],
            importance_frame["mean"],
            xerr=importance_frame["std"],
            color="#1d4ed8",
        )
        axis.set_xlabel("Permutation importance (neg log-loss drop)")
        axis.set_title("Validation permutation importance")
        fig.tight_layout()
        path = figures_dir / "core_feature_importance.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        figures["feature_importance"] = _rel_posix(path)
        figures["_importance_order"] = list(
            importance_frame.sort_values("mean", ascending=False)["feature"]
        )
    except Exception as error:  # pragma: no cover - figure best-effort
        LOGGER.warning("Feature-importance figure skipped: %s", error)
        figures["_importance_order"] = []

    try:
        lgb_candidate = next(
            (
                item
                for item in candidates
                if item.model_key == "lightgbm" and not item.calibrated
            ),
            None,
        )
        if lgb_candidate is not None:
            pipeline = lgb_candidate.estimator
            preprocessor = pipeline.named_steps["preprocess"]
            sample = X_val.sample(
                n=min(
                    int(config.get("figures", {}).get("shap_sample", 300)),
                    len(X_val),
                ),
                random_state=int(config["seed"]),
            )
            transformed = preprocessor.transform(sample)
            feature_names = list(preprocessor.get_feature_names_out())
            model = base_estimator(pipeline)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(transformed, check_additivity=False)
            if isinstance(shap_values, list):
                shap_array = np.stack(shap_values, axis=-1)
            else:
                shap_array = np.asarray(shap_values)
            if shap_array.ndim != 3:
                raise ValueError(f"Unexpected SHAP shape: {shap_array.shape}")
            if shap_array.shape[0] == len(model.classes_):
                shap_array = np.moveaxis(shap_array, 0, -1)
            mean_abs = np.abs(shap_array).mean(axis=2)
            global_importance = pd.DataFrame(
                {
                    "feature": feature_names,
                    "mean_abs_shap": mean_abs.mean(axis=0),
                }
            ).sort_values("mean_abs_shap")
            global_importance.to_csv(
                reports_dir / "core_shap_importance.csv", index=False
            )
            fig, axis = plt.subplots(figsize=(9, 6))
            axis.barh(
                global_importance["feature"],
                global_importance["mean_abs_shap"],
                color="#7c3aed",
            )
            axis.set_xlabel("Mean |SHAP| across all 68 classes")
            axis.set_title("LightGBM SHAP global importance")
            fig.tight_layout()
            path = figures_dir / "core_shap_global.png"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            figures["shap_global"] = _rel_posix(path)

            mean_proba = np.asarray(model.predict_proba(transformed)).mean(axis=0)
            selected_class = int(np.argmax(mean_proba))
            shap.summary_plot(
                shap_array[:, :, selected_class],
                transformed,
                feature_names=feature_names,
                show=False,
                plot_type="dot",
            )
            path = figures_dir / "core_shap_summary.png"
            plt.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close()
            figures["shap_summary"] = _rel_posix(path)
    except Exception as error:  # pragma: no cover - figure best-effort
        LOGGER.warning("SHAP figure skipped: %s", error)

    # ``_importance_order`` is intentionally left in the dict: the caller
    # pops it before writing the public figure manifest, then uses it to drive
    # the feature-removal robustness experiment.  Popping it here silently
    # dropped every feature-removal row from the robustness report.
    return figures


def _metrics_markdown(
    metrics: pd.DataFrame,
    robustness: pd.DataFrame,
    kaggle: dict[str, Any],
    config: dict[str, Any],
    figures: dict[str, str],
    selected: dict[str, Any],
    split_sizes: dict[str, int],
    note: str,
) -> str:
    def table(frame: pd.DataFrame, columns: list[str]) -> str:
        header = "| " + " | ".join(columns) + " |"
        divider = "| " + " | ".join("---" for _ in columns) + " |"
        lines = [header, divider]
        for record in frame[columns].to_dict(orient="records"):
            values = []
            for column in columns:
                value = record[column]
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                elif isinstance(value, (np.floating,)):
                    values.append(f"{float(value):.4f}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    display = metrics.copy()
    display["model"] = display["display_name"]
    display["features"] = display["feature_set"]
    display["test_top1"] = display["test_top1"].astype(float)
    display["test_top3"] = display["test_top3"].astype(float)
    display["test_macro_f1"] = display["test_macro_f1"].astype(float)
    display["test_log_loss"] = display["test_log_loss"].astype(float)
    display["test_ece"] = display["test_ece"].astype(float)
    display["train_seconds"] = display["train_seconds"].astype(float)
    display["inference_ms_per_row"] = display["inference_ms_per_row"].astype(float)
    display["artifact_mb"] = display["artifact_mb"].astype(float)

    single_table = display[display["kind"].eq("single")].copy()
    ensemble_table = display[display["kind"].isin(["ensemble", "final_single", "final_ensemble"])].copy()

    lines = [
        "# Phase 4 core-suitability model metrics",
        "",
        f"Generated: {_utc_timestamp()}",
        "",
        "## Setup",
        "",
        f"- Dataset: `data/processed/core.parquet` (K+B, 68 crops).",
        f"- Split: 70/15/15 stratified with seed {config['seed']}: "
        f"{split_sizes['train']:,} train / {split_sizes['validation']:,} validation / "
        f"{split_sizes['test']:,} test.",
        f"- Validation and test rows are never used for tuning or model selection.",
        f"- Optuna objective: 5-fold stratified CV mean log-loss on a "
        f"{config['tuning'].get('search_rows'):,}-row stratified training subsample.",
        f"- Selected single: **{selected['single']}**; selected ensemble: "
        f"**{selected['ensemble']}**; overall: **{selected['overall']}**.",
        "",
        "## Metrics",
        "",
        "### Single models and calibrated variants",
        "",
        table(
            single_table,
            [
                "model",
                "calibrated",
                "features",
                "val_top1",
                "test_top1",
                "test_top3",
                "test_macro_f1",
                "test_log_loss",
                "test_ece",
                "train_seconds",
                "inference_ms_per_row",
                "artifact_mb",
            ],
        ),
        "",
        "### Ensembles and saved final refits",
        "",
        table(
            ensemble_table,
            [
                "model",
                "kind",
                "features",
                "val_top1",
                "test_top1",
                "test_top3",
                "test_macro_f1",
                "test_log_loss",
                "test_ece",
                "train_seconds",
                "inference_ms_per_row",
                "artifact_mb",
            ],
        ),
        "",
        "## Calibration comparison",
        "",
    ]
    calibration_rows = display[
        display["family"].isin(["svm", "random_forest"])
    ]
    lines.append(
        table(
            calibration_rows,
            [
                "model",
                "test_top1",
                "test_macro_f1",
                "test_log_loss",
                "test_ece",
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Robustness of the saved overall model",
            "",
            table(
                robustness,
                [
                    "condition",
                    "level",
                    "detail",
                    "top1",
                    "top3",
                    "macro_f1",
                    "log_loss",
                    "ece",
                    "top1_delta",
                    "log_loss_delta",
                ],
            ),
            "",
            "## Original Kaggle 22-crop subset",
            "",
            f"- Selected family: **{kaggle['display_name']}**, feature set "
            f"`{kaggle['feature_set']}`.",
            f"- K-only rows: {kaggle['rows']:,}; 80/20 split: "
            f"{kaggle['train_rows']:,} train / {kaggle['test_rows']:,} test.",
            f"- K-only 22-class test: top-1 **{kaggle['test_metrics']['top1']:.4f}**, "
            f"top-3 **{kaggle['test_metrics']['top3']:.4f}**, macro-F1 "
            f"**{kaggle['test_metrics']['macro_f1']:.4f}**, log-loss "
            f"**{kaggle['test_metrics']['log_loss']:.4f}**, ECE "
            f"**{kaggle['test_metrics']['ece']:.4f}**.",
            f"- Old app 80/20 Random Forest accuracy: "
            f"**{kaggle['legacy_80_20_test_accuracy']['Random Forest']:.4f}**.",
            "",
            "## Figures",
            "",
        ]
    )
    for label, path in figures.items():
        lines.append(f"- {label}: `{path}`")
    lines.extend(
        [
            "",
            "## Honesty note",
            "",
            note,
            "",
        ]
    )
    return "\n".join(lines)


def _honesty_note() -> str:
    return (
        "**What these numbers prove.** The pipeline is a reproducible, leakage-free "
        "68-class benchmark: the split is stratified, hyperparameter search and "
        "calibration comparison use only training/validation data, the test set is "
        "used once for the headline comparison after selection, and every model is "
        "a sklearn-compatible estimator with `predict_proba`. The later figures "
        "and robustness diagnostics apply the already-frozen selected model to the "
        "same test rows; they are descriptive and never feed back into selection. "
        "The tables show which family and feature set performed "
        "best on this specific `core.parquet` construction, and the calibration "
        "columns distinguish ranking quality from probability quality.\n\n"
        "**What they do not prove.** B contributes 57,000 of 59,200 rows with "
        "1,000 rows per crop (cowpea 2,000), which strongly suggests a synthetic "
        "or benchmark generator rather than field observations. The optional "
        "`soil_type`, `season` and `water_source` fields are almost crop-specific "
        "in B: the median crop has one season, two soil types and two water "
        "sources, and the 56 B crops share only 62 distinct combinations. A model "
        "that receives those fields can largely recover crop identity from "
        "categorical bookkeeping, which explains the high 68-class accuracy when "
        "the optional set is selected; that is a benchmark artifact, not evidence "
        "that a farmer's soil/season/water inputs predict the crop this accurately. "
        "The numeric-only path is the more conservative signal, and the K-only "
        "comparison must use it because K has no optional fields at all. Rainfall "
        "is absent for every B row and is median-imputed from K inside the "
        "pipeline, so the model cannot claim site rainfall for B. The old app's "
        "~99.5% figure is an easier 22-crop K-only split; the 68-class numbers are "
        "a different task and are not a regression. C economics and D district "
        "context are deliberately outside Stage 1. These metrics are not field "
        "accuracy, not causal evidence, and not a recommendation to plant a crop. "
        "The saved model is a benchmark artifact pending independent agronomic "
        "validation."
    )


def run_training(
    config_path: str | Path = CONFIG_PATH,
    *,
    fresh: bool = False,
) -> dict[str, Any]:
    """Execute the full Phase 4 pipeline and write reports/artifacts."""
    configure_session()
    config = load_config(config_path)
    config["_train_rows"] = 0
    config["_train_val_rows"] = 0
    core = load_core_data(config)
    train, validation, test = make_splits(core, config)
    config["_train_rows"] = int(len(train))
    config["_train_val_rows"] = int(len(train) + len(validation))
    X_train, y_train = _xy(train)
    X_val, y_val = _xy(validation)
    X_test, y_test = _xy(test)
    test_source = test["source"].copy()
    search = search_sample(train, config)
    X_search, y_search = _xy(search)
    LOGGER.info(
        "Split rows: train=%d validation=%d test=%d search=%d",
        len(train),
        len(validation),
        len(test),
        len(search),
    )

    recipes: dict[str, dict[str, Any]] = {}
    model_keys = list(config.get("models", MODEL_KEYS))
    for model_key in model_keys:
        recipes[model_key] = tune_model(
            model_key, X_search, y_search, config, fresh=fresh
        )

    singles: list[Candidate] = []
    for model_key in model_keys:
        singles.extend(
            fit_base_and_calibrated(
                model_key,
                recipes[model_key],
                X_train,
                y_train,
                X_val,
                y_val,
                config,
                fresh=fresh,
            )
        )
    ensembles = build_ensembles(
        singles, X_train, y_train, X_val, y_val, config
    )
    all_candidates = singles + ensembles
    best_single, best_ensemble, best_overall = select_best(singles, ensembles)
    config["_best_overall"] = best_overall
    LOGGER.info(
        "Selected single=%s (val log_loss=%.4f), ensemble=%s (val log_loss=%.4f), overall=%s",
        best_single.name,
        best_single.val_metrics["log_loss"],
        best_ensemble.name,
        best_ensemble.val_metrics["log_loss"],
        best_overall,
    )

    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    final_single_estimator, final_single_seconds = refit_on_train_val(
        best_single, X_train_val, y_train_val
    )
    final_ensemble_estimator, final_ensemble_seconds = refit_on_train_val(
        best_ensemble, X_train_val, y_train_val
    )

    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    single_bundle = _bundle(
        kind="single",
        candidate=best_single,
        estimator=final_single_estimator,
        trained_on="train+validation",
        config=config,
    )
    ensemble_bundle = _bundle(
        kind="ensemble",
        candidate=best_ensemble,
        estimator=final_ensemble_estimator,
        trained_on="train+validation",
        config=config,
    )
    single_path, single_size = save_bundle(single_bundle, models_dir)
    ensemble_path, ensemble_size = save_bundle(ensemble_bundle, models_dir)
    LOGGER.info(
        "Saved %s (%.1f MB) and %s (%.1f MB)",
        single_path,
        single_size,
        ensemble_path,
        ensemble_size,
    )

    reports_dir = PROJECT_ROOT / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_frame, test_details, test_classes, test_probabilities = (
        _evaluate_test_block(
            all_candidates=all_candidates,
            final_single=best_single,
            final_single_estimator=final_single_estimator,
            final_single_seconds=final_single_seconds,
            final_ensemble=best_ensemble,
            final_ensemble_estimator=final_ensemble_estimator,
            final_ensemble_seconds=final_ensemble_seconds,
            X_test=X_test,
            y_test=y_test,
            test_source=test_source,
            config=config,
            saved_sizes={"single": single_size, "ensemble": ensemble_size},
        )
    )

    final_estimator = (
        final_ensemble_estimator
        if best_overall == "ensemble"
        else final_single_estimator
    )
    figures = _plot_figures(
        final_estimator=final_estimator,
        X_test=X_test,
        y_test=y_test,
        best_single=best_single,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        candidates=all_candidates,
        config=config,
        reports_dir=reports_dir,
        test_classes=test_classes,
        test_probabilities=test_probabilities,
    )
    importance_order = list(figures.pop("_importance_order", []))

    robust_frame = run_robustness(
        final_estimator, X_test, y_test, importance_order, config
    )
    kaggle = kaggle_subset_evaluation(
        core,
        best_single,
        test_details["final_single_on_k_test_rows"],
        config,
    )

    metrics_csv = PROJECT_ROOT / config["paths"]["metrics_csv"]
    robustness_csv = PROJECT_ROOT / config["paths"]["robustness_csv"]
    kaggle_json = PROJECT_ROOT / config["paths"]["kaggle_json"]
    metrics_frame.to_csv(metrics_csv, index=False)
    robust_frame.to_csv(robustness_csv, index=False)
    kaggle_json.write_text(
        json.dumps(_jsonable(kaggle), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    note = _honesty_note()
    markdown = _metrics_markdown(
        metrics_frame,
        robust_frame,
        kaggle,
        config,
        figures,
        {
            "single": best_single.display_name,
            "ensemble": best_ensemble.display_name,
            "overall": best_overall,
        },
        {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        note,
    )
    metrics_md = PROJECT_ROOT / config["paths"]["metrics_md"]
    metrics_md.write_text(markdown + "\n", encoding="utf-8")

    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    selected_summary = {
        "best_single": best_single.summary(),
        "best_ensemble": best_ensemble.summary(),
        "best_overall": best_overall,
        "test_evaluated_once": True,
    }
    card["core_suitability"] = {
        "model_family": "agrovision_core_suitability_v1",
        "generated_at_utc": _utc_timestamp(),
        "dataset": {
            "file": "data/processed/core.parquet",
            "rows": int(len(core)),
            "crops": int(core[TARGET].nunique()),
            "numeric_features": list(config["features"]["numeric"]),
            "optional_features": list(config["features"]["optional"]),
            "target": TARGET,
        },
        "split": {
            "train_fraction": float(config["split"]["train_fraction"]),
            "validation_fraction": float(config["split"]["validation_fraction"]),
            "test_fraction": float(config["split"]["test_fraction"]),
            "random_state": int(config["seed"]),
            "training_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "testing_rows": int(len(test)),
        },
        "tuning": {
            "objective": "stratified 5-fold CV log-loss",
            "default_trials": int(config["tuning"]["default_trials"]),
            "per_model_trials": dict(config["tuning"]["trials"]),
            "search_rows": int(config["tuning"].get("search_rows", len(train))),
            "search_is_subset_of_training": bool(
                int(config["tuning"].get("search_rows", len(train))) < len(train)
            ),
        },
        "selection": {
            "metric": "validation log-loss",
            "best_single": best_single.summary(),
            "best_ensemble": best_ensemble.summary(),
            "best_overall": best_overall,
        },
        "artifacts": {
            "single": {
                "path": _rel_posix(single_path),
                "size_mb": round(float(single_size), 3),
            },
            "ensemble": {
                "path": _rel_posix(ensemble_path),
                "size_mb": round(float(ensemble_size), 3),
            },
        },
        "metrics": {
            "csv": _rel_posix(metrics_csv),
            "report": _rel_posix(metrics_md),
            "robustness_csv": _rel_posix(robustness_csv),
            "kaggle_subset_json": _rel_posix(kaggle_json),
        },
        "figures": figures,
        "robustness": _jsonable(robust_frame.to_dict(orient="records")),
        "kaggle_subset": _jsonable(kaggle),
        "best_overall": best_overall,
        "test_evaluated_once": True,
        "honesty_note": note,
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": _package_version("scikit-learn"),
            "lightgbm": _package_version("lightgbm"),
            "xgboost": _package_version("xgboost"),
            "optuna": _package_version("optuna"),
            "shap": _package_version("shap"),
            "matplotlib": _package_version("matplotlib"),
            "pandas": _package_version("pandas"),
            "numpy": _package_version("numpy"),
            "pyarrow": _package_version("pyarrow"),
        },
        "selected_summary": selected_summary,
    }
    MODEL_CARD_PATH.write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    metrics_payload = {
        "generated_at_utc": _utc_timestamp(),
        "test_evaluated_once": True,
        "config": _jsonable(config),
        "split": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "search": int(len(search)),
            "seed": int(config["seed"]),
        },
        "selected": selected_summary,
        "candidates": [candidate.summary() for candidate in all_candidates],
        "metrics": _jsonable(metrics_frame.to_dict(orient="records")),
        "robustness": _jsonable(robust_frame.to_dict(orient="records")),
        "kaggle_subset": _jsonable(kaggle),
        "figures": figures,
        "test_details": _jsonable(test_details),
        "honesty_note": note,
        "artifact_hashes": {
            "single": _sha256(single_path),
            "ensemble": _sha256(ensemble_path),
        },
    }
    metrics_json = PROJECT_ROOT / config["paths"]["metrics_json"]
    metrics_json.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Wrote %s, %s and %s", metrics_csv, metrics_md, metrics_json)
    return {
        "metrics": metrics_frame,
        "robustness": robust_frame,
        "kaggle": kaggle,
        "best_single": best_single,
        "best_ensemble": best_ensemble,
        "best_overall": best_overall,
        "figures": figures,
        "model_card": card,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"
