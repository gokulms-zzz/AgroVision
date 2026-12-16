"""Train and report the Phase 5 Stage 2 district-context prior.

The only honest evaluations are (a) GroupKFold with whole districts held out and
(b) a strict early/late temporal split.  No random row split is used.  Model
selection uses grouped out-of-fold log-loss; the temporal test years are
reported once and never drive selection.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.models.context_pipeline import (
    cross_validate_baseline,
    cross_validate_grouped,
    evaluate_aligned,
    fit_and_evaluate_temporal,
    fit_and_evaluate_temporal_baseline,
    load_context_training_frame,
)
from src.models.context_schema import (
    CONTEXT_CATEGORICAL_FEATURES,
    CONTEXT_FEATURES,
    CONTEXT_NUMERIC_FEATURES,
    DISPLAY_NAMES,
    FORBIDDEN_CONTEXT_FEATURES,
    GROUP_KEY,
    MODEL_KEYS,
    PROJECT_ROOT,
    RANDOM_STATE,
    RARE_LABEL,
    TARGET,
    YEAR_COLUMN,
    validate_context_features,
)

LOGGER = logging.getLogger("agrovision.context_training")

CONTEXT_HONESTY_NOTE = (
    "This is a district-panel model of the recorded dominant crop, not a field "
    "trial and not evidence of the best crop to plant. D's dominant_crop is an "
    "aggregate of district area shares; Phase 3 deliberately removed it from "
    "context.parquet, and Phase 5 joins it only as the supervised label. The "
    "model receives physical context (coordinates, elevation, all 0-5/0-30 cm "
    "soil columns, seasonal and annual climate, season) and never receives the "
    "district key, year, state/district names, dominant share, yield or area. "
    "Unseen-district scores come from GroupKFold and the temporal scores come "
    "from training on 1997-2010 and testing once on 2011-2015; no random row "
    "split was used. The temporal test years do not participate in selection. "
    "Crops with fewer than 30 rows are grouped into Other to keep a stable label "
    "space. The baseline is the most common training crop for the same "
    "district+season, falling back to that season's mode for unseen districts "
    "and then to the global mode. These metrics measure agreement with recorded "
    "district cropping patterns and can be confounded by reporting practice, "
    "irrigation and market access. Stage 3 economics is synthetic and relative "
    "only; no absolute currency value is exported."
)

LIBRARY_VERSIONS = {
    "python": __import__("platform").python_version(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scikit-learn": sklearn.__version__,
    "joblib": joblib.__version__,
}


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Phase 5 configuration must be a mapping")
    return config


def _metric_row(
    protocol: str,
    candidate: str,
    result: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    *,
    family: str,
    n_folds: int,
    notes: str,
) -> dict[str, Any]:
    row = {
        "protocol": protocol,
        "candidate": candidate,
        "display_name": DISPLAY_NAMES.get(candidate, candidate),
        "family": family,
        "n_folds": int(n_folds),
        "rows": int(result["rows"]),
        "top1": float(result["top1"]),
        "top3": float(result["top3"]),
        "macro_f1": float(result["macro_f1"]),
        "log_loss": float(result["log_loss"]),
        "ece": float(result["ece"]),
        "unseen_true_rows": int(result.get("unseen_true_rows", 0)),
        "baseline_top1": float(baseline["top1"]) if baseline else None,
        "baseline_top3": float(baseline["top3"]) if baseline else None,
        "baseline_macro_f1": (
            float(baseline["macro_f1"]) if baseline else None
        ),
        "baseline_log_loss": float(baseline["log_loss"]) if baseline else None,
        "baseline_ece": float(baseline["ece"]) if baseline else None,
        "top1_delta_vs_baseline": (
            float(result["top1"] - baseline["top1"]) if baseline else 0.0
        ),
        "log_loss_delta_vs_baseline": (
            float(result["log_loss"] - baseline["log_loss"]) if baseline else 0.0
        ),
        "notes": notes,
    }
    return row


def _markdown_table(rows: list[dict[str, Any]], selected: str) -> str:
    header = (
        "| candidate | top-1 | top-3 | macro-F1 | log-loss | ECE | "
        "Δ top-1 vs baseline | Δ log-loss vs baseline |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    lines: list[str] = []
    for row in rows:
        name = str(row["display_name"])
        if row["candidate"] == selected:
            name = f"**{name}**"
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{row['top1']:.4f}",
                    f"{row['top3']:.4f}",
                    f"{row['macro_f1']:.4f}",
                    f"{row['log_loss']:.4f}",
                    f"{row['ece']:.4f}",
                    f"{row['top1_delta_vs_baseline']:+.4f}",
                    f"{row['log_loss_delta_vs_baseline']:+.4f}",
                ]
            )
            + " |"
        )
    return header + "\n".join(lines)


def _update_model_card(section: dict[str, Any], path: Path) -> None:
    card = json.loads(path.read_text(encoding="utf-8"))
    card["context_prior"] = section
    path.write_text(
        json.dumps(_jsonable(card), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_context_training(
    config_path: str | Path,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Run Stage 2 training, evaluation, reporting and artifact saving."""
    config = load_config(config_path)
    seed = int(config.get("seed", RANDOM_STATE))
    paths = config["paths"]
    context_config = config["context"]
    validate_context_features()

    LOGGER.info("Loading context features and canonical D labels")
    frame, label_policy = load_context_training_frame(
        paths["context"],
        paths["context_targets_raw"],
        rare_crop_min_rows=int(context_config["rare_crop_min_rows"]),
        rare_label=str(context_config["rare_label"]),
    )
    labels = sorted(frame[TARGET].astype(str).unique().tolist())
    if RARE_LABEL not in labels:
        raise ValueError(
            f"Rare label {RARE_LABEL!r} is missing from the grouped label space"
        )
    LOGGER.info(
        "Context rows=%d districts=%d classes=%d (rare crops=%d)",
        len(frame),
        frame[GROUP_KEY].nunique(),
        len(labels),
        len(label_policy["rare_crops"]),
    )

    folds = int(context_config["cv_folds"])
    model_config = {
        "lightgbm": context_config.get("lightgbm", {}),
        "random_forest": context_config.get("random_forest", {}),
        "logistic_regression": context_config.get("logistic_regression", {}),
    }

    LOGGER.info("GroupKFold by %s: %d folds", GROUP_KEY, folds)
    start = time.perf_counter()
    baseline_oof, baseline_folds = cross_validate_baseline(
        frame, labels=labels, folds=folds
    )
    baseline_group = evaluate_aligned(
        frame[TARGET].astype(str), baseline_oof, labels, labels
    )
    group_results: dict[str, Any] = {
        "baseline": {
            **baseline_group.as_dict(),
            "per_fold": baseline_folds,
        }
    }
    group_oof: dict[str, np.ndarray] = {}
    for model_key in MODEL_KEYS:
        LOGGER.info("GroupKFold model: %s", model_key)
        oof, per_fold = cross_validate_grouped(
            frame,
            model_key,
            labels=labels,
            folds=folds,
            seed=seed,
            config=model_config,
        )
        result = evaluate_aligned(
            frame[TARGET].astype(str), oof, labels, labels
        )
        group_oof[model_key] = oof
        group_results[model_key] = {
            **result.as_dict(),
            "per_fold": per_fold,
        }
        LOGGER.info(
            "  %-22s top1=%.4f top3=%.4f macro_f1=%.4f log_loss=%.4f",
            model_key,
            result.top1,
            result.top3,
            result.macro_f1,
            result.log_loss,
        )
    group_seconds = time.perf_counter() - start

    LOGGER.info("Temporal split: train through 2010, test 2011-2015")
    temporal_results: dict[str, Any] = {}
    train_end = int(context_config["temporal_train_end"])
    test_start = int(context_config["temporal_test_start"])
    start = time.perf_counter()
    _, temporal_baseline, temporal_details = fit_and_evaluate_temporal_baseline(
        frame, labels=labels, train_end=train_end, test_start=test_start
    )
    temporal_results["baseline"] = {
        **temporal_baseline.as_dict(),
        **temporal_details,
    }
    for model_key in MODEL_KEYS:
        LOGGER.info("Temporal model: %s", model_key)
        _, result, details = fit_and_evaluate_temporal(
            frame,
            model_key,
            labels=labels,
            train_end=train_end,
            test_start=test_start,
            seed=seed,
            config=model_config,
        )
        temporal_results[model_key] = {**result.as_dict(), **details}
        LOGGER.info(
            "  %-22s top1=%.4f top3=%.4f macro_f1=%.4f log_loss=%.4f",
            model_key,
            result.top1,
            result.top3,
            result.macro_f1,
            result.log_loss,
        )
    temporal_seconds = time.perf_counter() - start

    selection_metric = str(context_config.get("selection_metric", "log_loss"))
    if selection_metric != "log_loss":
        raise ValueError("Stage 2 selection is defined on log-loss")
    selected_model = min(
        MODEL_KEYS, key=lambda key: group_results[key][selection_metric]
    )
    baseline_group_metrics = group_results["baseline"]
    selected_group = group_results[selected_model]
    selected_temporal = temporal_results[selected_model]
    LOGGER.info(
        "Selected %s (group CV log_loss=%.4f, baseline=%.4f)",
        selected_model,
        selected_group["log_loss"],
        baseline_group_metrics["log_loss"],
    )

    LOGGER.info("Refitting selected model on all labelled rows")
    from src.models.context_pipeline import build_estimator

    start = time.perf_counter()
    final_model = build_estimator(selected_model, seed=seed, config=model_config)
    final_model.fit(frame[CONTEXT_FEATURES], frame[TARGET].astype(str))
    final_fit_seconds = time.perf_counter() - start
    final_classes = [str(label) for label in getattr(final_model, "classes_", [])]
    if set(final_classes) != set(labels):
        raise ValueError(
            "Final estimator classes do not match the grouped label space"
        )

    metrics_rows: list[dict[str, Any]] = []
    group_baseline = {
        key: baseline_group_metrics[key]
        for key in ("top1", "top3", "macro_f1", "log_loss", "ece")
    }
    metrics_rows.append(
        _metric_row(
            "group_kfold_unseen_districts",
            "baseline",
            baseline_group_metrics,
            None,
            family="baseline_district_season_mode",
            n_folds=folds,
            notes="OOF rows; unseen-district fallback to season/global mode",
        )
    )
    for model_key in MODEL_KEYS:
        metrics_rows.append(
            _metric_row(
                "group_kfold_unseen_districts",
                model_key,
                group_results[model_key],
                group_baseline,
                family=model_key,
                n_folds=folds,
                notes="OOF predictions; all districts in each test fold are unseen",
            )
        )

    temporal_baseline_metrics = {
        key: temporal_results["baseline"][key]
        for key in ("top1", "top3", "macro_f1", "log_loss", "ece")
    }
    metrics_rows.append(
        _metric_row(
            "temporal_2011_2015",
            "baseline",
            temporal_results["baseline"],
            None,
            family="baseline_district_season_mode",
            n_folds=1,
            notes="Trained 1997-2010; evaluated once on 2011-2015",
        )
    )
    for model_key in MODEL_KEYS:
        metrics_rows.append(
            _metric_row(
                "temporal_2011_2015",
                model_key,
                temporal_results[model_key],
                temporal_baseline_metrics,
                family=model_key,
                n_folds=1,
                notes="Trained 1997-2010; evaluated once on 2011-2015",
            )
        )
    metrics = pd.DataFrame(metrics_rows)

    artifact_path = PROJECT_ROOT / paths["context_model"]
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_size_mb = 0.0
    if write:
        bundle = {
            "artifact_type": "context_prior",
            "model_family": "agrovision_context_prior_v1",
            "generated_at_utc": _utc_timestamp(),
            "estimator": final_model,
            "model_key": selected_model,
            "display_name": DISPLAY_NAMES[selected_model],
            "classes": labels,
            "feature_columns": CONTEXT_FEATURES,
            "numeric_features": CONTEXT_NUMERIC_FEATURES,
            "categorical_features": CONTEXT_CATEGORICAL_FEATURES,
            "target": TARGET,
            "group_key": GROUP_KEY,
            "random_state": seed,
            "training_rows": int(len(frame)),
            "trained_on": "all labelled context rows",
            "dataset": {
                "context_file": "data/processed/context.parquet",
                "target_join_file": "india_district_crop_dataset_1997_2015.csv",
                "rows": int(len(frame)),
                "districts": int(frame[GROUP_KEY].nunique()),
                "years": [
                    int(frame[YEAR_COLUMN].min()),
                    int(frame[YEAR_COLUMN].max()),
                ],
                "seasons": sorted(frame["season"].astype(str).unique().tolist()),
            },
            "label_policy": _jsonable(label_policy),
            "selection": {
                "protocol": "group_kfold_unseen_districts",
                "metric": "log_loss",
                "selected_model": selected_model,
                "temporal_test_used_for_selection": False,
                "random_row_split_used": False,
            },
            "group_kfold": _jsonable(group_results),
            "temporal_2011_2015": _jsonable(temporal_results),
            "baseline_protocol": {
                "definition": (
                    "most common crop in the same district+season in training; "
                    "unseen district falls back to season mode, then global mode"
                ),
                "smoothing": 0.5,
            },
            "final_fit_seconds": round(final_fit_seconds, 3),
            "honesty_note": CONTEXT_HONESTY_NOTE,
            "library_versions": LIBRARY_VERSIONS,
        }
        joblib.dump(bundle, artifact_path, compress=3)
        artifact_size_mb = artifact_path.stat().st_size / 1_000_000.0
        LOGGER.info(
            "Saved %s (%.1f MB)", artifact_path, artifact_size_mb
        )

    report_payload = {
        "generated_at_utc": _utc_timestamp(),
        "random_row_split_used": False,
        "temporal_test_used_for_selection": False,
        "dataset": {
            "context_file": "data/processed/context.parquet",
            "target_join_file": "india_district_crop_dataset_1997_2015.csv",
            "rows": int(len(frame)),
            "districts": int(frame[GROUP_KEY].nunique()),
            "years": [
                int(frame[YEAR_COLUMN].min()),
                int(frame[YEAR_COLUMN].max()),
            ],
            "classes": labels,
        },
        "features": {
            "numeric": CONTEXT_NUMERIC_FEATURES,
            "categorical": CONTEXT_CATEGORICAL_FEATURES,
            "forbidden": sorted(FORBIDDEN_CONTEXT_FEATURES),
        },
        "label_policy": label_policy,
        "protocols": {
            "group_kfold_unseen_districts": {
                "definition": (
                    "5-fold GroupKFold by district_key; every row is scored by a "
                    "model that saw none of that district's rows"
                ),
                "folds": folds,
                "seconds": round(group_seconds, 3),
                "results": _jsonable(group_results),
            },
            "temporal_2011_2015": {
                "definition": (
                    "train crop_year <= 2010; evaluate once on crop_year >= 2011"
                ),
                "seconds": round(temporal_seconds, 3),
                "results": _jsonable(temporal_results),
            },
        },
        "selection": {
            "protocol": "group_kfold_unseen_districts",
            "metric": "log_loss",
            "selected_model": selected_model,
            "temporal_test_used_for_selection": False,
        },
        "final_fit": {
            "trained_on": "all labelled context rows",
            "rows": int(len(frame)),
            "seconds": round(final_fit_seconds, 3),
        },
        "artifact": {
            "path": artifact_path.relative_to(PROJECT_ROOT).as_posix(),
            "size_mb": round(artifact_size_mb, 3),
        },
        "honesty_note": CONTEXT_HONESTY_NOTE,
        "library_versions": LIBRARY_VERSIONS,
        "metrics": _jsonable(metrics_rows),
    }

    if write:
        csv_path = PROJECT_ROOT / paths["context_metrics_csv"]
        json_path = PROJECT_ROOT / paths["context_metrics_json"]
        md_path = PROJECT_ROOT / paths["context_metrics_md"]
        for path in (csv_path, json_path, md_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(csv_path, index=False)
        json_path.write_text(
            json.dumps(_jsonable(report_payload), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        group_rows = [
            row
            for row in metrics_rows
            if row["protocol"] == "group_kfold_unseen_districts"
        ]
        temporal_rows = [
            row for row in metrics_rows if row["protocol"] == "temporal_2011_2015"
        ]
        markdown = f"""# Phase 5 Stage 2 context-prior metrics

Generated: {report_payload['generated_at_utc']}

## Setup

- Dataset: `data/processed/context.parquet`, {len(frame):,} district-year-season rows, {frame[GROUP_KEY].nunique()} districts, {int(frame[YEAR_COLUMN].min())}-{int(frame[YEAR_COLUMN].max())}.
- Target: canonical `dominant_crop` from raw D. `context.parquet` intentionally has no crop outcome; the label is joined only for supervision.
- Features: latitude, longitude, elevation, all 0-5 cm and 0-30 cm soil columns, seasonal and annual climate, and season (one-hot). No district/state identifier, year, area, share or yield is an input.
- Rare labels: crops with fewer than {label_policy['min_rows']} rows are grouped into `{label_policy['rare_label']}` ({len(label_policy['rare_crops'])} crops, {label_policy['rows_grouped_into_rare_label']} rows). Final label space: {len(labels)} classes.
- Split (a): 5-fold GroupKFold by `district_key`. Every test row belongs to a district absent from its training fold.
- Split (b): train 1997-2010 ({temporal_results['baseline']['train_rows']:,} rows), test 2011-2015 ({temporal_results['baseline']['test_rows']:,} rows). No random row split is used anywhere.
- Baseline: most common training crop for the same district+season; unseen districts fall back to that season's mode, then the global mode.
- Selection: grouped out-of-fold log-loss only. The temporal test years were not used to select the model.

## Metrics

### Unseen districts - GroupKFold

{_markdown_table(group_rows, selected_model)}

Rows in this table are out-of-fold predictions over all {len(frame):,} rows. The baseline has no learned physical features; it is a district+season frequency prior.

### Temporal holdout - 2011-2015

{_markdown_table(temporal_rows, selected_model)}

The temporal table is a one-shot stress test: each model was trained only on 1997-2010. The saved artifact is refit on all labelled rows and is not the temporal model.

## Baseline comparison

- Grouped CV: selected **{DISPLAY_NAMES[selected_model]}** top-1 {selected_group['top1']:.4f} vs baseline {baseline_group_metrics['top1']:.4f} ({selected_group['top1'] - baseline_group_metrics['top1']:+.4f}); log-loss {selected_group['log_loss']:.4f} vs {baseline_group_metrics['log_loss']:.4f} ({selected_group['log_loss'] - baseline_group_metrics['log_loss']:+.4f}).
- Temporal: selected **{DISPLAY_NAMES[selected_model]}** top-1 {selected_temporal['top1']:.4f} vs baseline {temporal_results['baseline']['top1']:.4f} ({selected_temporal['top1'] - temporal_results['baseline']['top1']:+.4f}); log-loss {selected_temporal['log_loss']:.4f} vs {temporal_results['baseline']['log_loss']:.4f} ({selected_temporal['log_loss'] - temporal_results['baseline']['log_loss']:+.4f}).

## Artifact

- `{report_payload['artifact']['path']}` ({artifact_size_mb:.1f} MB), trained on all {len(frame):,} labelled rows.
- Model card section: `context_prior`.

## Honesty note

{CONTEXT_HONESTY_NOTE}
"""
        md_path.write_text(markdown, encoding="utf-8")

        card_section = {
            "model_family": "agrovision_context_prior_v1",
            "generated_at_utc": report_payload["generated_at_utc"],
            "dataset": {
                "context_file": "data/processed/context.parquet",
                "target_join_file": "india_district_crop_dataset_1997_2015.csv",
                "rows": int(len(frame)),
                "districts": int(frame[GROUP_KEY].nunique()),
                "years": [
                    int(frame[YEAR_COLUMN].min()),
                    int(frame[YEAR_COLUMN].max()),
                ],
                "target": TARGET,
                "numeric_features": CONTEXT_NUMERIC_FEATURES,
                "categorical_features": CONTEXT_CATEGORICAL_FEATURES,
                "target_note": (
                    "context.parquet excludes dominant_crop by Phase 3 contract; "
                    "Phase 5 joins it from raw D only as the supervised label"
                ),
            },
            "label_policy": _jsonable(label_policy),
            "splits": {
                "group_kfold_unseen_districts": {
                    "folds": folds,
                    "random_row_split": False,
                },
                "temporal": {
                    "train_end": train_end,
                    "test_start": test_start,
                    "train_rows": temporal_results["baseline"]["train_rows"],
                    "test_rows": temporal_results["baseline"]["test_rows"],
                    "random_row_split": False,
                },
            },
            "selection": report_payload["selection"],
            "metrics": {
                "group_kfold_unseen_districts": {
                    "baseline": group_baseline,
                    "selected": {
                        key: selected_group[key]
                        for key in (
                            "top1",
                            "top3",
                            "macro_f1",
                            "log_loss",
                            "ece",
                        )
                    },
                },
                "temporal_2011_2015": {
                    "baseline": temporal_baseline_metrics,
                    "selected": {
                        key: selected_temporal[key]
                        for key in (
                            "top1",
                            "top3",
                            "macro_f1",
                            "log_loss",
                            "ece",
                        )
                    },
                },
            },
            "artifacts": {
                "context_model": {
                    "path": report_payload["artifact"]["path"],
                    "size_mb": round(artifact_size_mb, 3),
                }
            },
            "random_row_split_used": False,
            "temporal_test_used_for_selection": False,
            "honesty_note": CONTEXT_HONESTY_NOTE,
            "library_versions": LIBRARY_VERSIONS,
        }
        _update_model_card(card_section, PROJECT_ROOT / paths["model_card"])

    return {
        "metrics": metrics,
        "selected_model": selected_model,
        "group_results": group_results,
        "temporal_results": temporal_results,
        "labels": labels,
        "label_policy": label_policy,
        "artifact_size_mb": artifact_size_mb,
        "report": report_payload,
    }
