"""Build Stage 3 relative economics and optionally test a yield regressor.

The economics table is deliberately relative-only.  C's absolute profit figures
are synthetic (median margins near 99.6%) and some profit identities are
inconsistent, so no rupee value, cost, revenue or margin is exported.  The
consumer-facing output is ``Indicative profit: High/Medium/Low``.

The optional LightGBM yield regressor is evaluated with GroupKFold by district
on yield normalised within crop.  It is kept only if out-of-fold R2 clears a
pre-registered usefulness gate; otherwise the report records that it was
dropped.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data.build import normalise_season
from src.models.econ_schema import (
    DEFAULT_NEUTRAL_PERCENTILE,
    DEFAULT_PROFIT_HIGH,
    DEFAULT_PROFIT_LOW,
    DEFAULT_RISK_HIGH,
    DEFAULT_RISK_LOW,
    DEFAULT_SMALL_SAMPLE_ROWS,
    ECON_TABLE_FILENAME,
    INDICATIVE_BANDS,
    PROJECT_ROOT,
    YIELD_MODEL_FILENAME,
)
from src.models.econ_table import (
    build_econ_table,
    save_econ_table,
    table_summary,
)

LOGGER = logging.getLogger("agrovision.econ_training")

ECON_HONESTY_NOTE = (
    "Stage 3 is a relative-economics layer, not a farm budget. C is synthetic: "
    "median profit margins are about 99.6%, implied price units are ambiguous, "
    "and some profit identities are inconsistent. The table therefore stores "
    "only percentile ranks, sample counts and High/Medium/Low bands; it never "
    "stores or returns absolute rupee profit, revenue, cost or margin. Percentiles "
    "compare crops within the same state+season. Missing state rows fall back to "
    "all-India crop+season ranks, then to a neutral 0.5 percentile explicitly "
    "flagged no_data; the neutral value is a placeholder, not an estimate. A "
    "single-crop state+season group has no within-group comparison and is flagged. "
    "The optional yield regressor uses GroupKFold by district on yield z-scored "
    "within crop; it is reported with MAE and R2 and is dropped if its R2 does "
    "not clear the pre-registered gate. These outputs are not a recommendation "
    "to plant a crop and must not be presented as bankable returns or price "
    "forecasts."
)

LIBRARY_VERSIONS = {
    "python": platform.python_version(),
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


def _yield_pipeline(config: Mapping[str, Any]) -> Pipeline:
    categorical = ["crop", "state", "season"]
    numeric = ["crop_year", "month", "farm_size_ha"]
    preprocess = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median"))]
                ),
                numeric,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    from lightgbm import LGBMRegressor

    regressor = LGBMRegressor(
        n_estimators=int(config.get("n_estimators", 300)),
        learning_rate=float(config.get("learning_rate", 0.05)),
        num_leaves=int(config.get("num_leaves", 31)),
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    return Pipeline([("preprocess", preprocess), ("model", regressor)])


def evaluate_yield_regressor(
    econ_rows: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    write_artifact: bool,
    artifact_path: Path,
) -> dict[str, Any]:
    """GroupKFold yield-regression test on within-crop z-scores."""
    required = {
        "crop",
        "state",
        "season",
        "district",
        "crop_year",
        "month",
        "farm_size_ha",
        "yield_t_ha",
        "yield_comparable",
    }
    missing = sorted(required - set(econ_rows.columns))
    if missing:
        raise ValueError(f"econ_rows.parquet is missing columns: {missing}")

    rows = econ_rows.loc[
        econ_rows["yield_comparable"].fillna(False)
        & econ_rows["yield_t_ha"].notna()
    ].copy()
    rows["season"] = rows["season"].map(normalise_season)
    rows["district"] = rows["district"].astype(str)
    if rows.empty:
        return {
            "status": "dropped_weak_signal",
            "reason": "no comparable yield rows",
            "metrics": {},
        }

    crop_stats = (
        rows.groupby("crop")["yield_t_ha"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "crop_mean_yield", "std": "crop_std_yield"})
        .reset_index()
    )
    crop_stats["crop_std_yield"] = crop_stats["crop_std_yield"].replace(
        0.0, np.nan
    )
    rows = rows.merge(crop_stats, on="crop", how="left", validate="many_to_one")
    rows["yield_z"] = (
        rows["yield_t_ha"] - rows["crop_mean_yield"]
    ) / rows["crop_std_yield"]
    rows = rows.loc[rows["yield_z"].notna()].copy()
    rows["crop_std_yield"] = rows["crop_std_yield"].fillna(1.0)

    features = [
        "crop",
        "state",
        "season",
        "crop_year",
        "month",
        "farm_size_ha",
    ]
    X = rows[features]
    y = rows["yield_z"].astype(float)
    groups = rows["district"]
    folds = int(config.get("cv_folds", 5))
    splitter = GroupKFold(n_splits=folds)
    oof = np.zeros(len(rows), dtype=float)
    per_fold: list[dict[str, Any]] = []
    start = time.perf_counter()
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups), start=1
    ):
        model = _yield_pipeline(config)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = model.predict(X.iloc[test_idx])
        oof[test_idx] = predictions
        per_fold.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_districts": int(groups.iloc[train_idx].nunique()),
                "test_districts": int(groups.iloc[test_idx].nunique()),
                "mae_z": float(mean_absolute_error(y.iloc[test_idx], predictions)),
                "r2": float(r2_score(y.iloc[test_idx], predictions)),
            }
        )
    seconds = time.perf_counter() - start

    mae_z = float(mean_absolute_error(y, oof))
    r2 = float(r2_score(y, oof))
    rmse_z = float(np.sqrt(np.mean((y.to_numpy() - oof) ** 2)))
    baseline_mae_z = float(np.mean(np.abs(y.to_numpy())))
    raw_predictions = oof * rows["crop_std_yield"].to_numpy() + rows[
        "crop_mean_yield"
    ].to_numpy()
    raw_mae_t_ha = float(mean_absolute_error(rows["yield_t_ha"], raw_predictions))
    min_r2 = float(config.get("min_r2", 0.05))
    kept = bool(r2 >= min_r2)
    status = "kept" if kept else "dropped_weak_signal"
    reason = (
        f"out-of-fold R2 {r2:.4f} "
        + ("clears" if kept else "does not clear")
        + f" the pre-registered {min_r2:.2f} gate"
    )

    artifact = None
    if kept and write_artifact:
        final_model = _yield_pipeline(config)
        final_model.fit(X, y)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "artifact_type": "econ_yield_regressor",
            "model_family": "agrovision_econ_yield_v1",
            "generated_at_utc": _utc_timestamp(),
            "estimator": final_model,
            "features": features,
            "target": "yield z-score within crop",
            "crop_yield_stats": crop_stats.to_dict(orient="records"),
            "training_rows": int(len(rows)),
            "metrics": {
                "mae_z": mae_z,
                "r2": r2,
                "rmse_z": rmse_z,
                "baseline_mae_z": baseline_mae_z,
                "raw_mae_t_ha": raw_mae_t_ha,
            },
            "group_key": "district",
            "cv_folds": folds,
            "honesty_note": ECON_HONESTY_NOTE,
        }
        joblib.dump(bundle, artifact_path, compress=3)
        artifact = {
            "path": str(artifact_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "size_mb": round(artifact_path.stat().st_size / 1_000_000.0, 3),
        }
    elif not kept and write_artifact and artifact_path.exists():
        # Never leave a stale artifact that claims a weak model is usable.
        artifact_path.unlink()

    return {
        "status": status,
        "reason": reason,
        "target": "yield z-score within crop",
        "group_key": "district",
        "cv_folds": folds,
        "training_rows": int(len(rows)),
        "crops": int(rows["crop"].nunique()),
        "districts": int(rows["district"].nunique()),
        "seconds": round(seconds, 3),
        "metrics": {
            "mae_z": mae_z,
            "r2": r2,
            "rmse_z": rmse_z,
            "baseline_mae_z": baseline_mae_z,
            "raw_mae_t_ha": raw_mae_t_ha,
            "mae_improvement_vs_crop_mean": baseline_mae_z - mae_z,
        },
        "per_fold": per_fold,
        "artifact": artifact,
        "gate_min_r2": min_r2,
    }


def _update_model_card(section: dict[str, Any], path: Path) -> None:
    card = json.loads(path.read_text(encoding="utf-8"))
    card["relative_economics"] = section
    path.write_text(
        json.dumps(_jsonable(card), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_econ_training(
    config_path: str | Path,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Build Stage 3, test the optional yield model and write reports/card."""
    config = load_config(config_path)
    paths = config["paths"]
    econ_config = config.get("econ", {})
    yield_config = config.get("yield_model", {})

    LOGGER.info("Building relative-economics table")
    econ = pd.read_parquet(PROJECT_ROOT / paths["econ"])
    table = build_econ_table(
        econ,
        profit_high_threshold=float(
            econ_config.get("profit_high_threshold", DEFAULT_PROFIT_HIGH)
        ),
        profit_low_threshold=float(
            econ_config.get("profit_low_threshold", DEFAULT_PROFIT_LOW)
        ),
        risk_high_threshold=float(
            econ_config.get("risk_high_threshold", DEFAULT_RISK_HIGH)
        ),
        risk_low_threshold=float(
            econ_config.get("risk_low_threshold", DEFAULT_RISK_LOW)
        ),
        small_sample_rows=int(
            econ_config.get("small_sample_rows", DEFAULT_SMALL_SAMPLE_ROWS)
        ),
    )
    summary = table_summary(table)
    LOGGER.info(
        "Economics table: %d rows, %d crops, %d states, %d seasons",
        summary["rows"],
        summary["crops"],
        summary["states"],
        len(summary["seasons"]),
    )

    table_path = PROJECT_ROOT / paths["econ_table"]
    if write:
        save_econ_table(table, table_path)
    table_size_mb = (
        table_path.stat().st_size / 1_000_000.0 if table_path.exists() else 0.0
    )

    LOGGER.info("Evaluating optional yield regressor")
    econ_rows = pd.read_parquet(PROJECT_ROOT / paths["econ_rows"])
    yield_result = evaluate_yield_regressor(
        econ_rows,
        config=yield_config,
        write_artifact=write,
        artifact_path=PROJECT_ROOT / "models" / YIELD_MODEL_FILENAME,
    )
    LOGGER.info(
        "Yield model status=%s R2=%.4f MAE(z)=%.4f",
        yield_result["status"],
        yield_result["metrics"].get("r2", float("nan")),
        yield_result["metrics"].get("mae_z", float("nan")),
    )

    report_payload = {
        "generated_at_utc": _utc_timestamp(),
        "table": {
            "path": str(table_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "size_mb": round(table_size_mb, 3),
            "summary": summary,
            "percentiles": {
                "profit": "within state+season; all-India fallback ranks season medians",
                "risk": "within state+season; higher means riskier",
                "range": [0.0, 100.0],
            },
            "bands": {
                "profit": {
                    "High": f">= {float(econ_config.get('profit_high_threshold', DEFAULT_PROFIT_HIGH)):.4f}",
                    "Medium": "between thresholds",
                    "Low": f"<= {float(econ_config.get('profit_low_threshold', DEFAULT_PROFIT_LOW)):.4f}",
                },
                "risk": {
                    "High": f">= {float(econ_config.get('risk_high_threshold', DEFAULT_RISK_HIGH)):.4f}",
                    "Medium": "between thresholds",
                    "Low": f"<= {float(econ_config.get('risk_low_threshold', DEFAULT_RISK_LOW)):.4f}",
                },
                "labels": list(INDICATIVE_BANDS),
            },
            "fallback_order": [
                "state_season",
                "all_india_crop_season",
                "neutral_0.5_no_data",
            ],
            "neutral_percentile": float(
                econ_config.get("neutral_percentile", DEFAULT_NEUTRAL_PERCENTILE)
            ),
            "relative_only": True,
        },
        "yield_model": yield_result,
        "output_policy": {
            "absolute_currency_exported": False,
            "user_facing_field": "Indicative profit: High/Medium/Low",
            "risk_field": "Indicative risk: Low/Medium/High",
            "note": (
                "No rupee, revenue, cost or margin value is stored in the table, "
                "returned by the lookup API, or written to these reports."
            ),
        },
        "honesty_note": ECON_HONESTY_NOTE,
        "library_versions": LIBRARY_VERSIONS,
    }

    if write:
        json_path = PROJECT_ROOT / paths["econ_metrics_json"]
        md_path = PROJECT_ROOT / paths["econ_metrics_md"]
        for path in (json_path, md_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(_jsonable(report_payload), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        band_rows = "\n".join(
            f"| {band} | {summary['profit_band_counts'][band]} | {summary['risk_band_counts'][band]} |"
            for band in INDICATIVE_BANDS
        )
        markdown = f"""# Phase 5 Stage 3 relative economics

Generated: {report_payload['generated_at_utc']}

## Table

- `{report_payload['table']['path']}`: {summary['rows']} rows, {summary['crops']} canonical crops, {summary['states']} states, {len(summary['seasons'])} seasons.
- State+season rows: {summary['state_season_rows']}; all-India fallback rows: {summary['all_india_rows']}.
- Single-crop comparison groups: {summary['single_crop_groups']} (flagged; no within-group comparison).
- Small-sample rows: {summary['small_sample_rows']}.
- Fallback order: state+season -> all-India crop+season -> neutral 0.5 flagged `no_data`.

| band | profit rows | risk rows |
| --- | ---: | ---: |
{band_rows}

Profit/risk percentiles are 0-100 relative ranks. Higher profit is better; higher risk is worse. The table contains no absolute rupee values.

## Optional yield model

- Status: **{yield_result['status']}** - {yield_result['reason']}.
- Target: yield z-score within crop; GroupKFold by district, {yield_result.get('cv_folds', 0)} folds.
- OOF MAE (z): {yield_result['metrics'].get('mae_z', float('nan')):.4f}; R2: {yield_result['metrics'].get('r2', float('nan')):.4f}; baseline crop-mean MAE (z): {yield_result['metrics'].get('baseline_mae_z', float('nan')):.4f}.
- Raw yield MAE: {yield_result['metrics'].get('raw_mae_t_ha', float('nan')):.4f} t/ha (not a currency value).
- Gate: R2 >= {yield_result.get('gate_min_r2', 0.0):.2f}. A dropped model is not saved.

## Output contract

- User-facing output is **Indicative profit: High/Medium/Low**; risk is Low/Medium/High.
- Absolute currency values are never exported: no rupee profit, revenue, cost or margin in the table, API or report.
- The neutral 0.5 percentile is a `no_data` placeholder, not an estimate.
- Percentiles are relative to the comparison group; they are not prices or bankable returns.

## Honesty note

{ECON_HONESTY_NOTE}
"""
        md_path.write_text(markdown, encoding="utf-8")

        card_section = {
            "model_family": "agrovision_relative_economics_v1",
            "generated_at_utc": report_payload["generated_at_utc"],
            "table": {
                "path": report_payload["table"]["path"],
                "size_mb": round(table_size_mb, 3),
                "summary": summary,
                "percentiles": report_payload["table"]["percentiles"],
                "bands": report_payload["table"]["bands"],
                "fallback_order": report_payload["table"]["fallback_order"],
                "neutral_percentile": report_payload["table"]["neutral_percentile"],
            },
            "yield_model": yield_result,
            "output_policy": report_payload["output_policy"],
            "honesty_note": ECON_HONESTY_NOTE,
            "library_versions": LIBRARY_VERSIONS,
        }
        _update_model_card(card_section, PROJECT_ROOT / paths["model_card"])

    return {
        "table": table,
        "summary": summary,
        "yield_model": yield_result,
        "report": report_payload,
        "artifact_size_mb": table_size_mb,
    }
