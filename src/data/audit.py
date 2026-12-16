"""Markdown audits for the four AgroVision source datasets.

The reports are intentionally generated from the raw files rather than
hand-written, so dtypes, missingness, outliers and class balance stay
reproducible after a data refresh.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data.aliases import d_crop_names, normalise_crop_name, review_candidates
from src.data.schema import (
    CORE_FEATURES,
    D_LEAKAGE_COLUMNS,
)


def _fmt(value: object, digits: int = 3) -> str:
    """Format scalars for compact Markdown tables."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, (np.integer, int)):
        return f"{int(value):,}"
    if isinstance(value, (np.floating, float)):
        return f"{float(value):,.{digits}f}"
    text = str(value).replace("|", "\\|")
    return text if text else "—"


def _table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    """Render a small Markdown table without a tabulate dependency."""
    header = list(headers)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(value) for value in row) + " |")
    return "\n".join(lines)


def _memory_mb(frame: pd.DataFrame) -> float:
    return float(frame.memory_usage(deep=True).sum()) / (1024.0 * 1024.0)


def _missing_section(frame: pd.DataFrame) -> str:
    missing = frame.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        return "No missing values in any column."
    rows = [
        (column, int(count), round(float(count) / len(frame) * 100.0, 2))
        for column, count in missing.items()
    ]
    return _table(["Column", "Missing rows", "Missing %"], rows)


def _dtype_section(frame: pd.DataFrame) -> str:
    rows = []
    for column in frame.columns:
        series = frame[column]
        rows.append(
            (
                column,
                str(series.dtype),
                int(series.notna().sum()),
                int(series.isna().sum()),
                round(float(series.isna().mean() * 100.0), 2),
                int(series.nunique(dropna=True)),
            )
        )
    return _table(
        ["Column", "dtype", "Non-null", "Missing", "Missing %", "Unique"],
        rows,
    )


def _numeric_section(frame: pd.DataFrame) -> str:
    numeric = frame.select_dtypes(include=[np.number])
    rows = []
    for column in numeric.columns:
        series = pd.to_numeric(numeric[column], errors="coerce")
        valid = series.dropna()
        if valid.empty:
            continue
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            outliers = int(((valid < low) | (valid > high)).sum())
        else:
            outliers = 0
        rows.append(
            (
                column,
                int(valid.count()),
                float(valid.min()),
                float(valid.quantile(0.05)),
                float(valid.median()),
                float(valid.mean()),
                float(valid.quantile(0.95)),
                float(valid.max()),
                float(valid.std()),
                outliers,
                round(outliers / len(valid) * 100.0, 2),
            )
        )
    return _table(
        [
            "Column",
            "n",
            "Min",
            "p05",
            "Median",
            "Mean",
            "p95",
            "Max",
            "Std",
            "IQR outliers",
            "Outlier %",
        ],
        rows,
    )


def _categorical_section(frame: pd.DataFrame) -> str:
    categorical = frame.select_dtypes(exclude=[np.number])
    rows = []
    for column in categorical.columns:
        series = categorical[column]
        counts = series.value_counts(dropna=False).head(6)
        top = "; ".join(
            f"{_fmt(value)} ({int(count):,})" for value, count in counts.items()
        )
        rows.append((column, str(series.dtype), int(series.nunique()), top))
    return _table(["Column", "dtype", "Unique", "Top values (count)"], rows)


def _class_section(frame: pd.DataFrame, crop_column: str) -> tuple[str, dict[str, float]]:
    counts = frame[crop_column].value_counts(dropna=False)
    total = int(counts.sum())
    shares = counts / total
    rows = []
    cumulative = 0.0
    for rank, (name, count) in enumerate(counts.items(), start=1):
        share = float(count) / total * 100.0
        cumulative += share
        rows.append((rank, name, int(count), round(share, 3), round(cumulative, 3)))

    present = shares[shares > 0]
    n_classes = int(len(present))
    entropy = float(-(present * np.log(present)).sum())
    max_entropy = float(np.log(n_classes)) if n_classes > 1 else 1.0
    balance = {
        "classes": float(n_classes),
        "min": float(counts.min()),
        "max": float(counts.max()),
        "max_min_ratio": float(counts.max() / counts.min()) if counts.min() else float("inf"),
        "normalized_entropy": entropy / max_entropy if max_entropy else 1.0,
        "effective_classes": float(np.exp(entropy)),
        "dominant_share_pct": float(shares.max() * 100.0),
        "missing_labels": float(frame[crop_column].isna().sum()),
    }
    return (
        _table(["Rank", "Class", "Rows", "Share %", "Cumulative %"], rows),
        balance,
    )


def _balance_text(balance: dict[str, float]) -> str:
    return "\n".join(
        [
            f"- Classes: **{int(balance['classes']):,}**",
            f"- Smallest / largest class: **{int(balance['min']):,} / {int(balance['max']):,}**",
            f"- Max/min ratio: **{balance['max_min_ratio']:.3f}**",
            f"- Dominant class share: **{balance['dominant_share_pct']:.2f}%**",
            f"- Normalised entropy: **{balance['normalized_entropy']:.4f}** "
            f"(effective classes: {balance['effective_classes']:.1f})",
            f"- Missing labels: **{int(balance['missing_labels']):,}**",
        ]
    )


def _duplicate_text(frame: pd.DataFrame, keys: list[list[str]] | None) -> str:
    lines = [f"- Duplicate full rows: **{int(frame.duplicated().sum()):,}**"]
    if keys:
        for key in keys:
            if all(column in frame.columns for column in key):
                lines.append(
                    f"- Duplicate `{' + '.join(key)}`: "
                    f"**{int(frame.duplicated(key).sum()):,}**"
                )
    return "\n".join(lines)


def c_quality_section(c: pd.DataFrame) -> str:
    c = c.copy()
    c["_profit_calc"] = c["Revenue_Rs"] - c["Total_Cost_Rs"]
    c["_identity_error"] = (c["_profit_calc"] - c["Profit_Rs"]).abs()
    c["_identity_error_per_ha"] = c["_identity_error"] / c["Farm_Size_ha"]
    identity_bad = int((c["_identity_error"] > 1.0).sum())
    c["_yield_kg_ha"] = np.where(
        c["Yield_Unit"].eq("tonnes/ha"),
        c["Yield_tonnes_ha"] * 1000.0,
        np.where(c["Yield_Unit"].eq("kg/ha"), c["Yield_tonnes_ha"], np.nan),
    )
    c["_implied_price_per_kg"] = c["Revenue_Rs"] / (
        c["Farm_Size_ha"] * c["_yield_kg_ha"]
    )
    unit_rows = []
    for unit, group in c.groupby("Yield_Unit", dropna=False):
        unit_rows.append(
            (
                unit,
                len(group),
                group["Yield_tonnes_ha"].min(),
                group["Yield_tonnes_ha"].median(),
                group["Yield_tonnes_ha"].max(),
            )
        )
    unit_table = _table(
        ["Yield_Unit", "Rows", "Min", "Median", "Max"], unit_rows
    )

    nutrient_spread = (
        c.groupby("Crop")[["Nitrogen_kg_ha", "Phosphorus_kg_ha", "Potassium_kg_ha"]]
        .median()
        .agg(["min", "max", "std"])
        .round(2)
    )
    nutrient_table = _table(
        ["Statistic", "N", "P", "K"],
        [
            ("Min of crop medians", *nutrient_spread.loc["min"].tolist()),
            ("Max of crop medians", *nutrient_spread.loc["max"].tolist()),
            ("Std of crop medians", *nutrient_spread.loc["std"].tolist()),
        ],
    )

    extreme = c.nlargest(5, "Yield_tonnes_ha")[
        [
            "Farm_ID",
            "Crop",
            "Yield_Unit",
            "Yield_tonnes_ha",
            "Farm_Size_ha",
            "Profit_Margin_pct",
        ]
    ]
    extreme_table = _table(
        list(extreme.columns), extreme.itertuples(index=False, name=None)
    )
    margin = c["Profit_Margin_pct"]
    return "\n\n".join(
        [
            "### Yield-unit and economics checks",
            unit_table,
            (
                "All values are stored in `Yield_tonnes_ha`, but the unit differs. "
                "`tonnes/ha` can be used directly; `kg/ha` must be divided by 1,000; "
                "`nuts/ha` cannot be converted to mass and is flagged non-comparable."
            ),
            "### Extreme raw-yield rows",
            extreme_table,
            (
                f"- Median profit margin: **{margin.median():.2f}%** "
                f"(p05 {margin.quantile(0.05):.2f}%, p95 {margin.quantile(0.95):.2f}%). "
                "This is economically implausible and must not be treated as a real-world return."
            ),
            (
                f"- `Profit_Rs` differs from `Revenue_Rs - Total_Cost_Rs` by more than ₹1 "
                f"for **{identity_bad:,} of {len(c):,} rows** "
                f"({identity_bad / len(c) * 100.0:.2f}%). The absolute farm-level "
                f"error has median ₹{c['_identity_error'].median():,.0f}, p95 "
                f"₹{c['_identity_error'].quantile(0.95):,.0f} and max "
                f"₹{c['_identity_error'].max():,.0f}; per hectare the maximum is "
                f"₹{c['_identity_error_per_ha'].max():,.0f}. Row-level economics keep "
                "both views as `profit_identity_error_farm_rs`, "
                "`profit_identity_error_per_ha_rs` and `profit_identity_status`; "
                "neither source column is silently corrected."
            ),
            (
                "- Implied revenue per kg is about "
                f"**₹{c['_implied_price_per_kg'].median():,.0f}/kg** for tonnes/ha rows, "
                "which indicates an ambiguous price unit or synthetic economics."
            ),
            (
                "### C nutrient evidence (why C is excluded from core)\n"
                "C's N/P/K columns are labelled kg/ha but are nearly constant across "
                "crops, states and soil types. They look like a background fertiliser "
                "regime, not the crop-varying soil nutrients in K/B.\n\n"
                + nutrient_table
            ),
        ]
    )


def build_dataset_audit(
    dataset: str,
    path: Path,
    frame: pd.DataFrame,
    crop_column: str,
    duplicate_keys: list[list[str]] | None,
    notes: list[str],
    extra_sections: list[str] | None = None,
) -> str:
    """Build one complete Markdown audit report."""
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    class_table, balance = _class_section(frame, crop_column)
    lines = [
        f"# Dataset {dataset} audit — `{path.name}`",
        "",
        f"Generated: **{generated}**",
        "",
        "## Shape and footprint",
        "",
        f"- Rows: **{len(frame):,}**",
        f"- Columns: **{len(frame.columns):,}**",
        f"- In-memory size: **{_memory_mb(frame):.2f} MB**",
        f"- Crop column audited: `{crop_column}`",
        "",
        "## Quality notes",
        "",
        *(f"- {note}" for note in notes),
        "",
        "## Duplicates and keys",
        "",
        _duplicate_text(frame, duplicate_keys),
        "",
        "## Missing values",
        "",
        _missing_section(frame),
        "",
        "## Column inventory",
        "",
        _dtype_section(frame),
        "",
        "## Numeric summary and IQR outliers",
        "",
        _numeric_section(frame),
        "",
        "Outliers are values outside `Q1 - 1.5×IQR` and `Q3 + 1.5×IQR`; they are "
        "reported, not automatically removed.",
        "",
        "## Categorical values",
        "",
        _categorical_section(frame),
        "",
        f"## Class counts and balance — `{crop_column}`",
        "",
        _balance_text(balance),
        "",
        class_table,
    ]
    if extra_sections:
        lines.extend(
            [
                "",
                "## Dataset-specific findings",
                "",
                "\n\n".join(extra_sections),
            ]
        )
    lines.append("")
    return "\n".join(lines)


def cross_dataset_report(
    frames: dict[str, pd.DataFrame],
    aliases: pd.DataFrame,
) -> str:
    """Compare the seven shared features and document merge decisions."""
    feature_map: dict[str, dict[str, str]] = {
        "K": {
            "N": "N",
            "P": "P",
            "K": "K",
            "ph": "ph",
            "temperature": "temperature",
            "humidity": "humidity",
            "rainfall": "rainfall",
        },
        "B": {
            "N": "N",
            "P": "P",
            "K": "K",
            "ph": "SOIL_PH",
            "temperature": "TEMP",
            "humidity": "RELATIVE_HUMIDITY",
        },
        "C": {
            "N": "Nitrogen_kg_ha",
            "P": "Phosphorus_kg_ha",
            "K": "Potassium_kg_ha",
            "ph": "Soil_pH",
            "temperature": "Temperature_C",
            "humidity": "Humidity_pct",
            "rainfall": "Rainfall_mm",
        },
    }

    rows = []
    for feature in CORE_FEATURES:
        for dataset in ["K", "B", "C"]:
            source_column = feature_map[dataset].get(feature)
            if source_column is None:
                rows.append((feature, dataset, "—", 0, "—", "—", "—", "—", "—", "—"))
                continue
            series = pd.to_numeric(frames[dataset][source_column], errors="coerce").dropna()
            rows.append(
                (
                    feature,
                    dataset,
                    source_column,
                    int(len(series)),
                    series.min(),
                    series.quantile(0.05),
                    series.median(),
                    series.mean(),
                    series.quantile(0.95),
                    series.max(),
                )
            )
    comparison_table = _table(
        ["Feature", "Source", "Source column", "n", "Min", "p05", "Median", "Mean", "p95", "Max"],
        rows,
    )

    c = frames["C"]
    c_nutrients = (
        c.groupby("Crop")[["Nitrogen_kg_ha", "Phosphorus_kg_ha", "Potassium_kg_ha"]]
        .median()
        .agg(["min", "max", "std"])
        .round(2)
    )
    c_nutrient_table = _table(
        ["Statistic", "N", "P", "K"],
        [
            ("Min of crop medians", *c_nutrients.loc["min"].tolist()),
            ("Max of crop medians", *c_nutrients.loc["max"].tolist()),
            ("Std of crop medians", *c_nutrients.loc["std"].tolist()),
        ],
    )

    canonical_sets = {}
    source_names = {
        "K": set(frames["K"]["label"].dropna().map(normalise_crop_name)),
        "B": set(frames["B"]["CROPS"].dropna().map(normalise_crop_name)),
        "C": set(frames["C"]["Crop"].dropna().map(normalise_crop_name)),
        "D": d_crop_names(frames["D"]),
    }
    for dataset, names in source_names.items():
        mapped = aliases[
            aliases["source_dataset"].eq(dataset)
            & aliases["source_name"].isin(names)
        ]["canonical_name"]
        canonical_sets[dataset] = set(mapped)
    overlap_rows = []
    for dataset, canonical in canonical_sets.items():
        overlap_rows.append(
            (
                dataset,
                len(canonical),
                len(canonical & canonical_sets["K"]),
                len(canonical & canonical_sets["B"]),
                len(canonical & canonical_sets["C"]),
            )
        )
    overlap_table = _table(
        ["Source", "Canonical crops", "Overlap with K", "Overlap with B", "Overlap with C"],
        overlap_rows,
    )

    core_crops = canonical_sets["K"] | canonical_sets["B"]
    coverage_rows = []
    for dataset in ["C", "D"]:
        absent = sorted(canonical_sets[dataset] - core_crops)
        coverage_rows.append(
            (
                dataset,
                len(canonical_sets[dataset]),
                len(absent),
                ", ".join(absent) if absent else "—",
            )
        )
    coverage_table = _table(
        ["Source", "Canonical crops", "Absent from K+B core", "Absent names"],
        coverage_rows,
    )

    review = review_candidates(aliases)
    review_table = _table(
        ["Source", "Source name", "Canonical", "Note"],
        [
            (row.source_dataset, row.source_name, row.canonical_name, row.notes)
            for row in review.itertuples(index=False)
        ],
    )

    return "\n".join(
        [
            "# Cross-dataset feature comparison and merge decisions",
            "",
            f"Generated: **{datetime.now(timezone.utc).isoformat(timespec='seconds')}**",
            "",
            "## Distribution comparison",
            "",
            comparison_table,
            "",
            "## Unit and scale review",
            "",
            "| Feature | Unit | Decision |",
            "| --- | --- | --- |",
            "| N, P, K | kg/ha | K and B treated as compatible soil-available nutrients. C is incompatible: its values are near-constant across crops/states and do not share the K/B generating basis. No conversion is applied. |",
            "| pH | pH units | All three sources use the same scale. C is tightly clustered near 7.0, so it is a distribution shift, not a unit conversion. |",
            "| temperature | °C | Same unit in K/B/C. C is warmer on average but needs no conversion. |",
            "| humidity | % | Same unit. C's median humidity is much lower than K/B's (see the comparison table); this is a domain shift, not a unit conversion. |",
            "| rainfall | mm per crop season | K and C share mm; C has a longer upper tail. B has no rainfall column. `WATERREQUIRED` is crop water demand, not rainfall, and is not mapped. |",
            "",
            "**Core decision:** `core.parquet` contains K + B only. C rows are "
            "excluded because N/P/K cannot be made compatible without inventing a "
            "calibration. C is retained in `econ.parquet` and its row-level "
            "normalised form. B rows keep `rainfall = null` and are explicitly "
            "flagged; they are not silently filled.",
            "",
            "### C nutrient evidence",
            "",
            c_nutrient_table,
            "",
            "C's N/P/K medians vary by only a few kg/ha across crops, while K/B "
            "vary by tens to hundreds of kg/ha by crop. This is a semantic "
            "difference (background synthetic regime vs crop-varying soil "
            "nutrients), not a linear unit conversion.",
            "",
            "## Canonical crop overlap",
            "",
            overlap_table,
            "",
            "D is counted from `dominant_crop` plus every token in `top3_crops` "
            "and `crops_share_ge_10pct`.",
            "",
            "## Economics coverage gaps",
            "",
            coverage_table,
            "",
            "`econ.parquet` is built from C, so it can contain relative economics "
            "for crops that are absent from the K+B suitability core. Those rows "
            "are retained and explicitly discoverable, but the current suitability "
            "model cannot recommend a crop it never saw. This is a coverage gap, "
            "not a merge: no C row is copied into core and no crop name is "
            "renamed to force an overlap.",
            "",
            "## Crop aliases needing review",
            "",
            review_table,
            "",
            "## Leakage columns removed from D context",
            "",
            ", ".join(f"`{column}`" for column in D_LEAKAGE_COLUMNS),
            "",
            "These columns describe crop dominance, yield, area or crop mix and "
            "must not be used as features. They are dropped from `context.parquet` "
            "and `district_profile.parquet`.",
            "",
        ]
    )
