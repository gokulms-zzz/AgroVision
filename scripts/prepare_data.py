"""Generate Phase 3 audits and processed datasets.

Usage (from the project root)::

    .venv-phase1\\Scripts\\python.exe scripts\\prepare_data.py

Outputs:

* reports/audit_K.md, audit_B.md, audit_C.md, audit_D.md, audit_cross_dataset.md
* data/processed/core.parquet
* data/processed/context.parquet
* data/processed/econ.parquet
* data/processed/district_profile.parquet
* data/processed/econ_rows.parquet (row-level trace of the aggregation)
* reports/data_manifest.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.aliases import load_aliases  # noqa: E402
from src.data.audit import (  # noqa: E402
    build_dataset_audit,
    c_quality_section,
    cross_dataset_report,
)
from src.data.build import build_all, load_raw_frames  # noqa: E402
from src.data.schema import D_LEAKAGE_COLUMNS, REPORTS_DIR  # noqa: E402


def _d_extra_sections(d: pd.DataFrame) -> list[str]:
    """Coverage and leakage notes specific to the district dataset."""
    coverage = (
        d.groupby("season")
        .agg(
            rows=("district_key", "size"),
            districts=("district_key", "nunique"),
            years=("crop_year", "nunique"),
        )
        .reset_index()
        .sort_values("rows", ascending=False)
    )
    coverage_rows = "\n".join(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in coverage.itertuples(index=False, name=None)
    )
    coverage_table = (
        "| Season | Rows | Districts | Years |\n"
        "| --- | ---: | ---: | ---: |\n"
        + coverage_rows
    )
    latest = d[d["crop_year"].eq(d["crop_year"].max())]
    return [
        "### Coverage",
        coverage_table,
        (
            f"- Latest year **{int(d['crop_year'].max())}** has only "
            f"**{len(latest):,} rows**; the panel is unbalanced at the end."
        ),
        (
            f"- Soil properties are constant within each district "
            f"(`{d.groupby('district_key')['soil_ph_h2o_0_30cm'].nunique().max()}` unique value). "
            "They are averaged for the district profile."
        ),
        (
            f"- `soil_filled_from_nearest` is non-null for only "
            f"**{int(d['soil_filled_from_nearest'].notna().sum()):,}** row(s); "
            "the stored value is a district name, so it is treated as a provenance note."
        ),
        "### Leakage review",
        (
            "The following columns are crop-composition or yield outcomes and are "
            "excluded from context and district-profile features: "
            + ", ".join(f"`{column}`" for column in D_LEAKAGE_COLUMNS)
            + "."
        ),
        "### Climate completeness",
        (
            "The climate columns are complete in D. Seasonal medians across "
            "1997–2015 are used for the district profile; no climate imputation "
            "was required."
        ),
    ]


def _b_extra_sections(b: pd.DataFrame) -> list[str]:
    """Rainfall and categorical notes specific to dataset B."""
    return [
        "### Missing rainfall",
        (
            "B has **no rainfall column**. `WATERREQUIRED` is crop water demand "
            "(330–2,500 mm), not rainfall, so it is retained only as "
            "`water_requirement_mm` and is not mapped to the core `rainfall` feature. "
            "B's core rows therefore carry `rainfall = null` with "
            "`rainfall_available = False`."
        ),
        "### Soil labels",
        (
            f"`SOIL` has **{b['SOIL'].nunique()}** raw spellings for a much smaller "
            "set of soil concepts (for example `Loamy soil`, `loamy soil`, "
            "`sandy Loamy soil`, `Sandy soil`). The raw label is preserved as "
            "`soil_type`; no soil-class harmonisation is applied in this phase."
        ),
        "### Class balance",
        (
            "All 57 B crops have exactly 1,000 rows, so B is perfectly balanced "
            "before canonical aliasing. `SOIL_PH` and `SOIL_PH_HIGH` are range "
            "endpoints, not duplicates."
        ),
    ]


def _k_extra_sections(k: pd.DataFrame) -> list[str]:
    """Notes for the small Kaggle baseline."""
    return [
        "### Baseline role",
        (
            "K is the 2,200-row Kaggle baseline: 22 crops × 100 rows, no missing "
            "values and no duplicate rows. Its N/P/K values are crop-varying and "
            "share the kg/ha soil-available basis used by B."
        ),
        "### Range note",
        (
            "The K pH range extends below 4 and above 9, while humidity reaches "
            "nearly 100%. These are in-range for the synthetic baseline but are "
            "more extreme than the C agronomic panel."
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root containing the four raw CSV files.",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    frames = load_raw_frames(root)
    aliases = load_aliases(root / "configs" / "crop_aliases.csv")

    reports = {
        "K": build_dataset_audit(
            "K",
            root / "Crop_recommendation.csv",
            frames["K"],
            "label",
            None,
            [
                "Small, balanced, fully populated Kaggle baseline.",
                "No rainfall/soil source metadata; values are synthetic.",
            ],
            _k_extra_sections(frames["K"]),
        ),
        "B": build_dataset_audit(
            "B",
            root / "Crop recommendation dataset.csv",
            frames["B"],
            "CROPS",
            None,
            [
                "Large, balanced crop recommendation table; no missing values.",
                "No state/district or year columns, so it cannot be geographically joined.",
                "No rainfall column; WATERREQUIRED is crop water demand, not rainfall.",
            ],
            _b_extra_sections(frames["B"]),
        ),
        "C": build_dataset_audit(
            "C",
            root / "indian_agriculture_realistic_dataset.csv",
            frames["C"],
            "Crop",
            [["Farm_ID"]],
            [
                "15,000 farm-year rows across 16 states and 81 districts.",
                "Crop counts are imbalanced (Rice 1,867 vs Ragi 116).",
                "Yield unit is mixed; economics are synthetic and economically implausible.",
                "N/P/K distributions do not match K/B and are excluded from core.",
            ],
            [c_quality_section(frames["C"])],
        ),
        "D": build_dataset_audit(
            "D",
            root / "india_district_crop_dataset_1997_2015.csv",
            frames["D"],
            "dominant_crop",
            [["district_key", "crop_year", "season"]],
            [
                "34,903 district-year-season rows, 652 districts, 34 states, 1997–2015.",
                "Crop-composition and yield columns are leakage and are dropped from context.",
                "Soil properties are district constants; climate is complete.",
                "2015 is sparse and the panel is unbalanced.",
            ],
            _d_extra_sections(frames["D"]),
        ),
    }

    for dataset, report in reports.items():
        path = REPORTS_DIR / f"audit_{dataset}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
        print(f"wrote {path} ({len(report):,} chars)")

    cross_path = REPORTS_DIR / "audit_cross_dataset.md"
    cross_path.write_text(
        cross_dataset_report(frames, aliases),
        encoding="utf-8",
    )
    print(f"wrote {cross_path} ({cross_path.stat().st_size:,} bytes)")

    manifest = build_all(root)
    print("\nProcessed outputs:")
    for name, payload in manifest["files"].items():
        print(
            f"  {payload['path']}: {payload['rows']:,} rows × "
            f"{payload['columns']} cols, {payload['size_bytes'] / 1024:.1f} KiB"
        )
    print(
        "\nCore: "
        f"{manifest['core']['rows']:,} rows, sources "
        f"{manifest['core']['by_source']}, "
        f"{manifest['core']['canonical_crops']} canonical crops"
    )
    print(
        "Econ: "
        f"{manifest['econ']['aggregate_rows']:,} crop/state/season groups, "
        f"{manifest['econ']['yield_noncomparable_rows']:,} non-comparable yield rows"
    )
    print(
        "District profile: "
        f"{manifest['district_profile']['rows']:,} district-season rows, "
        f"{manifest['district_profile']['districts']:,} districts"
    )
    print(f"Manifest: {REPORTS_DIR / 'data_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
