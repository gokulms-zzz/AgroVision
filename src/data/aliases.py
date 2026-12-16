"""Crop-name alias loading and canonicalisation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pandas as pd

from src.data.schema import CONFIG_DIR

ALIAS_PATH: Final[Path] = CONFIG_DIR / "crop_aliases.csv"
ALIAS_COLUMNS: Final[list[str]] = [
    "canonical_name",
    "source_dataset",
    "source_name",
    "crop_type",
    "review_needed",
    "notes",
]
D_CROP_LIST_COLUMNS: Final[tuple[str, ...]] = (
    "top3_crops",
    "crops_share_ge_10pct",
)


def normalise_crop_name(value: object) -> str:
    """Collapse whitespace and strip a crop name for alias lookup."""
    text = str(value).replace("\u00a0", " ").strip()
    return re.sub(r"\s+", " ", text)


def d_crop_names(d: pd.DataFrame) -> set[str]:
    """Return every crop token used by D, including pipe-separated top-3 lists.

    The D crop columns are outcomes and are never model features, but all of
    their names still have to exist in the alias table so a later district
    explainer can display them without inventing labels.
    """
    names = {
        normalise_crop_name(value)
        for value in d["dominant_crop"].dropna()
        if normalise_crop_name(value)
    }
    for column in D_CROP_LIST_COLUMNS:
        if column not in d.columns:
            continue
        for value in d[column].dropna():
            for token in str(value).split("|"):
                token = normalise_crop_name(token)
                if token:
                    names.add(token)
    return names


def load_aliases(path: str | Path = ALIAS_PATH) -> pd.DataFrame:
    """Load the committed crop-alias table and validate its contract."""
    aliases = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in ALIAS_COLUMNS if column not in aliases.columns]
    if missing:
        raise ValueError(
            f"Crop alias table is missing required columns: {', '.join(missing)}"
        )
    aliases = aliases[ALIAS_COLUMNS].copy()
    for column in ["canonical_name", "source_dataset", "source_name", "crop_type"]:
        aliases[column] = aliases[column].map(normalise_crop_name)
    aliases["review_needed"] = aliases["review_needed"].str.lower().eq("yes")
    aliases["notes"] = aliases["notes"].astype(str)
    validate_aliases(aliases)
    return aliases


def validate_aliases(aliases: pd.DataFrame) -> None:
    """Raise when aliases are duplicated or a canonical crop has mixed types."""
    required = {"canonical_name", "source_dataset", "source_name", "crop_type"}
    missing = required.difference(aliases.columns)
    if missing:
        raise ValueError(f"Alias table is missing columns: {sorted(missing)}")

    duplicate_mask = aliases.duplicated(["source_dataset", "source_name"], keep=False)
    if duplicate_mask.any():
        examples = aliases.loc[duplicate_mask, ["source_dataset", "source_name"]]
        raise ValueError(
            "Duplicate (source_dataset, source_name) alias rows: "
            + examples.head(10).to_dict(orient="records").__str__()
        )

    type_counts = aliases.groupby("canonical_name")["crop_type"].nunique()
    inconsistent = type_counts[type_counts > 1]
    if not inconsistent.empty:
        raise ValueError(
            "Canonical crops with inconsistent crop_type values: "
            + ", ".join(inconsistent.index.tolist())
        )


def alias_lookup(aliases: pd.DataFrame) -> dict[tuple[str, str], dict[str, str]]:
    """Return a lookup keyed by ``(source_dataset, normalised_source_name)``."""
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    for row in aliases.to_dict(orient="records"):
        key = (str(row["source_dataset"]), normalise_crop_name(row["source_name"]))
        lookup[key] = row
    return lookup


def canonicalize(
    frame: pd.DataFrame,
    dataset: str,
    source_column: str,
    aliases: pd.DataFrame,
    *,
    inplace: bool = False,
) -> pd.DataFrame:
    """Add ``crop`` and ``crop_type`` using the committed alias table.

    Every source crop name must be present.  A missing name is a hard error:
    silently dropping or inventing labels is exactly the failure mode this
    table exists to prevent.
    """
    result = frame if inplace else frame.copy()
    lookup = alias_lookup(aliases)
    names = result[source_column].map(normalise_crop_name)
    missing = sorted(
        {
            name
            for name in names.dropna().unique()
            if (str(dataset), str(name)) not in lookup
        }
    )
    if missing:
        raise ValueError(
            f"Unmapped crop names in {dataset}.{source_column}: {missing}. "
            "Add them to configs/crop_aliases.csv."
        )

    canonical = [lookup[(str(dataset), name)]["canonical_name"] for name in names]
    crop_types = [lookup[(str(dataset), name)]["crop_type"] for name in names]
    result["crop"] = canonical
    result["crop_type"] = crop_types
    result["crop_raw"] = result[source_column].map(normalise_crop_name)
    return result


def review_candidates(aliases: pd.DataFrame) -> pd.DataFrame:
    """Return only aliases explicitly marked for human review."""
    return aliases.loc[aliases["review_needed"]].copy()
