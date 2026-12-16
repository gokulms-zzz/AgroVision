"""Phase 3 data-contract regression tests.

These tests freeze the decisions documented in ``configs/schema_map.yaml``:
core is K+B only, C stays out of core, B rainfall is never fabricated, D
leakage columns are absent from context, and C economics keeps its
non-comparable units and accounting inconsistencies as explicit flags.

Run with the project venv:

    .venv-phase1\\Scripts\\python.exe -m pytest tests -q
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.aliases import (  # noqa: E402
    d_crop_names,
    load_aliases,
    normalise_crop_name,
)
from src.data.build import (  # noqa: E402
    build_context,
    build_core,
    build_district_profile,
    build_econ,
    load_raw_frames,
)
from src.data.schema import (  # noqa: E402
    C_INPUT_CANDIDATES,
    C_OUTCOME_COLUMNS,
    CORE_COLUMNS,
    CORE_FEATURES,
    D_LEAKAGE_COLUMNS,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from src.models.schema import (  # noqa: E402
    FEATURES as LEGACY_FEATURES,
    RANDOM_STATE,
)

CONFIG_DIR = PROJECT_ROOT / "configs"
RAW_FILES = {
    "K": "Crop_recommendation.csv",
    "B": "Crop recommendation dataset.csv",
    "C": "indian_agriculture_realistic_dataset.csv",
    "D": "india_district_crop_dataset_1997_2015.csv",
}
ECON_ONLY_CROPS = {
    "arecanut",
    "black pepper",
    "cumin",
    "mustard",
    "potato",
    "rubber",
    "tea",
}


@pytest.fixture(scope="session")
def aliases() -> pd.DataFrame:
    return load_aliases(CONFIG_DIR / "crop_aliases.csv")


@pytest.fixture(scope="session")
def raw_frames() -> dict[str, pd.DataFrame]:
    return load_raw_frames(PROJECT_ROOT)


@pytest.fixture(scope="session")
def core() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "core.parquet")


@pytest.fixture(scope="session")
def context() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "context.parquet")


@pytest.fixture(scope="session")
def econ() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "econ.parquet")


@pytest.fixture(scope="session")
def econ_rows() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "econ_rows.parquet")


@pytest.fixture(scope="session")
def profile() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "district_profile.parquet")


# ---------------------------------------------------------------------------
# Aliases and source coverage
# ---------------------------------------------------------------------------


def test_alias_table_contract(aliases: pd.DataFrame) -> None:
    required = {"canonical_name", "source_dataset", "source_name", "crop_type"}
    assert required.issubset(aliases.columns)
    assert aliases[list(required)].notna().all().all()
    assert not aliases.duplicated(["source_dataset", "source_name"]).any()
    assert aliases["crop_type"].str.len().gt(0).all()
    assert aliases["review_needed"].dtype == bool


def test_every_raw_crop_name_is_aliased(
    aliases: pd.DataFrame, raw_frames: dict[str, pd.DataFrame]
) -> None:
    lookup = set(zip(aliases["source_dataset"], aliases["source_name"]))
    pairs = {
        ("K", normalise_crop_name(value))
        for value in raw_frames["K"]["label"].dropna().unique()
    }
    pairs |= {
        ("B", normalise_crop_name(value))
        for value in raw_frames["B"]["CROPS"].dropna().unique()
    }
    pairs |= {
        ("C", normalise_crop_name(value))
        for value in raw_frames["C"]["Crop"].dropna().unique()
    }
    pairs |= {("D", name) for name in d_crop_names(raw_frames["D"])}

    missing = sorted(pairs - lookup)
    assert not missing, f"Unmapped source crop names: {missing}"
    assert len(pairs) == 182


def test_every_canonical_crop_has_one_crop_type(aliases: pd.DataFrame) -> None:
    types = aliases.groupby("canonical_name")["crop_type"].nunique()
    assert types.gt(0).all()
    assert not types.gt(1).any()


def test_output_crops_all_exist_in_alias_table(
    aliases: pd.DataFrame,
    core: pd.DataFrame,
    econ: pd.DataFrame,
    econ_rows: pd.DataFrame,
) -> None:
    canonical = set(aliases["canonical_name"])
    assert set(core["crop"]) <= canonical
    assert set(econ["crop"]) <= canonical
    assert set(econ_rows["crop"]) <= canonical


def test_review_rows_are_explicit(aliases: pd.DataFrame) -> None:
    review = aliases.loc[aliases["review_needed"]]
    assert len(review) == 17
    assert review["notes"].str.len().gt(0).all()


# ---------------------------------------------------------------------------
# Core: K+B compatibility and explicit C exclusion
# ---------------------------------------------------------------------------


def test_core_contract(core: pd.DataFrame) -> None:
    assert list(core.columns) == CORE_COLUMNS
    assert len(core) == 59_200
    assert core["source"].value_counts().to_dict() == {"B": 57_000, "K": 2_200}
    assert core["source_row_id"].is_unique
    assert not core[["crop", "crop_raw", "crop_type"]].isna().any().any()
    assert core[["N", "P", "K", "ph", "temperature", "humidity"]].notna().all().all()
    assert not any(core[column].isna().all() for column in core.columns)
    assert core["harmonisation"].eq("none").all()
    assert core["nutrient_basis"].eq("soil_available_kg_ha").all()


def test_core_excludes_c_and_keeps_econ_only_crops_out(
    core: pd.DataFrame, econ: pd.DataFrame, aliases: pd.DataFrame
) -> None:
    assert set(core["source"]) == {"K", "B"}
    assert not core["source_row_id"].str.startswith("C_").any()

    c_crops = set(aliases.loc[aliases["source_dataset"].eq("C"), "canonical_name"])
    c_only = c_crops - set(core["crop"])
    assert c_only == ECON_ONLY_CROPS
    assert set(econ["crop"]) == c_crops
    assert c_only.isdisjoint(set(core["crop"]))


def test_core_rainfall_contract(core: pd.DataFrame) -> None:
    b = core.loc[core["source"].eq("B")]
    k = core.loc[core["source"].eq("K")]

    assert len(b) == 57_000
    assert b["rainfall"].isna().all()
    assert not b["rainfall_available"].any()
    assert b["rainfall_basis"].eq("not_reported").all()
    assert b["water_requirement_mm"].notna().all()

    assert len(k) == 2_200
    assert k["rainfall"].notna().all()
    assert k["rainfall_available"].all()
    assert k["rainfall_basis"].eq("seasonal_total_mm").all()


def test_feature_lists_never_include_leakage() -> None:
    leakage = set(D_LEAKAGE_COLUMNS)
    assert set(CORE_FEATURES).isdisjoint(leakage)
    assert set(LEGACY_FEATURES).isdisjoint(leakage)
    assert set(CORE_COLUMNS).isdisjoint(leakage)
    assert set(C_INPUT_CANDIDATES).isdisjoint(set(C_OUTCOME_COLUMNS))
    assert len(LEGACY_FEATURES) == 7
    assert set(LEGACY_FEATURES) == set(CORE_FEATURES)


def test_seed_is_fixed() -> None:
    assert RANDOM_STATE == 42


# ---------------------------------------------------------------------------
# Context: D grouping keys without leakage
# ---------------------------------------------------------------------------


def test_context_contract(context: pd.DataFrame) -> None:
    required = {"district_key", "state", "district", "crop_year", "season"}
    assert required.issubset(context.columns)
    assert not set(D_LEAKAGE_COLUMNS) & set(context.columns)
    assert context["source"].eq("D").all()
    assert not context.duplicated(["district_key", "crop_year", "season"]).any()
    assert context[["district_key", "state", "crop_year", "season"]].notna().all().all()
    assert context["district_key"].nunique() == 652
    assert int(context["crop_year"].min()) == 1997
    assert int(context["crop_year"].max()) == 2015
    assert not context[
        ["temp_mean_c", "humidity_pct", "rainfall_mm", "soil_ph_h2o_0_30cm"]
    ].isna().any().any()


def test_context_has_no_dominant_crop_or_yield(context: pd.DataFrame) -> None:
    for column in [
        "dominant_crop",
        "dominant_share",
        "dominant_yield",
        "top3_crops",
        "crops_share_ge_10pct",
        "n_crops",
        "total_area_ha",
    ]:
        assert column not in context.columns


# ---------------------------------------------------------------------------
# Economics: unit conversion, accounting flags and relative ranks
# ---------------------------------------------------------------------------


def test_econ_contract(econ: pd.DataFrame) -> None:
    required = {
        "source",
        "crop",
        "state",
        "season",
        "n_rows",
        "n_yield_comparable",
        "n_noncomparable_yield",
        "n_districts",
        "n_crop_years",
        "yield_units",
        "median_yield_t_ha",
        "median_profit_per_ha",
        "median_revenue_per_ha",
        "median_total_cost_per_ha",
        "median_profit_margin_pct",
        "median_risk_score",
        "yield_pct_rank",
        "profit_pct_rank",
        "risk_pct_rank",
        "yield_pct_rank_within_crop",
        "profit_pct_rank_within_crop",
        "risk_pct_rank_within_crop",
        "yield_pct_rank_within_state_season",
        "profit_pct_rank_within_state_season",
        "risk_pct_rank_within_state_season",
        "profit_identity_consistent",
        "n_profit_identity_inconsistent",
        "max_profit_identity_error_farm_rs",
        "max_profit_identity_error_per_ha_rs",
        "profit_interpretation",
        "profit_comparable_across_crops",
    }
    assert required.issubset(econ.columns)
    assert len(econ) == 95
    assert econ["source"].eq("C").all()
    assert not econ.duplicated(["crop", "state", "season"]).any()
    assert econ[["crop", "state", "season"]].notna().all().all()
    assert econ["crop"].nunique() == 27
    assert int(econ["n_rows"].sum()) == 15_000
    assert econ["n_districts"].ge(1).all()
    assert econ["n_crop_years"].ge(1).all()
    assert not econ["small_sample"].any()
    assert econ["profit_comparable_across_crops"].equals(econ["yield_comparable"])


def test_econ_yield_conversion(econ_rows: pd.DataFrame, econ: pd.DataFrame) -> None:
    assert econ_rows["source"].eq("C").all()
    assert len(econ_rows) == 15_000
    assert econ_rows["Farm_ID"].is_unique
    assert set(econ_rows["yield_unit"]) == {"tonnes/ha", "kg/ha", "nuts/ha"}

    tonnes = econ_rows.loc[econ_rows["yield_unit"].eq("tonnes/ha")]
    kg = econ_rows.loc[econ_rows["yield_unit"].eq("kg/ha")]
    nuts = econ_rows.loc[econ_rows["yield_unit"].eq("nuts/ha")]

    assert len(tonnes) == 14_488
    assert len(kg) == 350
    assert len(nuts) == 162
    assert np.allclose(tonnes["yield_t_ha"], tonnes["yield_raw"])
    assert np.allclose(kg["yield_t_ha"], kg["yield_raw"] / 1000.0)
    assert nuts["yield_t_ha"].isna().all()
    assert not nuts["yield_comparable"].any()

    comparable = econ_rows.loc[econ_rows["yield_comparable"]]
    assert comparable["yield_t_ha"].notna().all()
    noncomparable = econ_rows.loc[~econ_rows["yield_comparable"]]
    assert noncomparable["yield_t_ha"].isna().all()

    coconut = econ.loc[econ["crop"].eq("coconut")]
    assert len(coconut) == 1
    assert coconut["yield_units"].eq("nuts/ha").all()
    assert not coconut["yield_comparable"].any()
    assert coconut["median_yield_t_ha"].isna().all()
    assert coconut["yield_pct_rank"].isna().all()
    assert (
        econ.loc[econ["yield_comparable"], "median_yield_t_ha"].notna().all()
    )


def test_econ_profit_identity_is_flagged(econ: pd.DataFrame, econ_rows: pd.DataFrame) -> None:
    calculated_farm = (
        econ_rows["revenue_per_ha"]
        - econ_rows["total_cost_per_ha"]
        - econ_rows["profit_per_ha"]
    ) * econ_rows["farm_size_ha"]
    assert np.allclose(
        calculated_farm,
        econ_rows["profit_identity_error_farm_rs"],
        atol=0.05,
    )
    assert np.allclose(
        econ_rows["profit_identity_error_farm_rs"] / econ_rows["farm_size_ha"],
        econ_rows["profit_identity_error_per_ha_rs"],
    )
    assert (
        econ_rows["profit_identity_ok"]
        == (econ_rows["profit_identity_error_farm_rs"].abs() <= 1.0)
    ).all()
    assert (
        econ_rows["profit_identity_status"]
        .eq("inconsistent_gt_1_rs")
        .sum()
        == 591
    )
    assert int(econ["n_profit_identity_inconsistent"].sum()) == 591
    assert (
        econ["profit_identity_consistent"]
        == econ["n_profit_identity_inconsistent"].eq(0)
    ).all()
    assert (~econ["profit_identity_consistent"]).sum() == 90
    assert float(econ["max_profit_identity_error_farm_rs"].max()) > 600_000
    assert float(econ["max_profit_identity_error_per_ha_rs"].max()) > 300_000


def test_econ_quality_flags(econ: pd.DataFrame) -> None:
    assert (
        econ.loc[econ["median_profit_margin_pct"] > 90.0, "profit_interpretation"]
        == "relative_only"
    ).all()
    assert (
        econ.loc[econ["median_profit_margin_pct"] <= 90.0, "profit_interpretation"]
        == "review_before_use"
    ).all()
    assert econ["profit_interpretation"].eq("relative_only").sum() == 94
    assert econ["profit_interpretation"].eq("review_before_use").sum() == 1
    assert econ["economics_quality"].isin(
        ["synthetic_margin_gt_90pct", "review_margin"]
    ).all()


def test_econ_rank_columns_are_bounded(econ: pd.DataFrame) -> None:
    rank_columns = [column for column in econ.columns if "_pct_rank" in column]
    assert len(rank_columns) == 9
    for column in rank_columns:
        values = econ[column].dropna()
        assert values.between(0.0, 100.0).all(), column
        if column.startswith("yield_pct_rank"):
            assert econ[column].isna().sum() == 1, column
        else:
            assert econ[column].notna().all(), column

    assert np.allclose(econ["risk_safety_pct"], 100.0 - econ["risk_pct_rank"])
    assert np.allclose(
        econ["risk_safety_pct_within_state_season"],
        100.0 - econ["risk_pct_rank_within_state_season"],
    )


# ---------------------------------------------------------------------------
# District profile: D context plus explicitly labelled K+B nutrient priors
# ---------------------------------------------------------------------------


def test_district_profile_contract(profile: pd.DataFrame) -> None:
    required = {
        "district_key",
        "state",
        "district",
        "season",
        "lat",
        "lon",
        "elevation_m",
        "ph",
        "temperature",
        "humidity",
        "rainfall",
        "N_prior",
        "P_prior",
        "K_prior",
        "N_prior_source",
        "P_prior_source",
        "K_prior_source",
        "autofill_fields",
        "autofill_caveat",
        "profile_source",
        "ph_source",
        "soil_fill_note",
    }
    assert required.issubset(profile.columns)
    assert not set(D_LEAKAGE_COLUMNS) & set(profile.columns)
    assert not profile.duplicated(["district_key", "season"]).any()
    assert profile["district_key"].nunique() == 652
    assert profile["season"].notna().all()
    assert profile[["ph", "temperature", "humidity", "rainfall"]].notna().all().all()
    assert profile[["N_prior", "P_prior", "K_prior"]].notna().all().all()
    assert profile["profile_source"].eq("D").all()
    assert profile["ph_source"].eq("soil_ph_h2o_0_30cm").all()
    assert profile["soil_fill_note"].notna().all()
    assert profile["autofill_caveat"].str.contains("not district soil tests").all()


def test_district_profile_priors_are_labelled_not_measurements(
    profile: pd.DataFrame, core: pd.DataFrame
) -> None:
    for nutrient in ["N", "P", "K"]:
        assert np.allclose(profile[f"{nutrient}_prior"], core[nutrient].median())
        source = profile[f"{nutrient}_prior_source"]
        assert source.str.contains(r"K\+B pooled median").all()
        assert source.str.contains("D").all()

    assert profile["N_prior_source"].str.contains("plant-available").all()
    assert profile["P_prior_source"].str.contains("no P measurement").all()
    assert profile["K_prior_source"].str.contains("no K measurement").all()
    assert profile["N_prior_source"].str.contains("total N").all()


# ---------------------------------------------------------------------------
# Reports, schema map, manifest and rebuildability
# ---------------------------------------------------------------------------


def test_audit_reports_cover_required_sections() -> None:
    for dataset in ["K", "B", "C", "D"]:
        text = (REPORTS_DIR / f"audit_{dataset}.md").read_text(encoding="utf-8")
        for heading in [
            "## Shape and footprint",
            "## Missing values",
            "## Column inventory",
            "## Numeric summary and IQR outliers",
            "## Categorical values",
            "## Class counts and balance",
            "## Dataset-specific findings",
        ]:
            assert heading in text, (dataset, heading)
        assert "IQR outliers" in text

    cross = (REPORTS_DIR / "audit_cross_dataset.md").read_text(encoding="utf-8")
    for phrase in [
        "## Distribution comparison",
        "## Unit and scale review",
        "### C nutrient evidence",
        "## Economics coverage gaps",
        "## Crop aliases needing review",
        "## Leakage columns removed from D context",
        "B has no rainfall column",
        "contains K + B only",
    ]:
        assert phrase in cross, phrase


def test_schema_map_matches_code() -> None:
    schema = yaml.safe_load((CONFIG_DIR / "schema_map.yaml").read_text(encoding="utf-8"))
    assert schema["core"]["sources_included"] == ["K", "B"]
    assert schema["core"]["sources_excluded"] == ["C"]
    assert schema["core"]["expected_rows"] == 59_200
    assert schema["datasets"]["B"]["missing_features"] == ["rainfall"]
    assert (
        schema["datasets"]["C"]["compatibility"]["status"]
        == "incompatible_nutrients"
    )
    assert schema["datasets"]["C"]["compatibility"]["decision"] == "exclude_from_core"
    assert schema["econ"]["yield_conversions"]["kg/ha"]["factor"] == 0.001
    assert schema["econ"]["yield_conversions"]["nuts/ha"]["comparable"] is False
    assert schema["context"]["leakage_columns_dropped"] == D_LEAKAGE_COLUMNS
    assert set(schema["district_profile"]["input_autofill"]) >= {"N", "P", "K"}
    assert schema["aliases"]["path"] == "configs/crop_aliases.csv"
    assert schema["coverage"]["core_sources"] == ["K", "B"]
    assert "No C row is copied into core" in schema["coverage"]["rule"]


def test_manifest_matches_outputs(
    core: pd.DataFrame,
    context: pd.DataFrame,
    econ: pd.DataFrame,
    econ_rows: pd.DataFrame,
    profile: pd.DataFrame,
) -> None:
    manifest = json.loads(
        (REPORTS_DIR / "data_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["core"]["rows"] == len(core)
    assert manifest["core"]["by_source"] == {"B": 57_000, "K": 2_200}
    assert manifest["context"]["rows"] == len(context)
    assert manifest["econ"]["aggregate_rows"] == len(econ)
    assert manifest["econ"]["row_level_rows"] == len(econ_rows)
    assert manifest["district_profile"]["rows"] == len(profile)
    assert manifest["review_alias_rows"] == 17
    assert set(manifest["econ"]["crops_absent_from_core"]) == ECON_ONLY_CROPS

    frames = {
        "core": core,
        "context": context,
        "econ": econ,
        "district_profile": profile,
        "econ_rows": econ_rows,
    }
    for name, info in manifest["files"].items():
        path = PROJECT_ROOT / info["path"]
        assert path.exists(), path
        assert path.stat().st_size == info["size_bytes"], path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == info["sha256"], path
        assert info["rows"] == len(frames[name])
        assert info["columns"] == frames[name].shape[1]


def test_raw_shapes_are_frozen(raw_frames: dict[str, pd.DataFrame]) -> None:
    assert raw_frames["K"].shape == (2_200, 8)
    assert raw_frames["B"].shape == (57_000, 23)
    assert raw_frames["C"].shape == (15_000, 57)
    assert raw_frames["D"].shape == (34_903, 48)


def test_pipeline_rebuilds_same_contract(
    raw_frames: dict[str, pd.DataFrame],
    aliases: pd.DataFrame,
    core: pd.DataFrame,
    context: pd.DataFrame,
    econ: pd.DataFrame,
    econ_rows: pd.DataFrame,
    profile: pd.DataFrame,
) -> None:
    rebuilt_core = build_core(raw_frames, aliases)
    rebuilt_context = build_context(raw_frames["D"])
    rebuilt_econ, rebuilt_rows = build_econ(raw_frames["C"], aliases)
    rebuilt_profile = build_district_profile(raw_frames["D"], rebuilt_core)

    assert list(rebuilt_core.columns) == list(core.columns)
    assert len(rebuilt_core) == len(core)
    assert set(rebuilt_core["crop"]) == set(core["crop"])
    assert rebuilt_core["source_row_id"].is_unique

    assert list(rebuilt_context.columns) == list(context.columns)
    assert len(rebuilt_context) == len(context)

    assert list(rebuilt_econ.columns) == list(econ.columns)
    assert len(rebuilt_econ) == len(econ)
    assert len(rebuilt_rows) == len(econ_rows)
    keys = ["crop", "state", "season"]
    rebuilt_indexed = rebuilt_econ.set_index(keys).sort_index()
    persisted_indexed = econ.set_index(keys).sort_index()
    assert np.allclose(
        rebuilt_indexed["median_profit_per_ha"],
        persisted_indexed["median_profit_per_ha"],
    )
    assert np.allclose(
        rebuilt_indexed["median_yield_t_ha"],
        persisted_indexed["median_yield_t_ha"],
        equal_nan=True,
    )

    assert list(rebuilt_profile.columns) == list(profile.columns)
    assert len(rebuilt_profile) == len(profile)
    assert np.allclose(
        rebuilt_profile.set_index(["district_key", "season"])
        .sort_index()["temperature"],
        profile.set_index(["district_key", "season"]).sort_index()["temperature"],
    )
