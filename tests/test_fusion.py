"""Phase 6 fusion recommender, explanation and fertilizer contracts.

The tests exercise the public API with real artifacts.  They check that:

* any input subset is resolved through district -> state -> national medians
  and every assumed value is reported;
* scores are bounded and the season filter never returns an incompatible crop;
* both explanation layers are present (P10-P90 rule fit and core SHAP);
* fertilizer advice is plain language, has no product dose and always ends
  with the local-lab confirmation;
* economics is relative-only and no absolute currency value leaks out;
* every algorithm's top-3 and the Model Insights payload are returned;
* the tuned config, ablation report and model card agree.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.fusion.recommend import (
    ALL_SEASONS,
    build_crop_ranges,
    candidate_crops,
    econ_component,
    fertilizer_advice,
    load_fusion_config,
    lookup_fusion_economics,
    normalise_inputs,
    parameter_fit_reasons,
    recommend,
    resolve_inputs,
    shap_reasons,
)
from src.models.econ_table import load_econ_table
from src.models.predict_context import load_context_bundle
from src.models.predict_core import load_core_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "fusion.yaml"
REPORT = PROJECT_ROOT / "reports" / "system_eval.md"
METRICS = PROJECT_ROOT / "reports" / "fusion_metrics.json"
MODEL_CARD = PROJECT_ROOT / "models" / "model_card.json"
ECON_TABLE = PROJECT_ROOT / "models" / "econ_table.parquet"

LOCATION_INPUTS = {
    "state": "Punjab",
    "district": "Ludhiana",
    "season": "Rabi",
}

FULL_INPUTS = {
    "N": 90.0,
    "P": 45.0,
    "K": 45.0,
    "ph": 7.2,
    "temperature": 16.0,
    "humidity": 55.0,
    "rainfall": 60.0,
    "soil_type": "Loamy soil",
    "water_source": "irrigated",
    "season": "Rabi",
    "state": "PUNJAB",
    "district": "Ludhiana",
}

PROFIT_RISK_BANDS = {"High", "Medium", "Low"}

_LOCATION_RESULT: dict | None = None
_FULL_RESULT: dict | None = None
_CANDIDATES: list[str] | None = None


def _location_result() -> dict:
    global _LOCATION_RESULT
    if _LOCATION_RESULT is None:
        _LOCATION_RESULT = recommend(
            LOCATION_INPUTS, top_k=5, include_shap=True
        )
    return _LOCATION_RESULT


def _full_result() -> dict:
    global _FULL_RESULT
    if _FULL_RESULT is None:
        _FULL_RESULT = recommend(FULL_INPUTS, top_k=3, include_shap=False)
    return _FULL_RESULT


def _candidates() -> list[str]:
    global _CANDIDATES
    if _CANDIDATES is None:
        _CANDIDATES = candidate_crops(
            load_core_bundle("single"),
            load_context_bundle(),
            load_econ_table(ECON_TABLE),
        )
    return _CANDIDATES


def _walk(value: object, path: str = "") -> list[tuple[str, object]]:
    rows: list[tuple[str, object]] = [(path, value)]
    if isinstance(value, dict):
        for key, item in value.items():
            rows.extend(_walk(item, f"{path}.{key}" if path else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            rows.extend(_walk(item, f"{path}[{index}]"))
    return rows


# ---------------------------------------------------------------------------
# Config and candidate universe
# ---------------------------------------------------------------------------


def test_fusion_config_has_positive_three_stage_weights() -> None:
    config = load_fusion_config()
    weights = config["fusion"]["weights"]
    assert set(weights) == {"core", "context", "econ"}
    assert weights["core"] >= 0.40
    assert weights["context"] >= 0.10
    assert weights["econ"] >= 0.10
    assert sum(weights.values()) == pytest.approx(1.0)
    assert config["fusion"]["lambda_risk"] > 0.0
    assert config["fusion"]["season_filter"] is True


def test_tuning_protocol_is_temporal_not_random() -> None:
    tuning = load_fusion_config()["tuning"]
    assert tuning["validation_years"] == [2009, 2010]
    assert tuning["test_years"] == [2011, 2015]
    assert tuning["validation_context_train_end"] == 2008
    assert tuning["test_context_train_end"] == 2010
    assert "temporal" in tuning["protocol"]
    assert "random" not in tuning["protocol"]
    assert tuning["w_core_min"] >= 0.40
    assert tuning["w_context_min"] >= 0.10
    assert tuning["w_econ_min"] >= 0.10


def test_candidate_universe_is_the_eighty_four_crop_union() -> None:
    candidates = _candidates()
    assert len(candidates) == 84
    assert "Other" not in candidates
    assert set(candidates) == set(sorted(set(candidates)))
    assert {"arecanut", "cumin", "rubber", "tea"} <= set(candidates)


def test_econ_only_crops_have_no_core_class_but_remain_candidates() -> None:
    core_classes = {str(crop) for crop in load_core_bundle("single")["classes"]}
    econ_only = {"arecanut", "cumin", "rubber", "tea"}
    assert econ_only.isdisjoint(core_classes)
    assert econ_only <= set(_candidates())


# ---------------------------------------------------------------------------
# Input normalisation and fallback order
# ---------------------------------------------------------------------------


def test_input_aliases_and_invalid_numbers_are_normalised() -> None:
    values = normalise_inputs(
        {
            "N": "90",
            "pH": 6.5,
            "TEMPERATURE": "26",
            "lat": 22.5,
            "soil": "Clay soil",
            "rainfall": "not-a-number",
            "unknown_field": "ignored",
        }
    )
    assert values == {
        "N": 90.0,
        "ph": 6.5,
        "temperature": 26.0,
        "centroid_lat": 22.5,
        "soil_type": "Clay soil",
    }


def test_missing_inputs_are_filled_and_every_assumption_is_reported() -> None:
    resolved = resolve_inputs(LOCATION_INPUTS)
    values = resolved["values"]
    assumed = {item["field"]: item for item in resolved["assumed_inputs"]}
    assert {
        "N",
        "P",
        "K",
        "ph",
        "temperature",
        "humidity",
        "rainfall",
        "soil_type",
        "water_source",
    } <= set(assumed)
    assert "district" not in assumed
    assert "state" not in assumed
    assert "season" not in assumed
    for item in assumed.values():
        assert item["source"]
        assert item["note"]
    assert values["state"] == "PUNJAB"
    assert values["district"] == "Ludhiana"
    assert values["season"] == "Rabi"
    assert resolved["profile_level"].startswith("district")


def test_unknown_district_falls_back_to_state_then_national() -> None:
    state_level = resolve_inputs(
        {
            "state": "Punjab",
            "district": "Definitely Not A District",
            "season": "Rabi",
        }
    )
    assert state_level["location"]["level"] == "state"
    assert state_level["values"]["district"] is None
    sources = {item["source"] for item in state_level["assumed_inputs"]}
    assert any(source.startswith("state") for source in sources)

    national = resolve_inputs({"district": "Definitely Not A District"})
    assert national["location"]["level"] == "national"
    assert national["values"]["state"] is None
    assert national["profile_level"] in {
        "national_season_median",
        "national_median",
    }


def test_missing_season_is_inferred_from_district_history() -> None:
    resolved = resolve_inputs({"district": "Ludhiana"})
    season = resolved["values"]["season"]
    assert season in ALL_SEASONS
    season_assumption = next(
        item
        for item in resolved["assumed_inputs"]
        if item["field"] == "season"
    )
    assert season_assumption["source"] in {
        "district_profile_seasons",
        "district_season_mode",
    }


# ---------------------------------------------------------------------------
# Main recommendation contract
# ---------------------------------------------------------------------------


def test_recommendation_scores_are_bounded_and_sorted() -> None:
    result = _full_result()
    recommendations = result["recommendations"]
    assert len(recommendations) == 3
    scores = [row["score"] for row in recommendations]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert [row["rank"] for row in recommendations] == [1, 2, 3]
    assert len({row["crop"] for row in recommendations}) == 3
    assert "Other" not in {row["crop"] for row in recommendations}


def test_each_recommendation_has_all_required_stage_fields() -> None:
    result = _full_result()
    for row in result["recommendations"]:
        assert set(row["stage_scores"]) == {"core", "context", "econ"}
        assert set(row["stage_probabilities"]) == {"core", "context", "econ"}
        assert all(
            0.0 <= value <= 1.0
            for value in row["stage_scores"].values()
        )
        assert set(row["stage_availability"]) == {"core", "context", "econ"}
        assert isinstance(row["limited_data"], list)
        assert row["confidence"] in PROFIT_RISK_BANDS
        assert 0.0 <= row["confidence_detail"]["agreement"] <= 1.0
        assert row["confidence_detail"]["score_margin"] >= 0.0
        assert row["suitable_seasons"]
        assert row["season_compatible"] is True


def test_explicit_full_input_has_no_assumptions() -> None:
    result = _full_result()
    assert result["assumed_inputs"] == []
    assert result["resolved"]["state"] == "PUNJAB"
    assert result["resolved"]["district"] == "Ludhiana"
    assert result["resolved"]["season"] == "Rabi"


def test_season_filter_only_keeps_compatible_crops() -> None:
    result = _full_result()
    season_filter = result["season_filter"]
    assert season_filter["requested"] == "Rabi"
    assert 0 < season_filter["kept"] < result["candidate_count"]
    assert season_filter["filtered_out"]
    for item in season_filter["filtered_out"]:
        assert "Rabi" not in item["suitable_seasons"]
    for crop in result["recommendations"]:
        assert crop["season_compatible"] is True


def test_per_crop_confidence_margin_uses_next_ranked_crop() -> None:
    result = _full_result()
    recommendations = result["recommendations"]
    for index, row in enumerate(recommendations[:-1]):
        expected = row["score"] - recommendations[index + 1]["score"]
        assert row["confidence_detail"]["score_margin"] == pytest.approx(
            expected, abs=1e-6
        )


# ---------------------------------------------------------------------------
# Two-layer reasons and fertilizer advice
# ---------------------------------------------------------------------------


def test_rule_based_reason_statuses_and_ideal_ranges() -> None:
    ranges = {("wheat", "N"): (10.0, 20.0)}
    statuses = {
        parameter_fit_reasons("wheat", {"N": 15.0}, ranges)[0]["status"],
        parameter_fit_reasons("wheat", {"N": 20.5}, ranges)[0]["status"],
        parameter_fit_reasons("wheat", {"N": 30.0}, ranges)[0]["status"],
    }
    assert statuses == {"in-range", "borderline", "out-of-range"}
    reason = parameter_fit_reasons("wheat", {"N": 15.0}, ranges)[0]
    assert reason["ideal_range"] == [10.0, 20.0]
    assert reason["range_text"] == "10 kg/ha–20 kg/ha"


def test_full_recommendation_has_two_explanation_layers() -> None:
    top = _location_result()["recommendations"][0]
    parameter_fit = top["reasons"]["parameter_fit"]
    assert len(parameter_fit) == 7
    assert {row["field"] for row in parameter_fit} == {
        "N",
        "P",
        "K",
        "ph",
        "temperature",
        "humidity",
        "rainfall",
    }
    assert all("ideal_range" in row for row in parameter_fit)
    assert all(
        row["status"]
        in {"in-range", "borderline", "out-of-range", "unknown"}
        for row in parameter_fit
    )
    shap_rows = top["reasons"]["shap_core"]
    assert len(shap_rows) == 3
    assert all("feature" in row and "impact" in row for row in shap_rows)
    assert all(
        row["direction"] in {"supports", "argues_against"}
        for row in shap_rows
    )


def test_shap_reasons_select_the_three_largest_absolute_impacts() -> None:
    data = {
        "feature_names": ["N", "P", "K", "ph"],
        "values": np.array([[0.1], [-0.5], [0.2], [0.05]]),
        "classes": ["wheat"],
    }
    rows = shap_reasons("wheat", data, top_n=3)
    assert [row["feature"] for row in rows] == ["P", "K", "N"]
    assert rows[0]["direction"] == "argues_against"


def test_shap_is_optional_and_explains_absence() -> None:
    top = _full_result()["recommendations"][0]
    rows = top["reasons"]["shap_core"]
    assert len(rows) == 1
    assert rows[0]["status"] == "unavailable"


def test_fertilizer_advice_is_plain_language_and_has_no_doses() -> None:
    ranges = {
        ("wheat", "N"): (80.0, 120.0),
        ("wheat", "P"): (40.0, 60.0),
        ("wheat", "K"): (40.0, 60.0),
        ("wheat", "ph"): (6.0, 7.0),
    }
    advice = fertilizer_advice(
        "wheat", {"N": 20.0, "P": 50.0, "K": 50.0, "ph": 8.2}, ranges
    )
    text = " ".join(advice).lower()
    assert "confirm with a local soil testing lab / agriculture officer" in text
    assert not re.search(r"\b(?:urea|dap|mop|npk)\b", text)
    assert "₹" not in text
    assert "kg/acre" not in text
    assert any("nitrogen" in line.lower() for line in advice)


# ---------------------------------------------------------------------------
# Relative economics and absolute-currency guard
# ---------------------------------------------------------------------------


def test_indicative_economics_is_relative_only() -> None:
    result = _full_result()
    for row in result["recommendations"]:
        assert row["indicative_profit"] in PROFIT_RISK_BANDS
        assert row["indicative_risk"] in PROFIT_RISK_BANDS
        assert row["profit_percentile"] is None or (
            0.0 <= row["profit_percentile"] <= 100.0
        )
        assert row["risk_percentile"] is None or (
            0.0 <= row["risk_percentile"] <= 100.0
        )
        assert isinstance(row["indicative_profit"], str)
        assert isinstance(row["indicative_risk"], str)


def test_response_has_no_absolute_currency_keys_or_symbols() -> None:
    result = _full_result()
    forbidden_keys = {"profit", "revenue", "cost", "margin", "price", "income"}
    for path, value in _walk(result):
        key = path.rsplit(".", 1)[-1].lower()
        assert key not in forbidden_keys, path
    dumped = json.dumps(result, ensure_ascii=False)
    assert "₹" not in dumped
    assert "Rs." not in dumped
    assert "INR" not in dumped
    assert result["no_absolute_currency"] is True


def test_whole_year_matches_year_round_and_perennial_economics() -> None:
    table = load_econ_table(ECON_TABLE)
    coconut = lookup_fusion_economics(table, "coconut", "Kerala", "Whole Year")
    assert coconut["fallback"] == "state_season"
    assert coconut["matched_season"] == "Perennial"
    assert coconut["profit_percentile"] == pytest.approx(25.0)

    banana = lookup_fusion_economics(
        table, "banana", "Tamil Nadu", "Whole Year"
    )
    assert banana["fallback"] == "state_season"
    assert banana["matched_season"] == "Year-round"

    missing = lookup_fusion_economics(table, "rice", "Punjab", "Whole Year")
    assert missing["fallback"] == "no_data"


def test_econ_component_is_bounded_and_neutral_without_data() -> None:
    assert econ_component(None, None, 0.75) == pytest.approx(0.5)
    assert econ_component(100, 0, 0.75) == pytest.approx(1.0)
    assert econ_component(0, 100, 0.75) == pytest.approx(0.0)
    assert econ_component(80, 20, 0.5) == pytest.approx(0.8)
    assert econ_component(-10, 150, 0.5) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Per-algorithm top-3 for the Model Insights tab
# ---------------------------------------------------------------------------


def test_every_algorithm_returns_top_three_for_the_same_input() -> None:
    result = _full_result()
    algorithms = result["individual_algorithms"]
    keys = {row["key"] for row in algorithms}
    assert {
        "core_single",
        "core_ensemble",
        "context_lightgbm",
        "context_random_forest",
        "context_logistic_regression",
        "context_soft_voting",
        "econ_profit_risk",
    } <= keys
    for algorithm in algorithms:
        assert algorithm["name"]
        assert 1 <= len(algorithm["top3"]) <= 3
        crops = [row["crop"] for row in algorithm["top3"]]
        assert "Other" not in crops
        assert len(crops) == len(set(crops))
        if algorithm["kind"] == "econ":
            assert all("profit_percentile" in row for row in algorithm["top3"])
        else:
            probabilities = [row["probability"] for row in algorithm["top3"]]
            assert probabilities == sorted(probabilities, reverse=True)


# ---------------------------------------------------------------------------
# Tuned outputs, report and model card
# ---------------------------------------------------------------------------


def _card() -> dict:
    return json.loads(MODEL_CARD.read_text(encoding="utf-8"))


def test_report_contains_ablation_partial_inputs_and_ten_cases() -> None:
    report = REPORT.read_text(encoding="utf-8")
    for name in (
        "core_only",
        "context_only",
        "core_plus_context",
        "core_plus_context_plus_econ",
    ):
        assert name in report
    assert "## Ablation" in report
    assert "## Behaviour with partial inputs" in report
    assert "## Ten hand-written sanity cases" in report
    assert "2009–2010" in report
    assert "2011–2015" in report
    assert "confirm with a local soil testing lab / agriculture officer" in report.lower()
    assert "₹" not in report


def test_metrics_and_model_card_match_the_tuned_config() -> None:
    config = load_fusion_config()
    weights = config["fusion"]["weights"]
    tuning = config["tuning"]

    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    assert metrics["selected"]["weights"] == pytest.approx(weights)
    assert metrics["selected"]["lambda_risk"] == pytest.approx(
        config["fusion"]["lambda_risk"]
    )
    assert set(metrics["ablation_2011_2015"]) == {
        "core_only",
        "context_only",
        "core_plus_context",
        "core_plus_context_plus_econ",
    }
    assert len(metrics["sanity_cases"]) == 10
    assert metrics["sanity_summary"]["count"] == 10

    card = _card()
    assert {"metrics", "core_suitability", "context_prior", "relative_economics"} <= set(card)
    fusion = card["fusion_engine"]
    assert fusion["weights"] == pytest.approx(weights)
    assert fusion["lambda_risk"] == pytest.approx(
        config["fusion"]["lambda_risk"]
    )
    assert fusion["selection"]["random_row_split_used"] is False
    assert fusion["selection"]["test_slice_used_for_selection"] is False
    assert fusion["selection"]["w_core_min"] >= 0.40
    assert len(fusion["test_ablation_2011_2015"]) == 4
    assert fusion["sanity_cases"]["count"] == 10
    assert fusion["output_policy"]["absolute_currency_values"] == "forbidden"


def test_config_top_candidates_respect_every_weight_floor() -> None:
    candidates = load_fusion_config()["tuning"]["top_candidates"]
    assert 1 <= len(candidates) <= 10
    for candidate in candidates:
        weights = candidate["weights"]
        assert weights["core"] >= 0.40 - 1e-9
        assert weights["context"] >= 0.10 - 1e-9
        assert weights["econ"] >= 0.10 - 1e-9
        assert sum(weights.values()) == pytest.approx(1.0)


def test_national_median_ranges_cover_every_core_crop() -> None:
    ranges = build_crop_ranges()
    crops = {str(crop) for crop in load_core_bundle("single")["classes"]}
    for crop in crops:
        for field in ("N", "P", "K", "ph", "temperature", "humidity"):
            assert (crop, field) in ranges, (crop, field)
        # B has no rainfall, so a crop whose rows are B-only can legitimately
        # have no rainfall range.  The API reports that field as "unknown".
        rainfall = ranges.get((crop, "rainfall"))
        if rainfall is not None:
            assert all(np.isfinite(value) for value in rainfall)
    for (crop, field), (p10, p90) in ranges.items():
        assert p10 <= p90, (crop, field)
        assert np.isfinite(p10) and np.isfinite(p90)


def test_recommend_rejects_non_mapping_inputs() -> None:
    with pytest.raises(TypeError):
        recommend(["N", 90], top_k=3, include_shap=False)
