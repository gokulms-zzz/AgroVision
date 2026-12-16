"""Phase 7 dashboard tests: fusion UI, history, languages and insights.

The legacy snapshot tests stay in ``test_baseline.py`` and continue to guard
the older 22-crop Kaggle bundle.  These tests exercise the deployed fusion
flow end to end through Streamlit's AppTest harness.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app_fusion_data import (
    AUTOFILL_FIELDS,
    district_average,
    load_fusion_assets,
)
from i18n import CROP_NAMES, crop_display_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"

logging.getLogger("streamlit").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", message=r".*st\.components\.v1\.html.*")

LANGUAGES = ("en", "te", "ta", "hi", "kn")


@pytest.fixture()
def app() -> AppTest:
    app_test = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app_test.run()
    assert not app_test.exception, [error.value for error in app_test.exception]
    return app_test


def _all_text(app_test: AppTest) -> str:
    chunks: list[str] = []
    for block in (app_test.main, app_test.sidebar):
        for element in block:
            for attribute in ("value", "label", "body"):
                value = getattr(element, attribute, None)
                if isinstance(value, str):
                    chunks.append(value)
    return "\n".join(chunks)


def _voice_guide_args(app_test: AppTest) -> dict:
    for element in app_test.get("component_instance"):
        args = json.loads(element.proto.json_args)
        if args.get("mode") == "guide":
            return args
    raise AssertionError("voice guide component not found")


def test_default_input_returns_three_fusion_crops(app: AppTest) -> None:
    app.button(key="agrovision_submit_btn").click().run()

    assert not app.exception, [error.value for error in app.exception]
    result = app.session_state["agrovision_last_result"]["result"]
    assert len(result["recommendations"]) == 3
    assert result["recommendations"][0]["rank"] == 1

    podiums = [
        markdown.value
        for markdown in app.markdown
        if 'class="av-podium"' in markdown.value
    ]
    assert len(podiums) == 1
    assert podiums[0].count("<article") == 3
    assert len(app.session_state["agrovision_history"]) == 1
    assert "₹" not in _all_text(app)


def test_district_average_autofill_and_assumed_badges(app: AppTest) -> None:
    app.selectbox(key="agrovision_state").select("PUNJAB").run()
    app.selectbox(key="agrovision_district").select("Ludhiana").run()
    app.selectbox(key="agrovision_season").select("Rabi").run()
    app.button(key="apply_district_averages").click().run()

    assert not app.exception, [error.value for error in app.exception]
    assert set(app.session_state["agrovision_assumed_fields"]) == set(AUTOFILL_FIELDS)

    assets = load_fusion_assets()
    expected = district_average(assets["profile"], "PUNJAB", "Ludhiana", "Rabi")
    assert app.number_input(key="agrovision_num_N").value == pytest.approx(80.0)
    assert app.number_input(key="agrovision_num_ph").value == pytest.approx(
        round(expected["ph"], 2)
    )
    badge_count = sum(
        markdown.value.count('class="av-assumed-badge"') for markdown in app.markdown
    )
    assert badge_count == len(AUTOFILL_FIELDS)

    app.slider(key="agrovision_slider_N").set_value(111.0).run()
    assert not app.exception, [error.value for error in app.exception]
    assert "N" not in app.session_state["agrovision_assumed_fields"]
    assert app.number_input(key="agrovision_num_N").value == pytest.approx(111.0)
    assert (
        sum(
            markdown.value.count('class="av-assumed-badge"')
            for markdown in app.markdown
        )
        == len(AUTOFILL_FIELDS) - 1
    )

    app.button(key="agrovision_submit_btn").click().run()
    stored = app.session_state["agrovision_last_result"]
    assert len(stored["result"]["recommendations"]) == 3
    assert "N" not in stored["assumed_fields"]
    assert "P" in stored["assumed_fields"]


def test_all_five_languages_render(app: AppTest) -> None:
    tab_labels: dict[str, tuple[str, ...]] = {}
    for language in LANGUAGES:
        app.session_state["language"] = language
        app.run()
        assert not app.exception, [error.value for error in app.exception]
        tab_labels[language] = tuple(tab.label for tab in app.tabs)
        assert "₹" not in _all_text(app)

    assert len(set(tab_labels.values())) == len(LANGUAGES)
    for language in LANGUAGES:
        assert crop_display_name("rice", language)
        assert crop_display_name("quinoa", language)
    assert len(CROP_NAMES) >= 87


def test_model_insights_tables_and_legacy_toggle(app: AppTest) -> None:
    assert not app.exception, [error.value for error in app.exception]
    comparison = app.dataframe[0].value
    assert len(comparison) == 17
    groups = set(comparison["Group"])
    assert {"Old 4", "New 9", "Ensembles", "Deployed"} <= groups

    ablation = app.dataframe[1].value
    assert len(ablation) == 4
    context = app.dataframe[2].value
    assert len(context) == 10

    app.toggle(key="agrovision_legacy_insights").set_value(True).run()
    assert not app.exception, [error.value for error in app.exception]
    assert len(app.dataframe) > 3
    assert "₹" not in _all_text(app)


def test_voice_advanced_asks_district_and_season(app: AppTest) -> None:
    app.toggle(key="agrovision_voice_advanced").set_value(True).run()
    assert not app.exception, [error.value for error in app.exception]

    features = _voice_guide_args(app)["features"]
    assert [feature["key"] for feature in features[:7]] == [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    ]
    district, season = features[-2:]
    assert district["type"] == "choice"
    assert district["label"] == "District"
    assert len(district["options"]) > 600
    assert season["type"] == "choice"
    season_values = [option["value"] for option in season["options"]]
    assert season_values == ["Kharif", "Rabi", "Summer", "Autumn", "Winter", "Whole Year"]

    app.session_state["language"] = "te"
    app.run()
    assert not app.exception, [error.value for error in app.exception]
    localized = _voice_guide_args(app)["features"][-1]
    labels = [option["label"] for option in localized["options"]]
    assert "ఖరీఫ్" in labels


def test_history_rerun_and_delete(app: AppTest) -> None:
    app.button(key="agrovision_submit_btn").click().run()
    assert not app.exception, [error.value for error in app.exception]
    item = app.session_state["agrovision_history"][0]
    original = app.number_input(key="agrovision_num_N").value

    app.number_input(key="agrovision_num_N").set_value(original + 25).run()
    app.button(key=f"history_rerun_{item['id']}").click().run()

    assert not app.exception, [error.value for error in app.exception]
    assert app.number_input(key="agrovision_num_N").value == pytest.approx(original)
    assert len(app.session_state["agrovision_history"]) == 2

    app.button(key=f"history_delete_{item['id']}").click().run()
    assert not app.exception, [error.value for error in app.exception]
    assert len(app.session_state["agrovision_history"]) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
