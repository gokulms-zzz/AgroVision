from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from html import escape, unescape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_fusion_data import (
    AUTOFILL_FIELDS,
    HISTORY_MAX,
    SEASON_I18N,
    SOIL_I18N,
    SOIL_TYPES,
    WATER_I18N,
    WATER_SOURCES,
    append_history,
    build_history_item,
    cached_recommend,
    cached_shap_reasons,
    district_average,
    history_export_csv,
    history_export_json,
    load_fusion_assets,
    load_report_data,
    profile_numeric_ranges,
)
from src.models.artifacts import load_or_train_legacy
from src.models.predict import predict_crops
from src.models.schema import FEATURES, INTEGER_FEATURES, TARGET

from i18n import (
    DEFAULT_LANGUAGE,
    LANGUAGES,
    crop_display_name,
    feature_display_name,
    model_display_name,
    translate,
)
from ui import (
    clean_text,
    compute_why_chips,
    icon,
    render_card_header,
    render_editorial_banner,
    render_hero,
    render_input_meta,
    render_interactive_enhancer,
    render_podium,
    render_range_bar,
    render_section_header,
    render_stat_row,
    render_video_showcase,
    sprout_spinner_svg,
)
from ui.fusion_panels import (
    render_assumed_inputs,
    render_compare_models,
    render_fertilizer_advice,
    render_fusion_disclaimer,
    render_legacy_podium,
    render_parameter_fit,
    render_season_and_flags,
    render_shap_factors,
    render_stage_scores,
)
from voice import (
    render_voice_guide,
    render_voice_speaker,
    sanitize_voice_choices,
    sanitize_voice_values,
)


# ============================================================
# 1. PAGE SETTINGS AND PROJECT FILE LOCATIONS
# ============================================================
_FAVICON_FILE = Path(__file__).resolve().parent / "assets" / "favicon.svg"
st.set_page_config(
    page_title="AgroVision | Smart Crop Advisor",
    page_icon=str(_FAVICON_FILE) if _FAVICON_FILE.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

if "language" not in st.session_state or st.session_state["language"] not in LANGUAGES:
    st.session_state["language"] = DEFAULT_LANGUAGE

LANG = st.session_state["language"]


def tr(key: str, **values) -> str:
    """Translate a UI string for the language selected on this run."""
    return translate(key, LANG, **values)


def speech_plain(text: str) -> str:
    """Turn the small HTML/markdown snippets into clean speech text."""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = unescape(cleaned)
    cleaned = re.sub(r"[#*_`>]+", " ", cleaned)
    cleaned = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2139\uFE0F]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def help_guide_speech() -> str:
    """Build the spoken version of the sidebar guide in the selected language."""
    parts = [
        speech_plain(tr("help_quick_start")),
        speech_plain(tr("help_caption")),
    ]
    for step in range(1, 5):
        parts.append(
            f"{speech_plain(tr(f'help_step{step}_title'))}. "
            f"{speech_plain(tr(f'help_step{step}_text'))}"
        )
    parts.extend(
        [
            speech_plain(tr("help_tip")),
            speech_plain(tr("help_voice_tip")),
            speech_plain(tr("help_footer")),
        ]
    )
    return " ".join(part for part in parts if part)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "Crop_recommendation.csv"
MODELS_DIR = PROJECT_DIR / "models"
LEGACY_METRICS_FILE = PROJECT_DIR / "reports" / "legacy_metrics.json"
THEME_FILE = PROJECT_DIR / "assets" / "styles.css"

FEATURE_UNITS = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "ph": "pH",
    "temperature": "°C",
    "humidity": "%",
    "rainfall": "mm",
}

FEATURE_ICONS = {
    "N": "flask",
    "P": "flask",
    "K": "flask",
    "ph": "gauge",
    "temperature": "thermometer",
    "humidity": "droplets",
    "rainfall": "cloud-rain",
}

LEVEL_KEYS = {"High": "level_high", "Medium": "level_medium", "Low": "level_low"}


def level_label(level: object) -> str:
    raw = str(level or "")
    return tr(LEVEL_KEYS[raw]) if raw in LEVEL_KEYS else raw


def season_label(season: object) -> str:
    raw = str(season or "")
    key = SEASON_I18N.get(raw)
    return tr(key) if key else raw


def soil_label(soil: object) -> str:
    raw = str(soil or "")
    key = SOIL_I18N.get(raw)
    return tr(key) if key else raw


def water_label(water: object) -> str:
    raw = str(water or "")
    key = WATER_I18N.get(raw)
    return tr(key) if key else raw


def tone_for_level(level: object) -> str:
    raw = str(level or "")
    if raw == "High":
        return "good"
    if raw == "Medium":
        return "warn"
    if raw == "Low":
        return "bad"
    return "neutral"


# ============================================================
# 2. LOAD SAVED MODELS — NO RETRAINING AT RUNTIME
# ============================================================
@st.cache_resource()
def load_legacy_bundle() -> dict:
    """Load the saved v1 bundle, retraining only when artifacts are missing."""
    return load_or_train_legacy(DATA_FILE, MODELS_DIR, LEGACY_METRICS_FILE)


try:
    with st.spinner("Preparing the fusion engine…"):
        bundle = load_legacy_bundle()
        fusion_assets = load_fusion_assets()
except FileNotFoundError as error:
    msg = str(error)
    if "context-prior artifact not found" in msg:
        # First-boot safeguard: on a fresh Streamlit Cloud / Docker clone the
        # ~256 MB context-prior model is deliberately not committed (GitHub
        # 100 MB file cap). Rebuild it (and relative-economics table) once with
        # a progress message, then load.
        with st.spinner("Training context model on first boot (one time)…"):
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "scripts" / "train_phase5.py"),
                    "--quiet",
                ],
                check=True,
            )
        bundle = load_legacy_bundle()
        fusion_assets = load_fusion_assets()
    else:
        st.error(str(error))
        st.info(tr("error_put_csv"))
        st.stop()
except Exception as error:  # pragma: no cover - defensive startup path
    st.error(tr("error_model_prefix", error=error))
    st.info(tr("error_check_csv"))
    st.stop()

try:
    data = bundle["data"]
    ranges = bundle["ranges"]
    profile = fusion_assets["profile"]
    state_districts = fusion_assets["state_districts"]
    states = fusion_assets["states"]
    seasons = fusion_assets["seasons"]
    candidate_count = len(
        set(fusion_assets["core_bundle"].get("classes", []))
        | set((fusion_assets["context_bundle"] or {}).get("classes", []))
    )
    profile_range = profile_numeric_ranges(profile)
except Exception as error:  # pragma: no cover - defensive startup path
    st.error(tr("error_model_prefix", error=error))
    st.info(tr("error_check_csv"))
    st.stop()

# Widget bounds cover both the legacy Kaggle CSV and the district profile so
# that district averages beyond the original 22-crop limits remain editable.
input_ranges: dict[str, dict[str, float]] = {}
for feature in FEATURES:
    legacy = ranges[feature]
    bounds = profile_range[feature]
    input_ranges[feature] = {
        "min": float(min(legacy["min"], bounds["min"])),
        "max": float(max(legacy["max"], bounds["max"])),
        "median": float(legacy["median"]),
    }

district_states: dict[str, list[str]] = {}
for _state, _districts in state_districts.items():
    for _district in _districts:
        bucket = district_states.setdefault(_district, [])
        if _state not in bucket:
            bucket.append(_state)

# Input widget keys are stable across voice, autofill and history restores.
INPUT_KEYS = {feature: f"agrovision_input_{feature}" for feature in FEATURES}
SLIDER_KEYS = {feature: f"agrovision_slider_{feature}" for feature in FEATURES}
NUM_KEYS = {feature: f"agrovision_num_{feature}" for feature in FEATURES}


def _coerce_input(feature: str, value: object) -> float:
    low = input_ranges[feature]["min"]
    high = input_ranges[feature]["max"]
    number = float(value)
    number = min(max(number, low), high)
    if feature in INTEGER_FEATURES:
        return float(round(number))
    return float(round(number, 2))


for _feature in FEATURES:
    if INPUT_KEYS[_feature] not in st.session_state:
        median = float(ranges[_feature]["median"])
        default = round(median) if _feature in INTEGER_FEATURES else round(median, 2)
        st.session_state[INPUT_KEYS[_feature]] = float(default)
    current = _coerce_input(_feature, st.session_state[INPUT_KEYS[_feature]])
    st.session_state[INPUT_KEYS[_feature]] = current
    st.session_state[SLIDER_KEYS[_feature]] = current
    st.session_state[NUM_KEYS[_feature]] = current

for _key in (
    "agrovision_state",
    "agrovision_district",
    "agrovision_season",
    "agrovision_soil",
    "agrovision_water",
):
    st.session_state.setdefault(_key, None)

st.session_state.setdefault("agrovision_voice_advanced", False)
st.session_state.setdefault("agrovision_assumed_fields", [])
st.session_state.setdefault("agrovision_history", [])


# ============================================================
# 3. DATASET-VS-INPUT CHART HELPERS
# ============================================================
def percentile_rank(series: pd.Series, value: float) -> float:
    """Return the share of dataset records at or below the given value."""
    return float((series <= value).mean() * 100.0)


def _theme_altair_chart(chart: alt.Chart) -> alt.Chart:
    """Apply AgroVision's editorial obsidian & champagne theme to any Altair chart."""
    return (
        chart.configure(background="transparent")
        .configure_axis(
            labelColor="#8F8A7E",
            titleColor="#F4EFE6",
            gridColor="rgba(244, 239, 230, 0.08)",
            domainColor="rgba(244, 239, 230, 0.16)",
            tickColor="rgba(244, 239, 230, 0.16)",
            labelFont="JetBrains Mono, Plus Jakarta Sans, sans-serif",
            titleFont="Plus Jakarta Sans, sans-serif",
            labelFontSize=10,
            titleFontSize=11,
            titleFontWeight=600,
            labelPadding=6,
            titlePadding=8,
        )
        .configure_legend(
            labelColor="#F4EFE6",
            titleColor="#D9B46A",
            labelFont="Plus Jakarta Sans, sans-serif",
            titleFont="Plus Jakarta Sans, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
            padding=8,
            orient="bottom",
        )
        .configure_view(stroke=None)
    )


def histogram_with_marker(
    series: pd.Series,
    axis_label: str,
    user_value: float,
    lang: str = DEFAULT_LANGUAGE,
) -> alt.Chart:
    """Draw a dataset histogram and mark the user's own reading on it."""
    counts, edges = np.histogram(series.astype(float), bins=18)
    histogram = pd.DataFrame(
        {
            "value": (edges[:-1] + edges[1:]) / 2,
            "records": counts,
        }
    )

    bars = (
        alt.Chart(histogram)
        .mark_bar(color="#7FD3A0", opacity=0.82, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("value:Q", title=axis_label),
            y=alt.Y("records:Q", title=translate("chart_records", lang)),
            tooltip=[
                alt.Tooltip("value:Q", title=axis_label, format=".2f"),
                alt.Tooltip(
                    "records:Q",
                    title=translate("chart_dataset_records", lang),
                ),
            ],
        )
    )
    marker = (
        alt.Chart(pd.DataFrame({"value": [user_value]}))
        .mark_rule(color="#F2C14E", strokeWidth=2.5, strokeDash=[5, 3])
        .encode(
            x="value:Q",
            tooltip=[
                alt.Tooltip(
                    "value:Q",
                    title=translate("chart_your_value", lang),
                    format=".2f",
                )
            ],
        )
    )
    return _theme_altair_chart((bars + marker).properties(height=156))


# ============================================================
# 4. VOICE ASSISTANT COPY AND QUESTION SETUP
# ============================================================
def voice_bound(value: float) -> str:
    """Format a dataset limit for a spoken question without noisy zeroes."""
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def voice_feature_decimals(feature: str) -> int:
    """Match the number-input precision already used by the farmer form."""
    if feature in INTEGER_FEATURES:
        return 0
    return 2


def voice_ui_copy() -> dict:
    """All visible voice copy, localised for the current page language."""
    return {
        "start": tr("voice_start"),
        "listening": tr("voice_listening"),
        "ready": tr("voice_ready"),
        "reading": tr("voice_reading"),
        "heard": tr("voice_heard"),
        "valueSaved": tr("voice_value_saved"),
        "notUnderstood": tr("voice_not_understood"),
        "outOfRange": tr("voice_out_of_range"),
        "unsupported": tr("voice_unsupported"),
        "permissionError": tr("voice_permission_error"),
        "networkError": tr("voice_network_error"),
        "noSpeech": tr("voice_no_speech"),
        "audioCapture": tr("voice_audio_capture"),
        "languageError": tr("voice_language_error", language=LANGUAGES[LANG]),
        "unknownError": tr("voice_unknown_error"),
        "back": tr("voice_back"),
        "restart": tr("voice_restart"),
        "readAloud": tr("voice_read_aloud"),
        "tip": tr("voice_tip"),
        "completeTitle": clean_text(tr("voice_complete_title")),
        "completeText": tr("voice_complete_text"),
        "valuesHeard": tr("voice_values_heard"),
        "change": tr("voice_change"),
        "recordAgain": tr("voice_record_again"),
        "play": tr("voice_play"),
        "stop": tr("voice_stop"),
        "playAgain": tr("voice_play_again"),
        "speaking": tr("voice_speaking"),
        "ttsUnsupported": tr("voice_tts_unsupported"),
        "step": tr("voice_step"),
        "invalidChoice": tr("voice_invalid_choice"),
    }


def _season_options() -> list[dict]:
    return [
        {
            "value": season,
            "label": season_label(season),
            "aliases": [season, season_label(season)],
        }
        for season in seasons
    ]


def _district_voice_options() -> list[dict]:
    selected_state = st.session_state.get("agrovision_state")
    if selected_state in state_districts:
        districts = state_districts[selected_state]
    else:
        districts = sorted(district_states)
    return [
        {
            "value": district,
            "label": district,
            "aliases": [district, district.replace("&", "and")],
        }
        for district in districts
    ]


def voice_feature_args() -> list[dict]:
    """Build the seven spoken inputs, optionally followed by district/season."""
    question_set = []
    for feature in FEATURES:
        label = feature_display_name(feature, LANG)
        low = float(input_ranges[feature]["min"])
        high = float(input_ranges[feature]["max"])
        question_set.append(
            {
                "key": feature,
                "type": "number",
                "label": label,
                "min": low,
                "max": high,
                "decimals": voice_feature_decimals(feature),
                "prompt": tr(
                    "voice_prompt",
                    field=label,
                    low=voice_bound(low),
                    high=voice_bound(high),
                ),
            }
        )

    if st.session_state.get("agrovision_voice_advanced"):
        district_options = _district_voice_options()
        question_set.append(
            {
                "key": "district",
                "type": "choice",
                "label": tr("voice_district_label"),
                "prompt": tr("voice_prompt_district"),
                "options": district_options,
            }
        )
        question_set.append(
            {
                "key": "season",
                "type": "choice",
                "label": tr("voice_season_label"),
                "prompt": tr("voice_prompt_season"),
                "options": _season_options(),
            }
        )
    return question_set


# ============================================================
# 5. SHARED FUSION-PRESENTATION HELPERS
# ============================================================
def localized_shap_label(feature: object) -> str:
    raw = str(feature or "")
    if raw in FEATURES:
        return feature_display_name(raw, LANG)
    if raw == "soil_type":
        return tr("soil_type_label")
    if raw == "water_source":
        return tr("water_source_label")
    if raw.startswith("season:"):
        return f"{tr('season_label')}: {season_label(raw.split(':', 1)[1].strip())}"
    if raw.startswith("soil_type"):
        return tr("soil_type_label")
    if raw.startswith("water_source"):
        return tr("water_source_label")
    return raw.replace("_", " ").strip().title()


def localized_fertilizer_advice(recommendation: dict) -> list[str]:
    """Localize the rule-based NPK/pH advice carried by the engine."""
    parameter_fit = (
        (recommendation.get("reasons") or {}).get("parameter_fit") or []
    )
    lines: list[str] = []
    for item in parameter_fit:
        field = str(item.get("field", ""))
        if field not in {"N", "P", "K", "ph"}:
            continue
        status = str(item.get("status", "unknown"))
        ideal = item.get("ideal_range") or []
        value = item.get("value")
        range_text = str(item.get("range_text") or "—")
        field_label = feature_display_name(field, LANG)
        if field == "ph":
            if status == "in-range":
                lines.append(tr("advice_ph_ok", range=range_text))
            elif status == "borderline":
                lines.append(tr("advice_ph_borderline", range=range_text))
            else:
                try:
                    number = float(value)
                    low, high = float(ideal[0]), float(ideal[1])
                except (IndexError, TypeError, ValueError):
                    lines.append(tr("advice_unknown", field=field_label))
                    continue
                key = "advice_ph_low" if number < low else "advice_ph_high"
                lines.append(tr(key, range=range_text))
            continue

        if status == "in-range":
            lines.append(
                tr("advice_npk_ok", field=field_label, range=range_text)
            )
        elif status == "borderline":
            lines.append(
                tr("advice_npk_borderline", field=field_label, range=range_text)
            )
        else:
            try:
                number = float(value)
                low, high = float(ideal[0]), float(ideal[1])
            except (IndexError, TypeError, ValueError):
                lines.append(tr("advice_unknown", field=field_label))
                continue
            key = "advice_npk_low" if number < low else "advice_npk_high"
            lines.append(tr(key, field=field_label, range=range_text))
    return lines


def algorithm_name(algorithm: dict) -> str:
    """Localized name for one algorithm in the compare panel."""
    key = str(algorithm.get("key", ""))
    kind = str(algorithm.get("kind", ""))
    if key == "core_single":
        return f"{tr('stage_core')} — {tr('model_rf_isotonic')}"
    if key == "core_ensemble":
        return f"{tr('stage_core')} — {tr('model_soft_voting')}"
    if key.startswith("context_") and kind == "context":
        member = key.removeprefix("context_")
        if member == "soft_voting":
            return f"{tr('stage_context')} — {tr('model_soft_voting')}"
        labels = {
            "lightgbm": tr("model_lightgbm"),
            "random_forest": model_display_name("Random Forest", LANG),
            "logistic_regression": tr("model_logistic_regression"),
        }
        return f"{tr('stage_context')} — {labels.get(member, member.replace('_', ' ').title())}"
    if kind == "econ":
        return tr("compare_econ_name")
    return str(algorithm.get("name", ""))


def _podium_cards(result: dict) -> list[dict]:
    cards: list[dict] = []
    for recommendation in result.get("recommendations", [])[:3]:
        confidence = str(recommendation.get("confidence", ""))
        profit = str(recommendation.get("indicative_profit", ""))
        risk = str(recommendation.get("indicative_risk", ""))
        limited = recommendation.get("limited_data") or []
        badges = [
            {
                "text": tr("confidence_badge", level=level_label(confidence)),
                "tone": tone_for_level(confidence),
            },
            {
                "text": tr("profit_chip", level=level_label(profit)),
                "tone": tone_for_level(profit),
            },
            {
                "text": tr("risk_chip", level=level_label(risk)),
                "tone": "warn" if risk == "High" else tone_for_level(risk),
            },
        ]
        if limited:
            badges.append(
                {
                    "text": tr("limited_data_heading"),
                    "tone": "warn",
                }
            )
        fit_chips = []
        for item in (recommendation.get("reasons") or {}).get("parameter_fit", [])[:3]:
            status = str(item.get("status", "unknown"))
            fit_chips.append(
                {
                    "text": (
                        f"{feature_display_name(str(item.get('field', '')), LANG)}: "
                        f"{tr('parameter_fit_good' if status == 'in-range' else 'parameter_fit_warn' if status == 'borderline' else 'parameter_fit_bad')}"
                    ),
                    "in_iqr": status == "in-range",
                }
            )
        cards.append(
            {
                "rank": int(recommendation.get("rank", len(cards) + 1)),
                "rank_label": tr("suggestion", rank=int(recommendation.get("rank", len(cards) + 1))),
                "crop_key": str(recommendation.get("crop", "")),
                "crop_name": crop_display_name(str(recommendation.get("crop", "")), LANG),
                "score": float(recommendation.get("score", 0.0)),
                "score_caption": tr("fusion_score_caption"),
                "why_chips": fit_chips,
                "badges": badges,
                "suitable_seasons": [
                    season_label(season)
                    for season in recommendation.get("suitable_seasons", [])[:4]
                ],
                "seasons_label": tr("suitable_seasons_heading"),
            }
        )
    return cards


def _legacy_podium(input_values: dict) -> None:
    input_row = pd.DataFrame(
        [
            {
                "N": input_values["N"],
                "P": input_values["P"],
                "K": input_values["K"],
                "temperature": input_values["temperature"],
                "humidity": input_values["humidity"],
                "ph": input_values["ph"],
                "rainfall": input_values["rainfall"],
            }
        ],
        columns=FEATURES,
    )
    prediction = predict_crops(bundle, input_row)
    input_series = input_row.iloc[0]
    cards = []
    for rank, index in enumerate(prediction["top_indices"], start=1):
        raw_crop = str(prediction["crop_names"][index])
        cards.append(
            {
                "rank": rank,
                "rank_label": tr("suggestion", rank=rank),
                "crop_key": raw_crop,
                "crop_name": crop_display_name(raw_crop, LANG),
                "score": float(prediction["probabilities"][index]),
                "score_caption": tr("crop_score_caption"),
                "why_chips": compute_why_chips(
                    raw_crop,
                    input_series,
                    data,
                    LANG,
                    feature_display_name,
                ),
            }
        )
    render_legacy_podium(cards)
    st.caption(clean_text(tr("legacy_result_caption")))


def _fusion_speech(result: dict, fertilizer_tip: str) -> str:
    recommendations = result.get("recommendations", [])
    names = [
        crop_display_name(str(row.get("crop", "")), LANG)
        for row in (recommendations + [{}] * 3)[:3]
    ]
    scores = [
        f"{float(row.get('score', 0.0)) * 100:.0f}"
        for row in (recommendations + [{}] * 3)[:3]
    ]
    confidence = level_label(
        (recommendations[0] if recommendations else {}).get("confidence", "")
    )
    return tr(
        "voice_result_speech_fusion",
        first=names[0],
        first_pct=scores[0],
        confidence=confidence,
        second=names[1],
        second_pct=scores[1],
        third=names[2],
        third_pct=scores[2],
        tip=fertilizer_tip,
    )


def _render_figure(path: Path, caption: str) -> None:
    if path.exists():
        st.markdown('<div class="av-insight-figure">', unsafe_allow_html=True)
        st.image(str(path), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption(clean_text(caption))
    else:
        st.info(tr("figure_missing", path=str(path.relative_to(PROJECT_DIR))))


def _section_note(text: str) -> None:
    st.markdown(
        f'<div class="av-insight-note">{escape(clean_text(text))}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 6. APPLY THEME
# ============================================================
try:
    theme_css = THEME_FILE.read_text(encoding="utf-8")
except OSError:
    theme_css = ""

st.markdown(f"<style>\n{theme_css}\n</style>", unsafe_allow_html=True)


# ============================================================
# 7. HISTORY RESTORE (before any form widgets are rendered)
# ============================================================
def _restore_history_item(item: dict) -> None:
    inputs = item.get("inputs", {}) or {}
    for feature in FEATURES:
        if feature in inputs:
            value = _coerce_input(feature, inputs[feature])
            st.session_state[INPUT_KEYS[feature]] = value
            st.session_state[SLIDER_KEYS[feature]] = value
            st.session_state[NUM_KEYS[feature]] = value
    for field, key in (
        ("soil_type", "agrovision_soil"),
        ("water_source", "agrovision_water"),
    ):
        if inputs.get(field) in (SOIL_TYPES if field == "soil_type" else WATER_SOURCES):
            st.session_state[key] = inputs[field]
    if inputs.get("season") in seasons:
        st.session_state["agrovision_season"] = inputs["season"]
    district = item.get("district") or inputs.get("district")
    state = item.get("state") or inputs.get("state")
    if state in state_districts:
        st.session_state["agrovision_state"] = state
    if district:
        st.session_state["agrovision_district"] = district
        if st.session_state.get("agrovision_state") not in state_districts and district in district_states:
            st.session_state["agrovision_state"] = district_states[district][0]
    st.session_state["agrovision_assumed_fields"] = list(
        item.get("assumed_fields", []) or []
    )
    st.session_state["agrovision_rerun_pending"] = True


# ============================================================
# 8. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        f"""
        <div class="av-side-brand">
            <div class="av-side-emblem">{icon("sprout", size=22, stroke=1.8)}</div>
            <div>
                <div class="av-side-wordmark">AgroVision</div>
                <div class="av-side-tag">{escape(clean_text(tr("tagline")))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="sidebar_language"):
        chosen_language = st.menu_button(
            LANGUAGES[LANG],
            options=list(LANGUAGES),
            format_func=lambda code: LANGUAGES[code],
            key="language_menu",
            help=tr("language_help"),
            type="secondary",
            width="stretch",
        )
        if chosen_language and chosen_language != LANG:
            st.session_state["language"] = chosen_language
            st.rerun()

    st.components.v1.html(
        '<button style="background:transparent;border:1px solid rgba(244,239,230,0.13);color:#f4efe6;padding:0.45rem 0.9rem;border-radius:999px;font-size:0.72rem;cursor:pointer;font-family:inherit;margin-top:0.35rem;" onclick="window.parent.replayAgroVisionIntro?.()">↻ Replay Intro</button>',
        height=44,
    )

    st.components.v1.html(
        '<div style="margin-top:0.75rem;padding:0.85rem;border-radius:12px;border:1px dashed rgba(244,239,230,0.13);background:rgba(217,180,106,0.06);">'
        '<div style="font-family:Plus Jakarta Sans,Inter,sans-serif;font-size:0.78rem;font-weight:700;color:#f4efe6;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.45rem;">Install / Add to Home Screen</div>'
        '<button id="av-install-btn" style="background:linear-gradient(135deg,#EAD098,#D9B46A);border:none;border-radius:999px;color:#070908;padding:0.45rem 1rem;font-weight:700;font-size:0.78rem;cursor:pointer;width:100%;margin-bottom:0.4rem;">Install App</button>'
        '<div style="font-family:Plus Jakarta Sans,Inter,sans-serif;font-size:0.68rem;color:#d6cebf;line-height:1.45;">'
        '<b>Android (Chrome):</b> tap "Install App" above, or menu &rarr; Add to Home Screen.<br>'
        '<b>iOS (Safari):</b> tap Share &rarr; "Add to Home Screen."<br>'
        '<i>Streamlit is not an offline PWA — this is a home-screen shortcut that still needs internet.</i>'
        '</div>'
        '</div>'
        '<script>'
        '(function(){var b=document.getElementById("av-install-btn");if(!b)return;'
        'b.onclick=function(){try{window.parent.avInstallApp?.()}catch(e){}};'
        'var p=window.parent;p.addEventListener?p.addEventListener("av-install-ready",function(){b.style.display="inline-block"},{once:true}):0;'
        'b.style.display=(p.navigator&&/Android/.test(p.navigator.userAgent))?"inline-block":"none";'
        '})();'
        '</script>',
        height=210,
    )

    st.markdown("---")

st.sidebar.markdown(f"#### {escape(clean_text(tr('help_quick_start')))}")
st.sidebar.caption(clean_text(tr("help_caption")))
st.sidebar.caption(clean_text(tr("sidebar_listen_caption")))
with st.sidebar:
    render_voice_speaker(
        lang=LANG,
        text=help_guide_speech(),
        speech_id=f"sidebar-help-{LANG}",
        copy=voice_ui_copy(),
        auto_speak=False,
        compact=True,
        button_label=clean_text(tr("sidebar_read_aloud")),
        status_label=clean_text(tr("sidebar_speaking")),
        key="agrovision_sidebar_help_speaker",
    )

timeline_items = "".join(
    f'<div class="av-timeline-item">'
    f'<div class="av-timeline-node">{step}</div>'
    f'<div>'
    f'<div class="av-timeline-title">{escape(clean_text(tr(f"help_step{step}_title")))}</div>'
    f'<div class="av-timeline-text">{clean_text(tr(f"help_step{step}_text"))}</div>'
    f'</div>'
    f'</div>'
    for step in range(1, 5)
)
st.sidebar.markdown(f'<div class="av-timeline">{timeline_items}</div>', unsafe_allow_html=True)

st.sidebar.markdown(
    f'<div class="av-sidebar-tip">{icon("lightbulb", size=16, stroke=1.75)}<div>{clean_text(tr("help_tip"))}</div></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    f'<div class="av-sidebar-tip">{icon("mic", size=16, stroke=1.75)}<div>{clean_text(tr("help_voice_tip"))}</div></div>',
    unsafe_allow_html=True,
)
st.sidebar.caption(clean_text(tr("help_footer")))

st.sidebar.markdown("---")
st.sidebar.markdown(f"#### {escape(clean_text(tr('history_heading')))}")
st.sidebar.caption(clean_text(tr("history_caption")))
history = st.session_state.setdefault("agrovision_history", [])
if not history:
    st.sidebar.caption(clean_text(tr("history_empty")))
else:
    for item in history:
        item_id = str(item.get("id", ""))
        top = item.get("top", {}) or {}
        top_crop = crop_display_name(str(top.get("crop", "")), LANG)
        meta = tr(
            "history_item_meta",
            crop=top_crop,
            score=f"{float(top.get('score', 0.0)) * 100:.1f}",
            confidence=level_label(top.get("confidence", "")),
        )
        st.sidebar.markdown(
            f'<div class="av-history-item"><strong>{escape(clean_text(meta))}</strong>'
            f'<span>{escape(clean_text(str(item.get("timestamp", ""))[:16].replace("T", " ")))}'
            f' · {escape(clean_text(season_label(item.get("season") or "")))}'
            f' · {escape(clean_text(str(item.get("district") or "")))}</span></div>',
            unsafe_allow_html=True,
        )
        rerun_col, delete_col = st.sidebar.columns(2)
        if rerun_col.button(
            tr("history_rerun"),
            key=f"history_rerun_{item_id}",
            width="stretch",
        ):
            _restore_history_item(item)
            st.rerun()
        if delete_col.button(
            tr("history_delete"),
            key=f"history_delete_{item_id}",
            width="stretch",
        ):
            st.session_state["agrovision_history"] = [
                entry for entry in history if str(entry.get("id")) != item_id
            ]
            st.rerun()

    if st.sidebar.button(
        tr("history_clear_all"),
        key="history_clear_all",
        width="stretch",
    ):
        st.session_state["agrovision_history"] = []
        st.rerun()

    download_left, download_right = st.sidebar.columns(2)
    download_left.download_button(
        tr("history_download_csv"),
        data=history_export_csv(history),
        file_name="agrovision_history.csv",
        mime="text/csv",
        key="history_download_csv",
        width="stretch",
    )
    download_right.download_button(
        tr("history_download_json"),
        data=history_export_json(history),
        file_name="agrovision_history.json",
        mime="application/json",
        key="history_download_json",
        width="stretch",
    )

st.sidebar.markdown("---")
st.sidebar.markdown(f"#### {escape(clean_text(tr('sidebar_your_dataset')))}")
st.sidebar.metric(tr("sidebar_district_profiles"), f"{len(profile):,}")
st.sidebar.metric(tr("metric_candidate_crops"), f"{candidate_count}")
st.sidebar.metric(tr("metric_languages"), f"{len(LANGUAGES)}")
st.sidebar.caption(clean_text(tr("sidebar_fusion_caption")))


# ============================================================
# 9. HERO HEADER AND PROJECT FACTS
# ============================================================
render_hero(
    kicker=tr("hero_kicker"),
    title_html=tr("hero_title"),
    subtitle=tr("hero_text"),
    meta_tag=tr("hero_tag"),
    cta_primary="Get Top 3 Recommendations",
    cta_secondary="How It Works",
    cta_primary_action="scroll-form",
    cta_secondary_action="open-insights",
)

render_stat_row(
    [
        {
            "label": tr("metric_candidate_crops"),
            "value": f"{candidate_count}",
            "count_to": candidate_count,
            "icon": "sprout",
            "tone": "green",
            "badge": "CROPS",
        },
        {
            "label": tr("sidebar_district_profiles"),
            "value": f"{len(profile):,}",
            "count_to": len(profile),
            "icon": "database",
            "tone": "gold",
            "badge": "PROFILE",
        },
        {
            "label": tr("metric_fusion_stages"),
            "value": "3",
            "count_to": 3,
            "icon": "layers",
            "tone": "soil",
            "badge": "CORE·CTX·ECON",
        },
        {
            "label": tr("metric_languages"),
            "value": f"{len(LANGUAGES)}",
            "count_to": len(LANGUAGES),
            "icon": "activity",
            "tone": "green",
            "badge": "EN·TE·TA·HI·KN",
        },
    ],
    columns=4,
)


# ============================================================
# 10. MAIN TABS
# ============================================================
farmer_tab, judges_tab, about_tab = st.tabs(
    [
        clean_text(tr("tab_crop")),
        clean_text(tr("tab_insights")),
        clean_text(tr("tab_about")),
    ]
)


# ============================================================
# 11. CROP ADVISOR
# ============================================================
with farmer_tab:
    render_section_header(
        tr("form_heading"),
        tr("form_subtitle"),
        icon_name="sliders",
        anchor_id="agrovision-form-anchor",
    )

    feature_quartiles = {
        feat: (float(data[feat].quantile(0.25)), float(data[feat].quantile(0.75)))
        for feat in FEATURES
    }

    def _sync_assumed_after_edit(feature: str) -> None:
        st.session_state["agrovision_assumed_fields"] = [
            field
            for field in st.session_state.get("agrovision_assumed_fields", [])
            if field != feature
        ]

    def _on_slider_change(feature: str) -> None:
        value = float(st.session_state[SLIDER_KEYS[feature]])
        st.session_state[INPUT_KEYS[feature]] = value
        st.session_state[NUM_KEYS[feature]] = value
        _sync_assumed_after_edit(feature)

    def _on_input_change(feature: str) -> None:
        value = float(st.session_state[NUM_KEYS[feature]])
        st.session_state[INPUT_KEYS[feature]] = value
        st.session_state[SLIDER_KEYS[feature]] = value
        _sync_assumed_after_edit(feature)

    def _apply_district_averages() -> None:
        state = st.session_state.get("agrovision_state")
        district = st.session_state.get("agrovision_district")
        season = st.session_state.get("agrovision_season")
        if not (state and district and season):
            st.session_state["agrovision_autofill_status"] = "need_selection"
            return
        values = district_average(profile, state, district, season)
        if not values:
            st.session_state["agrovision_autofill_status"] = "unavailable"
            return
        for feature in FEATURES:
            value = _coerce_input(feature, values[feature])
            st.session_state[INPUT_KEYS[feature]] = value
            st.session_state[SLIDER_KEYS[feature]] = value
            st.session_state[NUM_KEYS[feature]] = value
        st.session_state["agrovision_assumed_fields"] = list(AUTOFILL_FIELDS)
        st.session_state["agrovision_autofill_status"] = "applied"

    voice_copy = voice_ui_copy()
    form_column, voice_column = st.columns([1.58, 1.0], gap="large")

    # The voice guide is rendered before the form widgets so a completed
    # conversation can safely write every widget key for this run.
    with voice_column:
        with st.container(key="voice_side_card"):
            render_card_header(
                tr("voice_heading"),
                LANGUAGES[LANG],
                icon_name="mic",
                tone="gold",
            )
            st.caption(clean_text(tr("voice_subtitle")))
            st.caption(clean_text(tr("voice_language_hint", language=LANGUAGES[LANG])))
            st.toggle(
                tr("voice_advanced_toggle"),
                key="agrovision_voice_advanced",
                help=tr("advanced_auto_help"),
            )
            voice_result = render_voice_guide(
                lang=LANG,
                language_name=LANGUAGES[LANG],
                features=voice_feature_args(),
                copy=voice_copy,
                key="agrovision_voice_guide",
            )

            if isinstance(voice_result, dict) and voice_result.get("status") == "done":
                voice_ts = voice_result.get("ts")
                if voice_ts and voice_ts != st.session_state.get("agrovision_voice_last_ts"):
                    st.session_state["agrovision_voice_last_ts"] = voice_ts
                    raw_values = voice_result.get("values") or {}
                    spoken_values = sanitize_voice_values(
                        raw_values, input_ranges, FEATURES
                    )
                    if spoken_values:
                        for feature, spoken_value in spoken_values.items():
                            value = _coerce_input(feature, spoken_value)
                            st.session_state[INPUT_KEYS[feature]] = value
                            st.session_state[SLIDER_KEYS[feature]] = value
                            st.session_state[NUM_KEYS[feature]] = value
                        st.session_state["agrovision_assumed_fields"] = [
                            field
                            for field in st.session_state.get("agrovision_assumed_fields", [])
                            if field not in spoken_values
                        ]
                        spoken_choices = sanitize_voice_choices(
                            raw_values,
                            {
                                "district": sorted(district_states),
                                "season": list(seasons),
                            },
                        )
                        if spoken_choices.get("season") in seasons:
                            st.session_state["agrovision_season"] = spoken_choices["season"]
                        if spoken_choices.get("district") in district_states:
                            district = spoken_choices["district"]
                            st.session_state["agrovision_district"] = district
                            states_for_district = district_states[district]
                            if st.session_state.get("agrovision_state") not in states_for_district:
                                st.session_state["agrovision_state"] = states_for_district[0]
                        st.session_state["agrovision_voice_autosubmit"] = True
                    else:
                        st.warning(tr("voice_values_error"))

    def _render_feature_input(feature: str, target_col, step: float, fmt: str | None) -> float:
        min_v = float(input_ranges[feature]["min"])
        max_v = float(input_ranges[feature]["max"])
        q25, q75 = feature_quartiles[feature]
        unit = FEATURE_UNITS[feature]
        label = feature_display_name(feature, LANG)
        assumed_label = (
            tr("assumed_badge")
            if feature in st.session_state.get("agrovision_assumed_fields", [])
            else ""
        )

        with target_col:
            render_input_meta(label, unit, FEATURE_ICONS[feature], assumed_label=assumed_label)
            st.slider(
                label,
                min_value=min_v,
                max_value=max_v,
                step=step,
                key=SLIDER_KEYS[feature],
                on_change=_on_slider_change,
                args=(feature,),
                label_visibility="collapsed",
            )
            num_kwargs: dict = {
                "label": f"{label} ({unit})",
                "min_value": min_v,
                "max_value": max_v,
                "step": step,
                "key": NUM_KEYS[feature],
                "on_change": _on_input_change,
                "args": (feature,),
                "help": tr(f"input_help_{feature.lower()}"),
            }
            if fmt is not None:
                num_kwargs["format"] = fmt
            val = float(st.number_input(**num_kwargs))
            render_range_bar(
                value=val,
                min_val=min_v,
                max_val=max_v,
                q25=q25,
                q75=q75,
                unit=unit,
                decimals=0 if feature in INTEGER_FEATURES else 2,
            )
        return val

    with form_column:
        with st.expander(tr("advanced_expander"), expanded=False):
            st.caption(clean_text(tr("advanced_caption")))
            advanced_left, advanced_right = st.columns(2, gap="medium")
            with advanced_left:
                selected_state = st.selectbox(
                    tr("state_label"),
                    options=[None, *states],
                    key="agrovision_state",
                    format_func=lambda value: (
                        tr("auto_option") if value is None else str(value).title()
                    ),
                    help=tr("state_help"),
                )
                if selected_state in state_districts:
                    district_options = state_districts[selected_state]
                else:
                    district_options = []
                if st.session_state.get("agrovision_district") not in district_options:
                    st.session_state["agrovision_district"] = None
                st.selectbox(
                    tr("district_label"),
                    options=[None, *district_options],
                    key="agrovision_district",
                    format_func=lambda value: (
                        tr("auto_option") if value is None else str(value)
                    ),
                    help=tr("district_help"),
                    disabled=not bool(district_options),
                )
                st.selectbox(
                    tr("season_label"),
                    options=[None, *seasons],
                    key="agrovision_season",
                    format_func=lambda value: (
                        tr("auto_option") if value is None else season_label(value)
                    ),
                )
            with advanced_right:
                st.selectbox(
                    tr("soil_type_label"),
                    options=[None, *SOIL_TYPES],
                    key="agrovision_soil",
                    format_func=lambda value: (
                        tr("auto_option") if value is None else soil_label(value)
                    ),
                    help=tr("advanced_auto_help"),
                )
                st.selectbox(
                    tr("water_source_label"),
                    options=[None, *WATER_SOURCES],
                    key="agrovision_water",
                    format_func=lambda value: (
                        tr("auto_option") if value is None else water_label(value)
                    ),
                    help=tr("advanced_auto_help"),
                )
            st.button(
                tr("use_district_averages"),
                key="apply_district_averages",
                on_click=_apply_district_averages,
                help=tr("use_district_averages_help"),
                width="stretch",
            )
            autofill_status = st.session_state.get("agrovision_autofill_status")
            if autofill_status == "applied":
                st.success(tr("district_averages_applied"))
            elif autofill_status == "need_selection":
                st.warning(tr("district_averages_need_selection"))
            elif autofill_status == "unavailable":
                st.warning(tr("district_average_unavailable"))
            if st.session_state.get("agrovision_assumed_fields"):
                st.caption(clean_text(tr("assumed_fields_caption")))

        with st.container(key="soil_card"):
            render_card_header(
                tr("soil_heading"),
                "N · P · K · pH",
                icon_name="flask",
                tone="soil",
            )
            soil_row_1 = st.columns(2, gap="medium")
            n_value = _render_feature_input("N", soil_row_1[0], 1.0, "%.0f")
            p_value = _render_feature_input("P", soil_row_1[1], 1.0, "%.0f")
            soil_row_2 = st.columns(2, gap="medium")
            k_value = _render_feature_input("K", soil_row_2[0], 1.0, "%.0f")
            ph_value = _render_feature_input("ph", soil_row_2[1], 0.01, "%.2f")

        with st.container(key="climate_card"):
            render_card_header(
                tr("climate_heading"),
                "°C · % · mm",
                icon_name="sun",
                tone="green",
            )
            climate_row_1 = st.columns(2, gap="medium")
            temperature_value = _render_feature_input("temperature", climate_row_1[0], 0.1, "%.2f")
            humidity_value = _render_feature_input("humidity", climate_row_1[1], 0.1, "%.2f")
            climate_row_2 = st.columns(1)
            rainfall_value = _render_feature_input("rainfall", climate_row_2[0], 0.1, "%.2f")

        st.caption(clean_text(tr("input_limits_caption")))
        with st.container(key="submit_wrap"):
            submitted = st.button(
                clean_text(tr("submit_button")),
                type="primary",
                width="stretch",
                key="agrovision_submit_btn",
            )

    rerun_pending = bool(st.session_state.pop("agrovision_rerun_pending", False))
    voice_autosubmit = bool(st.session_state.pop("agrovision_voice_autosubmit", False))
    submitted = bool(submitted or voice_autosubmit or rerun_pending)

    if submitted:
        loading_slot = st.empty()
        loading_slot.markdown(
            f'<div class="av-analyzing-card">{sprout_spinner_svg()}'
            f'<span class="av-analyzing-text">{escape(clean_text(tr("analyzing_text")))}</span></div>',
            unsafe_allow_html=True,
        )
        payload: dict = {
            feature: float(st.session_state[INPUT_KEYS[feature]])
            for feature in FEATURES
        }
        if st.session_state.get("agrovision_state") in state_districts:
            payload["state"] = st.session_state["agrovision_state"]
            if st.session_state.get("agrovision_district"):
                payload["district"] = st.session_state["agrovision_district"]
        if st.session_state.get("agrovision_season") in seasons:
            payload["season"] = st.session_state["agrovision_season"]
        if st.session_state.get("agrovision_soil") in SOIL_TYPES:
            payload["soil_type"] = st.session_state["agrovision_soil"]
        if st.session_state.get("agrovision_water") in WATER_SOURCES:
            payload["water_source"] = st.session_state["agrovision_water"]

        result = cached_recommend(payload)
        result_counter = int(st.session_state.get("agrovision_result_counter", 0)) + 1
        st.session_state["agrovision_result_counter"] = result_counter
        assumed_fields = list(st.session_state.get("agrovision_assumed_fields", []))
        st.session_state["agrovision_last_result"] = {
            "payload": payload,
            "result": result,
            "assumed_fields": assumed_fields,
            "result_id": result_counter,
        }
        history_item = build_history_item(payload, result, assumed_fields)
        st.session_state["agrovision_history"] = append_history(
            st.session_state.get("agrovision_history", []),
            history_item,
            HISTORY_MAX,
        )
        st.session_state["agrovision_speak_new"] = True
        loading_slot.empty()

    last_result = st.session_state.get("agrovision_last_result")
    if last_result is not None:
        result = last_result["result"]
        payload = last_result["payload"]
        assumed_fields = last_result.get("assumed_fields", [])
        st.markdown("---")
        render_section_header(
            tr("result_heading"),
            tr("result_subtitle_fusion"),
            icon_name="award",
        )

        render_podium(_podium_cards(result))

        season_filter = result.get("season_filter") or {}
        if season_filter.get("requested"):
            st.caption(
                clean_text(
                    tr(
                        "season_filter_note",
                        kept=season_filter.get("kept", 0),
                        candidate_count=result.get("candidate_count", candidate_count),
                        season=season_label(season_filter.get("requested")),
                    )
                )
            )
        st.caption(clean_text(tr("fusion_result_tab_caption")))

        recommendations = result.get("recommendations", [])
        if recommendations:
            selected_crop = st.selectbox(
                tr("detail_select_label"),
                options=[row.get("crop") for row in recommendations],
                format_func=lambda crop: next(
                    (
                        f"#{row.get('rank')} · {crop_display_name(str(row.get('crop')), LANG)} · "
                        f"{float(row.get('score', 0.0)) * 100:.1f}%"
                        for row in recommendations
                        if row.get("crop") == crop
                    ),
                    str(crop),
                ),
                key="agrovision_detail_crop",
            )
            recommendation = next(
                (
                    row
                    for row in recommendations
                    if row.get("crop") == selected_crop
                ),
                recommendations[0],
            )
            detail_left, detail_right = st.columns([1.0, 1.0], gap="large")
            with detail_left:
                st.markdown(f"#### {escape(clean_text(tr('stage_scores_heading')))}")
                render_stage_scores(recommendation=recommendation, tr=tr)
                render_parameter_fit(
                    parameter_fit=(recommendation.get("reasons") or {}).get("parameter_fit", []),
                    lang=LANG,
                    tr=tr,
                    feature_label_fn=feature_display_name,
                    title=tr("parameter_fit_heading"),
                    caption=tr("parameter_fit_caption"),
                )
            with detail_right:
                render_season_and_flags(recommendation=recommendation, tr=tr)
                shap_items = cached_shap_reasons(payload, str(recommendation.get("crop", "")))
                render_shap_factors(
                    shap_items=shap_items,
                    lang=LANG,
                    tr=tr,
                    feature_label_fn=lambda feature, _lang: localized_shap_label(feature),
                    title=tr("shap_heading"),
                    caption=tr("shap_caption"),
                )
                render_fertilizer_advice(
                    advice=localized_fertilizer_advice(recommendation),
                    title=tr("fertilizer_heading"),
                    caption=tr("fertilizer_caption"),
                )

            show_assumed = list(result.get("assumed_inputs") or [])
            extra_assumed = [
                field
                for field in assumed_fields
                if field not in {str(item.get("field")) for item in show_assumed}
            ]
            render_assumed_inputs(
                assumed=show_assumed,
                extra_fields=extra_assumed,
                lang=LANG,
                tr=tr,
                feature_label_fn=feature_display_name,
                title=tr("assumed_result_heading"),
                caption=tr("assumed_result_caption"),
                extra_values=payload,
            )

            with st.expander(tr("compare_models_heading"), expanded=False):
                st.caption(clean_text(tr("compare_models_subtitle")))
                render_compare_models(
                    algorithms=result.get("individual_algorithms", []),
                    lang=LANG,
                    tr=tr,
                    crop_label_fn=crop_display_name,
                    name_fn=algorithm_name,
                )

            render_fusion_disclaimer(
                text=tr("fusion_disclaimer_text"),
                title=tr("fusion_disclaimer_heading"),
                tr=tr,
                foot=tr("result_assumed_note", fields=", ".join(assumed_fields))
                if assumed_fields
                else "",
            )

            st.toggle(
                tr("legacy_toggle"),
                key="agrovision_legacy_result",
            )
            if st.session_state.get("agrovision_legacy_result"):
                st.markdown(f"#### {escape(clean_text(tr('legacy_models_heading')))}")
                _legacy_podium(payload)

        st.markdown("---")
        render_section_header(
            tr("voice_read_heading"),
            tr("voice_read_subtitle_fusion"),
            icon_name="volume",
        )
        if recommendations:
            first_tip = localized_fertilizer_advice(recommendations[0])
            fertilizer_tip = first_tip[0] if first_tip else tr("advice_unknown", field=tr("stage_core"))
            speech_text = _fusion_speech(result, fertilizer_tip)
            render_voice_speaker(
                lang=LANG,
                text=speech_text,
                speech_id=f"{last_result.get('result_id', 'result')}-{LANG}",
                copy=voice_copy,
                auto_speak=bool(st.session_state.pop("agrovision_speak_new", False)),
                key="agrovision_voice_speaker",
            )
    else:
        st.info(clean_text(tr("no_result_info")))

    render_video_showcase(
        kicker="02 // FIELD TO FUSION ENGINE",
        title=tr("about_fusion_heading"),
        description=tr("about_fusion_text"),
        specs=[
            (tr("metric_candidate_crops"), f"{candidate_count}"),
            (tr("sidebar_district_profiles"), f"{len(profile):,}"),
            (tr("stage_core"), "40%"),
            (tr("stage_context"), "50%"),
        ],
    )


# ============================================================
# 12. MODEL INSIGHTS
# ============================================================
with judges_tab:
    render_section_header(
        tr("insights_heading"),
        tr("insights_fusion_subtitle"),
        icon_name="bar-chart",
        anchor_id="agrovision-insights-anchor",
    )

    report_data = load_report_data()
    core_metrics = report_data["core_metrics_json"]
    fusion_metrics = report_data["fusion_metrics_json"]
    context_metrics = report_data["context_metrics_json"]
    legacy_metrics = report_data["legacy_metrics_json"]
    core_csv = report_data["core_metrics_csv"]
    context_csv = report_data["context_metrics_csv"]
    robustness = report_data["robustness"]
    feature_importance = report_data["feature_importance"]
    figures = report_data["figures"]

    selected = fusion_metrics.get("selected", {}) or {}
    validation = selected.get("validation", {}) or {}
    weights = selected.get("weights", {}) or {}

    render_stat_row(
        [
            {
                "label": tr("metric_core_test_top1"),
                "value": f"{float((core_metrics.get('selected', {}).get('best_single', {}) or {}).get('val_metrics', {}).get('top1', 0.0)) * 100:.2f}%",
                "count_to": float((core_metrics.get("selected", {}).get("best_single", {}) or {}).get("val_metrics", {}).get("top1", 0.0)) * 100,
                "decimals": 2,
                "suffix": "%",
                "icon": "award",
                "tone": "gold",
                "badge": "CORE",
            },
            {
                "label": tr("metric_fusion_top1"),
                "value": f"{float(validation.get('top1', 0.0)) * 100:.2f}%",
                "count_to": float(validation.get("top1", 0.0)) * 100,
                "decimals": 2,
                "suffix": "%",
                "icon": "layers",
                "tone": "green",
                "badge": "FUSION",
            },
            {
                "label": tr("metric_fusion_top3"),
                "value": f"{float(validation.get('top3', 0.0)) * 100:.2f}%",
                "count_to": float(validation.get("top3", 0.0)) * 100,
                "decimals": 2,
                "suffix": "%",
                "icon": "activity",
                "tone": "green",
                "badge": "TOP-3",
            },
            {
                "label": tr("metric_fusion_mrr"),
                "value": f"{float(validation.get('mrr', 0.0)):.3f}",
                "count_to": float(validation.get("mrr", 0.0)),
                "decimals": 3,
                "icon": "compass",
                "tone": "soil",
                "badge": "MRR",
            },
        ],
        columns=4,
    )
    st.caption(clean_text(tr("fusion_protocol_caption",
                             top1=f"{float(validation.get('top1', 0.0)) * 100:.1f}%",
                             top3=f"{float(validation.get('top3', 0.0)) * 100:.1f}%",
                             mrr=f"{float(validation.get('mrr', 0.0)):.3f}")))

    st.markdown("---")
    render_section_header(
        tr("insights_fusion_heading"),
        tr("insights_fusion_subtitle"),
        icon_name="layers",
    )

    weight_columns = st.columns(3, gap="medium")
    for column, (stage_key, label_key, icon_name, weight) in zip(
        weight_columns,
        (
            ("core", "stage_core", "sprout", weights.get("core", 0.0)),
            ("context", "stage_context", "compass", weights.get("context", 0.0)),
            ("econ", "stage_econ", "bar-chart", weights.get("econ", 0.0)),
        ),
    ):
        with column:
            st.metric(
                tr(label_key),
                f"{float(weight) * 100:.0f}%",
                help=tr("fusion_weights_caption"),
            )
    st.caption(clean_text(tr("fusion_weights_caption")))

    st.markdown("---")
    render_section_header(
        tr("model_compare_heading"),
        tr("model_compare_subtitle"),
        icon_name="bar-chart",
    )

    comparison = core_csv.copy()
    comparison["Model"] = comparison["display_name"].map(
        lambda name: model_display_name(str(name), LANG)
    )
    legacy_candidates = {"decision_tree", "knn", "svm", "random_forest"}
    final_candidates = {"final_single", "final_ensemble"}

    def _model_group(row: pd.Series) -> str:
        candidate = str(row.get("candidate", ""))
        if candidate in final_candidates:
            return tr("model_group_final")
        if str(row.get("kind", "")) == "ensemble":
            return tr("model_group_ensemble")
        if candidate in legacy_candidates:
            return tr("model_group_old")
        return tr("model_group_new")

    group_order = {
        tr("model_group_old"): 0,
        tr("model_group_new"): 1,
        tr("model_group_ensemble"): 2,
        tr("model_group_final"): 3,
    }
    comparison["Group"] = comparison.apply(_model_group, axis=1)
    comparison["_group_order"] = comparison["Group"].map(group_order).fillna(9)
    comparison = comparison.sort_values(
        ["_group_order", "val_top1"], ascending=[True, False], kind="stable"
    )
    kind_keys = {
        "single": "model_kind_single",
        "ensemble": "model_kind_ensemble",
    }
    comparison["Type"] = comparison.apply(
        lambda row: tr(kind_keys.get(str(row.get("kind")), "model_kind_single"))
        + (
            f" · {tr('model_kind_calibrated')}"
            if bool(row.get("calibrated"))
            else ""
        ),
        axis=1,
    )
    comparison_table = comparison[
        ["Model", "Group", "Type", "val_top1", "val_top3", "test_top1", "test_top3", "test_macro_f1", "test_log_loss"]
    ].rename(
        columns={
            "Model": tr("table_model"),
            "Group": tr("table_group"),
            "Type": tr("table_kind"),
            "val_top1": tr("table_val_top1"),
            "val_top3": tr("table_val_top3"),
            "test_top1": tr("table_test_top1"),
            "test_top3": tr("table_test_top3"),
            "test_macro_f1": tr("table_test_f1"),
            "test_log_loss": tr("table_test_logloss"),
        }
    )
    st.dataframe(
        comparison_table,
        hide_index=True,
        width="stretch",
        column_config={
            tr("table_val_top1"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_val_top3"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_test_top1"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_test_top3"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_test_f1"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_test_logloss"): st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(clean_text(tr("model_compare_caption")))
    st.caption(clean_text(tr("model_compare_footnote")))

    chart_frame = comparison.melt(
        id_vars=["Model"],
        value_vars=["test_top1", "test_top3"],
        var_name="series",
        value_name="score",
    )
    chart_frame["series"] = chart_frame["series"].map(
        {"test_top1": tr("series_top1"), "test_top3": tr("series_top3")}
    )
    compare_chart = _theme_altair_chart(
        alt.Chart(chart_frame)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Model:N", title=None, sort=None, axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("score:Q", title=tr("chart_score"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "series:N",
                title=None,
                scale=alt.Scale(range=["#7FD3A0", "#F2C14E"]),
            ),
            xOffset="series:N",
            tooltip=[
                alt.Tooltip("Model:N", title=tr("table_model")),
                alt.Tooltip("series:N", title=tr("table_kind")),
                alt.Tooltip("score:Q", title=tr("chart_score"), format=".3f"),
            ],
        )
        .properties(height=340)
    )
    st.altair_chart(compare_chart, width="stretch")

    st.markdown("---")
    render_section_header(
        tr("ablation_heading"),
        tr("ablation_subtitle"),
        icon_name="layers",
    )
    ablation = fusion_metrics.get("ablation_2011_2015", {}) or {}
    ablation_labels = {
        "core_only": "ablation_core_only",
        "context_only": "ablation_context_only",
        "core_plus_context": "ablation_core_context",
        "core_plus_context_plus_econ": "ablation_full",
    }
    ablation_rows = []
    for key, row in ablation.items():
        ablation_rows.append(
            {
                tr("ablation_configuration"): tr(ablation_labels.get(key, key)),
                tr("ablation_top1"): float(row.get("top1", 0.0)),
                tr("ablation_top3"): float(row.get("top3", 0.0)),
                tr("ablation_mrr"): float(row.get("mrr", 0.0)),
                "weights": ", ".join(
                    f"{stage} {float(value) * 100:.0f}%"
                    for stage, value in (row.get("weights") or {}).items()
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(ablation_rows),
        hide_index=True,
        width="stretch",
        column_config={
            tr("ablation_top1"): st.column_config.NumberColumn(format="%.3f"),
            tr("ablation_top3"): st.column_config.NumberColumn(format="%.3f"),
            tr("ablation_mrr"): st.column_config.NumberColumn(format="%.3f"),
        },
    )
    ablation_chart_frame = pd.DataFrame(
        [
            {
                "configuration": tr(ablation_labels.get(key, key)),
                "metric": tr("ablation_top3"),
                "score": float(row.get("top3", 0.0)),
            }
            for key, row in ablation.items()
        ]
        + [
            {
                "configuration": tr(ablation_labels.get(key, key)),
                "metric": tr("ablation_top1"),
                "score": float(row.get("top1", 0.0)),
            }
            for key, row in ablation.items()
        ]
    )
    st.altair_chart(
        _theme_altair_chart(
            alt.Chart(ablation_chart_frame)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("configuration:N", title=None, axis=alt.Axis(labelAngle=-20)),
                y=alt.Y("score:Q", title=tr("chart_score"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "metric:N",
                    title=None,
                    scale=alt.Scale(range=["#F2C14E", "#7FD3A0"]),
                ),
                xOffset="metric:N",
                tooltip=[
                    alt.Tooltip("configuration:N", title=tr("ablation_configuration")),
                    alt.Tooltip("metric:N", title=tr("table_kind")),
                    alt.Tooltip("score:Q", title=tr("chart_score"), format=".3f"),
                ],
            )
            .properties(height=300)
        ),
        width="stretch",
    )
    st.caption(clean_text(tr("ablation_caption")))

    st.markdown("---")
    render_section_header(
        tr("calibration_heading"),
        tr("calibration_subtitle"),
        icon_name="activity",
    )
    _render_figure(figures["calibration_curve"], tr("calibration_caption"))

    st.markdown("---")
    render_section_header(tr("f1_heading"), tr("f1_subtitle"), icon_name="bar-chart")
    _render_figure(figures["per_crop_f1"], tr("f1_caption"))

    st.markdown("---")
    render_section_header(
        tr("shap_insights_heading"),
        tr("shap_insights_subtitle"),
        icon_name="activity",
    )
    _render_figure(figures["shap_summary"], tr("shap_insights_caption"))

    shap_global = report_data["shap_importance"].copy()
    if not shap_global.empty and "mean_abs_shap" in shap_global:
        st.markdown(f"#### {escape(clean_text(tr('shap_importance_heading')))}")
        shap_top = shap_global.nlargest(8, "mean_abs_shap").copy()
        shap_top["Input"] = shap_top["feature"].map(localized_shap_label)
        st.altair_chart(
            _theme_altair_chart(
                alt.Chart(shap_top)
                .mark_bar(color="#7FD3A0", opacity=0.9, cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    y=alt.Y("Input:N", title=None, sort="-x"),
                    x=alt.X("mean_abs_shap:Q", title="SHAP"),
                    tooltip=[
                        alt.Tooltip("Input:N", title=tr("table_input")),
                        alt.Tooltip("mean_abs_shap:Q", title="SHAP", format=".4f"),
                    ],
                )
                .properties(height=260)
            ),
            width="stretch",
        )
        st.caption(clean_text(tr("shap_importance_caption")))

    with st.container(border=True):
        st.markdown(f"#### {escape(clean_text(tr('importance_heading')))}")
        st.write(tr("importance_text"))
        importance_display = feature_importance.copy()
        importance_display["Input"] = importance_display["feature"].map(
            lambda feature: feature_display_name(str(feature), LANG)
        )
        imp_chart_frame = pd.DataFrame(
            {
                "feature": importance_display["Input"],
                "importance": importance_display["mean"],
            }
        )
        st.altair_chart(
            _theme_altair_chart(
                alt.Chart(imp_chart_frame)
                .mark_bar(color="#F2C14E", opacity=0.9, cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    y=alt.Y("feature:N", title=None, sort="-x"),
                    x=alt.X("importance:Q", title=tr("table_importance")),
                    tooltip=[
                        alt.Tooltip("feature:N", title=tr("table_input")),
                        alt.Tooltip("importance:Q", title=tr("table_importance"), format=".4f"),
                    ],
                )
                .properties(height=280)
            ),
            width="stretch",
        )
        st.caption(clean_text(tr("importance_caption")))

    st.markdown("---")
    render_section_header(
        tr("robustness_heading"),
        tr("robustness_subtitle"),
        icon_name="activity",
    )
    robustness_display = robustness.copy()

    def _missing_label(raw: str) -> str:
        field = raw.strip()
        if field == "season":
            return tr("season_label")
        if field == "soil_type":
            return tr("soil_type_label")
        if field == "water_source":
            return tr("water_source_label")
        if field in FEATURES:
            return feature_display_name(field, LANG)
        return field.replace("_", " ").title()

    def _robustness_label(row) -> str:
        condition = str(row.get("condition", ""))
        if condition == "baseline":
            return tr("robustness_baseline")
        if condition == "feature_removed":
            fields = [
                _missing_label(part)
                for part in str(row.get("detail") or "").split(",")
                if part.strip()
            ]
            if fields:
                return tr("robustness_missing_detail", fields=", ".join(fields))
            return f"{tr('robustness_feature_removed')} {int(float(row.get('level', 0)))}"
        if condition == "gaussian_noise":
            return tr("robustness_gaussian_noise", sigma=row.get("level"))
        return condition

    robustness_display["Condition"] = robustness_display.apply(_robustness_label, axis=1)
    robustness_long = robustness_display.melt(
        id_vars=["Condition"],
        value_vars=["top1", "top3"],
        var_name="series",
        value_name="score",
    )
    robustness_long["series"] = robustness_long["series"].map(
        {"top1": tr("series_top1"), "top3": tr("series_top3")}
    )
    st.altair_chart(
        _theme_altair_chart(
            alt.Chart(robustness_long)
            .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.2)
            .encode(
                x=alt.X("Condition:N", title=tr("chart_condition"), sort=None, axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("score:Q", title=tr("chart_score"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "series:N",
                    title=None,
                    scale=alt.Scale(range=["#7FD3A0", "#F2C14E"]),
                ),
                tooltip=[
                    alt.Tooltip("Condition:N", title=tr("chart_condition")),
                    alt.Tooltip("series:N", title=tr("table_kind")),
                    alt.Tooltip("score:Q", title=tr("chart_score"), format=".3f"),
                ],
            )
            .properties(height=320)
        ),
        width="stretch",
    )
    st.caption(clean_text(tr("robustness_caption")))

    st.markdown("---")
    render_section_header(
        tr("context_models_heading"),
        tr("context_models_subtitle"),
        icon_name="compass",
    )
    context_view = context_csv.copy()
    context_view["Protocol"] = context_view["protocol"].map(
        lambda value: tr(
            "protocol_unseen_districts"
            if value == "group_kfold_unseen_districts"
            else "protocol_temporal_2011_2015"
            if value == "temporal_2011_2015"
            else "protocol_unseen_districts"
        )
    )
    context_view["Model"] = context_view["display_name"].map(
        lambda name: model_display_name(str(name), LANG)
    )
    context_view = context_view[
        ["Protocol", "Model", "top1", "top3", "log_loss", "ece"]
    ].rename(
        columns={
            "Protocol": tr("table_protocol"),
            "Model": tr("table_model"),
            "top1": tr("table_test_top1"),
            "top3": tr("table_test_top3"),
            "log_loss": tr("table_test_logloss"),
            "ece": "ECE",
        }
    )
    st.dataframe(
        context_view,
        hide_index=True,
        width="stretch",
        column_config={
            tr("table_test_top1"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_test_top3"): st.column_config.NumberColumn(format="%.3f"),
            tr("table_test_logloss"): st.column_config.NumberColumn(format="%.3f"),
            "ECE": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(clean_text(tr("context_models_caption")))

    sanity_summary = fusion_metrics.get("sanity_summary", {}) or {}
    if sanity_summary:
        st.markdown("---")
        render_section_header(
            tr("sanity_heading"),
            tr("sanity_subtitle"),
            icon_name="award",
        )
        st.caption(
            clean_text(
                tr(
                    "sanity_caption",
                    passed=sanity_summary.get("top3_pass", 0),
                    total=sanity_summary.get("count", 0),
                )
            )
        )
        partial_inputs = fusion_metrics.get("partial_inputs", []) or []
        if partial_inputs:
            st.caption(clean_text(tr("partial_inputs_caption")))

    st.markdown("---")
    render_section_header(
        tr("insights_honesty_heading"),
        "",
        icon_name="lightbulb",
    )
    _section_note(tr("insights_honesty_text"))
    with st.expander(tr("about_limitations_heading"), expanded=False):
        st.caption(clean_text(tr("about_limitations_caption")))
        for index in range(1, 7):
            st.write(f"{index}. {clean_text(tr(f'about_limit_{index}'))}")

    st.markdown("---")
    st.toggle(tr("legacy_toggle"), key="agrovision_legacy_insights")
    if st.session_state.get("agrovision_legacy_insights"):
        render_section_header(
            tr("insights_legacy_heading"),
            tr("insights_legacy_subtitle"),
            icon_name="layers",
        )
        render_stat_row(
            [
                {
                    "label": tr("metric_dt_accuracy"),
                    "value": f"{bundle['dt_accuracy'] * 100:.2f}%",
                    "count_to": bundle["dt_accuracy"] * 100,
                    "decimals": 2,
                    "suffix": "%",
                    "icon": "layers",
                    "tone": "soil",
                    "badge": "DT",
                },
                {
                    "label": tr("metric_knn_accuracy"),
                    "value": f"{bundle['knn_accuracy'] * 100:.2f}%",
                    "count_to": bundle["knn_accuracy"] * 100,
                    "decimals": 2,
                    "suffix": "%",
                    "icon": "compass",
                    "tone": "green",
                    "badge": f"K={bundle['best_k']}",
                },
                {
                    "label": tr("metric_svm_accuracy"),
                    "value": f"{bundle['svm_accuracy'] * 100:.2f}%",
                    "count_to": bundle["svm_accuracy"] * 100,
                    "decimals": 2,
                    "suffix": "%",
                    "icon": "activity",
                    "tone": "gold",
                    "badge": "RBF",
                },
                {
                    "label": tr("metric_rf_accuracy"),
                    "value": f"{bundle['rf_accuracy'] * 100:.2f}%",
                    "count_to": bundle["rf_accuracy"] * 100,
                    "decimals": 2,
                    "suffix": "%",
                    "icon": "award",
                    "tone": "gold",
                    "badge": "100 TREES",
                },
            ],
            columns=4,
        )
        st.caption(clean_text(tr("legacy_models_caption")))
        st.caption(clean_text(tr("knn_help", k=bundle["best_k"])))
        st.caption(clean_text(tr("svm_help")))

        legacy_left, legacy_right = st.columns([1.15, 0.85], gap="large")
        with legacy_left:
            with st.container(border=True):
                st.markdown(f"#### {escape(clean_text(tr('algo_compare_heading')))}")
                model_scores_display = bundle["model_scores"].copy()
                model_scores_display["Model"] = model_scores_display["Model"].map(
                    lambda name: model_display_name(str(name), LANG)
                )
                model_col_label = tr("table_model")
                acc_col_label = tr("table_test_accuracy")
                algo_chart_df = pd.DataFrame(
                    {
                        "model": model_scores_display["Model"],
                        "accuracy": model_scores_display["Test accuracy (%)"],
                    }
                )
                algo_model_order = list(model_scores_display["Model"])
                st.altair_chart(
                    _theme_altair_chart(
                        alt.Chart(algo_chart_df)
                        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=44)
                        .encode(
                            x=alt.X("model:N", title=None, sort=None),
                            y=alt.Y(
                                "accuracy:Q",
                                title=acc_col_label,
                                scale=alt.Scale(domain=[0, 100]),
                            ),
                            color=alt.Color(
                                "model:N",
                                legend=None,
                                scale=alt.Scale(
                                    domain=algo_model_order,
                                    range=["#B5793F", "#7FD3A0", "#8FA9C9", "#F2C14E"],
                                ),
                            ),
                            tooltip=[
                                alt.Tooltip("model:N", title=model_col_label),
                                alt.Tooltip("accuracy:Q", title=acc_col_label, format=".2f"),
                            ],
                        )
                        .properties(height=280)
                    ),
                    width="stretch",
                )
                model_scores_display = model_scores_display.rename(
                    columns={
                        "Model": model_col_label,
                        "Test accuracy (%)": acc_col_label,
                    }
                )
                st.dataframe(
                    model_scores_display,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        acc_col_label: st.column_config.NumberColumn(format="%.2f%%")
                    },
                )
        with legacy_right:
            with st.container(border=True):
                st.markdown(f"#### {escape(clean_text(tr('knn_tuning_heading')))}")
                k_value_label = tr("table_k_value")
                cv_accuracy_label = tr("table_cv_accuracy")
                knn_tuning_df = pd.DataFrame(
                    {
                        "k": bundle["k_values"],
                        "cv": [s * 100.0 for s in bundle["cv_scores"]],
                    }
                )
                best_row = knn_tuning_df[knn_tuning_df["k"] == bundle["best_k"]]
                knn_line = (
                    alt.Chart(knn_tuning_df)
                    .mark_line(color="#7FD3A0", strokeWidth=2.5, interpolate="monotone")
                    .encode(
                        x=alt.X("k:Q", title=k_value_label),
                        y=alt.Y(
                            "cv:Q",
                            title=f"{cv_accuracy_label} (%)",
                            scale=alt.Scale(zero=False),
                        ),
                        tooltip=[
                            alt.Tooltip("k:Q", title=k_value_label),
                            alt.Tooltip("cv:Q", title=cv_accuracy_label, format=".2f"),
                        ],
                    )
                )
                knn_best_dot = (
                    alt.Chart(best_row)
                    .mark_point(color="#F2C14E", size=120, filled=True)
                    .encode(x="k:Q", y="cv:Q")
                )
                st.altair_chart(
                    _theme_altair_chart((knn_line + knn_best_dot).properties(height=260)),
                    width="stretch",
                )
                st.success(clean_text(tr("best_k_success", k=bundle["best_k"])))

        with st.container(border=True):
            st.markdown(f"#### {escape(clean_text(tr('importance_heading')))}")
            st.write(tr("importance_text"))
            legacy_importance = bundle["importance_table"].copy()
            legacy_importance["Input"] = legacy_importance["Input"].map(
                lambda feature: feature_display_name(str(feature), LANG)
            )
            st.dataframe(
                legacy_importance.rename(
                    columns={
                        "Input": tr("table_input"),
                        "Importance": tr("table_importance"),
                    }
                ),
                hide_index=True,
                width="stretch",
            )

        with st.expander(clean_text(tr("confusion_expander"))):
            confusion_models = list(bundle["confusion_tables"])
            selected_confusion_model = st.selectbox(
                tr("confusion_model_label"),
                confusion_models,
                index=confusion_models.index("Random Forest"),
                format_func=lambda name: model_display_name(str(name), LANG),
                key="agrovision_confusion_model",
            )
            st.caption(clean_text(tr("confusion_caption")))
            confusion_display = bundle["confusion_tables"][selected_confusion_model].copy()
            confusion_display.index = [
                crop_display_name(str(name), LANG) for name in confusion_display.index
            ]
            confusion_display.columns = [
                crop_display_name(str(name), LANG) for name in confusion_display.columns
            ]
            st.dataframe(confusion_display, width="stretch")

        st.caption(
            clean_text(
                tr(
                    "evaluation_caption",
                    training=bundle["training_rows"],
                    testing=bundle["testing_rows"],
                )
            )
        )


# ============================================================
# 13. ABOUT THE PROJECT
# ============================================================
with about_tab:
    render_editorial_banner(
        kicker="03 // PROJECT ARCHITECTURE",
        title=tr("about_title"),
    )

    about_left, about_right = st.columns([1.1, 0.9], gap="large")
    with about_left:
        with st.container(border=True):
            st.markdown(f"#### {escape(clean_text(tr('about_fusion_heading')))}")
            st.write(clean_text(tr("about_fusion_text")))
            st.write(clean_text(tr("about_fusion_p1")))
        with st.container(border=True):
            st.markdown(f"#### {escape(clean_text(tr('about_data_heading')))}")
            st.write(clean_text(tr("about_data_text")))
    with about_right:
        with st.container(border=True):
            st.markdown(f"#### {escape(clean_text(tr('how_title')))}")
            for step_key in (
                "how_fusion_1",
                "how_fusion_2",
                "how_fusion_3",
                "how_fusion_4",
                "how_fusion_5",
            ):
                st.write(clean_text(tr(step_key)))
        with st.container(border=True):
            st.markdown(f"#### {escape(clean_text(tr('about_limitations_heading')))}")
            st.caption(clean_text(tr("about_limitations_caption")))
            for index in range(1, 7):
                st.write(f"{index}. {clean_text(tr(f'about_limit_{index}'))}")

    st.markdown(f"#### {escape(clean_text(tr('about_architecture_heading')))}")
    st.caption(clean_text(tr("about_architecture_caption")))

    def _svg_text(text: str, x: int, y: int, *, size: int = 12, width: int = 24, fill: str = "#F4EFE6", weight: int = 500) -> str:
        words = clean_text(text).split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > width and current:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return "".join(
            f'<tspan x="{x}" y="{y + index * 15}">{escape(line)}</tspan>'
            for index, line in enumerate(lines[:4])
        )

    def _box(x: int, y: int, w: int, h: int, title: str, body: str, *, stroke: str = "#D9B46A") -> str:
        title_width = max(10, int((w - 28) / 6.4))
        body_width = max(12, int((w - 28) / 6.0))
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" '
            f'fill="rgba(14,19,16,0.9)" stroke="{stroke}" stroke-width="1.2"/>'
            f'<text x="{x + 14}" y="{y + 24}" fill="#E8C982" font-size="12" font-weight="700">'
            f'{_svg_text(title, x + 14, y + 24, size=12, width=title_width, fill="#E8C982", weight=700)}</text>'
            f'<text x="{x + 14}" y="{y + 48}" fill="#CFC8BA" font-size="11">'
            f'{_svg_text(body, x + 14, y + 48, size=11, width=body_width, fill="#CFC8BA", weight=400)}</text>'
        )

    arch_svg = (
        '<svg viewBox="0 0 1180 280" role="img" aria-label="AgroVision fusion architecture">'
        '<defs><marker id="av-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
        '<path d="M0,0 L8,4 L0,8 z" fill="#D9B46A"/></marker></defs>'
        + _box(10, 80, 190, 120, tr("arch_inputs_title"), tr("arch_inputs"))
        + '<line x1="205" y1="140" x2="245" y2="140" stroke="#D9B46A" stroke-width="1.6" marker-end="url(#av-arrow)"/>'
        + _box(250, 80, 200, 120, tr("arch_resolve_title"), tr("arch_resolve"), stroke="#7FC29B")
        + '<line x1="455" y1="140" x2="495" y2="140" stroke="#D9B46A" stroke-width="1.6" marker-end="url(#av-arrow)"/>'
        + _box(500, 20, 240, 70, tr("stage_core"), "40%", stroke="#7FC29B")
        + _box(500, 105, 240, 70, tr("stage_context"), "50%", stroke="#D9B46A")
        + _box(500, 190, 240, 70, tr("stage_econ"), "10%", stroke="#8FA9C9")
        + '<line x1="745" y1="140" x2="785" y2="140" stroke="#D9B46A" stroke-width="1.6" marker-end="url(#av-arrow)"/>'
        + _box(790, 80, 160, 120, tr("fusion_weights_heading"), tr("arch_fusion"))
        + '<line x1="955" y1="140" x2="995" y2="140" stroke="#D9B46A" stroke-width="1.6" marker-end="url(#av-arrow)"/>'
        + _box(1000, 80, 170, 120, tr("arch_output_title"), tr("arch_output"), stroke="#7FC29B")
        + "</svg>"
    )
    st.markdown(f'<div class="av-arch-diagram">{arch_svg}</div>', unsafe_allow_html=True)

    st.markdown(f"#### {escape(clean_text(tr('seven_inputs_heading')))}")
    input_labels = [
        ("N", "group_soil_nutrient"),
        ("P", "group_soil_nutrient"),
        ("K", "group_soil_nutrient"),
        ("ph", "group_soil_condition"),
        ("temperature", "group_climate"),
        ("humidity", "group_climate"),
        ("rainfall", "group_climate"),
    ]
    input_cards_html = "".join(
        f'<div class="av-input-tile">'
        f'<div class="av-input-tile-title">{icon(FEATURE_ICONS[feature], size=17, stroke=1.75)}'
        f'<span>{escape(feature_display_name(feature, LANG))}</span></div>'
        f'<div class="av-input-tile-meta">{escape(clean_text(tr(group_key)))} · {escape(FEATURE_UNITS[feature])}</div></div>'
        for feature, group_key in input_labels
    )
    st.markdown(
        f'<div class="av-input-grid">{input_cards_html}</div>',
        unsafe_allow_html=True,
    )

    generated = (
        fusion_metrics.get("generated_at_utc")
        or core_metrics.get("generated_at_utc")
        or ""
    )
    if generated:
        st.caption(clean_text(tr("report_generated", when=str(generated)[:16].replace("T", " "))))


# ============================================================
# 14. FOOTER AND PROGRESSIVE ENHANCEMENT
# ============================================================
st.markdown(
    f'<div class="av-footer">{escape(clean_text(tr("footer_note")))}</div>',
    unsafe_allow_html=True,
)
render_interactive_enhancer(
    nav_meta={
        "records": f"{len(profile):,}",
        "crops": f"{candidate_count}",
        "tagline": clean_text(tr("tagline")),
        "voiceLabel": clean_text(tr("voice_heading")),
        "guideLabel": clean_text(tr("help_quick_start")),
    },
    lang=LANG,
)
