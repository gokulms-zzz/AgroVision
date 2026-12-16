"""HTML panels and widgets for the Phase 7 fusion result details."""

from __future__ import annotations

from html import escape
from typing import Callable, Iterable, Mapping, Sequence

import pandas as pd
import streamlit as st

from ui.icons import clean_text, crop_icon, icon

_UNITS: dict[str, str] = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "ph": "pH",
    "temperature": "°C",
    "humidity": "%",
    "rainfall": "mm",
}


def _fmt_value(value: object) -> str:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return escape(clean_text(str(value)))
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _fit_class(item: Mapping[str, object]) -> str:
    status = str(item.get("status", ""))
    if status == "in-range":
        return "is-good"
    if status == "borderline":
        return "is-warn"
    if status == "out-of-range":
        return "is-bad"
    return "is-unknown"


def _format_range_value(value: object) -> str:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def render_parameter_fit(
    *,
    parameter_fit: Sequence[Mapping[str, object]],
    lang: str,
    tr: Callable[..., str],
    feature_label_fn: Callable[[str, str], str],
    title: str,
    caption: str,
) -> None:
    """Render P10-P90 parameter-fit bars coloured green / amber / red."""
    if not parameter_fit:
        return
    rows: list[str] = []
    for item in parameter_fit:
        field = str(item.get("field", ""))
        label = clean_text(feature_label_fn(field, lang)) if field else str(item.get("label", ""))
        unit = _UNITS.get(field, "")
        raw_value = item.get("value")
        status = str(item.get("status", "unknown"))
        fit_class = _fit_class(item)
        status_keys = {
            "in-range": "parameter_fit_good",
            "borderline": "parameter_fit_warn",
            "out-of-range": "parameter_fit_bad",
        }
        status_text = tr(status_keys.get(status, "parameter_fit_unknown"))
        ideal = item.get("ideal_range")
        if (
            isinstance(ideal, (list, tuple))
            and len(ideal) >= 2
            and raw_value is not None
            and ideal[0] is not None
            and ideal[1] is not None
        ):
            try:
                value = float(raw_value)
                low, high = float(ideal[0]), float(ideal[1])
                lo_bound = min(value, low)
                hi_bound = max(value, high)
                span = max(hi_bound - lo_bound, 1e-6)
                fill_width = max(4.0, min(100.0, ((value - lo_bound) / span) * 100.0))
            except (TypeError, ValueError):
                fill_width = 0.0
        else:
            fill_width = 0.0
        range_text = item.get("range_text")
        if not range_text and isinstance(ideal, (list, tuple)) and len(ideal) >= 2:
            range_text = f"{_format_range_value(ideal[0])}–{_format_range_value(ideal[1])}"
        range_txt = escape(clean_text(str(range_text or "—")))
        unit_txt = f" {escape(unit)}" if unit and unit != "pH" else ""
        value_txt = _fmt_value(raw_value) if raw_value is not None else "—"
        rows.append(
            f'<div class="av-fit-row {fit_class}">'
            f'<div class="av-fit-head">'
            f'<span class="av-fit-label">{escape(label)}</span>'
            f'<span class="av-fit-value">{value_txt}{unit_txt}</span>'
            f"</div>"
            f'<div class="av-fit-track"><div class="av-fit-fill" style="width:{fill_width:.1f}%"></div></div>'
            f'<div class="av-fit-meta"><span>{escape(clean_text(status_text))}</span></div>'
            f'<div class="av-fit-range">{range_txt}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="av-result-detail-block">'
        f'<div class="av-detail-title">{icon("sliders", size=17, stroke=1.75)}<span>{escape(clean_text(title))}</span></div>'
        f'<div class="av-detail-caption">{escape(clean_text(caption))}</div>'
        f'<div class="av-fit-grid">{"".join(rows)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_shap_factors(
    *,
    shap_items: Sequence[Mapping[str, object]],
    lang: str,
    tr: Callable[..., str],
    feature_label_fn: Callable[[str, str], str],
    title: str,
    caption: str,
) -> None:
    """Render top SHAP factors or the explicit unavailable message."""
    available = [item for item in shap_items if item.get("status") != "unavailable" and item.get("feature")]
    if not available:
        message = tr("shap_unavailable")
        if shap_items:
            first_message = str(shap_items[0].get("message", ""))
            if first_message and "not requested" in first_message.lower():
                message = tr("shap_unavailable_result")
        st.info(clean_text(message))
        return
    max_impact = max(float(item.get("impact", 0.0) or 0.0) for item in available) or 1.0
    rows: list[str] = []
    for item in available:
        feature = str(item.get("feature", ""))
        label = clean_text(feature_label_fn(feature, lang)) if feature in _UNITS else feature
        direction = str(item.get("direction", "supports"))
        supports = direction in {"supports", "supports_crop", "positive"}
        direction_text = tr("shap_supports" if supports else "shap_opposes")
        direction_cls = "is-positive" if supports else "is-negative"
        impact = float(item.get("impact", 0.0) or 0.0)
        width = max(6.0, min(100.0, (impact / max_impact) * 100.0))
        rows.append(
            f'<div class="av-shap-row {direction_cls}">'
            f'<div class="av-shap-head"><span>{escape(label)}</span>'
            f'<span class="av-shap-impact">{impact:.3f} · {escape(clean_text(direction_text))}</span></div>'
            f'<div class="av-fit-track"><div class="av-fit-fill" style="width:{width:.1f}%"></div></div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="av-result-detail-block">'
        f'<div class="av-detail-title">{icon("activity", size=17, stroke=1.75)}<span>{escape(clean_text(title))}</span></div>'
        f'<div class="av-detail-caption">{escape(clean_text(caption))}</div>'
        f'{"".join(rows)}'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_fertilizer_advice(
    *,
    advice: Sequence[str],
    title: str,
    caption: str,
) -> None:
    """Render the rule-based fertilizer advice card."""
    if not advice:
        return
    items = "".join(
        f'<li>{escape(clean_text(str(line)))}</li>' for line in advice if str(line).strip()
    )
    st.markdown(
        f'<div class="av-result-detail-block av-fertilizer-card">'
        f'<div class="av-detail-title">{icon("sprout", size=17, stroke=1.75)}<span>{escape(clean_text(title))}</span></div>'
        f'<div class="av-detail-caption">{escape(clean_text(caption))}</div>'
        f'<ul class="av-advice-list">{items}</ul>'
        f"</div>",
        unsafe_allow_html=True,
    )


_SOURCE_KEYS: dict[str, str] = {
    "district_profile_autofill": "source_district_autofill",
    "district_season_profile": "source_district_season_profile",
    "district_profile": "source_district_profile",
    "district_profile_texture": "source_district_profile_texture",
    "district_profile_rainfall_rule": "source_district_profile_rainfall_rule",
    "district_profile_seasons": "source_district_profile_seasons",
    "district_season_mode": "source_district_season_mode",
    "district_all_seasons_median": "source_district_all_seasons_median",
    "state_profile": "source_state_profile",
    "state_season_median": "source_state_season_profile",
    "state_season_profile": "source_state_season_profile",
    "state_median": "source_state_median",
    "national_profile": "source_national_profile",
    "national_season_median": "source_national_season_median",
    "national_median": "source_national_median",
    "default": "source_default",
}
_SEASON_VALUE_KEYS: dict[str, str] = {
    "Kharif": "season_kharif",
    "Rabi": "season_rabi",
    "Summer": "season_summer",
    "Autumn": "season_autumn",
    "Winter": "season_winter",
    "Whole Year": "season_whole_year",
}
_SOIL_VALUE_KEYS: dict[str, str] = {
    "Clay soil": "soil_clay",
    "Sandy soil": "soil_sandy",
    "Loamy soil": "soil_loamy",
    "Black Soil": "soil_black",
    "Red soil": "soil_red",
    "Alluvial soil": "soil_alluvial",
    "Laterite soil": "soil_laterite",
}


def _localized_source(source: object, tr: Callable[..., str]) -> str:
    raw = str(source or "").strip()
    key = _SOURCE_KEYS.get(raw)
    if key:
        return tr(key)
    return raw.replace("_", " ").title() if raw else "—"


def _localized_note(note: object, field: str, tr: Callable[..., str]) -> str:
    raw = str(note or "").strip()
    low = raw.lower()
    if not raw:
        return ""
    if "pooled priors" in low or "not a district soil test" in low or "n/p/k are priors" in low:
        return tr("note_pooled_priors")
    if "filled from district_profile" in low:
        return tr("note_profile_fill")
    if "derived from profile clay/sand" in low:
        return tr("note_texture")
    if "inferred from profile rainfall" in low:
        return tr("note_rainfall")
    if "resolved from the supplied district" in low:
        return tr("note_resolved_state")
    if "resolved from the supplied location" in low:
        return tr("note_resolved_district")
    if "inferred from district/state season" in low:
        return tr("note_season_inferred")
    return raw


def _assumed_value_text(field: str, value: object, tr: Callable[..., str]) -> str:
    if value is None:
        return "—"
    if field == "soil_type":
        key = _SOIL_VALUE_KEYS.get(str(value))
        return tr(key) if key else clean_text(str(value))
    if field == "water_source":
        key = {"irrigated": "water_irrigated", "rainfed": "water_rainfed"}.get(str(value))
        return tr(key) if key else clean_text(str(value))
    if field == "season":
        key = _SEASON_VALUE_KEYS.get(str(value))
        return tr(key) if key else clean_text(str(value))
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}".rstrip("0").rstrip(".")
    return clean_text(str(value))


def render_assumed_inputs(
    *,
    assumed: Sequence[Mapping[str, object]],
    extra_fields: Sequence[str],
    lang: str,
    tr: Callable[..., str],
    feature_label_fn: Callable[[str, str], str],
    title: str,
    caption: str,
    extra_values: Mapping[str, object] | None = None,
) -> None:
    """Render every assumed/derived input with its source, plus autofill fields."""
    extra_values = extra_values or {}
    rows: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for field in extra_fields:
        field_name = str(field)
        seen.add(field_name)
        rows.append(
            (
                clean_text(feature_label_fn(field_name, lang)),
                _assumed_value_text(field_name, extra_values.get(field_name), tr),
                tr("source_district_autofill"),
                tr("note_autofill"),
            )
        )
    for item in assumed:
        field = str(item.get("field", ""))
        if field in seen:
            continue
        seen.add(field)
        if field in _UNITS:
            label = clean_text(feature_label_fn(field, lang))
        elif field == "soil_type":
            label = tr("soil_type_label")
        elif field == "water_source":
            label = tr("water_source_label")
        elif field == "state":
            label = tr("state_label")
        elif field == "district":
            label = tr("district_label")
        elif field == "season":
            label = tr("season_label")
        else:
            label = clean_text(field)
        rows.append(
            (
                label,
                _assumed_value_text(field, item.get("value"), tr),
                _localized_source(item.get("source"), tr),
                _localized_note(item.get("note"), field, tr),
            )
        )
    if not rows:
        st.info(clean_text(tr("no_assumed_fields")))
        return
    body = "".join(
        f'<tr><td class="av-assumed-field">{escape(label)}</td>'
        f'<td class="av-assumed-value">{escape(value)}</td>'
        f'<td class="av-assumed-source">{escape(source)}</td>'
        f'<td class="av-assumed-note">{escape(clean_text(note))}</td></tr>'
        for label, value, source, note in rows
    )
    st.markdown(
        f'<div class="av-result-detail-block">'
        f'<div class="av-detail-title">{icon("database", size=17, stroke=1.75)}<span>{escape(clean_text(title))}</span></div>'
        f'<div class="av-detail-caption">{escape(clean_text(caption))}</div>'
        f'<div class="av-table-wrap"><table class="av-assumed-table">'
        f"<thead><tr><th>{escape(clean_text(tr('assumed_table_field')))}</th>"
        f"<th>{escape(clean_text(tr('assumed_table_value')))}</th>"
        f"<th>{escape(clean_text(tr('assumed_table_source')))}</th>"
        f"<th>{escape(clean_text(tr('assumed_table_note')))}</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_stage_scores(
    *,
    recommendation: Mapping[str, object],
    tr: Callable[..., str],
) -> None:
    """Render the three contributing stage scores as compact bars."""
    stage_scores = recommendation.get("stage_scores", {}) or {}
    stage_avail = recommendation.get("stage_availability", {}) or {}
    labels = {
        "core": tr("stage_core"),
        "context": tr("stage_context"),
        "econ": tr("stage_econ"),
    }
    colors = {"core": "#7FC29B", "context": "#D9B46A", "econ": "#8FA9C9"}
    cells: list[str] = []
    for key in ("core", "context", "econ"):
        score = float(stage_scores.get(key, 0.0) or 0.0)
        available = bool(stage_avail.get(key, False))
        width = max(2.0, min(100.0, score * 100.0))
        opacity = "1" if available else "0.35"
        cells.append(
            f'<div class="av-stage-cell" style="opacity:{opacity}">'
            f'<div class="av-stage-head"><span>{escape(clean_text(labels[key]))}</span>'
            f'<span class="av-stage-value">{score * 100:.1f}%</span></div>'
            f'<div class="av-fit-track"><div class="av-fit-fill" style="width:{width:.1f}%; background:{colors[key]}"></div></div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="av-stage-grid">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def render_season_and_flags(
    *,
    recommendation: Mapping[str, object],
    tr: Callable[..., str],
) -> None:
    """Render suitable seasons, limited-data flags and the assumption note."""
    suitable = [str(item) for item in (recommendation.get("suitable_seasons") or [])]
    season_labels = {
        "Kharif": "season_kharif",
        "Rabi": "season_rabi",
        "Summer": "season_summer",
        "Autumn": "season_autumn",
        "Winter": "season_winter",
        "Whole Year": "season_whole_year",
    }
    chips = "".join(
        f'<span class="av-meta-chip">{escape(clean_text(tr(season_labels[item]) if item in season_labels else item))}</span>'
        for item in suitable
    )
    flags = [str(item) for item in (recommendation.get("limited_data") or [])]
    flag_keys = {
        "core": "limited_core",
        "context": "limited_context",
        "econ": "limited_econ",
        "econ_all_india": "limited_econ_all_india",
        "season": "limited_season",
    }
    flag_html = "".join(
        f'<span class="av-flag-chip">{escape(clean_text(tr(flag_keys[flag]) if flag in flag_keys else flag))}</span>'
        for flag in flags
    )
    st.markdown(
        f'<div class="av-result-meta-row">'
        f'<div class="av-meta-group"><span class="av-meta-label">{escape(clean_text(tr("suitable_seasons_heading")))}</span>{chips or "—"}</div>'
        + (
            f'<div class="av-meta-group av-flag-group"><span class="av-meta-label">{escape(clean_text(tr("limited_data_heading")))}</span>{flag_html}</div>'
            if flag_html
            else ""
        )
        + f"</div>",
        unsafe_allow_html=True,
    )


def render_compare_models(
    *,
    algorithms: Sequence[Mapping[str, object]],
    lang: str,
    tr: Callable[..., str],
    crop_label_fn: Callable[[str, str], str],
    name_fn: Callable[[Mapping[str, object]], str] | None = None,
) -> None:
    """Render every underlying algorithm's top-3 for the current input."""
    if not algorithms:
        st.info(clean_text(tr("compare_models_no_data")))
        return
    kind_order = {"core": 0, "context": 1, "econ": 2}
    kind_labels = {"core": tr("stage_core"), "context": tr("stage_context"), "econ": tr("stage_econ")}
    level_keys = {"High": "level_high", "Medium": "level_medium", "Low": "level_low"}

    def _level(value: object) -> str:
        raw = str(value or "")
        return tr(level_keys[raw]) if raw in level_keys else raw

    ordered = sorted(
        enumerate(algorithms),
        key=lambda pair: (kind_order.get(str(pair[1].get("kind", "")), 9), pair[0]),
    )
    rows: list[str] = []
    for _, algo in ordered:
        kind = str(algo.get("kind", ""))
        display_name = name_fn(algo) if name_fn else str(algo.get("name", ""))
        top3 = algo.get("top3") or []
        if kind == "econ":
            crop_bits = []
            for item in top3:
                crop = crop_label_fn(str(item.get("crop", "")), lang)
                profit = _level(item.get("indicative_profit"))
                risk = _level(item.get("indicative_risk"))
                crop_bits.append(
                    f'<span class="av-compare-item"><strong>{escape(clean_text(crop))}</strong>'
                    f'<span class="av-compare-score">{escape(clean_text(tr("compare_profit_short")))} {escape(profit)} · {escape(clean_text(tr("compare_risk_short")))} {escape(risk)}</span></span>'
                )
        else:
            crop_bits = []
            for item in top3:
                crop = crop_label_fn(str(item.get("crop", "")), lang)
                prob = float(item.get("probability", 0.0) or 0.0)
                crop_bits.append(
                    f'<span class="av-compare-item"><strong>{escape(clean_text(crop))}</strong>'
                    f'<span class="av-compare-score">{prob * 100:.1f}%</span></span>'
                )
        rows.append(
            f'<div class="av-compare-card">'
            f'<div class="av-compare-head"><span class="av-compare-name">{escape(clean_text(display_name))}</span>'
            f'<span class="av-compare-kind is-{escape(kind)}">{escape(clean_text(kind_labels.get(kind, kind)))}</span></div>'
            f'<div class="av-compare-list">{"".join(crop_bits) or escape(clean_text(tr("compare_models_no_data")))}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="av-compare-grid">{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )
    st.caption(clean_text(tr("compare_models_caption")))


def render_fusion_disclaimer(
    *,
    text: str,
    title: str,
    tr: Callable[..., str],
    foot: str = "",
) -> None:
    """Render the engine disclaimer in a calm editorial card."""
    foot_html = (
        f'<p class="av-disclaimer-foot">{escape(clean_text(foot))}</p>'
        if foot
        else ""
    )
    st.markdown(
        f'<div class="av-disclaimer-card">'
        f'<div class="av-detail-title">{icon("lightbulb", size=17, stroke=1.75)}<span>{escape(clean_text(title))}</span></div>'
        f'<p>{escape(clean_text(text))}</p>'
        f"{foot_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_legacy_podium(cards: Sequence[Mapping[str, object]]) -> None:
    """Small wrapper kept for the legacy 22-crop comparison view."""
    from ui.result_card import render_podium

    render_podium(list(cards))
