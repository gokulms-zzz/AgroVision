"""Top-3 podium result card helper with animated confidence rings and why chips."""

from __future__ import annotations

from html import escape
from typing import Callable

import pandas as pd
import streamlit as st

from ui.icons import clean_text, crop_icon, icon, leaf_burst_svg, rank_crown_svg

_UNITS: dict[str, str] = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "temperature": "°C",
    "humidity": "%",
    "ph": "pH",
    "rainfall": "mm",
}


def compute_why_chips(
    crop_key: str,
    input_series: pd.Series,
    data: pd.DataFrame,
    lang: str,
    feature_label_fn: Callable[[str, str], str],
    limit: int = 3,
) -> list[dict]:
    """Derive 2-3 dataset-grounded feature match chips for a recommended crop.

    Compares the farmer's input values against the crop's interquartile range
    (Q25-Q75) in ``Crop_recommendation.csv`` so every chip reflects real data.
    """
    crop_rows = data[data["label"] == crop_key]
    if crop_rows.empty:
        return []

    scored: list[tuple[float, bool, str]] = []
    for feature in ("N", "P", "K", "temperature", "humidity", "ph", "rainfall"):
        if feature not in crop_rows.columns or feature not in input_series.index:
            continue
        col = crop_rows[feature].astype(float)
        q25 = float(col.quantile(0.25))
        q75 = float(col.quantile(0.75))
        median = float(col.median())
        spread = max(float(col.std(ddof=0)), 1e-6)
        user_val = float(input_series[feature])
        dist = abs(user_val - median) / spread
        in_iqr = q25 <= user_val <= q75

        label = clean_text(feature_label_fn(feature, lang))
        # Trim parenthetical chemical symbol if long, keep concise for chip width
        unit = _UNITS.get(feature, "")
        unit_str = f" {unit}" if unit and unit != "pH" else ""
        chip_text = f"{label}: {q25:.0f}–{q75:.0f}{unit_str}" if feature in {"N", "P", "K", "humidity", "rainfall"} else f"{label}: {q25:.1f}–{q75:.1f}{unit_str}"
        scored.append((dist - (0.65 if in_iqr else 0.0), in_iqr, chip_text))

    scored.sort(key=lambda item: item[0])
    return [
        {"text": text, "in_iqr": in_iqr}
        for _, in_iqr, text in scored[:limit]
    ]


def render_podium(cards: list[dict]) -> None:
    """Render the top-3 crop recommendation cards in a responsive podium layout.

    Each item in ``cards`` expects:
    - ``rank``: 1, 2, or 3
    - ``rank_label``: localized rank string (e.g. ``Suggestion 1``)
    - ``crop_key``: raw CSV label (used for icon selection)
    - ``crop_name``: localized crop display name
    - ``score``: probability in ``[0.0, 1.0]``
    - ``score_caption``: localized score caption
    - ``why_chips``: list of ``{"text": str, "in_iqr": bool}``
    """
    radius = 30
    circumference = 2 * 3.14159265 * radius
    card_html: list[str] = []

    for item in cards:
        rank = int(item["rank"])
        score = max(0.0, min(1.0, float(item["score"])))
        pct = score * 100.0
        dashoffset = circumference * (1.0 - score)
        rank_cls = f"is-rank-{rank}"
        crop_key = str(item.get("crop_key", ""))
        crop_name = escape(clean_text(str(item["crop_name"])))
        rank_label = escape(clean_text(str(item["rank_label"])))
        score_caption = escape(clean_text(str(item["score_caption"])))
        burst = leaf_burst_svg() if rank == 1 else ""
        crown = rank_crown_svg() if rank == 1 else ""

        chips_html = "".join(
            f'<span class="av-why-chip {"is-gold" if chip.get("in_iqr") and rank == 1 else ""}">'
            f'<span class="av-why-dot" aria-hidden="true"></span>'
            f'<span>{escape(str(chip["text"]))}</span>'
            f'</span>'
            for chip in item.get("why_chips", [])
        )
        badges_html = "".join(
            f'<span class="av-card-badge av-tone-{escape(str(badge.get("tone", "neutral")))}">'
            f'{escape(clean_text(str(badge.get("text", ""))))}</span>'
            for badge in item.get("badges", [])
        )
        badge_row = f'<div class="av-card-badges">{badges_html}</div>' if badges_html else ""
        why_row = f'<div class="av-why-row">{chips_html}</div>' if chips_html else ""
        seasons = [str(season) for season in item.get("suitable_seasons", [])]
        seasons_html = (
            f'<div class="av-card-seasons"><span>{escape(clean_text(str(item.get("seasons_label", ""))))}</span>'
            f'{" · ".join(escape(season) for season in seasons)}</div>'
            if seasons
            else ""
        )

        card_html.append(
            f'<article class="av-result-card {rank_cls}">'
            f'  {burst}'
            f'  {crown}'
            f'  <div>'
            f'    <div class="av-result-top">'
            f'      <span class="av-rank-badge">#{rank} · {rank_label}</span>'
            f'      <span class="av-crop-icon-wrap">{crop_icon(crop_key, size=20)}</span>'
            f'    </div>'
            f'    <div class="av-result-center">'
            f'      <div>'
            f'        <h3 class="av-crop-title">{crop_name}</h3>'
            f'        <div class="av-crop-sub">{score_caption}</div>'
            f'      </div>'
            f'      <div class="av-ring" style="--ring-circ:{circumference:.2f}">'
            f'        <svg viewBox="0 0 72 72" aria-hidden="true">'
            f'          <circle class="av-ring-bg" cx="36" cy="36" r="{radius}"/>'
            f'          <circle class="av-ring-fg" cx="36" cy="36" r="{radius}" '
            f'            stroke-dasharray="{circumference:.2f}" '
            f'            stroke-dashoffset="{dashoffset:.2f}"/>'
            f'        </svg>'
            f'        <span class="av-ring-value">{pct:.1f}%</span>'
            f'      </div>'
            f'    </div>'
            f'  </div>'
            f'  {badge_row}'
            f'  {seasons_html}'
            f'  {why_row}'
            f'</article>'
        )

    st.markdown(
        f'<section class="av-podium" aria-label="Top 3 crop suggestions">{"".join(card_html)}</section>',
        unsafe_allow_html=True,
    )
