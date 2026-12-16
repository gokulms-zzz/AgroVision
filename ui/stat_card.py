"""Stat card grid helper with icon chips, count-up hooks, and spotlight glow."""

from __future__ import annotations

from html import escape

import streamlit as st

from ui.icons import clean_text, icon


def render_stat_row(cards: list[dict], columns: int = 4) -> None:
    """Render a responsive row of glass stat cards.

    Each item in ``cards`` accepts:
    - ``label``: display label
    - ``value``: fallback formatted string (rendered immediately without JS)
    - ``count_to``: optional numeric target for count-up animation
    - ``decimals``: decimal places for count-up (default 0)
    - ``suffix``: optional trailing string such as ``"%"``
    - ``icon``: icon name from ``ui.icons``
    - ``tone``: ``"gold"`` (default), ``"green"``, or ``"soil"``
    - ``badge``: optional short mono pill in the top-right corner
    """
    grid_class = "av-stats-grid av-stats-3" if columns == 3 else "av-stats-grid"
    blocks: list[str] = []

    for card in cards:
        label = escape(clean_text(str(card.get("label", ""))))
        value_text = escape(str(card.get("value", "")))
        icon_name = str(card.get("icon", "database"))
        tone = str(card.get("tone", "gold"))
        chip_cls = (
            "av-icon-chip is-green"
            if tone == "green"
            else ("av-icon-chip is-soil" if tone == "soil" else "av-icon-chip")
        )
        badge_raw = str(card.get("badge", "")).strip()
        badge_html = (
            f'<span class="av-stat-badge">{escape(badge_raw)}</span>'
            if badge_raw
            else ""
        )

        count_to = card.get("count_to")
        if count_to is not None:
            decimals = int(card.get("decimals", 0))
            suffix = escape(str(card.get("suffix", "")))
            value_html = (
                f'<div class="av-stat-value av-count" '
                f'data-count-to="{float(count_to)}" '
                f'data-count-decimals="{decimals}" '
                f'data-count-suffix="{suffix}">{value_text}</div>'
            )
        else:
            value_html = f'<div class="av-stat-value">{value_text}</div>'

        blocks.append(
            f'<article class="av-stat-card">'
            f'  <div class="av-stat-top">'
            f'    <span class="{chip_cls}">{icon(icon_name, size=18, stroke=1.75)}</span>'
            f'    {badge_html}'
            f'  </div>'
            f'  {value_html}'
            f'  <div class="av-stat-label">{label}</div>'
            f'</article>'
        )

    st.markdown(
        f'<div class="{grid_class}">{"".join(blocks)}</div>',
        unsafe_allow_html=True,
    )
