"""Editorial background-video hero banner helper for AgroVision."""

from __future__ import annotations

import re
from html import escape

import streamlit as st

from i18n import translate as tr
from ui.icons import clean_text, icon


def _format_hero_title(raw_title: str) -> str:
    """Keep safe <br> line breaks and highlight 'sow' when present."""
    parts = re.split(r"<br\s*/?>", raw_title, flags=re.IGNORECASE)
    escaped_parts = [escape(clean_text(part)) for part in parts]
    joined = "<br>".join(escaped_parts)

    return re.sub(
        r"\b(sow)\b",
        r'<span class="av-sow-highlight">\1</span>',
        joined,
        count=1,
        flags=re.IGNORECASE,
    )


def render_hero(
    *,
    kicker: str,
    title_html: str,
    subtitle: str,
    meta_tag: str,
    cta_primary: str | None = None,
    cta_secondary: str | None = None,
    cta_primary_action: str = "scroll-form",
    cta_secondary_action: str = "open-insights",
) -> None:
    """Render the Supima/Mbau-inspired looping video hero.

    Adds optional CTA buttons with data-av-action hooks handled by the
    interactive enhancer (ui/section_header.py). Falls back to the procedural
    hero poster SVG when real video files are not yet sourced (see
    MEDIA_TODO.md).
    """
    safe_kicker = escape(clean_text(kicker))
    safe_title = _format_hero_title(title_html)
    safe_sub = escape(clean_text(subtitle))
    safe_meta = escape(clean_text(meta_tag))

    # Translate CTA button labels via i18n
    primary_label = tr(cta_primary) if cta_primary else None
    secondary_label = tr(cta_secondary) if cta_secondary else None

    primary_html = ""
    secondary_html = ""
    if cta_primary:
        primary_html = (
            f'<a class="av-hero-cta av-hero-cta--primary" data-av-action="{cta_primary_action}"'
            f' role="button">{escape(clean_text(primary_label))}</a>'
        )
    if cta_secondary:
        secondary_html = (
            f'<a class="av-hero-cta av-hero-cta--secondary" data-av-action="{cta_secondary_action}"'
            f' role="button">{escape(clean_text(secondary_label))}</a>'
        )
    ctas_html = (
        f'<div class="av-hero-ctas">{primary_html}{secondary_html}</div>' if ctas_needed(cta_primary, cta_secondary) else ""
    )

    # Keep HTML free of leading indentation so Streamlit renders markup cleanly.
    st.markdown(
        f'<section class="av-hero" aria-label="AgroVision overview">'
        f'<div class="av-hero-video-wrap" aria-hidden="true">'
        f'<video class="av-hero-video av-ambient-video" autoplay muted loop playsinline preload="auto"'
        f' poster="/static/hero_poster.svg">'
        f'<source src="https://assets.mixkit.co/videos/preview/mixkit-wheat-field-at-sunset-1988-large.mp4" type="video/mp4">'
        f'<source src="https://assets.mixkit.co/videos/preview/mixkit-wheat-field-at-sunset-1988-large.webm" type="video/webm">'
        f'</video>'
        f'</div>'
        f'<div class="av-hero-scrim" aria-hidden="true"></div>'
        f'<div class="av-hero-copy">'
        f'<div class="av-eyebrow">'
        f'<span class="av-live-dot" aria-hidden="true"></span>'
        f'<span>{safe_kicker}</span>'
        f'</div>'
        f'<h1 class="av-hero-title">{safe_title}</h1>'
        f'<p class="av-hero-sub">{safe_sub}</p>'
        f'{ctas_html}'
        f'<div class="av-hero-meta">'
        f'{icon("sprout", size=15, stroke=1.75)}'
        f'<span>{safe_meta}</span>'
        f'</div>'
        f'</div>'
        f'</section>',
        unsafe_allow_html=True,
    )


def ctas_needed(primary: str | None, secondary: str | None) -> bool:
    return bool(primary or secondary)
