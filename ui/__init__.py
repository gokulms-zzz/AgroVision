"""AgroVision UI presentation helpers."""

from ui.hero import render_hero
from ui.icons import clean_text, crop_icon, icon, sprout_spinner_svg
from ui.result_card import compute_why_chips, render_podium
from ui.section_header import (
    render_card_header,
    render_editorial_banner,
    render_input_meta,
    render_interactive_enhancer,
    render_range_bar,
    render_section_header,
    render_video_showcase,
)
from ui.stat_card import render_stat_row

__all__ = [
    "clean_text",
    "compute_why_chips",
    "crop_icon",
    "icon",
    "render_card_header",
    "render_editorial_banner",
    "render_hero",
    "render_input_meta",
    "render_interactive_enhancer",
    "render_podium",
    "render_range_bar",
    "render_section_header",
    "render_stat_row",
    "render_video_showcase",
    "sprout_spinner_svg",
]
