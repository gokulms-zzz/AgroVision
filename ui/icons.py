"""Inline Lucide-style SVG icons and text-cleaning helpers for AgroVision."""

from __future__ import annotations

import re

# Strips decorative emojis from i18n strings at render time without altering i18n.py.
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2139\uFE0F]")

_ICONS: dict[str, str] = {
    "sprout": (
        '<path d="M7 20h10"/>'
        '<path d="M10 20c5.5-2.5.8-6.4 3-10"/>'
        '<path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z"/>'
        '<path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>'
    ),
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/>'
        '<line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/>'
        '<line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/>'
        '<line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/>'
    ),
    "cpu": (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/>'
        '<path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/>'
        '<path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
    "bar-chart": (
        '<line x1="18" y1="20" x2="18" y2="10"/>'
        '<line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 16v-4"/>'
        '<path d="M12 8h.01"/>'
    ),
    "flask": (
        '<path d="M10 2v7.31"/><path d="M14 9.3V1.99"/>'
        '<path d="M8.5 2h7"/>'
        '<path d="M14 9.3a6.5 6.5 0 1 1-4 0"/>'
        '<path d="M5.52 16h12.96"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2"/><path d="M12 20v2"/>'
        '<path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/>'
        '<path d="M2 12h2"/><path d="M20 12h2"/>'
        '<path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>'
    ),
    "mic": (
        '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>'
        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
        '<line x1="12" y1="19" x2="12" y2="22"/>'
    ),
    "volume": (
        '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>'
        '<path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>'
        '<path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>'
    ),
    "lightbulb": (
        '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/>'
        '<path d="M9 18h6"/><path d="M10 22h4"/>'
    ),
    "thermometer": (
        '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>'
    ),
    "droplets": (
        '<path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/>'
        '<path d="M12.56 6.6A10.97 10.97 0 0 0 14 3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/>'
    ),
    "cloud-rain": (
        '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>'
        '<path d="M16 14v6"/><path d="M8 14v6"/><path d="M12 16v6"/>'
    ),
    "gauge": (
        '<path d="m12 14 4-4"/>'
        '<path d="M3.34 19a10 10 0 1 1 17.32 0"/>'
    ),
    "leaf": (
        '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
        '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>'
    ),
    "wheat": (
        '<path d="M2 22 16 8"/>'
        '<path d="M3.47 12.53 5 11l1.53 1.53a3.5 3.5 0 0 1 0 4.94L5 19l-1.53-1.53a3.5 3.5 0 0 1 0-4.94Z"/>'
        '<path d="M7.47 8.53 9 7l1.53 1.53a3.5 3.5 0 0 1 0 4.94L9 15l-1.53-1.53a3.5 3.5 0 0 1 0-4.94Z"/>'
        '<path d="M11.47 4.53 13 3l1.53 1.53a3.5 3.5 0 0 1 0 4.94L13 11l-1.53-1.53a3.5 3.5 0 0 1 0-4.94Z"/>'
        '<path d="M20 2h2v2a4 4 0 0 1-4 4h-2V6a4 4 0 0 1 4-4Z"/>'
    ),
    "award": (
        '<circle cx="12" cy="8" r="6"/>'
        '<path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>'
    ),
    "arrow-down": (
        '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>'
    ),
    "compass": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>'
    ),
    "coffee": (
        '<path d="M10 2v2"/><path d="M14 2v2"/><path d="M16 8a1 1 0 0 1 1 1v8a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4V9a1 1 0 0 1 1-1h14a4 4 0 1 1 0 8h-1"/>'
        '<path d="M6 2v2"/>'
    ),
    "citrus": (
        '<path d="M21.66 17.67a1.08 1.08 0 0 1-.04 1.6A12 12 0 0 1 4.73 2.38a1.1 1.1 0 0 1 1.61-.04Z"/>'
        '<path d="M19.65 15.66A8 8 0 0 1 8.35 4.34"/>'
        '<path d="m14 10-5.5 5.5"/><path d="M14 10v8"/><path d="M14 10H6"/>'
    ),
    "bean": (
        '<path d="M10.165 6.598C9.954 7.478 9.64 8.36 9 9c-.64.64-1.521.954-2.402 1.165A6 6 0 0 0 8 22c7.732 0 14-6.268 14-14a6 6 0 0 0-11.835-1.402Z"/>'
        '<path d="M5.341 10.62a4 4 0 1 0 5.279-5.28"/>'
    ),
    "activity": (
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>'
    ),
}

_CROP_ICON_MAP: dict[str, str] = {
    "rice": "wheat",
    "maize": "wheat",
    "chickpea": "bean",
    "kidneybeans": "bean",
    "pigeonpeas": "bean",
    "mothbeans": "bean",
    "mungbean": "bean",
    "blackgram": "bean",
    "lentil": "bean",
    "pomegranate": "citrus",
    "banana": "leaf",
    "mango": "citrus",
    "grapes": "citrus",
    "watermelon": "citrus",
    "muskmelon": "citrus",
    "apple": "citrus",
    "orange": "citrus",
    "papaya": "citrus",
    "coconut": "leaf",
    "cotton": "sprout",
    "jute": "leaf",
    "coffee": "coffee",
}


def clean_text(text: str) -> str:
    """Remove decorative emojis and collapse extra whitespace for crisp UI text."""
    cleaned = _EMOJI_RE.sub("", str(text))
    cleaned = re.sub(r"^(?:#{1,6}\s*)", "", cleaned.strip())
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def icon(name: str, size: int = 18, stroke: float = 1.75, class_name: str = "") -> str:
    """Return an inline Lucide-style SVG icon."""
    paths = _ICONS.get(name, _ICONS["sprout"])
    cls = f' class="{class_name}"' if class_name else ""
    return (
        f'<svg{cls} width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="{stroke}" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f"{paths}</svg>"
    )


def crop_icon(crop_key: str, size: int = 20) -> str:
    """Return an agricultural SVG icon suited to the given dataset crop key."""
    normalized = str(crop_key).strip().lower().replace(" ", "_")
    return icon(_CROP_ICON_MAP.get(normalized, "sprout"), size=size, stroke=1.75)


def hero_sprout_svg() -> str:
    """Return the animated golden-hour sprout illustration for the hero panel.

    The markup is intentionally kept on one line: Streamlit's Markdown parser
    treats indented lines and blank lines inside raw HTML as code blocks.
    """
    return (
        '<svg class="av-sprout-svg" viewBox="0 0 240 220" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<defs>'
        '<radialGradient id="avSunGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#F2C14E" stop-opacity="0.45"/>'
        '<stop offset="55%" stop-color="#F2C14E" stop-opacity="0.14"/>'
        '<stop offset="100%" stop-color="#F2C14E" stop-opacity="0"/>'
        '</radialGradient>'
        '<linearGradient id="avLeafGrad" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#9BE4B8"/>'
        '<stop offset="100%" stop-color="#4DA876"/>'
        '</linearGradient>'
        '<linearGradient id="avGoldLeaf" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#FFE08E"/>'
        '<stop offset="100%" stop-color="#F2C14E"/>'
        '</linearGradient>'
        '</defs>'
        '<circle class="av-sprout-sun" cx="152" cy="74" r="64" fill="url(#avSunGlow)"/>'
        '<circle class="av-sprout-sun" cx="152" cy="74" r="22" fill="#F2C14E" '
        'fill-opacity="0.22" stroke="#F2C14E" stroke-opacity="0.55" stroke-width="1.2"/>'
        '<path d="M24 176 Q120 156 216 176" stroke="#B5793F" stroke-opacity="0.45" '
        'stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M40 190 Q120 174 200 190" stroke="#D6C48C" stroke-opacity="0.2" '
        'stroke-width="1.2" stroke-linecap="round"/>'
        '<path class="av-sprout-stem" d="M120 172 C120 144 120 112 120 76" '
        'stroke="#7FD3A0" stroke-width="3" stroke-linecap="round"/>'
        '<g class="av-sprout-leaf-left">'
        '<path d="M120 142 C92 138 72 118 70 96 C95 96 114 112 120 142 Z" '
        'fill="url(#avLeafGrad)" fill-opacity="0.88" stroke="#7FD3A0" stroke-width="1.4"/>'
        '<path d="M118 139 C104 126 91 114 78 103" stroke="#0B1410" '
        'stroke-opacity="0.35" stroke-width="1.2" stroke-linecap="round"/>'
        '</g>'
        '<g class="av-sprout-leaf-right">'
        '<path d="M120 118 C148 112 170 92 174 68 C148 68 128 86 120 118 Z" '
        'fill="url(#avGoldLeaf)" fill-opacity="0.92" stroke="#F2C14E" stroke-width="1.4"/>'
        '<path d="M122 114 C138 100 152 88 166 76" stroke="#0B1410" '
        'stroke-opacity="0.35" stroke-width="1.2" stroke-linecap="round"/>'
        '</g>'
        '<path d="M120 76 C113 62 115 48 120 40 C125 48 127 62 120 76 Z" '
        'fill="#7FD3A0" fill-opacity="0.95" stroke="#9BE4B8" stroke-width="1.2"/>'
        '<circle cx="78" cy="70" r="2.2" fill="#F2C14E" fill-opacity="0.7"/>'
        '<circle cx="186" cy="122" r="2" fill="#7FD3A0" fill-opacity="0.6"/>'
        '<circle cx="96" cy="52" r="1.5" fill="#F3EEDF" fill-opacity="0.55"/>'
        '</svg>'
    )


def leaf_burst_svg() -> str:
    """Subtle radiating botanical accent for the #1 ranked crop card."""
    return (
        '<svg class="av-leaf-burst" viewBox="0 0 120 120" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M92 24 C74 28 62 42 58 60 C76 56 88 42 92 24 Z" fill="currentColor"/>'
        '<path d="M108 54 C90 52 76 60 66 74 C84 74 98 66 108 54 Z" '
        'fill="currentColor" fill-opacity="0.75"/>'
        '<path d="M62 12 C52 26 50 40 54 54 C64 42 66 26 62 12 Z" '
        'fill="currentColor" fill-opacity="0.6"/>'
        '<circle cx="54" cy="64" r="3" fill="currentColor"/>'
        '</svg>'
    )


def sprout_spinner_svg() -> str:
    """Animated sprout emblem used while computing predictions."""
    return icon("sprout", size=24, stroke=1.8, class_name="av-sprout-spinner")


def rank_crown_svg() -> str:
    """Golden crown / medal accent for the #1 ranked crop card."""
    return (
        '<svg class="av-rank-crown" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M12 2L15 6H18L14 8L16 12H13L12 10L11 12H8L10 8L6 6H9L12 2Z" '
        'fill="#f2c14e" stroke="#b5793f" stroke-width="1" stroke-linejoin="round"/>'
        '<circle cx="12" cy="10" r="1.5" fill="#d9b46a"/>'
        '</svg>'
    )
