"""Voice interaction helpers for the AgroVision dashboard.

The browser's built-in SpeechRecognition and speechSynthesis APIs power the
microphone, the spoken recommendation and the sidebar guide, so no extra
Python package or external API is needed.  The frontend lives in
``voice_component/`` and talks to Streamlit through the standard
custom-component bridge.

Audio is handled by the browser.  In Chrome and Edge, speech recognition is
provided by the browser's speech service; the dashboard itself receives only
the final text transcript.
"""

from __future__ import annotations

import math
from pathlib import Path

import streamlit.components.v1 as components


COMPONENT_DIR = Path(__file__).resolve().parent / "voice_component"

_voice_component = components.declare_component(
    "agrovision_voice_assistant",
    path=str(COMPONENT_DIR),
)

# The Web Speech API expects a BCP-47 locale.  Using an Indian English/region
# locale gives better recognition for local accents and crop vocabulary.
VOICE_LOCALES: dict[str, str] = {
    "en": "en-IN",
    "te": "te-IN",
    "ta": "ta-IN",
    "hi": "hi-IN",
    "kn": "kn-IN",
}


def voice_locale(lang: str) -> str:
    """Return the speech-recognition locale for a dashboard language code."""
    return VOICE_LOCALES.get(lang, "en-IN")


def render_voice_guide(
    *,
    lang: str,
    language_name: str,
    features: list[dict],
    copy: dict,
    key: str = "agrovision_voice_guide",
) -> dict | None:
    """Render the guided seven-question voice input panel.

    Returns a dictionary such as
    ``{"status": "done", "values": {...}, "ts": 1700000000000}`` after the
    farmer has spoken all seven values.  ``None`` is returned while the panel
    is still waiting for input.
    """
    return _voice_component(
        mode="guide",
        locale=voice_locale(lang),
        language=lang,
        languageName=language_name,
        features=features,
        copy=copy,
        key=key,
        default=None,
    )


def render_voice_speaker(
    *,
    lang: str,
    text: str,
    speech_id: str,
    copy: dict,
    auto_speak: bool,
    compact: bool = False,
    button_label: str = "",
    status_label: str = "",
    key: str = "agrovision_voice_speaker",
) -> None:
    """Render the play/replay control that reads a recommendation or guide aloud.

    ``compact`` hides the preview text so the control can sit neatly inside
    the sidebar, and ``button_label`` lets the sidebar show a guide-specific
    label instead of the recommendation label.
    """
    _voice_component(
        mode="speak",
        locale=voice_locale(lang),
        language=lang,
        text=text,
        speech_id=speech_id,
        copy=copy,
        auto_speak=bool(auto_speak),
        compact=bool(compact),
        button_label=button_label,
        status_label=status_label,
        key=key,
        default=None,
    )


def sanitize_voice_values(
    raw_values,
    ranges: dict[str, dict],
    features: list[str],
) -> dict[str, float]:
    """Validate and clamp values returned by the browser component.

    The component already checks ranges, but data crossing the component
    boundary should always be treated as untrusted.  All seven values must be
    present and finite; otherwise an empty dictionary is returned so the app
    can keep the previous form state.
    """
    if not isinstance(raw_values, dict):
        return {}

    cleaned: dict[str, float] = {}
    for feature in features:
        if feature not in raw_values:
            return {}
        try:
            value = float(raw_values[feature])
        except (TypeError, ValueError):
            return {}
        if not math.isfinite(value):
            return {}

        low = float(ranges[feature]["min"])
        high = float(ranges[feature]["max"])
        cleaned[feature] = round(min(max(value, low), high), 4)

    return cleaned


def sanitize_voice_choices(
    raw_values,
    allowed: dict[str, list[str]],
) -> dict[str, str]:
    """Return only choice answers that exactly match a known option value."""
    if not isinstance(raw_values, dict):
        return {}
    cleaned: dict[str, str] = {}
    for field, options in allowed.items():
        if field not in raw_values:
            continue
        value = str(raw_values[field]).strip()
        match = next((option for option in options if option == value), None)
        if match is None:
            match = next(
                (option for option in options if option.casefold() == value.casefold()),
                None,
            )
        if match is not None:
            cleaned[field] = match
    return cleaned
