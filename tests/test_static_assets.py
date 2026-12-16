"""Phase 8 deploy/visual parity: static media budgets, casing and video tags.

These rules keep the Streamlit Cloud (Linux, HTTPS) deployment identical to a
local Windows run: exact file-name casing, per-format video budgets, static/
size budget, no hotlinked media and the required video element attributes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"

VIDEO_MAX_BYTES = 4 * 1024 * 1024  # 4 MB per format
STATIC_MAX_BYTES = 25 * 1024 * 1024  # 25 MB for static/
REFERENCE_SOURCES = (
    PROJECT_ROOT / "ui" / "hero.py",
    PROJECT_ROOT / "ui" / "section_header.py",
    PROJECT_ROOT / "assets" / "styles.css",
)
HOTLINK_RE = re.compile(r'(?:src|href)\s*=\s*["\'](https?://[^"\']+)["\']')
STATIC_REF_RE = re.compile(r"/app/static/([\w.\-]+)")


def _reference_names() -> set[str]:
    names: set[str] = set()
    for source in REFERENCE_SOURCES:
        text = source.read_text(encoding="utf-8")
        names.update(STATIC_REF_RE.findall(text))
    return names


def test_static_file_names_match_disk_exactly() -> None:
    """Linux is case-sensitive: every referenced name must exist verbatim."""
    disk_names = {entry.name for entry in STATIC_DIR.iterdir() if entry.is_file()}
    missing = _reference_names() - disk_names
    assert not missing, f"referenced but missing from static/: {sorted(missing)}"


def test_static_references_use_exact_disk_casing() -> None:
    """A case-only mismatch works on Windows but 404s on Streamlit Cloud."""
    disk_names = {entry.name for entry in STATIC_DIR.iterdir() if entry.is_file()}
    lower_map = {name.lower(): name for name in disk_names}
    for name in _reference_names():
        assert name in disk_names, (
            f"{name} does not match disk casing; closest is "
            f"{lower_map.get(name.lower(), 'no case-insensitive match')}"
        )


def test_video_files_respect_per_format_budget() -> None:
    videos = [
        entry
        for entry in STATIC_DIR.iterdir()
        if entry.suffix.lower() in {".webm", ".mp4"}
    ]
    assert videos, "expected at least one committed video"
    over = {
        entry.name: entry.stat().st_size
        for entry in videos
        if entry.stat().st_size > VIDEO_MAX_BYTES
    }
    assert not over, f"videos over the 4 MB budget: {over}"


def test_static_dir_respects_total_budget() -> None:
    total = sum(
        entry.stat().st_size for entry in STATIC_DIR.rglob("*") if entry.is_file()
    )
    assert total <= STATIC_MAX_BYTES, f"static/ is {total} bytes"


def test_no_hotlinked_runtime_media() -> None:
    """Media must be committed locally, never fetched from third parties."""
    offenders: list[str] = []
    for source in (
        PROJECT_ROOT / "ui",
        PROJECT_ROOT / "assets",
        PROJECT_ROOT / "voice_component",
    ):
        for path in source.rglob("*"):
            if path.suffix.lower() not in {".py", ".css", ".js", ".html"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for url in HOTLINK_RE.findall(text):
                # Google Fonts stylesheets are the only allowed web dependency.
                if "fonts.googleapis.com" in url or "fonts.gstatic.com" in url:
                    continue
                offenders.append(f"{path.name}: {url}")
    assert not offenders, f"hotlinked media found: {offenders}"


def test_video_tags_have_required_attributes_and_both_formats() -> None:
    for source in (PROJECT_ROOT / "ui" / "hero.py", PROJECT_ROOT / "ui" / "section_header.py"):
        text = source.read_text(encoding="utf-8")
        video_tags = re.findall(r"<video[^>]*>", text)
        assert video_tags, f"{source.name} has no <video> tag"
        for tag in video_tags:
            for attr in ("autoplay", "muted", "loop", "playsinline", 'preload="metadata"', "poster="):
                assert attr in tag, f"{source.name}: video missing {attr}: {tag}"
        sources = dict(re.findall(r'src="(/app/static/[\w.\-]+)"[^>]*type="([\w/]+)"', text))
        assert "video/mp4" in sources.values(), f"{source.name}: no MP4 source (iOS parity)"
        assert "video/webm" in sources.values(), f"{source.name}: no WebM source"
        for name in STATIC_REF_RE.findall(text):
            assert (STATIC_DIR / name).exists(), f"{source.name}: missing {name}"


def test_credits_file_exists_and_lists_every_media_file() -> None:
    credits = STATIC_DIR / "CREDITS.md"
    assert credits.exists(), "static/CREDITS.md is required"
    text = credits.read_text(encoding="utf-8")
    for entry in STATIC_DIR.iterdir():
        if entry.suffix.lower() in {".mp4", ".webm", ".jpg", ".jpeg", ".png"}:
            assert entry.name in text, f"{entry.name} not credited in CREDITS.md"


def test_config_enables_static_serving() -> None:
    config = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "enableStaticServing = true" in config


def test_no_absolute_windows_or_local_urls_in_ui() -> None:
    """PC-only paths/ports break the Linux HTTPS deployment."""
    offenders: list[str] = []
    for path in list((PROJECT_ROOT / "ui").rglob("*.py")) + [
        PROJECT_ROOT / "assets" / "styles.css",
        PROJECT_ROOT / "ui" / "hero.py",
    ]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in (r"C:\\", r"localhost", r"127\.0\.0\.1", r"http://\d+\.\d+\.\d+\.\d+"):
            if re.search(pattern, text):
                offenders.append(f"{path.name}: {pattern}")
    assert not offenders, f"PC-only references found: {offenders}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
