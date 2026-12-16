# Static media credits

All files in this folder are served by the app through Streamlit static
serving (`.streamlit/config.toml` -> `enableStaticServing = true`) at
`/app/static/<file>`. Nothing here is hotlinked; no runtime file uses Git LFS.

## Videos (re-encoded for Phase 8 deploy budget)

| File | Size | Format | Source |
| --- | ---: | --- | --- |
| `wheat_field.mp4` | 2.29 MB | H.264 (faststart), no audio, 960px | re-encode of `wheat_field.webm` (below) |
| `wheat_field.webm` | 1.93 MB | VP9, no audio, 960px | re-encode of the baseline `wheat_field.webm` |
| `rice_field.mp4` | 2.54 MB | H.264 (faststart), no audio, 720px | re-encode of `rice_field.webm` (below) |
| `rice_field.webm` | 2.07 MB | VP9, no audio, 720px | re-encode of the baseline `rice_field.webm` |

Re-encodes were made locally with ffmpeg (dev-only tool, not committed):
audio track stripped, `preload="metadata"`, both MP4 and WebM sources are
referenced by `ui/hero.py` and `ui/section_header.py` so every device gets a
playable format; if autoplay is blocked the poster image keeps the layout.

**Original files provenance:** `wheat_field.webm` (1920x1080 VP9, 23s, with
opus audio) and `rice_field.webm` (720x576 VP8, 11.5s, with vorbis audio)
were received in the initial repository commit ("AgroVision baseline as
received"). Their upstream source and licence were not recorded with the
baseline. They are ambient farm footage used decoratively (muted, no audio,
no informational content). If you have the original Pexels/Pixabay/Unsplash
links, add them here; otherwise replace them with footage from those sites
and update this table.

## Images

| File | Size | Source |
| --- | ---: | --- |
| `editorial_field_hero.jpg` | 0.59 MB | baseline commit (see note) |
| `editorial_soil_botanical.jpg` | 0.56 MB | baseline commit (see note) |

## Install-shell icons (PNG, PWA manifest + apple-touch-icon)

| File | Size | Source |
| --- | ---: | --- |
| `icon-192.png` | maskable 192×192 | self-generated, AgroVision brand mark |
| `icon-512.png` | maskable 512×512 | self-generated, AgroVision brand mark |
| `apple-touch-icon.png` | 180×180 | self-generated, AgroVision brand mark |

## WebP derivatives (smaller, used where referenced)

| File | Size | Source |
| --- | ---: | --- |
| `editorial_field_hero.webp` | 0.07 MB | WebP re-encode of editorial_field_hero.jpg |
| `editorial_soil_botanical.webp` | 0.07 MB | WebP re-encode of editorial_soil_botanical.jpg |

Note: `farm_sunset.jpg` was removed (unused by any template).

Note: the two remaining JPEGs were also received in the initial commit; upstream
source/licence not recorded with the baseline. They are decorative photographs
(hero poster, menu photo, video poster).

## Self-generated / no external asset

- Inline SVG icons, noise textures and mask images inside
  `assets/styles.css` and `ui/icons.py` are self-generated data URIs; no
  external requests.
- Web fonts (Google Fonts, `display=swap`): Cormorant Garamond, Fraunces,
  JetBrains Mono, Plus Jakarta Sans, Noto Sans Telugu/Tamil/Devanagari/
  Kannada. Loaded via `@import` in `assets/styles.css`; fallback stacks are
  defined in `:root` (`--font-display`, `--font-sans`, `--font-mono`).

## Budgets (checked by `tests/test_static_assets.py`)

- Each video file <= 4 MB per format: OK (max 2.54 MB).
- `static/` total <= 25 MB: OK (10.4 MB).
- No Git LFS for runtime files.
