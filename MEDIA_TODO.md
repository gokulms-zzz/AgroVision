# MEDIA_TODO.md — AgroVision Phase 8B Visual Redesign

Procurement backlog for cinematic agri-tech media. Until these are sourced,
the app falls back to procedural CSS/SVG replacements (aurora blobs, SVG field
layers, canvas particles) so nothing blocks the build.

## Status
- **ffmpeg**: NOT installed on this machine. All procedural fallbacks are in
  place. Install ffmpeg when you can, then run the commands below to replace
  placeholders with real media.

---

## (a) Hero background video — slow, calm, golden-hour

**Search terms:**
- "golden hour wheat field drone 4k", "rice field sunrise drone aerial",
- "slow motion wheat field wind", "agricultural drone sunrise timelapse"

**Licence rules:**
- Use only CC0 / CC-BY / Pexels / Pixabay / Mixkit / Videvo free licence.
- Do NOT use watermarked Shutterstock / Getty / Adobe Stock previews.
- Attribution required for CC-BY: credit in `assets/MEDIA_CREDITS.md`.

**Target filenames:**
- `assets/hero_background.webm` (VP9, WebM)
- `assets/hero_background.mp4` (H.264, MP4, faststart)

**ffmpeg commands (run once ffmpeg is installed):**

```bash
# 1. Download source (manual — from Pexels/Pixabay/Mixkit) to assets/_src/hero_src.mp4

# 2. WebM (VP9) — CRF ~36, <=1280x720, 24-30fps, no audio, <=4MB
ffmpeg -i assets/_src/hero_src.mp4 \
  -c:v libvpx-vp9 -crf 36 -b:v 0 \
  -vf "scale=w=1280:h=720:force_original_aspect_ratio=decrease:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2" \
  -r 24 -an -movflags +faststart \
  assets/hero_background.webm

# 3. MP4 (H.264) — CRF ~30, <=1280x720, 24-30fps, no audio, faststart, <=4MB
ffmpeg -i assets/_src/hero_src.mp4 \
  -c:v libx264 -crf 30 -preset slow \
  -vf "scale=w=1280:h=720:force_original_aspect_ratio=decrease:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2" \
  -r 24 -an -movflags +faststart \
  assets/hero_background.mp4
```

**Poster:** `assets/hero_background_poster.webp` (extract mid-frame at 720p).

**Current fallback:** CSS-driven hero scrim + animated SVG sprout (see
`assets/styles.css` `.av-hero`, `ui/hero.py`, `ui/icons.py`).

---

## (b) How-it-works / Model Insights header video — seedlings, soil macro

**Search terms:**
- "seedling sprouting soil macro time lapse", "soil macro texture close up",
- "plant growing from soil timelapse 4k"

**Licence rules:** same as above — CC0 / CC-BY / Pexels / Pixabay / Mixkit.

**Target filenames:**
- `assets/model_insights_background.webm`
- `assets/model_insights_background.mp4`
- `assets/model_insights_poster.webp`

**ffmpeg commands:** identical to (a) but output to `model_insights_*`.

**Current fallback:** `assets/agrovision_farm_background.jpg` used as poster with
dark scrim (see `ui/section_header.py` `render_video_showcase`).

---

## (c) 4–6 stills

| # | Target filename | Description | Search term |
|---|-----------------|-------------|-------------|
| 1 | `assets/hero_poster.webp` | Hero poster (mid-frame of hero video) | wheat field golden hour |
| 2 | `assets/advisor_banner.jpg` | Advisor banner | farmer tablet field |
| 3 | `assets/about_banner.jpg` | About banner | botanical soil macro |
| 4 | `assets/soil_texture.webp` | Soil texture | clay soil macro texture |
| 5 | `assets/leaf_texture.webp` | Leaf/grain texture | rice leaf macro |
| 6 | `assets/grain_texture.webp` | Grain texture | rice grain close up |

**Licence rules:** CC0 / CC-BY from Pexels / Pixabay / Unsplash (photo).
Attribution in `assets/MEDIA_CREDITS.md` for CC-BY.

**Current fallbacks:**
- `assets/agrovision_farm_background.jpg` (hero poster fallback)
- CSS-generated poster via `ui/hero.py` (`poster="/app/static/editorial_field_hero.jpg"`)
- `ui/section_header.py` `render_editorial_banner` uses
  `assets/editorial_soil_botanical.jpg`

---

## Procedural replacements already in place (no download needed)

1. **Aurora blobs** — CSS radial gradients on `.stApp` + `.av-hero::after`
   spotlight (gold/emerald, low opacity, GPU-friendly).
2. **Film grain** — SVG fractalNoise data-URI on `.stApp::before`.
3. **Pollen/stardust drift** — `.stApp::after` animated radial gradients.
4. **Scroll parallax/fade** — `.av-fade-up` keyframe + cursor spotlight
   (`--mx`/`--my` radial gradients) in `ui/section_header.py` JS.
5. **SVG field/wave layers** — `ui/icons.py` `hero_sprout_svg()` animated
   sprout (stem grow, leaf sway, sun breathe).
6. **Canvas particles** — not yet added; see `TODO` below.

---

## To add when time permits

- Canvas particle field (pollen/dust) behind hero — lightweight, mobile-safe.
- `prefers-reduced-motion` already handled in styles.css §24 and section
  header JS.
- Video `preload="metadata"`, `poster`, `playsinline`, lazy start already set
  in `ui/hero.py` and `ui/section_header.py`.
