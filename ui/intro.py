"""Cinematic intro overlay for AgroVision (Phase 8C).

"A seed becomes a harvest." — pure CSS/SVG/vanilla JS, ~30KB, no libs,
no hotlinks, no audio. Injected onto ``window.parent.document.body`` so it
lives outside Streamlit's React root and survives reruns.

Sequence (~4-5s, 6s max failsafe):
  dark layer + aurora glow + drifting golden fireflies
  -> glowing seed pulses
  -> SVG stroke-draw grows stem/leaves/crop silhouette (wheat ears)
  -> golden light rays
  -> AgroVision wordmark reveals letter-by-letter with gold shimmer
  -> tagline fades in (selected language, EN fallback)
  -> thin progress bar with rotating translated status lines
  -> split-cutter reveals the app

Accessibility:
  - Visible Skip button (keyboard accessible, Esc skips)
  - Once per session (sessionStorage)
  - prefers-reduced-motion => 1s fade
  - Mobile: same sequence scaled with vw/clamp(), fewer particles
  - Failsafe always removes overlay so the user is never stuck
"""

from __future__ import annotations

import json
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from i18n import DEFAULT_LANGUAGE, intro_string


# ---------------------------------------------------------------------------
# CSS (inline, <= ~12KB)
# ---------------------------------------------------------------------------

_CSS = """
/* Cinematic intro overlay — Phase 8C */
/* Self-contained tokens (also defined in assets/styles.css) */
:root {
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
  --t-fast: 160ms;
}
#av-intro-overlay {
  position: fixed;
  inset: 0;
  z-index: 2147483647;
  display: grid;
  place-items: center;
  background: #040605;
  font-family: "Cormorant Garamond", "Fraunces", Georgia, serif;
  color: #f4efe6;
  overflow: hidden;
  transition: opacity 700ms cubic-bezier(0.22, 1, 0.36, 1);
  pointer-events: auto;
}
#av-intro-overlay.is-leaving {
  opacity: 0;
  pointer-events: none;
}
#av-intro-overlay.is-hidden {
  display: none !important;
}

/* Aurora glow blobs behind content */
#av-intro-overlay .av-aurora {
  position: fixed;
  inset: -20% -10%;
  z-index: 1;
  pointer-events: none;
  opacity: 0.55;
  background:
    radial-gradient(ellipse 80% 60% at 85% 15%, rgba(242,193,78,0.22), transparent 55%),
    radial-gradient(ellipse 70% 50% at 15% 85%, rgba(127,194,155,0.16), transparent 55%);
  background-size: 560px 560px;
  animation: av-aurora-drift 20s linear infinite;
}
@keyframes av-aurora-drift {
  0% { transform: translate3d(0,0,0) scale(1); }
  50% { transform: translate3d(-16px,-20px,0) scale(1.05); }
  100% { transform: translate3d(0,0,0) scale(1); }
}

/* Drifting golden fireflies (fewer on mobile via .av-intro-reduced-particles) */
.av-firefly {
  position: fixed;
  z-index: 2;
  pointer-events: none;
  width: 4px; height: 4px;
  border-radius: 50%;
  background: #f2c14e;
  box-shadow: 0 0 10px #f2c14e, 0 0 20px rgba(242,193,78,0.6);
  opacity: 0;
  animation: av-firefly-float var(--dur) var(--ease) infinite alternate;
}
@keyframes av-firefly-float {
  0% { transform: translate3d(var(--x), var(--y), 0); opacity: 0; }
  40% { opacity: 0.9; }
  60% { opacity: 0.5; }
  100% { transform: translate3d(var(--tx), var(--ty), 0); opacity: 0; }
}
.av-intro-reduced-particles .av-firefly { display: none !important; }

/* Stage surface */
.av-intro-stage {
  position: relative;
  z-index: 10;
  width: min(720px, 92vw);
  height: min(720px, 92vh);
  max-height: 720px;
  display: grid;
  place-items: center;
}

/* Glowing seed */
.av-seed {
  position: relative;
  width: clamp(64px, 14vw, 120px);
  height: clamp(64px, 14vw, 120px);
  border-radius: 50% 50% 40% 40%;
  background: radial-gradient(circle at 35% 35%, #f2c14e, #d9b46a 55%, #8a5a1a 100%);
  box-shadow: 0 0 30px rgba(242,193,78,0.55), 0 0 70px rgba(242,193,78,0.25);
  animation: av-seed-pulse 2.6s var(--ease) infinite;
  filter: drop-shadow(0 0 14px rgba(242,193,78,0.45));
}
@keyframes av-seed-pulse {
  0%, 100% { transform: scale(1); box-shadow: 0 0 30px rgba(242,193,78,0.55); }
  50% { transform: scale(1.08); box-shadow: 0 0 46px rgba(242,193,78,0.75); }
}
.av-seed-glint {
  position: absolute;
  inset: 25% 25% 25% 25%;
  border: 2px solid rgba(255,255,255,0.5);
  border-radius: 50%;
  animation: av-seed-glint 2.6s var(--ease) infinite;
}
@keyframes av-seed-glint {
  0% { transform: scale(0.6); opacity: 0; }
  50% { opacity: 0.7; }
  100% { transform: scale(1.05); opacity: 0; }
}

/* SVG crop silhouette — stroke draw */
.av-crop-svg {
  width: clamp(300px, 60vw, 520px);
  height: clamp(300px, 60vw, 520px);
  opacity: 0;
  animation: av-crop-fade 900ms var(--ease) 2.2s forwards;
  pointer-events: none;
}
.av-crop-svg path {
  fill: none;
  stroke: #f2c14e;
  stroke-width: 3.5;
  stroke-linecap: round;
  stroke-linejoin: round;
  stroke-dasharray: 1200;
  stroke-dashoffset: 1200;
  animation: av-stem-draw 2.6s var(--ease) 2.2s forwards;
}
@keyframes av-crop-fade { to { opacity: 1; } }
@keyframes av-stem-draw { to { stroke-dashoffset: 0; } }

/* Golden rays */
.av-rays {
  position: absolute;
  inset: 0;
  z-index: 0;
  opacity: 0;
  animation: av-rays-fade 700ms var(--ease) 4.2s forwards;
  pointer-events: none;
}
.av-ray {
  position: absolute;
  top: 50%; left: 50%;
  width: 2px; height: clamp(150px, 30vh, 300px);
  background: linear-gradient(to top, #f2c14e, transparent);
  filter: blur(2px);
  transform-origin: top center;
  opacity: 0;
}
.av-ray:nth-child(1) { transform: translate(-50%,-100%) rotate(-18deg); animation: av-ray-pulse 2s var(--ease) 4.6s infinite; }
.av-ray:nth-child(2) { transform: translate(-50%,-100%) rotate(0deg); animation: av-ray-pulse 2s var(--ease) 4.7s infinite; }
.av-ray:nth-child(3) { transform: translate(-50%,-100%) rotate(18deg); animation: av-ray-pulse 2s var(--ease) 4.8s infinite; }
@keyframes av-ray-pulse {
  0%, 100% { opacity: 0.55; transform: translate(-50%,-100%) scaleY(1); }
  50% { opacity: 0.85; transform: translate(-50%,-100%) scaleY(1.15); }
}
@keyframes av-rays-fade { to { opacity: 1; } }

/* Wordmark — letter by letter */
.av-wordmark {
  margin-top: clamp(1.2rem, 2.5vh, 2rem);
  font-size: clamp(2.2rem, 6vw, 3.6rem);
  font-weight: 500;
  letter-spacing: -0.02em;
  line-height: 1.05;
  opacity: 0;
  animation: av-wordmark-in 900ms var(--ease) 4.6s forwards;
  text-align: center;
}
.av-wordmark .av-letter {
  display: inline-block;
  opacity: 0;
  color: #f4efe6;
}
.av-wordmark .av-letter.is-gold { color: #f2c14e; }
.av-wordmark .av-letter { animation: av-letter-reveal 500ms var(--ease) both; }
@keyframes av-wordmark-in {
  to { opacity: 1; }
}
@keyframes av-letter-reveal {
  from { opacity: 0; transform: translateY(10px) scale(0.92); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}

/* Tagline */
.av-tagline {
  margin-top: clamp(0.75rem, 1.8vh, 1.2rem);
  font-family: "Plus Jakarta Sans", "Inter", sans-serif;
  font-size: clamp(0.95rem, 2vw, 1.25rem);
  color: #d6cebf;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  text-align: center;
  opacity: 0;
  animation: av-tagline-in 700ms var(--ease) 5.3s forwards;
}
@keyframes av-tagline-in { to { opacity: 1; } }

/* Progress bar + status */
.av-progress-wrap {
  margin-top: clamp(1.4rem, 3vh, 2rem);
  width: clamp(260px, 55vw, 460px);
  height: 3px;
  background: rgba(244,239,230,0.12);
  border-radius: 999px;
  overflow: hidden;
  position: relative;
  opacity: 0;
  animation: av-progress-in 700ms var(--ease) 5.5s forwards;
}
.av-progress-bar {
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, #f2c14e, #d9b46a);
  transform: scaleX(0);
  transform-origin: left center;
  animation: av-progress-fill 3.4s var(--ease) 5.6s forwards;
}
@keyframes av-progress-in { to { opacity: 1; } }
@keyframes av-progress-fill { to { transform: scaleX(1); } }
.av-status {
  position: absolute;
  top: -22px;
  left: 0;
  font-family: "Plus Jakarta Sans", "Inter", sans-serif;
  font-size: clamp(0.72rem, 1.6vw, 0.9rem);
  color: #f2c14e;
  letter-spacing: 0.05em;
  white-space: nowrap;
  opacity: 0;
  animation: av-status-cycle 3.4s var(--ease) 5.6s forwards;
}
@keyframes av-status-cycle {
  0%, 30% { opacity: 1; }
  33%, 63% { opacity: 0; }
  66%, 93% { opacity: 1; }
  96%, 100% { opacity: 0; }
}

/* Skip button */
.av-skip {
  position: fixed;
  top: clamp(1rem, 2vh, 1.4rem);
  left: 50%;
  transform: translateX(-50%);
  z-index: 2147483648;
  padding: 0.5rem 1rem;
  border-radius: 999px;
  border: 1px solid #d9b46a;
  background: rgba(7,9,8,0.7);
  color: #f2c14e;
  font-family: "Plus Jakarta Sans", "Inter", sans-serif;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  cursor: pointer;
  backdrop-filter: blur(10px);
  transition: border-color var(--t-fast), color var(--t-fast), background var(--t-fast);
}
.av-skip:focus-visible {
  outline: 2px solid #f2c14e;
  outline-offset: 2px;
}
.av-skip:hover {
  border-color: #ead098;
  color: #ead098;
  background: rgba(242,193,78,0.12);
}
.av-intro-reduced-motion .av-skip,
.av-intro-reduced-motion * { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }

/* Split-cutter reveal */
.av-reveal-curtain {
  position: fixed;
  top: 0; z-index: 2147483649;
  width: 50%; height: 100%;
  background: #040605;
  transition: transform 700ms cubic-bezier(0.77, 0, 0.175, 1);
  pointer-events: none;
}
.av-reveal-curtain.left { left: 0; transform: translateX(-100%); }
.av-reveal-curtain.right { right: 0; transform: translateX(100%); }
.av-reveal-curtain.is-open.left { transform: translateX(0); }
.av-reveal-curtain.is-open.right { transform: translateX(0); }
.av-reveal-seam {
  position: fixed;
  top: 0; left: 50%; width: 2px; height: 100%;
  background: #f2c14e;
  box-shadow: 0 0 14px #f2c14e;
  transform: translateX(-50%) scaleY(0);
  transform-origin: center center;
  transition: transform 500ms var(--ease);
  z-index: 2147483700;
  pointer-events: none;
}
.av-reveal-seam.is-glowing { transform: translateX(-50%) scaleY(1); }
"""

_SVG_CROP = (
    '<svg viewBox="0 0 220 220" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M110 210 Q110 150 110 110"/>'
    '<path d="M110 150 Q80 130 70 110 Q80 90 110 120"/>'
    '<path d="M110 150 Q140 130 150 110 Q140 90 110 120"/>'
    '<path d="M110 110 Q95 95 110 80 Q125 95 110 110"/>'
    '<path d="M102 98 Q90 85 102 72 Q114 85 102 98"/>'
    '<path d="M118 98 Q130 85 118 72 Q106 85 118 98"/>'
    '</svg>'
)


# ---------------------------------------------------------------------------
# JS runner
# ---------------------------------------------------------------------------

def _intro_js(meta: dict, lang: str) -> str:
    statuses = [
        intro_string("intro_status_soil", lang),
        intro_string("intro_status_climate", lang),
        intro_string("intro_status_ranking", lang),
    ]
    tagline = intro_string("intro_tagline_en", lang)
    skip_label = intro_string("intro_skip", lang)

    meta_json = json.dumps(meta or {})
    statuses_json = json.dumps(statuses)

    letters = "".join(
        '<span class="av-letter" style="animation-delay:{i}ms">{ch}</span>'.format(
            i=i * 90, ch=escape(ch)
        )
        for i, ch in enumerate("AgroVision")
    )

    html = (
        '<div class="av-aurora"></div>'
        '<div class="av-intro-stage">'
        '<div class="av-seed"><div class="av-seed-glint"></div></div>'
        '<div class="av-crop-svg">{svg}</div>'
        '<div class="av-rays">'
        '<div class="av-ray"></div><div class="av-ray"></div><div class="av-ray"></div>'
        '</div>'
        '<h1 class="av-wordmark">{letters}</h1>'
        '<div class="av-tagline">{tagline}</div>'
        '<div class="av-progress-wrap">'
        '<div class="av-progress-bar"></div>'
        '<div class="av-status">{status0}</div>'
        '</div>'
        '</div>'
        '<button type="button" class="av-skip" id="av-intro-skip">{skip}</button>'
        '<div class="av-reveal-curtain left"></div>'
        '<div class="av-reveal-curtain right"></div>'
        '<div class="av-reveal-seam"></div>'
    ).format(
        svg=_SVG_CROP,
        letters=letters,
        tagline=escape(tagline),
        status0=statuses[0],
        skip=escape(skip_label),
    )

    # JS template uses placeholder tokens so literal JS braces never clash
    # with Python f-string substitution.
    tmpl = r"""
    <script>
    (function () {
      try {
        var win = window.parent;
        var doc = win && win.document;
        if (!doc || !doc.body) return;

        var prefersReduced = win.matchMedia &&
          win.matchMedia("(prefers-reduced-motion: reduce)").matches;
        var isMobile = win.matchMedia &&
          win.matchMedia("(max-width: 900px)").matches;

        var seen = false;
        try { seen = win.sessionStorage && win.sessionStorage.getItem("av_intro_seen") === "1"; } catch (e) {}

        var failSafe = win.setTimeout(removeOverlay, 6200);

        var forceIntro = __FORCE__;

        var introHTML = __INTRO_HTML__;

        function bodyClass(add, remove) {
          if (!doc.body) return;
          if (add) doc.body.classList.add(add);
          if (remove) doc.body.classList.remove(remove);
        }

        function ensureOverlay() {
          var el = doc.getElementById("av-intro-overlay");
          if (!el) {
            el = doc.createElement("div");
            el.id = "av-intro-overlay";
            el.className = "av-intro-overlay";
            el.setAttribute("role", "dialog");
            el.setAttribute("aria-label", "AgroVision intro");
            el.setAttribute("aria-modal", "true");
            el.innerHTML = introHTML;
            doc.body.appendChild(el);
            bindEvents(el);
          }
          if (prefersReduced) doc.body.classList.add("av-intro-reduced-motion");
          if (isMobile) doc.body.classList.add("av-intro-reduced-particles");
          return el;
        }

        function bindEvents(el) {
          var skip = doc.getElementById("av-intro-skip");
          if (skip) {
            skip.onclick = function (e) {
              e.stopPropagation();
              dismiss();
            };
          }
          if (!doc.__avIntroEscBound) {
            doc.__avIntroEscBound = true;
            doc.addEventListener("keydown", function (e) {
              if (e.key === "Escape") dismiss();
            });
          }
        }

        function playSequence(el) {
          var statusEl = doc.querySelector(".av-status");
          var statuses = __STATUSES_JSON__;
          var si = 0;
          var statusTimer = win.setInterval(function () {
            if (!statusEl) return;
            statusEl.textContent = statuses[si];
            si = (si + 1) % statuses.length;
          }, 1100);

          win.setTimeout(function () {
            var l = doc.querySelector(".av-reveal-curtain.left");
            var r = doc.querySelector(".av-reveal-curtain.right");
            var seam = doc.querySelector(".av-reveal-seam");
            if (l) l.classList.add("is-open");
            if (r) r.classList.add("is-open");
            if (seam) seam.classList.add("is-glowing");
          }, 4700);

          win.setTimeout(dismiss, 5100);
        }

        function dismiss() {
          win.clearTimeout(failSafe);
          var el = doc.getElementById("av-intro-overlay");
          if (el) {
            el.classList.add("is-leaving");
            win.setTimeout(function () {
              el.classList.add("is-hidden");
              try { win.sessionStorage.setItem("av_intro_seen", "1"); } catch (e) {}
            }, 700);
          }
          bodyClass(null, "av-intro-reduced-motion");
          bodyClass(null, "av-intro-reduced-particles");
        }

        function removeOverlay() {
          win.clearTimeout(failSafe);
          var el = doc.getElementById("av-intro-overlay");
          if (el) el.remove();
          bodyClass(null, "av-intro-reduced-motion");
          bodyClass(null, "av-intro-reduced-particles");
        }

        doc.replayAgroVisionIntro = function () {
          var el = doc.getElementById("av-intro-overlay");
          if (el) el.remove();
          try { win.sessionStorage.removeItem("av_intro_seen"); } catch (e) {}
          ensureOverlay();
          playSequence(ensureOverlay());
        };

        function start() {
          var el = ensureOverlay();
          if ((seen && !forceIntro) || prefersReduced) {
            if (prefersReduced) {
              win.setTimeout(dismiss, 1000);
            } else {
              el.classList.add("is-hidden");
            }
            return;
          }
          playSequence(el);
        }

        doc.__avIntroStarted = true;
        start();
      } catch (err) {
        try {
          var el = window.parent.document.getElementById("av-intro-overlay");
          if (el) el.remove();
        } catch (e) {}
      }
    })();
    </script>
    """

    return (
        tmpl.replace("__INTRO_HTML__", json.dumps(html))
        .replace("__STATUSES_JSON__", statuses_json)
        .replace("__FORCE__", "true" if bool(meta.get("force")) else "false")
    )


def render_intro(lang: str = DEFAULT_LANGUAGE, force: bool = False) -> None:
    """Render the cinematic intro overlay.

    ``lang`` is the current i18n language code. ``force`` replays the intro
    regardless of sessionStorage (used by the "Replay Intro" link).
    """
    meta = {
        "records": "2,200",
        "crops": "22",
        "tagline": "Smart Crop Advisor",
        "voiceLabel": "Voice Concierge",
        "guideLabel": "Guide & Language",
        "force": force,
    }
    css = "<style>" + _CSS + "</style>"
    js = _intro_js(meta, lang)
    components.html(css + js, height=0)
