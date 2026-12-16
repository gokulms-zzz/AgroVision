"""Section headers, editorial video/photo bands, and interactive navigation/intro."""

from __future__ import annotations

import json
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from i18n import DEFAULT_LANGUAGE
from ui.icons import clean_text, icon


def render_section_header(
    title: str,
    subtitle: str = "",
    icon_name: str = "sprout",
    anchor_id: str = "",
) -> None:
    """Render a consistent section header with an inline SVG icon and subtitle."""
    safe_title = escape(clean_text(title))
    safe_sub = escape(clean_text(subtitle)) if subtitle else ""
    anchor_attr = f' id="{escape(anchor_id)}"' if anchor_id else ""
    sub_html = f'<p class="av-section-sub">{safe_sub}</p>' if safe_sub else ""

    st.markdown(
        f'<div class="av-section-head"{anchor_attr}>'
        f'<span class="av-section-icon">{icon(icon_name, size=19, stroke=1.75)}</span>'
        f'<div><h2 class="av-section-title">{safe_title}</h2>{sub_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_card_header(
    title: str,
    badge: str = "",
    icon_name: str = "flask",
    tone: str = "soil",
) -> None:
    """Render the top bar inside Soil, Climate, or Voice glass cards."""
    safe_title = escape(clean_text(title))
    chip_cls = (
        "av-icon-chip is-soil"
        if tone == "soil"
        else ("av-icon-chip is-green" if tone == "green" else "av-icon-chip")
    )
    pill_cls = "av-card-pill is-soil" if tone == "soil" else "av-card-pill is-climate"
    badge_html = f'<span class="{pill_cls}">{escape(badge)}</span>' if badge else ""
    st.markdown(
        f'<div class="av-card-header">'
        f'<div class="av-card-header-left">'
        f'<span class="{chip_cls}">{icon(icon_name, size=17, stroke=1.75)}</span>'
        f'<h3 class="av-card-title">{safe_title}</h3>'
        f'</div>'
        f'{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_input_meta(
    label: str,
    unit: str,
    icon_name: str,
    assumed_label: str = "",
) -> None:
    """Render a crisp input label + unit badge above a slider/number pair."""
    safe_label = escape(clean_text(label))
    safe_unit = escape(unit)
    assumed_html = (
        f'<span class="av-assumed-badge">{escape(clean_text(assumed_label))}</span>'
        if assumed_label
        else ""
    )
    st.markdown(
        f'<div class="av-input-meta">'
        f'<span class="av-input-name">{icon(icon_name, size=15, stroke=1.75)}<span>{safe_label}</span>{assumed_html}</span>'
        f'<span class="av-unit-chip">{safe_unit}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_range_bar(
    *,
    value: float,
    min_val: float,
    max_val: float,
    q25: float,
    q75: float,
    unit: str,
    decimals: int = 0,
) -> None:
    """Render a Low / Optimal / High range indicator bar grounded in dataset IQR."""
    span = max(float(max_val) - float(min_val), 1e-6)
    pos_pct = min(max(((float(value) - min_val) / span) * 100.0, 0.0), 100.0)
    opt_left = min(max(((float(q25) - min_val) / span) * 100.0, 0.0), 100.0)
    opt_right = min(max(((float(q75) - min_val) / span) * 100.0, opt_left), 100.0)
    opt_width = max(opt_right - opt_left, 4.0)

    if value < q25:
        status_cls, status_text = "is-low", "Low"
    elif value > q75:
        status_cls, status_text = "is-high", "High"
    else:
        status_cls, status_text = "is-optimal", "Optimal"

    fmt = f"{{:.{decimals}f}}"
    min_txt = fmt.format(min_val)
    max_txt = fmt.format(max_val)
    q25_txt = fmt.format(q25)
    q75_txt = fmt.format(q75)
    unit_suffix = f" {escape(unit)}" if unit and unit != "pH" else ""

    st.markdown(
        f'<div class="av-range-wrap" aria-hidden="true">'
        f'<div class="av-range-track">'
        f'<div class="av-range-optimal" style="left:{opt_left:.1f}%; width:{opt_width:.1f}%;"></div>'
        f'<div class="av-range-marker" style="left:{pos_pct:.1f}%;"></div>'
        f'</div>'
        f'<div class="av-range-labels">'
        f'<span class="av-range-bounds">{min_txt} – {max_txt}{unit_suffix}</span>'
        f'<span class="av-range-status {status_cls}">{status_text} · {q25_txt}–{q75_txt}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_video_showcase(
    *,
    kicker: str,
    title: str,
    description: str,
    specs: list[tuple[str, str]],
) -> None:
    """Render a Supima-style ambient looping video editorial showcase strip."""
    safe_kicker = escape(clean_text(kicker))
    safe_title = escape(clean_text(title))
    safe_desc = escape(clean_text(description))
    rows_html = "".join(
        f'<div class="av-band-row">'
        f'<span class="av-band-row-k">{escape(clean_text(k))}</span>'
        f'<span class="av-band-row-v">{escape(clean_text(v))}</span>'
        f'</div>'
        for k, v in specs
    )
    st.markdown(
        f'<section class="av-video-band" aria-label="Agronomic craft showcase">'
        f'<div class="av-video-band-media" aria-hidden="true">'
        f'<video class="av-video-band-video av-ambient-video" autoplay muted loop playsinline preload="auto" poster="/static/about_banner.svg">'
        f'<source src="https://assets.mixkit.co/videos/preview/mixkit-rice-field-at-sunset-1989-large.mp4" type="video/mp4">'
        f'<source src="https://assets.mixkit.co/videos/preview/mixkit-rice-field-at-sunset-1989-large.webm" type="video/webm">'
        f'</video>'
        f'<source src="/static/rice_field.mp4" type="video/mp4">'
        f'<source src="/static/rice_field.webm" type="video/webm">'
        f'</video>'
        f'</div>'
        f'<div class="av-video-band-scrim" aria-hidden="true"></div>'
        f'<div class="av-video-band-copy">'
        f'<div class="av-band-kicker">{safe_kicker}</div>'
        f'<h2 class="av-band-title">{safe_title}</h2>'
        f'<p class="av-band-desc">{safe_desc}</p>'
        f'</div>'
        f'<div class="av-video-band-specs">'
        f'<div class="av-band-ledger">{rows_html}</div>'
        f'</div>'
        f'</section>',
        unsafe_allow_html=True,
    )


def render_editorial_banner(*, kicker: str, title: str) -> None:
    """Render a moody botanical photo banner for the About/Architecture view."""
    st.markdown(
        f'<div class="av-editorial-banner">'
        f'<div class="av-editorial-banner-kicker">{escape(clean_text(kicker))}</div>'
        f'<h2 class="av-editorial-banner-title">{escape(clean_text(title))}</h2>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_interactive_enhancer(nav_meta: dict | None = None, lang: str = DEFAULT_LANGUAGE) -> None:
    """Mount intro curtain, sticky architectural nav, full-screen index drawer, and progressive effects.

    All persistent overlays are mounted directly on ``window.parent.document.body``
    (outside Streamlit's React root) so reruns never interfere with React reconciliation.
    """
    meta_json = json.dumps(
        nav_meta
        or {
            "records": "2,200",
            "crops": "22",
            "tagline": "Smart Crop Advisor",
            "voiceLabel": "Voice Concierge",
            "guideLabel": "Guide & Language",
        }
    )

    script = f"""
        <script>
        (function () {{
          try {{
            var win = window.parent;
            var doc = win && win.document;
            if (!doc || !doc.body) return;

            var meta = {meta_json};
            var prefersReduced = win.matchMedia &&
              win.matchMedia("(prefers-reduced-motion: reduce)").matches;
            var isMobile = win.matchMedia &&
              win.matchMedia("(max-width: 900px)").matches;

            // ----------------------------------------------------------
            // 0. Install shell: manifest + theme color + apple touch icon
            // ----------------------------------------------------------
            function ensurePwaLinks() {{
              var head = doc.head || doc.getElementsByTagName('head')[0];
              if (!head) return;
              if (!doc.getElementById('av-manifest-link')) {{
                var link = doc.createElement('link');
                link.id = 'av-manifest-link';
                link.rel = 'manifest';
                link.href = '/static/manifest.json';
                head.appendChild(link);
              }}
              if (!doc.getElementById('av-theme-color')) {{
                var mc = doc.createElement('meta');
                mc.id = 'av-theme-color';
                mc.name = 'theme-color';
                mc.content = '#070908';
                head.appendChild(mc);
              }}
              if (!doc.getElementById('av-apple-touch-icon')) {{
                var at = doc.createElement('link');
                at.id = 'av-apple-touch-icon';
                at.rel = 'apple-touch-icon';
                at.href = '/static/apple-touch-icon.png';
                head.appendChild(at);
              }}
            }}
            ensurePwaLinks();

            // ----------------------------------------------------------
            // 1. Intro Preloader Curtain (Outreach + Beauvoir + Mbau)
            // ----------------------------------------------------------
            function ensureIntroCurtain() {{
              var curtain = doc.getElementById("av-intro-curtain");
              if (!curtain) {{
                curtain = doc.createElement("div");
                curtain.id = "av-intro-curtain";
                curtain.className = "av-intro-curtain is-hidden";
                curtain.setAttribute("role", "dialog");
                curtain.setAttribute("aria-label", "AgroVision intro");
                curtain.innerHTML =
                  '<div class="av-intro-top">' +
                    '<div class="av-intro-telemetry"><span class="av-intro-telemetry-dot"></span><span>AGROVISION // AGRONOMIC ENGINE</span></div>' +
                    '<button type="button" class="av-intro-skip" id="av-intro-skip-btn">Skip Intro</button>' +
                  '</div>' +
                  '<div class="av-intro-center">' +
                    '<div class="av-intro-kicker">SEED · SOIL · HARVEST TELEMETRY</div>' +
                    '<div class="av-intro-wordmark-wrap"><h1 class="av-intro-wordmark">Agro<em>Vision</em></h1></div>' +
                    '<div class="av-intro-rule"><div class="av-intro-rule-fill" id="av-intro-fill"></div></div>' +
                    '<div class="av-intro-sub" id="av-intro-sub">Calibrating soil chemistry & ensemble intelligence</div>' +
                  '</div>' +
                  '<div class="av-intro-bottom">' +
                    '<span>DT · KNN · SVM · RF</span>' +
                    '<span class="av-intro-pct" id="av-intro-pct">000%</span>' +
                    '<span>SOIL-7 ATLAS</span>' +
                  '</div>';
                doc.body.appendChild(curtain);
              }}
              return curtain;
            }}

            function playIntro(force) {{
              var curtain = ensureIntroCurtain();
              var seen = false;
              try {{
                seen = win.sessionStorage && win.sessionStorage.getItem("av_intro_seen") === "1";
              }} catch (e) {{}}

              if ((seen && !force) || prefersReduced) {{
                curtain.classList.add("is-hidden");
                return;
              }}

              if (curtain.__timer) {{
                win.clearInterval(curtain.__timer);
              }}
              curtain.classList.remove("is-hidden", "is-leaving");

              var fill = doc.getElementById("av-intro-fill");
              var pctEl = doc.getElementById("av-intro-pct");
              if (fill) fill.style.transform = "scaleX(0)";
              if (pctEl) pctEl.textContent = "000%";

              function dismiss() {{
                if (curtain.__timer) {{
                  win.clearInterval(curtain.__timer);
                  curtain.__timer = null;
                }}
                try {{
                  if (win.sessionStorage) win.sessionStorage.setItem("av_intro_seen", "1");
                }} catch (e) {{}}
                curtain.classList.add("is-leaving");
                win.setTimeout(function () {{
                  curtain.classList.add("is-hidden");
                }}, 920);
              }}

              var skipBtn = doc.getElementById("av-intro-skip-btn");
              if (skipBtn) {{
                skipBtn.onclick = function (e) {{
                  e.stopPropagation();
                  dismiss();
                }};
              }}
              curtain.onclick = dismiss;

              var start = win.performance.now();
              var duration = 1550;
              curtain.__timer = win.setInterval(function () {{
                var elapsed = win.performance.now() - start;
                var p = Math.min(elapsed / duration, 1);
                var eased = 1 - Math.pow(1 - p, 2.2);
                var num = Math.round(eased * 100);
                if (fill) fill.style.transform = "scaleX(" + eased.toFixed(3) + ")";
                if (pctEl) pctEl.textContent = String(num).padStart(3, "0") + "%";
                if (p >= 1) {{
                  win.clearInterval(curtain.__timer);
                  curtain.__timer = null;
                  win.setTimeout(dismiss, 240);
                }}
              }}, 24);
            }}

            var introCurtain = ensureIntroCurtain();
            if (!doc.__avIntroStarted) {{
              doc.__avIntroStarted = true;
              playIntro(false);
            }}

            // ----------------------------------------------------------
            // 2. Sticky Architectural Top Navbar + Full-Screen Index Drawer
            // ----------------------------------------------------------
            function getTabLabels() {{
              var tabs = doc.querySelectorAll('.stTabs [data-testid="stTab"]');
              var labels = [];
              tabs.forEach(function (t, i) {{
                var txt = (t.textContent || "").trim();
                labels.push(txt || ("Section " + (i + 1)));
              }});
              return labels;
            }}

            function switchToTab(index, scrollTargetId) {{
              var tabs = doc.querySelectorAll('.stTabs [data-testid="stTab"]');
              if (tabs[index]) {{
                tabs[index].click();
              }}
              win.setTimeout(syncActiveTabUI, 60);
              win.setTimeout(function () {{
                syncActiveTabUI();
                if (scrollTargetId) {{
                  var el = doc.getElementById(scrollTargetId);
                  if (el) {{
                    el.scrollIntoView({{ behavior: prefersReduced ? "auto" : "smooth", block: "start" }});
                    return;
                  }}
                }}
                var tabList = doc.querySelector('.stTabs [role="tablist"]');
                if (tabList) {{
                  tabList.scrollIntoView({{ behavior: prefersReduced ? "auto" : "smooth", block: "start" }});
                }}
              }}, 110);
            }}

            function ensureTopNavAndDrawer() {{
              var nav = doc.getElementById("av-top-nav");
              if (!nav) {{
                nav = doc.createElement("header");
                nav.id = "av-top-nav";
                nav.className = "av-top-nav";
                nav.innerHTML =
                  '<div class="av-nav-brand" id="av-nav-home" title="Scroll to top">' +
                    '<div class="av-nav-mark">' +
                      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M7 20h10"/><path d="M10 20c5.5-2.5.8-6.4 3-10"/><path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z"/><path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z"/></svg>' +
                    '</div>' +
                    '<span class="av-nav-title">AgroVision</span>' +
                    '<span class="av-nav-coords">SOIL-7 // RF + SVM</span>' +
                  '</div>' +
                  '<nav class="av-nav-links" id="av-nav-links" aria-label="Primary sections"></nav>' +
                  '<div class="av-nav-actions">' +
                    '<button type="button" class="av-nav-pill" data-av-nav-film id="av-nav-film-btn">FILM: ON</button>' +
                    '<button type="button" class="av-nav-pill" id="av-nav-intro-btn">INTRO</button>' +
                    '<button type="button" class="av-nav-menu-btn" id="av-nav-menu-btn">INDEX ☰</button>' +
                  '</div>';
                doc.body.appendChild(nav);
              }}

              var overlay = doc.getElementById("av-menu-overlay");
              if (!overlay) {{
                overlay = doc.createElement("aside");
                overlay.id = "av-menu-overlay";
                overlay.className = "av-menu-overlay";
                overlay.setAttribute("aria-hidden", "true");
                overlay.innerHTML =
                  '<div class="av-menu-left">' +
                    '<div class="av-menu-head">' +
                      '<span class="av-menu-eyebrow">AGROVISION // EDITORIAL INDEX</span>' +
                      '<button type="button" class="av-menu-close" id="av-menu-close-btn">CLOSE ✕</button>' +
                    '</div>' +
                    '<div class="av-menu-list" id="av-menu-list"></div>' +
                    '<div class="av-intro-bottom"><span>BEAU · OUTREACH · MBAU · SUPIMA INSPIRED</span><span id="av-menu-tagline"></span></div>' +
                  '</div>' +
                  '<div class="av-menu-right">' +
                    '<div>' +
                      '<img class="av-menu-photo" src="/static/editorial_soil_botanical.jpg" alt="Botanical soil macro">' +
                    '</div>' +
                    '<div class="av-menu-specs">' +
                      '<div class="av-menu-spec"><div class="av-menu-spec-k">Dataset Records</div><div class="av-menu-spec-v" id="av-spec-records"></div></div>' +
                      '<div class="av-menu-spec"><div class="av-menu-spec-k">Crop Classes</div><div class="av-menu-spec-v" id="av-spec-crops"></div></div>' +
                      '<div class="av-menu-spec"><div class="av-menu-spec-k">Input Signals</div><div class="av-menu-spec-v">N·P·K·pH·°C·%·mm</div></div>' +
                      '<div class="av-menu-spec"><div class="av-menu-spec-k">ML Architecture</div><div class="av-menu-spec-v">RF · KNN · SVM · DT</div></div>' +
                    '</div>' +
                  '</div>';
                doc.body.appendChild(overlay);
              }}

              // Update telemetry text in overlay
              var recEl = doc.getElementById("av-spec-records");
              var cropEl = doc.getElementById("av-spec-crops");
              var tagEl = doc.getElementById("av-menu-tagline");
              if (recEl) recEl.textContent = meta.records;
              if (cropEl) cropEl.textContent = meta.crops;
              if (tagEl) tagEl.textContent = meta.tagline;

              // Populate localized links in top nav & menu drawer
              var tabLabels = getTabLabels();
              var navLinks = doc.getElementById("av-nav-links");
              var menuList = doc.getElementById("av-menu-list");

              if (navLinks) {{
                navLinks.innerHTML = "";
                tabLabels.forEach(function (label, idx) {{
                  var btn = doc.createElement("button");
                  btn.type = "button";
                  btn.className = "av-nav-link";
                  btn.setAttribute("data-av-tab-index", String(idx));
                  btn.textContent = "0" + (idx + 1) + " · " + label;
                  btn.onclick = function () {{ switchToTab(idx, null); }};
                  navLinks.appendChild(btn);
                }});
              }}

              function makeMenuRow(titleText, numText, onClick) {{
                var item = doc.createElement("button");
                item.type = "button";
                item.className = "av-menu-item";
                var titleSpan = doc.createElement("span");
                titleSpan.className = "av-menu-item-title";
                titleSpan.textContent = titleText;
                var numSpan = doc.createElement("span");
                numSpan.className = "av-menu-item-num";
                numSpan.textContent = numText;
                item.appendChild(titleSpan);
                item.appendChild(numSpan);
                item.onclick = onClick;
                return item;
              }}

              if (menuList) {{
                menuList.innerHTML = "";
                tabLabels.forEach(function (label, idx) {{
                  menuList.appendChild(makeMenuRow(
                    label,
                    "0" + (idx + 1) + " / SECTION",
                    function () {{
                      closeMenu();
                      switchToTab(idx, idx === 0 ? "agrovision-form-anchor" : (idx === 1 ? "agrovision-insights-anchor" : null));
                    }}
                  ));
                }});

                menuList.appendChild(makeMenuRow(
                  meta.voiceLabel,
                  "04 / AUDIO",
                  function () {{
                    closeMenu();
                    switchToTab(0, "agrovision-form-anchor");
                  }}
                ));

                menuList.appendChild(makeMenuRow(
                  meta.guideLabel,
                  "05 / SIDEBAR",
                  function () {{
                    closeMenu();
                    var expandBtn = doc.querySelector('[data-testid="stExpandSidebarButton"] button, [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] button');
                    if (expandBtn) expandBtn.click();
                  }}
                ));
              }}

              function openMenu() {{
                overlay.classList.add("is-open");
                overlay.setAttribute("aria-hidden", "false");
              }}
              function closeMenu() {{
                overlay.classList.remove("is-open");
                overlay.setAttribute("aria-hidden", "true");
              }}

              var menuBtn = doc.getElementById("av-nav-menu-btn");
              var closeBtn = doc.getElementById("av-menu-close-btn");
              var homeBtn = doc.getElementById("av-nav-home");
              var introBtn = doc.getElementById("av-nav-intro-btn");
              var filmBtn = doc.getElementById("av-nav-film-btn");

              if (menuBtn) menuBtn.onclick = openMenu;
              if (closeBtn) closeBtn.onclick = closeMenu;
              if (homeBtn) homeBtn.onclick = function () {{
                win.scrollTo({{ top: 0, behavior: prefersReduced ? "auto" : "smooth" }});
              }};
              if (introBtn) introBtn.onclick = function () {{ playIntro(true); }};

              if (filmBtn) {{
                filmBtn.onclick = function () {{
                  var vids = doc.querySelectorAll("video.av-ambient-video");
                  var shouldPause = filmBtn.getAttribute("data-paused") !== "1";
                  vids.forEach(function (v) {{
                    try {{
                      if (shouldPause) v.pause();
                      else v.play();
                    }} catch (e) {{}}
                  }});
                  filmBtn.setAttribute("data-paused", shouldPause ? "1" : "0");
                  filmBtn.textContent = shouldPause ? "FILM: PAUSED" : "FILM: ON";
                }};
              }}

              if (!doc.__avEscMenuBound) {{
                doc.__avEscMenuBound = true;
                doc.addEventListener("keydown", function (e) {{
                  if (e.key === "Escape") closeMenu();
                }});
              }}
            }}

            // Align top navbar precisely with [data-testid="stMain"] so sidebar toggle never collides
            function syncNavGeometry() {{
              var nav = doc.getElementById("av-top-nav");
              var main = doc.querySelector('[data-testid="stMain"]');
              if (!nav || !main) return;
              var rect = main.getBoundingClientRect();
              var sidebarOpen = rect.left > 120;
              var leftPad = sidebarOpen ? 20 : 68;
              var rightPad = 20;
              var computedLeft = Math.max(rect.left + leftPad, leftPad);
              var computedWidth = Math.max(rect.width - leftPad - rightPad, 260);
              nav.style.setProperty("--av-nav-left", computedLeft + "px");
              nav.style.setProperty("--av-nav-width", computedWidth + "px");
            }}

            ensureTopNavAndDrawer();
            syncNavGeometry();

            if (doc.__avMainResizeObserver) {{
              doc.__avMainResizeObserver.disconnect();
            }}
            var mainEl = doc.querySelector('[data-testid="stMain"]');
            if (mainEl && win.ResizeObserver) {{
              doc.__avMainResizeObserver = new win.ResizeObserver(function () {{
                win.requestAnimationFrame(syncNavGeometry);
              }});
              doc.__avMainResizeObserver.observe(mainEl);
            }}

            // Ensure background videos attempt autoplay smoothly
            doc.querySelectorAll("video.av-ambient-video").forEach(function (v) {{
              v.muted = true;
              if (v.paused && (!doc.getElementById("av-nav-film-btn") || doc.getElementById("av-nav-film-btn").getAttribute("data-paused") !== "1")) {{
                var p = v.play();
                if (p && p.catch) p.catch(function () {{}});
              }}
            }});

            // ----------------------------------------------------------
            // 3. Cursor spotlight on hero, stat cards, and result cards
            // ----------------------------------------------------------
            if (!doc.__avSpotlightBound) {{
              doc.__avSpotlightBound = true;
              doc.addEventListener("pointermove", function (e) {{
                var target = e.target && e.target.closest
                  ? e.target.closest(".av-stat-card, .av-result-card, .av-hero")
                  : null;
                if (!target) return;
                var rect = target.getBoundingClientRect();
                target.style.setProperty("--mx", (e.clientX - rect.left) + "px");
                target.style.setProperty("--my", (e.clientY - rect.top) + "px");
              }}, {{ passive: true }});
            }}

            // ----------------------------------------------------------
            // 4. Hero CTAs: smooth scroll to form or jump to Insights tab
            // ----------------------------------------------------------
            if (!doc.__avCtaBound) {{
              doc.__avCtaBound = true;
              doc.addEventListener("click", function (e) {{
                var cta = e.target && e.target.closest ? e.target.closest("[data-av-action]") : null;
                if (!cta) return;
                var action = cta.getAttribute("data-av-action");
                if (action === "scroll-form") {{
                  e.preventDefault();
                  switchToTab(0, "agrovision-form-anchor");
                }} else if (action === "open-insights") {{
                  e.preventDefault();
                  switchToTab(1, "agrovision-insights-anchor");
                }}
              }});
            }}

            // ----------------------------------------------------------
            // 5. Sync the sticky top nav active link with the selected tab
            // ----------------------------------------------------------
            function syncActiveTabUI() {{
              var tabs = doc.querySelectorAll('.stTabs [data-testid="stTab"]');
              var active = null;
              var activeIndex = -1;
              tabs.forEach(function (tab, index) {{
                if (tab.getAttribute("aria-selected") === "true") {{
                  active = tab;
                  activeIndex = index;
                }}
              }});

              if (active) {{
                var tablist = active.closest('[role="tablist"]');
                if (tablist) {{
                  var indicator = tablist.querySelector(".av-tab-indicator");
                  if (!indicator) {{
                    indicator = doc.createElement("div");
                    indicator.className = "av-tab-indicator";
                    tablist.insertBefore(indicator, tablist.firstChild);
                  }}
                  tablist.classList.add("av-has-indicator");
                  indicator.style.width = active.offsetWidth + "px";
                  indicator.style.transform = "translateX(" + active.offsetLeft + "px)";
                }}
              }}

              // Sync sticky top nav active highlight
              doc.querySelectorAll("#av-nav-links .av-nav-link").forEach(function (btn) {{
                var idx = parseInt(btn.getAttribute("data-av-tab-index") || "-1", 10);
                btn.classList.toggle("is-active", idx === activeIndex);
              }});
            }}

            syncActiveTabUI();

            if (doc.__avTabClickHandler) {{
              doc.removeEventListener("click", doc.__avTabClickHandler, true);
            }}
            doc.__avTabClickHandler = function (e) {{
              if (e.target && e.target.closest && e.target.closest('.stTabs [data-testid="stTab"]')) {{
                win.setTimeout(syncActiveTabUI, 25);
                win.setTimeout(syncActiveTabUI, 140);
                win.setTimeout(syncActiveTabUI, 350);
              }}
            }};
            doc.addEventListener("click", doc.__avTabClickHandler, true);

            if (doc.__avResizeHandler) {{
              win.removeEventListener("resize", doc.__avResizeHandler);
            }}
            doc.__avResizeHandler = function () {{
              win.requestAnimationFrame(function () {{
                syncActiveTabUI();
                syncNavGeometry();
              }});
            }};
            win.addEventListener("resize", doc.__avResizeHandler);

            if (doc.__avTabsObserver) {{
              doc.__avTabsObserver.disconnect();
            }}
            var observedTablist = doc.querySelector('.stTabs [role="tablist"]');
            if (observedTablist && win.MutationObserver) {{
              doc.__avTabsObserver = new win.MutationObserver(function () {{
                win.requestAnimationFrame(syncActiveTabUI);
              }});
              doc.__avTabsObserver.observe(observedTablist, {{
                subtree: true,
                attributes: true,
                attributeFilter: ["aria-selected"]
              }});
            }}

            // ----------------------------------------------------------
            // 6. Count-up numbers on stat cards
            // ----------------------------------------------------------
            var counters = doc.querySelectorAll(".av-count[data-count-to]");
            counters.forEach(function (el) {{
              var target = parseFloat(el.getAttribute("data-count-to"));
              var decimals = parseInt(el.getAttribute("data-count-decimals") || "0", 10);
              var suffix = el.getAttribute("data-count-suffix") || "";
              var sig = target + "|" + decimals + "|" + suffix;
              if (el.getAttribute("data-av-counted") === sig) return;
              el.setAttribute("data-av-counted", sig);

              if (prefersReduced || !isFinite(target)) return;

              var start = win.performance.now();
              var duration = 680;
              function frame(now) {{
                var progress = Math.min((now - start) / duration, 1);
                var eased = 1 - Math.pow(1 - progress, 3);
                var current = target * eased;
                el.textContent = decimals > 0
                  ? current.toFixed(decimals) + suffix
                  : Math.round(current).toLocaleString() + suffix;
                if (progress < 1) {{
                  win.requestAnimationFrame(frame);
                }} else {{
                  el.textContent = decimals > 0
                    ? target.toFixed(decimals) + suffix
                    : Math.round(target).toLocaleString() + suffix;
                }}
              }}
              win.requestAnimationFrame(frame);
            }});

            // ----------------------------------------------------------
            // 7. Install prompt (beforeinstallprompt) — Android Chrome
            // ----------------------------------------------------------
            var deferredPrompt = null;
            win.addEventListener('beforeinstallprompt', function (e) {{
              e.preventDefault();
              deferredPrompt = e;
              doc.dispatchEvent(new CustomEvent('av-install-ready'));
            }});
            doc.avInstallApp = function () {{
              if (!deferredPrompt) return false;
              deferredPrompt.prompt();
              deferredPrompt.userChoice.then(function () {{
                deferredPrompt = null;
              }});
              return true;
            }};

            // iOS Safari: no beforeinstallprompt; user uses Share -> Add to
            // Home Screen. Detect so we can show tailored instructions.
            doc.avIsIos = !!win.navigator.platform &&
              /iPad|iPhone|iPod/.test(win.navigator.platform);
          }} catch (err) {{
            /* Graceful no-op when cross-origin restricted */
          }}
        }})();
        </script>
    """
    components.html(script, height=0)

    # ---------- Phase 8C: Cinematic intro overlay ----------
    from ui.intro import render_intro
    render_intro(lang=lang)
