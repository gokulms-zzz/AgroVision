#!/usr/bin/env python
"""Phase 8A visual/runtime parity harness (Playwright).

Opens one running AgroVision instance at ``--base-url`` in three viewports,
visits every tab in every language, saves full-page screenshots under
``reports/parity/<label>/`` and records the things that differ between a
Windows host and a Linux deployment:

* JavaScript console errors and uncaught page errors,
* failed requests and HTTP >= 400 responses (missing video/font/image),
* horizontal overflow (document and per-element),
* the screenshot pixels themselves.

The same script is used for the Windows baseline and for the Linux proxy, so
every difference in the output is caused by the server/OS, not by the client:

    # baseline (local Windows app on :8501)
    python scripts/parity_check.py --base-url http://127.0.0.1:8501 --label local

    # Linux proxy (same code, same ports, WSL/Docker on :8502)
    python scripts/parity_check.py --base-url http://127.0.0.1:8502 --label linux

    # diff the two runs
    python scripts/parity_check.py --compare local linux

Requires:  python -m pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "reports" / "parity"

# (label, width, height)
DEFAULT_VIEWPORTS = ("1440x900", "768x1024", "390x844")

# Language code -> the exact label Streamlit renders on the language menu.
# Kept in sync with i18n.LANGUAGES; duplicated here so this script has no
# dependency on the app's import graph.
DEFAULT_LANGUAGES = {
    "en": "English",
    "te": "తెలుగు",
    "ta": "தமிழ்",
    "hi": "हिन्दी",
    "kn": "ಕನ್ನಡ",
}

# The intro curtain plays once per browser session; hiding it keeps every
# screenshot deterministic.  Use --show-intro to capture the curtain itself.
INIT_SKIP_INTRO = """
try { window.sessionStorage.setItem('av_intro_seen', '1'); } catch (e) {}
"""

# Freeze ambient video so two runs decode the same frame.
FREEZE_VIDEO_JS = """
() => {
  const out = [];
  document.querySelectorAll('video').forEach((v) => {
    try {
      v.pause();
      if (Number.isFinite(v.duration) && v.duration > 0 && v.currentTime !== 0) {
        v.currentTime = 0;
      }
      out.push({src: v.currentSrc || v.src || '', paused: v.paused, t: v.currentTime});
    } catch (e) { out.push({error: String(e)}); }
  });
  return out;
}
"""

OVERFLOW_JS = """
() => {
  const de = document.documentElement;
  const overflow = Math.max(0, de.scrollWidth - de.clientWidth);
  const wide = [];
  if (overflow > 0) {
    const limit = de.clientWidth;
    document.querySelectorAll('body *').forEach((el) => {
      const r = el.getBoundingClientRect();
      if (r.width > limit + 1 && r.right > limit + 1) {
        wide.push({
          tag: el.tagName.toLowerCase(),
          cls: (el.getAttribute('class') || '').slice(0, 80),
          width: Math.round(r.width),
          right: Math.round(r.right),
        });
      }
    });
  }
  return {scrollWidth: de.scrollWidth, clientWidth: de.clientWidth, overflow, wide: wide.slice(0, 10)};
}
"""

SETTLE_JS = """
() => {
  const spinners = document.querySelectorAll('[data-testid="stSpinner"]');
  const fontsReady = document.fonts ? document.fonts.status === 'loaded' : true;
  const main = document.querySelector('[data-testid="stMain"]');
  return spinners.length === 0 && fontsReady && !!main;
}
"""


def _log(message: str) -> None:
    print(f"[parity] {message}", flush=True)


def _parse_viewports(raw: list[str]) -> list[tuple[str, int, int]]:
    viewports = []
    for item in raw:
        width, _, height = item.partition("x")
        viewports.append((item, int(width), int(height)))
    return viewports


def _settle(page: Any, timeout_ms: int = 90_000) -> None:
    """Wait until Streamlit finished the rerun and web fonts are ready."""
    page.wait_for_function(SETTLE_JS, timeout=timeout_ms)
    # One extra frame so post-rerun enhancer scripts (nav geometry, counters,
    # tab indicator) have run at least once.
    page.wait_for_timeout(600)


def _switch_language(page: Any, code: str, label: str) -> bool:
    """Pick ``label`` in the sidebar language menu.  Returns True on success."""
    button = page.locator('[data-testid="stMenuButton"]').first
    button.wait_for(state="attached", timeout=30_000)
    if not button.is_visible():
        # Mobile/desktop with a collapsed sidebar: open it first.
        toggle = page.locator(
            '[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarOpenButton"]'
        ).first
        if toggle.count() and toggle.is_visible():
            toggle.click()
            page.wait_for_timeout(500)
    current = (button.inner_text() or "").strip()
    if label in current:
        return True
    button.click()
    try:
        option = page.locator('[role="menuitem"]').filter(has_text=label).first
        option.wait_for(state="visible", timeout=10_000)
        option.click()
    except Exception as error:  # noqa: BLE001 - surfaced in the report
        page.keyboard.press("Escape")
        _log(f"language switch to {code} failed: {error}")
        return False
    _settle(page)
    return label in (page.locator('[data-testid="stMenuButton"]').first.inner_text() or "")


def _click_tab(page: Any, index: int) -> None:
    """Activate tab ``index``.

    The design system hides the native tab strip (``.stTabs [role=tablist]`` is
    ``display:none`` at every width) and drives the panels from the injected
    navbar/drawer, so Playwright cannot click the strip directly.  A synthetic
    ``.click()`` on the tab element takes exactly the same React path as the
    navbar and drawer handlers (``ui/section_header.py``).
    """
    count = page.evaluate(
        "() => document.querySelectorAll('.stTabs [role=\"tab\"]').length"
    )
    if index >= count:
        raise IndexError(f"tab {index} not present ({count} tabs)")
    page.evaluate(
        """(i) => {
            const tabs = document.querySelectorAll('.stTabs [role="tab"]');
            tabs[i].click();
        }""",
        index,
    )
    page.wait_for_function(
        """(i) => {
            const tabs = document.querySelectorAll('.stTabs [role="tab"]');
            return !!tabs[i] && tabs[i].getAttribute('aria-selected') === 'true';
        }""",
        arg=index,
        timeout=30_000,
    )
    page.wait_for_timeout(300)
    _settle(page)


def _tab_labels(page: Any) -> list[str]:
    # The strip is display:none by design, so use text_content (innerText is
    # not reliable for non-rendered elements).
    labels = page.evaluate(
        """() => [...document.querySelectorAll('.stTabs [role="tab"]')]
              .map(t => (t.textContent || '').trim().replace(/\\s+/g, ' '))"""
    )
    return list(labels)


def run_capture(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    base_url = args.base_url.rstrip("/")
    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    viewports = _parse_viewports(args.viewports)
    languages = DEFAULT_LANGUAGES
    if args.languages:
        wanted = [code.strip() for code in args.languages.split(",")]
        languages = {code: DEFAULT_LANGUAGES[code] for code in wanted}

    report: dict[str, Any] = {
        "label": args.label,
        "base_url": base_url,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "client": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "viewports": {},
        "console_errors": [],
        "page_errors": [],
        "failed_requests": [],
        "bad_responses": [],
        "overflow": [],
        "screenshots": [],
        "problems": [],
    }

    started = time.time()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        for viewport_label, width, height in viewports:
            context = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=1,
                locale="en-US",
                timezone_id="UTC",
                color_scheme="dark",
                reduced_motion="reduce",
                ignore_https_errors=True,
            )
            if not args.show_intro:
                context.add_init_script(INIT_SKIP_INTRO)
            page = context.new_page()

            def _console(msg: Any) -> None:
                if msg.type in {"error", "warning"}:
                    report["console_errors"].append(
                        {
                            "viewport": viewport_label,
                            "type": msg.type,
                            "text": msg.text[:500],
                            "location": str(msg.location),
                        }
                    )

            def _page_error(err: Any) -> None:
                report["page_errors"].append({"viewport": viewport_label, "error": str(err)[:500]})

            def _request_failed(req: Any) -> None:
                failure = req.failure or ""
                report["failed_requests"].append(
                    {
                        "viewport": viewport_label,
                        "url": req.url,
                        "method": req.method,
                        "failure": failure,
                        "resource_type": req.resource_type,
                    }
                )

            def _response(res: Any) -> None:
                if res.status >= 400:
                    report["bad_responses"].append(
                        {
                            "viewport": viewport_label,
                            "status": res.status,
                            "url": res.url,
                            "resource_type": res.request.resource_type,
                        }
                    )

            page.on("console", _console)
            page.on("pageerror", _page_error)
            page.on("requestfailed", _request_failed)
            page.on("response", _response)

            _log(f"{args.label} {viewport_label}: loading {base_url}")
            page.goto(base_url, wait_until="load", timeout=120_000)
            page.wait_for_selector('[data-testid="stMain"]', timeout=120_000, state="attached")
            page.wait_for_selector(
                '.stTabs [role="tab"]', timeout=120_000, state="attached"
            )
            _settle(page)

            tab_labels = _tab_labels(page)
            tab_indexes = list(range(len(tab_labels))) if args.all_tabs is None else args.all_tabs
            _log(f"{args.label} {viewport_label}: tabs = {tab_labels}")

            for lang_code, lang_label in languages.items():
                if not _switch_language(page, lang_code, lang_label):
                    report["problems"].append(
                        f"{viewport_label}: could not switch language to {lang_code}"
                    )
                    continue
                for tab_index in tab_indexes:
                    _click_tab(page, tab_index)
                    page.evaluate(FREEZE_VIDEO_JS)
                    page.wait_for_timeout(300)

                    overflow = page.evaluate(OVERFLOW_JS)
                    if overflow["overflow"] > 0:
                        report["overflow"].append(
                            {
                                "viewport": viewport_label,
                                "language": lang_code,
                                "tab": tab_index,
                                **overflow,
                            }
                        )

                    tab_name = (
                        tab_labels[tab_index].replace(" ", "_").replace("/", "-").lower()
                        if tab_index < len(tab_labels)
                        else f"tab{tab_index}"
                    )
                    rel = Path(viewport_label) / f"{lang_code}_{tab_index + 1}_{tab_name}.png"
                    target = out_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(target), full_page=True)
                    report["screenshots"].append(str(rel).replace("\\", "/"))
                    _log(f"  saved {rel}")

            context.close()
        browser.close()

    report["duration_seconds"] = round(time.time() - started, 1)
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "console.log").write_text(
        "\n".join(
            f"{item['viewport']} [{item['type']}] {item['text']}"
            for item in report["console_errors"]
        ),
        encoding="utf-8",
    )

    problems = len(report["problems"]) + len(report["page_errors"]) + len(report["bad_responses"])
    _log(
        f"done: {len(report['screenshots'])} screenshots, "
        f"{len(report['console_errors'])} console messages, "
        f"{len(report['failed_requests'])} failed requests, "
        f"{len(report['bad_responses'])} HTTP>=400, "
        f"{len(report['overflow'])} overflow, "
        f"{problems} problems -> {out_dir}"
    )
    return 0


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _pixel_diff(path_a: Path, path_b: Path, tolerance: int) -> dict[str, Any]:
    from PIL import Image, ImageChops

    with Image.open(path_a) as img_a, Image.open(path_b) as img_b:
        if img_a.size != img_b.size:
            return {
                "kind": "size",
                "a": list(img_a.size),
                "b": list(img_b.size),
                "diff_ratio": 1.0,
            }
        rgba_a = img_a.convert("RGBA")
        rgba_b = img_b.convert("RGBA")
        diff = ImageChops.difference(rgba_a, rgba_b)
        # Count pixels whose per-channel difference exceeds the tolerance.
        mask = diff.convert("L").point(lambda value: 255 if value > tolerance else 0)
        differing = sum(mask.histogram()[255:])
        total = rgba_a.size[0] * rgba_a.size[1]
        return {"kind": "pixels", "differing": differing, "total": total, "diff_ratio": differing / total}


def run_compare(args: argparse.Namespace) -> int:
    root = Path(args.out)
    dir_a = root / args.compare[0]
    dir_b = root / args.compare[1]
    if not dir_a.is_dir() or not dir_b.is_dir():
        print(f"missing run directory: {dir_a} or {dir_b}", file=sys.stderr)
        return 2

    files_a = {p.relative_to(dir_a) for p in dir_a.rglob("*.png")}
    files_b = {p.relative_to(dir_b) for p in dir_b.rglob("*.png")}
    only_a = sorted(str(p) for p in files_a - files_b)
    only_b = sorted(str(p) for p in files_b - files_a)

    results = []
    for rel in sorted(files_a & files_b):
        entry = _pixel_diff(dir_a / rel, dir_b / rel, args.tolerance)
        entry["file"] = str(rel).replace("\\", "/")
        results.append(entry)
    results.sort(key=lambda item: -item["diff_ratio"])

    report_a = json.loads((dir_a / "report.json").read_text(encoding="utf-8"))
    report_b = json.loads((dir_b / "report.json").read_text(encoding="utf-8"))
    signals = {}
    for key in (
        "console_errors",
        "page_errors",
        "failed_requests",
        "bad_responses",
        "overflow",
        "problems",
    ):
        signals[key] = {
            args.compare[0]: len(report_a.get(key, [])),
            args.compare[1]: len(report_b.get(key, [])),
        }

    summary = {
        "a": args.compare[0],
        "b": args.compare[1],
        "tolerance": args.tolerance,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "signals": signals,
        "screenshots": results,
        "max_diff_ratio": max((item["diff_ratio"] for item in results), default=0.0),
        "over_threshold": [
            item for item in results if item["diff_ratio"] > args.threshold
        ],
    }
    out_path = root / f"diff_{args.compare[0]}_vs_{args.compare[1]}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== parity: {args.compare[0]} vs {args.compare[1]} ===")
    print(f"screenshots compared : {len(results)}")
    print(f"only in {args.compare[0]}   : {only_a or 'none'}")
    print(f"only in {args.compare[1]}   : {only_b or 'none'}")
    for key, value in signals.items():
        print(f"{key:<16}: {value}")
    print(f"max pixel diff ratio : {summary['max_diff_ratio']:.4f} (threshold {args.threshold})")
    if summary["over_threshold"]:
        print("screenshots over threshold:")
        for item in summary["over_threshold"][:20]:
            print(f"  {item['file']}: {item['diff_ratio']:.4f} ({item['kind']})")
    else:
        print("no screenshot exceeded the threshold")
    print(f"written: {out_path}")
    return 1 if (summary["over_threshold"] or only_a or only_b) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8501", help="running app URL")
    parser.add_argument("--label", default="local", help="output folder name under reports/parity/")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="parity output root")
    parser.add_argument(
        "--viewports",
        nargs="+",
        default=list(DEFAULT_VIEWPORTS),
        help="viewport list, e.g. 1440x900 768x1024 390x844",
    )
    parser.add_argument("--languages", default="", help="comma separated subset of en,te,ta,hi,kn")
    parser.add_argument("--all-tabs", dest="all_tabs", type=int, nargs="*", default=None,
                        help="override tab indexes (default: every tab found)")
    parser.add_argument("--headed", action="store_true", help="run the browser headed")
    parser.add_argument("--show-intro", action="store_true", help="keep the intro curtain visible")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two saved runs")
    parser.add_argument("--tolerance", type=int, default=8, help="per-channel pixel tolerance")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="max allowed differing-pixel ratio per screenshot")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Tab labels and language names include Telugu/Tamil/Hindi/Kannada text;
    # Windows consoles default to cp1252 and would raise UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover
            pass
    args = build_parser().parse_args(argv)
    if args.compare:
        return run_compare(args)
    return run_capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
