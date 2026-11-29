"""Regenerate the dashboard screenshots used in docs/dashboard_guide.md.

Needs a running dashboard and Playwright (a docs-only tool, not in requirements.txt):

    pip install playwright pillow && python -m playwright install chromium
    streamlit run dashboard/app.py --server.port 8599            # in another terminal
    python docs/screenshots.py --url http://localhost:8599

Set CHROMIUM_PATH to use an already installed Chromium instead of Playwright's own.
Each page is captured at full height and scaled to 1100 px wide. Images keep full colour: a 256-colour
palette shifted the design colours (e.g. forecast blue turned grey-blue on pages with many other hues).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
import menu  # noqa: E402

WIDTH, SCALED = 1440, 1100
BANNER_SCALE = 2  # device pixels per CSS pixel for the README banner: sharp when GitHub scales it down


def settle(page) -> None:
    """Wait until Streamlit has stopped running and the page has stopped growing."""
    page.wait_for_selector("[data-testid='stApp']", timeout=60_000)
    # A stable height can be an intermediate result while an evidence function is still running.
    # Wait for the last rendered element, rather than treating that pause as completion.
    page.wait_for_selector(".st-key-next", timeout=180_000)
    last = -1
    for _ in range(90):
        time.sleep(1.0)
        busy = page.locator("[data-testid='stStatusWidget']").count()
        height = page.evaluate("document.querySelector('[data-testid=stMain]')?.scrollHeight || 0")
        if not busy and height == last:
            break
        last = height
    time.sleep(1.5)


def capture_banner(browser, url: str, out: Path) -> None:
    """README banner: the executive overview's title and summary above its history-and-forecast chart,
    captured at BANNER_SCALE and cropped to the chart's width (no filters or KPI cards)."""
    page = browser.new_page(viewport={"width": WIDTH, "height": 1400}, device_scale_factor=BANNER_SCALE)
    page.goto(url)
    settle(page)
    page.mouse.move(0, 0)  # keep the pointer off the chart, so no hover label or toolbar shows
    time.sleep(1.0)
    # the 3Y / 5Y / All buttons are controls, not content
    page.evaluate("document.querySelectorAll('.rangeselector').forEach(e => e.style.display = 'none')")
    title = page.locator(".hdr .title").first.bounding_box()
    sub = page.locator(".hdr .sub").first.bounding_box()
    chart = page.locator(".js-plotly-plot").first.bounding_box()
    legend = page.locator(".js-plotly-plot .legend").first.bounding_box()
    pad = 16
    x, w = chart["x"] - pad, chart["width"] + 2 * pad
    boxes = [  # (top, bottom): title and summary; then the chart from its legend down
        (title["y"] - pad, sub["y"] + sub["height"] + pad),
        (legend["y"] - 6, chart["y"] + chart["height"] + 4),
    ]
    parts = []
    for top, bottom in boxes:
        clip = {"x": x, "y": top, "width": w, "height": bottom - top}
        parts.append(Image.open(io.BytesIO(page.screenshot(clip=clip))).convert("RGB"))
    page.close()
    banner = Image.new("RGB", (parts[0].width, sum(im.height for im in parts)), parts[0].getpixel((0, 0)))
    y = 0
    for im in parts:
        banner.paste(im, (0, y))
        y += im.height
    banner.save(out / "banner.png", optimize=True)
    print(f"banner: {banner.width}x{banner.height}, {(out / 'banner.png').stat().st_size / 1024:.0f} KB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--out", default=str(ROOT / "docs" / "img"))
    ap.add_argument("--width", type=int, default=WIDTH, help="viewport width, e.g. 960 for the narrow-layout pass")
    ap.add_argument(
        "--audit", action="store_true", help="record and check SVG text clipping, title collisions and KPI overflow"
    )
    ap.add_argument("pages", nargs="*", help="page files (default: all)")
    a = ap.parse_args()
    if a.width < 320:
        ap.error("--width must be at least 320 pixels")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = a.pages or [p.file for pages in menu.GROUPS.values() for p in pages]
    audit = {}
    with sync_playwright() as pw:
        exe = os.environ.get("CHROMIUM_PATH")
        browser = pw.chromium.launch(executable_path=exe) if exe else pw.chromium.launch()
        page = browser.new_page(viewport={"width": a.width, "height": 900})
        order = list(menu.BY_FILE)
        for i, f in enumerate(files):
            page.set_viewport_size({"width": a.width, "height": 900})
            if i == 0:
                page.goto(f"{a.url}/{'' if f == 'executive' else f}")
            else:
                # Use the app's navigation, like a planner. Hard reloads leave disconnected Streamlit
                # sessions alive until their timeout and inflate memory during an all-page capture.
                group = next(g for g, pages in menu.GROUPS.items() if any(p.file == f for p in pages))
                page.get_by_role("button", name=group, exact=True).click()
                page.get_by_role("menuitem", name=re.compile(re.escape(menu.BY_FILE[f].title) + "$")).click()
            nxt = menu.BY_FILE[order[(order.index(f) + 1) % len(order)]].title
            page.wait_for_function(
                "([title, next]) => document.querySelector('.hdr .title')?.textContent === title && "
                "document.querySelector('.st-key-next')?.textContent.includes(next)",
                arg=[menu.BY_FILE[f].title, nxt],
                timeout=180_000,
            )
            settle(page)
            h = page.evaluate(
                "(() => { const b = document.querySelector('[data-testid=stMainBlockContainer]');"
                " const m = document.querySelector('[data-testid=stMain]');"
                " return Math.max(b.getBoundingClientRect().top + b.scrollHeight, m ? m.scrollHeight : 0); })()"
            )
            if h > 30000:
                raise RuntimeError(f"{f} is taller than the capture limit ({h}px); capture in sections")
            page.set_viewport_size({"width": a.width, "height": int(h) + 30})
            time.sleep(2.0)
            raw = out / f"{f}.raw.png"
            # Discard the first capture: on a cold page, fonts or charts can still finish painting.
            page.screenshot(path=str(raw))
            time.sleep(1.0)
            page.screenshot(path=str(raw))
            im = Image.open(raw).convert("RGB")
            scaled = min(SCALED, a.width)
            im = im.resize((scaled, round(im.height * scaled / a.width)), Image.LANCZOS)
            im.save(out / f"{f}.png", optimize=True)
            raw.unlink()
            print(f"{f}: {(out / f'{f}.png').stat().st_size / 1024:.0f} KB")
            if a.audit:
                audit[f] = layout_audit(page)
        if "executive" in files:
            capture_banner(browser, a.url, out)
        browser.close()
    if a.audit:
        (out / "layout-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        failed = {f: issues for f, issues in audit.items() if any(issues.values())}
        if failed:
            raise RuntimeError(f"Layout audit found issues; inspect {out / 'layout-audit.json'}: {failed}")


def layout_audit(page) -> dict:
    """Geometry catches clipped SVG text that a full-page image can make easy to miss. This supplements
    visual review: it cannot detect a callout covering data, or judge wording and colours."""
    return page.evaluate("""() => {
      const rect = e => { const r = e.getBoundingClientRect();
        return {l:r.left,t:r.top,r:r.right,b:r.bottom,w:r.width,h:r.height}; };
      const overlap = (a,b) => Math.min(a.r,b.r)-Math.max(a.l,b.l)>3 && Math.min(a.b,b.b)-Math.max(a.t,b.t)>3;
      const clipped=[], collisions=[];
      document.querySelectorAll('.js-plotly-plot').forEach((plot,chart) => {
        const box=rect(plot);
        const textSelector='.gtitle,.annotation-text,.xtick text,.ytick text,.legendtext,.bartext,.textpoint text';
        plot.querySelectorAll(textSelector).forEach(e => {
          const r=rect(e);
          if(r.w && r.h && (r.l<box.l-4 || r.r>box.r+4 || r.t<box.t-4 || r.b>box.b+4))
            clipped.push({chart,text:e.textContent});
        });
        const labels=[...plot.querySelectorAll('.gtitle,.annotation-text')]
          .map(e=>({text:e.textContent,...rect(e)})).filter(r=>r.w && r.h);
        labels.forEach((a,i)=>labels.slice(i+1).forEach(b=>{
          if(overlap(a,b)) collisions.push({chart,a:a.text,b:b.text});
        }));
      });
      return {clipped, collisions,
        kpiOverflow:[...document.querySelectorAll('.kpi .v')]
          .filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.textContent),
        exceptions:document.querySelectorAll('[data-testid=stException]').length};
    }""")


if __name__ == "__main__":
    main()
