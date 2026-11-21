"""Regenerate the dashboard screenshots used in docs/dashboard_guide.md.

Needs a running dashboard and Playwright (a docs-only tool, not in requirements.txt):

    pip install playwright pillow && python -m playwright install chromium
    streamlit run dashboard/app.py --server.port 8599            # in another terminal
    python docs/screenshots.py --url http://localhost:8599

Set CHROMIUM_PATH to use an already installed Chromium instead of Playwright's own.
Each page is captured at full height, scaled to 1100 px wide and saved with a 256-colour
palette, so the images stay small enough to keep in the repository.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
import menu  # noqa: E402

WIDTH, SCALED = 1440, 1100


def settle(page) -> None:
    """Wait until Streamlit has stopped running and the page has stopped growing."""
    page.wait_for_selector("[data-testid='stApp']", timeout=60_000)
    last = -1
    for _ in range(90):
        time.sleep(1.0)
        busy = page.locator("[data-testid='stStatusWidget']").count()
        height = page.evaluate("document.querySelector('[data-testid=stMain]')?.scrollHeight || 0")
        if not busy and height == last:
            break
        last = height
    time.sleep(1.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--out", default=str(ROOT / "docs" / "img"))
    ap.add_argument("pages", nargs="*", help="page files (default: all)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = a.pages or [p.file for pages in menu.GROUPS.values() for p in pages]
    with sync_playwright() as pw:
        exe = os.environ.get("CHROMIUM_PATH")
        browser = pw.chromium.launch(executable_path=exe) if exe else pw.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": 900})
        for f in files:
            page.set_viewport_size({"width": WIDTH, "height": 900})
            page.goto(f"{a.url}/{'' if f == 'executive' else f}")
            settle(page)
            h = page.evaluate(
                "(() => { const b = document.querySelector('[data-testid=stMainBlockContainer]');"
                " const m = document.querySelector('[data-testid=stMain]');"
                " return Math.max(b.getBoundingClientRect().top + b.scrollHeight, m ? m.scrollHeight : 0); })()"
            )
            page.set_viewport_size({"width": WIDTH, "height": min(int(h) + 30, 9000)})
            time.sleep(2.0)
            raw = out / f"{f}.raw.png"
            page.screenshot(path=str(raw))
            im = Image.open(raw).convert("RGB")
            im = im.resize((SCALED, round(im.height * SCALED / WIDTH)), Image.LANCZOS)
            im.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(out / f"{f}.png", optimize=True)
            raw.unlink()
            print(f"{f}: {(out / f'{f}.png').stat().st_size / 1024:.0f} KB")
        browser.close()


if __name__ == "__main__":
    main()
