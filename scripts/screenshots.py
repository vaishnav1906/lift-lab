"""Capture README / showcase screenshots of the running app (light + dark).

    streamlit run app.py --server.port 8766 --server.headless true   # terminal 1
    python scripts/screenshots.py                                     # terminal 2

Uses Playwright with the locally installed Chrome (no browser download).
"""
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8766"
OUT = Path(__file__).resolve().parents[1] / "docs" / "screens"
TABS = {"verdict": "Verdict", "revenue": "Revenue", "plan": "Plan a test", "peeking": "Peeking lab", "data": "Data"}


def settle(page, ms=2200):
    page.wait_for_timeout(ms)
    for _ in range(40):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(250)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for scheme in ("light", "dark"):
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, color_scheme=scheme)
            page = ctx.new_page()
            page.goto(URL)
            page.locator(".hero").first.wait_for(timeout=60000)
            settle(page, 3500)
            for slug, label in TABS.items():
                page.get_by_role("tab", name=re.compile(label)).click()
                settle(page)
                page.evaluate("window.scrollTo(0, 0); document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0)")
                page.wait_for_timeout(400)
                page.screenshot(path=OUT / f"{slug}-{scheme}.jpg", type="jpeg", quality=85)
                print("saved", f"{slug}-{scheme}.jpg")
                if scheme == "dark":   # close-up crops for the showcase page
                    if slug in ("verdict", "revenue", "plan", "peeking"):
                        # first visible bordered section (Streamlit's st.container(border=True)) or the verdict panel
                        sel = ".verdict" if slug == "verdict" else None
                        page.evaluate("""sel => {
                            const el = sel ? document.querySelector(sel) : [...document.querySelectorAll('[data-testid=stVerticalBlock]')]
                              .find(e => e.offsetParent && getComputedStyle(e).borderTopWidth !== '0px' && e.offsetHeight > 200);
                            el.scrollIntoView({block: 'start'}); window.scrollBy(0, -16);
                            document.querySelector('[data-testid=stMain]')?.scrollBy(0, -16);
                        }""", sel)
                        page.wait_for_timeout(600)
                        box = page.evaluate("""sel => {
                            const el = sel ? document.querySelector(sel) : [...document.querySelectorAll('[data-testid=stVerticalBlock]')]
                              .find(e => e.offsetParent && getComputedStyle(e).borderTopWidth !== '0px' && e.offsetHeight > 200);
                            const r = el.getBoundingClientRect();
                            let h = r.height;
                            if (sel) { const c = document.querySelector('.vcards').getBoundingClientRect(); h = c.bottom - r.top; }
                            return {x: r.x, y: r.y, width: r.width, height: Math.min(h, innerHeight - r.y)};
                        }""", sel)
                        page.screenshot(path=OUT / f"crop-{slug}.jpg", type="jpeg", quality=88, clip=box)
                        print("saved", f"crop-{slug}.jpg")
                    page.evaluate("document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0); window.scrollTo(0, 0)")
            ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
