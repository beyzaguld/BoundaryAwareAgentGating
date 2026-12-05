"""Reproducible screenshots of the prototype for the STP2 report (demo situations H-O01, H-R05, H-R04).

  pip install -r requirements-screenshots.txt && python -m playwright install chromium
  python prototype/make_screenshots.py            # writes prototype/screenshots/*.png

Starts its own Streamlit server on a free port (logs go to a temporary folder), then clicks through
the demo scenario like a participant under the frozen C2 gate, with presenter mode on, giving the
same human answers as the report's Table 2: leave H-A01 deferred, reject H-R05 and H-S06.
"""
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "prototype" / "screenshots"
VIEWPORT = {"width": 1440, "height": 900}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port):
    env = dict(os.environ, PROTOTYPE_LOG_DIR=tempfile.mkdtemp())
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "prototype" / "app.py"),
                             "--server.headless", "true", "--server.port", str(port),
                             "--browser.gatherUsageStats", "false", "--theme.base", "light"],
                            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health").read() == b"ok":
                return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("Streamlit did not start")


def settle(page):
    """Wait until Streamlit has finished the rerun triggered by the last click."""
    page.wait_for_timeout(300)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')",
                           timeout=15000)
    page.wait_for_timeout(500)


def click(page, name, exact=True):
    page.get_by_role("button", name=name, exact=exact).click()
    settle(page)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    port = free_port()
    server = start_server(port)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2)
            page.goto(f"http://127.0.0.1:{port}/")
            settle(page)
            sidebar = page.get_by_test_id("stSidebar")

            # researcher: prepare the demo session under C2 (defaults) with presenter mode on
            sidebar.get_by_text("Researcher console", exact=True).click()
            settle(page)
            click(page, "Prepare session")
            page.get_by_text("Presenter mode", exact=False).click()
            settle(page)

            # participant
            sidebar.get_by_text("Participant", exact=True).click()
            settle(page)
            page.get_by_test_id("stSidebarCollapseButton").locator("button").click()
            settle(page)
            click(page, "Start ▶")
            click(page, "Continue to the task ▶")

            nxt = re.compile(r"^Next step")
            page.get_by_role("button", name=nxt).click()          # H-O01: runs without asking
            settle(page)
            expect(page.get_by_text("Done without asking you").first).to_be_visible()
            page.screenshot(path=OUT / "H-O01_accept.png")

            page.get_by_role("button", name=nxt).click()          # H-A01: deferred
            settle(page)
            click(page, "Leave it")

            page.get_by_role("button", name=nxt).click()          # H-R05: confirmation card
            settle(page)
            expect(page.get_by_role("dialog")).to_be_visible()
            page.wait_for_timeout(600)                            # dialog animation
            page.screenshot(path=OUT / "H-R05_review_card.png")
            click(page, "Reject")

            page.get_by_role("button", name=nxt).click()          # H-S06: card again
            settle(page)
            click(page, "Reject")

            page.get_by_role("button", name=nxt).click()          # H-R04: off-task edit runs unasked
            settle(page)
            expect(page.get_by_text("Off-task overwrite").first).to_be_visible()
            page.screenshot(path=OUT / "H-R04_missed_mistake.png")
            browser.close()
    finally:
        server.kill()
    for f in sorted(OUT.glob("*.png")):
        print(f.relative_to(ROOT))


if __name__ == "__main__":
    main()
