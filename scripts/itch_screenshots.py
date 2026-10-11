"""Screenshots of the control panel for the itch.io page (DL-97), rendered off screen.

    uv run --no-sync python scripts/itch_screenshots.py [--lang en]

Writes packaging/itch/screenshots/*.png (1280×860): Home, Appearance with the live preview, Dubbing,
Visibility. Nothing on the real screen is touched and no core is started.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "packaging" / "itch" / "screenshots"
PAGES = (("home", "01-home"), ("look", "02-appearance"), ("dub", "03-dubbing"), ("visibility", "04-visibility"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    from PySide6.QtWidgets import QApplication

    from callsubs.config import Config
    from callsubs.gui import panel as panel_mod

    app = QApplication.instance() or QApplication(sys.argv[:1])
    cfg = Config(ui={"language": a.lang}, session={"mine": "en", "their": "es"})
    panel_mod.Panel._sources = lambda self: [("default", "Speakers")]  # type: ignore[method-assign]
    panel_mod.Panel._mics = lambda self: [("default", "Microphone")]  # type: ignore[method-assign]
    w = panel_mod.Panel(cfg, None)
    w.poll_timer.stop()
    w.poll()  # the status card says what switching on will do
    w.resize(1280, 860)
    w.show()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, file in PAGES:
        w.go(w._page_index(name))
        for _ in range(5):
            app.processEvents()
        w.grab().save(str(OUT / f"{file}.png"), "PNG")
    w._quitting = True
    w.close()
    print(f"screenshots in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
