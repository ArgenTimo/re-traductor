"""Render the app icon (packaging/callsubs.svg) for the installers and the itch.io page (DL-97).

    uv run --no-sync python scripts/make_icons.py

Writes packaging/icons/: callsubs.ico (Windows, 16…256 px), callsubs.icns (macOS, 16…1024 px),
callsubs-512.png, and itch-cover.png (630×500, the itch.io cover). ICO and ICNS are written by hand:
both are small containers of PNG images, so no image tool is needed on the build machines.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "packaging" / "callsubs.svg"
OUT = ROOT / "packaging" / "icons"


def render(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(SVG)).render(p, QRectF(0, 0, size, size))
    p.end()
    return img


def png(img: QImage) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(data.data())


def write_ico(path: Path, sizes: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)) -> None:
    images = [png(render(s)) for s in sizes]
    head = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = b""
    for s, data in zip(sizes, images, strict=True):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(head + entries + b"".join(images))


def write_icns(path: Path) -> None:
    kinds = (("icp4", 16), ("icp5", 32), ("icp6", 64), ("ic07", 128), ("ic08", 256), ("ic09", 512), ("ic10", 1024))
    body = b""
    for kind, s in kinds:
        data = png(render(s))
        body += kind.encode() + struct.pack(">I", len(data) + 8) + data
    path.write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)


def write_cover(path: Path) -> None:
    w, h = 630, 500
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    g = QLinearGradient(0, 0, 0, h)
    g.setColorAt(0, QColor("#2a3348"))
    g.setColorAt(1, QColor("#141821"))
    p.fillRect(0, 0, w, h, g)
    QSvgRenderer(str(SVG)).render(p, QRectF(w / 2 - 110, 40, 220, 220))
    p.setPen(QColor("#ffffff"))
    f = QFont("Sans Serif", 44)
    f.setBold(True)
    p.setFont(f)
    p.drawText(QRectF(0, 280, w, 70), Qt.AlignmentFlag.AlignCenter, "CallSubs")
    f = QFont("Sans Serif", 17)
    p.setFont(f)
    p.setPen(QColor("#c9d1e3"))
    p.drawText(QRectF(30, 355, w - 60, 90), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
               "Live translated subtitles and dubbing for calls and videos — private, on your own computer")
    p.end()
    img.save(str(path), "PNG")


def main() -> int:
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    OUT.mkdir(parents=True, exist_ok=True)
    write_ico(OUT / "callsubs.ico")
    write_icns(OUT / "callsubs.icns")
    render(512).save(str(OUT / "callsubs-512.png"), "PNG")
    write_cover(OUT / "itch-cover.png")
    del app
    print(f"icons written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
