"""Conversation panel process: ``python -m callsubs.chat [--socket PATH]`` (started by the core)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from callsubs import paths


def main() -> int:
    ap = argparse.ArgumentParser(prog="callsubs-chat")
    ap.add_argument("--socket", type=Path, default=None)
    ap.add_argument("--role", choices=("me", "their"), default="me")  # their: the other side's copy (DL-99)
    args = ap.parse_args()
    from callsubs.proc import exit_with_parent

    exit_with_parent()  # macOS has no parent-death signal
    if sys.platform.startswith("linux"):
        # as the overlay: native Wayland lets a window neither stay on top nor choose its position
        os.environ["QT_QPA_PLATFORM"] = os.environ.get("CALLSUBS_QT_PLATFORM", "xcb")
    elif os.environ.get("CALLSUBS_QT_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = os.environ["CALLSUBS_QT_PLATFORM"]
    from callsubs.chat.window import run

    return run(args.socket or paths.chat_socket(args.role), args.role)


if __name__ == "__main__":
    raise SystemExit(main())
