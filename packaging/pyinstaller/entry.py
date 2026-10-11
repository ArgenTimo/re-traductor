"""Entry point of the packaged app (PyInstaller, Windows and macOS; DL-93).

- no arguments (double-click, Start menu, Dock): the control panel;
- ``--module <name> [args …]``: run one of CallSubs' own modules as ``python -m`` would — the core, the
  overlay, the tray and the workers are started this way by ``callsubs.proc.module_argv``;
- anything else: the ``callsubs`` command line (``CallSubs doctor``, ``CallSubs models list`` …).
"""

from __future__ import annotations

import multiprocessing
import os
import runpy
import sys

if sys.platform == "win32":  # set before anything starts a program (see callsubs.proc)
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")


def main() -> None:
    multiprocessing.freeze_support()
    args = sys.argv[1:]
    if args[:1] == ["--module"] and len(args) >= 2:
        module = args[1]
        sys.argv = [module, *args[2:]]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return
    if not args:
        sys.argv = [sys.argv[0], "gui"]
    from callsubs.cli import main as cli

    cli()


if __name__ == "__main__":
    main()
