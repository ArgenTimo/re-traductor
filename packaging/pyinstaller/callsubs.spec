# PyInstaller spec for CallSubs (DL-97): one folder with two programs.
#   CallSubs      — windowed: the control panel (double-click, Start menu, Dock); also runs the app's own
#                   processes (``--module …``, see entry.py)
#   callsubs-cli  — console: the command line (``callsubs-cli doctor``, ``models list`` …); Windows only,
#                   elsewhere the same CallSubs program prints to the terminal it was started from
# macOS: wrapped into CallSubs.app. Models are never bundled: they are downloaded on the first start.
#
#   uv run --no-sync pyinstaller --noconfirm --clean packaging/pyinstaller/callsubs.spec
# ruff: noqa

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent.parent  # noqa: F821 (SPECPATH is set by PyInstaller)
ICONS = ROOT / "packaging" / "icons"
VERSION = next(line.split('"')[1] for line in (ROOT / "pyproject.toml").read_text().splitlines()
               if line.startswith("version = "))
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"

hidden = collect_submodules("callsubs")  # started by name with --module, so the analysis cannot see them
hidden += ["sherpa_onnx", "onnxruntime", "soundfile", "huggingface_hub", "anthropic", "httpx", "structlog"]
if WIN:
    hidden += ["pyaudiowpatch", "pycaw", "pycaw.pycaw", "comtypes", "comtypes.stream"]
if MAC:
    hidden += ["sounddevice"]

datas = collect_data_files("callsubs")  # locales, language data, model and voice catalogues
datas += collect_data_files("sherpa_onnx")
datas += [(str(ROOT / "packaging" / "callsubs.svg"), "callsubs/assets")]
binaries = collect_dynamic_libs("sherpa_onnx") + collect_dynamic_libs("onnxruntime")
if MAC:
    datas += collect_data_files("_sounddevice_data")
if not sys.platform.startswith("linux"):
    excludes = ["Xlib", "dbus_fast", "gi", "cairo"]
else:
    excludes = []
excludes += ["torch", "nemo", "tkinter", "matplotlib", "IPython", "pytest"]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "pyinstaller" / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

icon = str(ICONS / ("callsubs.ico" if WIN else "callsubs.icns" if MAC else "callsubs-512.png"))
gui = EXE(  # noqa: F821
    pyz, a.scripts, [], exclude_binaries=True, name="CallSubs", console=not (WIN or MAC), icon=icon,
    disable_windowed_traceback=False, argv_emulation=False, upx=False,
)
programs = [gui]
if WIN:
    cli = EXE(  # noqa: F821
        pyz, a.scripts, [], exclude_binaries=True, name="callsubs-cli", console=True, icon=icon, upx=False,
    )
    programs.append(cli)

coll = COLLECT(*programs, a.binaries, a.datas, strip=False, upx=False, name="CallSubs")  # noqa: F821

if MAC:
    app = BUNDLE(  # noqa: F821
        coll,
        name="CallSubs.app",
        icon=icon,
        bundle_identifier="app.callsubs",
        version=VERSION,
        info_plist={
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "13.0",
            "NSMicrophoneUsageDescription": "CallSubs turns what you say into translated subtitles (and, if you "
                                            "want, a translated voice for the other side). Nothing leaves this "
                                            "computer unless you choose a cloud service.",
            "NSAppleEventsUsageDescription": "CallSubs does not control other apps.",
        },
    )
