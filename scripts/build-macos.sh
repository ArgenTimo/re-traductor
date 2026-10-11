#!/usr/bin/env bash
# Builds dist/CallSubs-<version>-macos-arm64.dmg on a Mac with Apple Silicon (DL-97): CallSubs.app, a link to
# Applications and "Read me first.txt" (BlackHole, the first start). The app is signed ad hoc only (Apple
# Silicon runs no unsigned code); without an Apple Developer ID macOS asks once to allow it (see the read-me).
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
ARCH="$(uname -m)"
[ "$ARCH" = "arm64" ] || { echo "build on Apple Silicon: onnxruntime has no current Intel macOS build" >&2; exit 1; }

uv sync --extra dev
uv pip install "pyinstaller>=6.10"
uv run --no-sync python scripts/make_icons.py
uv run --no-sync pyinstaller --noconfirm --clean --distpath dist --workpath build/pyinstaller \
  packaging/pyinstaller/callsubs.spec

APP=dist/CallSubs.app
"$APP/Contents/MacOS/CallSubs" --help >/dev/null
"$APP/Contents/MacOS/CallSubs" --module callsubs.audio.portio list || true
codesign --force --deep --sign - "$APP"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cp packaging/macos/locales/README.txt "$STAGE/Read me first.txt"
OUT="dist/CallSubs-${VERSION}-macos-arm64.dmg"
rm -f "$OUT"
hdiutil create -volname "CallSubs ${VERSION}" -srcfolder "$STAGE" -ov -format UDZO "$OUT"
echo "$OUT ($(du -h "$OUT" | cut -f1))"
