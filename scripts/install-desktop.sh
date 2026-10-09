#!/usr/bin/env bash
# Install CallSubs for the current user: `callsubs` in ~/.local/bin (uv tool, editable — the
# installed app follows this checkout), menu entry + icon (pinnable to the dock / taskbar).
#   --cuda   also put the CUDA build of sherpa-onnx into the tool environment (NVIDIA GPU ASR)
# Undo: uv tool uninstall callsubs; rm ~/.local/share/applications/callsubs.desktop
#       ~/.local/share/icons/hicolor/scalable/apps/callsubs.svg
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA=0
[ "${1:-}" = "--cuda" ] && CUDA=1

uv tool install --force --editable . --python 3.12
TOOL_PY="$(uv tool dir)/callsubs/bin/python"

if [ $CUDA = 1 ]; then
  . scripts/_cuda_wheel.sh
  install_sherpa_cuda "$TOOL_PY"
  "$TOOL_PY" -m callsubs.cli models download nemotron-3.5-320ms-fp32 || true
fi

ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$ICONS" "$APPS"
install -m 644 packaging/callsubs.svg "$ICONS/callsubs.svg"
BIN="$(command -v callsubs || echo "$HOME/.local/bin/callsubs")"
sed "s|^Exec=callsubs |Exec=$BIN |" packaging/callsubs.desktop > "$APPS/callsubs.desktop"
chmod 644 "$APPS/callsubs.desktop"
update-desktop-database "$APPS" >/dev/null 2>&1 || true
gtk-update-icon-cache -q -t "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" >/dev/null 2>&1 || true
echo "installed: $BIN, $APPS/callsubs.desktop"
echo "GNOME: open Activities, find CallSubs, right-click → Pin to Dash"
