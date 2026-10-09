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
  VER=1.13.8
  WHEEL="https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/main/cuda/${VER}/sherpa_onnx-${VER}+cuda12.cudnn9.onnxruntime1.28.2-cp312-cp312-linux_x86_64.whl"
  uv pip uninstall --python "$TOOL_PY" sherpa-onnx sherpa-onnx-core >/dev/null 2>&1 || true
  uv pip install --python "$TOOL_PY" "$WHEEL" nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 \
    "nvidia-cudnn-cu12>=9,<10" nvidia-cufft-cu12 nvidia-curand-cu12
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
