#!/usr/bin/env bash
# CallSubs @VERSION@ — installer for Linux (one self-extracting file, DL-82, docs/PACKAGING.md).
# Installs for the current user (no root): the app with uv in ~/.local, the menu entry and the icon.
# System packages and the CUDA build are only installed when asked, and sudo is only used after a
# question. Models (≈1.8 GB) are downloaded with sha256 checks on first start or with --models.
#
#   bash callsubs-@VERSION@-linux-installer.sh [options]
#     --deps        also install the system packages (PipeWire tools, …) — asks before sudo
#     --cuda        NVIDIA GPU speech recognition (the pinned, sha256-checked CUDA build of sherpa-onnx)
#     --models      download the default models now
#     --yes         answer "yes" to the questions above (still nothing without --deps / --cuda)
#     --extract DIR only unpack the payload into DIR
#     --uninstall   remove the app, the menu entry and the icon (your settings and models stay)
set -euo pipefail
VERSION="@VERSION@"
PAYLOAD_SHA256="@PAYLOAD_SHA256@"
DEPS=0; CUDA=0; MODELS=0; YES=0; EXTRACT=""; UNINSTALL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --deps) DEPS=1 ;; --cuda) CUDA=1 ;; --models) MODELS=1 ;; --yes) YES=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --extract) EXTRACT="${2:?--extract needs a directory}"; shift ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

ask() {  # ask "question" → 0 = yes
  [ $YES = 1 ] && return 0
  [ -t 0 ] || return 1
  read -r -p "$1 [y/N] " a
  case "$a" in y|Y|yes|YES|Yes) return 0 ;; *) return 1 ;; esac
}

DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS="$DATA/applications"
ICONS="$DATA/icons/hicolor/scalable/apps"

if [ $UNINSTALL = 1 ]; then
  command -v uv >/dev/null && uv tool uninstall callsubs || true
  rm -f "$APPS/callsubs.desktop" "$ICONS/callsubs.svg"
  echo "CallSubs removed. Kept: settings ~/.config/callsubs, models and sessions $DATA/callsubs"
  echo "(delete those folders by hand if you want them gone too)."
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
LINE=$(awk '/^__CALLSUBS_PAYLOAD__$/ { print NR + 1; exit }' "$0")
tail -n +"$LINE" "$0" > "$TMP/payload.tar.gz"
echo "$PAYLOAD_SHA256  $TMP/payload.tar.gz" | sha256sum -c --quiet - \
  || { echo "the installer is damaged (sha256 mismatch) — download it again" >&2; exit 1; }
mkdir "$TMP/p"
tar -xzf "$TMP/payload.tar.gz" -C "$TMP/p"
P="$TMP/p"
if [ -n "$EXTRACT" ]; then
  mkdir -p "$EXTRACT" && cp -r "$P"/. "$EXTRACT"/ && echo "unpacked into $EXTRACT"
  exit 0
fi

echo "== CallSubs $VERSION"
echo "-- system packages:"
bash "$P/install-system-deps.sh" | sed 's/^/   /'
if [ $DEPS = 1 ] && ask "Install these system packages now (sudo)?"; then
  bash "$P/install-system-deps.sh" --yes
fi

if ! command -v uv >/dev/null; then
  for d in "$HOME/.local/bin" "$HOME/.cargo/bin"; do [ -x "$d/uv" ] && export PATH="$d:$PATH"; done
fi
if ! command -v uv >/dev/null; then
  echo "-- uv (the Python package manager CallSubs installs with) is missing."
  echo "   Official installer: curl -LsSf https://astral.sh/uv/install.sh | sh"
  if ask "Download and run the official uv installer now?"; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "Install uv, then run this installer again." >&2; exit 1
  fi
fi

echo "-- installing the app (uv tool, Python 3.12)…"
uv tool install --force --python 3.12 "$P"/callsubs-*.whl
TOOL_PY="$(uv tool dir)/callsubs/bin/python"
BIN="$(uv tool dir --bin 2>/dev/null || echo "$HOME/.local/bin")/callsubs"

if [ $CUDA = 1 ]; then
  echo "-- CUDA speech recognition…"
  # shellcheck source=/dev/null
  . "$P/_cuda_wheel.sh"
  install_sherpa_cuda "$TOOL_PY"
fi

mkdir -p "$APPS" "$ICONS"
install -m 644 "$P/callsubs.svg" "$ICONS/callsubs.svg"
sed "s|^Exec=callsubs |Exec=$BIN |" "$P/callsubs.desktop" > "$APPS/callsubs.desktop"
chmod 644 "$APPS/callsubs.desktop"
update-desktop-database "$APPS" >/dev/null 2>&1 || true
gtk-update-icon-cache -q -t "$DATA/icons/hicolor" >/dev/null 2>&1 || true

if [ $MODELS = 1 ]; then
  "$BIN" models download
else
  echo "-- models: downloaded on the first start, or now with: $BIN models download"
fi
echo "-- checking the system:"
"$BIN" doctor || true
echo
echo "Installed: $BIN and the menu entry “CallSubs”. Start it from the menu or with: callsubs gui"
exit 0
__CALLSUBS_PAYLOAD__
