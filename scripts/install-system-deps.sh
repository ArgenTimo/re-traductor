#!/usr/bin/env bash
# Prints (default) or installs (--yes) the system packages CallSubs needs.
# Python deps come from `uv sync`; models from `callsubs models download`.
set -euo pipefail

YES=0
LAYERSHELL=0
for a in "$@"; do
  case "$a" in
    --yes) YES=1 ;;
    --layershell) LAYERSHELL=1 ;;   # KDE / wlroots Wayland overlay backend
    -h|--help) echo "usage: $0 [--yes] [--layershell]"; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

. /etc/os-release
FAMILY="${ID} ${ID_LIKE:-}"
case "$FAMILY" in
  *fedora*|*rhel*)
    PM="sudo dnf install -y"
    PKGS="pipewire-utils pipewire-pulseaudio pulseaudio-utils xcb-util-cursor vulkan-tools mesa-vulkan-drivers"
    [ $LAYERSHELL = 1 ] && PKGS="$PKGS gtk4-layer-shell gobject-introspection-devel cairo-gobject-devel"
    LLAMA="llama-cpp" ;;
  *arch*|*manjaro*)
    PM="sudo pacman -S --needed --noconfirm"
    PKGS="pipewire pipewire-pulse libpulse xcb-util-cursor vulkan-tools"
    [ $LAYERSHELL = 1 ] && PKGS="$PKGS gtk4-layer-shell python-gobject"
    LLAMA="" ;;
  *debian*|*ubuntu*)
    PM="sudo apt-get install -y"
    PKGS="pipewire-bin pipewire-pulse pulseaudio-utils libxcb-cursor0 vulkan-tools mesa-vulkan-drivers"
    if [ $LAYERSHELL = 1 ]; then
      PKGS="$PKGS gir1.2-gtk-4.0 libgirepository-2.0-dev libcairo2-dev"
      if apt-cache show libgtk4-layer-shell0 >/dev/null 2>&1; then
        PKGS="$PKGS libgtk4-layer-shell0 gir1.2-gtk4layershell-1.0"
      else  # Ubuntu 24.04 ships only the GTK3 variant
        echo "# gtk4-layer-shell is not packaged here (Ubuntu < 24.10); build it:"
        echo "#   sudo apt-get install -y meson ninja-build libgtk-4-dev libwayland-dev gobject-introspection libgirepository1.0-dev valac"
        echo "#   git clone https://github.com/wmww/gtk4-layer-shell && cd gtk4-layer-shell && meson setup build -Dintrospection=true && ninja -C build && sudo ninja -C build install"
      fi
    fi
    LLAMA="llama.cpp" ;;
  *) echo "unsupported distribution: $PRETTY_NAME" >&2; exit 1 ;;
esac

# llama.cpp from the distribution only if it is packaged there; else the release binary
if [ -n "$LLAMA" ]; then
  if { command -v apt-cache >/dev/null && apt-cache show "$LLAMA" >/dev/null 2>&1; } || \
     { command -v dnf >/dev/null && dnf info -q "$LLAMA" >/dev/null 2>&1; }; then
    PKGS="$PKGS $LLAMA"
  else
    LLAMA=""
  fi
fi

echo "$PM $PKGS"
[ -z "$LLAMA" ] && echo "callsubs models download llama-server   # llama.cpp release binary (not packaged here)"
[ $LAYERSHELL = 1 ] && echo "uv sync --extra layershell"
if [ $YES = 1 ]; then
  # shellcheck disable=SC2086
  $PM $PKGS
fi
