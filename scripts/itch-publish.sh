#!/usr/bin/env bash
# Pushes the built downloads to itch.io with butler, itch.io's own upload tool (DL-97).
#
#   ITCH_TARGET=<your-itch-name>/callsubs bash scripts/itch-publish.sh [--version 0.1.0] [--dry-run] [dist]
#
# One channel per system, so itch.io marks each download with its platform and the itch app can install
# and update it: windows (installer), windows-portable (zip), mac (dmg), linux (installer .sh).
# Log in once with `butler login`, or set BUTLER_API_KEY (CI). butler itself is downloaded from itch.io
# into ~/.cache/callsubs-butler when it is not installed. --dry-run only prints what would be pushed.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
DRY=0
DIST=dist
while [ $# -gt 0 ]; do
  case "$1" in
    --version) VERSION="${2:?}"; shift ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) DIST="$1" ;;
  esac
  shift
done
TARGET="${ITCH_TARGET:?set ITCH_TARGET=<your itch.io user name>/<project>, e.g. me/callsubs}"

butler_bin() {
  if command -v butler >/dev/null; then command -v butler; return; fi
  local dir="$HOME/.cache/callsubs-butler"
  if [ ! -x "$dir/butler" ]; then
    local os=linux-amd64
    case "$(uname -s)" in Darwin) os=darwin-amd64 ;; esac
    mkdir -p "$dir"
    curl -fsSL -o "$dir/butler.zip" "https://broth.itch.zone/butler/${os}/LATEST/archive/default"
    (cd "$dir" && unzip -oq butler.zip && chmod +x butler && rm -f butler.zip)
  fi
  echo "$dir/butler"
}

pushes=()
add() {  # add <file glob> <channel>
  local f
  for f in $1; do [ -f "$f" ] && pushes+=("$f|$2"); done
  return 0
}
add "$DIST/CallSubs-${VERSION}-windows-setup.exe" windows
add "$DIST/CallSubs-${VERSION}-windows-portable.zip" windows-portable
add "$DIST/CallSubs-${VERSION}-macos-arm64.dmg" mac
add "$DIST/callsubs-${VERSION}-linux-installer.sh" linux
[ ${#pushes[@]} -gt 0 ] || { echo "nothing to push for version $VERSION in $DIST" >&2; exit 1; }

for p in "${pushes[@]}"; do
  file="${p%%|*}"; channel="${p##*|}"
  echo "→ $TARGET:$channel  $file"
  if [ $DRY = 0 ]; then
    "$(butler_bin)" push "$file" "$TARGET:$channel" --userversion "$VERSION"
  fi
done
