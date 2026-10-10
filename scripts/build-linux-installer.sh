#!/usr/bin/env bash
# Builds dist/callsubs-<version>-linux-installer.sh: one self-extracting file with the wheel, the menu
# entry, the icon and the dependency helpers (DL-82). Its payload is sha256-checked when it runs.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
OUT="dist/callsubs-${VERSION}-linux-installer.sh"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
rm -f dist/callsubs-"${VERSION}"-py3-none-any.whl
uv build --wheel --out-dir dist >/dev/null
cp dist/callsubs-"${VERSION}"-py3-none-any.whl packaging/callsubs.svg packaging/callsubs.desktop \
   scripts/install-system-deps.sh scripts/_cuda_wheel.sh "$STAGE"/
tar -czf "$STAGE.tar.gz" -C "$STAGE" .
SHA="$(sha256sum "$STAGE.tar.gz" | cut -d' ' -f1)"
sed -e "s/@VERSION@/${VERSION}/g" -e "s/@PAYLOAD_SHA256@/${SHA}/" packaging/linux/installer-head.sh > "$OUT"
cat "$STAGE.tar.gz" >> "$OUT"
rm -f "$STAGE.tar.gz"
chmod +x "$OUT"
echo "$OUT ($(du -h "$OUT" | cut -f1)), payload sha256 $SHA"
