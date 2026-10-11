"""The installers (DL-82, DL-97): the Linux stub is valid bash and keeps its payload marker and sha256 check;
the release scripts, the PyInstaller spec and the Windows installer script are consistent."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEAD = ROOT / "packaging/linux/installer-head.sh"


def test_installer_stub() -> None:
    text = HEAD.read_text()
    assert text.rstrip().endswith("__CALLSUBS_PAYLOAD__")  # the payload follows this line
    assert "exit 0\n__CALLSUBS_PAYLOAD__" in text  # bash never runs into the binary payload
    assert "sha256sum -c" in text and "@PAYLOAD_SHA256@" in text
    code = [ln for ln in text.splitlines() if "sudo" in ln and not ln.lstrip().startswith("#")]
    assert code and all(ln.lstrip().startswith("if [ $DEPS = 1 ] && ask ") for ln in code)  # sudo only after asking
    if shutil.which("bash"):
        assert subprocess.run(["bash", "-n", str(HEAD)], capture_output=True).returncode == 0
    build = ROOT / "scripts/build-linux-installer.sh"
    assert subprocess.run(["bash", "-n", str(build)], capture_output=True).returncode == 0


@pytest.mark.skipif(not shutil.which("bash"), reason="bash")
def test_installer_help_without_payload(tmp_path: Path) -> None:
    script = tmp_path / "i.sh"
    script.write_text(HEAD.read_text().replace("@VERSION@", "9.9"))
    out = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--uninstall" in out.stdout and "9.9" in out.stdout
    bad = subprocess.run(["bash", str(script), "--nope"], capture_output=True, text=True)
    assert bad.returncode == 2


@pytest.mark.skipif(not shutil.which("bash"), reason="bash")
def test_release_scripts_are_valid_bash() -> None:
    for name in ("build-macos.sh", "itch-publish.sh", "build-linux-installer.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)], capture_output=True).returncode == 0


def test_pyinstaller_spec_and_entry_compile() -> None:
    compile((ROOT / "packaging/pyinstaller/callsubs.spec").read_text(), "callsubs.spec", "exec")
    compile((ROOT / "packaging/pyinstaller/entry.py").read_text(), "entry.py", "exec")


def test_windows_installer_refers_to_existing_files() -> None:
    iss = (ROOT / "packaging/windows/callsubs.iss").read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in iss  # per user, no administrator rights
    assert (ROOT / "packaging/windows/locales/messages.iss").is_file()
    assert (ROOT / "packaging/icons/callsubs.ico").is_file() and (ROOT / "packaging/icons/callsubs.icns").is_file()
    msgs = (ROOT / "packaging/windows/locales/messages.iss").read_text(encoding="utf-8-sig")
    langs = {ln.split(":")[1].split(";")[0].strip(' "') for ln in iss.splitlines() if ln.startswith("Name: \"")
             and "MessagesFile" in ln}
    assert all(f"{lang}.Cable=" in msgs for lang in langs)  # every installer language has the cable text


def test_itch_publish_dry_run_lists_the_channels(tmp_path: Path) -> None:
    if not shutil.which("bash"):
        pytest.skip("bash")
    for f in ("CallSubs-9.9.9-windows-setup.exe", "CallSubs-9.9.9-macos-arm64.dmg",
              "callsubs-9.9.9-linux-installer.sh"):
        (tmp_path / f).write_bytes(b"x")
    out = subprocess.run(["bash", str(ROOT / "scripts/itch-publish.sh"), "--version", "9.9.9", "--dry-run",
                          str(tmp_path)], capture_output=True, text=True, env={**os.environ, "ITCH_TARGET": "me/cs"})
    assert out.returncode == 0, out.stderr
    assert "me/cs:windows" in out.stdout and "me/cs:mac" in out.stdout and "me/cs:linux" in out.stdout
    assert "windows-portable" not in out.stdout
