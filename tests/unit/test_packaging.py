"""The Linux installer (DL-82): the stub is valid bash, keeps its payload marker and sha256 check."""

from __future__ import annotations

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
