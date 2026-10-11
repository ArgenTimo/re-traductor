from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from callsubs import models


def test_registry_default_set_and_lock_pins_everything() -> None:
    assert set(models.default_models()) == {"silero-vad", "nemotron-3.5-320ms-int8", "hy-mt2-1.8b-q4",
                                            "wespeaker-resnet34"}
    lock = json.loads(models.PINNED_LOCK.read_text())
    for name, spec in models.REGISTRY.items():
        if spec.kind == "bin":
            assert set(lock[name]) == {models.llama_asset(v, system)[1] for system, v in models.LLAMA_ASSETS}
            continue
        if spec.url is not None:  # one archive, pinned by its file name
            assert len(lock[name][spec.url.rsplit("/", 1)[1]]) == 64, name
            continue
        for f in spec.files:
            assert len(lock[name][f]) == 64, (name, f)


def test_verify_and_download_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"0123456789" * 1000
    digest = hashlib.sha256(payload).hexdigest()
    spec = models.ModelSpec(name="toy", kind="vad", files=("a/m.onnx",), size_mb=0, license="MIT",
                            description="toy", repo="x/y")
    monkeypatch.setitem(models.REGISTRY, "toy", spec)
    monkeypatch.setattr(models, "pinned_sha256", lambda n, f: digest if n == "toy" else None)
    assert models.verify("toy", tmp_path) == {"a/m.onnx": "missing"}

    calls: list[str] = []

    def fake_download(url: str, dest: Path, progress: object = None) -> None:
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)

    monkeypatch.setattr(models, "_download_url", fake_download)
    models.download("toy", tmp_path)
    assert calls == ["https://huggingface.co/x/y/resolve/main/a/m.onnx"]
    assert models.verify("toy", tmp_path) == {"a/m.onnx": "ok"}
    models.download("toy", tmp_path)  # present and valid → no second download
    assert len(calls) == 1

    (tmp_path / "toy/a/m.onnx").write_bytes(b"corrupt")
    assert models.verify("toy", tmp_path) == {"a/m.onnx": "mismatch"}
    models.download("toy", tmp_path)  # mismatch → re-download
    assert len(calls) == 2


def test_download_rejects_bad_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = models.ModelSpec(name="toy", kind="vad", files=("m.onnx",), size_mb=0, license="MIT",
                            description="toy", repo="x/y")
    monkeypatch.setitem(models.REGISTRY, "toy", spec)
    monkeypatch.setattr(models, "pinned_sha256", lambda n, f: "0" * 64)
    monkeypatch.setattr(models, "_download_url", lambda u, d, p=None: d.write_bytes(b"evil"))
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        models.download("toy", tmp_path)
    assert not (tmp_path / "toy/m.onnx").exists()


def test_unpinned_file_is_recorded_in_user_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = models.ModelSpec(name="toy", kind="vad", files=("m.onnx",), size_mb=0, license="MIT",
                            description="toy", repo="x/y")
    monkeypatch.setitem(models.REGISTRY, "toy", spec)
    monkeypatch.setattr(models, "pinned_sha256", lambda n, f: None)
    monkeypatch.setattr(models, "_download_url", lambda u, d, p=None: d.write_bytes(b"data"))
    models.download("toy", tmp_path)
    assert models.verify("toy", tmp_path) == {"m.onnx": "ok"}
