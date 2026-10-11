from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from callsubs import paths
from callsubs.config import Config, load_config, nest, save_config
from tests.osutil import mode_ok, posix_only


def test_defaults_match_config_md() -> None:
    cfg = load_config()
    assert cfg.session.their == "auto" and cfg.session.mine == "ru"  # DL-41
    assert cfg.vad.pause_ms == 600 and cfg.vad.preroll_ms == 200
    assert cfg.segment.max_utt_sec == 12.0 and cfg.segment.max_words == 40
    assert cfg.asr.incoming_chunk_ms == 320  # DL-1
    assert cfg.mt.local.temperature == 0.2
    assert cfg.mt.hybrid.final == "claude-cli"
    assert cfg.overlay.incoming.color == "#FFE45C" and cfg.overlay.incoming.show_source
    assert cfg.overlay.outgoing.margin_pct == 22 and not cfg.overlay.outgoing.show_source
    assert cfg.overlay.outgoing.label
    assert cfg.hotkeys.share_mode == "<Ctrl><Alt>s"
    assert not cfg.session.save_transcript
    assert not cfg.logging.log_text


def test_save_writes_only_changes_and_lane_tables_keep_their_defaults() -> None:
    from callsubs.config import Config, save_config

    cfg = Config()
    cfg.overlay.outgoing.color = "#123456"
    cfg.session.save_audio = True
    text = save_config(cfg).read_text()
    assert "[overlay.outgoing]" in text and 'color = "#123456"' in text and "save_audio = true" in text
    assert "font_px" not in text and "[asr]" not in text  # defaults are not frozen into the file
    back = load_config()
    assert back.overlay.outgoing.color == "#123456" and back.overlay.outgoing.font_px == 24
    assert back.overlay.outgoing.margin_pct == 22 and back.session.save_audio


def test_priority_cli_over_env_over_toml(monkeypatch: pytest.MonkeyPatch) -> None:
    f = paths.config_file()
    f.parent.mkdir(parents=True)
    f.write_text('[session]\ntheir = "de"\nmine = "uk"\n[mt]\nbackend = "local"\n[mt.local]\nthreads = 6\n')
    cfg = load_config()
    assert (cfg.session.their, cfg.session.mine, cfg.mt.backend, cfg.mt.local.threads) == ("de", "uk", "local", 6)

    monkeypatch.setenv("CALLSUBS_MT__BACKEND", "claude-cli")
    monkeypatch.setenv("CALLSUBS_SESSION__MINE", "es")
    cfg = load_config()
    assert cfg.mt.backend == "claude-cli" and cfg.session.mine == "es" and cfg.session.their == "de"
    assert cfg.mt.local.threads == 6  # untouched nested keys survive the env override

    cfg = load_config(overrides=nest({"session.mine": "ru", "mt.backend": None}))
    assert cfg.session.mine == "ru" and cfg.mt.backend == "claude-cli"


def test_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Config(session={"their": "english!"})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Config(mt={"backend": "google"})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Config(share_mode={"incoming": "move:"})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Config(session={"incoming_enabled": False, "outgoing_enabled": False})  # type: ignore[arg-type]
    bad = tmp_path / "bad.toml"
    bad.write_text("[session]\nunknown_key = 1\n")
    with pytest.raises(ValidationError):
        load_config(bad)
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")


def test_lane_langs() -> None:
    cfg = Config(session={"their": "en", "mine": "ru"})  # type: ignore[arg-type]
    assert cfg.lane_langs("incoming") == ("en", "ru")
    assert cfg.lane_langs("outgoing") == ("ru", "en")


def test_save_roundtrip(tmp_path: Path) -> None:
    cfg = Config(session={"their": "de", "outgoing_enabled": False}, mt={"backend": "hybrid"})  # type: ignore[arg-type]
    cfg.overlay.outgoing.color = '#FF"00'
    cfg.share_mode.detect_patterns = [r"^my app \\| presenting", 'quote"d']
    p = save_config(cfg, tmp_path / "c.toml")
    again = load_config(p)
    assert again.model_dump() == cfg.model_dump()


@posix_only
def test_runtime_dir_is_private(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    d = paths.ensure_runtime_dir()
    assert mode_ok(d, 0o700)
    # fallback without XDG_RUNTIME_DIR: a pre-planted symlink is refused
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    monkeypatch.setattr(paths.os, "getuid", lambda: 4242)
    planted = tmp_path / "evil"
    planted.mkdir()
    monkeypatch.setattr(paths, "runtime_dir", lambda: tmp_path / "callsubs-4242" / "callsubs")
    (tmp_path / "callsubs-4242").symlink_to(planted)
    with pytest.raises(PermissionError):
        paths.ensure_runtime_dir()


def test_on_battery(tmp_path: Path) -> None:
    def supply(name: str, kind: str, online: str | None = None) -> None:
        d = tmp_path / name
        d.mkdir()
        (d / "type").write_text(kind + "\n")
        if online is not None:
            (d / "online").write_text(online + "\n")

    assert not paths.on_battery(tmp_path)  # desktop without supplies
    supply("BAT0", "Battery")
    supply("ACAD", "Mains", "0")
    assert paths.on_battery(tmp_path)
    (tmp_path / "ACAD/online").write_text("1\n")
    assert not paths.on_battery(tmp_path)


def test_existing_window_broadcast_is_not_widened_to_the_screen() -> None:
    from callsubs import paths

    f = paths.config_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text('[broadcast]\nenabled = true\nwindow_class = "mpv"\n')  # written before `source` existed
    assert load_config().broadcast.source == "window"
    f.write_text('[broadcast]\nenabled = true\nwindow_class = "mpv"\nsource = "screen"\n')  # explicit choice
    assert load_config().broadcast.source == "screen"
    f.write_text('[broadcast]\nenabled = true\nwindow_title = "film"\n')  # a title alone also chose a window
    assert load_config().broadcast.source == "window"
    f.write_text('[broadcast]\nenabled = true\n')
    assert load_config().broadcast.source == "screen"  # new setup: the whole screen (DL-54)
