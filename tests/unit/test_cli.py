from __future__ import annotations

from typer.testing import CliRunner

from callsubs.cli import app

runner = CliRunner()


def test_help_lists_all_commands() -> None:
    out = runner.invoke(app, ["--help"]).output
    for cmd in ("start", "gui", "ctl", "doctor", "models", "bench", "devices"):
        assert cmd in out
    ctl = runner.invoke(app, ["ctl", "--help"]).output
    for cmd in ("toggle", "show", "hide", "share-mode", "pause", "resume", "quit", "status", "stats"):
        assert cmd in ctl


def test_models_list_and_path() -> None:
    res = runner.invoke(app, ["models", "list"])
    assert res.exit_code == 0 and "nemotron-3.5-320ms-int8" in res.output
    res = runner.invoke(app, ["models", "path"])
    assert res.exit_code == 0 and res.output.strip().endswith("callsubs/models")


def test_models_download_unknown_name() -> None:
    res = runner.invoke(app, ["models", "download", "nope"])
    assert res.exit_code == 2


def test_ctl_without_session_fails_cleanly() -> None:
    res = runner.invoke(app, ["ctl", "status"])
    assert res.exit_code == 1


def test_bad_lane_rejected() -> None:
    assert runner.invoke(app, ["ctl", "toggle", "sideways"]).exit_code == 2


def test_start_config_error_exit_code() -> None:
    res = runner.invoke(app, ["start", "--their", "not a lang"])
    assert res.exit_code == 2
