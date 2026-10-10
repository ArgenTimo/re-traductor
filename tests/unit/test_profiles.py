"""Settings profiles and the feature-demo profile (gui/profiles.py, no Qt)."""

from __future__ import annotations

from callsubs.config import Config, load_config, save_config
from callsubs.gui import profiles


def test_save_apply_and_go_back() -> None:
    mine = Config(session={"their": "en", "mine": "ru"})  # type: ignore[arg-type]
    save_config(mine)
    other = Config(session={"their": "de", "mine": "uk"})  # type: ignore[arg-type]
    profiles.save_profile("German call", other)
    assert profiles.list_profiles() == ["German call"]
    applied = profiles.apply_profile(profiles.load_profile("German call"), None)
    assert (applied.session.their, load_config().session.mine) == ("de", "uk")
    assert profiles.PREVIOUS in profiles.list_profiles()  # the settings used before
    assert profiles.load_profile(profiles.PREVIOUS).session.their == "en"
    profiles.delete_profile("German call")
    assert profiles.list_profiles() == [profiles.PREVIOUS]


def test_demo_shows_everything_and_dubs_one_lane() -> None:
    base = Config(overlay={"outgoing": {"visible": False}},  # type: ignore[arg-type]
                  share_mode={"incoming": "hide"}, dub={"incoming": {"enabled": True}})  # type: ignore[arg-type]
    demo = profiles.demo_config(base, "outgoing")
    assert demo.overlay.outgoing.visible and demo.overlay.incoming.show_source
    assert demo.share_mode.incoming == "keep" and demo.share_mode.assist == "keep" and not demo.share_mode.auto_detect
    assert demo.dub.outgoing.enabled and not demo.dub.incoming.enabled and demo.session.outgoing_enabled
    assert profiles.demo_config(base, "none").dub.incoming.enabled is False
    assert base.share_mode.incoming == "hide"  # the base settings are not modified
