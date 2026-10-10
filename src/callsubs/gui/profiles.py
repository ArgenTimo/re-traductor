"""Settings profiles (DL-59): named snapshots of the whole configuration in
``~/.config/callsubs/profiles/<name>.toml`` (only values that differ from the defaults, like
config.toml). Applying one replaces the settings; the settings in use are saved first as
"previous settings", so going back is one click. Qt-free (unit-tested).

The built-in "feature demo" profile is generated from the current settings: everything the app
can show is visible on the shared screen (both lanes, the original, refined text, suggestions,
start-up progress; nothing hides while sharing), and exactly one lane is dubbed — two synthetic
voices at once are hard to follow in a demo.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Literal

from callsubs import paths
from callsubs.config import Config, load_config, save_config

PREVIOUS = "previous-settings"
_NAME = re.compile(r"[^\w\- ]+", re.UNICODE)


def profiles_dir() -> Path:
    return paths.config_dir() / "profiles"


def clean_name(name: str) -> str:
    n = _NAME.sub("", name).strip()[:60]
    if not n:
        raise ValueError("empty profile name")
    return n


def profile_path(name: str) -> Path:
    return profiles_dir() / f"{clean_name(name)}.toml"


def list_profiles() -> list[str]:
    d = profiles_dir()
    return sorted(p.stem for p in d.glob("*.toml")) if d.is_dir() else []


def save_profile(name: str, cfg: Config) -> Path:
    return save_config(cfg, profile_path(name))


def load_profile(name: str) -> Config:
    return load_config(profile_path(name))


def delete_profile(name: str) -> None:
    profile_path(name).unlink(missing_ok=True)


def apply_profile(cfg: Config, config_path: Path | None) -> Config:
    """Write ``cfg`` as the settings in use, keeping the current ones as "previous settings"."""
    with contextlib.suppress(Exception):  # a broken config.toml: nothing worth keeping
        save_profile(PREVIOUS, load_config(config_path))
    save_config(cfg, config_path)
    return load_config(config_path)


DubChoice = Literal["incoming", "outgoing", "none"]


def demo_config(base: Config, dub: DubChoice = "incoming") -> Config:
    """The feature demo, built on my languages, engines and look."""
    c = base.model_copy(deep=True)
    s, o, sm = c.session, c.overlay, c.share_mode
    s.incoming_enabled = True
    s.outgoing_enabled = s.outgoing_enabled or dub == "outgoing"
    for st in (o.incoming, o.outgoing):
        st.visible = True
        st.show_source = True
        st.show_previous = True
    o.incoming.scope = "turn"
    o.assist.visible = True
    c.mt.refine.enabled = True
    c.ui.startup_notice = True
    # the screen is shared on purpose: keep everything on it
    sm.auto_detect = False
    sm.incoming = sm.outgoing = "keep"
    sm.assist = sm.notice = sm.panel = sm.tray = "keep"
    c.ui.hide_all_hides_app = False
    c.broadcast.enabled = False
    c.dub.incoming.enabled = dub == "incoming"
    c.dub.outgoing.enabled = dub == "outgoing"
    return c
