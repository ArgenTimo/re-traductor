"""Device enumeration (Phase 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Devices:
    default_sink: str = ""
    default_source: str = ""
    sinks: list[Any] = field(default_factory=list)
    sources: list[Any] = field(default_factory=list)
    apps: list[Any] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {}


def list_devices_sync() -> Devices:
    raise NotImplementedError
