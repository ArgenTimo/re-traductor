"""What this computer can do, and settings that fit it (DL-66, docs/SCALING.md).

The app scales with the machine: the same code picks bigger models, smaller ASR chunks and more
features as the hardware grows. ``detect()`` reads the GPU (NVIDIA via nvidia-smi, any Vulkan GPU),
CPU cores and RAM; ``tier()`` maps that to low / medium / high / ultra; ``recommend()`` returns
the settings for a tier as dotted keys, applied on top of the user's config (the panel's
"Apply the recommended settings"). New tiers or rules are data in ``TIERS``, not new code paths.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

from callsubs.proc import no_console

Tier = Literal["low", "medium", "high", "ultra"]


@dataclass(frozen=True, slots=True)
class Hardware:
    cores: int
    ram_gb: float
    nvidia: str = ""  # GPU name if an NVIDIA GPU with a working driver
    vram_mb: int = 0
    vulkan: tuple[str, ...] = field(default_factory=tuple)  # Vulkan devices (incl. integrated)

    @property
    def discrete_vulkan(self) -> bool:
        return any(not any(k in d.lower() for k in ("llvmpipe", "swiftshader")) for d in self.vulkan)


def _nvidia() -> tuple[str, int]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return "", 0
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, **no_console()).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return "", 0
    if not out:
        return "", 0
    name, _, mem = out[0].rpartition(",")
    try:
        return name.strip(), int(float(mem))
    except ValueError:
        return name.strip(), 0


def _ram_gb() -> float:
    if sys.platform == "win32":
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = (("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong))

        m = MemStatus()
        m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):  # type: ignore[attr-defined,unused-ignore]
            return round(m.ullTotalPhys / 1024**3, 1)
        return 0.0
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                 timeout=5).stdout
            return round(int(out.strip()) / 1024**3, 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            return 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return 0.0


def detect() -> Hardware:
    from callsubs.models import vulkan_devices

    name, vram = _nvidia()
    return Hardware(os.cpu_count() or 1, _ram_gb(), name, vram, vulkan_devices())


def tier(hw: Hardware) -> Tier:
    if hw.nvidia and hw.vram_mb >= 15000:
        return "ultra"
    if hw.nvidia and hw.vram_mb >= 7500:
        return "high"
    if (hw.nvidia and hw.vram_mb >= 3500) or hw.discrete_vulkan or hw.cores >= 8:
        return "medium"
    return "low"


# settings per tier (dotted config keys). Only what is about performance — languages, look, privacy
# and the user's engines (Claude, services) are never touched.
TIERS: dict[Tier, dict[str, Any]] = {
    "low": {
        "asr.device": "cpu", "asr.incoming_chunk_ms": 320, "asr.outgoing_chunk_ms": 320,
        "mt.local.model": "hy-mt2-1.8b-q4", "mt.translate_outgoing_partials": False,
        "mt.refine.enabled": False, "assist.enabled": False, "dub.early": True,
        "broadcast.fps": 10, "broadcast.max_width": 1280,
    },
    "medium": {
        "asr.device": "auto", "asr.incoming_chunk_ms": 320, "mt.local.model": "hy-mt2-1.8b-q4",
        "mt.translate_outgoing_partials": True, "mt.refine.enabled": True, "mt.refine.backend": "local",
        "assist.enabled": False, "broadcast.fps": 15, "broadcast.max_width": 1600,
    },
    "high": {
        "asr.device": "auto", "asr.gpu_chunk_ms": 160, "mt.local.model": "hy-mt2-1.8b-q4",
        "mt.translate_outgoing_partials": True, "mt.refine.enabled": True, "mt.refine.backend": "local",
        "assist.enabled": True, "broadcast.fps": 20, "broadcast.max_width": 1920,
        "dub.incoming.separation_model": "uvr-mdxnet-9482",
    },
    "ultra": {
        "asr.device": "auto", "asr.gpu_chunk_ms": 160, "mt.local.model": "hy-mt2-7b-q4",
        "mt.translate_outgoing_partials": True, "mt.refine.enabled": True, "mt.refine.backend": "assist",
        "assist.enabled": True, "broadcast.fps": 30, "broadcast.max_width": 2560,
        "dub.incoming.separation_model": "uvr-mdx-net-voc-ft",  # used only when separation is switched on
    },
}

TIER_NOTES: dict[Tier, str] = {
    "low": "CPU only: one lane at a time works best; the careful pass and suggestions are off",
    "medium": "a GPU for translation or a strong CPU: everything except reply suggestions",
    "high": "an NVIDIA GPU with 8 GB: GPU recognition, translation, careful pass, suggestions",
    "ultra": "16 GB+ of VRAM: the 7B translator and the suggestion model as the careful pass",
}


def recommend(t: Tier) -> dict[str, Any]:
    return dict(TIERS[t])


def apply(cfg: Any, settings: dict[str, Any]) -> list[str]:
    """Set dotted keys on a Config; returns the keys that changed."""
    changed: list[str] = []
    for key, value in settings.items():
        *parents, leaf = key.split(".")
        obj = cfg
        for p in parents:
            obj = getattr(obj, p)
        if getattr(obj, leaf) != value:
            setattr(obj, leaf, value)
            changed.append(key)
    return changed
