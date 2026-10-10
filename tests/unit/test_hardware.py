"""Hardware tiers, recommended settings and the user model catalogue (DL-66)."""

from __future__ import annotations

from callsubs import hardware as hwm
from callsubs import models, paths
from callsubs.config import Config


def test_tiers() -> None:
    H = hwm.Hardware
    assert hwm.tier(H(4, 8)) == "low"
    assert hwm.tier(H(16, 32)) == "medium"  # strong CPU, no GPU
    assert hwm.tier(H(4, 16, vulkan=("AMD Radeon RX 6600",))) == "medium"
    assert hwm.tier(H(4, 16, vulkan=("llvmpipe (LLVM)",))) == "low"
    assert hwm.tier(H(16, 32, "NVIDIA GeForce RTX 3070 Laptop GPU", 8192)) == "high"
    assert hwm.tier(H(16, 64, "NVIDIA GeForce RTX 4090", 24564)) == "ultra"


def test_recommended_settings_apply_only_performance_keys() -> None:
    cfg = Config(session={"their": "en", "mine": "ru"})  # type: ignore[arg-type]
    changed = hwm.apply(cfg, hwm.recommend("low"))
    assert cfg.asr.device == "cpu" and not cfg.mt.refine.enabled and not cfg.assist.enabled
    assert "asr.device" in changed and cfg.session.their == "en"
    assert hwm.apply(cfg, hwm.recommend("low")) == []  # idempotent
    for t in ("low", "medium", "high", "ultra"):
        hwm.apply(Config(), hwm.recommend(t))  # every tier is a valid config


def test_user_model_catalogue() -> None:
    p = paths.config_dir() / "models.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('[models.my-mt]\nkind = "mt"\nrepo = "me/My-MT-GGUF"\nrevision = "abc123"\n'
                 'files = ["m.gguf"]\nsize_mb = 4000\n\n'
                 '[models.my-voice]\nkind = "tts"\nrepo = "me/voice"\nrevision = "def"\n'
                 'files = ["v.onnx", "tokens.txt"]\nlanguages = ["ru"]\n\n'
                 '[models.silero-vad]\nkind = "mt"\nrepo = "x"\nfiles = ["y"]\n\n'
                 '[models.evil]\nkind = "mt"\nrepo = "x"\nfiles = ["../../.bashrc"]\n')
    try:
        assert models.load_user_models() == ["my-mt", "my-voice"]  # a built-in name and a bad path are refused
        assert models.REGISTRY["my-mt"].repo == "me/My-MT-GGUF" and models.REGISTRY["silero-vad"].kind == "vad"
        from callsubs.tts.engines import piper_voices

        assert "my-voice" in piper_voices("ru")
    finally:
        models.REGISTRY.pop("my-mt", None)
        models.REGISTRY.pop("my-voice", None)
