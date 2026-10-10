"""ASR backends and ``auto`` selection (ASR.md §2)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from callsubs import models
from callsubs.asr.base import StreamingASR
from callsubs.config import LANES, Config, Lane, provider_ref


@dataclass(frozen=True, slots=True)
class AsrChoice:
    backend: str
    model: str | None
    reason: str
    device: str = "cpu"


def nemotron_model(chunk_ms: int) -> str:
    return f"nemotron-3.5-{chunk_ms}ms-int8"


def nemotron_gpu_model(chunk_ms: int) -> str:
    return f"nemotron-3.5-{chunk_ms}ms-fp32"


def sherpa_choice(cfg: Config, chunk: int, why: str) -> AsrChoice:
    """CPU int8 or CUDA fp32 (DL-26): CUDA when the sherpa wheel has the CUDA provider, an NVIDIA
    GPU works and the fp32 model is downloaded (or ``asr.device = "cuda"``)."""
    from callsubs.asr import sherpa_nemotron

    want = cfg.asr.device
    if want == "auto" and cloned_dub(cfg):
        # the cloned voice (DL-63) needs the GPU: next to the CUDA ASR on an 8 GB card both slowed down to
        # ~9 s per sentence; the int8 CPU recogniser keeps up (RTF ≈ 0.8 with the video playing)
        why = f"{why}; CPU — the GPU is used by the cloned voice"
        want = "cpu"
    if want != "cpu":
        # on the GPU a smaller chunk is cheap and gives earlier first words (DL-29); the CPU
        # fallback below keeps the configured chunk
        fast = cfg.asr.gpu_chunk_ms
        gpu_chunk = fast if fast and models.is_installed(nemotron_gpu_model(fast)) else chunk
        ready = sherpa_nemotron.cuda_build() and models.is_installed(nemotron_gpu_model(gpu_chunk))
        if want == "cuda" and not ready:
            model = nemotron_gpu_model(gpu_chunk)
            raise RuntimeError("asr.device=cuda needs the CUDA build of sherpa-onnx and the fp32 model: "
                               f"scripts/enable-cuda-asr.sh && callsubs models download {model}")
        if ready and (want == "cuda" or models.nvidia_ok()):
            return AsrChoice("sherpa-nemotron", nemotron_gpu_model(gpu_chunk), f"{why}; NVIDIA GPU (CUDA)", "cuda")
    return AsrChoice("sherpa-nemotron", nemotron_model(chunk), why, "cpu")


def cloned_dub(cfg: Config) -> bool:
    return any(cfg.lane_enabled(ln) and cfg.dub.lane(ln).enabled and cfg.dub.lane(ln).engine.startswith("clone:")
               for ln in LANES)


def _lane_chunk(cfg: Config, lane: Lane) -> int:
    return cfg.asr.incoming_chunk_ms if lane == "incoming" else cfg.asr.outgoing_chunk_ms


def _lane_model_pref(cfg: Config, lane: Lane) -> str:
    return cfg.asr.incoming_model if lane == "incoming" else cfg.asr.outgoing_model


def whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None and models.is_installed("whisper-large-v3-turbo")


def select(cfg: Config, lane: Lane) -> AsrChoice:
    """``auto``: nemo-gpu (CUDA + extra gpu) → sherpa-nemotron (language + model) → whisper-chunked."""
    from callsubs.asr import nemo_gpu, sherpa_nemotron, whisper_chunked

    lang = cfg.lane_langs(lane)[0]
    chunk = _lane_chunk(cfg, lane)
    pref = _lane_model_pref(cfg, lane)
    backend = cfg.lane_engine(lane, "asr")
    name = provider_ref(backend)
    if name is not None:
        prov = cfg.providers[name]
        return AsrChoice("api", name, f"provider {name} ({prov.base_url or 'default URL'}, {prov.model or 'default'})")
    if backend == "auto" and pref.startswith("whisper"):
        backend = "whisper-chunked"
    if backend == "auto":
        if nemo_gpu.nemo_installed() and nemo_gpu.cuda_available():
            return AsrChoice("nemo-gpu", None, "CUDA GPU and NeMo available")
        if sherpa_nemotron.supports(lang) and (models.is_installed(nemotron_model(chunk))
                                               or models.is_installed(nemotron_gpu_model(chunk))):
            choice = sherpa_choice(cfg, chunk, f"Nemotron supports {lang!r}")
            if choice.model and models.is_installed(choice.model):
                return choice
        if whisper_chunked.supports(lang) and whisper_available():
            why = "Nemotron model missing" if sherpa_nemotron.supports(lang) else f"Nemotron lacks {lang!r}"
            return AsrChoice("whisper-chunked", "whisper-large-v3-turbo", why)
        if sherpa_nemotron.supports(lang):
            raise RuntimeError(f"ASR model {nemotron_model(chunk)} is not installed: run `callsubs models download`")
        raise RuntimeError(f"no ASR backend for language {lang!r}: install the whisper extra and "
                           "`callsubs models download whisper-large-v3-turbo`")
    if backend == "sherpa-nemotron":
        return sherpa_choice(cfg, chunk, "configured")
    if backend == "whisper-chunked":
        return AsrChoice(backend, "whisper-large-v3-turbo", "configured")
    return AsrChoice(backend, None, "configured")


def threads_for(cfg: Config, lane: Lane, choices: dict[Lane, AsrChoice]) -> int:
    """Lanes sharing one sherpa model share one recogniser → one thread count (DL-2)."""
    own = cfg.asr.threads_incoming if lane == "incoming" else cfg.asr.threads_outgoing
    other: Lane = "outgoing" if lane == "incoming" else "incoming"
    if other in choices and choices[other].model == choices[lane].model and cfg.lane_enabled(other):
        return max(cfg.asr.threads_incoming, cfg.asr.threads_outgoing)
    return own


def create(cfg: Config, lane: Lane, choice: AsrChoice, threads: int) -> StreamingASR:
    lang = cfg.lane_langs(lane)[0]
    if choice.backend == "api":
        from callsubs.asr.http_api import HttpApiASR

        assert choice.model
        return HttpApiASR(choice.model, cfg.providers[choice.model], lang)
    if choice.backend == "sherpa-nemotron":
        from callsubs.asr.sherpa_nemotron import SherpaNemotronASR

        assert choice.model
        if not models.is_installed(choice.model):
            raise RuntimeError(f"ASR model {choice.model} is not installed: callsubs models download {choice.model}")
        return SherpaNemotronASR(models.model_dir(choice.model), lang, threads, choice.device)
    if choice.backend == "whisper-chunked":
        from callsubs.asr.whisper_chunked import WhisperChunkedASR

        if importlib.util.find_spec("faster_whisper") is None:
            raise RuntimeError("whisper-chunked needs the 'whisper' extra: uv sync --extra whisper")
        return WhisperChunkedASR(models.model_dir("whisper-large-v3-turbo"), lang, threads)
    if choice.backend == "nemo-gpu":
        from callsubs.asr.nemo_gpu import NemoGpuASR

        return NemoGpuASR(lang, lane, _lane_chunk(cfg, lane))
    raise ValueError(f"unknown ASR backend {choice.backend!r}")


def create_all(cfg: Config) -> dict[Lane, StreamingASR]:
    enabled = [ln for ln in LANES if cfg.lane_enabled(ln)]
    choices = {ln: select(cfg, ln) for ln in enabled}
    return {ln: create(cfg, ln, choices[ln], threads_for(cfg, ln, choices)) for ln in enabled}


__all__ = ["AsrChoice", "StreamingASR", "create", "create_all", "select", "threads_for"]
