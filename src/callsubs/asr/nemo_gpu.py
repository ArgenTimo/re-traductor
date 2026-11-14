"""NeMo cache-aware streaming on an NVIDIA GPU in a worker process (ASR.md §2.2, extra ``gpu``).

The core never imports torch: ``NemoGpuASR`` talks to ONE worker process (shared by both
lanes) over a multiprocessing pipe; the worker keeps a per-lane encoder cache and greedy RNNT
state and runs ``conformer_stream_step`` for each chunk.

Status: NOT verified on the development machine (NVIDIA driver mismatch, see PROGRESS.md);
``auto`` only selects it when CUDA works and NeMo imports. Any worker failure surfaces as an
exception so the app can fall back to sherpa-nemotron.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import threading
import time
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from callsubs.asr.base import PCM, ASRUpdate, RtfMeter, stable_prefix_rnnt

SR = 16000
MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
CHUNK_TO_ATT_CONTEXT = {80: [70, 0], 160: [70, 1], 320: [70, 3], 560: [70, 6], 1120: [70, 13]}


def cuda_available(min_free_gb: float = 3.0) -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        free, _ = torch.cuda.mem_get_info()
        return bool(free / 1e9 >= min_free_gb)
    except Exception:
        return False


def nemo_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("nemo") is not None and importlib.util.find_spec("torch") is not None


# ------------------------------------------------------------------------------------ worker


def _worker(conn: Connection, chunk_ms: int) -> None:  # pragma: no cover - needs CUDA + NeMo
    import torch
    from nemo.collections.asr.models import ASRModel

    torch.set_grad_enabled(False)
    model: Any = ASRModel.from_pretrained(MODEL_ID, map_location="cuda")
    model.eval()
    model.encoder.set_default_att_context_size(CHUNK_TO_ATT_CONTEXT.get(chunk_ms, [70, 3]))
    model.encoder.setup_streaming_params()
    cfg = model.encoder.streaming_cfg
    pre_cache = int(cfg.pre_encode_cache_size[1] if isinstance(cfg.pre_encode_cache_size, list)
                    else cfg.pre_encode_cache_size)
    drop_extra = int(cfg.drop_extra_pre_encoded)
    prompt_dict: dict[str, int] = dict(getattr(model, "prompt_dictionary", {}) or {})
    lanes: dict[str, dict[str, Any]] = {}

    def new_state(lang: str) -> dict[str, Any]:
        c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)
        return {"lang": lang, "cache": (c_ch, c_t, c_len), "hyp": None, "pred": None, "audio": np.zeros(0, np.float32),
                "feat_cache": None, "first": True, "text": ""}

    conn.send(("ready", None))
    while True:
        msg = conn.recv()
        op, lane = msg[0], msg[1]
        try:
            if op == "open":
                lanes[lane] = new_state(msg[2])
                conn.send(("ok", None))
            elif op == "reset":
                lanes[lane] = new_state(lanes[lane]["lang"])
                conn.send(("ok", None))
            elif op == "lang":
                lanes[lane] = new_state(msg[2])
                conn.send(("ok", None))
            elif op == "accept":
                st = lanes[lane]
                audio = torch.from_numpy(msg[2]).float().cuda()[None, :]
                feats, feat_len = model.preprocessor(input_signal=audio,
                                                     length=torch.tensor([audio.shape[1]], device="cuda"))
                if st["feat_cache"] is not None:
                    feats = torch.cat([st["feat_cache"], feats], dim=-1)
                    feat_len = feat_len + st["feat_cache"].shape[-1]
                st["feat_cache"] = feats[:, :, -pre_cache:] if pre_cache else None
                c_ch, c_t, c_len = st["cache"]
                kwargs: dict[str, Any] = {}
                if prompt_dict:
                    idx = prompt_dict.get(st["lang"], prompt_dict.get("auto", 0))
                    kwargs["prompt_index"] = torch.tensor([idx], device="cuda")
                out = model.conformer_stream_step(
                    processed_signal=feats, processed_signal_length=feat_len,
                    cache_last_channel=c_ch, cache_last_time=c_t, cache_last_channel_len=c_len,
                    keep_all_outputs=False, previous_hypotheses=st["hyp"], previous_pred_out=st["pred"],
                    drop_extra_pre_encoded=0 if st["first"] else drop_extra, return_transcription=True, **kwargs,
                )
                st["first"] = False
                st["pred"], hyps, c_ch, c_t, c_len, st["hyp"] = out
                st["cache"] = (c_ch, c_t, c_len)
                h = hyps[0]
                st["text"] = getattr(h, "text", h) if not isinstance(h, str) else h
                conn.send(("text", st["text"]))
            elif op == "close":
                conn.send(("ok", None))
                return
        except Exception as e:  # report and keep serving other lanes
            conn.send(("error", f"{type(e).__name__}: {e}"))


class _Worker:
    def __init__(self, chunk_ms: int) -> None:
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, chunk_ms), daemon=True, name="callsubs-nemo")
        self.proc.start()
        self.lock = threading.Lock()
        kind, payload = self._recv(timeout=600)
        if kind != "ready":
            raise RuntimeError(f"NeMo worker failed to start: {payload}")

    def _recv(self, timeout: float) -> tuple[str, Any]:
        if not self.conn.poll(timeout):
            raise TimeoutError("NeMo worker did not answer")
        kind, payload = self.conn.recv()
        return str(kind), payload

    def call(self, *msg: Any, timeout: float = 10.0) -> Any:
        with self.lock:
            if not self.proc.is_alive():
                raise RuntimeError("NeMo worker died")
            self.conn.send(msg)
            kind, payload = self._recv(timeout)
        if kind == "error":
            raise RuntimeError(payload)
        return payload

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.call("close", "")
        self.proc.join(2)
        if self.proc.is_alive():
            self.proc.kill()


_shared: dict[int, _Worker] = {}
_shared_lock = threading.Lock()


def _get_worker(chunk_ms: int) -> _Worker:
    with _shared_lock:
        w = _shared.get(chunk_ms)
        if w is None or not w.proc.is_alive():
            w = _shared[chunk_ms] = _Worker(chunk_ms)
        return w


def shutdown_workers() -> None:
    with _shared_lock:
        for w in _shared.values():
            w.close()
        _shared.clear()


class NemoGpuASR:
    name = "nemo-gpu"
    sample_rate = SR
    continuous = True

    def __init__(self, language: str, lane: str, chunk_ms: int = 320) -> None:
        self.language = language
        self.lane = lane
        self._w = _get_worker(chunk_ms)
        self._w.call("open", lane, language)
        self._rtf = RtfMeter()
        self._text = ""
        self._last = ""

    def accept(self, pcm: PCM) -> None:
        t0 = time.perf_counter()
        self._text = str(self._w.call("accept", self.lane, np.ascontiguousarray(pcm, dtype=np.float32)))
        self._rtf.add(pcm.size / SR, time.perf_counter() - t0)

    def poll(self) -> ASRUpdate | None:
        if self._text == self._last:
            return None
        self._last = self._text
        return ASRUpdate(self._text, stable_prefix_rnnt(self._text))

    def finalize(self) -> str:
        return self._text

    def reset(self) -> None:
        self._w.call("reset", self.lane)
        self._text = self._last = ""

    def set_language(self, language: str) -> bool:
        self.language = language
        self._w.call("lang", self.lane, language)
        self._text = self._last = ""
        return True

    def realtime_factor(self) -> float:
        return self._rtf.value
