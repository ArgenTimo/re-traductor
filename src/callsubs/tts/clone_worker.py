"""Voice-cloning worker (DL-63): runs in its own venv (``~/.local/share/callsubs/venvs/voiceclone``,
PyTorch + qwen-tts) so the heavy stack never meets the core's onnxruntime/CUDA build. Standard
library + torch/qwen_tts only — no callsubs imports.

    python clone_worker.py serve --port 18740 --voices DIR      # OpenAI-compatible /v1/audio/speech
    python clone_worker.py once --voices DIR --voice NAME --lang ru --text "…" --out x.wav

A voice = ``DIR/<name>/ref.wav`` + ``ref.txt`` (voice_profiles.py). Its clone prompt is built once
and cached. ``speed`` ≠ 1 is applied by time-stretching the result (pitch kept).
Model: Qwen3-TTS-12Hz-0.6B-Base (Apache-2.0), downloaded by Hugging Face on first use.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
LANGS = {"ru": "Russian", "en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "de": "German",
         "fr": "French", "pt": "Portuguese", "es": "Spanish", "it": "Italian"}


class Cloner:
    def __init__(self, voices: Path, device: str = "cuda:0", model: str = MODEL) -> None:
        import torch  # type: ignore[import-not-found,unused-ignore]

        self.voices = voices
        self.lock = threading.Lock()
        t0 = time.monotonic()
        try:  # CUDA-graph decoding: ~10x faster than the reference loop on a laptop GPU
            from faster_qwen3_tts import FasterQwen3TTS  # type: ignore[import-not-found,unused-ignore]

            self.fast = True
            self.model: Any = FasterQwen3TTS.from_pretrained(model, device=device.split(":")[0],
                                                             dtype=torch.bfloat16)
            self.model.warmup()
        except ImportError:
            from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found,unused-ignore]

            self.fast = False
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            self.model = Qwen3TTSModel.from_pretrained(model, device_map=device, dtype=dtype,
                                                       attn_implementation="sdpa")
        self.load_sec = time.monotonic() - t0
        self._prompts: dict[str, tuple[float, Any]] = {}

    def _ref(self, voice: str) -> tuple[Path, str]:
        d = self.voices / voice
        wav, txt = d / "ref.wav", d / "ref.txt"
        if not wav.is_file():
            raise FileNotFoundError(f"no such voice: {voice}")
        return wav, (txt.read_text(encoding="utf-8").strip() if txt.is_file() else "")

    def prompt(self, voice: str) -> Any:
        wav, text = self._ref(voice)
        stamp = wav.stat().st_mtime
        cached = self._prompts.get(voice)
        if cached is None or cached[0] != stamp:
            items = self.model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=text or None,
                                                         x_vector_only_mode=not text)
            self._prompts[voice] = (stamp, items)
        return self._prompts[voice][1]

    def speak(self, voice: str, text: str, lang: str = "auto", speed: float = 1.0) -> tuple[Any, int]:
        import numpy as np

        language = LANGS.get(lang.split("-")[0].lower(), "Auto")
        with self.lock:
            if self.fast:
                wav, ref_text = self._ref(voice)  # the prompt is cached inside by (audio, text)
                wavs, sr = self.model.generate_voice_clone(text=text, language=language, ref_audio=str(wav),
                                                           ref_text=ref_text, xvec_only=not ref_text,
                                                           append_silence=False)
            else:
                wavs, sr = self.model.generate_voice_clone(text=text, language=language,
                                                           voice_clone_prompt=self.prompt(voice))
        pcm = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        if abs(speed - 1.0) > 0.02:
            import librosa  # type: ignore[import-not-found,unused-ignore]

            pcm = librosa.effects.time_stretch(pcm, rate=float(speed)).astype(np.float32)
        return pcm, int(sr)


def wav_bytes(pcm: Any, sr: int) -> bytes:
    import numpy as np

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def serve(cloner: Cloner, port: int) -> None:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:  # no speech text in logs
            return

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", "/v1/health"):
                info = {"ok": True, "model": MODEL, "load_sec": round(cloner.load_sec, 1)}
                self._send(200, json.dumps(info).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/audio/speech":
                self._send(404, b"{}")
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                pcm, sr = cloner.speak(str(req["voice"]), str(req["input"]), str(req.get("language") or "auto"),
                                       float(req.get("speed") or 1.0))
                self._send(200, wav_bytes(pcm, sr), "audio/wav")
            except FileNotFoundError as e:
                self._send(404, json.dumps({"error": str(e)}).encode())
            except Exception as e:
                self._send(500, json.dumps({"error": repr(e)[:300]}).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"voice clone worker ready on 127.0.0.1:{port} (model loaded in {cloner.load_sec:.1f} s)", flush=True)
    srv.serve_forever()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=18740)
    o = sub.add_parser("once")
    o.add_argument("--voice", required=True)
    o.add_argument("--text", required=True)
    o.add_argument("--lang", default="auto")
    o.add_argument("--out", type=Path, required=True)
    for p in (s, o):
        p.add_argument("--voices", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    cloner = Cloner(a.voices, a.device)
    if a.cmd == "serve":
        serve(cloner, a.port)
        return 0
    t0 = time.monotonic()
    pcm, sr = cloner.speak(a.voice, a.text, a.lang)
    a.out.write_bytes(wav_bytes(pcm, sr))
    print(json.dumps({"load_sec": round(cloner.load_sec, 1), "synth_sec": round(time.monotonic() - t0, 2),
                      "audio_sec": round(len(pcm) / sr, 2)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
