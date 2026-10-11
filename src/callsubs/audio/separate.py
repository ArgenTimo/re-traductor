"""Voice separated from the background in real time (DL-76): the original's music, effects and noise
keep their volume, only its voice is turned down — the dub speaks over the film, not over a muffled film.

A worker process of its own (``python -m callsubs.audio.separate``, PDEATHSIG from the core): ``parec``
records the intercepted sound (44.1 kHz stereo), a UVR MDX-Net model (sherpa-onnx, CUDA) splits each
block into voice and background, ``pacat`` plays ``background × bg_gain + voice × voice_gain`` into my
real output. Blocks of ``block`` seconds are separated with ``context`` seconds before and
``lookahead`` after (edges of a window separate worse) and joined with a 30 ms crossfade, so the
original is delayed by ≈ block + lookahead + processing (≈ 2.2 s) — about as much as the dub lags.

Measured (RTX 3070 Laptop, UVR_MDXNET_9482, speech + music mixed at 0 dB): voice SDR 9.6 dB, background
9.2 dB, block streaming as good as the whole file; 0.19 s of GPU per 1.5 s block. On the CPU (2 threads)
the same takes ~1.2× real time — too slow, so the worker exits with TOO_SLOW and the core falls back to
the plain original (or the speech-band filter, DL-75).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
import time
from typing import Any

import numpy as np

from callsubs import proc

SR = 44100
CH = 2
TOO_SLOW = 3
NO_MODEL = 4
XFADE_SEC = 0.03


def mix(stems: np.ndarray, voice_gain: float, bg_gain: float) -> np.ndarray:
    """A 4-channel block (voice L R, background L R) → stereo for one output."""
    res: np.ndarray = np.clip(stems[:CH] * voice_gain + stems[CH:] * bg_gain, -1.0, 1.0).astype(np.float32)
    return res


class BlockSeparator:
    """Causal block streaming around any ``separate(stereo) -> (voice, background)``; ``feed`` returns
    4-channel blocks (voice L R, background L R), each output mixes them with its own gains."""

    def __init__(self, separate: Any, block: float = 1.5, context: float = 1.0, lookahead: float = 0.5,
                 sr: int = SR) -> None:
        self.separate = separate
        self.B, self.C, self.L = int(block * sr), int(context * sr), int(lookahead * sr)
        self.X = int(XFADE_SEC * sr)
        self.buf = np.zeros((CH, 0), np.float32)
        self.buf_start = 0  # absolute sample index of buf[:, 0]
        self.pos = 0  # next output sample
        self._tail: np.ndarray | None = None  # the previous block's extra X samples (crossfade)
        self._fade = np.linspace(0.0, 1.0, self.X, dtype=np.float32) if self.X else np.zeros(0, np.float32)

    @property
    def need(self) -> int:
        """Samples still missing before the next block can be separated."""
        have = self.buf_start + self.buf.shape[1]
        return max(0, self.pos + self.B + self.L + self.X - have)

    def feed(self, x: np.ndarray) -> list[np.ndarray]:
        self.buf = np.concatenate([self.buf, x.astype(np.float32, copy=False)], axis=1)
        out = []
        while self.need == 0:
            out.append(self._block())
        keep = self.pos - self.C - self.buf_start
        if keep > 0:
            self.buf = self.buf[:, keep:]
            self.buf_start += keep
        return out

    def _block(self) -> np.ndarray:
        a = max(self.buf_start, self.pos - self.C)
        b = self.pos + self.B + self.L + self.X
        win = np.ascontiguousarray(self.buf[:, a - self.buf_start:b - self.buf_start])
        voice, bg = self.separate(win)
        stems = np.concatenate([voice, bg], axis=0).astype(np.float32)
        i = self.pos - a
        seg = stems[:, i:i + self.B + self.X]
        cur, extra = seg[:, :self.B].copy(), seg[:, self.B:self.B + self.X]
        if self._tail is not None and self.X:
            cur[:, :self.X] = self._tail * (1 - self._fade) + cur[:, :self.X] * self._fade
        self._tail = extra.copy()
        self.pos += self.B
        return cur


class SeparatorProcess:
    """The core's handle on the worker: start (waits for "ready"), its log, stop; ``done`` when it exits."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._drain: asyncio.Task[None] | None = None
        self.done: asyncio.Future[int] | None = None

    @staticmethod
    def argv(source: str, outputs: list[tuple[str, float, float]], model: str, provider: str) -> list[str]:
        """``outputs``: (sink, voice gain, background gain) — my headphones, and the virtual microphone
        when lane 2 sends the same sound to the other side."""
        argv = [*proc.module_argv("callsubs.audio.separate"), "--source", source, "--model", model,
                "--provider", provider]
        for sink, vg, bg in outputs:
            argv.append(f"--out={sink}={vg:.4f}:{bg:.4f}")
        return argv

    async def start(self, argv: list[str], timeout: float = 40.0) -> None:
        from callsubs import logs, proc

        log = logs.get("routing")
        self._proc = p = await proc.spawn(argv, nice=2, stdin=asyncio.subprocess.DEVNULL,
                                          stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        assert p.stderr is not None
        err = p.stderr
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while True:
            try:
                line = await asyncio.wait_for(err.readline(), max(0.1, end - loop.time()))
            except TimeoutError:
                await self.stop()
                raise RuntimeError("voice separation did not start in time") from None
            if not line:
                rc = await p.wait()
                raise RuntimeError(f"voice separation exited ({rc})")
            if b"separate: ready" in line:
                break

        async def drain() -> None:
            while line := await err.readline():
                log.debug("separate", line=line.decode(errors="replace").strip()[:200])

        self._drain = loop.create_task(drain())
        self.done = loop.create_task(p.wait())
        log.info("voice separation on")

    async def stop(self) -> None:
        from callsubs import proc

        await proc.terminate(self._proc)
        if self._drain is not None:
            self._drain.cancel()
        self._proc = None


def load_model(model: str, provider: str, threads: int) -> Any:
    import sherpa_onnx

    if provider == "cuda":
        from callsubs.asr.sherpa_nemotron import preload_cuda_libs

        preload_cuda_libs()
    cfg = sherpa_onnx.OfflineSourceSeparationConfig(model=sherpa_onnx.OfflineSourceSeparationModelConfig(
        uvr=sherpa_onnx.OfflineSourceSeparationUvrModelConfig(model=model), num_threads=threads,
        provider=provider))
    sep = sherpa_onnx.OfflineSourceSeparation(cfg)

    def run(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = sep.process(sample_rate=SR, samples=x)
        voice, bg = (np.asarray(s.data, dtype=np.float32) for s in out.stems)
        n = x.shape[1]
        return voice[:, :n], bg[:, :n]

    return run


async def main_async(args: argparse.Namespace) -> int:
    from callsubs import proc

    if args.provider == "cpu":
        os.nice(5)
    sep_fn = load_model(args.model, args.provider, args.threads)
    sep_fn(np.zeros((CH, SR), np.float32))  # warm-up (CUDA kernels)
    stream = BlockSeparator(sep_fn, args.block, args.context, args.lookahead)
    rec = await proc.spawn(["parec", "-d", args.source, "--format=float32le", f"--rate={SR}", f"--channels={CH}",
                            "--latency-msec=50", "--client-name=callsubs-separate", "--stream-name=original"],
                           stdout=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL)
    outs: list[tuple[asyncio.subprocess.Process, float, float]] = []
    for sink, vg, bg in args.out:
        if sink == "-":  # tests: raw float32 stereo to stdout, nothing is played
            p = await proc.spawn(["cat"], stdin=asyncio.subprocess.PIPE)
        else:
            p = await proc.spawn(["pacat", "-d", sink, "--format=float32le", f"--rate={SR}", f"--channels={CH}",
                                  "--latency-msec=100", "--client-name=callsubs-separated",
                                  "--stream-name=background"], stdin=asyncio.subprocess.PIPE)
        outs.append((p, vg, bg))
    assert rec.stdout is not None and all(p.stdin is not None for p, _, _ in outs)
    loop = asyncio.get_running_loop()
    print("separate: ready", file=sys.stderr, flush=True)
    slow = n = 0
    ms: list[float] = []
    shown = time.monotonic() - 9  # the first stats line after the first blocks
    step = 4096 * CH * 4
    try:
        while True:
            data = await rec.stdout.read(step)
            if not data:
                return 1
            if len(data) % (CH * 4):
                data += await rec.stdout.readexactly(CH * 4 - len(data) % (CH * 4))
            x = np.frombuffer(data, np.float32).reshape(-1, CH).T
            t0 = time.monotonic()
            blocks = await loop.run_in_executor(None, stream.feed, x)
            if blocks:
                spent = time.monotonic() - t0
                slow = slow + 1 if spent > 0.9 * args.block * len(blocks) else 0
                if slow >= 3:
                    print("separate: too slow for real time", file=sys.stderr, flush=True)
                    return TOO_SLOW
                for p, vg, bg in outs:
                    assert p.stdin is not None
                    for b in blocks:
                        p.stdin.write(np.ascontiguousarray(mix(b, vg, bg).T).tobytes())
                    await p.stdin.drain()
                n += len(blocks)
                ms.append(spent * 1000 / len(blocks))
                if time.monotonic() - shown > 10:
                    shown = time.monotonic()
                    lat = sorted(ms)[len(ms) // 2]
                    print(f"separate: blocks={n} ms_per_block={lat:.0f} in_rms={float(np.sqrt(np.mean(x ** 2))):.4f}"
                          f" voice_rms={float(np.sqrt(np.mean(blocks[-1][:CH] ** 2))):.4f}"
                          f" bg_rms={float(np.sqrt(np.mean(blocks[-1][CH:] ** 2))):.4f}", file=sys.stderr, flush=True)
                    ms.clear()
    finally:
        await proc.terminate(rec)
        for p, _, _ in outs:
            with contextlib.suppress(Exception):
                assert p.stdin is not None
                p.stdin.close()
            await proc.terminate(p)


def _output(v: str) -> tuple[str, float, float]:
    sink, _, gains = v.rpartition("=")
    vg, _, bg = gains.partition(":")
    try:
        g = (float(vg), float(bg))
    except ValueError:
        raise argparse.ArgumentTypeError("expected SINK=VOICE_GAIN:BACKGROUND_GAIN") from None
    if not sink or not all(0 <= x <= 2 for x in g):
        raise argparse.ArgumentTypeError("expected SINK=VOICE_GAIN:BACKGROUND_GAIN, gains 0…2")
    return sink, g[0], g[1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="callsubs.audio.separate")
    p.add_argument("--source", required=True)
    p.add_argument("--out", type=_output, action="append", required=True,
                   help="SINK=VOICE_GAIN:BACKGROUND_GAIN (repeat for several outputs; SINK '-' = stdout)")
    p.add_argument("--model", required=True)
    p.add_argument("--provider", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--block", type=float, default=1.5)
    p.add_argument("--context", type=float, default=1.0)
    p.add_argument("--lookahead", type=float, default=0.5)
    args = p.parse_args(argv)
    if not os.path.isfile(args.model):
        print("separate: model not found", file=sys.stderr, flush=True)
        return NO_MODEL
    rc = asyncio.run(main_async(args))
    sys.stdout.flush()
    os._exit(rc)  # onnxruntime's CUDA teardown can crash at interpreter exit ("double free")


if __name__ == "__main__":
    main()
