"""Spike 3: Hy-MT2-1.8B (GGUF Q4_K_M) via llama-server, OpenAI-compatible streaming.

- 50 phrases en→ru and 50 ru→en (FLEURS dev): time to first / last token.
- Stability of partial translations: translate growing word prefixes of 12 phrases at
  temperature 0.2 and 0.7; metric = share of words of the previous partial translation
  that survive as a common word prefix in the next one (1.0 = only appends), plus
  how often the first 3 words of the shown translation change.

Usage: uv run python spikes/spike_mt.py [--threads 4] [--port 18731]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import statistics
import time
from pathlib import Path

import httpx

HOME = Path.home() / ".local/share/callsubs"
MODEL = HOME / "models/hy-mt2-1.8b-q4/Hy-MT2-1.8B-Q4_K_M.gguf"
SERVER = HOME / "bin/llama.cpp/llama-server"
FLEURS = HOME / "datasets/fleurs"
NAMES = {"en": "English", "ru": "Russian"}
PROMPT = ("Translate the following text into {lang}. Note that you should only output the translated "
          "result without any additional explanation:\n\n{text}")


def phrases(code: str, n: int, seed: int = 7) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    with open(FLEURS / code / "dev.tsv", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            t = row[2]
            if t not in seen and 3 <= len(t.split()) <= 40:
                seen.add(t)
                out.append(t)
    random.Random(seed).shuffle(out)
    return out[:n]


async def translate(client: httpx.AsyncClient, url: str, text: str, dst: str, temp: float) -> tuple[
    str, float, float
]:
    body = {
        "messages": [{"role": "user", "content": PROMPT.format(lang=NAMES[dst], text=text)}],
        "stream": True,
        "temperature": temp,
        "top_p": 0.6,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "max_tokens": int(len(text.split()) * 2.5 * 1.6) + 16,
        "cache_prompt": True,
    }
    t0 = time.perf_counter()
    first = -1.0
    parts: list[str] = []
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0]["delta"].get("content")
            if delta:
                if first < 0:
                    first = time.perf_counter() - t0
                parts.append(delta)
    return "".join(parts).strip(), first, time.perf_counter() - t0


def stability(seq: list[str]) -> tuple[float, int]:
    kept: list[float] = []
    head_changes = 0
    for a, b in zip(seq, seq[1:], strict=False):
        wa, wb = a.split(), b.split()
        k = 0
        while k < min(len(wa), len(wb)) and wa[k] == wb[k]:
            k += 1
        kept.append(k / len(wa) if wa else 1.0)
        if wa[:3] != wb[:3] and len(wa) >= 3:
            head_changes += 1
    return (statistics.mean(kept) if kept else 1.0), head_changes


def pct(xs: list[float], q: int) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=18731)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--server", type=Path, default=SERVER)
    ap.add_argument("--ngl", default="0")
    ap.add_argument("--skip-stability", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    cmd = [str(args.server), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(args.port), "-c", "2048",
           "-np", "2", "--cont-batching", "--no-webui", "-t", str(args.threads), "-ngl", args.ngl]
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL,
                                                stderr=asyncio.subprocess.DEVNULL,
                                                env={**os.environ, "LLAMA_ARG_LOG_DISABLE": "1"})
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            while True:
                try:
                    if (await client.get(f"{url}/health")).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.1)
            print(f"llama-server ready in {time.monotonic() - t0:.1f}s (threads={args.threads})")
            await translate(client, url, "Hello.", "ru", 0.2)  # warm-up
            results: dict[str, object] = {}
            for src, dst in (("en", "ru"), ("ru", "en")):
                ttft: list[float] = []
                total: list[float] = []
                samples: list[tuple[str, str]] = []
                for p in phrases(f"{src}_us" if src == "en" else f"{src}_ru", args.n):
                    out, f, t = await translate(client, url, p, dst, 0.2)
                    ttft.append(f)
                    total.append(t)
                    samples.append((p, out))
                r = {"ttft_p50_ms": round(pct(ttft, 50) * 1000), "ttft_p95_ms": round(pct(ttft, 95) * 1000),
                     "last_p50_ms": round(pct(total, 50) * 1000), "last_p95_ms": round(pct(total, 95) * 1000)}
                results[f"{src}->{dst}"] = r
                print(f"  {src}->{dst}: {r}")
                for p, o in samples[:3]:
                    print(f"     {p[:70]!r}\n  -> {o[:70]!r}")
            from spike_claude import UTTS

            ttft, total = [], []
            for u in UTTS:
                _, f, t = await translate(client, url, u, "ru", 0.2)
                ttft.append(f)
                total.append(t)
            r = {"ttft_p50_ms": round(pct(ttft, 50) * 1000), "last_p50_ms": round(pct(total, 50) * 1000),
                 "last_p95_ms": round(pct(total, 95) * 1000)}
            results["conversational en->ru"] = r
            print(f"  conversational en->ru (20 short utterances): {r}")
            # stability on growing prefixes
            for temp in (() if args.skip_stability else (0.2, 0.7)):
                kept_all: list[float] = []
                heads = 0
                for src, dst in (("en", "ru"), ("ru", "en")):
                    for p in phrases(f"{src}_us" if src == "en" else f"{src}_ru", 6, seed=99):
                        words = p.split()
                        seq = []
                        for k in range(2, len(words) + 1):
                            out, _, _ = await translate(client, url, " ".join(words[:k]), dst, temp)
                            seq.append(out)
                        kept, hc = stability(seq)
                        kept_all.append(kept)
                        heads += hc
                print(f"  temperature={temp}: prefix kept={statistics.mean(kept_all):.3f}  "
                      f"head(3 words) changes={heads}")
                results[f"stability_t{temp}"] = {"kept": round(statistics.mean(kept_all), 3), "head_changes": heads}
            print(json.dumps(results, ensure_ascii=False))
    finally:
        proc.terminate()
        await proc.wait()


if __name__ == "__main__":
    asyncio.run(main())
