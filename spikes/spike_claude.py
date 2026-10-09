"""Spike 4: persistent `claude -p` stream-json process as a translator.

Starts ONE claude process (official CLI, user's own login — the app never reads tokens),
sends 20 utterances as stream-json user messages, measures time to first text delta and
to the `result` event for each.

Usage: uv run python spikes/spike_claude.py [--model haiku] [--n 20]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time

SYSTEM = (
    "You are a real-time subtitle translator for a live voice call. Translate the user's utterance "
    "from English to Russian. Output ONLY the translation, no quotes, no notes. Keep it natural and "
    "spoken, preserve names, numbers and tone. If the input is an unfinished fragment, translate it "
    "as a fragment without completing it."
)

UTTS = [
    "Hi, how was your weekend?",
    "We went hiking in the mountains, it was amazing.",
    "So, about the release, I think we need two more weeks.",
    "The main problem is the database migration.",
    "Can you share your screen for a second?",
    "I can't hear you very well, could you repeat that?",
    "Let's schedule a follow-up meeting on Thursday.",
    "Our customers in Germany asked for a Russian localization.",
    "Honestly, I'm not sure that's going to work",
    "but we can try it and see what happens.",
    "What's your opinion on the new design?",
    "The deadline is the end of the month, right?",
    "I'll send you the document after the call.",
    "Sorry, my internet connection is a bit unstable today.",
    "Do you have any questions so far?",
    "We should probably talk to Anna about the budget.",
    "That makes sense, thank you for explaining.",
    "Okay, so the next step is",
    "testing everything on the staging server.",
    "Great, talk to you tomorrow then. Bye!",
]


def cmd(model: str) -> list[str]:
    return [
        "claude", "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--model", model,
        "--tools", "",
        "--no-session-persistence",
        "--safe-mode",
        "--strict-mcp-config",
        "--system-prompt", SYSTEM,
    ]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    cwd = tempfile.mkdtemp(prefix="callsubs-claude-")
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *cmd(args.model), cwd=cwd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, limit=1 << 22,
    )
    assert proc.stdin and proc.stdout
    first_l: list[float] = []
    last_l: list[float] = []
    context: list[tuple[str, str]] = []
    for i, utt in enumerate(UTTS[: args.n]):
        ctx = "".join(f"{s} => {d}\n" for s, d in context[-2:])
        content = (f"<context>\n{ctx}</context>\n" if ctx else "") + f"<utt>{utt}</utt>"
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        ts = time.monotonic()
        proc.stdin.write((json.dumps(msg) + "\n").encode())
        await proc.stdin.drain()
        first = -1.0
        text: list[str] = []
        final = ""
        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), 60)
            if not line:
                err = await proc.stderr.read() if proc.stderr else b""
                sys.exit(f"claude exited: {err.decode()[:400]}")
            ev = json.loads(line)
            if ev.get("type") == "stream_event":
                e = ev["event"]
                if e.get("type") == "content_block_delta" and e["delta"].get("type") == "text_delta":
                    if first < 0:
                        first = time.monotonic() - ts
                    text.append(e["delta"]["text"])
            elif ev.get("type") == "result":
                final = ev.get("result") or "".join(text)
                break
        last = time.monotonic() - ts
        if i == 0:
            print(f"  (first request includes process start: {time.monotonic() - t0:.2f}s total)")
        else:
            first_l.append(first)
            last_l.append(last)
        context.append((utt, final))
        print(f"  {i:2d} first={first:5.2f}s last={last:5.2f}s  {utt[:40]!r} -> {final[:50]!r}")
    proc.stdin.close()
    await proc.wait()
    q = statistics.quantiles
    print(json.dumps({
        "first_p50_s": round(statistics.median(first_l), 2), "first_p95_s": round(q(first_l, n=20)[18], 2),
        "last_p50_s": round(statistics.median(last_l), 2), "last_p95_s": round(q(last_l, n=20)[18], 2),
    }))


if __name__ == "__main__":
    asyncio.run(main())
