"""Start-up progress (DL-44): what the machine is preparing before the first subtitles.

Steps: translator (llama-server loads its model and warms up — in parallel with the rest),
speech recognition model, its warm-up, sound capture. The state is reported by ``ctl status``
(the control panel shows it) and, while starting, as a small notice on screen where the
subtitles will appear. The notice disappears a few seconds after everything is ready or as
soon as the first subtitle is shown.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

STEPS: tuple[tuple[str, str, str], ...] = (
    ("translator", "Перевод: загрузка модели", "Translator: loading the model"),
    ("asr", "Распознавание речи: загрузка модели", "Speech recognition: loading the model"),
    ("asr_warmup", "Распознавание речи: прогрев", "Speech recognition: warming up"),
    ("dub", "Озвучка: перехват звука и голос", "Dubbing: sound interception and voice"),
    ("capture", "Захват звука", "Sound capture"),
)
WARNINGS = {
    "battery": ("Работа от батареи: всё медленнее — подключите зарядку",
                "On battery: everything is slower — plug in the charger"),
}
NOTICE_HOLD_SEC = 4.0


@dataclass
class Step:
    id: str
    label: str
    state: str = "pending"  # pending | running | done | skipped | error
    detail: str = ""
    t0: float | None = None
    ms: float | None = None


class Startup:
    def __init__(self, notice: Callable[[str | None], None] | None, mine: str = "en",
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.notice = notice
        self.ru = mine in ("ru", "uk", "be")
        self.clock = clock
        self.t0 = clock()
        self.steps = {sid: Step(sid, ru if self.ru else en) for sid, ru, en in STEPS}
        self.phase = "starting"  # starting | ready | error
        self.ready_at: float | None = None
        self.first_text: float | None = None
        self.warnings: list[str] = []
        self._shown: str | None = None

    # ---------------------------------------------------------------- transitions

    def begin(self, sid: str, detail: str = "") -> None:
        st = self.steps[sid]
        if st.state in ("pending", "error"):
            st.state, st.t0 = "running", self.clock()
        if detail:
            st.detail = detail
        self._update()

    def done(self, sid: str) -> None:
        st = self.steps[sid]
        if st.state in ("done", "skipped"):
            return
        now = self.clock()
        st.ms = round((now - (st.t0 if st.t0 is not None else now)) * 1000)
        st.state = "done"
        self._update()

    def skip(self, sid: str) -> None:
        self.steps[sid].state = "skipped"
        self._update()

    def fail(self, sid: str, msg: str) -> None:
        st = self.steps[sid]
        st.state, st.detail = "error", msg[:200]
        self._update()

    def warn(self, code: str) -> None:
        ru, en = WARNINGS.get(code, (code, code))
        msg = ru if self.ru else en
        if msg not in self.warnings:
            self.warnings.append(msg)

    def ready(self) -> None:
        self.phase = "ready"
        self.ready_at = self.clock()
        self._update()

    def text_shown(self) -> None:
        self.first_text = self.clock()
        self._set_notice(None)

    def tick(self) -> None:
        if self.phase == "ready" and self._shown is not None and self.ready_at is not None \
                and self.steps["translator"].state != "running" \
                and self.clock() - self.ready_at >= NOTICE_HOLD_SEC:
            self._set_notice(None)

    def total_ms(self) -> int:
        end = self.ready_at if self.ready_at is not None else self.clock()
        return round((end - self.t0) * 1000)

    # ---------------------------------------------------------------- reporting

    def _active(self) -> list[Step]:
        return [s for s in self.steps.values() if s.state not in ("skipped",)]

    def _update(self) -> None:
        if self.first_text is not None:
            return
        steps = self._active()
        n_done = sum(s.state == "done" for s in steps)
        if self.phase != "ready":
            running = [s for s in steps if s.state == "running" and s.id != "translator"] or \
                [s for s in steps if s.state == "running"]
            cur = running[0].label if running else ("Подготовка" if self.ru else "Preparing")
            self._set_notice(f"CallSubs · {cur}… ({n_done}/{len(steps)})")
        elif self.steps["translator"].state == "running":
            self._set_notice("CallSubs · слушаю, перевод ещё загружается…" if self.ru
                             else "CallSubs · listening, the translator is still loading…")
        elif self.steps["translator"].state == "error":
            self._set_notice("CallSubs · слушаю, перевод недоступен — показываю оригинал" if self.ru
                             else "CallSubs · listening, translation unavailable — showing the original")
        else:
            self._set_notice("CallSubs · готово, слушаю" if self.ru else "CallSubs · ready, listening")

    def _set_notice(self, text: str | None) -> None:
        if text == self._shown:
            return
        self._shown = text
        if self.notice is not None:
            self.notice(text)

    def state(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "elapsed_ms": self.total_ms(),
            "first_text": self.first_text is not None,
            "steps": [{"id": s.id, "label": s.label, "state": s.state, "detail": s.detail, "ms": s.ms}
                      for s in self.steps.values()],
            "warnings": list(self.warnings),
            "notice": self._shown,
        }
