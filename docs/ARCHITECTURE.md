# Архитектура CallSubs

## 1. Обзор

```
                 ┌──────────────────────── core (asyncio, без GUI) ────────────────────────┐
PipeWire         │                                                                          │
 sink monitor ──►│ AudioCapture[incoming] ─► VAD+Segmenter ─► StreamingASR ─► Translator ─┐ │
 (их голос)      │                                                                         │ │
 mic source  ───►│ AudioCapture[outgoing] ─► VAD+Segmenter ─► StreamingASR ─► Translator ─┤ │
 (мой голос)     │                                                                         ▼ │
                 │                              SubtitleStore ─► EventBus ─► OverlayServer  │
                 │   ControlServer (unix socket) ◄── callsubs ctl / tray / hotkeys          │
                 └──────────────────────────────────────────────┬───────────────────────────┘
                                                                │ JSON lines (unix socket)
                                         ┌──────────────────────▼─────────────────────┐
                                         │ overlay (отдельный процесс)                  │
                                         │  backend: layershell (GTK4+gtk4-layer-shell) │
                                         │       или x11 (PySide6, xcb/XWayland)       │
                                         └─────────────────────────────────────────────┘
 Внешние сервисы (локальные процессы): llama-server (Hy-MT2), sherpa-onnx (in-proc),
 claude CLI (persistent stream-json), Anthropic API (https).
```

### Почему два процесса
- GUI-тулкит выбирается по окружению (GTK4 + layer-shell на Plasma/wlroots, Qt на X11/GNOME); в одном процессе нельзя смешать два тулкита с разными QPA/GDK бэкендами.
- Падение/зависание рендера не трогает аудио и ASR, и наоборот.
- Тот же протокол позже обслужит другие рендереры: GNOME Shell extension, виртуальную камеру (v1.1), веб-страницу для OBS.

## 2. Процессы и потоки

| Компонент | Где выполняется | Почему |
|---|---|---|
| `AudioCapture` | asyncio subprocess (`pw-record`/`parec`), чтение stdout | Нет нативных зависимостей, переживает перезапуск PipeWire |
| VAD (Silero, ONNX) | inline в asyncio (≈0.1 мс на 32 мс кадр) | Дёшево |
| `StreamingASR` | отдельный поток на дорожку (`ThreadPoolExecutor(1)`), C++ рантайм отпускает GIL | Изоляция дорожек, приоритет incoming |
| GPU ASR (NeMo) | отдельный процесс-воркер с батчем из двух потоков | Torch тяжёлый, не тащим в core |
| `Translator` | async HTTP / async subprocess IO | Ввод-вывод, не CPU |
| Overlay | отдельный процесс | см. §1 |
| Панель управления (`callsubs gui`) | отдельный Qt-процесс, запускает core как дочерний `python -m callsubs start --no-tray`, говорит с ним только через control.sock | Окно можно закрыть/упасть без остановки субтитров; core остаётся без GUI-импортов (docs/UI.md) |
| Окно трансляции (`overlay/x11_qt.py: BroadcastWindow`) | в процессе overlay: копирует окно-источник (`QScreen.grabWindow`) с частотой `fps` и рисует поверх субтитры дорожек из того же состояния, что и экранные окна | DL-51 |
| Вторая дорожка «тот же звук» | без своего захвата и ASR: события ASR первой дорожки копируются с `lane="outgoing"` в её переводчик | DL-51 |
| Озвучка (`dub.py`, `tts/`, `audio/routing.py`) | в core: очередь предложений на дорожку, синтез в своём потоке (под nice), воспроизведение `pacat`; перехват — временные модули pipewire-pulse; сторож `audio/guard.py` — отдельный процесс | docs/DUB.md |
| Вдумчивый перевод (`mt/refine.py`) | asyncio-задача в core, самый низкий приоритет у переводчика | DL-42 |
| Журнал сессии (`sessionlog.py`) | запись в core (текст JSONL, звук FLAC) | DL-43 |
| Чат разговора (`chat/`, окно) | отдельный Qt-процесс `python -m callsubs.chat`, клиент `chat.sock`; в core — только проекция `SubtitleStore` (`chatfeed.py`) и переводчик самопроверки моей речи | DL-98 |

Приоритет: если оба ASR-потока отстают, `outgoing` пропускает промежуточные декоды (только финальные), `incoming` — никогда.

## 3. Модель данных и события

```python
Lane = Literal["incoming", "outgoing"]

@dataclass
class Utterance:
    lane: Lane
    id: int                 # монотонный на дорожку
    started_at: float       # monotonic, сек
    src_lang: str           # "en"
    dst_lang: str           # "ru"
    src_text: str           # распознанный текст с последней паузы
    src_stable_len: int     # длина стабильного префикса (символы)
    dst_text: str           # текущий перевод
    is_final: bool          # True после паузы/принудительного разреза
    translator: str         # "local" | "claude-cli" | "claude-api" | "none"
    revision: int           # растёт при каждом изменении
```

Внутренние события (core EventBus, `asyncio.Queue`):
- `audio.frames(lane, pcm16k)` → VAD
- `vad.speech_start(lane, t)`, `vad.speech_end(lane, t)`
- `asr.partial(lane, utt_id, text, stable_len)`, `asr.final(lane, utt_id, text)`
- `mt.result(lane, utt_id, revision, text, final)`
- `subtitle.update(Utterance)`, `subtitle.clear(lane)`
- `control.*` (toggle_lane, preset_share, pause, quit, reload_style)
- `health.*` (backlog_ms, backend_error, backend_recovered)

## 4. Протокол core ↔ overlay

Unix socket `$XDG_RUNTIME_DIR/callsubs/overlay.sock`, JSON Lines, core — сервер, overlay — клиент (переподключение с экспоненциальной паузой до 2 с).

```jsonc
// core → overlay
{"t":"hello","v":1,"lanes":{"incoming":{...style...},"outgoing":{...}}}
{"t":"sub","lane":"incoming","id":42,"rev":7,"text":"Привет, как прошла...","src":"Hi, how was your","final":false,"unstable_from":18}
{"t":"sub","lane":"incoming","id":42,"rev":9,"text":"Привет, как прошли выходные?","src":"Hi, how was your weekend?","final":true,
 "prev":"предыдущая финальная фраза или null","untranslated":false,"label":null,   // prev/untranslated/label — расширение v1
 "max_lines":5,"refined":[[0,12]]}   // refined — диапазоны символов, уже переписанные вдумчивым переводом (DL-42)
 // "questions":[[a,b]] — вопросы (DL-68); "spans":[[a,b,"#RRGGBB"]] — цвет говорящего (DL-69), важнее questions и refined; смена внутри фразы — ещё одна метка (DL-74)
 // "first": id первой показанной фразы — к ней привязан «стабильный» размер окна (DL-83)
{"t":"sub","lane":"notice",...}       // дорожка notice: ход подготовки при старте (DL-44), размещается как incoming
{"t":"placement","lane":"incoming","monitor":"eDP","anchor":"bottom","margin_pct":8,
 "position":"free","x_pct":37.1,"y_pct":29.4}   // free — куда перетащили (DL-47)
{"t":"move_mode","on":true}           // окна принимают мышь и перетаскиваются
{"t":"broadcast","config":{"enabled":true,"window_class":"google-chrome","fps":20,…,"lanes":{"outgoing":{…style…}}}}
                                      // окно трансляции (DL-51); тот же конфиг приходит в hello.broadcast; в sub есть "scope"
{"t":"quit"}
{"t":"clear","lane":"incoming"}
{"t":"visibility","lane":"incoming","visible":false}
{"t":"placement","lane":"incoming","monitor":"DP-2","anchor":"bottom","margin_pct":8}
{"t":"style","lane":"outgoing","style":{...}}
{"t":"status","state":"ok|degraded|error","msg":"..."}
// overlay → core
{"t":"ready","backend":"layershell","monitors":[{"name":"DP-1","w":2560,"h":1440,"scale":1.0}]}
{"t":"error","msg":"..."}
{"t":"moved","lane":"incoming","monitor":"eDP","x_pct":37.1,"y_pct":29.4}   // окно отпустили после перетаскивания
{"t":"hotkey","action":"toggle_incoming"}                                   // macOS: горячая клавиша (их регистрирует оверлей по hello.hotkeys, DL-95)
{"t":"broadcast_closed"}              // пользователь закрыл окно трансляции
```

Overlay — «тупой» рендер: никакой логики сегментации/таймаутов, только отрисовка последнего состояния и затухание по `clear`. `rev` — монотонный счётчик на дорожку (не сбрасывается между высказываниями), поэтому запоздавший финал предыдущей фразы не считается устаревшим. Раскладка текста — `overlay/layout.py` (общая для бэкендов). Сокеты создаются с правами 0600 в каталоге 0700; второй экземпляр отказывается стартовать, «мёртвый» файл сокета удаляется.

**Чат разговора** (DL-98) — третий сокет `$XDG_RUNTIME_DIR/callsubs/chat.sock` (тот же класс сервера и те же права/токен), клиент — окно `callsubs.chat`. Протокол — в docstring `chatfeed.py`:

```jsonc
// core → chat
{"t":"chat_hello","v":1,"role":"me|their","lang":"ru","style":{…},"outgoing":true,"selfcheck":["auto","ru"],
 "capture":"heuristic|excluded","share":"off","shares":["off","subtitles","mirror","theirs"],
 "langs":{"mine":"ru","my_lang":"","their":"es-ar","dialogue":"en","native":false}}
{"t":"msg","id":"in:42","lane":"incoming","order":17,"at":1760870000.1,"end":null,"state":"typing|final|refined|merged",
 "text":"…","src":"…","sent":null,"untranslated":false,"parts":[[0,2,"Анна","#06D6A0"]],"questions":[[a,b]]}
{"t":"msg_remove","id":"out:7"}   {"t":"notice","text":"…"}   {"t":"chat_style","style":{…}}
{"t":"visibility","visible":false}   {"t":"placement","monitor":"HDMI-1"}   {"t":"quit"}
{"t":"share","mode":"off|subtitles|mirror|theirs"}   {"t":"langs","langs":{…}}   {"t":"raise"}
{"t":"follow","x":…,"y":…,"width":…,"height":…}      // копии собеседника: лечь ровно под моё окно
// chat → core
{"t":"chat_ready"}  {"t":"chat_closed"}  {"t":"chat_share","mode":"theirs"}
{"t":"chat_setting","key":"font_px|…|my_lang|their_lang|dialogue_lang|native","value":…}
{"t":"chat_moved","monitor":"eDP-1","x":…,"y":…,"width":…,"height":…}   // сохраняется
{"t":"chat_geom","x":…,"y":…,"width":…,"height":…}                     // на лету, для копии собеседника
```

**Копия для собеседника** (DL-99) — четвёртый сокет `chat-their.sock`, второй процесс того же окна с `--role their`: вторая `ChatFeed(role="their")` показывает его речь, переведённую на его язык (своя «самопроверка» дорожки 1 → `chat.their_lang`), справа как «Я», и мою — перевод дорожки 2 — слева; строки окна на его языке, без кнопок, мышь сквозь него. Окно лежит ровно под моим (`chat_geom` → `follow`): Windows/macOS исключают из захвата только моё, и демонстрация показывает его копию; на X11 копия лежит под всеми окнами (`_NET_WM_STATE_BELOW`), а окно трансляции (весь экран, без прожжённых субтитров — на время режима) рисует её поверх по заголовку `CallSubs · shared` из её собственной картинки композитора.

`id` — дорожка + номер высказывания, сообщение пересылается целиком при любом изменении (окно обновляет его на месте); `order` назначается при первом появлении и не меняется — ничего не прыгает. Для `outgoing` текст — самопроверка (моя речь → `chat.selfcheck_lang`, свой `LaneTranslator` на локальной модели или сервисе, вдумчивый проход — источник заданий `Refiner.extra` ниже обеих дорожек), `sent` — что получает собеседник. Окно группирует сообщения в реплики (`chat/model.py`). Языки разговора (DL-99): пока чат включён, `Config.lane_langs` берёт их из `[chat]` — подсказка распознавания меняется со следующей паузы (`SpeechPipeline.set_language`), переводчики — со следующего запроса (`LaneTranslator.set_langs`); речь на языке читающего показывается как есть. Пока чат включён, `SubtitleStore.chat_mode` скрывает дорожки оверлея, подсказки и строку подготовки, не трогая сохранённые `views`, — выключение возвращает ровно прежнее.

Управление — второй сокет `$XDG_RUNTIME_DIR/callsubs/control.sock`, команды JSON Lines `{"cmd":"toggle","lane":"incoming"}`; CLI `callsubs ctl toggle incoming` — тонкий клиент. Для панели: `status` (с `startup` — шаги подготовки, `refine`, `levels`/`speaking`, `session_log`), `history` (`since` — версия; куски истории дорожки с быстрым и уточнённым текстом), `reload` (перечитать config.toml, ответ `restart_needed`), `preview` (пример субтитров на 6 с). Сокеты удаляет только создавший их процесс (по inode): упавший второй экземпляр не ломает работающую сессию. На Windows (нет unix-сокетов в asyncio) вместо файла сокета — файл точки входа `{port, token}`: сервер слушает 127.0.0.1 на свободном порту, клиент первой строкой шлёт одноразовый токен сессии, без него соединение закрывается (`localsock.py`, DL-93).

## 5. Жизненный цикл высказывания

```
тишина ──speech_start──► ОТКРЫТО(id=n) ──partial*──► ... ──speech_end (пауза ≥ pause_ms)──► ФИНАЛ(id=n) ──► тишина
                              │                                                         ▲
                              └──── длина > max_utt_sec или > max_words ── разрез по пунктуации ─┘ (остаток → id=n+1)
```

1. VAD отмечает начало речи → `Segmenter` открывает `Utterance(id=n)`; ASR-стрим уже идёт непрерывно, сегментатор лишь помечает границы.
2. Каждый `asr.partial` обновляет `src_text`; `Translator` получает задание с дебаунсом (см. TRANSLATION §4), старые задания этой дорожки отменяются.
3. Пауза (VAD тишина ≥ `pause_ms`, по умолчанию 600 мс, **или** endpoint ASR) → `asr.final` → финальный перевод (в гибридном режиме — более качественным бэкендом) → `is_final=True`.
4. Финал переходит в историю дорожки (`Piece`: исходник, быстрый перевод, уточнённый); что из истории видно, решает режим показа (docs/UI.md §4). Через `fade_after_sec` тишины — `clear` (по умолчанию 0 — не гаснет, DL-40).
5. Вдумчивый перевод берёт самый старый неуточнённый блок законченных предложений, переводит его целиком с контекстом и заменяет быстрый текст (DL-42).

## 6. Бюджет задержки (incoming, CPU, локальный перевод)

| Этап | Цель | Комментарий |
|---|---|---|
| Захват (буфер pw-record) | 20–40 мс | `--latency=20ms` |
| Чанк ASR | 160–320 мс | Nemotron: chunk 160/320 мс, настраивается |
| Декод ASR | ≤ 60 мс на чанк | Иначе — растёт backlog |
| Дебаунс перевода | 250 мс (local) / 900 мс (claude) | только для промежуточных |
| Перевод Hy-MT2-1.8B Q4, 15–25 токенов | 150–400 мс CPU, < 80 мс GPU | prompt маленький, без системного промпта |
| Отрисовка | < 16 мс | |
| **Итого первый текст** | **≈ 0.8–1.3 с** от начала слова | |
| **Финал после паузы** | **pause_ms + перевод ≈ 0.8–1.0 с** | гибрид: + Claude 0.7–2.5 с на уточнение |

Метрики пишутся в `health` и выводятся `callsubs ctl stats` (p50/p95 по этапам).

## 7. Структура репозитория

```
callsubs/
  pyproject.toml            # uv, python 3.12
  src/callsubs/
    __main__.py, cli.py     # typer: start, gui, ctl, doctor, models, bench
    config.py               # pydantic-settings, TOML, валидация
    bus.py                  # EventBus, типы событий
    paths.py                # пути: XDG / %APPDATA% / Application Support (конфиг, модели, сокеты)
    localsock.py            # локальные сокеты: unix или 127.0.0.1 + токен (Windows)
    proc.py                 # дочерние процессы: без shell, без сирот (PDEATHSIG / job object)
    logs.py                 # structlog; текст речи только через logs.speech()
    models.lock.json        # закреплённые sha256 моделей и llama.cpp
    audio/capture.py        # PipeWire capture (pw-record | parec), автопереподключение
    audio/devices.py        # перечисление через pw-dump / pactl -f json
    audio/vad.py            # Silero VAD ONNX, гистерезис, гейт подачи в ASR
    audio/bleed.py          # фильтр «протечки» голоса собеседника в микрофон (AUDIO §5.3)
    asr/base.py             # протокол StreamingASR
    asr/sherpa_nemotron.py  # sherpa-onnx online + Nemotron 3.5
    asr/nemo_gpu.py         # NeMo-воркер (опционально, extra "gpu")
    asr/whisper_chunked.py  # faster-whisper fallback
    segment.py              # Segmenter: паузы, принудительные разрезы, стабильный префикс
    mt/base.py              # протокол Translator
    mt/llamacpp.py          # Hy-MT2 через llama-server (OpenAI-compatible)
    mt/claude_cli.py        # persistent `claude -p` stream-json
    mt/claude_api.py        # anthropic SDK, streaming
    mt/hybrid.py            # быстрые промежуточные + качественные финалы
    mt/glossary.py          # словарь терминов/имён
    mt/scheduler.py         # LaneTranslator: дебаунс, single-flight, стрим, кэш финала, гибрид, fallback
    mt/languages.py         # полные имена языков для промптов
    proc.py                 # запуск дочерних процессов (argv, PR_SET_PDEATHSIG)
    subtitles.py            # SubtitleStore: история дорожки, режимы показа, уточнённые диапазоны, затухание
    startup.py              # шаги подготовки при старте (ctl status + надпись на экране)
    sessionlog.py           # журнал сессии: transcript.jsonl + incoming.flac (по флагам)
    mt/refine.py            # вдумчивый перевод законченных предложений (второй проход)
    mt/providers.py         # сторонние сервисы: OpenAI-совместимый чат, DeepL, ключи (DL-49)
    overlay/windows.py      # список окон X11 и выбор окна-источника трансляции
    asr/http_api.py         # распознавание через OpenAI-совместимый /audio/transcriptions
    ipc.py                  # overlay/control сокеты
    health.py               # метрики, backlog, деградация
    tray.py                 # QSystemTrayIcon — отдельный процесс `python -m callsubs.tray`, ходит в control.sock
    hotkeys.py              # XDG GlobalShortcuts portal + fallback
    overlay/
      __main__.py           # выбор бэкенда
      protocol.py           # сообщения + OverlayClient (поток-читатель, переподключение ≤ 2 с)
      layout.py             # раскладка без GUI: перенос, max_lines, курсив хвоста, «…» слева
      layershell_gtk.py     # GTK4 + gtk4-layer-shell (PyGObject)
      x11_qt.py             # PySide6, xcb
    chatfeed.py             # чат разговора: проекция SubtitleStore в сообщения, самопроверка моей речи (DL-98)
    chat/                   # окно чата (Qt, свой процесс): model.py (реплики, без Qt), render.py, window.py
    gui/panel.py            # панель управления: свитчер, подготовка, текст сессии, настройки, трей
    gui/core.py             # процесс core глазами панели (без Qt): старт, пауза «в тепле», остановка
    gui/widgets.py, gui/i18n.py, gui/providers_page.py, gui/x11.py
    doctor.py
    models.py               # реестр моделей, загрузка, sha256
  scripts/install-system-deps.sh
  packaging/callsubs.desktop
  tests/ (unit, integration с WAV-фикстурами, bench)
```
