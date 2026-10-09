# Технические решения (ADR)

Состояние на октябрь 2026. Каждое решение сопровождается альтернативами и условием пересмотра. Пункты с пометкой **[проверить в Фазе 0]** — места, где реальное поведение библиотеки надо подтвердить запуском до основной реализации.

---

## ADR-1. Язык и каркас: Python 3.12 + asyncio, uv

- **Решение:** Python 3.12, `uv` для окружения, `typer` для CLI, `pydantic-settings` для конфига, `structlog` для логов.
- **Почему:** все нужные рантаймы (sherpa-onnx, NeMo, faster-whisper, onnxruntime, PyGObject, PySide6) имеют Python-биндинги; тяжёлые вычисления — в нативном коде, GIL не узкое место. Автор — Python/бэкенд-разработчик.
- **Альтернативы:** Rust (+меньше задержка и ресурсов, −медленнее разработка, хуже экосистема NeMo); C++.
- **Пересмотреть:** если профилирование покажет, что Python-обвязка даёт > 50 мс задержки.

## ADR-2. Захват звука: PipeWire через `pw-record`/`parec` в подпроцессах

- **Решение:** входящий поток — монитор устройства вывода по умолчанию (`@DEFAULT_MONITOR@`), исходящий — источник по умолчанию (`@DEFAULT_SOURCE@`). Читаем сырой `s16le 16 kHz mono` из stdout подпроцесса. Основной инструмент — `parec` (pipewire-pulse, стабильные имена `@DEFAULT_…@`), запасной — `pw-record` с `stream.capture.sink=true`.
- **Почему:** пассивный «отвод» не вмешивается в звонок (задержка звонка = 0), не требует root и модулей ядра, работает со всеми мессенджерами; формулировка «перехватить до того, как звук выйдет из колонок» реализуется как параллельное чтение того же потока — для субтитров задерживать звук не нужно.
- **Опция:** захват выхода конкретного приложения (только звонок, без уведомлений/музыки) — через `pw-record --target <node.serial приложения>`; выбор приложения в лаунчере.
- **Альтернативы:** виртуальный sink/source через `libpipewire-module-filter-chain` или `module-null-sink` (нужно, когда звук надо **менять**: v2 — синтез голоса в виртуальный микрофон); прямые биндинги (`pipewire-python`, `sounddevice`/PortAudio — монитор sink в PortAudio виден не везде).
- **Подробности:** AUDIO.md.

## ADR-3. Распознавание речи: Nemotron 3.5 ASR Streaming 0.6B

- **Решение:** основной ASR — `nvidia/nemotron-3.5-asr-streaming-0.6b` (вышла в июне 2026): кэш-ориентированный стриминговый FastConformer-RNNT, ~40 локалей, язык задаётся явно (у нас язык известен заранее), задержка чанка настраивается 80–1120 мс.
  - **CPU (по умолчанию):** sherpa-onnx (онлайн-распознаватель) с INT8 ONNX-экспортом. Есть рабочий прецедент: десктоп-приложение OpenWhispr гоняет Nemotron 3.5 INT8 (~650 МБ) на CPU через sherpa-onnx в реальном времени; важно — нужен sherpa-onnx ≥ 1.13.4, на старых версиях модель распознаёт плохо без явной ошибки. **Проверено в Фазе 0:** язык — `stream.set_option("language", …)`; две дорожки на Ryzen 9 5900HX под фоновой нагрузкой держит только вариант с чанком 320 мс (RTF 0.45/0.45), 160 мс — нет (0.80/0.65); см. DECISIONS_LOG DL-1…DL-5.
  - **GPU (NVIDIA):** NeMo в отдельном процессе-воркере, оба потока в одном батче.
- **Fallback:** `faster-whisper` (`large-v3-turbo`, int8) в режиме «VAD-чанки + локальное согласование» — для языков вне списка Nemotron или если ONNX-путь не заработал.
- **Почему не другие:**
  - Moonshine Streaming — отличная задержка, но стриминговые модели английские (остальные языки — под отдельной лицензией) → не подходит для `ru` на исходящей дорожке.
  - Parakeet-unified-en / Nemotron Speech EN — только английский; можно использовать как ускоренный вариант для `incoming` при `their=en` (опция `asr.incoming_model=parakeet-en`).
  - Qwen3-ASR (0.6B/1.7B, Apache-2.0) — высокая точность, но офлайн-архитектура: стриминг только через перекрывающиеся окна → выше задержка и нагрузка. Кандидат в «финальный перезапуск» высказывания для качества (v1.1).
  - Whisper в любом виде — не стриминговый по природе (окно 30 с), задержка и «галлюцинации» на тишине.
- **Лицензия:** Nemotron распространяется по открытой лицензии NVIDIA (OpenMDW 1.1 по карточке модели) — для личного использования проблем нет; при распространении приложения модели не бандлим, а скачиваем у пользователя.
- **Пересмотреть:** при выходе стриминговой мультиязычной модели с лучшим WER на `ru`.

## ADR-4. VAD и сегментация: Silero VAD + endpoint ASR

- **Решение:** Silero VAD (ONNX, 32 мс кадры) определяет начало/конец речи; пауза = тишина ≥ `pause_ms` (600 мс). Endpoint-детектор sherpa-onnx (правила по длительности тишины) используется как второй сигнал; финал — по первому сработавшему.
- **Почему:** «всё с последней паузы» — это ровно сегментация по VAD; отдельный VAD надёжнее endpoint’а RNNT на фоне шумов звонка.

## ADR-5. Перевод: подключаемые бэкенды, по умолчанию `auto` (= гибрид, если доступен Claude)

| Бэкенд | Модель | Где | Задержка (короткая фраза) | Цена | Роль |
|---|---|---|---|---|---|
| `local` | Tencent **Hy-MT2-1.8B** (GGUF Q4_K_M) через `llama-server` | локально CPU/GPU | 150–400 мс CPU | бесплатно | быстрые промежуточные + финалы без Claude |
| `local` (качество) | Hy-MT2-7B GGUF | локально GPU ≥ 8 ГБ | 100–300 мс GPU | бесплатно | если есть GPU |
| `claude-cli` | Claude Haiku через `claude -p` (persistent stream-json) | облако, сессия подписки | 0.7–2.5 с | в лимитах подписки | финалы с контекстом разговора |
| `claude-api` | Claude Haiku через Anthropic API, streaming | облако, ключ API | 0.4–1.2 с | токены / ежемесячные API-кредиты Max | финалы, самый быстрый Claude-путь |
| `hybrid` | `local` для промежуточных + Claude для финалов | — | — | — | **по умолчанию при наличии Claude** |

- **Почему Hy-MT2-1.8B:** специализированная MT-модель (май 2026), 33 языка включая `ru`, `en`, `uk`, `es`, Apache-2.0, официальные GGUF-сборки для llama.cpp вплоть до 2-бит/1.25-бит; по отчёту авторов 1.8B обходит коммерческие API Microsoft/Doubao. Маленький размер = низкая задержка на CPU — ключевое для субтитров.
- **Альтернативы:** TranslateGemma (Gemma 3, 55 языковых пар, тоже открытая) — запасной `local`-вариант с тем же интерфейсом OpenAI-compatible; NLLB-200 (CTranslate2) — очень быстро, но качество разговорной речи хуже и лицензия CC-BY-NC; Hunyuan-MT-7B (предыдущее поколение).
- **Claude и политика подписки:** OAuth-токены Free/Pro/Max предназначены для обычного использования Claude Code и родных приложений Anthropic; сторонним разработчикам запрещено предлагать вход через Claude.ai или пропускать чужие запросы через подписку. Личные скрипты на своём компьютере, вызывающие `claude -p`, — разрешённый личный сценарий; по состоянию на 7 октября 2026 `claude -p` и Agent SDK расходуют обычные лимиты подписки, а Max и Team дополнительно включают ежемесячные API-кредиты, которые покрывают и API, и `claude -p`. Поэтому: приложение **не** читает OAuth-токены и не ходит в API от имени подписки — только вызывает официальный `claude` CLI пользователя (`claude-cli`) или использует API-ключ (`claude-api`). Если CallSubs когда-либо распространяется для других — только `claude-api` с ключом пользователя.
- **Подробности:** TRANSLATION.md.

## ADR-6. Оверлей: отдельный процесс, два рендер-бэкенда

| Окружение | Бэкенд | Механизм |
|---|---|---|
| KDE Plasma 6 Wayland, Sway, Hyprland, niri, labwc, Wayfire, river | `layershell` | GTK4 + `gtk4-layer-shell` (PyGObject), слой `OVERLAY`, пустой input region, `keyboard_mode=NONE` |
| X11 (любой WM), GNOME на X11 | `x11` | PySide6 (xcb): `FramelessWindowHint | WindowStaysOnTopHint | Tool | WindowTransparentForInput | WindowDoesNotAcceptFocus`, `WA_TranslucentBackground` |
| GNOME Wayland | `x11` через XWayland (`QT_QPA_PLATFORM=xcb`) | Mutter не реализует wlr-layer-shell и не планирует; XWayland-окно с `_NET_WM_STATE_ABOVE` — рабочий компромисс. Поверх полноэкранных окон на XWayland — не проверено (машина разработки — GNOME X11), остаётся в ручном чек-листе. v1.1 — GNOME Shell extension как третий рендерер того же протокола |

- **Почему не Qt + LayerShellQt:** у PySide6 нет готовых биндингов LayerShellQt; GTK4 + gtk4-layer-shell — проверенный путь из Python (требует `LD_PRELOAD=libgtk4-layer-shell.so` до импорта Gtk — делаем re-exec в `overlay/__main__.py`).
- **Почему не Electron/Tauri:** лишний рантайм, прозрачные click-through окна на Wayland так же упираются в layer-shell.

## ADR-7. Горячие клавиши: XDG GlobalShortcuts portal + команды для системных сочетаний

- **Решение:** при поддержке портала (`org.freedesktop.portal.GlobalShortcuts` — KDE, Hyprland, свежий GNOME) регистрируем сочетания через `dbus-fast`. Всегда доступен `callsubs ctl …` — `doctor` печатает готовые команды для привязки к системным горячим клавишам, если портала нет. На X11 — дополнительно `XGrabKey` через `python-xlib`.
- **Почему:** на Wayland приложение не может глобально слушать клавиатуру.

## ADR-8. Конфиг и данные

- `~/.config/callsubs/config.toml` (XDG), модели в `~/.local/share/callsubs/models/`, сокеты в `$XDG_RUNTIME_DIR/callsubs/`. Транскрипты — только при `save_transcript=true`, в `~/.local/share/callsubs/transcripts/` в JSONL.

## Источники

- NVIDIA Nemotron 3.5 ASR Streaming 0.6B — карточка модели: https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- OpenWhispr, Nemotron на CPU через sherpa-onnx: https://openwhispr.com/blog/local-streaming-speech-to-text
- Обзор Nemotron 3.5 (готовые локали, чанки): https://wavect.io/blog/nvidia-nemotron-3-5-asr-production-review/
- Moonshine Streaming: https://paperswithcode.co/paper/83049 , https://hyper.ai/en/stories/56de0ef29dd7fafae74740a82a2b0f51
- Tencent Hy-MT2-1.8B: https://huggingface.co/tencent/Hy-MT2-1.8B , отчёт: https://arxiv.org/pdf/2605.22064
- TranslateGemma: https://arxiv.org/pdf/2601.09012
- Claude Code: legal and compliance: https://code.claude.com/docs/en/legal-and-compliance.md
- Agent SDK / `claude -p` и план: https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan
- Mutter без wlr-layer-shell: https://github.com/brndnmtthws/conky/wiki/Configuration
- PipeWire примеры (виртуальные устройства, echo-cancel): https://wiki.archlinux.org/title/PipeWire/Examples
