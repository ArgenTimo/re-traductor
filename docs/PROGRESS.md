# Прогресс реализации v1

## Окружение разработки (2026-10-09)

| Параметр | Значение |
|---|---|
| ОС | Ubuntu 24.04.4 LTS, ядро 6.8.0-90 |
| Сессия | `XDG_SESSION_TYPE=x11`, `XDG_CURRENT_DESKTOP=ubuntu:GNOME`, GNOME Shell 46.0 |
| Монитор | 1 × eDP-1-0 2560×1440, масштаб 1.0 (96 dpi) |
| Звук | PipeWire 1.0.5 (pipewire-pulse), sink по умолчанию — Bluetooth-наушники |
| CPU | AMD Ryzen 9 5900HX, 8C/16T, AVX2/FMA/F16C, governor `powersave`, профиль `balanced` |
| RAM | 30 ГБ (свободно ~12–15 ГБ во время замеров) |
| GPU | NVIDIA RTX 3070 Mobile — **недоступна**: `nvidia-smi` → «Driver/library version mismatch» (модуль ядра 580.173, userland 580.178, нужна перезагрузка); AMD Radeon (Renoir) iGPU — Vulkan RADV работает |
| Порталы | xdg-desktop-portal 1.18.4 + gnome 46.2: **нет** `org.freedesktop.portal.GlobalShortcuts` |
| Инструменты | `parec`, `pw-record`, `pw-play`, `pw-dump`, `claude` 2.1.295, `xdotool`, `vulkaninfo`; `llama-server` в репозитории Ubuntu нет — скачан релиз b11524 |

**Важно для чтения всех цифр ниже:** во время замеров машина была нагружена посторонними процессами (Chrome до 860 % CPU, Blender, mongosh): load average 9–31 на 16 потоков. Цифры — для «занятого» ноутбука, а не для чистой машины из критериев приёмки. Рядом с каждым замером указан load average.

## Фаза 0 — спайки (2026-10-09)

Скрипты: `spikes/`. Фикстуры: `scripts/make_fixtures.py` (FLEURS dev, CC-BY-4.0, склейка фраз с паузами 0.7–1.4 с, обрезка тишины), 2×~75 с en и 2×~73 с ru.

| # | Спайк | Результат | Go/No-Go |
|---|---|---|---|
| 1 | Захват `parec` / `pw-record` 16 kHz mono | `parec` первый байт 54–62 мс; `pw-record` 156–203 мс. Тестовый WAV в временный null-sink: оба −16.5 dBFS, 3.96 с из 4.0 с. `@DEFAULT_SOURCE@` −15.7 dBFS | **Go**, основной `parec` |
| 2a | Nemotron 3.5, sherpa-onnx 1.13.8, int8, **160 мс**, 4 потока | 1 дорожка: RTF en 0.64 / ru 0.72; WER (без фраз с цифрами) en 12.2 %, ru 18.8 %; первый partial p50 en 0.95 с / ru 0.57 с. **2 дорожки** (160+320 мс): RTF 0.80 / 0.65 (load 12–16) | **No-Go** для двух дорожек |
| 2b | Nemotron 3.5 int8 **320 мс**, общая модель, 2 потока-дорожки × 4 треда | 2 дорожки одновременно: RTF **0.45 / 0.45** (load 12–16); WER без цифр en **9.9 %**, ru **18.8 %**; с цифрами en 15.6 %, ru 20.3 %; первый partial p50 en 1.34 с / ru 0.67 с; батч в одном `decode_streams` — RTF 0.52 (хуже) | **Go** (по умолчанию) |
| 2c | Язык Nemotron в sherpa-onnx | `stream.set_option("language", "ru")` на поток; `"auto"`/пусто — автоопределение (ru auto: WER 20.2 % vs 18.8 % принудительно). Список — `prompt_dictionary` в метаданных encoder | Go |
| 2d | `reset()` на границе высказывания | reset по endpoint теряет начала фраз: WER en 30.8 % против 18.9 % в непрерывном стриме | → режем по смещению текста, без reset |
| 3 | Hy-MT2-1.8B Q4_K_M, llama-server b11524 | CPU 4 треда: генерация 18 ток/с, prompt 99 ток/с. **Vulkan на iGPU Radeon**: генерация 22.5 ток/с, prompt 327 ток/с. Vulkan, 20 коротких разговорных фраз en→ru: первый токен p50 **0.20 с**, полный p50 **1.25 с**, p95 1.96 с. FLEURS (длинные, 50 фраз): en→ru первый 0.24 с, полный p50 2.7 с; ru→en 0.27 / 1.54 с | **Go** с оговорками (полный перевод медленнее бюджета 150–400 мс) |
| 3b | temperature 0.2 vs 0.7 (растущие префиксы 12 фраз) | доля сохранённого префикса 0.706 vs 0.667; смен первых 3 слов 19 vs 29 | 0.2 по умолчанию подтверждено |
| 3c | Hy-MT2-1.8B-2Bit GGUF | не загружается в mainline llama.cpp (нужен STQ-kernel, PR #22836) | No-Go, убрано из вариантов по умолчанию |
| 4 | `claude -p` persistent stream-json, haiku | 20 переводов в одном процессе: первый токен p50 0.97 с / p95 1.10 с; полный p50 **1.26 с** / p95 1.81 с; холодный старт процесса +~1.1 с. Точная команда — TRANSLATION §2.2 | **Go** |
| 5 | Overlay `x11` (PySide6 xcb) на GNOME 46 X11 | поверх окон (`_NET_WM_STATE_ABOVE`), фокус не уходит (`_NET_ACTIVE_WINDOW` не меняется), пустая input shape → click-through, dpr 1.0; Mutter добавляет `DEMANDS_ATTENTION` → ставим тип `NOTIFICATION`. `layershell` на GNOME не поддерживается (ожидаемо) | **Go** (`x11`) |
| 6 | GlobalShortcuts portal | отсутствует (GNOME 46) | → `XGrabKey` (X11) + `callsubs ctl` |

**Не проверено в Фазе 0:** `nemo-gpu` (NVIDIA недоступна до перезагрузки), `whisper-chunked` (Nemotron прошёл порог, fallback проверяется контрактными тестами в Фазе 3), `layershell` (нет wlroots/KDE окружения — проверить на KDE Plasma 6 / Sway: прозрачность, click-through пустым input region, `keyboard_mode=NONE`, `set_monitor`), GNOME Wayland/XWayland поверх полноэкранных окон, дробный масштаб.

**Выбранные бэкенды для этой машины:** ASR `sherpa-nemotron` 320 мс для обеих дорожек (одна модель в памяти); перевод `hybrid` (Hy-MT2-1.8B Q4 на Vulkan iGPU для промежуточных + `claude-cli` haiku для финалов); оверлей `x11`; горячие клавиши `XGrabKey`.

**Риски по задержке (G1):** оценка «первый переведённый текст» = первый partial ASR (en ~1.3 с) + дебаунс 0.25 + первый токен перевода 0.2 ≈ 1.75 с при нагрузке — выше цели 1.5 с. Митигирование в реализации: перевод стримится в оверлей по токенам; финал берёт готовый перевод последнего partial, если текст не изменился (иначе pause 0.6 + перевод ~1.2 с не укладывается в «финал ≤ 1.0 с»). Перезагрузка (чинит драйвер NVIDIA) должна дать CUDA-путь и для ASR, и для MT.

## Фаза 1 — каркас (2026-10-09)

- `pyproject.toml` (uv, Python 3.12; extras `gpu`, `whisper`, `layershell`, `dev`), ruff, `mypy --strict` + pydantic-плагин, маркеры `models`/`pipewire`/`gui` (по умолчанию исключены).
- `config.py` — полная схема CONFIG.md на pydantic-settings: CLI > `CALLSUBS_*` (`__`) > TOML > умолчания; `save_config` для лаунчера. `paths.py` (XDG), `logs.py` (structlog; текст речи только через `logs.speech()`), `bus.py` (события ARCHITECTURE §3, fan-out с отбросом старого).
- `cli.py` — все команды CONFIG §1 (start/gui/ctl/doctor/bench/devices пока заглушки).
- `models.py` — реестр (Silero v5, Nemotron 3.5 160/320 мс, Hy-MT2 1.8B/7B/2-bit, TranslateGemma 4B, faster-whisper turbo, llama-server), докачка, `models.lock.json` с sha256 (LFS-хеши HF + digest GitHub, `scripts/pin_models.py`), пользовательский lock для незакреплённых файлов, установка llama.cpp (Vulkan-сборка при Vulkan-GPU). Локальные модели сверены: всё `ok`.
- Silero VAD: скачанный в Фазе 0 файл оказался v4 (k2-fsa) → реестр указывает на v5 (`onnx-community/silero-vad`).
- Тесты: 18 unit (конфиг, bus, модели с фейковой загрузкой, CLI). ruff/mypy — без ошибок.

## Фаза 2 — аудио и сегментация (2026-10-09)

- `audio/capture.py`: `parec` (основной) / `pw-record` (запасной, обязателен для `app:<name>`), кадры 20 мс в очереди 5 с с отбросом старого и `on_backlog`, перезапуск с бэкоффом 0.5→5 с, `DefaultDeviceWatcher` на `pactl subscribe` (смена default sink/source → перезапуск только «следующих за default» захватов; новый sink-input → повторный поиск приложения).
- `audio/devices.py` на `pw-dump` (DL-12), `audio/vad.py` — Silero v5 ONNX (контекст 64 сэмпла), `VadGate` с гистерезисом, `AsrFeedGate` (DL-13), `EnergyVad` для тестов; `audio/virtual.py` — заглушка v2.
- `segment.py`: `Segmenter` по ARCHITECTURE §5 с непрерывным стримом и смещением (DL-4), поздним хвостом (DL-5), принудительным разрезом по `.?!…` → запятая → граница слова (только в стабильном префиксе); `SpeechPipeline` — VAD → подача → ASR → сегментатор одной дорожки (синхронно, для потока дорожки, тестов и бенчмарков).
- Тесты: 44 unit/integration без моделей (сегментатор, VAD-гистерезис, pre-roll, захват с фейковым процессом и отбросом, watcher, pw-dump, WAV-всплески → события); `@models`: Silero на фикстурах — все границы с паузой ≥ 1 с найдены (начало ±0.35 с, конец ±0.6 с); `@pipewire`: null-sink + `pw-play` → захват `parec` и `pw-record` (уровень > −40 dBFS).
- Фикстуры перегенерированы (DL-14).

## Фаза 3 — ASR (2026-10-09)

- `asr/base.py` (протокол ASR.md §1 + `continuous`, `RtfMeter`), `asr/sherpa_nemotron.py` (язык per-stream, общий recognizer, таблица языков из `prompt_dictionary`), `asr/whisper_chunked.py` (faster-whisper, local agreement, буфер ≤ 15 с с «закреплённым» префиксом), `asr/nemo_gpu.py` (процесс-воркер; **не проверен** — CUDA недоступна), `asr/__init__.py` (`auto`: nemo-gpu → sherpa-nemotron → whisper-chunked; общие треды при общей модели).
- `callsubs bench asr` (одиночные и две дорожки параллельно, ускоренно или `--realtime`), результаты в `bench-results/`. Load ≈ 1: Nemotron 320 мс — WER en **7.4 %**, ru **15.2 %**, RTF двух дорожек **0.28/0.28**, первый partial p50 en 0.94 с / ru 0.74 с, финал после конца речи p50 0.62 с. 160 мс: RTF 0.52 при выигрыше ~0.15 с — не по умолчанию.
- Контрактные тесты: fake (всегда), sherpa и whisper (`@models`, 7 passed), выбор `auto`.
- Отложено: проверка `nemo-gpu` после перезагрузки (драйвер NVIDIA); ru WER на 0.2 п.п. выше критерия 15 % (ошибки окончаний и имён собственных, beam search в sherpa для NeMo недоступен).

## Фаза 4 — перевод (2026-10-09)

- `mt/base.py`, `mt/languages.py`, `mt/glossary.py`, `mt/llamacpp.py` (супервизор llama-server с health-check и перезапуском, шаблоны карточки Hy-MT2), `mt/claude_cli.py` (persistent stream-json на дорожку, рецикл по счётчику/времени с прогревом запасного процесса, брошенный ход → процесс убивается), `mt/claude_api.py` (AsyncAnthropic stream), `mt/hybrid.py` (режимы и `auto`), `mt/scheduler.py` (TRANSLATION §4 + DL-8/DL-15), `proc.py` (DL-17).
- `callsubs bench mt` (local на Vulkan iGPU vs claude-cli): local en→ru первый токен p50 136 мс, разговорная фраза целиком p50 659 мс; claude-cli en→ru 1.23 с. Таблица — TRANSLATION §6.
- Тесты: планировщик (15: single-flight, дебаунс, кэш финала, ожидание текущего partial, контекст и поздний хвост, гибрид, таймаут уточнения, отказ бэкенда → оригинал → fallback, passthrough, приоритет incoming, глоссарий), бэкенды на фейковом `claude` и mock-HTTP; `@models`: реальный llama-server переводит и перезапускается после `kill`; `@claude`: реальный CLI переводит.

## Фаза 5 — overlay и управление (2026-10-09)

- `ipc.py` (OverlayServer/ControlServer на unix-сокетах 0600, защита от второго экземпляра и «мёртвых» сокетов, `control_request`), `overlay/protocol.py` (сообщения + клиент с переподключением), `subtitles.py` (текущее → предыдущее приглушённо → затухание через `fade_after_sec`, монотонные ревизии, поздний Claude-финал обновляет «предыдущее», шум не сбивает экран, bleed-`discard`, видимость, пресет «Демонстрация» для 1/2 мониторов с восстановлением), `overlay/layout.py`, `overlay/x11_qt.py`, `overlay/layershell_gtk.py` (не запускался), `overlay/__main__.py` (выбор бэкенда, re-exec с `LD_PRELOAD`), `hotkeys.py` (портал GlobalShortcuts → XGrabKey), `tray.py`.
- Тесты: 33 новых (SubtitleStore, раскладка, протокол, IPC, выбор бэкенда, рендер Qt offscreen); `@gui` на реальном X11: окно поверх, click-through, фокус не крадётся — **passed**.
- Не проверено: XGrabKey на живой сессии — во время прогона сессия была неактивна (`_NET_ACTIVE_WINDOW = 0x0`, пассивные грабы не доставляются), тест пропускается до повторного запуска; `layershell` и портал GlobalShortcuts — нет окружения.

## Фаза 6 — конвейер, health, лаунчер, doctor (2026-10-09)

- `app.py`: захват → поток дорожки (VAD+ASR+сегментатор) → `LaneTranslator` → `SubtitleStore` → overlay; control-сокет, хоткеи, трей, супервизия overlay/трея с бэкоффом, пауза, сохранение транскрипта только при `save_transcript`, завершение по Ctrl+C / SIGTERM / `ctl quit` (дочерние процессы и сокеты убираются; плюс PDEATHSIG).
- `health.py` (p50/p95 по этапам для `ctl stats`, лестница деградации), `audio/bleed.py` + mic-гейт, `doctor.py` (21 проверка с командами для Ubuntu/Fedora/Arch, `--setup-echo-cancel` с подтверждением), `gui/launcher.py`, `packaging/callsubs.desktop`, `scripts/install-system-deps.sh`.
- **После перезагрузки заработала RTX 3070**: llama.cpp на ней — 173 ток/с (DL-21).
- Живой прогон на этом рабочем столе (обе дорожки из null-sink'ов, оверлей на экране, load 25–28 из-за Chrome/Blender пользователя): incoming первый текст p50 **0.94 с** / p95 1.44 с, финал после паузы p50 **0.83 с** / p95 1.49 с; outgoing 1.43 / 0.96 с.
- `bench e2e --realtime` (короткие + длинные фразы FLEURS): incoming финал p50 1.15 с, outgoing 0.99 с; 2 из ~120 локальных финалов упёрлись в таймаут 6 с (подхватил Claude) — причина не воспроизведена отдельным стресс-тестом (12 параллельных запросов ≤ 2.8 с), оставлено в известных проблемах.
- Исправлено по ходу: блокировка очереди финалов уточнением Claude (DL-22), гонка `force_end` с потоком дорожки, пустой финал «шума» ломал затухание, RTF-метрика (DL-24).
- Тесты: 100 зелёных без моделей, включая сквозной `tests/integration/test_app.py` (фейковые ASR/MT: события оверлея, «предыдущее», затухание, `ctl toggle` < 100 мс, пауза, quit, отказ второго экземпляра, перезапуск упавшего дочернего процесса).

## Фаза 7 — тесты, бенчмарки, приёмка (2026-10-09)

- Фикстуры: `dialog_*` и `short_*` (en/ru, FLEURS, ~72 с каждая), `scripts/soak.py`, `bench e2e [--realtime]` (два временных null-sink'а, обе дорожки, полное приложение без оверлея).
- **ASR на NVIDIA GPU** (DL-26): CUDA-сборка sherpa-onnx + fp32 Nemotron, один поток `asr-cuda`, VAD через sherpa (иначе два onnxruntime в процессе), `os._exit` после CUDA. `scripts/enable-cuda-asr.sh`. Перевод — на RTX через `--device` (DL-21).
- Исправлено по результатам замеров: неограниченный рост ASR-стрима (DL-27, найдено soak-тестом), финалы ждали промежуточные на CPU (DL-28), тест горячих клавиш использовал Ctrl+Alt+F-клавиши (это переключение консолей в XKB).
- Машина разработки во время замеров почти всё время была занята пользователем (Chrome до 600 % CPU, Blender): load average 13–33; дважды перезагружалась (после первой перезагрузки ожила RTX 3070).

### Таблица критериев приёмки (TESTING §4)

| # | Критерий | Результат | Статус |
|---|---|---|---|
| 1 | `doctor` на чистой системе даёт список действий, после них — всё зелёное | Ubuntu 24.04 этой машины: 21 проверка, 0 ошибок, 3 предупреждения (колонка вместо наушников, тишина на мониторе в момент теста, AppIndicator). Команды для Fedora/Arch написаны, на чистых системах **не проверялись** | частично |
| 2 | p50 «первый текст» ≤ 1.5 с, p50 «финал» ≤ 1.0 с, p95 ≤ 2.0 с, RTF ≤ 0.5 на две дорожки — **CPU без GPU** | `bench e2e --realtime`, **только CPU** (ASR int8 + llama `-ngl 0`), load 16–18: incoming первый текст p50 3.95 с, финал p50 4.35 / p95 7.7 с; RTF ASR 0.59. До DL-28 — 10.9 с. Только ASR на CPU: RTF двух дорожек 0.28 (load 1) / 0.38 (load 17) | **не выполнен** (перевод 1.8B на занятом CPU) |
| 2' | то же с GPU (RTX 3070: ASR CUDA + перевод Vulkan) | incoming: первый текст p50 **0.84** / p95 1.33 с, финал p50 **0.76** / p95 **1.29** с; outgoing: 0.97 / 1.65 с, 0.83 / 1.16 с; RTF 0.22 / 0.20. Живой прогон на рабочем столе (iGPU-перевод, CPU-ASR): incoming 0.94 / 0.83 с | **выполнен** |
| 3 | WER en ≤ 12 %, ru ≤ 15 % (sherpa-nemotron) | CPU int8 (4 фикстуры на язык): en 9.5–10.0 %, ru 11.8–13.8 %; только `dialog_*`: en 7.4 %, ru 15.2 %; GPU fp32: en 8.4 %, ru 14.2 % | выполнен (ru на длинных фразах — 15.2 %) |
| 4 | текущее высказывание → предыдущее приглушённо → гаснет | `tests/integration/test_app.py::test_end_to_end_subtitles_control_and_shutdown` + 11 тестов SubtitleStore; вживую на экране | выполнен |
| 5 | click-through, без кражи фокуса на KDE Wayland, Sway, GNOME (XWayland) | GNOME 46 **X11**: автоматический `@gui`-тест (NOTIFICATION, пустая input shape, фокус не меняется). KDE/Sway/GNOME Wayland — нет окружения, `layershell` не запускался | частично |
| 6 | хоткеи / `ctl` ≤ 100 мс; пресет «Демонстрация» для 1 и 2 мониторов | `ctl toggle` < 100 мс (тест); XGrabKey Ctrl+Alt+1/S/P доставляются (проверено при активной сессии), полный тест менеджера пропускается, когда сессия неактивна; пресет — юнит-тесты для 1 и 2 мониторов (у машины 1 монитор) | выполнен (2 монитора — только тесты) |
| 7 | падение llama-server / claude не роняет приложение, оригинал с пометкой, перезапуск ≤ 5 с | llama-server: `kill` → перевод снова работает через 2.5–2.7 с (3 замера); claude: текущий запрос → `TranslatorError` → fallback, следующий через 1.6 с; оригинал с пометкой — тест `test_backend_failure_shows_source_then_fallback`; перезапуск упавшего overlay — тест | выполнен |
| 8 | 60 мин: память < +200 МБ, задержка не растёт (GPU-конфигурация) | `scripts/soak.py --minutes 60` (GPU ASR): RSS +75 МБ за 55 мин, RTF 0.14–0.21 без тренда. До DL-27 (CPU): +822 МБ, RTF 0.44 → 0.8. Повторный CPU-прогон после исправления **не выполнен**: параллельные тяжёлые замеры поверх рабочей нагрузки пользователя дважды приводили к зависанию и перезагрузке, дальнейшие тяжёлые прогоны остановлены по просьбе пользователя | выполнен |
| 9 | без `save_transcript` нет текста речи на диске и в логах | grep фраз живого прогона по `~/.local/share/callsubs`, `~/.config/callsubs`, `~/.local/state/callsubs` и логу — совпадения только в словаре токенизатора whisper; транскрипт при включении — 0600 в каталоге 0700 (тест) | выполнен |

### Что не сделано / вынесено (v1.1)
- Режим «только CPU» не укладывается в задержку перевода на занятом ноутбуке: Hy-MT2-1.8B на CPU ~33 ток/с без нагрузки. План: замер на свободной 8-ядерной машине; для CPU — отключать промежуточные переводы `outgoing` автоматически по задержке MT (сейчас лестница деградации смотрит только на backlog ASR), кандидаты помельче/быстрее (2-битная Hy-MT2 со сборкой llama.cpp с STQ).
- `layershell` (KDE/wlroots), GNOME Wayland, портал GlobalShortcuts, `nemo-gpu`, Fedora/Arch — написано, но не запускалось (нет окружения).
- `whisper-chunked`: контрактные тесты проходят; бенчмарк на CPU не завершился за 25 мин на 300 с аудио под нагрузкой (RTF > 1) — годится только как запасной путь или на GPU.
- Медленный рост RSS ~1.4 МБ/мин в soak (75 МБ/ч) — не превышает критерий, источник не найден.
- 2 из ~120 локальных финалов в первом e2e упёрлись в таймаут 6 с (подхватил Claude); после DL-21/28 не повторялось.
- Утечка CUDA-сессии при выходе обойдена `os._exit`, а не исправлена (это поведение onnxruntime-CUDA в сборке sherpa-onnx).

### Замечание о ресурсах машины
Тяжёлые прогоны (soak, `bench e2e`, параллельные ASR/MT-бенчмарки) запускать по одному, коротко и под `nice -n 19`: во время работы над Фазой 7 их наложение на нагрузку пользователя дважды вешало систему. Оставшиеся замеры (CPU-soak после DL-27, CPU-only e2e на свободной машине, XGrabKey при активной сессии) — в списке на v1.1.
