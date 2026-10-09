# Журнал решений

Отклонения от исходной документации и решения, принятые по ходу реализации. Формат: решение → причина → доказательство.

## 2026-10-09 · Фаза 0

### DL-1. Nemotron: чанк 320 мс для обеих дорожек по умолчанию (было 160/320)
- **Причина:** на CPU 160 мс для `incoming` + 320 мс для `outgoing` не держат две дорожки с запасом.
- **Доказательство:** `uv run python spikes/spike_asr.py --dual --model nemotron-3.5-160ms-int8 --chunk-ms 160 --out-model nemotron-3.5-320ms-int8 --out-chunk-ms 320` → RTF 0.797 / 0.651 (load 12–16); тот же прогон с 320/320 → RTF 0.446 / 0.452. При 320 мс WER en ниже (9.9 % против 12.2 %), но первый partial en позже (1.34 с против 0.94 с).
- **Изменено:** CONFIG.md `asr.incoming_chunk_ms = 320`; ASR.md §2.1. 160 мс остаётся опцией для машин с запасом CPU / GPU.

### DL-2. Одна модель sherpa-onnx на обе дорожки
- **Причина:** если у обеих дорожек одна модель, второй экземпляр — лишние ~650 МБ RAM (NFR-2: ≤ 4 ГБ). `OnlineRecognizer` потокобезопасен для разных потоков-стримов.
- **Доказательство:** dual-прогон спайка с общим `recognizer` в двух потоках — корректные результаты и RTF 0.45/0.45; батч `decode_streams` обеих дорожек — RTF 0.517 (хуже двух потоков).
- **Изменено:** ASR.md §2.1 — общий recognizer, `num_threads = max(threads_incoming, threads_outgoing)`.

### DL-3. Язык Nemotron 3.5 в sherpa-onnx задаётся per-stream
- `stream = recognizer.create_stream(); stream.set_option("language", "ru")`. Допустимые значения — ключи `prompt_dictionary` в метаданных `encoder.int8.onnx` (`en`, `en-US`, `ru`, …, `auto`). Пусто/`auto` — автоопределение (ru: WER 20.2 % против 18.8 % при явном языке).

### DL-4. Без `reset()` ASR на границах высказываний: непрерывный стрим + смещение текста
- **Причина:** после reset модель теряет контекст кэша, начальные слова новой фразы выпадают или искажаются.
- **Доказательство:** spike_asr (ранняя версия, endpoint+reset): WER en 30.8 %, ru 24.5 %; непрерывный стрим на тех же файлах: en 18.9 %, ru 18.8 %; отдельный стрим на каждый сегмент с 0.5 с тишины впереди: en 22.0 %.
- **Изменено:** ASR.md §3 — сегментатор режет по смещению в тексте непрерывного стрима для всех бэкендов; `reset()` вызывается только в длинной тишине (≥ 3 с) и при возрасте стрима > 60 с — чтобы не копились признаки и токены.

### DL-5. Поздний хвост ASR приписывается закрытому высказыванию
- **Причина:** RNNT с чанком 320 мс выдаёт последние слова/пунктуацию с задержкой до ~0.9 с после конца речи; при паузе 600 мс они иначе «утекают» в начало следующей фразы.
- **Доказательство:** `text_settle_after_end` p95 = 0.65 с (en) / 0.97 с (ru) в dual-прогоне 320 мс.
- **Изменено:** ASR.md §3 — текст, пришедший в состоянии SILENCE в течение `late_tail_ms` (по умолчанию 1000) после финала, дописывается к финалу (новая ревизия, повторный финальный перевод); после — к следующему высказыванию.

### DL-6. llama.cpp: Vulkan-сборка при наличии GPU (в т. ч. встроенного)
- **Причина:** на CPU под нагрузкой Hy-MT2 даёт 18 ток/с, prompt 99 ток/с; Vulkan на встроенном Radeon — 22.5 ток/с и 327 ток/с, и разгружает CPU для ASR.
- **Доказательство:** `llama-bench -m Hy-MT2-1.8B-Q4_K_M.gguf -t 4 -p 64 -n 32` CPU vs Vulkan `-ngl 99` (таблица в PROGRESS.md).
- **Изменено:** `mt.local.gpu_layers = "auto"` → 99, если сборка llama-server с Vulkan/CUDA и в `vulkaninfo`/`nvidia-smi` есть не-программное устройство; `callsubs models download llama-server` ставит релиз llama.cpp (Vulkan-сборку, если есть Vulkan-устройство) в `~/.local/share/callsubs/bin/`.

### DL-7. Hy-MT2 2-bit GGUF убран из вариантов по умолчанию
- **Доказательство:** `llama-bench -m Hy-MT2-1.8B-2Bit.gguf` (b11524) → `failed to load model`; карточка требует STQ-kernel из PR #22836, в mainline его нет. Оставлен в реестре как `hy-mt2-1.8b-2bit` с пометкой «нужна сборка с STQ».

### DL-8. Перевод: стрим токенов в оверлей + переиспользование перевода для финала
- **Причина:** полный перевод разговорной фразы на этом CPU/iGPU p50 1.25 с — «финал ≤ 1.0 с после паузы» иначе невыполним.
- **Решение:** промежуточный перевод показывается по мере генерации (с `unstable_from` на ещё генерируемом хвосте); на финале, если нормализованный исходный текст совпадает с текстом последнего завершённого промежуточного перевода, финал берётся из кэша мгновенно. TRANSLATION.md §4 п. 6.

### DL-9. Точная команда `claude` (2.1.295)
```
claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages
  --model haiku --tools "" --no-session-persistence --safe-mode --strict-mcp-config
  --system-prompt "<SYSTEM>"
```
- `--system-prompt` вместо `--append-system-prompt`: не тащим системный промпт Claude Code (меньше токенов и задержки). `--safe-mode` отключает CLAUDE.md/hooks/плагины/MCP пользователя, авторизация — штатная CLI. **Не** используем `--bare`: он запрещает OAuth-вход CLI (только `ANTHROPIC_API_KEY`). Процесс запускается в пустом временном каталоге.
- Результат: полный перевод p50 1.26 с, p95 1.81 с (20 фраз, один процесс).

### DL-10. Оверлей X11 на GNOME: тип окна NOTIFICATION
- Mutter выставляет `_NET_WM_STATE_DEMANDS_ATTENTION` окну, показанному без активации, с типом UTILITY. Ставим `_NET_WM_WINDOW_TYPE_NOTIFICATION` до map, а затем `_NET_WM_STATE_ABOVE/SKIP_TASKBAR/SKIP_PAGER` и пустую input shape.

### DL-11. Горячие клавиши на GNOME 46: XGrabKey
- `busctl --user introspect org.freedesktop.portal.Desktop /org/freedesktop/portal/desktop` — интерфейса `GlobalShortcuts` нет. На X11 работает `XGrabKey`; на GNOME Wayland без портала — только `callsubs ctl` + пользовательские сочетания (doctor печатает команды `gsettings`).
