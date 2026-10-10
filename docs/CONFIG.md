# Конфигурация и CLI

## 1. CLI

```
callsubs start [--their en] [--mine ru] [--no-outgoing] [--no-incoming]
               [--translator auto|local|claude-cli|claude-api|hybrid|none] [--scope line|sentence|utterance|turn|all]
               [--no-assist] [--no-tray]
               [--asr auto|sherpa-nemotron|nemo-gpu|whisper-chunked]
               [--incoming-source default|app:<name>|<node>] [--mic default|<node>]
               [--overlay auto|layershell|x11] [--config PATH] [-v]
callsubs gui                         # панель управления: свитчер вкл/выкл, подготовка, текст сессии, все настройки (docs/UI.md)
callsubs ctl toggle incoming|outgoing
callsubs ctl show|hide incoming|outgoing
callsubs ctl share-mode [on|off|toggle]
callsubs ctl hide-all [on|off|toggle]     # спрятать все оверлеи (демонстрация, скриншоты, запись)
callsubs ctl scope [line|sentence|utterance|turn|all|next] [--lane incoming|outgoing]
callsubs ctl assist [on|off|toggle]       # подсказки ответов
callsubs ctl pause|resume|quit|status|stats
# только по сокету (панель): {"cmd":"history","lane":"incoming","since":N}, {"cmd":"reload"}, {"cmd":"preview"}
callsubs doctor [--setup-echo-cancel] [--json]
callsubs models list|download [NAME...]|verify|path
callsubs bench asr|mt|e2e [--lang en] [--realtime]
callsubs devices                     # устройства и играющие приложения
callsubs share-detect [--titles]     # идёт ли сейчас демонстрация экрана (по окнам-индикаторам)
```

Панель сохраняет в `config.toml` только значения, отличные от умолчаний (улучшенные умолчания доходят до старых установок). Неполная таблица `[overlay.outgoing]`/`[overlay.assist]` дополняется умолчаниями своей дорожки.

Приоритет: флаги CLI > переменные окружения `CALLSUBS_*` (вложенность через `__`, напр. `CALLSUBS_MT__BACKEND=local`) > `config.toml` > значения по умолчанию.

## 2. `~/.config/callsubs/config.toml` (все ключи со значениями по умолчанию)

```toml
[session]
their = "auto"               # язык собеседника; "auto" — определять по речи (DL-33, DL-41)
their_default = "en"         # при their = "auto": на какой язык переводить мою речь
mine = "ru"                  # мой язык
incoming_enabled = true
outgoing_enabled = true
save_transcript = false      # журнал сессии: ~/.local/share/callsubs/sessions/<время>/transcript.jsonl (DL-43)
save_audio = false           # там же incoming.flac — звук собеседника, как его распознавали
keep_days = 14               # старые сессии удаляются при старте; 0 — хранить всегда

[audio]
incoming_source = "default"  # "default" | "app:<application.name>" | "<node.name|serial>"
mic = "default"
capture_tool = "auto"        # "auto" | "parec" | "pw-record"
bleed_filter = true
mic_gate_dbfs = -45.0

[vad]
threshold = 0.5
pause_ms = 600               # пауза, закрывающая высказывание
sentence_pause_ms = 350      # если текст уже кончается .?! — хватит такой паузы (DL-36)
min_speech_ms = 96
preroll_ms = 200

[segment]
max_utt_sec = 12.0
max_words = 40
fade_after_sec = 0.0          # тишина до исчезновения субтитров, с; 0 = не исчезают никогда (DL-40)

[asr]
backend = "auto"             # auto | sherpa-nemotron | nemo-gpu | whisper-chunked
incoming_model = "auto"      # auto | nemotron-3.5 | parakeet-en | whisper-large-v3-turbo
outgoing_model = "auto"
gpu_chunk_ms = 160               # чанк на CUDA (модель nemotron-3.5-160ms-fp32), 0 = как на CPU (DL-29)
incoming_chunk_ms = 320          # 160 — если хватает CPU/GPU (DL-1)
outgoing_chunk_ms = 320
threads_incoming = 4
threads_outgoing = 2             # при общей модели: num_threads = max(обоих) (DL-2)
late_tail_ms = 1000              # поздний хвост ASR дописывается к финалу (DL-5)
reset_after_silence_sec = 3.0    # reset стрима только в длинной тишине (DL-4)
reset_min_stream_sec = 60.0
reset_force_stream_sec = 120.0   # старше — сброс в любой паузе длиннее late_tail (DL-27)

[mt]
backend = "local"            # local | auto | claude-cli | claude-api | hybrid | none (без перевода); auto может выбрать Claude (DL-45)
context_turns = 2
debounce_ms_local = 250
debounce_ms_local_gpu = 100      # перевод на GPU ~0.15 с: обновлять чаще (DL-29)
debounce_ms_claude = 900
min_words_partial = 2
final_timeout_sec = 6.0
translate_outgoing_partials = true

[mt.local]
model = "hy-mt2-1.8b-q4"     # hy-mt2-1.8b-q4 | hy-mt2-7b-q4 | translategemma-4b-q4 | hy-mt2-1.8b-2bit (нужна сборка с STQ, DL-7)
manage_server = true
server_bin = "auto"          # "auto": PATH, затем ~/.local/share/callsubs/bin/llama.cpp/llama-server
threads = 4
url = "http://127.0.0.1:18731"
gpu_layers = "auto"          # "auto" (99 при Vulkan/CUDA-сборке и реальном GPU, DL-6) | число
device = "auto"              # "auto": дискретный GPU из `llama-server --list-devices` (DL-21) | "Vulkan1" …
temperature = 0.2
top_p = 0.6
top_k = 20
repetition_penalty = 1.05

[mt.claude_cli]
bin = "claude"
model = "haiku"
restart_every = 40
restart_minutes = 20

[mt.claude_api]
model = "claude-haiku-5-5"
key_env = "ANTHROPIC_API_KEY"
key_file = ""                # альтернатива переменной окружения

[mt.hybrid]
partial = "local"
final = "claude-cli"         # claude-cli | claude-api | local

[mt.refine]                  # вдумчивый перевод: законченные предложения переводятся заново и заменяются (DL-42)
enabled = true
backend = "auto"             # auto (= local, если локальный перевод запущен) | local | assist (Qwen3-4B, точнее,
                             # но медленнее и +2.4 ГБ видеопамяти) | claude-cli | claude-api
settle_sec = 1.5             # последнее предложение ждёт столько, вдруг его продолжат
max_chars = 500              # блок предложений на один запрос
context_blocks = 2           # уточнённых блоков до него — как контекст

[overlay]
backend = "auto"             # auto | layershell | x11
x11_bypass_wm = false
font_family = "Inter, Noto Sans, sans-serif"

[overlay.incoming]
visible = true
monitor = "focused"          # "focused" | "primary" | имя коннектора "DP-1"
anchor = "bottom"            # bottom | top
margin_pct = 8
max_width_pct = 70
font_px = 30
color = "#FFE45C"            # быстрый текст (может ещё измениться)
refined_color = "#B9F5B0"    # текст, уже переписанный вдумчивым переводом (DL-42)
background = "rgba(0,0,0,0.55)"
show_source = true
source_font_px = 18
max_lines = 2
show_previous = true
scope = "turn"               # line (одна живая строка) | sentence | utterance (с последней паузы) |
                             # turn (вся реплика до ответа) | all (всё с начала; на экране последние строки)
turn_max_lines = 5           # строк в режимах turn и all
turn_gap_sec = 20.0          # тишина, после которой реплика считается законченной

[overlay.outgoing]
visible = true
monitor = "focused"
anchor = "bottom"
margin_pct = 22
max_width_pct = 70
font_px = 24
color = "#B8C2CC"            # приглушённее входящей: ярче всего — перевод на мой язык (DL-39)
background = "rgba(0,0,0,0.40)"
show_source = false
source_font_px = 16
max_lines = 2
show_previous = false
label = true                 # метка "EN ⟵ RU"
scope = "utterance"

[overlay.assist]               # подсказки ответов: мелко, приглушённо, сверху; только мне
anchor = "top"
margin_pct = 4
max_width_pct = 45
font_px = 19
color = "#A9C1D9"
background = "rgba(0,0,0,0.35)"
max_lines = 3

[assist]                       # черновики ответов от локальной LLM (DL-30)
enabled = true                 # работает, если модель скачана
model = "qwen3-4b-instruct-q4"
language = "mine"              # mine | their — на каком языке подсказывать
url = "http://127.0.0.1:18733"
min_words = 3                  # короче — не подсказывать
context_turns = 6
show_sec = 30.0
timeout_sec = 8.0

[share_mode]
incoming = "auto"            # auto | hide | keep | "move:<монитор>"
outgoing = "keep"
auto_detect = true           # ловить окно-индикатор демонстрации (Chrome/Firefox/Zoom; PipeWire на Wayland)
auto_action = "share"        # share — пресет «Демонстрация» | hide_all — спрятать всё
detect_patterns = []         # свои регулярки заголовков окон (callsubs share-detect --titles)

[hotkeys]
toggle_incoming = "<Ctrl><Alt>1"
toggle_outgoing = "<Ctrl><Alt>2"
share_mode = "<Ctrl><Alt>s"
pause = "<Ctrl><Alt>p"
quit = "<Ctrl><Alt>q"
hide_all = "<Ctrl><Alt>h"
scope = "<Ctrl><Alt>l"
assist = "<Ctrl><Alt>a"

[ui]                         # панель управления
language = "auto"            # auto (по session.mine) | ru | en
keep_warm_min = 10.0         # после выключения свитчером модели держатся в памяти столько минут (мгновенное включение)
startup_notice = true        # показывать ход подготовки на экране, там где появятся субтитры (DL-44)
close_to_tray = true         # закрытие окна не выключает субтитры (значок в трее)

[logging]
level = "INFO"
log_text = false             # писать ли распознанный текст в логи (DEBUG)
```

## 3. Модели (`callsubs models`)

Реестр в `models.py`: имя → URL(ы) Hugging Face, файлы, размер, sha256 (заполняется при первой загрузке и фиксируется в `models.lock.json`), лицензия. Минимальный комплект по умолчанию (CPU): Silero VAD (~2 МБ), Nemotron 3.5 INT8 ONNX (~650 МБ), Hy-MT2-1.8B Q4_K_M GGUF (~1.1 ГБ). Загрузка — `huggingface_hub` с докачкой, путь `~/.local/share/callsubs/models/<name>/`.

`llama-server`: если нет в PATH — `doctor` предлагает варианты (пакет дистрибутива, сборка из исходников с Vulkan/CUDA или `callsubs models download llama-server` — релизный бинарник llama.cpp для Linux x64, Vulkan-сборка при наличии Vulkan-устройства, в `~/.local/share/callsubs/bin/llama.cpp/`).
