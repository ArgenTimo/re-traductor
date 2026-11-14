# Конфигурация и CLI

## 1. CLI

```
callsubs start [--their en] [--mine ru] [--no-outgoing] [--no-incoming]
               [--translator auto|local|claude-cli|claude-api|hybrid|none] [--scope line|sentence|utterance|turn|all]
               [--no-assist] [--no-tray] [--chat-panel]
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
callsubs ctl move-mode [on|off|toggle]    # перетаскивать субтитры мышью; положение запоминается (DL-47)
callsubs ask "что хочу" [--dry-run] [-y]      # консоль Claude: Claude меняет настройки и включает нужное (DL-89)
callsubs sessions list                      # сохранённые сессии (session.save_transcript), новые сверху (DL-87)
callsubs sessions export [ID|latest] -f srt|vtt|txt|md [--lane incoming|outgoing|all]
                         [--text translation|original|both] [--no-speakers] [-o файл]   # субтитры или текст разговора
callsubs ctl speaker-name N [имя] [--lane incoming|outgoing]   # «Голос N» → имя на эту сессию; пусто — снова номер (DL-73)
callsubs ctl broadcast [on|off|toggle]    # окно трансляции: копия окна с фильмом + субтитры для зрителя (DL-51)
callsubs ctl chat [on|off|toggle]         # чат разговора: боковое окно вместо субтитров внизу (DL-98; --chat-panel при старте)
callsubs ctl chat-share off|subtitles|mirror|theirs   # чат: что видит собеседник — ничего, мою речь субтитрами, это окно,
                                          # копию окна на его языке (DL-99; только на эту сессию)
callsubs ctl chat-share-out [on|off|toggle]   # то же, что chat-share subtitles / off (DL-98)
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
questions = true             # находить вопросы (слова, «?», интонация), ставить правильный знак и цвет (DL-68)
questions_fast = true        # то же сразу на мгновенном переводе законченной фразы (DL-70)

[overlay]
backend = "auto"             # auto | layershell | x11
x11_bypass_wm = false
font_family = "Inter, Noto Sans, sans-serif"

[overlay.incoming]
visible = true
in_screen_share = false      # Windows/macOS: окна субтитров не попадают в демонстрацию экрана; true — эта дорожка видна
                             # в демонстрации (язык зрителя при совместном просмотре, DL-95); на Linux не действует
monitor = "focused"          # "focused" | "primary" | имя коннектора "DP-1"
anchor = "bottom"            # bottom | top
margin_pct = 8
max_width_pct = 60          # ~65 символов в строке при 1080p (DL-90)
font_px = 34
font_family = ""             # "" = [overlay] font_family
bold = true                  # false — обычное начертание
color = "#FFE45C"            # быстрый текст (может ещё измениться)
refined_color = "#B9F5B0"    # текст, уже переписанный вдумчивым переводом (DL-42)
stable = true                # стабильный текст (DL-83): в пределах реплики окно только растёт, перенесённый текст —
                             # по левому краю, уже показанные слова переписываются не чаще раза в 0.6 с
question_color = "#8FD3FF"   # вопросы, найденные вдумчивым переводом (DL-68)
background = "rgba(0,0,0,0.55)"
show_source = true
source_font_px = 20
source_color = "#C8C8C8"
source_scope = "sentence"    # сколько оригинала видно: sentence (последнее предложение) | utterance | same (как у перевода)
source_separate = true       # оригинал в своей плашке фиксированного размера у края, перевод — над ней (DL-58)
source_max_lines = 2
source_background = "rgba(0,0,0,0.45)"
previous_opacity = 0.7
outline_px = 2               # обводка букв, 0 — без обводки
outline_color = "#000000"
corner_radius = 10
position = "anchor"          # anchor — у края (anchor/margin_pct) | free — куда перетащили мышью (DL-47)
x_pct = 50.0                 # free: центр по горизонтали, % ширины монитора
y_pct = 90.0                 # free: нижний край, % высоты (плашка растёт вверх)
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
min_words = 3                  # короче — не подсказывать (вопросу подсказывается всегда)
only_questions = false         # подсказывать только на вопрос собеседника — и отвечать именно на него (DL-80)
context_turns = 6
show_sec = 30.0
timeout_sec = 8.0

[share_mode]
incoming = "auto"            # auto | hide | keep | "move:<монитор>"
outgoing = "keep"
auto_detect = true           # ловить окно-индикатор демонстрации (Chrome/Firefox/Zoom; PipeWire на Wayland)
auto_action = "share"        # share — пресет «Демонстрация» | hide_all — спрятать всё
detect_patterns = []         # свои регулярки заголовков окон (callsubs share-detect --titles)
assist = "hide"              # при демонстрации: подсказки ответов hide | keep (DL-48)
notice = "hide"              # строка подготовки при старте
panel = "keep"               # окно панели управления
tray = "keep"                # значок в трее

[hotkeys]
toggle_incoming = "<Ctrl><Alt>1"
toggle_outgoing = "<Ctrl><Alt>2"
share_mode = "<Ctrl><Alt>s"
pause = "<Ctrl><Alt>p"
quit = "<Ctrl><Alt>q"
hide_all = "<Ctrl><Alt>h"
scope = "<Ctrl><Alt>l"
assist = "<Ctrl><Alt>a"
move = "<Ctrl><Alt>m"        # режим перемещения субтитров мышью
chat = "<Ctrl><Alt>c"        # чат разговора вкл/выкл (DL-98)

[ui]                         # панель управления
language = "auto"            # auto (мой язык session.mine, если он есть в интерфейсе, иначе en) | код из 24 (DL-79):
                             # en zh hi es fr ar bn pt ru ur id de ja mr te tr ta vi ko it fa uk be pl
assistant_engine = "auto"    # консоль Claude (DL-89): auto (claude CLI, если установлен, иначе API с ключом) | claude-cli | claude-api
assistant_model_cli = "sonnet"
assistant_model_api = "claude-sonnet-5-5"
keep_warm_min = 10.0         # после выключения свитчером модели держатся в памяти столько минут (мгновенное включение)
startup_notice = true        # показывать ход подготовки на экране, там где появятся субтитры (DL-44)
close_to_tray = true         # закрытие окна не выключает субтитры (значок в трее)
show_tray = true             # значок в трее
show_in_taskbar = true       # окно панели в панели задач / доке
hide_all_hides_app = false   # «Скрыть всё» прячет и окно панели, и значок

[chat]                       # чат разговора (DL-98, docs/UI.md §6d): боковое окно-мессенджер вместо субтитров внизу
enabled = false              # включается и на лету: кнопка в панели, Ctrl+Alt+C, ctl chat; состояние запоминается
selfcheck_lang = "auto"      # на какой язык переводить мою речь для самопроверки: auto = my_lang, если задан, иначе ui.language, если задан, иначе session.mine
# языки разговора (DL-99), пока чат включён, — вместо [session] / [lanes.*] src и dst; меняются в окне на лету
my_lang = ""                 # мой родной язык; "" = session.mine
their_lang = "es-ar"         # родной язык собеседника (региональный вариант называется переводчику: es-ar — аргентинский испанский)
dialogue_lang = "en"         # на каком языке мы говорим друг с другом; "auto" — распознавать
native = false               # «Родные языки»: каждый говорит на своём, оба читают всё на своём (со следующей фразы)
font_px = 16                 # 9…40
theme = "system"             # system | light | dark
opacity = 0.94               # непрозрачность фона окна (текст всегда непрозрачный), 0.3…1
density = "comfortable"      # comfortable | compact
show_originals = false       # оригинал под каждым сообщением (у каждого сообщения ещё и своя кнопка)
turn_gap_sec = 25.0          # реплики одного человека — одно сообщение; новое — после такой тишины (или смены говорящего)
assist = false               # подсказки ответов, пока чат включён (по умолчанию молчат: чат только переводит)
monitor = ""                 # положение окна (пишет само окно после перетаскивания); "" = у правого края монитора субтитров
x = 0
y = 0
width = 0
height = 0

[speakers]                   # кто говорит (DL-69): у каждого голоса свой цвет; модель wespeaker-resnet34 (27 МБ)
enabled = true
incoming = true              # различать голоса в том, что я слышу
outgoing = true              # и у моего микрофона (несколько человек у одного микрофона)
style = "tag"                # tag — цветная «●» там, где сменился говорящий | text — окрашивать весь текст
threshold = 0.8              # косинусное сходство «тот же голос» (0.3…0.95): меньше — реже новые голоса
min_new_sec = 1.5            # фраза короче не заводит новый голос
split = true                 # длинная фраза проверяется окнами 1.5 с: не сменился ли говорящий внутри (DL-74)
split_min_sec = 4.0          # с какой длины фразы
show_names = true            # имя, данное в панели («Голос 2» → «Анна»), видно в субтитрах: «● Анна:»
palette = ["#FFD166", "#06D6A0", "#EF476F", "#4CC9F0", "#F78C6B", "#B388EB", "#9BE564", "#FF9EC4"]

[lanes.incoming]             # ввод → вывод каждой дорожки отдельно (DL-49); пусто/default = общие настройки
source = "own"               # только "own" для первой дорожки
src = ""                     # язык речи ("" = session.their; можно "auto")
dst = ""                     # язык субтитров ("" = session.mine)
asr = "default"              # default ([asr]) | auto | sherpa-nemotron | whisper-chunked | nemo-gpu | provider:<имя>
fast = "default"             # default ([mt]) | auto | local | none | hybrid | claude-cli | claude-api | provider:<имя>
careful = "default"          # default ([mt.refine]) | off | auto | local | assist | claude-cli | claude-api | provider:<имя>

[lanes.outgoing]             # то же для второй дорожки (src "" = session.mine, dst "" = session.their)
source = "own"               # own — мой микрофон | incoming — тот же звук, что у первой дорожки: распознаётся
                             # один раз и переводится на второй язык (src по умолчанию — язык первой дорожки, DL-51)
# пример: собеседник говорит по-английски → я читаю по-русски, я говорю по-английски → он читает по-испански:
# [session] their = "en", mine = "ru";  [lanes.outgoing] src = "en", dst = "es"

[broadcast]                  # окно трансляции (DL-51, только X11): демонстрируйте его вместо всего экрана
enabled = false
source = "screen"            # screen — весь монитор без окон CallSubs (DL-54) | window — одно окно
monitor = "primary"          # screen: "primary" или имя монитора ("eDP", "HDMI-1")
window_class = ""            # window: WM_CLASS окна-источника: "google-chrome", "firefox", "mpv", "vlc" …
window_title = ""            # часть заголовка (без учёта регистра); "" — самое большое окно этого класса
window_id = 0                # конкретное окно, выбранное в панели; пока задано — только оно, закрылось —
                             # заглушка, другое окно само не подставляется (DL-53)
fps = 20                     # каждый кадр — копия окна (~15 мс при 2.5K): 20 кадров/с ≈ 40 % ядра
max_width = 1920             # картинка уменьшается до этой ширины
crop_left_pct = 0.0          # обрезка краёв источника, % (вкладки браузера, панели плеера)
crop_top_pct = 0.0
crop_right_pct = 0.0
crop_bottom_pct = 0.0
keep_below = false           # держать окно под остальными (демонстрироваться продолжит)

[broadcast.incoming]         # как дорожка 1 выглядит В ТРАНСЛЯЦИИ (все ключи LaneStyle); размеры — для кадра
visible = false              # высотой 1080 px и масштабируются; текст и режим показа — от дорожки,
font_px = 38                 # число строк — свои max_lines / turn_max_lines
margin_pct = 6
max_width_pct = 65
show_source = false

[broadcast.outgoing]         # как дорожка 2 выглядит в трансляции
visible = true
font_px = 38
color = "#FFFFFF"
margin_pct = 6
max_width_pct = 65
show_source = false
show_previous = false

[dub]                        # озвучка (DL-55, docs/DUB.md)
max_lag_sec = 6.0            # предложения, которые начались бы позже, пропускаются
early = true                 # озвучивать устоявшиеся предложения, не дожидаясь конца высказывания (DL-57)
output_device = ""           # где я слышу озвучку: пусто — выход по умолчанию, а если это виртуальный sink — реальное устройство (DL-77)
follow_pauses = true         # паузы озвучки — там, где их делает говорящий (DL-71)
pause_scale = 0.6            # доля паузы говорящего
max_pause_sec = 1.2          # не длиннее
sentence_pause_sec = 0.15    # вдох между предложениями одного высказывания
collect_my_voice = false     # сохранять мои фразы (WAV + текст, LJSpeech) для обучения своего голоса

[dub.incoming]               # их речь → синтез в мои наушники (звук компьютера перехватывается)
enabled = false
engine = "auto"              # auto | piper | clone:<мой голос> (калибровка, DL-63) | command | provider:<имя> (kind openai-tts) | plugin:<модуль>:<Класс>
voice = ""                   # piper: piper-ru_RU-irina-medium …; сервис/плагин: свой идентификатор голоса
speed = 1.1
volume = 100                 # % синтезированной речи
original_volume = 15         # % амплитуды оригинала, который ещё слышен
separation_model = "uvr-mdxnet-9482"  # | "uvr-mdx-net-voc-ft" — +1 дБ, вдвое больше работы видеокарты (DL-81)
separate_voice = false       # только incoming: отделять голос оригинала от фона нейросетью (DL-76, NVIDIA; ≈2 с задержки оригинала)
background_volume = 100      # фон (музыка, эффекты) при отделении, %; голос оригинала — original_volume
                             # (в [dub.outgoing] — то же для звука фильма, который слышит собеседник)
original_voice_cut_db = 0    # полоса речи оригинала тише на столько дБ, музыка и шумы как есть (DL-75); 0 — выкл.
command = []                 # engine "command": ["piper", "--model", "/path.onnx", "--output_file", "-"]
voice_per_speaker = true     # каждому говорящему свой голос (DL-72; нужен [speakers]): голос 1 — voice, остальные —
speaker_voices = []          # эти (модели Piper или id голосов сервиса); пусто — другие установленные голоса Piper языка
# [dub.incoming.options]     # свободные настройки плагина

[dub.outgoing]               # моя речь → синтез в виртуальный микрофон «CallSubs-Microphone»
enabled = false
original_volume = 0          # мой настоящий голос в виртуальном микрофоне (0 — только синтез)

# [providers.<имя>] — сторонние сервисы (DL-49); имя: строчные латинские буквы, цифры, '-', '_'
# [providers.openrouter]
# kind = "openai-chat"       # openai-chat (LLM) | deepl | openai-asr (распознавание) | openai-tts (синтез речи)
# base_url = "https://openrouter.ai/api/v1"   # как в OpenAI SDK, с /v1; Ollama: http://127.0.0.1:11434/v1
# model = "openai/gpt-4o-mini"
# key_env = "OPENROUTER_API_KEY"   # или файл key_file (по умолчанию ~/.config/callsubs/keys/<имя>, 0600)
# key_file = ""
# temperature = 0.2
# timeout_sec = 20.0
# prompt = ""                # свои инструкции ({lang} — язык перевода); для openai-asr — подсказка распознаванию
# partial_step_sec = 1.0     # openai-asr: досылать растущую фразу каждые N с (живые слова); 0 — только финал

[logging]
level = "INFO"
log_text = false             # писать ли распознанный текст в логи (DEBUG)
```

## 3. Модели (`callsubs models`)

Свои модели — `~/.config/callsubs/models.toml` (DL-66): `[models.<имя>]` с `kind` (`mt`/`llm` — GGUF для llama-server, `tts` — голос Piper: onnx + tokens), `repo`, `revision` (закрепите коммит), `files`, `size_mb`, `license`, `languages`. Встроенные имена заменить нельзя; файлы хешируются при первой загрузке. Затем имя выбирается в `[mt.local] model` / `[assist] model` / голосе озвучки.

Реестр в `models.py`: имя → URL(ы) Hugging Face, файлы, размер, sha256 (заполняется при первой загрузке и фиксируется в `models.lock.json`), лицензия. Минимальный комплект по умолчанию (CPU): Silero VAD (~2 МБ), Nemotron 3.5 INT8 ONNX (~650 МБ), Hy-MT2-1.8B Q4_K_M GGUF (~1.1 ГБ), WeSpeaker ResNet34 (~27 МБ, различение голосов). По требованию: `uvr-mdxnet-9482` (~30 МБ, отделение голоса от фона, DL-76). Загрузка — `huggingface_hub` с докачкой, путь `~/.local/share/callsubs/models/<name>/`.

`llama-server`: если нет в PATH — `doctor` предлагает варианты (пакет дистрибутива, сборка из исходников с Vulkan/CUDA или `callsubs models download llama-server` — релизный бинарник llama.cpp для Linux x64, Vulkan-сборка при наличии Vulkan-устройства, в `~/.local/share/callsubs/bin/llama.cpp/`).
