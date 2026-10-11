# CallSubs: itch.io page (DL-97)

Paste each part into its field on the project's edit page (itch.io → Dashboard → Create new project).

## Fields

- **Title:** CallSubs
- **Project URL:** callsubs
- **Short description / tagline:** Live translated subtitles and dubbing for calls and videos — private, on your own computer
- **Classification:** Tools
- **Kind of project:** Downloadable
- **Pricing:** No payments / "$0 or donate" (Name your own price, suggested $5)
- **Uploads** (pushed by `scripts/itch-publish.sh`, one channel each):
  - `windows`: CallSubs-…-windows-setup.exe (platform: Windows)
  - `windows-portable`: CallSubs-…-windows-portable.zip (platform: Windows)
  - `mac`: CallSubs-…-macos-arm64.dmg (platform: macOS)
  - `linux`: callsubs-…-linux-installer.sh (platform: Linux)
- **Genre / tags:** subtitles, translation, accessibility, speech-to-text, text-to-speech, video-calls, language-learning, offline, ai
- **AI generation disclosure:** Yes. The app uses AI models (speech recognition, translation, voices) at run time.
- **Community:** Comments
- **Cover image:** packaging/icons/itch-cover.png (630×500)
- **Screenshots:** the control panel and subtitles over a video (take them on your screen: Home page,
  Appearance with the preview, subtitles over a call)

## Description (English)

**CallSubs puts live translated subtitles on top of everything: calls, streams, videos, games.**
Someone speaks Spanish, you read English, a second later. You speak, the other side can read (or even hear)
you in their language.

### What it does
- **Live subtitles of what your computer plays**: a call in Zoom, Meet, Discord or Telegram, a YouTube video, a stream, a film.
- **Translation** between 30+ languages, on your own computer, with nothing sent anywhere.
  Or Claude, OpenAI or another service if you prefer.
- **Your own speech**: subtitles of what you say, translated for the other side.
- **Dubbing**: hear the translation spoken, with the original quieter. A different voice for each speaker.
  On Linux with an NVIDIA GPU you can also clone your own voice from a 10-second sample.
- **Readable**: the text does not jump around while it is still being recognised. You choose size, colours,
  position and how much history stays on screen.
- **Who is speaking**: each voice gets its own colour. Questions are highlighted, and reply suggestions are optional.
- **Screen sharing**: on Windows and macOS your subtitles are left out of screen sharing and screenshots automatically.
  You can show only the viewer's language when you watch together.
- **Session text** you can search, copy and export (SRT, VTT, TXT, Markdown). Nothing is saved unless you turn it on.
- **Tell it what you want**: "bigger subtitles, film with a friend in Spanish". The built-in Claude bar sets everything up
  (uses your own Claude account or API key; optional).
- Interface in 24 languages.

### Private by design
Speech recognition, translation and voices run on your computer. The models (about 1.8 GB) are downloaded
once on the first start, with checksums. Cloud services are used only if you choose them.

### Requirements
- **Windows 10 (2004) or 11, 64-bit**, **macOS 13+ on Apple Silicon (M1 or newer)**, or **Linux with PipeWire**
  (Ubuntu 24.04+, Fedora, Arch …).
- 8 GB RAM; 16 GB recommended. A recent 8-core CPU works. An NVIDIA GPU (Linux) or Apple Silicon makes everything faster.
- About 3 GB of disk space for the models.

### Install
- **Windows:** run the setup (no administrator rights needed). Windows may show "Windows protected your PC":
  click *More info → Run anyway* (the app is free and not code-signed).
  For **dubbing** only: install the free [VB-Audio Virtual Cable](https://vb-audio.com/Cable/). The installer offers to open its page.
- **macOS:** open the .dmg and drag CallSubs to Applications. On the first start macOS asks to allow it:
  *System Settings → Privacy & Security → Open Anyway*. To hear the computer's sound, install the free
  [BlackHole 2ch](https://existential.audio/blackhole/) (or `brew install --cask blackhole-2ch`). CallSubs then
  routes the sound itself and puts everything back when you stop.
- **Linux:** `bash callsubs-…-linux-installer.sh`, then CallSubs is in your applications menu.
  `--deps` installs the PipeWire tools, `--cuda` installs NVIDIA GPU speech recognition.

Then open CallSubs, press **Download** on the Home page once, and switch the subtitles on.

### Status
CallSubs grew up on Linux, where it is used every day. **Windows and macOS are new (beta):** they are built and
tested automatically, but have had little real-world use yet. Please report anything odd in the comments.
`CallSubs doctor` (Windows: `callsubs-cli doctor`) prints a check of your system that helps a lot.

Free. If it helps you, a donation keeps it going.

## Описание (русский, вторым блоком на той же странице)

**CallSubs показывает живые переведённые субтитры поверх всего: звонков, стримов, видео, игр.**
Собеседник говорит по-испански, вы читаете по-русски через секунду. Вы говорите, собеседник читает (или даже
слышит) вас на своём языке.

- Субтитры того, что играет компьютер: звонок, видео, стрим, фильм.
- Перевод на вашем компьютере, без отправки куда-либо. Можно выбрать Claude, OpenAI или другой сервис.
- Ваша речь: субтитры и перевод для собеседника.
- Озвучка перевода, оригинал тише; разные голоса для разных говорящих; на Linux с NVIDIA — клон своего голоса по 10-секундному образцу.
- Текст не дёргается, пока распознаётся. Размер, цвета, положение и сколько истории на экране — на ваш выбор.
- На Windows и macOS субтитры автоматически не попадают в демонстрацию экрана.
- Текст сессии: поиск, копирование, экспорт; ничего не сохраняется без вашего разрешения.
- Строка Claude: «субтитры крупнее, смотрим фильм с другом на испанском» — и всё настроено.
- Интерфейс на 24 языках.

**Установка:** Windows — установщик (если появится «Windows защитила ваш компьютер» → «Подробнее» → «Выполнить в
любом случае»; для озвучки — бесплатный VB-Audio Virtual Cable). macOS — перетащите в «Программы»,
при первом запуске «Настройки» → «Конфиденциальность и безопасность» → «Всё равно открыть», для звука
компьютера — бесплатный BlackHole 2ch. Linux — `bash callsubs-…-linux-installer.sh`.

**Состояние:** на Linux CallSubs работает каждый день. **Windows и macOS — новые (бета):** собираются и
проверяются автоматически, но в реальной работе пока мало. Пишите о странностях в комментариях.
