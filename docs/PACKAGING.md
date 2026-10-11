# Сборка и установка на любое устройство (план, после остальных задач)

Статус: **Linux `.sh` — сделан (DL-82)**; Windows и macOS — в работе (DL-93: этап 1 — пути, сокеты, процессы, llama.cpp — сделан). Из исходников по-прежнему работают `scripts/install-system-deps.sh` + `scripts/install-desktop.sh`.

## 0. Linux: один файл-установщик (сделано)

`scripts/build-linux-installer.sh` → `dist/callsubs-<версия>-linux-installer.sh` (~0.6 МБ): заголовок на bash + архив (wheel, ярлык, значок, помощники зависимостей), sha256 архива вшит в заголовок и проверяется перед распаковкой. Ставит для текущего пользователя без root: `uv tool install` (Python 3.12), ярлык в меню, значок; печатает команды системных пакетов для своего дистрибутива; `--deps` ставит их (sudo — только после вопроса), `--cuda` — проверенная CUDA-сборка sherpa-onnx, `--models` — модели сразу, `--uninstall` — удалить (настройки и модели остаются), `--extract DIR` — только распаковать. Если нет `uv` — показывает официальную команду установки и запускает её только по согласию. Проверено: установка в отдельный домашний каталог, ярлык, `callsubs --help`, `doctor`, удаление, отказ на повреждённом файле.

## 1. Цели

- Linux: один файл `.sh`-установщик (и/или AppImage), который ставит приложение и печатает/выполняет команды для системных зависимостей.
- Windows: архив `CallSubs-win64.zip` со всем нужным (exe, llama-server, драйвер виртуального аудио — ссылкой/инсталлятором, если лицензия не позволяет вложить) и инструкцией.
- macOS: `.app` в `.dmg` (Apple Silicon + Intel), подписанный и нотаризованный.
- Модели в сборку не вкладываются (гигабайты): скачиваются при первом запуске с закреплёнными sha256, как сейчас.

## 2. Что придётся портировать (сейчас Linux-only)

| Подсистема | Linux (есть) | Windows | macOS |
|---|---|---|---|
| Захват звука системы | PipeWire monitor (`parec`/`pw-record`) | WASAPI loopback (`pyaudiowpatch` / `soundcard`) | ScreenCaptureKit (13+) или драйвер BlackHole |
| Перехват / виртуальный микрофон | временные модули pipewire-pulse | VB-Audio Virtual Cable (сторонний драйвер) / Voicemeeter | BlackHole 2ch |
| Оверлей поверх всего, клики насквозь | Qt xcb + XShape / layer-shell | Qt + `WS_EX_LAYERED | WS_EX_TRANSPARENT`, `WDA_EXCLUDEFROMCAPTURE` (окно не попадает в захват!) | Qt + `NSWindow.level`, `sharingType = none` (не попадает в захват) |
| Горячие клавиши | portal / XGrabKey | `RegisterHotKey` | `CGEventTap` (нужно разрешение «Мониторинг ввода») |
| Окно трансляции | X11 композитинг | Windows Graphics Capture | ScreenCaptureKit |
| Перевод | llama.cpp Vulkan/CUDA | llama.cpp CUDA/Vulkan (релизные .exe) | llama.cpp Metal |
| ASR | sherpa-onnx CPU/CUDA | sherpa-onnx (колёса win_amd64, DirectML/CUDA) | sherpa-onnx (CoreML) |

Замечание: на Windows и macOS окно можно **исключить из захвата экрана** системными флагами — там «мои субтитры не видны при демонстрации» решается проще, чем на Linux (DESIGN §7).

## 3. Инструменты сборки

- Python → PyInstaller (onedir) или Nuitka; PySide6 поддерживается обоими. Отдельные окружения тяжёлых движков (клон голоса) — докачиваемые компоненты, не в основной сборке.
- Linux: `.sh`-самораспаковка (makeself) с `uv`-окружением внутри, или AppImage (python-appimage); Flatpak — позже (PipeWire-перехват из песочницы ограничен).
- Windows: PyInstaller + Inno Setup (ярлыки, автозапуск по желанию); проверка SmartScreen — подпись кода.
- macOS: py2app/PyInstaller `.app`, `codesign`, `notarytool`, `create-dmg`; права: микрофон, запись экрана, мониторинг ввода.
- CI: GitHub Actions матрица (ubuntu-24.04, windows-2022, macos-14) — сборка + smoke-тест `callsubs doctor --json`.

## 4. Вспомогательные технологии и команды установки

### Linux (уже работает)
Ubuntu / Debian:
```bash
sudo apt install pipewire-pulse pulseaudio-utils pipewire-bin python3-xlib libxcb-cursor0 \
  libgl1 libegl1 libvulkan1 mesa-vulkan-drivers ffmpeg
# NVIDIA (ускорение распознавания на GPU): драйвер ≥ 550 из «Дополнительные драйверы» / ubuntu-drivers
# layer-shell (KDE/Sway/Hyprland): sudo apt install gir1.2-gtk4layershell-1.0 libgtk4-layer-shell0
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv
```
Fedora:
```bash
sudo dnf install pipewire-pulseaudio pulseaudio-utils pipewire-utils python3-xlib xcb-util-cursor \
  mesa-vulkan-drivers vulkan-loader ffmpeg-free
```
Arch:
```bash
sudo pacman -S pipewire-pulse libpulse pipewire python-xlib xcb-util-cursor vulkan-icd-loader ffmpeg
```
Затем: `callsubs models download` (≈1.8 ГБ) и `callsubs doctor`. Клон голоса — кнопкой в панели (≈6 ГБ, PyTorch).

### Windows (план)
В архив: `CallSubs.exe` (PyInstaller), `llama-server.exe` (+ CUDA/Vulkan DLL из релиза llama.cpp), `install.ps1`. Отдельно (ссылки/инсталляторы): VB-Audio Virtual Cable (виртуальный микрофон; бесплатный, распространение — по их лицензии), Microsoft Visual C++ Redistributable 2015–2022, драйвер NVIDIA (для GPU). Инструкция: распаковать → `install.ps1` (ярлык, проверка зависимостей) → первый запуск качает модели.

### macOS (план)
```bash
brew install --cask blackhole-2ch     # виртуальный звук/микрофон
brew install ffmpeg
```
Дальше — `.dmg`; при первом запуске выдать разрешения (микрофон, запись экрана, мониторинг ввода).

## 5. Порядок работ

1. Абстракция платформенного слоя (захват, маршрутизация, оверлей-флаги, горячие клавиши) за интерфейсами — как уже сделано для движков.
2. Windows-реализация + сборка + CI; затем macOS.
3. Linux `.sh`/AppImage — когда платформенный слой выделен (чтобы сборки были одинаковыми по структуре).
4. Документация установки для каждой ОС (из §4) — в README и на странице релиза.
