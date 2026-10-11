# Сборка и установка на любое устройство

Статус: **сборки для Linux, Windows и macOS готовы (DL-82, DL-93…DL-97)**; Windows и macOS — бета: собираются и проверяются в GitHub Actions, вживую не проверялись. Порядок выпуска — §6. Из исходников по-прежнему работают `scripts/install-system-deps.sh` + `scripts/install-desktop.sh`.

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


## 6. Сборки и выпуск на itch.io (DL-97)

Что получается (`dist/`):

| Файл | Система | Что внутри |
|---|---|---|
| `CallSubs-<v>-windows-setup.exe` | Windows 10 2004+ / 11, x64 | установщик Inno Setup: для текущего пользователя, без прав администратора, ярлыки, удаление; в конце предлагает открыть страницу VB-Audio Virtual Cable |
| `CallSubs-<v>-windows-portable.zip` | то же | та же папка без установки |
| `CallSubs-<v>-macos-arm64.dmg` | macOS 13+, Apple Silicon | `CallSubs.app` (подпись ad hoc), ссылка на «Программы», «Read me first.txt» (BlackHole, первый запуск) |
| `callsubs-<v>-linux-installer.sh` | Linux с PipeWire | установщик DL-82 |

- Один PyInstaller-спек на все системы (`packaging/pyinstaller/callsubs.spec`): папка с программой `CallSubs` (окно; на Windows ещё консольная `callsubs-cli.exe`). Свои процессы ядро запускает той же программой: `CallSubs --module callsubs.overlay …` (`packaging/pyinstaller/entry.py`, `proc.module_argv`). Модели не вкладываются — скачиваются при первом запуске.
- Значки и обложка itch.io — `scripts/make_icons.py` (из `packaging/callsubs.svg`; ICO и ICNS пишутся сами, без внешних программ).
- Intel Mac не собирается: у onnxruntime нет свежей сборки для Intel macOS.
- Подписи кода нет: Windows один раз покажет SmartScreen («Подробнее → Выполнить в любом случае»), macOS — «Всё равно открыть» в настройках. С сертификатом (Windows) и Apple Developer ID (macOS) это уходит — шаги подписи добавляются в `build-windows.ps1` / `build-macos.sh`.
- Что нельзя вложить и потому только по ссылке: VB-Audio Virtual Cable (лицензия запрещает распространять), BlackHole (ставится как драйвер с подтверждением пользователя).

### Порядок выпуска
1. Один раз: создать репозиторий на GitHub и отправить туда код (`git remote add origin …; git push -u origin master`). GitHub Actions (`.github/workflows/release.yml`) на каждом push гоняет тесты на Linux, Windows и macOS.
2. Один раз: на itch.io → Dashboard → Create new project; поля и описание — `packaging/itch/page.md`, обложка — `packaging/icons/itch-cover.png`. Ключ для загрузки: itch.io → Settings → API keys → Generate; в GitHub → Settings → Secrets and variables → Actions: секрет `BUTLER_API_KEY`, переменная `ITCH_TARGET` = `<имя на itch>/callsubs`.
3. Выпуск: поднять `version` в `pyproject.toml`, коммит, `git tag v<версия> && git push --tags`. Actions соберут все файлы (артефакты запуска) и, если ключ задан, отправят их на itch.io по каналам `windows`, `windows-portable`, `mac`, `linux`.
4. Без GitHub: собрать на каждой системе самому (`scripts/build-windows.ps1`, `scripts/build-macos.sh`, `scripts/build-linux-installer.sh`), положить файлы в `dist/` и `ITCH_TARGET=<имя>/callsubs bash scripts/itch-publish.sh` (после `butler login`); `--dry-run` показывает, что уйдёт.
