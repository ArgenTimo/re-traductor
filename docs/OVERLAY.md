# Оверлей субтитров

## 1. Требования к окну

- Прозрачный фон, рисуется только текст и плашка.
- Всегда поверх обычных окон (включая развёрнутые; для полноэкранных — по возможности).
- Не принимает ввод мыши и клавиатуры, не получает фокус, не показывается в панели задач/alt-tab.
- Одно окно на дорожку (у дорожек разные мониторы/позиции), размер окна = область плашки, а не весь экран (меньше нагрузки на композитор).
- HiDPI: размеры в логических пикселях, учёт масштаба монитора.

## 2. Выбор бэкенда

```
XDG_SESSION_TYPE=wayland:
  если композитор поддерживает zwlr_layer_shell_v1 (проверка через wayland-info или gtk4-layer-shell is_supported) → layershell
  иначе (GNOME/Mutter) → x11 через XWayland (QT_QPA_PLATFORM=xcb) + предупреждение один раз
XDG_SESSION_TYPE=x11 → x11
Переопределение: [overlay].backend = "layershell" | "x11"
```

### 2.1 `layershell` — GTK4 + gtk4-layer-shell
- Процесс перезапускает себя с `LD_PRELOAD=<путь к libgtk4-layer-shell.so>` (требование библиотеки — загрузка до libwayland-client), путь ищется через `ldconfig -p` или стандартные каталоги.
- На окно дорожки: `Gtk4LayerShell.init_for_window`, `set_layer(OVERLAY)`, `set_keyboard_mode(NONE)`, `set_namespace("callsubs-<lane>")`, якоря по `anchor` (bottom/top + центр через отсутствие левого/правого якоря), `set_margin(BOTTOM, px)`, `set_monitor(GdkMonitor)`, `set_exclusive_zone(-1)` (не сдвигать другие окна).
- Click-through: после `realize` → `surface.set_input_region(cairo.Region())` (пустой регион).
- Отрисовка: `Gtk.Label` с Pango-разметкой или `Gtk.DrawingArea` + Cairo (предпочтительно — полный контроль над обводкой текста и скруглённой плашкой), CSS для прозрачности окна `window { background: transparent; }`.

### 2.2 `x11` — PySide6 (xcb, в т.ч. XWayland на GNOME)
- Флаги: `Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus | Qt.X11BypassWindowManagerHint` (последний — опция `overlay.x11_bypass_wm`, по умолчанию выкл: на одних WM помогает быть над полноэкранными, на других ломает позиционирование).
- `setAttribute(WA_TranslucentBackground)`, `WA_ShowWithoutActivating`.
- Дополнительно через `python-xlib`: `_NET_WM_STATE_ABOVE`, `_NET_WM_STATE_SKIP_TASKBAR`, `_NET_WM_STATE_SKIP_PAGER`, `_NET_WM_WINDOW_TYPE_NOTIFICATION` (ставится до map; иначе Mutter вешает `DEMANDS_ATTENTION`, DL-10; `DOCK` — если notification перекрывается), пустая input shape (`XShapeCombineRectangles` с `ShapeInput`) — на случай, если `WindowTransparentForInput` не сработал в XWayland.
- Позиционирование: геометрия выбранного `QScreen` (на XWayland координаты мониторов приходят корректно при одинаковом масштабе; при дробном масштабе — **[Фаза 0]** проверить).
- Трей: `QSystemTrayIcon` (на GNOME нужен extension AppIndicator — `doctor` предупреждает).

### 2.3 v1.1: `gnome-extension`
GNOME Shell extension (GJS), подключается к тому же `overlay.sock` и рисует `St.Label` в `Main.layoutManager.uiGroup` — нативно поверх всего, включая полноэкранные окна. Вне v1.

## 3. Рендеринг текста

- Шрифт по умолчанию: системный sans (`Inter`, `Noto Sans` как fallback), вес 600, обводка 2 px чёрным (через Cairo stroke) + плашка `rgba(0,0,0,0.55)` с радиусом 10 px, внутренние отступы 12×8 px.
- Перенос по словам, максимум `max_lines` строк текущего высказывания (по умолчанию 2; сообщение может задать своё — режимы `turn`/`all`): при переполнении показываются **последние** строки (текст «уезжает» вверх), т.к. важен самый свежий кусок речи.
- Слова внутри диапазонов `refined` — цветом `refined_color` (уточнено вдумчивым переводом), остальные — `color`; нестабильный хвост — курсивом (DL-42).
- Дорожка `notice` — короткая строка подготовки при старте, мельче и серым, на месте `incoming` (DL-44).
- Стиль дорожки: свой шрифт (`font_family`), начертание (`bold`), цвет оригинала, непрозрачность предыдущей фразы, толщина и цвет обводки, скругление плашки.
- **Режим перемещения** (DL-47): `move_mode` → окна принимают мышь (X11: входная форма на всё окно; layer-shell: input region = вся поверхность, позиция — отступы от левого/верхнего края), пунктирная рамка, заглушка для пустой видимой дорожки; после отпускания — `moved`. Выключение возвращает пустую входную форму (клики насквозь; проверено на X11). Layer-shell-ветка на машине разработки не запускалась.
- Под переводом (опция `show_source`) — оригинал меньшим кеглем, серым, максимум 1 строка с обрезкой слева («…как прошли выходные»).
- Предыдущее финальное высказывание — над текущим, 70 % непрозрачности, 1 строка.
- Изменение текста: перерисовка только изменённой части не нужна (дёшево и так), но размеры плашки анимируются (120 мс ease-out), чтобы не дёргалось.
- Затухание: `clear` → opacity 1 → 0 за 400 мс.

## 4. Видимость и режим демонстрации экрана

Состояние на дорожку: `visible: bool`, `monitor: str|None`, `anchor`, `margin_pct`. Хранится в core (источник правды), overlay применяет `visibility`/`placement`.

Пресет «Демонстрация» (`share_mode`), конфиг `[share_mode]`:
```toml
[share_mode]
incoming = "move:HDMI-A-1"   # "hide" | "move:<монитор>" | "keep"
outgoing = "keep"
```
- `auto` (по умолчанию): если мониторов > 1 → `incoming = move:<монитор, отличный от монитора outgoing>`, иначе `incoming = hide`; `outgoing = keep`.
- Повторное включение пресета восстанавливает сохранённые состояния.
- В трее и `ctl status` видно, активен ли пресет.

Ограничение (из DESIGN §7): на одном мониторе нельзя показать дорожку «только мне» при демонстрации всего экрана. Если шарится отдельное окно — оверлей в захват не попадает вообще. v1.1 — виртуальная камера с вжиганием `outgoing`.

## 5. Горячие клавиши

`hotkeys.py` в core:
1. XDG Desktop Portal `GlobalShortcuts` через `dbus-fast`: `CreateSession` → `BindShortcuts` (id: `toggle-incoming`, `toggle-outgoing`, `share-mode`, `pause`, `quit`, с предпочтительными сочетаниями из конфига) → сигнал `Activated`. Пользователь подтверждает сочетания в системном диалоге при первом запуске.
2. X11-сессия без портала: `python-xlib` `XGrabKey` на root-окне.
3. Иначе: `doctor` печатает команды `callsubs ctl toggle incoming` и т. п. для ручной привязки в настройках DE.

## 5a. Состояние реализации

- `x11` (PySide6): проверен на GNOME 46 X11 — тип окна NOTIFICATION, `_NET_WM_STATE_ABOVE/SKIP_*`, пустая input shape, фокус не меняется (`tests/unit/test_overlay.py::test_x11_window_is_click_through_and_does_not_steal_focus`, `@gui`); рендер проверяется и без дисплея на платформе Qt `offscreen`.
- `layershell` (GTK4 + gtk4-layer-shell): написан, **не запускался** — на машине разработки нет layer-shell-композитора. Чек-лист ниже обязателен на KDE/Sway.
- Трей — отдельный процесс (работает с обоими бэкендами).

## 6. Проверка вручную (чек-лист для каждого окружения)

- Текст виден поверх браузера в обычном и развёрнутом режиме; поверх полноэкранного видео (желательно).
- Клик сквозь субтитр попадает в окно под ним.
- Фокус клавиатуры не уходит при появлении субтитра.
- В OBS/при демонстрации экрана в Meet субтитры видны (дорожки, которые видимы), при `share_mode` — нужная дорожка исчезает/переезжает.
- Масштаб 100 % и 150 %.
