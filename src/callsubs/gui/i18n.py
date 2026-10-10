"""Control panel strings: English keys, Russian translations (``ui.language``; auto = by
``session.mine``)."""

from __future__ import annotations

RU: dict[str, str] = {
    # window / header
    "Subtitles": "Субтитры",
    "Off": "Выключено",
    "Starting…": "Запускается…",
    "On": "Работает",
    "Paused (models stay loaded)": "Выключено (модели в памяти — включится мгновенно)",
    "Stopping…": "Останавливается…",
    "Error": "Ошибка",
    "Switch subtitles on or off": "Включить или выключить субтитры",
    "Settings saved. Some changes need a restart of the subtitles:":
        "Настройки сохранены. Часть изменений вступит в силу после перезапуска:",
    "Restart now": "Перезапустить сейчас",
    # navigation
    "Home": "Главная",
    "Appearance": "Вид",
    "Translation": "Перевод",
    "Recognition": "Распознавание",
    "My speech": "Моя речь",
    "Suggestions": "Подсказки",
    "Sharing & keys": "Демонстрация и клавиши",
    "Session log": "Журнал",
    "System": "Система",
    # home
    "Status": "Состояние",
    "Preparation": "Подготовка",
    "Sound": "Звук",
    "speech": "речь",
    "silence": "тишина",
    "Languages": "Языки",
    "They speak": "Собеседник говорит",
    "I read": "Мне показывать на",
    "Auto-detect": "Определять автоматически",
    "swap languages": "поменять языки местами",
    "Mode": "Режим",
    "Translate": "Переводить",
    "Subtitles only (no translation)": "Только субтитры (без перевода)",
    "Show on screen": "Сколько текста показывать",
    "One line": "Строка",
    "Sentence": "Предложение",
    "Phrase": "Фраза",
    "Turn": "Реплика",
    "Everything": "Всё",
    "one live line, constantly updated": "одна живая строка, постоянно обновляется",
    "the last sentence": "последнее предложение",
    "everything since the last pause": "всё с последней паузы",
    "everything until I answer": "вся реплика собеседника до моего ответа",
    "everything from the start": "всё с самого начала",
    "Subtitles disappear": "Исчезновение субтитров",
    "Never": "Никогда",
    "after {n} s of silence": "через {n} с тишины",
    "Hide everything (screen sharing, screenshots)": "Скрыть всё (демонстрация экрана, скриншоты)",
    "Show example": "Показать пример",
    "Their voice from": "Звук собеседника",
    "Default output": "Весь звук компьютера",
    "Only this app": "Только приложение",
    "Colours": "Цвета",
    "fast text": "быстрый перевод",
    "refined text": "уточнённый перевод",
    "still changing": "ещё меняется",
    "Ready": "Готово",
    "first subtitles": "первые субтитры",
    "Log": "Журнал запуска",
    # steps
    "done": "готово",
    "skipped": "не нужно",
    "waiting": "ожидание",
    # appearance
    "Lane": "Дорожка",
    "Their speech (my language)": "Речь собеседника (на моём языке)",
    "My speech (their language)": "Моя речь (на языке собеседника)",
    "Reply suggestions": "Подсказки ответов",
    "Font": "Шрифт",
    "Font size": "Размер шрифта",
    "Fast text colour": "Цвет быстрого текста",
    "Refined text colour": "Цвет уточнённого текста",
    "Background": "Подложка",
    "Background opacity": "Прозрачность подложки",
    "Show the original under the translation": "Показывать оригинал под переводом",
    "Original font size": "Размер оригинала",
    "Show the previous phrase (dimmed)": "Показывать предыдущую фразу (приглушённо)",
    "Language tag (EN ⟵ RU)": "Метка языков (EN ⟵ RU)",
    "Position": "Положение",
    "Bottom": "Снизу",
    "Top": "Сверху",
    "Distance from the edge, %": "Отступ от края, %",
    "Width, % of the screen": "Ширина, % экрана",
    "Lines (phrase / sentence)": "Строк (фраза / предложение)",
    "Lines (turn / everything)": "Строк (реплика / всё)",
    "Monitor": "Монитор",
    "Where the mouse is": "Где курсор мыши",
    "Primary": "Основной",
    "A turn ends after silence, s": "Реплика заканчивается после тишины, с",
    "Visible": "Показывать",
    # translation
    "Fast translation": "Быстрый перевод",
    "Engine": "Движок",
    "Local (Hy-MT2) — fast, free, private": "Локальный (Hy-MT2) — быстро, бесплатно, приватно",
    "Hybrid: local + Claude for finals": "Гибрид: локальный + Claude для финалов",
    "Claude session (claude CLI)": "Сессия Claude (claude CLI)",
    "Claude API (key)": "Claude API (ключ)",
    "Auto": "Автоматически",
    "None — subtitles only": "Нет — только субтитры",
    "Local model": "Локальная модель",
    "Update partial translations every, ms (GPU)": "Обновлять быстрый перевод каждые, мс (GPU)",
    "Context: previous phrases": "Контекст: предыдущих фраз",
    "Translate my partial speech": "Переводить мою речь до конца фразы",
    "Careful pass": "Вдумчивый перевод",
    "Re-translate finished sentences carefully and replace them":
        "Переводить законченные предложения тщательнее и заменять их на экране",
    "Same local model with more context": "Та же локальная модель с бóльшим контекстом",
    "Suggestion model (Qwen3-4B) as editor": "Модель подсказок (Qwen3-4B) как редактор",
    "Claude session (subscription)": "Сессия Claude (подписка)",
    "Wait before refining the newest sentence, s": "Ждать перед уточнением последнего предложения, с",
    "Max block size, characters": "Размер блока, символов",
    "Context: earlier refined blocks": "Контекст: сколько прошлых блоков учитывать",
    "Session text": "Текст сессии",
    "no translation": "без перевода",
    "local translation": "локальный перевод",
    "local + Claude": "локальный + Claude",
    "Claude session": "сессия Claude",
    "Works in the Phrase, Turn and Everything modes.": "Работает в режимах «Фраза», «Реплика» и «Всё».",
    # recognition
    "Device": "Устройство",
    "Automatic": "Автоматически",
    "NVIDIA GPU (CUDA)": "Видеокарта NVIDIA (CUDA)",
    "CPU": "Процессор",
    "Recognition step on the GPU, ms": "Шаг распознавания на GPU, мс",
    "smaller = earlier words, more load": "меньше — раньше слова, больше нагрузка",
    "Voice detection sensitivity": "Чувствительность к голосу",
    "Pause that ends a phrase, ms": "Пауза, завершающая фразу, мс",
    "Pause after a finished sentence, ms": "Пауза после законченного предложения, мс",
    "Longest phrase, s": "Самая длинная фраза, с",
    # my speech
    "Translate my speech for the other side": "Переводить мою речь для собеседника",
    "Microphone": "Микрофон",
    "Default microphone": "Микрофон по умолчанию",
    "While this is off the microphone is not opened at all: nothing is recorded or analysed.":
        "Пока выключено, микрофон вообще не открывается: ничего не записывается и не анализируется.",
    "Hide my lane when it hears the other side (echo filter)":
        "Не показывать мою дорожку, если она слышит собеседника (фильтр эха)",
    "Mic gate while they speak, dBFS": "Порог микрофона, пока говорит собеседник, dBFS",
    # assist
    "Suggest short replies (local model, visible only to me)":
        "Подсказывать короткие ответы (локальная модель, видно только мне)",
    "Suggestion language": "Язык подсказок",
    "Mine": "Мой",
    "Theirs": "Собеседника",
    "Show for, s": "Показывать, с",
    # sharing & keys
    "Detect screen sharing automatically": "Определять демонстрацию экрана автоматически",
    "While sharing": "Во время демонстрации",
    "Apply the sharing preset": "Применять пресет «Демонстрация»",
    "Hide everything": "Скрыть всё",
    "Hotkeys": "Горячие клавиши",
    "Toggle their lane": "Вкл/выкл дорожку собеседника",
    "Toggle my lane": "Вкл/выкл мою дорожку",
    "Sharing preset": "Пресет «Демонстрация»",
    "Hide all": "Скрыть всё",
    "Next display mode": "Следующий режим показа",
    "Suggestions on/off": "Подсказки вкл/выкл",
    "Pause": "Пауза",
    "Quit": "Выход",
    "Hotkeys apply after a restart.": "Горячие клавиши применяются после перезапуска.",
    # log
    "Save the text (recognised, fast and refined translation, timings)":
        "Сохранять текст (распознанный, быстрый и уточнённый перевод, задержки)",
    "Save the sound of the other side": "Сохранять звук собеседника",
    "Keep sessions, days (0 = forever)": "Хранить сессии, дней (0 — всегда)",
    "Open sessions folder": "Открыть папку сессий",
    "Open the app log": "Открыть лог приложения",
    "Stays on this computer. Nothing is written unless enabled here.":
        "Хранится только на этом компьютере. Без этих галочек ничего не пишется.",
    "Current session": "Текущая сессия",
    # system
    "Keep models loaded after switching off, min": "Держать модели в памяти после выключения, мин",
    "Show start-up progress on screen": "Показывать подготовку на экране",
    "Closing the window keeps subtitles running (tray icon)": "Закрытие окна не выключает субтитры (значок в трее)",
    "Interface language": "Язык интерфейса",
    "Check the system": "Проверить систему",
    "Show window": "Показать окно",
    "Quit CallSubs": "Выйти из CallSubs",
    "CallSubs keeps running in the tray.": "CallSubs продолжает работать в трее.",
    "Display mode": "Режим показа",
    "Close": "Закрыть",
    "Saved": "Сохранено",
    "Invalid value": "Неверное значение",
}


class Tr:
    def __init__(self, lang: str = "en") -> None:
        self.lang = lang

    def __call__(self, text: str, **kw: object) -> str:
        out = RU.get(text, text) if self.lang == "ru" else text
        return out.format(**kw) if kw else out


def ui_lang(setting: str, mine: str) -> str:
    if setting in ("ru", "en"):
        return setting
    return "ru" if mine in ("ru", "uk", "be") else "en"
