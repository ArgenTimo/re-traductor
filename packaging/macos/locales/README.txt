CallSubs for macOS (Apple Silicon: M1 and newer, macOS 13+)
=============================================================

1. Drag CallSubs into Applications.

2. The first start. CallSubs is free and not sold through Apple, so macOS asks once:
   - open CallSubs from Applications; if macOS says it cannot check the app,
     open System Settings → Privacy & Security, scroll down and click "Open Anyway";
   - allow the microphone when asked (only needed for translating your own speech).

3. The computer's sound. macOS cannot record what the speakers play without a small free
   driver, BlackHole 2ch:
   - download it from https://existential.audio/blackhole/  (or: brew install --cask blackhole-2ch);
   - nothing else to set up: CallSubs switches the sound through BlackHole while the subtitles
     are on and plays it to your speakers itself; when you switch them off, everything is as before.
   For dubbing your voice into a call, also install BlackHole 16ch and choose "BlackHole 16ch"
   as the microphone in the call app.

4. On the first start CallSubs downloads the speech and translation models (about 1.8 GB, once).
   After that everything runs on this Mac; nothing is sent anywhere unless you choose a cloud service.

Your subtitles are left out of screen sharing and screenshots automatically.
Questions and bug reports: the CallSubs page on itch.io.


CallSubs для macOS (Apple Silicon: M1 и новее, macOS 13+)
==========================================================

1. Перетащите CallSubs в «Программы».

2. Первый запуск. CallSubs бесплатный и не продаётся через Apple, поэтому macOS один раз спросит:
   - откройте CallSubs из «Программ»; если macOS пишет, что не может проверить программу,
     откройте «Системные настройки» → «Конфиденциальность и безопасность», прокрутите вниз
     и нажмите «Всё равно открыть»;
   - разрешите микрофон, когда попросит (нужен только для перевода вашей собственной речи).

3. Звук компьютера. macOS не умеет записывать то, что играют колонки, без маленького бесплатного
   драйвера BlackHole 2ch:
   - скачайте его с https://existential.audio/blackhole/  (или: brew install --cask blackhole-2ch);
   - больше ничего настраивать не нужно: пока субтитры включены, CallSubs пропускает звук через
     BlackHole и сам играет его в колонки; когда выключите — всё как было.
   Для озвучки своей речи в звонок поставьте ещё BlackHole 16ch и выберите «BlackHole 16ch»
   микрофоном в программе звонка.

4. При первом запуске CallSubs скачивает модели распознавания и перевода (около 1,8 ГБ, один раз).
   Дальше всё работает на этом Mac; ничего никуда не отправляется, если вы сами не выберете облачный сервис.

Ваши субтитры автоматически не попадают в демонстрацию экрана и на скриншоты.
Вопросы и ошибки — на странице CallSubs на itch.io.
