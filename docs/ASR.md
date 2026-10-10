# Распознавание речи и сегментация

## 1. Интерфейс

```python
class StreamingASR(Protocol):
    name: str
    language: str                       # BCP-47 / ISO-639-1: "en", "ru"
    sample_rate: int = 16000

    def accept(self, pcm: np.ndarray) -> None: ...          # float32 [-1,1], любой размер
    def poll(self) -> ASRUpdate | None: ...                  # partial/final, неблокирующий
    def finalize(self) -> str: ...                           # сброс хвоста на границе высказывания
    def reset(self) -> None: ...                             # новое высказывание, очистка кэшей
    def realtime_factor(self) -> float: ...                  # для health

@dataclass
class ASRUpdate:
    text: str
    stable_len: int      # префикс, который уже не изменится (для RNNT = len(text) кроме последнего слова)
    is_endpoint: bool    # endpoint-детектор движка
```

Одна инстанция на дорожку; язык фиксирован при создании (`incoming` = язык собеседника, `outgoing` = мой).

## 2. Бэкенды

### 2.1 `sherpa-nemotron` (по умолчанию, CPU)
- Рантайм: `sherpa-onnx` **≥ 1.13.4** (Python wheel), `OnlineRecognizer` (transducer).
- Модель: Nemotron 3.5 ASR Streaming 0.6B, INT8 ONNX (encoder/decoder/joiner + tokens), ~650 МБ. Ищем готовый экспорт в моделях sherpa-onnx (k2-fsa) на Hugging Face; если нет — экспорт из NeMo скриптом `scripts/export_nemotron_onnx.py` (Фаза 0).
- Модели: `csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{160,320}ms-int8-2026-06-11` (готовый экспорт k2-fsa; чанк зашит в ONNX, отдельная модель на размер чанка).
- Параметры: `chunk_ms` 320 для обеих дорожек по умолчанию (DL-1; 160 — опция при запасе CPU), одна модель в памяти на обе дорожки, если чанк совпадает (DL-2), `num_threads = max(threads_incoming, threads_outgoing)`, `decoding_method=greedy_search`. `feature_dim` (128) читается из метаданных модели. Endpoint-детектор sherpa-onnx выключен: границы — по VAD (см. §3), т.к. reset по endpoint ломает распознавание (DL-4).
- **Язык:** модель обусловливается языком через prompt-вектор; в sherpa-onnx — per-stream: `stream.set_option("language", "ru")` (DL-3). Допустимые коды — ключи `prompt_dictionary` из метаданных encoder; `auto`/пусто — автоопределение. Если язык дорожки не в словаре — бэкенд не выбирается (`auto` → whisper-chunked).
- Поддерживаемые «готовые» языки (по карточке/обзорам): en, es, fr, it, pt, nl, de, tr, ru, uk, ar, hi, ja, ko, vi и др. Для остальных — fallback.

### 2.1a `sherpa-nemotron` на NVIDIA GPU (CUDA) — DL-26
- `asr.device = auto | cpu | cuda`. `auto` выбирает CUDA, если установлена CUDA-сборка sherpa-onnx (`scripts/enable-cuda-asr.sh`: `sherpa-onnx 1.13.8+cuda12.cudnn9` + рантайм из `nvidia-*-cu12`), `nvidia-smi` работает и скачана fp32-модель `nemotron-3.5-320ms-fp32` (2.5 ГБ; int8-операции CUDA-провайдер не поддерживает — с int8 RTF 3.8).
- Библиотеки CUDA/cuDNN подгружаются из wheel'ов через `ctypes` (`RTLD_GLOBAL`), без `LD_LIBRARY_PATH`.
- Ограничения рантайма: CUDA-распознаватель падает («double free or corruption»), если им пользуются из **нескольких потоков ОС** (даже строго по очереди) → все его вызовы идут через один выделенный поток `asr-cuda`; pip-`onnxruntime` нельзя грузить в тот же процесс → Silero VAD считается через `sherpa_onnx.VadModel` (окно 576 = 64 контекста + 512); уничтожение сессии сборщиком мусора на выходе тоже падает → `callsubs` после штатного завершения выходит через `os._exit`.
- Замер (`bench asr`, load 27–28 из-за работы пользователя): RTF двух дорожек **0.33** (CPU int8 в тех же условиях — 0.93), WER en 8.4 %, ru 14.2 %, первый partial p50 0.7 с.

### 2.2 `nemo-gpu` (NVIDIA GPU)
- **Статус:** реализован по API NeMo cache-aware streaming (`conformer_stream_step`, язык через `prompt_index` из `prompt_dictionary` модели), но **не проверен** на машине разработки — драйвер NVIDIA в рассинхроне (см. PROGRESS). Любая ошибка воркера → исключение, `auto` его выбирает только при рабочем CUDA и установленном NeMo.
- Отдельный процесс `python -m callsubs.asr.nemo_gpu` (extra `gpu`: `nemo_toolkit[asr]`, torch CUDA). IPC — `multiprocessing` Pipe с numpy-буферами.
- Cache-aware streaming через `conformer_stream_step`, `att_context_size` из пресетов модели (80/160/320/560/1120 мс). Оба потока (incoming/outgoing) — батч из двух.
- Выбирается `auto`, если `torch.cuda.is_available()` и VRAM ≥ 3 ГБ свободно.

### 2.3 `whisper-chunked` (fallback)
- `faster-whisper`, модель `large-v3-turbo` (int8 на CPU, float16 на GPU).
- Псевдостриминг: каждые 500 мс перераспознаём буфер текущего высказывания (≤ 15 с), «local agreement» двух последних гипотез даёт `stable_len`; `vad_filter=False` (VAD уже снаружи), `condition_on_previous_text=False`, `no_speech_threshold=0.6`.
- Используется для языков вне Nemotron и как аварийный путь.

### 2.3a `provider:<имя>` — сторонний API распознавания (DL-49)
Любой OpenAI-совместимый `/audio/transcriptions` (OpenAI Whisper, Groq, локальный faster-whisper-server/speaches, whisper.cpp server). Тот же псевдостриминг, что у `whisper-chunked`: растущая фраза досылается каждые `partial_step_sec` (согласие двух гипотез → стабильный префикс), на паузе — финал целиком; `partial_step_sec = 0` — только финал (дешевле, но без живых слов). Звук уходит этому сервису — только по явному выбору для дорожки.

### 2.4 Опционально: `parakeet-en` для incoming при `their=en`
- Nemotron Speech Streaming EN / Parakeet-unified-en — англоязычные, быстрее и точнее на английском. `asr.incoming_model = "auto"` выбирает их, если язык собеседника `en` и модель скачана.

### Замеры (`callsubs bench asr`, Ryzen 9 5900HX, load ≈ 1, фикстуры без фраз с цифрами — DL-20)

| Конфигурация | WER en | WER ru | RTF (2 дорожки) | первый partial p50 en/ru | финал после конца речи p50 |
|---|---|---|---|---|---|
| Nemotron 320 мс, общая модель (по умолчанию) | 7.4 % | 15.2 % | 0.28 / 0.28 | 0.94 / 0.74 с | 0.62 с |
| Nemotron 160 мс | 7.6 % | 16.6 % | 0.52 / 0.52 | 0.77 / 0.67 с | 0.62 с |

`modified_beam_search` для NeMo-трансдьюсеров sherpa-onnx не поддерживает (`Unsupported decoding method`).

### Выбор `auto`
```
если GPU CUDA и extra gpu установлен → nemo-gpu
иначе если язык поддерживается Nemotron и sherpa-onnx модель есть → sherpa-nemotron
иначе → whisper-chunked
```

## 3. VAD и сегментация

- **Silero VAD v5 ONNX** (`onnxruntime`, 512 сэмплов = 32 мс), порог 0.5, гистерезис: start при 3 кадрах речи подряд (~96 мс), end при `pause_ms` тишины.
- **Segmenter** (на дорожку) — конечный автомат из ARCHITECTURE §5:
  - ASR-стрим непрерывный для всех бэкендов; высказывание = текст стрима от смещения `offset` (DL-4). `asr.reset()` — когда тишина ≥ `reset_after_silence_sec` (3 с) и стрим старше `reset_min_stream_sec` (60 с); если же говорящий не делает таких пауз, то стрим старше `reset_force_stream_sec` (120 с) сбрасывается в любой паузе длиннее окна позднего хвоста (1 с) — иначе память и стоимость декода растут неограниченно (DL-27). Тишина считается от фактического конца речи.
  - `SILENCE → SPEECH`: открыть высказывание, `offset` = текущая длина текста стрима.
  - В `SPEECH`: пробрасывать `partial`, отслеживать `stable_len`.
  - `SPEECH → SILENCE` (VAD `pause_ms` **или** `is_endpoint`): эмит `final` с текстом `[offset:]`, `offset` сдвигается в конец.
  - Поздний хвост (DL-5): текст, пришедший в SILENCE в течение `late_tail_ms` (1000 мс) после финала, дописывается к закрытому высказыванию (новая ревизия финала и повторный финальный перевод).
  - Принудительный разрез: если длительность > `max_utt_sec` (12 с) или слов > `max_words` (40): найти последнюю границу предложения (`.?!…` либо запятую, если предложения нет) **внутри стабильного префикса**; эмитить `final` до неё, остаток стать началом нового высказывания (без сброса ASR — смещение по тексту).
- Подача в ASR (DL-13): в длинной тишине аудио в ASR не подаётся (экономия CPU); при открытии высказывания отдаём в ASR последние `preroll_ms` (200 мс) до срабатывания VAD (кольцевой буфер), чтобы не терять начало слова; после конца речи подача продолжается ещё 1.5 с, чтобы модель выдала поздний хвост.
- Практика: паузы короче ~0.9 с (`pause_ms` 600 + спад вероятности Silero ~0.2–0.3 с) не разделяют высказывания.

## 4. Пунктуация и нормализация

Nemotron/Parakeet выдают пунктуацию и регистр; на стриминге пунктуация иногда ставится не на месте — перед переводом нормализуем пробелы, убираем повтор пунктуации. Whisper — как есть.

## 5. Метрики

На дорожку: RTF (время декода / длительность аудио), задержка «конец речи → final», размер очереди (мс аудио). При `backlog > 1.5 с` на `outgoing` — режим «только финалы»; на `incoming` — предупреждение `degraded` и рекомендация в трее.

## 6. Бенчмарк (`callsubs bench asr`)

Прогон WAV-фикстур (`tests/fixtures/{en,ru}/*.wav` + эталонные `.txt`) в режиме реального времени (подача с темпом 1x) и ускоренном; вывод: WER, RTF, p50/p95 задержки первого partial и final. Используется в Фазе 0 для выбора бэкенда и в CI (ускоренный режим).
