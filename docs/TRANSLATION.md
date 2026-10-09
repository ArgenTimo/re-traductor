# Перевод

## 1. Интерфейс

```python
class Translator(Protocol):
    name: str
    async def start(self) -> None: ...
    def translate(self, req: MTRequest) -> AsyncIterator[str]: ...   # каждое значение — ПОЛНЫЙ перевод на текущий момент; последнее — итог
    async def close(self) -> None: ...
    def supports(self, src: str, dst: str) -> bool: ...

@dataclass
class MTRequest:
    lane: Lane
    utt_id: int
    revision: int
    src_lang: str; dst_lang: str
    text: str                 # текущее высказывание целиком
    final: bool
    context: list[tuple[str, str]]   # последние N (src, dst) финальных пар этой дорожки (для связности)
    glossary: dict[str, str]
```

Планирование (DL-15): не «новое задание отменяет старое», а **одно промежуточное задание в полёте на дорожку, побеждает последний текст**: следующее стартует после завершения текущего (полный перевод фразы занимает 0.4–1.2 с, дольше дебаунса — при отмене промежуточные не завершались бы никогда). Отмена (`Task.cancel()` → закрытие HTTP-стрима / убийство хода `claude`) — только когда пришёл финал с другим текстом. Финальное задание не отменяется промежуточными. Реализация — `mt/scheduler.py` (`LaneTranslator`).

## 2. Бэкенды

### 2.1 `local` — Hy-MT2 через llama.cpp
- Процесс `llama-server` запускается и контролируется CallSubs (`mt.local.manage_server=true`), либо используется внешний URL.
  ```bash
  llama-server -m ~/.local/share/callsubs/models/hy-mt2-1.8b-q4/Hy-MT2-1.8B-Q4_K_M.gguf \
    --host 127.0.0.1 --port 18731 -c 4096 -np 4 --cont-batching -ngl 99 --no-webui -t 4 --log-disable
  ```
  `-ngl 99` только при наличии GPU-сборки; `-np 4` (DL-16) — по два слота на дорожку (промежуточный + финальный одновременно), по 1024 токена контекста на слот. Один процесс на обе дорожки; супервизор перезапускает его с бэкоффом 0.5→5 с, health — `GET /health`.
- Запрос: OpenAI-compatible `/v1/chat/completions`, `stream=true`, **без system prompt** (у модели его нет), шаблон из карточки модели:
  ```
  Translate the following text into {target_lang_full_name}. Note that you should only output the translated result without any additional explanation:

  {source_text}
  ```
  Для контекста/глоссария — шаблоны «Terminology» и «Structured Data 2 (Background Information)» из карточки: в background кладём 1–2 предыдущие финальные фразы оригинала, **только для финалов** (промежуточные — без контекста: каждый токен prompt'а — задержка; DL-16). Глоссарий имеет приоритет над background.
- Параметры: карточка рекомендует `temperature 0.7, top_p 0.6, top_k 20, repetition_penalty 1.05`. Для субтитров стабильность важнее разнообразия → по умолчанию `temperature 0.2`, остальное как в карточке; `max_tokens = 2.5 × длина источника в токенах + 16`. **[Фаза 0]** сравнить 0.2 vs 0.7 на фикстурах (стабильность промежуточных переводов + качество).
- Имена языков — полные английские названия (`Russian`, `English`, `Ukrainian`, `Spanish`, …), таблица в `mt/languages.py` по списку из карточки.
- Варианты моделей (`mt.local.model`): `hy-mt2-1.8b-q4` (по умолчанию, ~1.1 ГБ), `hy-mt2-7b-q4` (GPU ≥ 8 ГБ), `translategemma-4b-q4` (альтернатива), `hy-mt2-1.8b-2bit` (только со сборкой llama.cpp с STQ-kernel, DL-7).
- `-ngl`: при `gpu_layers="auto"` — 99, если llama-server собран с Vulkan/CUDA и есть реальный GPU (встроенный тоже: на Radeon iGPU prompt ×3.3, генерация ×1.2 к CPU, DL-6); `-t mt.local.threads` (4; 8 потоков под нагрузкой хуже).
- Замеры Фазы 0 (Vulkan iGPU, 20 разговорных фраз en→ru): первый токен p50 0.20 с, полный перевод p50 1.25 с, p95 1.96 с. Temperature 0.2 стабильнее 0.7 (сохраняемый префикс 0.71 vs 0.67) — оставлена 0.2.

### 2.2 `claude-cli` — сессия Claude Code через `claude -p`
- **Только официальный CLI пользователя**, никаких OAuth-токенов внутри приложения (см. TECH_DECISIONS ADR-5).
- Persistent-процесс на дорожку, чтобы не платить ~1–3 с запуска CLI за каждый запрос:
  ```bash
  claude -p --input-format stream-json --output-format stream-json --verbose \
    --include-partial-messages --model haiku --tools "" --no-session-persistence \
    --safe-mode --strict-mcp-config --system-prompt "<SYSTEM>"
  ```
  Проверено на `claude` 2.1.295 (DL-9): `--tools ""` отключает все инструменты, `--no-session-persistence` не пишет сессию на диск, `--include-partial-messages` даёт `stream_event` с `text_delta`, `--safe-mode` отключает CLAUDE.md/hooks/плагины/MCP пользователя (авторизация CLI штатная). `--bare` не используем — он запрещает вход по подписке. Процесс запускается в пустом временном каталоге. Входное сообщение: `{"type":"user","message":{"role":"user","content":"..."}}` строкой JSON. Замер: полный перевод p50 1.26 с, p95 1.81 с; холодный старт +~1.1 с.
- SYSTEM (одинаковый для всех запросов, кешируется):
  ```
  You are a real-time subtitle translator for a live voice call. Translate the user's
  utterance from {src} to {dst}. Output ONLY the translation, no quotes, no notes.
  Keep it natural and spoken, preserve names, numbers and tone. If the input is an
  unfinished fragment, translate it as a fragment without completing it.
  ```
- Каждое сообщение пользователя: `<context>…предыдущие 2 фразы…</context>\n<utt>текст</utt>`. Контекст разговора в сессии копится сам, поэтому процесс перезапускается каждые `claude_cli.restart_every` (по умолчанию 40) сообщений или 20 минут, чтобы не раздувать контекст и задержку.
- Ответ: собрать text-дельты событий `assistant`/`stream_event`, завершить на `result`. Таймаут финального перевода 6 с → fallback на `local`, пометка в health.
- Проверка доступности (`auto`, `doctor`): `claude auth status` → JSON `loggedIn` (DL-19; это официальная команда CLI, токены приложение не читает, email/org из ответа не сохраняет). `doctor` дополнительно делает пробный вызов ≤ 15 с.

### 2.3 `claude-api` — Anthropic API
- `anthropic` SDK (`AsyncAnthropic`), `messages.stream` → `text_stream`, модель `claude-haiku-5-5` (настраивается), `max_tokens` как выше + 64, system — тот же текст с `cache_control` (ниже минимальной длины кэширования модель просто не кэширует). Ради задержки: `thinking: {type: "disabled"}` + `output_config.effort = "low"` (Haiku 5.5 разрешает disabled при effort ≤ high; если модель отвергнет — повтор без `thinking`), **без** temperature/top_p (на Haiku 5.5 не-дефолтные значения дают 400). `stop_reason == "refusal"` → ошибка перевода (показ оригинала). Ключ из `ANTHROPIC_API_KEY` или `mt.claude_api.key_file`. На плане Max ежемесячные API-кредиты покрывают такие вызовы — `doctor` упоминает это одной строкой.

### 2.3a Выбор GPU для llama.cpp
- `mt.local.device = "auto"`: из `llama-server --list-devices` берётся дискретная карта (NVIDIA/Radeon RX/Arc), иначе первое не-программное устройство; передаётся `--device VulkanN`. Деление слоёв между iGPU и дискретной картой медленнее одной дискретной (DL-21). На CPU (`-ngl 0`) сервер запускается с `nice +5`, чтобы не отнимать время у ASR.
- Замер на RTX 3070 Laptop (Vulkan): prompt 3240 ток/с, генерация 173 ток/с (CPU 8 ядер: 201 / 34; Radeon iGPU: 139–327 / 22–33).

### 2.4 `hybrid` и `auto`
- `hybrid`: промежуточные — `local`; финальные — `claude-cli` (или `claude-api`, если ключ задан и `mt.hybrid.final = "claude-api"`). Пока Claude думает, на экране уже финальный локальный перевод; ответ Claude подменяет его тихо (без «вспышки»), только если отличается по нормализованному тексту. Уточнение идёт **в фоне, рядом с очередью финалов** (не больше 2 на дорожку, лишние пропускаются, DL-22): медленный Claude никогда не задерживает следующий локальный финал. Если финал не взят из кэша, локальный перевод финала стримится в оверлей по мере генерации (DL-23).
- `auto` = `hybrid`, если `claude` CLI доступен и залогинен **и** локальная модель есть; иначе `local`, если модель есть; иначе `claude-cli`; иначе — ошибка с инструкцией `callsubs models download`.

## 3. Языковые пары

Задаются до старта: `their` и `mine`. `incoming`: `their → mine`; `outgoing`: `mine → their`. Если `their == mine` — перевод отключается, показываются транскрипты (режим «живые субтитры»).

## 4. Стабилизация промежуточных переводов (против мерцания)

1. **Дебаунс:** новое задание на промежуточный перевод не чаще раза в `debounce_ms` (local 250, claude 900) и только если `src_text` вырос минимум на 1 слово или изменился стабильный префикс.
2. **Минимум для старта:** первое промежуточное задание — когда в высказывании ≥ 2 слов или прошло ≥ 700 мс речи.
3. **Монотонность ревизий:** overlay показывает только ответы с `revision ≥` показанной; запоздавшие ответы отбрасываются.
4. **Стабильный префикс перевода:** если новый перевод начинается с того же общего префикса (по словам), что и показанный, — изменяется только хвост; `unstable_from` передаётся overlay для курсива хвоста.
5. **Финал выигрывает всегда:** после `final` промежуточные ответы по этому `utt_id` игнорируются.
5a. **Финалы раньше промежуточных (DL-28):** пока на любой дорожке ждёт финал, новые промежуточные задания не стартуют; промежуточные `outgoing` ждут, пока занят `incoming`.
6. **Стрим и переиспользование (DL-8):** промежуточный перевод отправляется в overlay по мере генерации токенов (не чаще раза в 80 мс), ещё генерируемый хвост помечается `unstable_from`. Для финала: если нормализованный исходный текст совпадает с текстом последнего *завершённого* промежуточного перевода этого высказывания — финал публикуется сразу из кэша, без нового запроса (в гибриде Claude всё равно уточняет).

## 5. Глоссарий

`~/.config/callsubs/glossary.toml`: пары «термин → перевод» по языковым парам (имена людей, компании, техническая лексика). Передаётся локальной модели шаблоном Terminology (только термины, встретившиеся в тексте), Claude — блоком `<glossary>`.

## 6. Замеры (`callsubs bench mt --n 40`, load ≈ 2–12, local на Vulkan iGPU)

| Бэкенд, направление | первый токен p50 | полный p50 / p95 | разговорные фразы, полный p50 |
|---|---|---|---|
| local en→ru, RTX 3070 (Vulkan) | 32 мс | 214 / 465 мс | 144 мс |
| local ru→en, RTX 3070 (Vulkan) | 47 мс | 190 / 476 мс | 137 мс |
| local en→ru, Radeon iGPU | 136 мс | 992 / 2102 мс | 659 мс |
| local ru→en, Radeon iGPU | 139 мс | 510 / 1479 мс | 409 мс |
| claude-cli en→ru | 1018 мс | 1357 / 2111 мс | 1230 мс |
| claude-cli ru→en | 632 мс | 921 / 1053 мс | 866 мс |

Доля финалов, где Claude дал другой текст, чем local: 95–97 % (сравнение нормализованных слов; перефразирование — почти всегда, это не оценка качества).

## 7. Метрики

Время от постановки задания до первого и последнего токена, доля отменённых промежуточных, доля финалов, где Claude изменил локальный перевод (полезно для оценки ценности гибрида).
