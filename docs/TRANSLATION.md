# Перевод

## 1. Интерфейс

```python
class Translator(Protocol):
    name: str
    async def start(self) -> None: ...
    async def translate(self, req: MTRequest) -> AsyncIterator[str]: ...   # стрим частей; финальная строка — полный текст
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

Отмена: каждое новое задание по той же дорожке отменяет предыдущее незавершённое промежуточное (`asyncio.Task.cancel()` → закрыть HTTP-стрим). Финальное задание не отменяется промежуточными.

## 2. Бэкенды

### 2.1 `local` — Hy-MT2 через llama.cpp
- Процесс `llama-server` запускается и контролируется CallSubs (`mt.local.manage_server=true`), либо используется внешний URL.
  ```bash
  llama-server -m ~/.local/share/callsubs/models/Hy-MT2-1.8B-Q4_K_M.gguf \
    --host 127.0.0.1 --port 18731 -c 2048 -np 2 --cont-batching -ngl 99 --no-webui
  ```
  `-ngl 99` только при наличии GPU-сборки; `-np 2` — два параллельных слота (две дорожки).
- Запрос: OpenAI-compatible `/v1/chat/completions`, `stream=true`, **без system prompt** (у модели его нет), шаблон из карточки модели:
  ```
  Translate the following text into {target_lang_full_name}. Note that you should only output the translated result without any additional explanation:

  {source_text}
  ```
  Для контекста/глоссария — шаблоны «Terminology» и «Structured Data 2 (Background Information)» из карточки: в background кладём 1–2 предыдущие финальные фразы оригинала.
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
- Проверка доступности в `doctor`: `claude --version`, пробный вызов `claude -p "ok" --model haiku` ≤ 15 с.

### 2.3 `claude-api` — Anthropic API
- `anthropic` SDK, `messages.stream`, модель `claude-haiku-5-5` (настраивается), `max_tokens` как выше, system — тот же текст с `cache_control` (prompt caching). Ключ из `ANTHROPIC_API_KEY` или `mt.claude_api.key_file`. На плане Max ежемесячные API-кредиты покрывают такие вызовы — `doctor` упоминает это одной строкой.

### 2.4 `hybrid` и `auto`
- `hybrid`: промежуточные — `local`; финальные — `claude-cli` (или `claude-api`, если ключ задан и `mt.hybrid.final = "claude-api"`). Пока Claude думает, на экране уже финальный локальный перевод; ответ Claude подменяет его тихо (без «вспышки»), только если отличается по нормализованному тексту.
- `auto` = `hybrid`, если `claude` CLI доступен и залогинен **и** локальная модель есть; иначе `local`, если модель есть; иначе `claude-cli`; иначе — ошибка с инструкцией `callsubs models download`.

## 3. Языковые пары

Задаются до старта: `their` и `mine`. `incoming`: `their → mine`; `outgoing`: `mine → their`. Если `their == mine` — перевод отключается, показываются транскрипты (режим «живые субтитры»).

## 4. Стабилизация промежуточных переводов (против мерцания)

1. **Дебаунс:** новое задание на промежуточный перевод не чаще раза в `debounce_ms` (local 250, claude 900) и только если `src_text` вырос минимум на 1 слово или изменился стабильный префикс.
2. **Минимум для старта:** первое промежуточное задание — когда в высказывании ≥ 2 слов или прошло ≥ 700 мс речи.
3. **Монотонность ревизий:** overlay показывает только ответы с `revision ≥` показанной; запоздавшие ответы отбрасываются.
4. **Стабильный префикс перевода:** если новый перевод начинается с того же общего префикса (по словам), что и показанный, — изменяется только хвост; `unstable_from` передаётся overlay для курсива хвоста.
5. **Финал выигрывает всегда:** после `final` промежуточные ответы по этому `utt_id` игнорируются.
6. **Стрим и переиспользование (DL-8):** промежуточный перевод отправляется в overlay по мере генерации токенов (не чаще раза в 80 мс), ещё генерируемый хвост помечается `unstable_from`. Для финала: если нормализованный исходный текст совпадает с текстом последнего *завершённого* промежуточного перевода этого высказывания — финал публикуется сразу из кэша, без нового запроса (в гибриде Claude всё равно уточняет).

## 5. Глоссарий

`~/.config/callsubs/glossary.toml`: пары «термин → перевод» по языковым парам (имена людей, компании, техническая лексика). Передаётся локальной модели шаблоном Terminology (только термины, встретившиеся в тексте), Claude — блоком `<glossary>`.

## 6. Метрики

Время от постановки задания до первого и последнего токена, доля отменённых промежуточных, доля финалов, где Claude изменил локальный перевод (полезно для оценки ценности гибрида).
