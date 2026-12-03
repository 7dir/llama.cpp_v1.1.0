# 11. Прикладной слой: llama-server (слоты, HTTP, router), common, другие инструменты

Файлы: `tools/server/` (~30k строк, ядро: `server-context.cpp` 7298,
`server-models.cpp` 2864, `server-common.{h,cpp}`, `server-task.h`,
`server-queue.h`, `server-slot-sched.h`, `server-decision.{h,cpp}`,
`server-mcp.{h,cpp}`, `server-tools.{h,cpp}`, `server-realtime.{h,cpp}`,
`server-stream.{h,cpp}`, `server-chat.{h,cpp}`, `server-schema.{h,cpp}`,
`server-http.{h,cpp}`, `server.cpp`), `common/common.{h,cpp}`,
`common/arg.cpp`, `common/fit.{h,cpp}`, `app/llama.cpp`,
`tools/{cli,completion,llama-bench,quantize,imatrix,mtmd,tts,...}`,
`vendor/cpp-httplib/httplib.h`.

> Цель: как HTTP-запрос превращается в токены и обратно; где живут слоты,
> батчинг, кэши, router и tools. Закрывает разделы A и D
> `llama-server --help` (см. `00_INDEX.md`).

## 1. Общая картина

```mermaid
flowchart TB
    subgraph bins ["бинарники (tools/, app/)"]
        LS["llama-server<br/>(main.cpp: llama_server())"]
        CLI["llama-cli<br/>(cli.cpp: cli_context)"]
        APP["llama (app/llama.cpp)<br/>диспетчер: serve/cli/bench/quantize/..."]
        BENCH["llama-bench, quantize, imatrix,<br/>mtmd, perplexity, fit-params, ..."]
    end
    subgraph impl ["lib llama-server-impl (server.cpp)"]
        ROLE["роль: instance / router /<br/>download / measure"]
        HTTPC["server_http_context<br/>(cpp-httplib)"]
        ROUTES["server_routes (endpoint -> handler)"]
        MODELS["server_models (router):<br/>child-процессы, monitor, sched"]
    end
    subgraph core ["lib server-context (SHARED: server И cli)"]
        CTX["server_context / server_context_impl"]
        Q["server_queue + server_response<br/>+ server_response_reader"]
        T["server_task / server_task_result"]
        SLOTS["server_slot x n_parallel<br/>server_batch, prompt_cache"]
        DECODE["update_slots: pre_decode -><br/>decode -> post_decode"]
        EXTRAS["decision, tts, realtime,<br/>tools, mcp, stream, chat-convert"]
    end
    subgraph common ["lib llama-common"]
        CP["common_params + common_params_parse (arg.cpp)"]
        INIT["common_init_from_params<br/>(model, context, samplers, threadpools)"]
        FIT["common_fit_params / common_measure_memory"]
        OTH["download, hf-cache, preset, subproc,<br/>log, http, json, console, chat, speculative, ngram"]
    end
    ENG["движок: llama_context, KV, ggml (docs 02-07)"]

    LS --> ROLE --> HTTPC
    HTTPC --> ROUTES
    ROUTES --> Q
    MODELS -->|proxy_request / child| LS
    Q --> CTX
    CTX --> SLOTS --> DECODE
    DECODE --> EXTRAS
    CTX --> INIT
    CLI -->|встраивает llama_server()<br/>в потоке на случайном порту| ROLE
    CLI -->|HTTP /v1/chat/completions| HTTPC
    BENCH --> CP
    INIT --> ENG
```

Ключевые архитектурные факты v1.1.0:

1. **Две библиотеки** (`tools/server/CMakeLists.txt`):
   - `server-context` — ядро: chat, task, queue, common, decision, context,
     realtime, stream, tools, mcp, schema, slot-sched. Собирается как STATIC,
     используется **llama-server и llama-cli**.
   - `llama-server-impl` — `server.cpp`, `server-connect`, `server-http`,
     `server-models(+sched)`. "server logic, reusable by app".
   - `main.cpp` всего 5 строк: `int main() { return llama_server(argc, argv); }`.
2. **llama-cli больше не ходит в движок напрямую**: `cli-server.h` поднимает
   `llama_server(params, 0, nullptr)` в отдельном потоке на случайном
   loopback-порту (`common_http_get_free_port()`), ждёт `/health`, дальше
   `cli_context` (cli-context.cpp) общается с ним по HTTP как обычный клиент
   (cli-client.cpp, `--server-base` переключает на внешний сервер).
   `llama_server(common_params&, argc, argv)` и `llama_server_terminate()`
   объявлены для этого в `server.cpp:50-58`.
3. **Единый бинарник** `llama` (`app/llama.cpp`, 148 строк): таблица команд
   (line 64): `serve` (alias `server`), `cli`, `download`, `completion`,
   `bench`, `batched-bench`, `fit-params`, `quantize`, `perplexity`,
   `update` (hidden), `version`, `licenses`, `help`.
4. HTTP-стек — **cpp-httplib** (`vendor/cpp-httplib/httplib.h`), обёрнут в
   `server_http_context` (server-http.h).
5. Всё, что связано с CLI-флагами, живёт в `common/arg.cpp` (4879 строк) и
   `common_params` (common.h:476) — один struct на все примеры, секции
   `common params` / `sampling params` / `speculative params` /
   `example-specific params` печатаются из `arg.cpp` (секция
   `example-specific` — line 1024; флаги помечаются `set_examples(...)`).

## 2. common: фундамент приложений

### 2.1 `common_params` (common.h:476)

Один большой struct, который парсер (`common_params_parse(argc, argv,
params, LLAMA_EXAMPLE_*)`) заполняет из argv/env. Содержит (выборка):
путь модели и `-hf`/docker, устройства и `-ngl`/`-sm`/`-ts`, `n_ctx`,
`n_batch`, `n_ubatch`, `n_parallel`, `kv_unified(_per_slot)`, `swa_full`,
`flash_attn_type`, `cpuparams` (threads/affinity/prio/numa),
`sampling` (common_params_sampling, common.h:207), `speculative`
(common_params_speculative, common.h:393), chat (jinja, template,
reasoning), server-флаги (host/port/cors/api-key/tools/mcp/models-*),
`fit_params*`, `lora_adapters`, `mmproj*`, `video_*`, `cache_*`,
`n_ctx_checkpoints`, `sleep`...

`common_params_parse` для каждого примера включает только "свой" блок:
механика `set_examples({LLAMA_EXAMPLE_SERVER})` + наследование
`LLAMA_EXAMPLE_COMMON` (arg.cpp:1414-1421).

### 2.2 `common_init_from_params` (common.cpp:1437)

Единая точка загрузки для ВСЕХ инструментов:

```
common_model_params_to_llama / common_context_params_to_llama
  -> common_fit_apply (если --fit: правит n_gpu_layers/n_ctx/tensor_split/buft)
  -> common_model_load (gguf, shards, mmap/lazy)
  -> корректировки под special models:
     decision-модели (LAYA/KEV/CLEF/LFM2_D1_OMNI/VLLM_DECISION2/
     MINICPM_OCR_JEV) => embedding-режим; classifier_free_guidance
     => kv_unified + n_seq_max*2; embeddings => n_batch = n_ubatch
  -> lora-адаптеры: llama_adapter_lora_init + task_name/prompt_prefix
     из GGUF (aLoRA)
  -> common_init_sampler_from_model (seed, eog-biases, ...)
  -> per-seq сэмплеры (n_seq_max шт.) — для backend sampling
     cparams.samplers/n_samplers (doc 09.5)
  -> llama_init_from_model (KV, memory module)
  -> set_process_priority, common_threadpools (batch-пул)
```

Результат — `common_init_result` (common.h:1022): владеет model, context,
samplers, lora; `sampler(seq_id)` — сэмплер слота.

Другие важные утилиты common:

- `common_batch` (common.h:1107) — обёртка `llama_batch_ext`: токены +
  M-RoPE pos, embd-строки (для TTS/audio), `add_embd_row`/`set_embd_state_row`
  (строки h_nextn / layer_inp — NextN API, doc 10.5), `get_sub_batch` —
  рендерит под-батч [off, off+n).
- `common_memory` (common.h:1063) — `seq_rm/seq_add/seq_cp` сразу по
  ctx_tgt и ctx_dft (один вызов двигает оба контекста — основа KV-shift и
  spec-rollback в сервере).
- `common_context_can_seq_rm` (common.cpp:1589) — тип `NO / PART / FULL /
  RS(n_rs_seq)`: по нему сервер решает, нужны ли checkpoints для
  спекулятивного отката (doc 10).
- `common_prompt_batch_decode` (common.cpp) — эталонный prompt-цикл с
  `n_past` и session-state (save/replay последнего токена) — так работают
  простые примеры (`examples/`), а сервер пишет свой цикл (раздел 8).
- **fit** (`fit.{h,cpp}`): `common_fit_params` (fit.cpp:980) — подбор
  mparams/cparams под свободную память устройства: `n_gpu_layers`, `n_ctx`,
  `tensor_split`, tensor buft-override; умеет второй model
  (`common_fit_extra_model` — draft/MTP, `shares_model`).
  `common_fit_measure` (fit.cpp:169) — тот же подсчёт в режиме `no_alloc`
  (без аллокаций) — его использует router-роль `measure`.
  `common_measure_memory` (fit.cpp:202) — min/max context + breakdown.
  `common_memory_breakdown_rows/print` — таблица "device/host:
  model/context/compute".
- download/hf-cache (`download.cpp`, `hf-cache.cpp`) — скачивание HF-моделей
  (прогресс-колбэки, partial files), `common_models_handler` — резолвинг
  `-hf`/`-m`/preset.
- `preset.{h,cpp}` — INI-пресеты моделей для router.
- `subproc.{h,cpp}` — кросс-платформенные child-процессы с пайпами
  (используются server_mcp и router).
- `log.{h,cpp}`, `http.{h,cpp}` (httplib-клиент), `json.{h,cpp}` (обёртка
  nlohmann), `console.{h,cpp}` (ANSI-UI для CLI), `imatrix-loader`, `debug`.

## 3. HTTP-слой (server-http.{h,cpp})

`server_http_context`: `init(params)` — слушатели (`--host`, включая
`.sock` unix-сокет, `--port`, `--reuse-port`), SSL (`--ssl-*`), CORS
(`--cors-*`), api-keys, `--path` (статика), `--threads-http`; `start/stop/
join`; регистрация `get/post/del/ws`. `register_gcp_compat()` — Vertex AI
(AIP_PREDICT_ROUTE, line ~117 header).

Контракты:

- `handler_t = server_http_res_ptr(const server_http_req &)`;
  `server_http_res` — либо `data` (целиком), либо генератор `next(&str)`
  (стриминг/SSE); `on_complete()` — после отправки.
- `server_http_req`: `params` (path+query), `headers`, `body`, `files`
  (multipart), `should_stop` (клиент отвалился).
- `ws_conn` — websocket (read блокирует, send — thread-safe); `ws_handler_t`
  живёт весь коннект в своём HTTP-потоке (используется `/v1/realtime`).
- Все роуты в `server.cpp` обёрнуты `ex_wrapper` (server.cpp:71): исключение
  => JSON-ошибка 400/500, handler никогда не бросает наружу.

Полный список endpoint'ов — `server_register_routes` (server.cpp:174-223):

| Endpoint | Handler | Тип task / примечание |
|---|---|---|
| GET `/health`, `/v1/health` | get_health | public, без api-key |
| GET `/metrics` | get_metrics | Prometheus, `--metrics` |
| GET/POST `/props` | get/post_props | `--props`: смена глобальных свойств |
| GET `/models`, `/v1/models` | get_models | список моделей (+architecture) |
| POST `/completion`, `/completions` | post_completions | legacy (non-OAI) |
| POST `/v1/completions` | post_completions_oai | OAI chat-compl формат |
| POST `/chat/completions`, `/v1/chat/completions` | post_chat_completions | OAI chat |
| POST `/v1/chat/completions/control` | post_control | `server_control_action` (reasoning_end, audio append/commit/end, realtime text/response/clear) |
| POST `/v1/responses`, `/responses` | post_responses_oai | OpenAI Responses API |
| POST `/v1/audio/transcriptions`, `/audio/transcriptions` | post_transcriptions_oai | ASR (batch + live) |
| POST `/tts` | post_tts | TTS (non-OAI) |
| POST `/v1/audio/speech`, `/audio/speech` | post_speech_oai | OAI speech |
| WS `/v1/realtime` | ws_realtime | realtime-диалог (audio) |
| POST `/v1/messages` | post_anthropic_messages | Anthropic Messages API |
| POST `/infill` | post_infill | spm-infill |
| POST `/embedding(s)`, `/v1/embeddings` | post_embeddings(_oai) | embedding |
| POST `/rerank`, `/reranking`, `/v1/rerank(ing)` | post_rerank | rerank |
| POST `/v1/systemone` | post_systemone | **decision-модели** (TypeSafe) |
| POST `/tokenize`, `/detokenize`, `/apply-template` | ... | утилиты |
| POST `.../input_tokens`, `/v1/messages/count_tokens` | ..._tok | подсчёт токенов без генерации |
| GET/POST `/lora-adapters` | get/post_lora_adapters | hot-swap LoRA |
| GET `/slots`, POST `/slots/:id_slot` | get/post_slots | мониторинг + save/restore/erase KV слота |
| `register_gcp_compat()` | — | Vertex AI |
| `/v1/stream` GET/DELETE, `/v1/streams/lookup` POST | server-stream | resumable streaming (Llama Chat), раздел 15.4 |
| `/cors-proxy` | server-cors-proxy | experimental MCP-proxy |
| `/tools` GET/POST | server-tools | tools/MCP, раздел 13 |
| (router) POST/DELETE `/models`, `/models/load|unload`, `/models/sse` | server-models | управление моделями, раздел 14 |

## 4. Очереди: server_queue / server_response / server_response_reader (server-queue.h)

Один главный поток (main thread) крутит слоты; HTTP-потоки только кладут
задачи и читают результаты.

- `server_queue` (`queue_tasks`):
  - `queue_tasks` (основной deque), `queue_tasks_deferred` (задачи, которым
    нет слота — `defer()`; `pop_deferred_task(id_slot)` двигает одну в
    основную, когда слот освободился), `queue_tasks_unhandled` (задачи,
    отклонённые во время yield).
  - колбэки: `on_new_task` = `process_single_task`, `on_update_slots` =
    `update_slots`, `on_sleeping_state` (LIFO).
  - `start_loop(idle_sleep_ms)` (server-queue.h:86, комментарий):
    *wait for task -> process -> check multitask -> update slots*;
    sleep-логика: нет задач `idle_sleep_ms` => `sleeping=true` =>
    `callback_sleeping_state(true)` => ждём `req_stop_sleeping` =>
    `false`. `n_inflight` (`wait_until_no_sleep`/`release_inflight`) держит
    сервер awake при работе с его состоянием (CLI).
  - **`yield_to_queue(work)`** (server-queue.h:105): main thread выполняет
    `work()` (decode!), а **worker-поток** в это время обрабатывает
    входящие задачи (metrics и т.п.); отклонённые (declined) задачи
    возвращаются в очередь. Так `/metrics` отвечает во время encode/decode
    (ref PR 27041). `process_single_task` с `is_yielding=true` отклоняет
    всё, кроме METRICS/SLOT_GET (server-context.cpp:2983).
- `server_response` (`queue_results`): deque `server_task_result_ptr`,
  waiting-сеты, `recv(id_tasks)` блокирует (condition_variable),
  `send`, `broadcast` (router: результат child рассылается всем proxy-
  ожидающим).
- `server_response_reader` (server-queue.h:160): RAII-генератор для
  приложений: `post_task(s)`, `has_next`, `next(should_stop)`,
  `wait_for_all` (батч-ответы, `n_cmpl>1`). CLI использует его.

```mermaid
sequenceDiagram
    participant H as HTTP-поток (httplib)
    participant Q as server_queue (main thread)
    participant SL as slot(s)
    participant R as server_response
    participant C as SSE-читатель (handler)
    H->>Q: post(server_task) (tokenize уже в HTTP-потоке)
    Q->>Q: process_single_task: select slot, launch_slot_with_task
    loop каждый "тик" update_slots
        Q->>SL: pre_decode (сбор batch, draft, checkpoints)
        Q->>SL: decode: llama_process + sync (yield_to_queue!)
        Q->>SL: post_decode: sample, verify, process_token
        SL-->>R: send(partial/final result)
        R-->>C: next() -> SSE chunk
    end
    Note over Q: нет задач idle_sleep_ms секунд -> sleeping (destroy model)
```

## 5. Задачи: server_task и server_task_result (server-task.h)

### 5.1 `server_task`

`server_task_type` (line 13): COMPLETION, EMBEDDING, RERANK, DECISION,
INFILL, TRANSCRIBE_RT, REALTIME, CANCEL, CONTROL, NEXT_RESPONSE, METRICS,
SLOT_GET, SLOT_SAVE/RESTORE/ERASE, GET/SET_LORA, TTS.

`task_params` (line 66): stream, include_usage, `cache_prompt`,
`n_keep/n_discard` (ctx-shift), `n_predict`, `n_cache_reuse` (KV-shift),
`t_max_prompt_ms/t_max_predict_ms` (дедлайны), `lora` (map id->scale на
запрос), `antiprompt`, `response_fields`, timings_per_token,
`post_sampling_probs`, `sampling` (common_params_sampling), `speculative`,
`res_type` + OAI-совместимость (model, cmpl_id), realtime control (action,
audio, text, response), chat/reasoning format (парсит chat session),
`message_spans` (checkpointing по сообщениям), `embd_normalize`.

`server_tokens` (server-common.h:187): список токенов + media-чанки
(`map_idx_to_media`, позиция media в списке; M-RoPE: один чанк != один pos)
+ **chain prefix-hashes** SHA-256 по блокам 64 токена — `get_common_prefix`
и `get_common_prefix_lower` (быстрый LCP по хэшам, без сравнения токенов).
`find_message_spans` — разбивка на сообщения по delimiters (для
checkpoint'ов).

Служебные: `need_embd()/need_logits()/need_sampling()` (line 300) — по
типу task; `child_tasks` — параллельные сэмплирования `n_cmpl>1`
(родитель + дети, общий префикс `n_tokens_shared`); `decision` (line 219):
labels (логиты этих токенов), label_groups, label_pos, markers
(embeddings[column]), pointer (q/k dot-product), no_batching, pooled,
`order`/`group` (joint head lfm3-d1: `llama_batch_ext_set_decision_
order/group`); `cli` (tokenize на серверной стороне для CLI).

### 5.2 `server_task_result` (полиморфизм)

Базовый (line 362): `is_error/is_stop/update(state)/to_json/clone`.
Наследники:

- `server_task_result_cmpl_final` (line 406) и `_partial` (line 536):
  content + tokens + stats + stop + probs (`completion_token_output`);
  `update(task_result_state)` — парсинг tool-calls (diffs) через
  `common_chat_session` запроса; `to_json_*` для каждого `res_type`:
  non_oaicompat, oaicompat (chat/cmpl/resp/asr, stream и не-stream),
  anthropic (+stream). У partial: `is_begin` (200-статус SSE),
  `is_progress`, anthropic_has_reasoning.
- `_embd` (line 575), `_rerank` (line 609, score), `_decision` (line 616,
  scores), `_realtime` (line 591: content + audio + response_done),
  `_tts` (line 601: аудио-чанк WAV/PCM, final), `_metrics` (line 632:
  server_metrics + n_processing_slots, `to_metrics()` — Prometheus),
  `_slots` (line 657: json-массив slot.to_json), `_slot_save_load`,
  `_slot_erase`, `_control`, `_get_lora`, `_apply_lora`, `_router`
  (clone -> broadcast).

`task_result_state` (server-task.h:165): владеет `common_chat_session`
запроса (парсинг tool-calls, reasoning), diffs, ids tool-calls, блок-состояние
OAI Responses/Anthropic стриминга.

## 6. server_context и server_context_impl (server-context.h / .cpp)

Публичный `server_context` (server-context.h:42) — фасад:
`load_model(params)` (включая resume из sleep), `start_loop()` (блокирует
main thread до `terminate()`), `terminate()`, `get_llama_context()`,
`get_response_reader()` (для CLI!), `get_meta()` (server_context_meta:
название/alias/теги модели, modality-капы, FIM-токены, vocab, n_params...),
`set_state_callback` (LOADING/READY/SLEEPING + progress — уходит в SSE
`/models/sse` или в router), `set_video_decoder` (кастомный декодер вместо
ffmpeg).

`server_context_impl` (server-context.cpp:1035) — всё остальное (pimpl):

- `params_base` (common_params после load — "истина"), `llama_init`
  (common_init_result: владеет model/ctx), `ctx_tgt`, `mctx` + `mtmd_cap`
  (vision/audio/video/audio_stream), `init_opt` (video params), `asr_prompt`
  (ASR-шаблон), `decision` (server_decision_context), `chat_params`
  (server_chat_params: jinja, reasoning, media_path, ...; **не хранить в нём
  указатели на ctx** — они умирают в sleep), `vocab`.
- `queue_tasks/queue_results` (раздел 4), `batch` (server_batch),
  `model_dft/ctx_dft` + `spec_init` (common_speculative_init_result),
  `spec` (common_speculative), `ctx_tgt_seq_rm_type/ctx_dft_seq_rm_type`
  (doc 10: NO/PART/FULL/RS — определяет checkpoint-стратегию),
  `slots` (vector<server_slot>), `prompt_cache` (unique_ptr, --cache-ram),
  `metrics` (server_metrics), `slot_sched` (server_slot_sched),
  `model_name/aliases/tags`, `sleeping`, `json_ui_settings`,
  queued-prompt тайминги (`t_decode_start/t_prompt_start/n_prompt_queued`).

`load_model` (line 1224) — порядок:

1. `server_output_limits` (server-context.cpp:49): лимиты выходов — TTS: n_batch;
   embedding/pooling: (n_batch, 1); иначе
   `common_speculative_get_output_limits(n_batch, n_parallel, spec n_max)`.
2. mmproj: `mtmd_get_memory_usage` (+ в fit-бюджет), `mtmd_init_from_file`;
   `image_max_tokens` капится `n_ubatch` (или /2 при mixed batch);
   ctx_shift и cache_reuse **отключаются** для multimodal;
   `llama_memory_can_shift` — то же для cache_reuse; `swa_full` — только
   для SWA-моделей.
3. `common_init_from_params(params_base)` (doc 2.2).
4. spec: `common_base_params_to_speculative` ->
   `common_speculative_init_from_params` (doc 10.2) -> model_dft/ctx_dft.
5. `slot_sched.slot_prompt_similarity = --slot-prompt-similarity`.
6. `n_ctx_seq` (llama_n_ctx_seq), кап `--kv-unified-per-slot` и
   `n_ctx_train` (предупреждения, line 1468-1486).
7. `ctx_tgt_seq_rm_type = common_context_can_seq_rm` (FULL => "spec
   will use checkpoints").
8. слоты: `slots.resize(n_parallel)`; `common_speculative_init
   (speculative params, n_parallel)`; для каждого: id, ctx, `mem.init
   (ctx_tgt, ctx_dft)`, `spec`, `n_ctx = n_ctx_slot()`, `mctx`,
   `tts.ctx.init` (если TTS-модель), `callback_on_release` ->
   `queue_tasks.pop_deferred_task(id)`, `callback_on_reset` ->
   `metrics_on_prediction`, `reset()`.
9. `batch.init(ctx, max(n_batch, n_parallel), n_embd_inp)` — общий
   батч на итерацию.
10. `prompt_cache = make_unique<server_prompt_cache>(cache_ram_mib, n_ctx)`
    (0 => выкл; decision-модели: выкл по умолчанию).
11. `model_name` (server_get_model_name), aliases/tags.
12. `init()` (line 1665): wiring queue-колбэков, chat-templates
    (`common_chat_templates_init`, thinking-кап, asr prompt,
    preserve_reasoning), `metrics.init()`.

`n_ctx_slot()` (line 5036) = `min(n_ctx_seq, kv_unified_per_slot,
n_ctx_train)`.

`handle_sleeping_state` (line 1172): sleep-in => `destroy()` (model/ctx/
mctx/spec освобождены, GPU-память свободна); wake => `load_model` заново.
Во время sleep `server_routes` отвечает **кэшированными** /models, /props,
/metrics (server-context.h:133-140: `cached_models/props/metrics`,
`update_cached_responses`).

## 7. Слот: server_slot и его жизненный цикл (server-context.cpp)

`slot_state` (line 101) и диаграмма (из PR 9283):

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> STARTED: launch_slot_with_task (task назначен)
    IDLE --> WAIT_OTHER: child task (ждёт parent)
    STARTED --> PROCESSING_PROMPT: pre_decode, первый prompt-батч
    PROCESSING_PROMPT --> PROCESSING_PROMPT: continuous batching: новые prompt-батчи + decode-токены
    PROCESSING_PROMPT --> DONE_PROMPT: prompt закончен
    DONE_PROMPT --> GENERATING: первый sample (post_decode); embd/rerank/decision -> release
    GENERATING --> GENERATING: sample (+spec verify) -> process_token
    GENERATING --> IDLE: stop-условие / n_predict: send_final_response + release
    PROCESSING_PROMPT --> IDLE: ошибка (exceed ctx, invalid batch)
    WAIT_OTHER --> DONE_PROMPT: parent DONE_PROMPT: copy_state_to(child)
```

`server_slot` (line 267) — ключевые поля:

- `ctx_tgt/ctx_dft`, `mem` (common_memory), `mctx/mbatch` (mtmd-батч),
  `tts` (tts_ctx: `mtmd_helper::gen_audio`, h_state chain, stop),
  `spec` + spec-состояние: `spec_draft` (draft-токены), `spec_draft_q`
  (kандидаты с вероятностями — только draft-simple/draft-mtp),
  `spec_prompt` (text-копия prompt для drafter), `spec_i_batch` (индексы
  draft в batch + 1), `spec_ckpt` (common_prompt_checkpoint),
  `spec_is_replay` (повторный accept после checkpoint-restore),
  `spec_synth_rng` (synthetic bench).
- `task` (unique_ptr<const server_task>), `t_last_used` (LRU).
- `n_ctx` (per slot), `n_keep`, `i_batch` (индекс "своего" output-токена
  в общем batch), `n_predict_max` (effective limit).
- `generated` (common_chat_input: текст+токены), `n_sent_text` (partial
  UTF-8), `generated_token_probs`, `stop`/`stopping_word`, `truncated`.
- `prompt` (server_prompt: tokens + checkpoints + lora) — состояние слота
  (doc 9: `prompt_save/prompt_load/prompt_clear`).
- `lora` (vector<common_adapter_lora_info>), `alora_invocation_start`
  (aLoRA: активация в середине prompt, launch_slot_with_task line 1947).
- `smpl` (common_sampler_ptr), `sampled` (последний принятый токен),
  `inp_embd` (строки для TTS/audio stream), `audio_stream` +
  `audio_commit_rows` (live ASR), `rt` (server_realtime_slot).
- `stats` (server_slot_stats: prompt cached/processed, gen, draft
  tokens/accepted/verif_steps, timestamps), `n_accepted_per_pos` (per
  draft-позиция).
- `callback_on_release/on_reset`.

Правила батчинга:

- `can_split()` (line 514): можно ли резать prompt на батчи — нет
  (embedding/rerank без memory, non-causal decision); да (LAST pooling,
  causal RANK, decision).
- `can_batch_with(other)` (line 544): одинаковый тип task, одинаковый
  inp_embd, равные lora, нет joint-decision head, нет `no_batching`
  (lfm3-d1).
- `get_n_draft_max()` (line 594): `n_ctx - prompt.n_tokens() - 2`,
  дополнительно `n_remaining() - 1` (запас под context shift).
- `use_spec_rejection()` (line 581): temp > 0 (при temp=0 rejection
  совпадает с sample-and-match).
- `handle_last_sampled_token` (line 616): кладёт в batch свой decoded
  токен (+ draft, если есть) либо строки inp_embd (audio/TTS) — с
  `prompt.tokens.push_back(tok_track)` для позиций.

`launch_slot_with_task` (line 1931): lora-сравнение (clear cache при
смене, кроме aLoRA->aLoRA), aLoRA-invocation search (обратный поиск
последовательности токенов активации), `task.tokens.validate`,
специальные типы: TTS (init tts.ctx, prompt_clear, seq_id), REALTIME
(создание server_realtime_slot), CANCEL/CONTROL обрабатываются до слота.

## 8. Раунд декодирования: update_slots / pre_decode / decode / post_decode

Это сердце сервера — аналог "decode-цикла" из doc 06, но мультислотовый,
с continuous batching, prompt-кэшами и spec-verify.

`update_slots` (line 3521):

1. все слоты idle (и не audio_wait) => `metrics_flush_idle`, return
   (цикл ждёт следующую задачу); иначе post `NEXT_RESPONSE` (следующий тик).
2. `pre_decode()` (line 3742):
   a. **context shift** (если `prompt.n_tokens()+1 >= n_ctx` и
      `--context-shift`): `n_keep` (params.n_keep, +bos, <= n_ctx-4),
      `n_discard` (params или n_left/2), `mem.seq_rm + seq_add` (сдвиг
      KV), prompt-токены сдвигаются, `truncated=true`.
   b. **классификация слотов**: `generating` (SLOT_STATE_GENERATING,
      батчимся по can_batch_with) и `drafting` (spec: n_draft_max > 0,
      заполняются `common_speculative_get_draft_params(spec, id)`:
      drafting=true, n_max, pos0, id_last=sampled, prompt, result,
      result_q (если rejection), temp, seed; `spec_ckpt.update_pos/
      update_dft`; `spec_prompt` = text-токены).
   c. **draft**: `yield_to_queue { common_speculative_draft(spec) }` —
      draft-модель считает K токенов (doc 10), worker-поток в это время
      ловит metrics.
   d. **checkpoint перед draft** (`use_ckpt_tgt/dft` по seq_rm_type FULL
      или RS и draft > n_rs_seq): `ckpt.update_tgt/update_dft` (снимок
      состояния, чтобы откатить при частичном accept).
   e. **decode-токены в batch**: `slot.handle_last_sampled_token(batch)`.
   f. **continuous batching** (`--cont-batching` или batch пуст):
      prompt-токены слотов PROCESSING_PROMPT/STARTED добавляются в тот же
      batch до `n_batch`; на STARTED:
      - `n_past = slot.prompt.tokens.get_common_prefix(input_tokens)`
        (cache_prompt; учитываются n_tokens_shared, alora start,
        decision pos_first);
      - **KV-shift reuse** (`--cache-reuse N`, `llama_memory_can_shift`):
        совпадающие куски >= N сдвигаются `mem.seq_rm/seq_add` (head_c ->
        head_p), n_past растёт;
      - `get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min)` ->
        possible **checkpoint restore** (`cur.load_tgt/load_dft` +
        `common_speculative_set_state` — spec-состояние из ckpt.data_spec);
      - инвалидация лишних checkpoint'ов; `keep_first(n_past)`;
      - стрим: `send_partial_response(progress/is_begin)`.
      - проверка размеров: `can_split` (n_ubatch) / n_ctx, decision
        pos_first + n_batch; ошибка `EXCEED_CONTEXT_SIZE`.
      - TTS-слоты и realtime **не входят** в общий batch (свой цикл,
        раздел 11).
3. `process_tts_slots()` (line 3667): TTS-слоты: step_prompt -> sample +
   h_state_prompt -> step_gen (h_state chain) -> sample -> get_output
   (стрим/файл).
4. `process_realtime_slots()` (line 3653): `slot.rt->update()` — свои
   decode-вызовы (не общий batch).
5. apply lora (`common_set_adapter_lora`), `llama_set_embeddings`.
6. **цикл по sub-batch'ям** [off, off+n_batch): `batch.render(off, n)` ->
   `decode(n_batch, off)` (line 4628) -> `post_decode(n, off)` (line 4767).
   Ошибка decode: `try_clear_idle_slots()` (purge idle при kv_unified) или
   `n_batch /= 2` — retry.

`decode` (line 4628):

- `metrics_pre_decode` (queued-prompt тайминги);
- `yield_to_queue { llama_process(ctx_tgt, DECODE, batch.view) ; sync }` —
  GPU-вычисление + sync под yield (worker живёт);
- ошибка: ret==1 & n_batch==1 => "Context size exceeded" (все слоты
  release+prompt_clear); ret==-1 invalid; ret<-1 compute; иначе retry.
- `common_speculative_process(spec, batch.view)` — spec-обработка батча
  (doc 10: верификация draft батча).
- parent DONE_PROMPT -> дети: `slot.copy_state_to(child)`,
  child->state = DONE_PROMPT (n_cmpl>1: дети стартуют с общего состояния).

`post_decode` (line 4767):

- progress-ответы (PROCESSING_PROMPT/DONE_PROMPT, return_progress);
- **DONE_PROMPT**: EMBEDDING => `send_embedding` + release; RERANK =>
  `send_rerank` + release; DECISION => `send_decision` (i_batch) + release;
  иначе => GENERATING + `common_speculative_begin(spec, id, tokens)`;
- **обычный sample**: `common_sampler_sample(smpl, ctx_tgt, tok_idx)` +
  accept + `process_token` (doc 09: stop-условия, antiprompt, n_predict,
  special tokens) + `populate_token_probs` (n_probs);
- **spec-verify** (слоты с draft): clone сэмплера, 4 пути (server-
  context.cpp:4921-4931): `server_sample_and_accept_synth` (synthetic
  bench, synth_probs + replay-determinism), `server_accept_replay`
  (replay: повторный accept без verify),
  `common_sampler_sample_and_accept_n_rejection` (temp>0 + draft_q),
  `common_sampler_sample_and_accept_n` (doc 09.5.4).
  - `n_rollback > 0` (частичный accept): при seq_rm FULL/RS ->
    **checkpoint restore**: `spec_is_replay=true`, `spec_draft=accepted`,
    `ckpt.load_tgt/load_dft`, `mem.seq_rm(pos_max+1)`, `keep_first`,
    sampler восстановлен из clone; следующий раунд повторит accept
    (replay) без verify.
  - `common_speculative_accept(spec, id, n_accepted)`; stats:
    n_draft_accepted, n_draft_verif_steps, n_accepted_per_pos.
  - принятые токены: `prompt.tokens.keep_first(-n_draft) + insert(ids)`;
    `sampled = ids.back()`; `mem.seq_rm(pos_next)`; для каждого:
    `process_token` (stop => final + release).

```mermaid
flowchart TB
    U["update_slots (каждый тик queue)"] --> PD["pre_decode"]
    subgraph PD
        CS["ctx-shift (n_keep/n_discard, KV сдвиг)"] --> CL["generating/drafting"]
        CL --> DR["yield_to_queue: speculative_draft (K токенов)"]
        DR --> CK["checkpoint (FULL/RS)"]
        CK --> BT["handle_last_sampled_token: decode-токен + draft"]
        BT --> CB["continuous batching: prompt-токены (n_past, KV-shift, ckpt restore)"]
    end
    PD --> TTS["process_tts_slots (свой цикл)"]
    TTS --> RT["process_realtime_slots (свой цикл)"]
    RT --> DE
    subgraph DE ["по sub-batch'ям n_batch"]
        RC["batch.render(off, n)"] --> DC["decode: yield_to_queue(llama_process+sync)"]
        DC -->|ошибка| HB["clear idle / n_batch /= 2, retry"]
        DC -->|ok| SP["speculative_process(batch)"]
        SP --> PO["post_decode"]
    end
    subgraph PO
        SA["sample + accept (обычный путь)"] --> PT["process_token (stop? final+release)"]
        SV["spec: sample_and_accept_n(_rejection)/synth/replay"] --> RB{"n_rollback > 0?"}
        RB -->|да| CR2["checkpoint restore, replay=1"]
        RB -->|нет| AC["speculative_accept, stats"]
        AC --> PT
    end
    PO --> U
```

## 9. Prompt cache и checkpoints

- `server_prompt` (server-slot-sched.h:15): `tokens` + `checkpoints`
  (shared_ptr<const common_prompt_checkpoint>) + `lora` (конфиг, которым
  обрабатывались токены). `get_reuse(n_prefix, has_new_tokens, n_swa,
  pos_min)` (line 44) — что можно переиспользовать: n_past (токенов) и
  checkpoint, который надо восстановить первым (для SWA/hybrid: состояние
  должно заканчиваться перед следующим токеном).
- `server_prompt_cache` (line 58): LRU-список `server_prompt_cache_state`
  (prompt + data main/draft), лимиты `limit_size` (MiB) и `limit_tokens`;
  `alloc` (добавить состояние слота), `find_better` (находит кэш-состояние
  с общим префиксом > нового prompt, через prefix-hashes; lora-фильтр),
  `load` (restore в слот: `llama_state_seq_load_ext` + spec state),
  `update` (evict по size).
- `common_prompt_checkpoint` (common.h:1331): `n_tokens, pos_min, pos_max,
  data_tgt, data_dft, data_spec` (spec-состояние, например eagle3
  g_embd — doc 10.7); `update_tgt/dft` (снимок через
  `llama_state_seq_get_data_ext`), `load_tgt/dft`.
- В сервере:
  - `update_prompt_cache` (line 1851): перед запуском task: save
    текущего состояния слота в кэш -> load лучшего матча под новый prompt
    (если restore не удался при kv_unified: `cache_idle_slots(slot.id)`
    и retry — освобождает cells).
  - `cache_idle_slots` (line 1828, `--cache-idle-slots`): idle-слоты
    сохраняются в prompt cache; при `kv_unified` — ещё и `prompt_clear`
    (cells освобождаются, [TAG_IDLE_SLOT_CLEAR]).
  - `try_clear_idle_slots` (line 1886): purge одного idle-слота при
    OOM (kv_unified).
  - **context checkpoints** (`-ctxcp N`, `-cms spacing`, doc 07/10):
    `create_checkpoint` (line 2696) — по мере генерации;
    `save_slot_checkpoints`/`load_slot_checkpoints` (line 2804/2840) —
    файл слота (`--slot-save-path`, `--slot-save-checkpoints`): POST
    `/slots/:id?action=save|restore`.
  - **KV-shift reuse** (`--cache-reuse N`): см. pre_decode (f).
  - slot save/restore/erase: task-типы SLOT_SAVE/RESTORE/ERASE,
    `save_slot_draft/load_slot_draft` (line 2905/2939 — spec draft).

## 10. Выбор слота и continuous batching (server-slot-sched.h)

`server_slot_sched::select` (line 117):

- task хочет конкретный слот (`id_slot != -1`, POST /slots) => busy =>
  caller откладывает (defer);
- иначе `get_free_slots` (line 105): сначала пустые (без prompt), потом
  LRU; `slot_prompt_similarity` (`--slot-prompt-similarity`, default 0.1):
  слот с похожим prompt (LCP/len) предпочтительнее — экономит n_past;
- `prompt_cache` (если есть): `find_better` -> `plan.update_cache`
  (нужен save/load через `update_prompt_cache`).

`server_slot_plan` (line 93): id_slot (-1 => defer), update_cache.

Continuous batching (`--cont-batching`, default on): decode-токен каждого
занятого слота + prompt-токены новых слотов — в одном физическом batch
(до `n_batch`), sub-batch'ями по `n_batch` в цикле update_slots (раздел 8).
При `kv_unified` (единый KV-буфер на все слоты; `-np -1` auto =>
`n_parallel=4, kv_unified=true`, server.cpp:133) + `--kv-unified-per-slot`
(кап контекста слота; авто-размер KV-пула `n_parallel*N` при unset `-c`,
server.cpp:140-148).

## 11. Не-генеративные и special task-типы

### 11.1 Embedding / Rerank

`need_embd` => `llama_set_embeddings(true)`; `can_split` (pooling LAST;
causal RANK — см. 7). `send_embedding` (line 2450): строки
`llama_get_embeddings_ith` (или pooled), `embd_normalize` (task
param), OAI `/v1/embeddings` (base64 опция). `send_rerank` (line 2584):
score по последнему токenu (causal) или по строкам; `/rerank(ing)`,
`--rerank` (флаг включает endpoint). `format_prompt_rerank`
(server-common.h:390): `[BOS]query[EOS][SEP]doc[EOS]` + media (Qwen).

### 11.2 Decision-модели (`/v1/systemone`, TypeSafe API)

`server_decision_context` (server-decision.h): тип читается из GGUF
метаданных `<arch>.decision.*` (`init` line 27); типы: OPENJEV, LEV,
NIMBLE, KEV, LAYA, CLEF, LFM2_D1(_OMNI), LFM3_D1(_OMNI), H2O_LIGHTNING,
PPLX_DECIDER, VLLM_DECISION2, MINICPM_OCR_JEV. Вопрос = `choice`
(варианты), `score` (уровни) или `noul` (true/false); ответ — **один
forward pass**, без генерации токенов:

- `parse_questions` (валидация JSON, аудио-поддержка), `parse_state`
  (state + files/images), `n_variants` (перестановки вариантов —
  anti-bias), `fill_task` (prompt варианта + где читать результат:
  `labels` (логиты), `markers` (embeddings), `order`/`group` (joint head)),
  `fill_task_joint` (CLEF: все вопросы в одном prompt, `n_scores` строк),
  `fill_task_set` (LFM3_D1: набор вопросов `set_size`),
  `format_answer` (temperature по типу/числу вариантов, confidence,
  canonical JSON).
- В слоте: `task.decision` (раздел 5.1); `send_decision` (line 2495):
  logits/embd/markers/dot-product/pooled -> scores; `can_batch_with`
  запрещает смешение с joint head и no_batching; non-causal decision
  читает весь prompt одним батчем (`can_split=false`).
- `server_decision_group_tasks` (line 104): группировка задач с общим
  префиксом в parent/children (оценка префикса один раз).
- Decision-only модели (без text generation) не принимают
  `/chat/completions` — ошибка "use /v1/systemone" (server-context.cpp:
  3000).

### 11.3 TTS (text-to-speech)

`/tts` (post_tts, `parse_tts_body` line 5707) + OAI `/v1/audio/speech`
(`convert_speech_to_tts`, server-chat.h). В слоте `tts_ctx` (line 281):
`mtmd_helper::gen_audio` (pipeline генерации аудио, doc:
`tools/mtmd/mtmd-helper-gen.cpp`): `step_prompt` (обработка prompt,
sample, h_state_prompt) -> цикл `step_gen(sampled, h_state)` ->
`get_output` (WAV/PCM) -> `flush` (финал). `--tts-lang`, `--tts-voice`;
prеcеты `--fim-qwen-*` (arg.cpp). Lимиты выходов: (n_batch, n_batch)
(line 56).

### 11.4 Realtime (websocket `/v1/realtime`)

`server_realtime_conversation` (server-realtime.cpp) — ws-handler; на слот
`server_realtime_slot` (server-realtime.h:33): **свой decode-цикл**
(не общий batch): audio prefill по мере прихода, `response_start/step/
end`, `duplex_*` (full-duplex модели, например Hibiki: ответ идёт
пока слушают; окно внимания: keep 3 frames, discard 1/6 окна за раз);
`audio_rows` (audio stream rows -> embd), control-действия из раздела 3
table (TEXT_APPEND, RESPONSE_CREATE/CANCEL, CLEAR, AUDIO_*). Результаты —
`server_task_result_realtime` (text + audio chunk, response_done).

### 11.5 Live-транскрипция (ASR)

`SERVER_TASK_TYPE_TRANSCRIBE_RT` + OAI `/v1/audio/transcriptions`:
`mtmd::audio_stream` (slot.audio_stream): `mtmd_audio_stream_push/
flush` (control actions AUDIO_APPEND/COMMIT/END), rows -> `inp_embd` ->
`slot_audio_step` (line 3461) -> общий batch (строки embd). Prompt —
"asr" chat-шаблон (`server_chat_get_asr_prompt`, common/mtmd).

## 12. Совместимость API: OAI / Anthropic / Responses

- `task_response_type` (server-task.h:27): NONE, OAI_CHAT, OAI_CMPL,
  OAI_RESP, OAI_ASR, OAI_EMBD, ANTHROPIC — выбирается endpoint'ом;
  `server_task_result_cmpl_*::to_json_*` (раздел 5.2) — все форматы.
- `server-chat.cpp` (834 строк): конвертеры входных форматов:
  `server_chat_convert_responses_to_chatcmpl` (Responses API -> ChatCMPL),
  `server_chat_convert_responses_tools` (только function-инструменты),
  `server_chat_convert_anthropic_to_oai` (Anthropic Messages -> OAI),
  `convert_transcriptions_to_chatcmpl`, `convert_speech_to_tts`,
  tool-call diffs (`server_chat_msg_diff_to_json_oaicompat`).
- `oaicompat_chat_params_parse` (server-common.h:340): JSON OpenAI ->
  `common_chat_session` (шаблон, media, sampling, tools, reasoning) —
  один путь и для OAI, и для Anthropic, и для native.
- SSE: `format_oai_sse/format_oai_resp_sse/format_anthropic_sse`
  (server-common.h:470), pings каждые `sse_ping_interval` (task param,
  default 30c) — тишина в стриме не рвёт соединение.
- `server-schema.cpp` (692): декларативный JSON -> `task_params`:
  `field` (имена+aliases, handler), `field_num` (лимиты, hard limit),
  `field_str/bool/json`, `field_nested`; `make_llama_cmpl_schema` +
  `eval_llama_cmpl_schema` — единый парсер /completion и OAI-эндпоинтов
  (один источник правды по полям).

## 13. Tools и MCP (AI-агенты)

### 13.1 Встроенные tools (`--tools`, `server-tools.{h,cpp}` 2193)

`server_tool` (server-tools.h:9): name, display_name, permission_write,
support_stream, uses_cwd; `get_definition` (JSON Schema), `invoke(params,
stream*, should_stop)`. Встроенные (help): `read_file`,
`file_glob_search`, `grep_search`, `exec_shell_command`, `write_file`,
`edit_file`, `get_info`. `/tools` GET (список) / POST (вызов).
**Runtime-изоляция** `--tools-runtime`: `docker:<img>` / `podman:<img>`
(контейнер на все вызовы), `docker-container:<id>` (существующий),
`ssh:<target>` (удалённый хост) — `server_tools_runtime` (impl в .cpp).
Стриминговые tools — через `server_response` (queue_res).

### 13.2 MCP (`--mcp-servers-config/-json`, `server-mcp.{h,cpp}` 838)

Конфиг — Cursor-совместимый JSON `{"mcpServers": {...}}`
(`server_mcp_server_config`: command, args, env, cwd, timeout_ms).
`server_mcp_transport` (line 51): JSON-RPC session поверх двух
`server_pipe<string>` (to_server/from_server): `ensure_init` (handshake),
`send_rpc` (id correlation), `notifications/cancelled`.
`server_mcp_stdio` (line 90): child-процесс, **NDJSON over stdio**:
writer-поток (to_server -> stdin), reader-поток (stdout -> de-frame ->
from_server), errlog-поток (stderr -> debug log), diagnostics.
`server_mcp` (line 121): registry tools, lazy (re)spawn с cooldown
(dead_servers), `call_tool(server, tool, args)` — результат в chat-
генерацию (tool call из ответа модели -> invoke -> tool result message).

### 13.3 Безопасность

`server_setup_features` (server.cpp:240): tools/MCP proxy на non-loopback
без `--api-key` => **отказ в старте** (или `--allow-unauthenticated-tools`
для доверенных сетей); warning-список features (router, connect, tools,
MCP); `cors_origins=*" + no keys` — security warning (PR 25655).
`/cors-proxy` (server-cors-proxy.h) — experimental proxy для Llama Chat
(public MCP без CORS); private URLs — только
`--ui-mcp-proxy-allow-private-urls`.

Как tools попадают в генерацию: tools в `/v1/chat/completions` ->
`common_chat_session` (doc 09): tool-call grammar (GBNF из JSON Schema,
doc 09.6) + parsing diff'ов в `task_result_state` (раздел 5.2).

## 14. Router (много-модельный сервер)

### 14.1 Роли и запуск

`server_role_type` (server-common.h:803): ROUTER (без модели: лист модели,
спавнит instances, proxy), INSTANCE (одна модель; standalone или child),
DOWNLOAD (child: скачать модель, прогресс, exit), MEASURE (child:
`common_measure_memory` no_alloc, отчёт памяти, exit). Детекция
(`server_role_detect`, server.cpp:106): env `LLAMA_SERVER_CHILD_ROLE`
(ставится router'ом, вместе с `LLAMA_SERVER_ROUTER_PORT`) -> роль child;
иначе нет модели в args => router; `-hf` на preset-repo => router
(server.cpp:820-833). Children стартуют на 127.0.0.1 (CHILD_ADDR,
server-common.h:830) — router слушает наружу, дети локально.

`server_role` (server-common.h:853): child держит stdout для команд
router'у (`server_reserve_stdout` — остальное в stderr),
`setup(shutdown_handler)` -> monitor-поток (читает stdin:
`cmd_router_to_child:exit`), `notify_to_router(state, payload)` -> строка
`cmd_child_to_router:state:<json>` в stdout. Состояния child
(`server_state`, line 837): downloading, measuring, loading, ready,
sleeping.

### 14.2 server_models (server-models.{h,cpp})

`server_model_meta` (server-models.h:68): name, aliases, tags, port,
`status` (server_model_status: downloading/incomplete/downloaded/
unloaded/loading/loaded/sleeping — диаграмма в комментарии line 25),
last_used (LRU), args (render из preset), loaded_info, progress, exit_code,
stop_timeout, hidden, architecture, n_ctx_train, memory (margin).
`server_unfinished_downloads` (line 105): sidecar-запись незавершённых
загрузок (resume/delete) в кэше.

`server_models` (line 155): `mapping: name -> instance_t`
(`server_subproc` + meta + req_count + download_stop_requested), mutex+cv;
`load_models()` (пересборка списка из источников: preset INI,
`--models-dir`, HF cache; unload удалённых), `load_startup_models`
(`--models-autoload`), `load/unload/unload_all`, `wait`,
`ensure_model_ready` (queue при models-max, раздел 14.3),
`update_status` (+SSE), `update_download_progress`, `remove` (только
cache-модели), `proxy_request` (server_http_proxy, line 463: отдельный
поток + пайпы, streaming-ответ child -> клиент, SSE-трансляция),
`proxy_ws` (forward websocket), `handle_child_state` (monitor-поток:
расшифровывает строки child -> update_status + memory),
`watch_child/on_child_exit` (monitor).

`server_models_sse` (line 135): `/models/sse` (broadcast статусов;
single-model режим тоже имеет его — server.cpp:672).
`conv_model_tracker` (line 222): conv_id -> model (resumable streams:
router сразу идёт к owning child, tickets).

`server_monitor` — один поток на всех детей (server-models.cpp): читает
пайпы (waiter, POSIX self-pipe), reap'ит процессы.

### 14.3 server_models_scheduled (server-models-sched.{h,cpp} 593)

- **Очередь запросов** (`--models-max N`, default 4, 0=unlimited):
  `join/leave` (один entry на модель, n_waiters), `try_claim`
  (кто первым забирает load), `claim_done`, `tick` (evict idle, если
  queued > free slots), `pick_victim` (LRU).
- **Память** (`--models-memory-margin N MiB/device`, default 0=off):
  router GPU не трогает; учёт по отчётам детей:
  `server_model_memory` (per-device rows: kind device/host/buffer_type,
  model/context/compute, free), `server_model_memory_info` (min/max
  measured, effective от running instance).
  - `measure_unmeasured`: очередь measure-детей (одна за раз,
    `measure_queue`), `enqueue_measure/measure_next`;
  - `calibrate` (отчёт child -> device_memory: total/external),
    `reserve/release` (held per model), `available(dev)`, `deficit(name)`;
  - `make_room(name)`: ждать measure -> unload LRU до fit;
  - `on_spawned` (считать как min), `on_ready` (effective), `on_sleeping`
    (free), `on_unloaded`; `handle_measured/on_measure_exit` (monitor).

### 14.4 Прокси и управление

`server_run_router` (server.cpp:492): `server_models_routes` (emplace
line 512) — все роуты-запросы -> `proxy_post/proxy_get/proxy_ws` (по
`model` из JSON:
`"model"` -> resolve alias -> ensure_model_ready -> proxy);
`get_router_models` (GET /models: все модели со статусами),
`get_router_props`; управление: POST `/models` (добавить),
`/models/load`, `/models/unload`, DELETE `/models` (удалить из cache),
`/models/sse`. Stream-роуты (раздел 15.4) — router-варианты.
Presets: `--models-preset` (INI, common/preset), `--models-preset-hf`
(HF repo с preset.ini — warning "trust only known presets"),
`--models-dir`. Пресеты CLI: `--fim-qwen-*`, `--gpt-oss-*`,
`--vision-gemma-*`, `--spec-default` (arg.cpp — заполняют common_params).

```mermaid
flowchart LR
    subgraph router ["router (1 process)"]
        HTTP["server_http_context"]
        RM["server_models: mapping, monitor thread, sched"]
        PROXY["server_http_proxy (поток+пайпы на запрос)"]
    end
    subgraph child1 ["instance child 127.0.0.1:PORT"]
        S1["llama-server (role=instance)"]
    end
    subgraph child2 ["download/measure child"]
        S2["llama-server (role=download|measure)"]
    end
    HTTP --> RM
    RM -->|spawn (env CHILD_ROLE)| child1 & child2
    RM <-->|"stdin: cmd_router_to_child:exit<br/>stdout: cmd_child_to_router:state:json"| child1
    RM <-->|"stdout: state=measuring {min,max}"| child2
    PROXY -->|HTTP forward| S1
    S1 -->|SSE /models/sse: status, memory| RM
```

## 15. Прочие возможности сервера

### 15.1 Metrics

`server_metrics` (server-common.h:505): cumulative с t_start: buckets
prompt/predict (count, steps — без "free" первого токена, time),
`n_prompt_cached`, `n_decode`, `n_busy_slots`, draft-статы (n_draft_
tokens/accepted/verif_steps, n_accepted_per_pos); buckets сбрасываются
`reset_bucket` (запрос /metrics?reset). `server_slot_stats` (line 437) —
per-request: prompt cached/processed, gen, draft, timestamps
(t_start/t_prompt_last/t_gen_last), tps. `--metrics` включает
`/metrics` (Prometheus, `to_metrics`).

### 15.2 Sleep

`--sleep-idle-seconds N` => `server_queue.start_loop(N*1000)`: после N
секунд без задач (metrics не считают) — `sleeping=true`,
`handle_sleeping_state` (раздел 6) освобождает GPU; wake при задаче
(`wait_until_no_sleep`) — `load_model` заново. Во время sleep /models,
/props, /metrics отвечают кэшем (server_routes).

### 15.3 Логи промптов, media

`--log-prompts-dir` (debug: дамп prompt'ов). Media: `--media-path`
(file:// relative paths), `--media-allow-private-urls` (http(s) media);
`handle_media` (server-common.h:300) — decode URL (http/file/data-uri)
с проверкой public-адресов; `process_mtmd_prompt` (line 318) — prompt +
files -> server_tokens (media chunks + placeholder-режим для подсчёта).

### 15.4 Resumable streams (Llama Chat)

`server-stream.{h,cpp}` (668): `stream_session` — ring buffer SSE-байтов
одной conversation (conv_id = header `X-Conversation-Id` или query),
переживает обрыв HTTP-коннекта (producer пишет, reader читает с любого
offset); GC-поток (`server_stream_session_manager_start/stop` — lifecycle
в `llama_server`, server.cpp:877). Роуты: GET `/v1/stream` (resume:
`read_from` offset), POST `/v1/streams/lookup` (только СВОИ conv_id —
перебор чужих невозможен), DELETE `/v1/stream`. `server_res_spipe`
(server-stream.h:66): tee-пайп — ответ дублируется в session (на случай
обрыва). Router: conv_model_tracker (раздел 14.2) ведёт прямо к child.

### 15.5 P2P (llama-connect)

`--connect` (+`--connect-code`): после bind порта server стартует
`llama-connect` (отдельный проект ggml-org/llama-connect, WebRTC) —
удалённый браузер подключается без open-порта. `server_connect`
(server-connect.h): find_binary, start/stop, log-поток. Experimental.

### 15.6 Прочее

- `/props` POST (`--props`): динамическая смена свойств (например,
  lora-наборы); `get_res_props` (line 5647).
- `/slots` GET (мониторинг, `--slots`) / POST `action=save|restore|erase`
  (KV-состояние слота в файл, раздел 9).
- `/lora-adapters` GET/POST: hot-swap LoRA (`common_set_adapter_lora`,
  per-task lora в task_params, `--lora-init-without-apply`).
- `--warmup`: warmup-декод при загрузке.
- `--threads-http`, `--timeout` (read/write), `--sse-ping-interval`.
- GCP/Vertex AI compat (`register_gcp_compat`).
- `--embd-gemma-default` (EmbeddingGemma), `--ui-config-file`
  (json_ui_settings), `--api-prefix` (path_prefix).
- `--pooling` (none/mean/cls/last/rank) — embedding-модели (doc 06/11.1).
- `--spm-infill`, `-sp` (special tokens), `-r` (reverse prompt — CLI).

## 16. Другие инструменты (структурно)

| Tool | Файлы | Назначение / особенности |
|---|---|---|
| `llama-cli` | `tools/cli/` (cli.cpp, cli-context.cpp 700+, cli-client.cpp, cli-server.h, cli-ui.h) | Интерактивный чат. В v1.1.0 — **клиент встроенного llama-server** (раздел 1.2): `cli_server` (случайный порт, /health), `cli_context` (chat loop, tools через /tools, media staging, `/v1/chat/completions`, reasoning, output file, `--server-base`), UI — common/console.cpp (ANSI). |
| `llama-completion` | `tools/completion/completion.cpp` (960) | One-shot completion (non-interactive), свой цикл (common_prompt_batch_decode). |
| `llama-bench` | `tools/llama-bench/` (2571) | Бенчмарк: prompt processing / generation (`--n-predict`), список моделей, quantize-типы, graph-пробы; `--no-warmup`, fit-режимы. |
| `llama-batched-bench` | `tools/batched-bench/` | Бенчмарк батчированного декода (continuous batching). |
| `llama-quantize` | `tools/quantize/quantize.cpp` (984) | Квантизация GGUF (f16->q4_K, ...), imatrix (`-im`), `--keep`, `--token-embedding-kind`. |
| `llama-imatrix` | `tools/imatrix/imatrix.cpp` (2048) | Importance matrix для quantize (критично для MoE и CPU). |
| `mtmd` | `tools/mtmd/` (~29k строк) | **Multimodal**: библиотека (`mtmd.h` 700+ строк: context, input chunks, batch, gen_audio state, audio_stream, memory usage) + CLI (`mtmd-cli.cpp`); модели в `models/` (по архитектуре projector'а); видео через ffmpeg (`mtmd-helper-video-ffmpeg.cpp`); audio gen (`mtmd-helper-gen.cpp`); legacy-models. Используется сервером (mmproj) и CLI. |
| `llama-perplexity` | `tools/perplexity/` | Perplexity/KL по тексту. |
| `llama-fit-params` | `tools/fit-params/` | `common_fit_params` как CLI (раздел 2.2). |
| `llama-download` | `tools/download/` | Скачивание модели (HF cache). |
| `llama-tokenize` | `tools/tokenize/` | Tokenizer-утилита. |
| `llama-cvector-generator` | `tools/cvector-generator/` | Control vectors (doc 08). |
| `llama-export-lora` | `tools/export-lora/` | Экспорт LoRA (GGUF -> safetensors). |
| `gguf-split` | `tools/gguf-split/` | Split/merge GGUF shards. |
| `llama-rpc` | `tools/rpc/` | RPC-клиент (ggml-rpc бэкенд, doc 03). |
| `llama-tuning` | `tools/tuning/` | Лёгкий тюнинг (lr_opt, common.h:458). |
| `llama-results` | `tools/results/` | Хранилище результатов bench. |
| `llama-tts` | `tools/tts/` (262) | TTS-CLI (mtmd gen_audio, doc 11.3). |
| `llama-connect` | `tools/connect/` (CMake only) | Обёртка над внешним бинарником llama-connect (раздел 15.5). |

Общие паттерны: `common_params_parse(..., LLAMA_EXAMPLE_*)` ->
`common_init_from_params` -> свой цикл (bench: probe+decode; quantize:
gguf-load -> квантизация tensor'ов -> gguf-save; imatrix: decode по
датасету с сохранением imatrix в GGUF).

## 17. Флаги "example-specific params" -> код

(полный список — `llama-server--help.md` line 456+; doc-ссылки — 00_INDEX)

| Флаги | Где | Примечание |
|---|---|---|
| `-np/--parallel`, `-cb/--cont-batching`, `--kv-unified`, `--kv-unified-per-slot`, `--cache-idle-slots` | server.cpp:133 (auto), 140-148 (KV-пул), server-context.cpp:1495+ (slots), 1828-1929 (cache idle) | слоты, KV, batching |
| `-ctxcp/--ctx-checkpoints`, `-cms/--checkpoint-min-step` | server-context.cpp:2696 (create_checkpoint), common.h:1331 (common_prompt_checkpoint) | context checkpoints |
| `-cram/--cache-ram` | server-context.cpp:1607-1620 (prompt_cache init), server-slot-sched.h:58 (server_prompt_cache) | prompt cache (RAM) |
| `--context-shift`, `--cache-prompt`, `--cache-reuse` | server-context.cpp:3742+ (shift), 4116+ (n_past), 4152+ (KV-shift reuse) | prompt reuse |
| `--slot-save-path`, `--slot-save-checkpoints`, `/slots` | server-context.cpp:2804/2840 (save/load checkpoints), 2905/2939 (draft), server.cpp:219-220 (роут) | сохранение KV слота |
| `-sps/--slot-prompt-similarity` | server-slot-sched.h:105-117 (select/get_free_slots) | выбор слота |
| `--sleep-idle-seconds` | server-queue.h:86-103 (start_loop), server-context.cpp:1172 (handle_sleeping_state) | sleep |
| `--metrics`, `--props`, `--slots` | server.cpp:177-179, 219-220; server-common.h:505 (server_metrics); server-context.cpp:5055+ (metrics_*) | мониторинг |
| `--host/--port/--reuse-port/--path/--api-prefix/--cors-*/--api-key*/--ssl-*/--timeout/--threads-http/--sse-ping-interval` | server-http.cpp (init), server.cpp:64-104 (ex_wrapper), 355 (on_listening) | HTTP |
| `--warmup`, `-sp/--special`, `-r/--reverse-prompt` (cli) | server-context.cpp (warmup при load), task params | генерация |
| `--pooling`, `--embd-normalize`, `--embedding`, `--rerank` | common.h (cparams), server-context.cpp:2450/2584 (send_embedding/rerank) | embedding/rerank |
| `--mm*` (mmproj, image/video/mtmd-batch) | server-context.cpp:1266-1450 (mtmd init), mtmd_context_params | multimodal |
| `-a/--alias`, `--tags` | server-context.cpp:1611-1613 (model_name/aliases/tags) | API |
| `--jinja/--no-jinja`, `--chat-template*`, `--reasoning*`, `--skip-chat-parsing`, `--prefill-assistant` | server-context.cpp:1689-1790 (init, chat_params), doc 09 | chat (doc 09) |
| `--tools*`, `--mcp-*`, `--agent/--ui-agent`, `--ui*`, `--allow-unauthenticated-tools` | server.cpp:240-335 (setup_features), server-tools.cpp, server-mcp.cpp, server-cors-proxy.h | tools/MCP/UI |
| `--connect`, `--connect-code` | server-connect.{h,cpp}, server.cpp:355 (server_on_listening) | P2P |
| `--models-dir/--models-preset/--models-preset-hf/--models-max/--models-memory-margin/--models-autoload` | server-models.cpp, server-models-sched.cpp, common/preset.cpp, server.cpp:492+ (router) | router (раздел 14) |
| `--media-path`, `--media-allow-private-urls` | server-common.h:300 (handle_media) | media |
| `--lora-init-without-apply`, `/lora-adapters` | server-context.cpp:1931+ (launch, aLoRA), common_set_adapter_lora (common.cpp:1679) | LoRA hot-swap |
| `--tts-lang`, `--tts-voice` | server-context.cpp:3667 (process_tts_slots), mtmd-helper-gen | TTS (раздел 11.3) |
| `--fim-qwen-*`, `--gpt-oss-*`, `--vision-gemma-*`, `--spec-default` | arg.cpp (presets) | готовые конфиги |
| `--log-prompts-dir`, `--ui-config-file` | server-context.cpp (init), server.cpp | debug/UI |
| `-lcs/-lcd` (lookup cache) | doc 10.10 (ngram lookup) | lookup decoding |

## 18. Карта функций (file:линии)

| Что | Файл:линии |
|---|---|
| endpoint-таблица | tools/server/server.cpp:174-223 |
| role detect / prepare params | server.cpp:106-172 |
| router: запуск, proxy роуты | server.cpp:492-632 |
| instance: запуск, SSE, load | server.cpp:635-820 |
| download/measure child | server.cpp:406-490 |
| server_run (dispatch ролей, preset -hf) | server.cpp:823-858 |
| main `llama_server` | server.cpp:860-891 |
| embedded-вход (CLI) | server.cpp:893-901 |
| ex_wrapper (exceptions) | server.cpp:64-104 |
| security features | server.cpp:240-335 |
| server_context (публичный) | tools/server/server-context.h:42-80 |
| server_routes (handlers, кэш при sleep) | server-context.h:84-185 |
| server_context_impl | server-context.cpp:1035-1223 |
| load_model | server-context.cpp:1224-1663 |
| init (queue wiring, chat) | server-context.cpp:1665-1790 |
| prompt cache: cache_idle_slots / update / try_clear | server-context.cpp:1828-1929 |
| launch_slot_with_task | server-context.cpp:1931-2120 |
| process_token (stop-условия) | server-context.cpp:2121-2249 |
| send_error / partial / final / embd / decision / rerank | server-context.cpp:2307-2619 |
| launch child slots (n_cmpl) | server-context.cpp:2646-2695 |
| create_checkpoint / slot save-load | server-context.cpp:2696-2980 |
| process_single_task | server-context.cpp:2981-3389 |
| iterate / abort / slot_audio_step | server-context.cpp:3390-3520 |
| update_slots (main loop step) | server-context.cpp:3521-3652 |
| process_realtime_slots / process_tts_slots | server-context.cpp:3653-3741 |
| pre_decode | server-context.cpp:3742-4566 |
| use_mixed_batch / add_prompt_mixed | server-context.cpp:4567-4627 |
| decode | server-context.cpp:4628-4766 |
| post_decode (sample, spec verify) | server-context.cpp:4767-5035 |
| n_ctx_slot | server-context.cpp:5036-5045 |
| metrics helpers | server-context.cpp:5055-5265 |
| server_task / task_params / result | tools/server/server-task.h (13-355, 362-699) |
| server_queue / server_response / reader | tools/server/server-queue.h |
| server_tokens (media, hashes) | tools/server/server-common.h:187-300 |
| server_slot_stats / server_metrics | server-common.h:437-505 |
| router child protocol (env, cmd, states) | server-common.h:790-870 |
| server_model_meta / server_models / routes | tools/server/server-models.h (25-486) |
| models sched (queue, memory) | tools/server/server-models-sched.h |
| decision models | tools/server/server-decision.h |
| MCP transport/manager | tools/server/server-mcp.h |
| tools | tools/server/server-tools.h |
| realtime slot | tools/server/server-realtime.h |
| stream sessions / spipe | tools/server/server-stream.h |
| chat конвертеры | tools/server/server-chat.h |
| JSON schema -> task_params | tools/server/server-schema.h |
| common_params / init / batch / memory / checkpoint | common/common.h (476, 1022-1050, 1107-1180, 1063, 1331) |
| common_init_result ctor / from_params | common/common.cpp:1276-1437, 1437-1557 |
| common_context_can_seq_rm | common/common.cpp:1589-1635 |
| fit: fit_params / measure / breakdown | common/fit.cpp:980, 202/169, 1007/1112 |
| arg parsing, example-секции | common/arg.cpp (1024, 1414+) |
| CLI: embedded server | tools/cli/cli-server.h, cli-context.h |
| unified binary | app/llama.cpp:64-79 |
