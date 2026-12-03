# llama.cpp v1.1.0 - Руководство по исходникам (CPU + NVIDIA/CUDA)

> Цель: разобраться в устройстве исходников llama.cpp v1.1.0 по "полочкам",
> чтобы активно участвовать в разработке. Фокус: **CPU** и **NVIDIA CUDA**
> (конфигурация: V100 16Gb, compute capability sm_70 / Volta).
>
> Все документы в этой папке описывают **устройство кода**, а не настройки
> запуска или сборки (сборкой занимается devops).

## Промпт для нового окна (копировать)

> Файл входа — **роутер, а не саммари**: новый агент открывает **только**
> документы, указанные для его задачи (см. ниже «Оглавление — куда идти
> по задаче»), а не все 13 подряд. Блок ниже копировать в новое окно как есть.

```text
Ты работаешь с исходниками llama.cpp v1.1.0 (CPU + NVIDIA/CUDA, V100 sm_70).
Документация: docs_llama.cpp/ (13 документов + папка sm70/).
Чтобы начать, НЕ читай все документы подряд:
1. Открой docs_llama.cpp/00_INDEX.md -> раздел «Оглавление — куда идти по задаче (задача -> документ)».
2. Найди там свою задачу и открой ТОЛЬКО указанные документы (секции).
3. Соблюдай правила из 00_INDEX.md «Важные правила проекта (из AGENTS.md)».
4. Состояние проекта: 00_INDEX.md «Состояние» + «Что делать дальше (итог)».
Файлы создавать/изменять только внутри docs_llama.cpp/ (для задач разработки — в рабочем репо).
```

## Состояние (обновлено 2026-12-04, после pass 7 — DOCS 01-13 ГОТОВЫ; следующий приоритет — sm70)

> Журнал: pass 4a (2026-12-03) - doc 09 + help-снапшот (git 859999c);
> pass 4b (2026-12-03) - doc 10 speculative (git 39437e7);
> pass 5 (2026-12-03) - doc 11 tools/server/common (server-context
> queue/slot/decode-loop, router, tools/MCP, fit, другие tools) (git 5a3e6af);
> pass 6 (2026-12-03) - doc 12 howto: чек-листы (модель/op/квант/бэкенд),
> EAGLE-4 (факты 2026-12-03: EAGLE-Corp, config Qwen3.8-27B-EAGLE4,
> issue #30925, community-GGUF), точки роста V100 sm_70;
> pass 7 (2026-12-04) - doc 13: интеграционный дайджест проекта sm70
> (V100 sm_70, форк sm70-attn → v1.1.0, ветка sm70-port): прочитана вся
> документация sm70/ (START/DEEP-DIVES/HISTORY/REFERENCE-FORK/ARCHIVE),
> факты сверены по коду $DST (10 spot-check); приоритеты пересмотрены:
> EAGLE-4 -> низкий (справка), V100 sm_70 -> следующий; + в сам индекс
> добавлен роутер: «Оглавление — куда идти по задаче (задача -> документ)»
> (4 таблицы: понимание/задачи/lookup/симптом) и «Промпт для нового окна» —
> чтобы в новом чате открывать только нужные 1-2 документа, а не все 13.
>
> Корректировки pass 6: (1) даты pass 4b/5 в шапке были 2026-12-03/12-04,
> по факту все файлы созданы 2026-12-03 (таймстемпы 22:37-22:42) — даты
> приведены к фактическим; (2) git-хэши pass 4b/5 добавлены в журнал
> (39437e7, 5a3e6af); (3) строка EAGLE-4 в карте функций (раздел C) -
> теперь указывает на 12 §5 с фактами.
>
> Наблюдение pass 7 (обновлено 2026-12-04): `7dir__sm70-attn.git` и
> `7dir__sm70-attn.git_BAD` — УСТАРЕЛИ; $SRC теперь =
> `7dir__sm70-attn_mirror.git` (main @ ae5af75c4) — обновлённое зеркало
> автора sm70-attn; все сверки «против $SRC» — по mirror (зафиксировано в 13 §2).

| # | Документ | Статус |
|---|----------|--------|
| 00 | `00_INDEX.md` | этот файл: **роутер** (промпт для нового окна + оглавление «задача -> документ»), план, статус, карта функций |
| 01 | `01_overview.md` | готов (карта проекта, потоки данных, диаграммы) |
| 02 | `02_ggml_core.md` | готов (ядро ggml: тензоры, кванты, ops, граф) |
| 03 | `03_ggml_backend.md` | готов (слой бэкендов: reg/dev/sched/alloc) |
| 04 | `04_ggml_cpu.md` | готов (CPU: SIMD, matmul, треддинг) |
| 05 | `05_ggml_cuda.md` | готов (CUDA: mmvq/mmq/fattn, особенности sm_70) |
| 06 | `06_llama_engine.md` | готов (движок: context/model/graph/decode) |
| 07 | `07_kv_memory.md` | готов (KV-кэш, memory, hybrid, moe-cache) |
| 08 | `08_models.md` | готов (реестр архитектур, паттерн модели, HOWTO) |
| 09 | `09_sampler_chat.md` | готов (Pass 4a: сэмплеры, backend sampling, grammar GBNF/LLGuidance, chat/jinja/PEG, reasoning budget) |
| 10 | `10_speculative.md` | готов (Pass 4b: фреймворк spec, draft/target-цикл, NextN API, draft-simple/eagle3/mtp/dflash-семейство, ngram-семейство, server-слоты, параметры, чек-лист нового drafter, указатель eagle4) |
| 11 | `11_tools_server.md` | готов (Pass 5: слоты/queue/decode-цикл server, prompt cache/checkpoints, continuous batching, router/child-процессы, tools/MCP, realtime/TTS/decision, OAI/Anthropic-совместимость, common init/fit/arg, карта других tools, флаги example-specific) |
| 12 | `12_howto_tasks.md` | готов (Pass 6: чек-листы модель/op/квант/бэкенд, EAGLE-4: факты+gap-анализ+5 фаз, точки роста V100 sm_70, как влиться в upstream) |
| 13 | `13_sm70_integration.md` | готов (Pass 7: дайджест проекта sm70 — V100 sm_70: состояние/гейты, 10 интеграционных точек, 4 диаграммы (сток/порт/блоки/слои), цифры perf, 5 корневых причин, алгоритм фичи/фикса, harness, кросс-ссылки на 01-12, приоритеты) |
| -  | `llama-server--help.md` | сохранён: полный `llama-server --help` v1.1.0 |
| -  | `sm70/` (папка) | документация проекта sm70 (5 файлов истины START/, DEEP-DIVES/, HISTORY/, REFERENCE-FORK/, ARCHIVE/) — полная; doc 13 = её дайджест |

## Как читать (порядок)

1. **01** - карта проекта (что где лежит, слои, поток данных).
2. **02-05** - уровни вычислений: ggml core -> backend-слой -> CPU -> CUDA.
3. **06-08** - движок: context/decode -> KV/память -> модели.
4. **09** - функциональный слой 1: сэмплирование, chat, грамматики.
5. **10** - функциональный слой 2: спекулятивное декодирование (draft/verify).
6. **11** - прикладной слой: server (слоты, HTTP, router, tools), common, другие tools.
7. **12** - задачи на будущее (чек-листы модель/op/квант/бэкенд, план
   EAGLE-4, точки роста V100, как влиться в upstream).
8. **13** - порт sm70 (V100 sm_70): интеграционный дайджест; перед работой
   по задачам sm70 (G10/T27/T28) и чтением `sm70/START/*`.

Диаграмм много и они разнесены по документам по блокам (не одна общая):
01 - слои проекта, поток decode, слой трансформера; 02 - ops-пайплайн;
03 - иерархия backend-объектов, work-флоу планировщика, связка с движком;
04 - CPU-флоу plan/compute; 05 - выбор ядра matmul, FA; 06 - классы, decode-цикл;
07 - память/cells; 08 - паттерн файла модели;
09 - схема CPU/GPU-путь сэмплирования, цепочка сэмплеров, граф backend-
    sampling, grammar PDA, chat session flow, reasoning budget state machine;
10 - система spec (слои), раунд draft/verify (sequence), eagle3 deferred
    boundary, DFlash injection/блок, verify-пути server (flowchart);
11 - слои прикладного (CMake libs, app-бинарник), поток HTTP->queue->slots->
    result (sequence), state machine слота, раунд pre/decode/post_decode
    (flowchart), router<->child-процессы (flowchart);
12 - путь новой модели (python->GGUF->C++), путь нового op (ggml.h->ggml.c
    ->CPU/CUDA), путь квантового типа (core->CPU/CUDA/инструменты),
    иерархия бэкенд-объектов (reg/dev/buft/buffer/stream), фазы EAGLE-4,
    карта "что за чем" (итог серии);
13 - сток v1.1.0 (flowchart), порт (env-gated ветки, flowchart), блоки A-H
    <-> задачи <-> файлы <-> гейты (flowchart), слои порта для rebase (flowchart).

## Оглавление — куда идти по задаче (задача -> документ)

**Правило:** новый чат / новая задача — смотри это оглавление, находь свою
строку, открывай **только** указанные документы (секции). Линейный порядок
чтения (выше) — только для первичного онбординга.

### A. Понимание архитектуры (хочу понять -> документ)

| Хочу понять | Doc |
|---|---|
| Проект целиком, слои, поток данных | 01 |
| ядро ggml: тензоры, ops, граф, кванты | 02 |
| слой бэкендов: reg/dev/sched/alloc | 03 |
| CPU-бэкенд: SIMD, matmul, треддинг | 04 |
| CUDA-бэкенд: mmvq/mmq/fattn, sm_70 (V100) | 05 |
| движок: context/model/graph/decode | 06 |
| KV-кэш, память, hybrid, moe-cache | 07 |
| модели: реестр, паттерн архитектур | 08 |
| сэмплирование, chat, grammar, reasoning | 09 |
| спекулятивное декодирование: draft/verify | 10 |
| server/tools/common: слоты, HTTP, router, MCP | 11 |

### B. Задачи / чек-листы (хочу сделать -> документ + §)

| Задача | Doc | § | Читать с |
|---|---|---|---|
| добавить новую модель (архитектуру) | 12 | §1 | 08 (паттерн) |
| добавить новый op | 12 | §2 | 02, 05 |
| добавить новый квантовый тип | 12 | §3 | 02 |
| добавить новый бэкенд | 12 | §4 | 03 |
| добавить новый drafter (speculative) | 10 | §13 | 08, 12 |
| добавить сэмплер | 09 | весь | — |
| **V100 sm_70: состояние / следующая задача (G10/T27/T28)** | 13 | §3, §15 | sm70/START/SPEC |
| V100 sm_70: добавить фичу | 13 | §11 | sm70/START/ARCHITECTURE §8 |
| V100 sm_70: баг (симптом -> блок) | 13 | §10 | sm70/START/BLOCKS §2 |
| V100 sm_70: env-переменные | 13 | §7 | sm70/START/ARCHITECTURE §6 (полная) |
| V100 sm_70: новая модель (gqa 8/16, делитель) | 13 | §3, §13 | 08, sm70/ARCHIVE (анализ 12-03) |
| отправить PR в upstream | 12 | §7 | — |
| EAGLE-4 (будущее, низкий приоритет) | 12 | §5 | 10 §14 |

### C. Флаг -> исходник (справка)

По разделам `llama-server --help` — таблицы в этом файле:
§A common (модель/контекст/устройства) · §B sampling · §C speculative · §D server.
Полный текст help: `llama-server--help.md`.

### D. Симптом / баг -> куда смотреть сначала

| Симптом | Doc |
|---|---|
| медленный prefill/attention, выбор ядра CUDA | 05 |
| медленно на CPU | 04 |
| не те токены / сэмплирование / grammar | 09 |
| KV / OOM / контекст / rollback | 07 |
| модель не грузится / новая архитектура | 08 |
| спекуляция медленная / draft не работает | 10 |
| server / слоты / HTTP / router | 11 |
| V100-специфично (attention/TP2/GDN) | 13 + sm70/START/BLOCKS §2 |
| сборка / cmake — devops, вне доков | — |

## План исследования (multi-pass)

Проект слишком большой для однократного чтения. Исследование ведётся заходами;
после каждого захода документы пополняются, чтобы знания не терялись между
сессиями. Каждый pass = 1-2 сессии работы.

### Pass 1: Картина мира + ядро ggml - ВЫПОЛНЕН
- [x] Топ-уровень: дерево каталогов, размеры, версия
- [x] AGENTS.md, CONTRIBUTING.md, docs/development/HOWTO-add-model.md
- [x] `ggml/include/ggml.h` - API тензорной библиотеки
- [x] `ggml/src/ggml.c` (структурно), `ggml-alloc.c`, `ggml-quants.c` (структурно)
- [x] Документы 01, 02

### Pass 2: Бэкенды CPU и CUDA - ВЫПОЛНЕН
- [x] `ggml/src/ggml-cpu/` - ggml-cpu.c, arch/, ops, quants, threading
- [x] `ggml/src/ggml-cuda/` - ggml-cuda.cu, mmvq/mmq/mmvf, fattn, rope, softmax
- [x] Особенности sm_70 (V100): FA-версии, tensor cores, k-quant types
- [x] Документы 03 (доп.), 04, 05

### Pass 3: Инференс-движок + память + модели - ВЫПОЛНЕН
- [x] `src/llama-impl.h`, `llama-context.*`, `llama-model.*`, `llama-graph.*`
- [x] KV-кэш: `llama-kv-cache.*`, `llama-memory*`, dsa/moe-cache
- [x] `src/models/models.h` - конвенции описания моделей
- [x] Документы 06, 07, 08

### Pass 4a: Сэмплер, chat-шаблоны, грамматики - ВЫПОЛНЕН (2026-12-03)
- [x] `src/llama-sampler.{h,cpp}` (4381) - все сэмплеры: temp/temp-ext,
      top-k/p, min-p, top-n-sigma, xtc, typical, DRY (Z-algorithm),
      adaptive-p, mirostat 1/2, penalties, logit-bias, infill, greedy, dist;
      цепочка + backend sampling (probe-граф, per-seq rows, forward_select)
- [x] `common/sampling.{h,cpp}` - common_sampler: фабрика цепочки,
      fast/slow grammar path, sample_and_accept_n(_rejection)
- [x] `common/arg.cpp` - маппинг CLI -> сэмплеры (--samplers, --sampler-seq)
- [x] `src/llama-grammar.{h,cpp}` - GBNF: parser, left-factor, PDA-стэки,
      opaque tokens, partial UTF-8, lazy-грамматики с триггерами
- [x] `common/json-schema-to-grammar.cpp`, `common/llguidance.cpp`
- [x] `common/chat.cpp`, `common/jinja/`, `common/parsers/`,
      `common/chat-auto-parser*`, `common/peg-parser*` - jinja-шаблоны,
      dedicated handlers vs differential autoparser, инкрементальный PEG
- [x] `common/reasoning-budget.cpp` - state machine + Aho-Corasick
- [x] -> Документ **09** (mapping всех флагов `sampling params`)

### Pass 4b: Спекулятивное декодирование - ВЫПОЛНЕН (2026-12-03)
- [x] `common/speculative.{h,cpp}` (3759) - фреймворк: impl-иерархия, приоритеты,
      цепочка draft/accept, spec_retune (probabilistic), synth-benchmark,
      are_compatible, output limits, init draft-контекста/MTP-контекста
- [x] `common/ngram-{mod,map,cache}.{h,cpp}` - ngram-типы (simple, map-k,
      map-k4v, mod 16MB-pool, cache 3-уровневый) + lookup decoding (static/dynamic)
- [x] `src/models/{eagle3,dflash,dflash2,dspark,lilicorr}.cpp` - draft-архитектуры:
      eagle3 (fc+1 слой, d2t, ENCODE/DECODER), dflash (injection KV, варианты,
      d2t, ctx_mix, бэкенбон base/DSV4/ML4), dflash2 (conv+selector lattice),
      dspark (markov head, conf head, draw-in-graph), lilicorr (scorer)
- [x] `docs/speculative.md` - официальная документация (флаги, статистика, примеры)
- [x] Связь с движком: NextN API (llama.h 1182-1235), LLAMA_CONTEXT_TYPE_MTP,
      ctx_other, h_nextn host/device, batch-ext state, n_rs_seq, checkpoints
- [x] Server: слоты (draft-триггер 3840, verify-цикл 4889-5010, replay, state)
- [x] -> Документ **10**; раздел "как добавить drafter" (10.13) + указатель
      на eagle4 (10.14; eagle4.cpp в v1.1.0 НЕТ - задача doc 12)

### Pass 5: Инструменты, server, библиотека common - ВЫПОЛНЕН (2026-12-03)
- [x] `tools/server/` (30k строк): CMake-сплит (server-context lib SHARED с
      CLI / llama-server-impl), server.cpp (роли instance/router/download/
      measure, endpoint-таблица, security), server-context.cpp (slots, state
      machine, process_single_task, update_slots: pre_decode/decode/
      post_decode, spec-verify в post_decode, prompt cache, checkpoints,
      ctx-shift, KV-shift reuse, TTS/realtime), server-queue (yield_to_queue,
      sleep, deferred), server-task (task/result полиморфизм, decision,
      n_cmpl children), server-slot-sched (выбор слота, similarity),
      server-models(+sched) (router: child-процессы, monitor, протокол
      stdin/stdout, queue models-max, memory-margin + measure), server-
      decision (systemone), server-mcp (stdio NDJSON), server-tools
      (built-in + runtime docker/podman/ssh), server-realtime (ws, duplex),
      server-stream (resumable SSE, spipe), server-chat (OAI/Anthropic
      конвертеры), server-schema (JSON -> task_params), server-http
      (cpp-httplib)
- [x] `common/common.{h,cpp}` - common_params, common_params_parse (arg.cpp
      example-секции), common_init_from_params (pipeline), common_batch,
      common_memory (seq_rm/add/cp tgt+dft), common_context_can_seq_rm,
      common_prompt_batch_decode, common_prompt_checkpoint; `common/fit.*`
      (fit_params, measure no_alloc, breakdown)
- [x] `tools/{cli,completion,llama-bench,quantize,imatrix,mtmd,tts,...}` -
      структура (CLI = клиент встроенного llama-server на случайном порту!)
- [x] `app/llama.cpp` - унифицированный бинарник (таблица команд)
- [x] Связь флага -> кода по разделу `example-specific params` (раздел 17)
- [x] -> Документ **11**

### Pass 6: Задачи на будущее (howto) - ВЫПОЛНЕН (2026-12-03)
- [x] Чек-лист "добавить новую модель" (на базе 08 + docs/development/HOWTO-add-model.md,
      + особый случай draft-модели)
- [x] Чек-листы "новый op" (ggml.h:101 op'ы, static_assert'ы, CPU/CUDA switch'и),
      "новый квантовый тип" (ggml-common.h блок, quants.c, cpu/cuda ядра,
      gguf-py), "новый бэкенд" (5 интерфейсов ggml-backend-impl.h, ggml-rpc)
- [x] Задача "draft-eagle4": факты проверены 2026-12-03 (EAGLE-Corp, 2026
      preprint, Qwen3.8-27B-EAGLE4: 1 слой + SWA 4096 + fc_norm +
      low-rank lm_head rank128), gap-анализ v1.1.0, 5 фаз, issue #30925,
      community-GGUF, лицензия
- [x] Точки роста V100 sm_70 (8 задач: VOLTA-таблица mmvq, пороги FA,
      MMQ/cuBLAS, KV-кванты, CUDA graphs, spec-decode, 2xV100, гибрид CPU)
- [x] -> Документ **12**

### Pass 7: Документация проекта sm70 (V100 sm_70) - ВЫПОЛНЕН (2026-12-04)
- [x] Прочитана вся документация `sm70/` (README + md-files-dev + START/4
      файла + DEEP-DIVES/8 + HISTORY/3 + REFERENCE-FORK/3 + ARCHIVE/2)
- [x] Сверка фактов по коду $DST (ветка sm70-port, 10 spot-check: fattn-хуки,
      DEQUANT_FAST, --slot-save-checkpoints, p2p_ar, SKINNY, MULTI_SEQ, KV_OCC,
      GDN_CHUNK, STEP_PROF, build/bin)
- [x] Констатировано: $SRC = `7dir__sm70-attn_mirror.git` (@ ae5af75c4,
      обновлённое зеркало автора; `7dir__sm70-attn.git` и `_BAD` — устарели),
      $MDs = точная копия нашей sm70/, INI-пресеты на месте
- [x] Приоритеты: EAGLE-4 -> низкий (справка, 12 §5); V100 sm_70 -> следующий
      (G10, T28, T27, отложенные G03-G07/G09)
- [x] -> Документ **13** (дайджест: состояние, 10 точек интеграции, 4 диаграммы,
      perf, корневые причины, алгоритм фичи/фикса, harness, кросс-ссылки)

## Карта функций по разделам `llama-server --help`

Полный текст: `llama-server--help.md`. Ниже - где в исходниках живёт каждая
группа возможностей (это и есть "план по разделам": разделы плана = разделы
help; по каждой строке в нужном doc есть подробности).

### A. `common params` - модель, контекст, устройства, память

| Функция (флаги) | Где в исходниках | Doc |
|---|---|---|
| CPU threads / affinity / prio / poll (`-t`, `-tb`, `-C*`, `--prio*`, `--poll*`, `--numa`) | `ggml/src/ggml-cpu/` (threadpool, ggml-threading.cpp), `llama_cparams` | 04 |
| Контекст, число предсказаний (`-c`, `-n`, `--keep`) | `src/llama-cparams.cpp`, слоты server | 06, 11 |
| Batch / ubatch (`-b`, `-ub`) | cparams n_batch/n_ubatch, цикл ubatch'ей | 06, 07 |
| SWA full cache (`--swa-full`) | `src/llama-kv-cache-iswa.cpp` | 07 |
| Flash Attention (`-fa`) | cparams -> `build_attn` (llama-graph.cpp) -> `ggml/src/ggml-cuda/fattn.cu` | 05, 06 |
| Perf-тайминги (`--perf`) | `llama_perf_context_data` (llama-context.cpp) | 06 |
| RoPE scaling / YaRN (`--rope-*`, `--yarn-*`) | hparams из GGUF + `ggml_rope` (ggml.c), `src/llama-arch.cpp` | 02, 08 |
| KV offload / repack / no-host / op-offload (`-kvo`, `--repack`, `--no-host`, `--op-offload`) | cparams -> `ggml-backend.cpp` (sched), `llama-model.cpp` | 03, 06 |
| KV-кванты (`-ctk`, `-ctv`) | cparams type_k/type_v -> storage KV | 07 |
| RPC (`--rpc`) | `ggml/src/ggml-rpc/` (бэкенд) | 03 |
| Load mode / lazy mode (`-lm`, `-lzm`) | `src/llama-mmap.cpp`, `src/llama-model-loader.cpp` | 02, 08 |
| Устройства (`-dev`, `--list-devices`) | `ggml-backend-reg.cpp`, device-интерфейсы | 03 |
| Override tensor (`-ot`) | `src/llama-model.cpp` (buffer override) | 06, 08 |
| MoE на CPU / moe-cache (`-cmoe`, `-ncmoe`, `--moe-cache-*`) | `src/llama-moe-cache.*` | 07 |
| Dense FFN на CPU (`-ncffn`) | offload-политика `llama-model.cpp` | 06 |
| GPU layers / split / tensor-split / main-gpu (`-ngl`, `-sm`, `-ts`, `-mg`) | `llama_model_params`, `src/llama-model.cpp` | 06 |
| Fit in memory (`--fit`, `--fit-target`, `--fit-ctx`) | `common/fit.cpp` | 11 |
| Check tensors / override KV (`--check-tensors`, `--override-kv`) | `src/llama-model-loader.cpp`, `ggml/src/gguf.cpp` | 08 |
| LoRA / control vectors (`--lora*`, `--control-vector*`) | `src/llama-adapter.cpp`, `build_lora_mm` (llama-graph.cpp) | 08, 12 |
| Загрузка модели: путь / shards / HF / Docker (`-m`, `--ple`, `-hf*`, `-mu`, `-dr`) | `llama-model-loader.cpp`, `common/download.cpp`, `common/hf-cache.cpp` | 08, 11 |
| Логирование (`--log-*`, `-lv`, `-v`, `--offline`) | `common/log.cpp`, `common/hf-cache.cpp` | 11 |
| KV-кванты draft-модели (`--spec-draft-type-k/v`) | cparams draft (см. раздел C) | 10 |

### B. `sampling params` - сэмплирование и грамматики

| Функция (флаги) | Где в исходниках | Doc |
|---|---|---|
| Цепочка сэмплеров, seed, порядок (`--samplers`, `--sampler-seq`, `-s`) | `src/llama-sampler.cpp`, `common/sampling.cpp` | 09 |
| Temperature / top-k / top-p / min-p / top-n-sigma / typical / xtc | `src/llama-sampler.cpp` | 09 |
| Penalties (repeat/presence/frequency, `--repeat-*`) | `src/llama-sampler.cpp` | 09 |
| DRY / adaptive-p / dynatemp / mirostat | `src/llama-sampler.cpp` | 09 |
| logit-bias / ignore-eos (`-l`, `--ignore-eos`) | `src/llama-sampler.cpp`, `common/common.cpp` | 09 |
| Грамматики BNF/PEG (`--grammar*`) | `src/llama-grammar.cpp` | 09 |
| JSON Schema -> grammar (`-j`, `-jf`) | `common/json-schema-to-grammar.cpp` | 09 |
| Backend sampling (`--backend-sampling`) | cparams + сэмплеры на устройстве | 06, 09 |

### C. `speculative params` - спекулятивное декодирование

| Функция (флаги) | Где в исходниках | Doc |
|---|---|---|
| Фреймворк: draft+target, верификация, rollback (`--spec-type`, `--spec-draft-n-max/min`, `--spec-draft-p-split/p-min`, `--spec-draft-sampling`) | `common/speculative.cpp` | 10 |
| Параметры draft-модели (device/ngl/threads/KV-типы) (`--spec-draft-*`) | `common/speculative.cpp`, draft-контекст в `llama_context` | 10 |
| ngram-типы: simple / map-k / map-k4v / mod / cache (`--spec-ngram-*`) | `common/ngram-simple` (в speculative.cpp), `ngram-mod.cpp`, `ngram-map.cpp`, `ngram-cache.cpp` | 10 |
| Lookup decoding (static/dynamic cache) (`-lcs`, `-lcd`) | `common/speculative.cpp` + `common/ngram-cache.cpp` | 10 |
| Синтетический бенчмарк (`--spec-synth-len/rates`) | `common/speculative.cpp` | 10 |
| Draft-архитектуры (draft-eagle3/mtp/dflash/dspark/dflash2/lilicorr) | `src/models/{eagle3,mtp*,dflash,dflash2,dspark,lilicorr}.cpp` | 08, 10 |
| **EAGLE-4 (расширение, сейчас не поддерживается)** | отсутствует в v1.1.0 (и в master на 2026-12-03): EAGLE-Corp, SWA+fc_norm+low-rank head; план фаз | 12 §5 |

### D. `example-specific params` - llama-server

| Функция (флаги) | Где в исходниках | Doc |
|---|---|---|
| HTTP: host/port/cors/api-prefix/ssl/api-key/timeout/sse/metrics/props/slots (`--host`, `--port`, `--cors-*`, `--ssl-*`, `--api-key*`, `--timeout`, `--metrics`, ...) | `tools/server/server.cpp`, `server-http.cpp` | 11 |
| Слоты / continuous batching / parallel (`-np`, `-cb`, `--keep`, `--slot-prompt-similarity`, `--warmup`, `--reverse-prompt`) | `tools/server/server-context.cpp`, `server-queue.cpp` | 11 |
| Prompt cache / KV shifting / unified KV / checkpoints / cache-ram (`--cache-prompt`, `--cache-reuse`, `-kvu`, `-ctxcp`, `-cms`, `-cram`, `--kv-unified-per-slot`, `--cache-idle-slots`) | `tools/server/` + `src/llama-memory*.cpp` | 07, 11 |
| Context shift / special / spm-infill / pooling (`--context-shift`, `-sp`, `--spm-infill`, `--pooling`) | `tools/server/`, `common/common.cpp`, cparams | 06, 11 |
| Мультимодальность: mmproj, image tokens, video (`--mm*`, `--image-*`, `--mtmd-batch-*`, `--video-*`) | `tools/mtmd/`, `common/` (MTMD) | 11 |
| Chat: jinja, шаблоны, reasoning (`--jinja`, `--chat-template*`, `--reasoning-*`, `--skip-chat-parsing`, `--prefill-assistant`, `--chat-template-kwargs`) | `common/chat.cpp`, `common/jinja/`, `common/reasoning-budget.cpp` | 09, 11 |
| Embeddings / rerank (`--embedding`, `--rerank`, `--embd-normalize`, `--embd-gemma-default`) | cparams pooling, `tools/server/`, `tools/tts/` | 06, 11 |
| TTS (`--tts-lang`, `--tts-voice`) | `tools/tts/`, `common/chat-tts-norm.cpp` | 11 |
| AI-агенты: tools, MCP, UI (`--tools*`, `--mcp-*`, `--agent`, `--ui-agent`, `--ui*`, `--allow-unauthenticated-tools`) | `tools/server/server-mcp.cpp` и др., `ui/` | 11 |
| P2P connect (`--connect`, `--connect-code`) | `tools/server/server-connect.cpp`, `tools/connect/` | 11 |
| Router / multi-model (`--models-*`, `-a`, `--tags`) | `tools/server/server-models.cpp`, `server-models-sched.cpp` | 11 |
| Локальные медиа (`--media-path`, `--media-allow-private-urls`) | `tools/server/` | 11 |
| Пресеты моделей (`--fim-qwen-*`, `--gpt-oss-*`, `--vision-gemma-*`, `--spec-default`, `--slot-save-*`, `--sleep-idle-seconds`, `--log-prompts-dir`, `--lora-init-without-apply`) | `tools/server/` (server.cpp, server-models.cpp) | 11 |

## Что делать дальше (итог)

1. ~~Pass 4a -> doc 09~~ - **ГОТОВО** (2026-12-03).
2. ~~Pass 4b -> doc 10~~ - **ГОТОВО** (2026-12-03). Опоры использованы:
   09.5.4 (`sample_and_accept_n(_rejection)`) - верификация; 08 - паттерн
   файла модели (eagle3/dflash написаны по нему); 06/07 - контекст/память
   (checkpoints, seq_rm, n_rs_seq).
3. ~~Pass 5 -> doc 11~~ - **ГОТОВО** (2026-12-03). Закрывает разделы A/D
   help. Опоры использованы: 09.5.4 (verify в post_decode), 09.9 (chat
   session в слотах), 10.11 (spec в слотах), 07 (checkpoints/state_seq).
4. ~~Pass 6 -> doc 12~~ - **ГОТОВО** (2026-12-03). Опоры: 08 §4 (модели),
   10 §7/§13 (eagle3/drafter-чек-лист), 05 (V100), HOWTO-add-model.md,
   + внешние факты EAGLE-4 (проверены 2026-12-03).
5. ~~Pass 7 -> doc 13~~ - **ГОТОВО** (2026-12-04). Опоры: вся `sm70/`
   (START/DEEP-DIVES/HISTORY/REFERENCE-FORK/ARCHIVE) + spot-check кода $DST
   (ветка sm70-port). Опоры main: 05 (fattn/CUDA), 07 (KV), 11 (server),
   12 (чек-листы).

**Серия документации завершена (docs 01-13).** Дальше — разработка.
**Приоритеты (пересмотрено 2026-12-04):**
- **V100 sm_70 — СЛЕДУЮЩИЙ приоритет** (doc 13): (1) G10 — сборка +
  прогон slot-ckpt (HUMAN); (2) T28 — verify-кейсы gqa=8/16 (перед
  запуском GLM-4/Gemma3/Qwen3.6-35B); (3) T27 — decode-TC гейт +16;
  (4) отложенные G03–G07/G09 (свой пайплайн HUMAN); (5) расширение на
  новые модели (делитель весов между 2 картами) — 13 §3/§13.
- **EAGLE-4 — НИЗКИЙ приоритет, лежит для справки** (12 §5, issue #30925).
  Берём, только когда понадобится.
- Первый PR в upstream: 12 §7.3.

## Важные правила проекта (из AGENTS.md)

- Код пишется просто: "90% просто" предпочтительнее "100% сложно".
- Комментарии: 1-2 строки, без повтора кода, без unicode (`->`, `-`, `...`).
- Не вводить новые подсистемы: переиспользовать существующую инфраструктуру.
- Перед большой фичей - issue для обсуждения, чтение skills/code-review/SKILL.md.
- AI-генерация кода допустима, если человек понимает каждую строку и готов
  защищать изменения перед ревьюером.

## Быстрая карта (что где)

```
llama.cpp/
|-- include/llama.h          Публичный C-API движка (llama_context, llama_model, ...)
|-- src/                     Движок llama.cpp (C++)
|   |-- models/              190 файлов: по одному на архитектуру модели
|   +-- llama-graph.cpp      Построение вычислительного графа ggml
|-- ggml/                    Тензорная библиотека (C/C++)
|   |-- include/ggml.h       API: типы, ops, контекст
|   +-- src/
|       |-- ggml.c           Реализация ops + build_graph
|       |-- ggml-cpu/        CPU-бэкенд (SIMD-ядра, arch: x86/arm/riscv)
|       +-- ggml-cuda/       NVIDIA-бэкенд (PTX-ядра, split, FA)
|-- common/                  Общее: CLI-аргументы, chat, сэмплирование, jinja,
|                            speculative, ngram, fit, download/hf-cache, log
|-- tools/                   Бинарники: server, cli, completion, llama-bench,
|                            quantize, imatrix, mtmd, tts, connect, ...
|-- app/llama.cpp            Унифицированный бинарник (llama serve/cli/...)
|-- examples/                Простые примеры использования API
`-- docs/                    Официальная документация
```

## Навигация по ключевым концепциям

- **Тензор** (`ggml_tensor`) - массив чисел + shape + strides + тип (f32, q4_0, ...)
- **Контекст ggml** (`ggml_context`) - арена памяти + список тензоров + граф
- **Op** (`ggml_op`) - операция над тензором (MUL_MAT, ADD, SOFT_MAX, ...)
- **Граф** (`ggml_cgraph`) - DAG из тензоров, топологический порядок вычисления
- **Бэкенд** (`ggml_backend`) - реализация compute для набора ops (cpu, cuda, ...)
- **Движковый контекст** (`llama_context`) - модель + память + граф + параметры
- **KV-кэш** (`llama_kv_cache`) - cells/streams память для key/value attention
- **Model architecture** - структура модели (нормы, attention, FFN) в src/models/
- **Draft model** - маленькая модель для спекулятивного декодирования
  (eagle3, dflash, ...) + `common/speculative.cpp`
