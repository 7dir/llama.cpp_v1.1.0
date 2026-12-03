# 01. Карта проекта llama.cpp v1.1.0

## 1. Что это и из чего состоит

llama.cpp = **C-библиотека** (ggml) + **C++-движок инференса** (llama) + **инструменты**.

Три независимых уровня, каждый с собственным C-API:

```mermaid
graph TD
    subgraph L4["Уровень 4: Инструменты (tools/, app/)"]
        SRV["llama-server (HTTP API, OpenAI-совместимый)"]
        CLI["llama-cli (интерактивный чат)"]
        BENCH["llama-bench / quantize / imatrix / mtmd ..."]
    end

    subgraph L3["Уровень 3: Движок (src/)"]
        CTX["llama_context - жизненный цикл: модель+память+граф"]
        GRAPH["llama_graph - построение ggml-графа от модели"]
        MEM["llama_kv_cache / llama_memory - KV-кэш"]
        SAMPLER["llama_sampler - выбор токенов"]
        MODELS["src/models/*.cpp - 170+ архитектур"]
    end

    subgraph L2["Уровень 2: Тензорный слой (ggml/)"]
        GGML["ggml - тензоры, ops, граф (ggml.c, 8k строк)"]
        BACKEND["ggml-backend - абстракция устройств и планировщик"]
        ALLOC["ggml-alloc - аллокатор вычислительной памяти"]
    end

    subgraph L1["Уровень 1: Бэкенды (ggml/src/ggml-*/)"]
        CPU["ggml-cpu (SIMD, x86/ARM/RISC-V)"]
        CUDA["ggml-cuda (NVIDIA, PTX-ядра)"]
        OTHER["metal, vulkan, opencl, sycl, hip, rpc, blas, ..."]
    end

    SRV --> CTX
    CLI --> CTX
    BENCH --> CTX
    CTX --> GRAPH
    CTX --> MEM
    CTX --> SAMPLER
    GRAPH --> MODELS
    GRAPH --> GGML
    MEM --> GGML
    GGML --> BACKEND
    BACKEND --> ALLOC
    BACKEND --> CPU
    BACKEND --> CUDA
    BACKEND --> OTHER
```

**Наш фокус: уровни 1-2 + CPU и CUDA.** Остальные бэкенды (metal/vulkan и т.д.)
структурно одинаковы: каждый реализует интерфейс `ggml_backend_i` (см. 03_документ).

## 2. Дерево каталогов (то, что важно)

```
llama.cpp/
|-- include/
|   |-- llama.h               Публичный C-API движка (llama_model/llama_context/llama_batch...)
|   `-- llama-cpp.h           C++ обёртка (RAII)
|
|-- ggml/                     Тензорная библиотека (самодостаточна, C-ядро)
|   |-- include/
|   |   |-- ggml.h            API: ggml_tensor, ggml_type, ggml_op, ggml_cgraph, ops-функции
|   |   |-- ggml-backend.h    API: device/backend/buffer/scheduler (ядро мульти-бэкенда)
|   |   `-- ggml-*.h          Публичные API отдельных бэкендов
|   `-- src/
|       |-- ggml.c            (8257 стр) создание тензоров, все ops, build_graph
|       |-- ggml-quants.c     (5772) layout квантов (Q4_0, Q4_K, IQ4_XS, NVFP4...), dequant
|       |-- ggml-backend.cpp  (3074) реестр бэкендов, планировщик (sched), копирование
|       |-- ggml-alloc.c      (1171) ggml_gallocr - аллокатор для вычислительных тензоров
|       |-- gguf.cpp          GGUF-формат (метаданные + тензоры в файле)
|       |-- ggml-cpu/         CPU-бэкенд (см. 04)
|       `-- ggml-cuda/        NVIDIA-бэкенд (см. 05)
|
|-- src/                      Движок llama.cpp (C++, зависит от ggml)
|   |-- llama.cpp             точка входа C-API (llama_init_from_gguf и т.п.)
|   |-- llama-context.*       llama_context: связка model+memory+graph+sched
|   |-- llama-model.*         llama_model: веса, hparams, vocab, offload на устройства
|   |-- llama-graph.*         build_graph: из модели в ggml_cgraph (сердце инференса)
|   |-- llama-kv-cache.*      KV-кэш (linear/swa/hswa/idx/dsa...)
|   |-- llama-memory*.cpp     абстракция памяти: kv + recurrent (Mamba/RWKV) + hybrid
|   |-- llama-model-loader.*  загрузка GGUF: тензоры, метаданные, offload-политики
|   |-- llama-sampler.*       цепочки сэмплеров (temp, top-k, penalties, grammar...)
|   |-- llama-grammar.*       PEG-грамматики (структурированный вывод)
|   |-- llama-vocab.*         словари (BPE/SentencePiece), токенизация
|   |-- llama-mmap.*          mmap-загрузка весов
|   |-- llama-cparams.*       параметры контекста (n_ctx, n_batch, rope...)
|   |-- llama-arch.*          реестр архитектур (LLM_ARCH_LLAMA, LLM_ARCH_MIXTRAL...)
|   |-- llama-quant.*         квантизация GGUF-файлов (инструмент quantize)
|   |-- models/               170+ файлов: реализация архитектуры (по одному на модель)
|   `-- unicode.*             юникод (UTF-8/32)
|
|-- common/                   Общая утилита для инструментов (libllama-common)
|   |-- common.*              парсинг CLI-аргументов, init_model, init_context, decode-цикл
|   |-- chat.*                chat-шаблоны: Jinja-движок + PEG-парсер вывода
|   |-- jinja/                собственный Jinja-парсер (common/jinja/*)
|   |-- sampling.*            factory сэмплеров по CLI
|   |-- speculative.*         speculative decoding (ngram / draft-модель)
|   |-- ngram-*.cpp           ngram-модель для speculation
|   |-- peg-parser.*          PEG-парсер (структура вывода)
|   `-- preset.*              пресеты параметров
|
|-- tools/                    Бинарники (каждый - отдельная цель CMake)
|   |-- server/               HTTP-сервер (OpenAI API, router, MTMD)
|   |-- cli/                  интерактивный чат (llama-cli)
|   |-- completion/           однократный completion
|   |-- llama-bench/          бенчмарк pp/tg
|   |-- quantize/             квантизация моделей
|   |-- imatrix/              importance matrix для IQ*-квантов
|   |-- mtmd/                 мультимодальность (CLIP-проекторы, vision)
|   |-- perplexity/           perplexity/KL
|   |-- export-lora/          экспорт LoRA
|   `-- ...
|
|-- examples/                 Минимальные примеры API (simple, speculative, batched, ...)
|-- app/llama.cpp             Унифицированный бинарник: llama serve/cli/quantize/...
|-- conversion/               Python: конвертация HF -> GGUF
|-- tests/                    тесты (ggml + llama)
`-- docs/                     официальная документация (build.md, development/...)
```

## 3. Потоки данных: от токена к логиту

```mermaid
sequenceDiagram
    participant U as Пользователь (server/cli)
    participant C as llama_context (src/llama-context.cpp)
    participant M as llama_memory (KV-кэш)
    participant G as llama_graph (build_graph)
    participant S as ggml_backend_sched
    participant B as бэкенд (cuda/cpu)

    U->>C: llama_decode(ctx, batch)  [токены, pos, seq_id]
    C->>M: reserve(batch) - выделить место в KV
    C->>G: build_graph(hparams, model, batch, ...)
    Note over G: по src/models/<arch>.cpp:<br/>token -> embed -> N x layer -> norm -> logits<br/>создаются ggml_tensor + ops, добавляются в cgraph
    G->>S: cgraph (DAG тензоров)
    S->>S: split_graph: режет граф на split'ы по бэкендам<br/>(где лежат веса, что поддерживает бэкенд)
    S->>B: graph_compute(split_i) для каждого split
    B-->>C: тензор logits готов (копируется на хост, если нужно)
    C-->>U: llama_get_logit(ctx, n, i) / embeddings
    U->>U: llama_sampler (temp, top-k, grammar...) -> новый токен
```

Ключевые инварианты:
- **batch** (`llama_batch`) - набор (token, pos, seq_id, logits) для N последовательностей.
- **pos** - позиция токена в последовательности (нужна для RoPE).
- **seq_id** - идентификатор последовательности (KV-кэш разделяет ячейки по seq_id).
- Один `llama_decode` = один проход графа по batch (1..n_batch токенов).

## 4. Что где живёт: таблица "если я хочу..."

| Хочу понять / изменить | Смотреть |
|-------------------------|----------|
| Как устроены тензоры и ops ggml | `ggml/include/ggml.h`, `ggml/src/ggml.c` |
| Как работает квантование (Q4_K, IQ4_XS...) | `ggml/src/ggml-quants.c/h`, `ggml-cpu/quants.c` |
| Как бэкенды регистрируются и выбираются | `ggml/src/ggml-backend.cpp`, `ggml-backend-reg.cpp` |
| Как граф режется по устройствам (split) | `ggml/src/ggml-backend.cpp` (ggml_backend_sched_*) |
| CPU-ядра (matmul, rope, softmax) | `ggml/src/ggml-cpu/` (см. 04) |
| CUDA-ядра | `ggml/src/ggml-cuda/` (см. 05) |
| Как модель превращается в граф | `src/llama-graph.cpp`, `src/models/models.h` |
| Как загружается GGUF | `src/llama-model-loader.cpp`, `ggml/src/gguf.cpp` |
| KV-кэш | `src/llama-kv-cache.cpp`, `src/llama-kv-cells.h`, `llama-memory*` |
| Сэмплирование | `src/llama-sampler.cpp` |
| Chat-шаблон (Jinja) | `common/chat.cpp`, `common/jinja/` |
| Speculative decoding | `common/speculative.cpp`, `src/models/eagle3.cpp`, `docs/speculative.md` |
| Сервер | `tools/server/` |
| Как добавить новую модель | `docs/development/HOWTO-add-model.md`, `src/models/gpt2.cpp` (простейший пример) |

## 5. Целевая архитектура модели (типовой Transformer)

```mermaid
graph LR
    T[токен] --> E["tok_emb (embed)"]
    E --> POS["+ pos_emb (если есть)"]
    subgraph L["x N слоёв (src/models/<arch>.cpp)"]
        direction TB
        N1["attn_norm (RMSNorm/LayerNorm)"]
        R["rope (позиции)"]
        QKV["qkv proj (MUL_MAT)"]
        A["flash_attn_ext (Q,K,V + K-кэш)"]
        AO["attn_out proj"]
        N2["ffn_norm"]
        FFN["FFN: gate/up proj -> SiLU -> down proj"]
        RES["residual add"]
        N1 --> R --> QKV --> A --> AO --> RES
        N2 --> FFN --> RES
    end
    POS --> N1
    RES --> NORM["final norm"]
    NORM --> LMH["lm_head (MUL_MAT или shared embed)"]
    LMH --> LOGITS[logits]
```

Вариации в реестре архитектур (`llama-arch.cpp`): MoE-FFN (MIXTRAL, DEEPSEEK),
SWA/DSA-attention, recurrent (MAMBA, RWKV), hybrid (JAMBA), TTS/codec, diffusion (LLADA).

## 6. Размерность: что реально читать

| Блок | Строк (приблизительно) | Приоритет |
|------|------------------------|-----------|
| ggml core (ggml.c + ggml.h + ggml-quants.c) | ~17k | 1 (обязательно) |
| ggml-backend (cpp + alloc + impl.h) | ~5k | 1 |
| ggml-cpu | ~10k (из них arch-специфика x86 ~5k) | 1 (для CPU) |
| ggml-cuda | ~31k (ggml-cuda.cu 7k, mmvq 1.7k, fattn 0.9k, ...) | 1 (для NVIDIA) |
| src/ движок | ~30k (context 5k, graph 5k, model 4.5k, kv 3k, sampler 4.4k) | 1 |
| src/models/ | ~25k (170 файлов) | 2 (конвенции + 2-3 модели) |
| common/ | ~20k | 2 |
| tools/server | ~15k | 3 (по интересам) |
| tests/ | ~40k | 3 (по мере работы) |
