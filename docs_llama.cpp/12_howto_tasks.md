# 12. Задачи на будущее: чек-листы, EAGLE-4, точки роста V100

> Итоговый документ серии (pass 6). Здесь "что делать дальше" для активной
> разработки llama.cpp: чек-листы типовых задач (модель / op / квант /
> бэкенд), детальный план EAGLE-4 и точки роста для V100 sm_70.
> Опоры: doc 08 (модели), doc 10 (speculative), doc 04/05 (CPU/CUDA),
> `docs/development/HOWTO-add-model.md` (официальный HOWTO).
> Факты по EAGLE-4 проверены 2026-12-03 (GitHub/HF, см. 5.7).

## 0. Как пользоваться

- Разделы 1-4 — чек-листы "как добавить X": по каждому — где лежит код
  (файл:строка в v1.1.0), шаги, проверки. Делать можно в любом порядке,
  они независимы.
- Раздел 5 — главная фича-задача: EAGLE-4 (факты, gap-анализ, фазы).
- Раздел 6 — оптимизации под V100: что измерять и где крутить.
- Раздел 7 — как влиться в upstream (правила, CI, первый PR).

---

## 1. Чек-лист "добавить новую модель" (архитектуру)

Полный текст: `docs/development/HOWTO-add-model.md` (проверен, актуален).
Коротко — по шагам:

```mermaid
flowchart LR
    subgraph py["Python (конвертация)"]
        A["conversion/<name>.py<br/>@ModelBase.register"] --> B["gguf-py/constants.py<br/>MODEL_ARCH, TENSORS"]
        B --> C["tensor_mapping.py<br/>HF-имена -> GGUF"]
        A --> D["set_gguf_parameters<br/>set_vocab<br/>modify_tensors"]
    end
    subgraph cpp["C++ (движок)"]
        E["llama-arch.h/.cpp<br/>llm_arch + имена"] --> F["llama-model-loader.cpp<br/>нестандартные KV"]
        E --> G["src/models/name.cpp<br/>load_* + build_arch_graph"]
        G --> H["llama_model_mapping<br/>(llama-model.cpp)"]
    end
    C -->|"GGUF-файл"| E
```

### 1.1 Шаг 0: необратимые решения (сначала!)
- [ ] Выбрать строку GGUF-арха (`MODEL_ARCH.X`) и имя `src/models/<name>.cpp`.
      **После публикации GGUF-файлов в сообществе переименовать нельзя**
      (сломает чужие файлы).
- [ ] Найти HF-референс (желательно small, non-gated) для `@example`.

### 1.2 Шаг 1: конвертация HF -> GGUF (python)
- [ ] `conversion/`: класс `TextModel`/`MmprojModel` с
      `@ModelBase.register("XxxForCausalLM")`, `@ModelBase.example(...)`,
      `model_arch = gguf.MODEL_ARCH.X`.
- [ ] `gguf-py/gguf/constants.py`: `MODEL_ARCH`, `MODEL_ARCH_NAMES`,
      `MODEL_TENSORS` (список тензоров).
- [ ] `gguf-py/gguf/tensor_mapping.py`: маппинг HF-имён -> GGUF
      (`{bid}` = номер слоя). Сначала искать существующее эквивалентное имя.
- [ ] При необходимости override: `set_gguf_parameters` (hparams),
      `set_vocab`, `modify_tensors` (трансформация весов).
- [ ] Тензоры заканчиваются `.weight`/`.bias` (ожидает `quantize`).

### 1.3 Шаг 2: архитектура в llama.cpp
- [ ] `src/llama-arch.h`: новый `llm_arch` enum.
- [ ] `src/llama-arch.cpp`: `LLM_ARCH_NAMES` (+ `LLM_KV_NAMES`,
      `LLM_TENSOR_NAMES`, `LLM_TENSOR_INFOS` при необходимости).
- [ ] `src/llama-model-loader.cpp`: нестандартное чтение метаданных.
- [ ] `src/llama-model.cpp` -> `llama_model_rope_type`: case для RoPE.
- [ ] **Grep по `LLM_ARCH_`**: все switch/iterate (model-saver, обязательные
      hparams, MoE-метаданные). Пропуск = CI-сбой `test-llama-archs`.

### 1.4 Шаг 3: граф `src/models/<name>.cpp`
- [ ] `struct llama_model_<name> : llama_model_base`.
- [ ] `load_arch_hparams` / `load_arch_tensors` / `build_arch_graph`
      (паттерн doc 08 §2; примеры: `llama.cpp`, `dbrx.cpp`, `bert.cpp`).
- [ ] Использовать общий слой: `build_norm/build_qkv/build_attn/build_ffn/
      build_moe_ffn` (doc 08 §3) — не писать attention руками.
- [ ] `llama_model_mapping` (`src/llama-model.cpp`): case -> struct.
- [ ] Новые ops для бэкендов можно добивать отдельным PR (HOWTO §3).

### 1.5 Шаг 4 (опц.): мультимодальность (libmtmd, `tools/mtmd/`)
- [ ] Конвертер: подкласс `MmprojModel`.
- [ ] `mtmd-model.cpp` (hparams+tensors), `mtmd-subcontext.cpp` (входы),
      `mtmd.cpp` (preprocessor — чаще реюз).
- [ ] Энкодер-граф: реюз siglip/pixtral/qwen + projector.
  Anti-паттерн: model-specific API/CLI в libmtmd; правки `llama-mtmd-cli`.

### 1.6 Проверки (минимум)
- [ ] `cli`, `completion`, `imatrix`, `quantize`, `server` запускаются.
- [ ] Бэкенды CPU + CUDA (+ METAL по возможности).
- [ ] Граф: `llama-eval-callback` (`examples/eval-callback/`),
      `GGML_BACKEND_DEBUG=1`, `LLAMA_DEBUG=1`.

### 1.7 Подводные камни (из HOWTO Tips)
- Трансформации весов — **в конвертации** (`modify_tensors`), не в графе.
  Исключение: `w * const_scale` — оставить в графе, scale в GGUF-метаданные
  (стабильность квантования).
- RoPE: `ggml_rope_ext` (без sin/cos-матриц; фьюжн, память). Частичный
  "nope": `n_dims < head` или `ggml_rope_set_offset` — **не** views+concat.
  `rope_freqs` в GGML — обратный (inverse) массив; `freq_base=1.0` +
  `freq_scale` для масштабирования позиций.
- Измерения ggml = pytorch в обратном порядке (`ne[0]` = последний dim).

### 1.8 Особый случай: draft-модель (паттерн eagle3)
Для spec-модели (см. doc 10 §7) поверх этого паттерна:
- [ ] Метаданные: `target_layers` (3 слоя target), `target_hidden_size`,
      опц. `d2t` (draft->target vocab), `norm_before_fc`, `norm_before_residual`.
- [ ] Два графа: `LLM_GRAPH_TYPE_ENCODER` (fc-проекция 3 фич -> h_nextn)
      и `LLM_GRAPH_TYPE_DECODER` (1 слой, concat embd+g_embeddings, d2t).
- [ ] Доступ к target: `cparams.ctx_other` (tok_embd, lm_head при их
      отсутствии в draft).
- [ ] Драйвер: `common/speculative.cpp` (чек-лист doc 10 §13).
- [ ] Конвертер: `--target-model-dir` (унаследовать tokenizer + слой-индексы).

---

## 2. Чек-лист "добавить новый op"

```mermaid
flowchart TB
    A["ggml.h: GGML_OP_X<br/>(enum + прототип)"] --> B["ggml.c: GGML_OP_NAME/SYMBOL<br/>ggml_op_X (конструктор)<br/>ggml_compute_forward_X (реф)"]
    B --> C["CPU: ggml-cpu.c<br/>case в ggml_compute_forward"]
    B --> D["CUDA: ggml-cuda.cu<br/>case в ggml_cuda_compute_forward<br/>+ новый .cu-файл"]
    B --> E["ggml-opt.cpp<br/>(если op участвует в fine-tuning)"]
    C --> F["tests/test-backend-ops.cpp<br/>ggml/src/ggml-et (eval-тесты)"]
    D --> F
```

### 2.1 Где живёт op (v1.1.0)
- Энаум: `ggml/include/ggml.h` — `GGML_OP_*` (строка ~330-438),
  `GGML_OP_COUNT` = **101** (static_assert'ы в `ggml/src/ggml.c`:1123,1240).
- Имена: `GGML_OP_NAME[]` (ggml.c:1008), `GGML_OP_SYMBOL[]` (ggml.c:1125).
- Конструктор: `ggml_op_x(...)` + `ggml_new_tensor_x` (ggml.c).
- Референс-вычисление: `ggml_compute_forward_x` (ggml.c).
- CPU-dispatch: `ggml_compute_forward()` switch — `ggml/src/ggml-cpu/ggml-cpu.c`:1786.
- CUDA-dispatch: `ggml_cuda_compute_forward` switch — `ggml/src/ggml-cuda/ggml-cuda.cu`:2812;
  ядра в отдельных `.cu` (паттерн: `rope.cu`, `snake.cu`, ...).

### 2.2 Шаги
- [ ] `ggml.h`: вставить `GGML_OP_X` **до** `GGML_OP_COUNT`; прототип
      `ggml_tensor * ggml_x(const struct ggml_tensor * a, ...)`.
- [ ] `ggml.c`: `GGML_OP_NAME/SYMBOL` (+1), конструктор с валидацией
      (assert'ы на shape/тип, `ggml_op_init` при выделении памяти),
      референс `ggml_compute_forward_x` (F32, читаемо — это эталон).
- [ ] `ggml-impl.h`: хелперы, если нужны (типы-константы, инлайны).
- [ ] CPU: case в `ggml-cpu.c:1786` -> SIMD-ядро (vec.cpp/simd-маппинги);
      для matmul-подобных — `ggml_vec_dot_*` в `ggml-cpu/quants.c`.
- [ ] CUDA: case в switch ggml-cuda.cu + новый `<op>.cu`/`.cuh`
      (см. `snake.cu`, `softcap.cu` как простые образцы).
- [ ] `ggml-opt.cpp` — только если оп используется в обучении/градиентах.
- [ ] Остальные бэкенды (metal/vulkan/...) — отдельный PR (допустимо по HOWTO).

### 2.3 Проверки
- [ ] `tests/test-backend-ops.cpp` (сравнение бэкендов с реф-вычислением).
- [ ] `ggml/src/ggml-et` — eval-тесты (ggml-et.cpp, ggml-et-cpu-compare.cpp).
- [ ] Фьюжн: если op участвует в fusion-цепочках CUDA — проверить
      `GGML_CUDA_DISABLE_FUSION=0/1` (tests/fusion).

---

## 3. Чек-лист "добавить новый квантовый тип"

Пример-эталон: `Q4_0` (простейший K-квант).

```mermaid
flowchart TB
    subgraph core["Ядро (формат блока)"]
        A["ggml-common.h: struct block_qX"] --> B["ggml.h: GGML_TYPE_X<br/>(enum, до COUNT=44)"]
        B --> C["ggml-quants.c:<br/>quantize_row_X_ref<br/>dequantize_row_X<br/>quantize_X (batch+weights)"]
    end
    subgraph cpu["CPU"]
        D["ggml-cpu/quants.c:<br/>ggml_vec_dot_X_q8_0<br/>quantize_row_X"] --> E["repack.cpp (interleave)<br/>+ SIMD (vec.cpp)"]
    end
    subgraph gpu["CUDA"]
        F["mmvq.cu: mul_mat_vec_q_impl<X,J><br/>mmq.cu: mul_mat_q_impl<X,J><br/>quantize.cu"] --> G["arch-таблицы (J, tile)<br/>для sm_70/75/80/..."]
    end
    subgraph tools["Инструменты"]
        H["tools/quantize/* (тип)<br/>gguf-py/constants.py (QX = N)<br/>convert_hf_to_gguf.py"] --> I["imatrix (quant_weights)"]
    end
    C --> D
    C --> F
    C --> H
```

### 3.1 Анатомия (файлы:строки, пример q4_0)
- Блок: `ggml/src/ggml-common.h`:198 `} block_q4_0;` (данные + scale/delta).
- Тип: `ggml/include/ggml.h` — `GGML_TYPE_Q4_0 = 2` (enum ~строки 300-345,
  `GGML_TYPE_COUNT = 44`).
- Реф: `ggml/src/ggml-quants.c` — `quantize_row_q4_0_ref` (:3314-impl),
  `dequantize_row_q4_0` (:462), `quantize_q4_0` (:2138, батч + quant_weights).
- CPU-ядра: `ggml/src/ggml-cpu/quants.c` — `ggml_vec_dot_q4_0_q8_0_generic`
  (:230), `quantize_row_q4_0` (:34).
- CPU-repack: `ggml/src/ggml-cpu/repack.cpp` (interleave 4x блока для SIMD).
- CUDA: `mmvq.cu`/`mmq.cu` — `mul_mat_vec_q_impl<type, J>` /
  `mul_mat_q_impl<type, J, fallback>`; арх-таблицы `get_device_table_id()`.
- Инструменты: `tools/quantize/quantize.cpp` (+ main.cpp — выбор типа),
  `gguf-py/gguf/constants.py` (:7479 `Q4_0 = 2`, MOSTLY_*-пресеты :7529).
- imatrix: `quant_weights` — веса-важности строк для k-квантов.

### 3.2 Шаги
- [ ] `ggml-common.h`: `struct block_qX` (K-элементов на блок: масштаб +
      данные; K%64=0 для большинства ядер).
- [ ] `ggml.h`: `GGML_TYPE_X` до `GGML_TYPE_COUNT` (+1).
- [ ] `ggml-quants.c`/`.h`: реф quantize/dequantize + батч-версия с
      `quant_weights`; `ggml_type_size`, `ggml_is_quantized`, таблицы.
- [ ] CPU: `ggml-cpu/quants.c` — `ggml_vec_dot_X_q8_0` (dequant на лету,
      без промежуточного F32!) + repack + SIMD-варианты.
- [ ] CUDA: ядра mmvq (GEMV, decode) и mmq (GEMM, prefill) + `quantize.cu`;
      **проверить arch-таблицы для sm_70** (Volta: TURING-таблица, см. doc 05).
- [ ] `tools/quantize`: тип в меню + README; `gguf-py`: константа + пресеты.
- [ ] Конвертер: поддержка в `convert_hf_to_gguf.py` (outtype).

### 3.3 Проверки
- [ ] Round-trip: `quantize` + `llama-bench`/`llama-cli` (качество: perplexity).
- [ ] `tests/test-backend-ops.cpp` — parity CPU vs CUDA vs реф.
- [ ] imatrix: `quantize` с `--imatrix` (важно для K/IQ-типов).

---

## 4. Чек-лист "добавить новый бэкенд"

Самый тяжёлый из четырёх — это полноценный вычислительный слой.
Интерфейсы: `ggml/src/ggml-backend-impl.h` (публичные typedef —
`ggml/include/ggml-backend.h`).

```mermaid
flowchart TB
    A["ggml_backend_reg_i<br/>get_name, get_device_count,<br/>get_device, get_proc_address"] --> B["ggml_backend_device_i<br/>get_name/desc/memory/type/props,<br/>init_backend, get_buffer_type,<br/>get_host_buffer_type, supports_op,<br/>supports_buft, offload_op, events"]
    B --> C["ggml_backend_buffer_type_i<br/>get_name, alloc_buffer(_n),<br/>alignment, max_size, alloc_size(_n), is_host"]
    C --> D["ggml_backend_buffer_i<br/>free, get_base, init_tensor, set/get/cpy_tensor(_n),<br/>memset, clear, reset"]
    B --> E["ggml_backend_i (stream)<br/>get_name, free, set/get_tensor_async,<br/>graph_compute, events, offload"]
    E --> F["ggml_backend_register()<br/>(ggml-backend-reg.cpp:298)"]
```

### 4.1 Шаги
- [ ] Новая директория `ggml/src/ggml-<name>/` (CMakeLists + исходники).
- [ ] Реализовать 5 интерфейсов (см. диаграмму; обязательные поля — те,
      что без `(optional)`).
- [ ] `supports_op` — **ключевой**: планировщик (doc 03) решает, что и куда
      класть, по этим ответам; `offload_op` — "тяжёлые" op'ы, которые
      стоит тянуть на себя даже с чужими весами.
- [ ] Регистрация: `ggml_backend_<name>_reg()` + `ggml_backend_register`
      (паттерн: хвост `ggml-cuda.cu`:7094 — `ggml_backend_cuda_reg_interface`).
- [ ] CMake: опция `GGML_USE_<NAME>`, статика/SHARED (см. `ggml-cuda`,
      `ggml-rpc` — простейший референс: remote-бэкенд без собственных ядер).
- [ ] Тесты: `tests/test-backend-ops.cpp`, `test-backend-sched.cpp`.

### 4.2 На что смотреть (упущения = сломанные offload-сценарии)
- [ ] `is_host` буфер-типа (планировщик считает H2D/D2H по нему).
- [ ] `alloc_buffer_n`/`get_alloc_size_n` — батч-аллокация (иначе медленнее).
- [ ] Events (async sync) — без них concurrent-streams не работают.
- [ ] Multi-GPU: `get_props` (nsm, memory) — для split-политики (doc 03/06).

---

## 5. Задача: EAGLE-4 в llama.cpp

### 5.1 Что такое EAGLE-4 (факты, проверено 2026-12-03)

Семейство EAGLE (линии одной исследовательской группы):
- **EAGLE** (ICML 2024) — draft по hidden state + токен, tree-attention.
- **EAGLE-2** (EMNLP 2024) — dynamic draft trees.
- **EAGLE-3** (NeurIPS 2025) — 1 слой draft + фичи 3 слоёв target (в
  llama.cpp v1.1.0 как `draft-eagle3`).
- **EAGLE-4** (2026, preprint; EAGLE AI Team / org `EAGLE-Corp`) —
  **"One Flexible Drafter for All Batch Sizes and Hardware"**: один drafter,
  адаптирующий глубину/форму speculation под batch, железо и workload;
  `eagle-harness` — пакет, встраивающий EAGLE-4 в SGLang / vLLM / TokenSpeed
  (решает, как далеко спекулировать, по измеренным затратам на вашей системе).

Первый draft-модельный чекпоинт: **Qwen3.8-27B-EAGLE4** (для target
Qwen3.8-27B). Результаты (SPEED-Bench, 4x B300, TP4, concurrency=1):
T=0: **3.59x** (vs DFlash2 2.80x, DSpark 2.57x, MTP 2.22x);
T=1: **2.59x** (vs 2.39 / 2.21 / 1.57).

### 5.2 Архитектура draft-модели (config.json, LlamaForCausalLMEagle4)

| Параметр | Значение | Комментарий |
|---|---|---|
| `num_hidden_layers` | **1** | как в EAGLE-3 |
| `hidden_size` / `head_dim` | 5120 / 128 | 40 голов, MHA (40 kv) |
| `eagle_aux_hidden_state_layer_ids` | **[3, 31, 59]** | 3 фичи target = EAGLE-3 |
| `fc_norm` | **true** | RMSNorm на слитых фичах до fc |
| `norm_output` | **true** | RMSNorm перед lm_head |
| `layer_types` | `["sliding_attention"]` | **SWA в draft!** |
| `sliding_window` | **4096** | окно draft-KV |
| `efficient_lm_head_config` | `low_rank`, rank=128, num_candidates=128 | **low-rank lm_head** |
| `draft_vocab_size` = `vocab_size` | 248320 | d2t = identity (но механизм есть) |
| `rope_theta` | 1e7 | стиль Qwen3 |

Суть отличий от EAGLE-3: (a) SWA-кэш в самой draft-модели (короткое окно
4096 — экономия KV для длинных контекстов), (b) low-rank lm_head вместо
полного `[n_embd, vocab]` (rank-128 факторизация: ~2.5 GB -> ~65 MB
весов и кратно быстрее logits-проекция; для draft достаточно top-k
кандидатов, точность acceptance не страдает — по данным issue:
"+20% скорости, тот же acceptance").

### 5.3 Gap-анализ: что уже есть в llama.cpp v1.1.0

| Элемент EAGLE-4 | В v1.1.0? | Где / что делать |
|---|---|---|
| 1 слой draft + 3 фичи + fc | **да** | `src/models/eagle3.cpp` (325 строк) — реюз целиком |
| `fc_norm` | **да** | `LLM_KV_NORM_BEFORE_FC` (eagle3.cpp: "eagle3.1", nvidia/gpt-oss) — конвертер ставит ключ |
| `norm_output` | **да** | `output_norm` — в eagle3.cpp обязателен и применяется |
| d2t / свой tok_embd / свой lm_head | **да** | eagle3.cpp: d2t, ctx_other fallback |
| NextN API, h_nextn, ENCODE/DECODER графы | **да** | include/llama.h:1182-1235 (doc 10 §5) |
| Драйвер draft (deferred boundary, accept) | **да** | speculative.cpp:516-983 (impl eagle3, doc 10 §7.2) |
| SWA-кэш (iswa) как класс | **да** (для target) | `llama-kv-cache-iswa.*` (gemma2/mistral3) — но draft-контекст пока без SWA |
| **SWA в draft-контексте** | **нет** | model-декларация n_swa + память draft-ctx (фаза 3) |
| **low-rank efficient lm_head** | **нет** | 2 тензора + 2 MUL_MAT в графе (фаза 2) |
| Конвертер `LlamaForCausalLMEagle4` | **нет** | расширение eagle3-класса (фаза 0) |
| Adaptive draft tree (harness) | **нет** | prefix-цепочка + `spec_retune` (фаза 4); tree — фаза 5 |

В upstream: llama.cpp **master (проверено 2026-12-03)** — `eagle4.cpp`
отсутствует (193 модели в src/models/). Есть открытое issue
**ggml-org/llama.cpp#30925** (2026-10-21): предложение — оставить GGUF-arch
`eagle3`, новые опции через ключи/тензоры; автор обещает PR.
Community-GGUF уже существует (quimmedes/Qwen3.8-27B-EAGLE4-GGUF, Q2_0..Q8_0,
+ strip_token_embd.py) — т.е. форматовый задел в сообществе есть.

### 5.4 Фазовый план (рекомендуемый порядок)

```mermaid
flowchart TB
    P0["Фаза 0: конвертер (python)<br/>класс LlamaForCausalLMEagle4<br/>ключи: sliding_window, norm_before_fc,<br/>efficient_lm_head(rank, num_candidates)<br/>арх: eagle3 (как в issue) или новый eagle4"]
    P1["Фаза 1: модель src/models/eagle4.cpp<br/>= eagle3.cpp + SWA-декларация (n_swa)<br/>+ low-rank output (A:[n_embd,rank], B:[rank,vocab])"]
    P2["Фаза 2: speculative.cpp<br/>impl_eagle4 (клон impl_eagle3:<br/>encode, deferred boundary, nextn)<br/>types_from_gguf: авто-детект по ключам"]
    P3["Фаза 3: SWA в draft-контексте<br/>память draft-ctx = llama_kv_cache_iswa<br/>проверка checkpoints/rollback с SWA"]
    P4["Фаза 4: адаптивная ширина<br/>spec_retune + n_max по batch-нагрузке<br/>замеры под сервер (slots)"]
    P5["Фаза 5: tree draft (большая задача)<br/>tree-attention в draft (ветвление KV)<br/>verify дерева одним forward target<br/>динамическое дерево по acceptance"]
    P0 --> P1 --> P2 --> P3 --> P4 --> P5
```

- **Фаза 0** — python-only, самый быстрый результат (GGUF грузится,
  веса на месте). Проверить: `llama-gguf` dump ключей.
- **Фаза 1** — копия `eagle3.cpp` с двумя правками:
  (a) `n_swa = 4096` из KV + `swa_type` (см. как делают gemma2/mistral3:
  model сообщает KV-тип, doc 07/08); (b) output: если есть
  `efficient_lm_head.*` тензоры — `logits = (h @ A) @ B` (два MUL_MAT,
  rank=128), иначе — полный lm_head (fallback = eagle3-поведение).
  Для V100 это критично: полный lm_head bf16 = 5120 x 248320 x 2 B ~ 2.5 GB
  в GPU-памяти draft-модели; low-rank ~ 65 MB.
- **Фаза 2** — по чек-листу doc 10 §13 (impl, type_from_name_map,
  `common_speculative_n_max`, `init` + `static_assert(COUNT)`, are_compatible).
  Реюза из eagle3: ~90% кодрайвера (encode-граф, deferred boundary,
  accept). Тип `draft-eagle4` (или авто-детект, если арх остался eagle3).
- **Фаза 3** — самое интересное архитектурно: draft-контекс
  (`common_speculative_init_result`, speculative.cpp:3233) сейчас берёт
  память по модели target-подхода; нужно, чтобы модель-draft сама
  декларировала iswa (паттерн `llama_kv_cache_iswa` + `n_swa`), и
  проверить: seq_rm/shift в draft-KV, checkpoints (state_seq) при SWA,
  `-ctxcp`/KV-shift server-механики (doc 07/11).
- **Фаза 4** — `spec_retune` (speculative.cpp:35) уже делает
  probabilistic draft-сэмплинг; добавить адаптацию n_max/ширины по
  измеренному acceptance и batch (аналог eagle-harness логики).
- **Фаза 5** — tree-декодинг: это новый класс задач (не "добавить модель"):
  ветвящееся draft-KV (merge после verify), tree-attention в target-verify
  (один forward по всем веткам), выбор дерева. Оценить как отдельный
  проект; сначала issue в upstream.

### 5.5 Риски и замечания
- **Лицензия**: модель EAGLE-4 — source-available (eagle-4 license,
  `license:other` в HF; LICENSE/NOTICE в repo). Код llama.cpp — MIT.
  В PR: только код + конвертер; веса — за пользователем. Проверить условия
  на использование в продуктах (issue #30925 спрашивал об этом).
- **Qwen3.8-27B** — крупный target; для V100 16GB draft (1 слой, 5120)
  влезет на GPU вместе с квантованным target (см. раздел 6, п.6).
- **Верификация**: пока llama.cpp верифицирует **префикс** (цепочку).
  EAGLE-4-модель в фазе 1-4 работает как "EAGLE-3 + SWA + дешёвый head" —
  это уже быстрее vanilla и не хуже DFlash-цепочки; tree — доп. эффект.
- **Синхронизация с upstream**: следить за PR к issue #30925, чтобы не
  дублировать; наш задел (docs 10/12) позволяет быстро разобрать чужой PR
  или предложить свой (issue просит именно PR).

### 5.6 Мини-план "первая неделя" (конкретика)
1. Скачать Qwen3.8-27B-EAGLE4 (HF), разобрать safetensors-имена (python:
   `safetensors` dump) — сверить с eagle3-тензорами, найти имена
   efficient_lm_head.
2. Разобрать community-GGUF (quimmedes): `llama-gguf` — какие arch/ключи
   поставил (ориентир для фазы 0).
3. Написать конвертер (фаза 0) на локальном чекпоинте; загрузить GGUF
   (`llama-quantize`/`llama-cli` без draft — проверка loader).
4. `src/models/eagle4.cpp` (фаза 1) с fallback-поверх eagle3.
5. issue в upstream с планом (правило AGENTS.md: обсуждение до фичи).

### 5.7 Источники (проверено 2026-12-03)
- `github.com/eagle-hq/EAGLE-4` (README, EAGLE4_Paper.pdf, LICENSE).
- HF `EAGLE-Corp/Qwen3.8-27B-EAGLE4` — `config.json`, README
  (результаты, цитирование EAGLE/EAGLE-2/EAGLE-3).
- HF `quimmedes/Qwen3.8-27B-EAGLE4-GGUF` (community-конвертация).
- GitHub issue `ggml-org/llama.cpp#30925` (feature request, 2026-10-21, open).
- Локально: `src/models/eagle3.cpp`, `common/speculative.{h,cpp}`,
  `docs/speculative.md`, `docs/development/HOWTO-add-model.md`.

---

## 6. Точки роста для V100 (sm_70, 16 GB)

### 6.1 Факты по железу
- Volta: 80 SM, ~900 GB/s HBM2 (V100 SXM2 16GB), 30 MB L2,
  NVLink (SXM2: 300 GB/s).
- Tensor cores 1-го поколения: f16 mma (16x16x16 / 16x8x16).
- **Нет**: bf16, fp8, cp.async, TMA, PDL. `GGML_CUDA_CC_VOLTA=700`
  (common.cuh:45), `volta_mma_available` (common.cuh:381).

### 6.2 Что "не дотягивает" на Volta (из doc 05 + кода)

| Путь | Ситуация на sm_70 | Где копать |
|---|---|---|
| MMVQ (decode GEMV) | TURING-таблица параметров (cc 700-799); J-тайлы общие с Turing | `mmvq.cu` `get_device_table_id()` — своя VOLTA-таблица (J, batch) |
| MMQ (prefill GEMM) | `should_use_mmq = batch < 64 || MoE`; дальше dequant+cuBLAS F16 | `mmq.cu`, `ggml-cuda.cu`:2535 — порог под V100 (900 GB/s, TC 128 TFLOPS f16) |
| Flash Attention | VEC (q*b<=2), TILE (<=16), MMA_F16 (остальное); head 40/72 — только VEC/TILE | `fattn.cu`:752 — пороги volta-ветки под реальные batch-размеры |
| F16-аккумуляция | Volta-TC умеют f16 acc, но точность хуже (fp32-acc есть) | `fattn-mma-f16.cuh`, `mmf.cu` — переключатель точности/скорости |
| bf16-модели | нативного bf16 нет: конверт f16/f32 | путь dequant — мерить на bf16-квантах |
| F8 KV | F8_E4M3 не нативный (sm_89+): dequant на лету | KV-квант Q8_0 на V100 — предпочтительнее F8 |
| cp.async | нет (sm_80+): smem-загрузка синхронная | MMQ/FA-пайплайны — ручной double-buffer |
| CUDA Graphs | поддерживаются (GGML_CUDA_GRAPHS) | включить и замерить decode-overhead |

### 6.3 Задачи (конкретные, измеримые)

1. **VOLTA-таблица MMVQ**. Сейчас `get_device_table_id()` отдаёт TURING-
   таблицу для 700<=cc<800. Задача: выделить VOLTA-таблицу, подогнать
   J/число строк под 80 SM и 900 GB/s.
   Метрика: `llama-bench -m <model> -p 0 -n 200` (t/s decode) до/после.
2. **Пороги FA**. Прогнать sweep `llama-bench -p {1,8,16,32,64,256,1024,2048}
   -n 1` с `GGML_CUDA_DEBUG=1` (виден выбранный ядро) — построить карту
   "batch -> ядро -> t/s" и скорректировать пороги volta-ветки (fattn.cu:752).
3. **MMQ vs cuBLAS для prefill**. Сравнить `GGML_CUDA_FORCE_MMQ` vs
   dequant+cuBLAS F16 на batch 64-4096 (prefill-сценарии server, doc 11).
4. **KV-кванты decode**. Замерить decode `--cache-type-k q8_0 --cache-type-v
   q8_0` vs f16/f32 на длинном контексте (2k-16k) — доля bandwidth-экономии.
5. **CUDA Graphs**. `GGML_CUDA_GRAPHS=ON` + `llama-bench` decode: overhead
   запуска ядер на V100 (много мелких запусков в decode-слое).
6. **Spec-decode на V100 (приоритет для нашей задачи)**. V100-decode
   bandwidth-bound; draft-модель 1 слоя (eagle3/4, h=5120) занимает
   ~1-2.5 GB GPU-памяти -> target 8-14B Q4/Q8 + draft влезает в 16 GB.
   Замерить: `llama-server --spec-type draft-eagle3` (после фаз 1-3 doc 12 §5)
   vs vanilla; метрики: `spec accept rate`, tokens/s, VRAM (doc 10 §12).
7. **2x V100 (если есть)**: TP через `allreduce.cu` (NCCL, NVLink 300 GB/s)
   vs split по слоям (`--tensor-split`); замерить prefill/decode.
8. **Гибрид CPU+GPU**: MoE/cache на CPU (`-cmoe`, `-ncffn`, doc 07) для
   моделей, не влезших в 16 GB целиком.

### 6.4 Инструменты замера
- `llama-bench` (pg/decode, `-re` реперы), `--perf` (server/cli).
- `nsys profile ./build/bin/llama-bench ...` (wall-clock, ядра),
  `ncu` (по ядру: DRAM throughput, TC utilization).
- Флаги: `GGML_CUDA_DEBUG=1`, `GGML_CUDA_FORCE_MMQ/FORCE_CUBLAS`,
  `GGML_BACKEND_DEBUG=1` (планировщик), `CUDA_LAUNCH_BLOCKING=1` (отладка).
- `--fit`/`--fit-ctx` (common/fit.cpp, doc 11) — быстрая проверка
  "влезет ли в 16 GB" без загрузки.

---

## 7. Как влиться в upstream (практика)

### 7.1 Правила проекта (AGENTS.md — см. index)
- Код "90% просто" > "100% сложно"; комментарии 1-2 строки, без повтора
  кода, без unicode.
- Не вводить новые подсистемы — переиспользовать инфраструктуру.
- Перед большой фичей — issue для обсуждения.
- AI-код допустим, если человек защищает каждую строку в ревью.

### 7.2 Местные проверки перед PR
- [ ] Сборка: CPU-only и CUDA (`CMAKE_CUDA_ARCHITECTURES=70`).
- [ ] `ctest` (tests/): `test-llama-archs` (для новых arch!),
      `test-backend-ops`, `test-chat-*`, `test-arg-parser`.
- [ ] Для квантов: round-trip quantize + perplexity-проверка.
- [ ] Для модели: cli/completion/imatrix/quantize/server (HOWTO §проверки).

### 7.3 Кандидаты первого PR (от простого к сложному)
1. Документация/комментарии в знакомых местах (docs 01-12 — готовые
   знания; upstream ценит doc-правки).
2. Расширение конвертера под существующую модель (паттерн conversion/).
3. Новый op на CUDA для уже существующего op-запроса (раздел 2).
4. SWA в draft-контексте / low-rank head (раздел 5, фазы 1-3) —
   **главная задача**, синхронизировать с issue #30925.

### 7.4 Карта "что за чем" (итог серии)

```mermaid
flowchart LR
    subgraph base["База (docs 01-05)"]
        G["ggml core"] --> B["backend layer"]
        B --> C["CPU"]
        B --> D["CUDA (V100)"]
    end
    subgraph engine["Движок (docs 06-08)"]
        CTX["llama_context/decode"] --> KV["KV/memory"]
        CTX --> MOD["models (190 arch)"]
    end
    subgraph func["Функции (docs 09-11)"]
        SAMP["sampler/chat/grammar"] 
        SPEC["speculative (eagle3...)"]
        SRV["server/tools/common"]
    end
    MOD --> SPEC
    KV --> SPEC
    SPEC --> SRV
    SAMP --> SRV
    D --> SPEC
    base --- engine
    engine --- func
    FUNC["doc 12: задачи<br/>модель/op/квант/бэкенд<br/>EAGLE-4, V100"]
    func --> FUNC
```

---

## 8. Ссылки
- `docs/development/HOWTO-add-model.md` — официальный HOWTO (модели).
- `docs/speculative.md` — официальная док spec (флаги, статистика).
- doc 08 §4-6 (модели), doc 10 §7/§13/§14 (eagle3, drafter-чек-лист),
  doc 05 §3-8 (CUDA/V100), doc 03 (планировщик/бэкенды), doc 07 (KV/SWA),
  doc 11 (server, fit).
- `ggml/src/ggml-backend-impl.h` — интерфейсы бэкендов.
- Upstream: github.com/ggml-org/llama.cpp (issues #30925),
  github.com/eagle-hq/EAGLE-4, huggingface.co/EAGLE-Corp.
