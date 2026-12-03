# 06. Инференс-движок (src/): контекст, модель, граф, decode

Файлы: `src/llama-context.*` (5.2k), `src/llama-model.*` (4.6k),
`src/llama-graph.*` (5.2k), `src/llama.cpp` (C-API), `src/llama-impl.h`.

Связка: `llama_model` (веса) + `llama_memory` (KV) + `ggml_backend_sched`
(вычисление) -> `llama_context`.

## 1. Классы и их роли

```mermaid
classDiagram
    class llama_model {
        arch, hparams, vocab
        tok_embd, output, output_norm
        layers[n_layer] (llama_layer)
        + build_graph(params)
        # load_arch_hparams(ml)
        # load_arch_tensors(ml)
        # build_arch_graph(params)*
    }
    class llama_context {
        - model, cparams
        - memory (llama_memory_t)
        - moe_cache
        - sched (ggml_backend_sched)
        - logits/embd buffers
        + encode(batch)
        + decode(batch)
        # process_ubatch(ubatch, gtype, mctx)
        # graph_reserve / graph_compute
        # sched_reserve
    }
    class llama_memory_i {
        <<interface>>
        + init_batch(balloc, n_ubatch)*
        + init_full()*
        + clear / seq_rm / seq_cp / seq_add
        + state_write / state_read
    }
    class llm_graph_context {
        - model, hparams, cparams, ubatch
        - ctx0 (ggml_context), gf (cgraph)
        + build_inp_embd/pos
        + build_norm / build_qkv
        + build_attn / build_ffn / build_moe_ffn
        + build_lora_mm / build_lora_mm_id
    }
    llama_context --> llama_model : "uses"
    llama_context --> llama_memory_i : "owns"
    llama_context --> ggml_backend_sched : "owns"
    llama_model --> llm_graph_context : build_arch_graph creates
```

### llama_model (src/llama-model.h)
- `hparams` (`llama_hparams`) - все параметры архитектуры (n_layer, n_embd,
  n_head, n_head_kv, n_ff, n_expert, rope, ...). Заполняется `load_arch_hparams`.
- `vocab` (`llama_vocab`) - словарь, токенизация.
- `tok_embd`, `output`, `output_norm` - глобальные тензоры.
- `layers[i]` (`llama_layer`) - тензоры одного слоя (attn_norm, wq/wqkv, wo,
  ffn_up/down/gate, ffn_norm, expert-матрицы и т.д.). Структура `llama_layer`
  - "супер-struct" со всеми возможными полями (в models.h / llama-graph.h).
- `build_graph(params)` -> `build_arch_graph` (виртуальная, в src/models/<arch>.cpp).

### llama_context (src/llama-context.h)
- Владеет `sched` (планировщик), `memory` (KV), `moe_cache`, буферами
  `logits`/`embd` (хост), `buf_output` (device).
- `sched_params {max_nodes, parallel, op_offload}` - параметры планировщика;
  `sched_new` создаёт новый, если старый не подходит (can_reuse).
- `gf_res_prev[2]` - кэш построенных графов (с logits и без) для переиспользования.
- `sampling` - сэмплеры на seq_id (backend sampling).
- `layer_inp_dev`, `h_nextn_dev` - device-буферы для MTP/NextN и draft-моделей.

## 2. Цикл decode (src/llama-context.cpp:2147)

```mermaid
flowchart TB
    A["decode(batch_inp)"] --> B["balloc->init(batch, vocab):<br/>нормализация токенов, pos, seq_ids, outputs"]
    B --> C{"n_tokens <= n_batch?"}
    C -- нет --> ERR[-1]
    C -- да --> D["sched_reserve(): создать/проверить планировщик"]
    D --> E["memory_update(): pending shifts/copies"]
    E --> F["loop: mctx = memory->init_batch(balloc, n_ubatch, embd_all)"]
    F --> G{"status?"}
    G -- SUCCESS --> H["output_reserve(n_outputs)"]
    G -- FAILED_PREPARE --> I{"можно оптимизировать<br/>cache (memory_update(true))?"}
    I -- да, retry --> F
    I -- нет --> RET1[return 1]
    H --> J["do: ubatch = mctx->get_ubatch()"]
    J --> K["process_ubatch(ubatch, gtype, mctx)"]
    K --> L["graph_compute -> logits/embd (async get)"]
    L --> M{"mctx->next() - есть ещё ubatch?"}
    M -- да --> J
    M -- нет --> N["synchronize; return 0"]
```

**Ключевое:** один `llama_decode` (логический batch, до `n_batch` токенов)
разбивается `memory->init_batch` на **ubatch'и** (до `n_ubatch` токенов),
каждый считается отдельным прогоном графа. KV-кэш сам решает, как вставить
токены (cells/streams), поэтому ubatch может быть "нестандартным".

## 3. process_ubatch: граф и переиспользование (llama-context.cpp:1827)

```
res = get_gf_res_prev()   // кэш графа
gparams = graph_params(res, ubatch, mctx, gtype)
if (gf_res_prev_active == res && res->can_reuse(gparams)):
    # переиспользуем граф (топология та же) - только обновляем входы
    n_reused++
else:
    sched_reset(); set_eval_callback
    gf = model.build_graph(gparams)      # -> ggml_cgraph (новый ggml_context)
    sched_alloc_graph(gf)                # аллокация compute-тензоров
res->set_inputs(&ubatch)                 # заполнить input-тензоры (pos, tok, ...)
graph_compute(gf, batched)               # sched_graph_compute_async
```

`llm_graph_result` - обёртка над cgraph + input-тензорами + res (t_logits, t_embd,
t_h_nextn, ...). `can_reuse(gparams)` (llm_graph_params::allow_reuse) - сравнение
топологии: ubatch (n_tokens, n_seqs, equal_seqs, mixed), n_outputs, samplers.
**Для decode (1 токен) граф переиспользуется каждый шаг** - экономия на build.

`graph_compute` (llama-context.cpp:3105): `ggml_backend_sched_graph_compute_async`.

## 4. Построение графа (llama-graph.* + src/models/<arch>.cpp)

`llm_graph_context` (llama-graph.h:1101) - базовый класс "сборщика" графа:
- Поля: `model`, `hparams`, `cparams`, `ubatch`, `n_embd`, `n_layer`, `n_head`,
  `n_head_kv`, `n_embd_head_k/v`, `n_expert`, `rope_type`, `ctx0` (ggml_context), `gf`.
- **Входные тензоры** (build_inp_*):
  - `build_inp_embd(tok_embd)` - `ggml_get_rows` по `ubatch.token` (или embd).
  - `build_inp_pos()` - позиции из `ubatch.pos`.
  - `build_inp_out_ids()` - индексы "output" токенов (для логов).
  - `build_inp_moe_ids` - выбор экспертов (MoE).
- **Блок-сборщики** (используются всеми моделями):
  - `build_norm(cur, w, b, type, il)` - RMS_NORM/NORM/L2_NORM (+ LoRA).
  - `build_qkv(layer, cur, ...)` - Q,K,V проецирование (fused wqkv или separate),
    reshape под [n_embd_head, n_head, n_batch], возвращает `llm_graph_qkv`.
  - `build_attn(...)` - **главный**: rope + запись K/V в кэш (`mctx`/kv cache) +
    `ggml_flash_attn_ext` + out proj. Много перегрузок (MHA/GQA/MLA/SWA/DSA...).
  - `build_ffn(cur, up, gate, down, ...)` - FFN (SiLU/GELU/GLU) или `build_moe_ffn`
    (MoE: gate -> top_k -> MUL_MAT_ID).
  - `build_lora_mm(w, cur, w_s)` - MUL_MAT с учётом LoRA-адаптеров и scale.
  - `build_cvec(cur, il)` - control vectors.
- `cb(tensor, name, il)` - callback (отладка/профилирование, eval_callback).

Конкретная модель (src/models/<arch>.cpp) = `llama_model_<arch>::graph : llm_graph_context`:
конструктор собирает слои в цикле `for (il = 0..n_layer)` (см. gpt2.cpp, 150 строк).

## 5. build_graph -> cgraph

```
llama_model::build_graph(params)
  -> build_arch_graph(params)  [src/models/<arch>.cpp]
     -> new graph(params)
        - создаёт ggml_context (ctx0, ctx1, ...)
        - build_inp_* -> тензоры
        - for each layer: build_norm/qkv/attn/ffn -> ops
        - build_norm(output_norm) -> t_embd
        - build_lora_mm(output) -> t_logits
        - ggml_build_forward_expand(gf, t_logits)  # топ. порядок
  return gf (ggml_cgraph)
```

## 6. Типы графа (llm_graph_type)

- `LLM_GRAPH_TYPE_ENCODER` - энкодер (BERT, CLIP, non-causal).
- `LLM_GRAPH_TYPE_DECODER` - декодер (основной).
- `LLM_GRAPH_TYPE_DECODER_NAIVE` - без KV (для тестов/embeddings).
- `LLM_GRAPH_TYPE_ENCODER_DECODER` - seq2seq.
- MTP/NextN варианты (ctx_type).

## 7. Выходные данные

- `res->t_logits` - [n_vocab, n_outputs] F32 (на device).
- `res->t_embd` - [n_embd, n_outputs] (pooling=NONE) или pooled [n_embd, n_seqs].
- `res->t_h_nextn` - hidden state для NextN/draft (MTP).
- `llama_context` копирует logits/embd в хост-буферы `async` (ggml_backend_tensor_get_async).

## 8. Perf и отладка

- `llama_perf_context_data` - t_load, t_p_eval (prefill), t_eval (decode), n_p_eval,
  n_eval, n_reused (счётчик переиспользования графа).
- `LLAMA_DEBUG=1` - лог build_graph, decode, memory.
- `GGML_GRAPH_...` - dump графа в dot (ggml_graph_dump_dot).
- `LLAMA_GRAPH_REUSE_DISABLE=1` - отключить переиспользование графа (отладка).

## 9. Как это связано с бэкендами (напоминание)

`llama_model` при загрузке распределяет **веса** по буферам (n_gpu_layers,
tensor_split). `llama_context` создаёт **планировщик** с бэкендами (GPU+CPU).
На каждом decode планировщик режет граф (split'ы) и считает на GPU/CPU. KV-кэш
(если offload_kqv) тоже в VRAM, иначе в host. MoE-эксперты (moe_cache) - device-кэш.
