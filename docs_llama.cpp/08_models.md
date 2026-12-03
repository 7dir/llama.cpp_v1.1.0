# 08. Модели: реестр архитектур, конвенции src/models/, как добавляется модель

Файлы: `src/llama-arch.{h,cpp}` (реестр), `src/models/models.h` (3.6k, общий
контекст графа + llama_layer), `src/models/<arch>.cpp` (170+ файлов),
`src/llama-model-loader.*`, `docs/development/HOWTO-add-model.md`.

## 1. Реестр архитектур

- `src/llama-arch.h` - enum `llm_arch`: `LLM_ARCH_LLAMA`, `LLM_ARCH_MIXTRAL`,
  `LLM_ARCH_QWEN2`, `LLM_ARCH_GPT2`, ... (170+).
- `src/llama-arch.cpp` - `LLM_ARCH_NAMES` (имя -> enum), `LLM_KV_NAMES`
  (GGUF-ключи -> hparams), `LLM_TENSOR_NAMES` (GGUF-имена тензоров -> LLM_TENSOR),
  `LLM_TENSOR_INFOS`.
- `llama_model_create(arch, params)` - фабрика: `llama_model_mapping` создаёт
  `llama_model_<arch>` (src/llama-model.cpp).

**LLM_KV / LLM_TN** - макросы: `ml.get_key(LLM_KV_...)` читает GGUF-метаданные,
`tn(LLM_TENSOR_..., "weight", i)` - имя тензора (с подстановкой bid=номер слоя).

## 2. Структура файла модели (паттерн)

Каждый src/models/<arch>.cpp:
```cpp
#include "models.h"

struct llama_model_<arch>::... : llama_model_base {
    // 1. load_arch_hparams: читать hparams из GGUF
    void load_arch_hparams(llama_model_loader & ml) override {
        ml.get_key(LLM_KV_..., hparams.xxx);
    }
    // 2. load_arch_tensors: создать тензоры (create_tensor)
    void load_arch_tensors(llama_model_loader & ml) override {
        LLAMA_LOAD_LOCALS;  // n_layer, n_embd, n_head, n_ff, n_expert, ...
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
            layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i), {n_embd, n_embd+2*n_embd_gqa}, 0);
            // ... ffn_up, ffn_down, expert-матрицы (MoE) ...
        }
    }
    // 3. build_arch_graph: собрать ggml-граф
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        return std::make_unique<graph>(params);
    }
    // граф = наследник llm_graph_context
    struct graph : llm_graph_context {
        graph(const llm_graph_params & params) : llm_graph_context(params) {
            inpL = build_inp_embd(model.tok_embd);
            auto * inp_attn = build_attn_inp_kv();
            auto * inp_pos = build_inp_pos();
            for (int il = 0; il < n_layer; ++il) {
                cur = build_norm(inpL, model.layers[il].attn_norm, ..., LLM_NORM, il);
                auto [Q,K,V] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);
                cur = build_attn(inp_attn, model.layers[il].wo, ..., Q, K, V, ..., il);
                cur = ggml_add(ctx0, cur, inpL);  // residual
                cur = build_norm(...);           // ffn_norm
                cur = build_ffn(cur, ...up, ...down, LLM_FFN_GELU, LLM_FFN_SEQ, il);
                cur = ggml_add(ctx0, cur, ffn_inp); // residual
                inpL = cur;
            }
            cur = build_norm(inpL, model.output_norm, ...);
            res->t_embd = cur;
            cur = build_lora_mm(model.output, cur);
            res->t_logits = cur;
        }
    };
};
```

**Простейший пример: gpt2.cpp (150 строк).** Сложные: llama.cpp (232), qwen3.cpp,
deepseek.cpp, mixtral.cpp (MoE).

## 3. Общий слой (models.h + llama-graph.h)

`llm_graph_context` (база для graph) даёт:
- **build_inp_***: inp_embd, inp_pos, inp_out_ids, inp_moe_ids, ...
- **build_norm**: NORM/RMS_NORM/L2_NORM (+ LoRA, + bias).
- **build_qkv**: Q/K/V (fused wqkv или wq/wk/wv), reshape.
- **build_attn** (много перегрузок): rope + KV-cpy + flash_attn_ext + out proj.
  Поддерживает: MHA/GQA/MLA, SWA, DSA, kv_rows (sparse), cross-attention.
- **build_ffn / build_moe_ffn**: FFN (up/gate/down, SiLU/GELU/GLU) или MoE
  (gate -> top_k -> MUL_MAT_ID, expert caching).
- **build_lora_mm / build_lora_mm_id**: MUL_MAT с LoRA и scale.
- **build_cvec**: control vectors.

`llama_layer` (структура тензоров слоя) - "супер-struct": attn_norm, wq/wk/wv
или wqkv, wo, ffn_up/gate/down, ffn_norm, + MoE: ff_gate, ff_up_exps,
ff_gate_exps, ff_down_exps, ffn_norm_exps, + специфичное (MLA, DSA, ...).

## 4. Как добавить новую модель (пошагово, из HOWTO)

### Шаг 0: подготовка
- Найдите HF-модель (config.json, weights, tokenizer).
- Определите, какой arch-строка (GGUF) и имя файла src/models/<name>.cpp.
  **Имена GGUF-арх и tensor-имен менять нельзя после публикации** (ломает файлы).

### Шаг 1: Конвертация HF -> GGUF (python)
1. `conversion/` - новый класс `TextModel`/`MmprojModel`:
   ```python
   @ModelBase.register("MyModelForCausalLM")
   @ModelBase.example("user/model")
   class MyModel(TextModel):
       model_arch = gguf.MODEL_ARCH.MYMODEL
   ```
2. `gguf-py/gguf/constants.py` - добавить в `MODEL_ARCH`, `MODEL_ARCH_NAMES`,
   `MODEL_TENSORS` (список tensor-имён).
3. `gguf-py/gguf/tensor_mapping.py` - маппинг HF-имён -> GGUF-имён
   (`{bid}` = номер слоя).
4. При необходимости override: `set_gguf_parameters` (hparams), `set_vocab`,
   `modify_tensors` (трансформации весов при конвертации).
- Тензоры должны заканчиваться `.weight`/`.bias`.

### Шаг 2: Определение arch в llama.cpp
1. `src/llama-arch.h` - новый `llm_arch` enum.
2. `src/llama-arch.cpp` - `LLM_ARCH_NAMES`, (опционально) `LLM_KV_NAMES`,
   `LLM_TENSOR_NAMES`, `LLM_TENSOR_INFOS`.
3. `src/llama-model-loader.cpp` - нестандартное чтение метаданных.
4. `src/llama-model.cpp` - `llama_model_rope_type` (если есть RoPE).
5. **Grep по `LLM_ARCH_`** - все switch/iterate (llama-model-saver, mandatory
   hparams, ...). Пропуск = CI-сбой (test-llama-archs).

### Шаг 3: Граф (src/models/<name>.cpp)
1. `struct llama_model_<name> : llama_model_base`.
2. `load_arch_hparams` / `load_arch_tensors` / `build_arch_graph`.
3. В `llama_model_mapping` (src/llama-model.cpp) - case для вашего arch.

### Шаг 4: (опционально) мультимодальный энкодер (libmtmd, tools/mtmd)
- `mtmd-model.cpp` (hparams + tensors), `mtmd-subcontext.cpp` (graph inputs),
  `mtmd.cpp` (preprocessor), энкодер-граф (реюза siglip/pixtral/qwen).

### Проверки
- `cli`, `completion`, `imatrix`, `quantize`, `server` работают.
- Бэкенды: CPU, CUDA, METAL (не все ops на всех бэкендах).
- Отладка графа: `examples/eval-callback` (llama-eval-callback).

## 5. Советы (из HOWTO)

- **Трансформации весов делайте при конвертации**, а не в графе (norm(1+w),
  перестановки). Исключение: `w * const_scale` лучше оставить в графе (стабильность
  квантования) - scale как GGUF-метаданные.
- **RoPE**: используйте `ggml_rope_ext` (не синус/косинус матрицы) - экономит память
  и позволяет фьюжн. "nope" часть (не вращаемые dims): `n_dims < head` или
  `ggml_rope_set_offset` (не views+concat).
- Измерения ggml = обратный порядок pytorch (ne[0] = последний dim).
- **MoE**: `build_moe_ffn` + `build_inp_moe_ids` + expert-матрицы.
- **GQA/MLA/DSA**: соответствующие перегрузки build_attn.

## 6. Типичные "особые" модели и где смотреть

| Тип | Файл | Особенность |
|-----|------|-------------|
| Простой dense | gpt2.cpp, llama.cpp | базовый паттерн |
| GQA | llama.cpp, qwen2.cpp | n_head_kv < n_head |
| MoE | mixtral.cpp, deepseek.cpp | build_moe_ffn, top_k |
| MLA (multi-head latent) | deepseek.cpp | сжатое KV |
| SWA | gemma2.cpp, mistral3.cpp | llama_kv_cache_iswa |
| DSA (sparse) | deepseek*.cpp, glm-dsa.cpp | kv_rows, DSA-кэш |
| Recurrent (Mamba/RWKV) | mamba.cpp, rwkv7.cpp | llama_memory_recurrent |
| Hybrid | jamba.cpp, granite-hybrid.cpp | llama_memory_hybrid |
| TTS/codec | kokoro.cpp, moshi.cpp | codec, streaming |
| Diffusion | llada.cpp, dream.cpp | non-autoregressive |
| Embedding/BERT | bert.cpp, jina-bert-v3.cpp | encoder, pooling |
| EAGLE3 (draft) | eagle3.cpp | speculative draft |

## 7. Как модели связаны с KV-кэшем и memory

- Модель сообщает, какие слои имеют KV (layer_filter_cb, layer_reuse_cb,
  layer_share_cb в конструкторе llama_kv_cache).
- `n_swa`, `swa_type` - SWA-параметры.
- Recurrent-модели используют `llama_memory_recurrent` (не KV).
- Hybrid - оба.
