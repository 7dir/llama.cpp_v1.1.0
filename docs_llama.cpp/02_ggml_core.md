# 02. Ядро ggml: тензоры, ops, граф

Файлы: `ggml/include/ggml.h` (API, 2862 стр), `ggml/src/ggml.c` (реализация, 8257 стр),
`ggml/src/ggml-impl.h` (внутренние структуры), `ggml/src/ggml-common.h` (layout квантов).

ggml - независимая C-библиотека: "тенсорный фреймворк" в духе
TensorFlow-lite, но для инференса LLM. Никакой магии: тензор = данные + shape + strides,
операция = новый тензор со ссылкой на источники, граф = список тензоров.

## 1. Базовые структуры

### ggml_tensor (ggml.h ~line 519)

```c
struct ggml_tensor {
    enum ggml_type type;                    // F32, F16, Q4_0, Q4_K, ... (44 типа)
    struct ggml_backend_buffer * buffer;    // где лежат данные (NULL = не аллоцирован)
    int64_t ne[GGML_MAX_DIMS];              // размерности (max 4; ne[0] - элементы в "строке")
    size_t  nb[GGML_MAX_DIMS];              // strides в байтах
    enum ggml_op op;                        // какая операция создаёт этот тензор (NONE для входов)
    int32_t op_params[16];                  // параметры операции (float/int по смыслу)
    int32_t flags;                          // INPUT/OUTPUT/PARAM/LOSS/COMPUTE
    struct ggml_tensor * src[GGML_MAX_SRC]; // источники (max 10)
    struct ggml_tensor * view_src;          // для view-тензоров
    size_t view_offs;
    void * data;                            // указатель на данные
    char name[64];
    void * extra;                           // доп. данные бэкенда (cuda: n_tasks и т.п.)
};
```

Важные следствия:
- `op` хранится **в самом тензоре**: каждый тензор - это и результат, и описание вычисления.
- `src[0..]` - входные тензоры; так строится DAG без отдельного списка рёбер.
- `view/reshape/permute` - "пустые" ops (без вычисления), меняют только ne/nb.
  `ggml_op_is_empty()` в ggml-impl.h - список таких ops.
- `extra` - хук для бэкендов: ggml-cuda кладёт туда `ggml_cuda_tensor` (split-информацию).

### Типы данных (enum ggml_type, ggml.h ~line 218)

| Группа | Типы |
|--------|------|
| float | F32, F16, BF16, F64, F8_E4M3 |
| int | I8, I16, I32, I64 |
| legacy quant | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 |
| K-quants | Q2_K..Q8_K (суперблоки 256, scale d/s/scales) |
| importance-matrix | IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ1_M |
| новые | TQ1_0, TQ2_0, MXFP4, NVFP4 (microscaling, для tensor cores), Q1_0, Q2_0 |

Кванты = **блоки** (block): массив элементов + scale (и scales). Layout блоков описан
в `ggml/src/ggml-common.h` (структуры `block_q4_0`, `block_q4_K`, `block_iq4_xs`,
`block_mxfp4`, `block_nvfp4`...) - общий файл для всех бэкендов, подключается с
макросом `GGML_COMMON_DECL_C` (C) или `GGML_COMMON_DECL_CUDA` (device-код).

Функции-компании: `ggml_type_size`, `ggml_blck_size`, `ggml_row_size`,
`ggml_get_type_traits(type)` (to_float/from_float для dequant),
`ggml_is_quantized`.

### ggml_context (ggml-impl.h)

- Арена (memory pool): `mem_size` + `mem_buffer` (или внутренняя malloc).
- Список тензоров: `tensor` (linked list через `ggml_object`), `n_tensors`.
- `no_alloc` режим: тензоры создаются без данных (нужно для расчёта графа).
- В llama.cpp: **отдельный контекст на каждый проход** (создаётся/удаляется при
  build_graph) + постоянные контексты для весов/KV.

### ggml_cgraph (ggml-impl.h ~line 348)

```c
struct ggml_cgraph {
    int size; int n_nodes; int n_leafs;
    struct ggml_tensor ** nodes;   // вычислительные тензоры (topo-порядок!)
    struct ggml_tensor ** grads;   // градиенты (обучение, нам не нужно)
    struct ggml_tensor ** grad_accs;
    struct ggml_tensor ** leafs;   // константные входы
    int32_t * use_counts;
    struct ggml_hash_set visited_hash_set;
    enum ggml_cgraph_eval_order order;
    uint64_t uid;                  // для оптимизаций ("тот же граф")
};
```

### Построение графа

- `ggml_new_tensor(ctx, type, n_dims, ne)` - сырой тензор.
- `ggml_dup(ctx,a)`, `ggml_add(ctx,a,b)`, `ggml_mul_mat(ctx,a,b)`, ... - ops:
  создают новый тензор с `op` и `src[]` (в ggml.c секция "operations").
- `ggml_build_forward_expand(cgraph, tensor)` - рекурсивно добавляет tensor и всех
  предков в cgraph (топ. порядок, hash_set от дублей). Это и есть "compilation".
- `ggml_build_forward_select(cgraph, tensors[], n, idx)` - новая (v1.1) возможность
  собрать несколько вариантов форварда и выбрать одну ветку (для MTP и т.п.).

## 2. Ops, которые реально используются в LLM-инференсе

```mermaid
graph TB
    subgraph "Входы"
        TOK["токены (I32)"]
        POS["pos (I32)"]
    end
    subgraph "Embedding"
        GET["GET_ROWS (embed[tok])"]
    end
    subgraph "Слой (x N)"
        N1["RMS_NORM / NORM"]
        R2["ROPE (q,k)"]
        M1["MUL_MAT (qkv)"]
        KV["KV-кэш: SET_ROWS/GET_ROWS + view"]
        FA["FLASH_ATTN_EXT"]
        M2["MUL_MAT (out proj)"]
        ACT["SILU / GLU / MUL"]
        M3["MUL_MAT (gate/up/down)"]
        AD["ADD (residual)"]
    end
    subgraph "Выход"
        FN["RMS_NORM (final)"]
        LM["MUL_MAT (lm_head)"]
        LOG["logits (F32)"]
    end
    TOK --> GET
    POS --> R2
    GET --> N1 --> R2 --> M1 --> FA --> M2 --> ACT --> M3 --> AD
    AD --> FN --> LM --> LOG
```

Полный список: enum `ggml_op` в ggml.h (~line 323): ~110 ops, включая:
- базовые: DUP, ADD, ACC, SUB, MUL, DIV, REPEAT, CONCAT, SUM(S)_ROWS, ARGMAX...
- нормы: NORM, RMS_NORM, GROUP_NORM, L2_NORM
- линейные: MUL_MAT, MUL_MAT_ID (MoE: src0 = [n_experts][r][c] стек, src1 = ids)
- attention: **FLASH_ATTN_EXT** (q,k,v,kq_scale,kq_mask,logit_soft_cap, gqa),
  GET_ROWS/SET_ROWS (чтение/запись KV), ADD_REL_POS/GET_REL_POS
- позиции: ROPE (normal/NeoX/mrope/vision/imrope, YaRN, K/VI variants),
  TIMESTEP_EMBEDDING
- активации: SILU, GELU(+erf/quick), RELU, SWIGLU (GLU), TANH...
- conv/pool: CONV_1D/2D/3D, IM2COL (для vision/CNN-моделей)
- SSM/recurrent: SSM_CONV, SSM_SCAN (Mamba2), GATED_DELTA_NET (GDN),
  RWKV_WKV6/WKV7, GATED_LINEAR_ATTN, LIGHTNING_INDEXER
- MoE: TOP_K, TOP_K_MASK (DeepSeek-style selection), MUL_MAT_ID
- оптимизация: OPT_STEP_ADAMW/SGD, CROSS_ENTROPY_LOSS (обучение)
- служебные: VIEW, RESHAPE, PERMUTE, TRANSPOSE, CONT, CPY, SET, SCALE, FILL,
  MAP_CUSTOM1/2/3, CUSTOM, SLEEP (для async-координации), BUILD_FORWARD_SELECT

`ggml_get_op_params_*` - чтение параметров (в ggml-impl.h); layout параметров
документирован TAG-комментариями (TAG_GGML_PREC и т.п.).

## 3. Вычисление: кто считает

**В этой версии в ggml нет CPU-вычислений.** Файл ggml.c только создаёт тензоры/граф.
Вычисление всегда через бэкенд:

```
ggml_cgraph
   |  ggml_backend_sched (ggml/src/ggml-backend.cpp)
   |  - split по бэкендам (ggml_backend_sched_split_graph)
   |  - аллокация compute-тензоров (ggml-alloc.c)
   |  - копирование входов/выходов между устройствами
   v
ggml_backend_i::graph_compute(backend, cgraph)
   |
   +-- CPU:  ggml-cpu/ggml-cpu.cpp -> ggml-cpu.c (ggml_graph_compute,
   |         ggml_compute_forward_* для каждого op, threadpool)
   +-- CUDA: ggml-cuda/ggml-cuda.cu (ggml_cuda_graph_compute,
             cudaLaunchKernel по ops, split по SM-группам)
```

- `ggml_backend_graph_compute` (ggml-backend.cpp:810) - вызов iface->graph_compute.
- CPU-бэкенд в этой версии сам реализует `ggml_graph_compute` + `ggml_cplan`
  (ggml-cpu.c:3436) - планировщик задач по потокам (task = диапазон строк).
- Кастомные ops: `GGML_OP_MAP_CUSTOM*`/`GGML_OP_CUSTOM` - юзер передаёт
  callback (n_tasks, fun, userdata) в op_params.

## 4. Аллокаторы

Два независимых слоя аллокации:

1. **ggml_context** - арена для метаданных тензоров (и данных, если контекст с аллокацией).
2. **ggml_backend_buffer** - реальный хост/VRAM-буфер (mmap или malloc или cudaMalloc).
3. **ggml_gallocr** (ggml-alloc.c) - аллокатор **вычислительных** тензоров графа:
   - `ggml_gallocr_reserve(graph)` - расчёт: обход графа, live-interval каждого
     тензора (от создания до последнего использования), first-fit по буферу.
   - `ggml_gallocr_alloc_graph` - выдать offsets.
   - используется планировщиком для каждого бэкенда: один галокатор на бэкенд.
   - `ggml_op_can_inplace(op)` - ops, которые могут переиспользовать память src.

## 5. GGUF-формат (ggml/src/gguf.cpp + ggml/include/gguf.h)

Файл модели = GGUF: магик + версия + метаданные (key-value: arch, n_embd,
n_layer, rope, vocab...) + список тензоров (name, ne, nb, offset) + данные.
Функции: `gguf_init`, `gguf_get_tensor`, `gguf_set_kv_*`, `gguf_write_to_file`,
`gguf_get_alignment`. Тензоры внутри GGUF - "сырые" ggml_tensor без графа.
Сплит-файлы: `<name>-00001-of-00002.gguf` (см. docs и llama_model_load_from_splits).

## 6. Навигация по ggml.c (секции)

| Строк | Содержимое |
|-------|------------|
| 1-250 | хелперы, fp16/bf16/fp8 конверсии, time |
| ~1290 | print_object, GUID, misc |
| ~1625 | ggml_init/reset/free, создание тензоров (ggml_new_tensor*) |
| ~2060 | **все ops** (dup, add, mul_mat, rope, flash_attn_ext...) - по 10-100 строк каждый |
| ~4396 | rope helpers (YaRN corr dims) |
| ~6720 | hash set (visited) |
| ~7425 | ggml_build_forward_expand, build_backward_expand |
| ~7685 | set_zero, quantize_chunk (обёртка над ggml-quants.c) |

## 7. Что помнить при разработке

1. Новый op = (a) пункт в enum ggml_op (в конец!), (b) `ggml_<op>(ctx,...)` в ggml.c,
   (c) `ggml_compute_forward_<op>` в CPU-бэкенде (+ CUDA, если нужно).
2. `ne[0]` - всегда элементы "внутри строки" (для квантов - кратно blck_size).
3. Веса модели - тензоры в постоянных буферах (usage=WEIGHTS), compute-тензоры
   живут в галокаторе и умирают с графом.
4. `GGML_PREC_*` (ggml_prec) - подсказка бэкендам, в какой точности аккумулировать
   (F32/BF16/F16); задаётся через op_params MUL_MAT.
5. `ggml_tensor.extra` - не трогай в core; это собственность бэкенда.
6. ВНИМАНИЕ: в этой версии нет `ggml_compute_graph` (он был в старых версиях) -
   все примеры, которые ты видел в интернете, устарели.
