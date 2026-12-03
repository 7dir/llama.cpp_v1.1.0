# 03. Слой бэкендов (ggml-backend): устройства, буферы, планировщик

Файлы: `ggml/include/ggml-backend.h` (API), `ggml/src/ggml-backend.cpp` (реализация,
3074 стр), `ggml/src/ggml-backend-impl.h` (интерфейсы-виртуалки),
`ggml/src/ggml-backend-reg.cpp` (реестр), `ggml/src/ggml-alloc.c` (галокатор).

Это "шина" между ядром ggml и конкретными устройствами. Понимание этого слоя нужно,
чтобы понимать, как граф попадает на CPU/GPU.

## 1. Иерархия объектов

```mermaid
classDiagram
    class ggml_backend_reg {
        <<реестр>>
        имя: "CPU", "CUDA", ...
        список устройств dev[]
    }
    class ggml_backend_dev {
        <<устройство>>
        name: "CUDA0"
        type: CPU|GPU|IGPU|ACCEL|META
        memory_free/total
        caps: async, events, mmap...
        init_backend(params) -> backend
    }
    class ggml_backend {
        <<поток/контекст>>
        guid
        device
        graph_compute(cgraph)
        tensor_set/get
        synchronize
    }
    class ggml_backend_buft {
        <<тип буфера>>
        alloc_buffer(size)
        alignment
    }
    class ggml_backend_buffer {
        <<конкретный буфер>>
        size, usage: WEIGHTS|COMPUTE|ANY
        base ptr
    }
    reg "1" --> "*" dev
    dev "1" --> "*" backend
    dev --> buft
    buft "1" --> "*" buffer
    backend ..> buffer : аллокация
```

- **reg** (registry) = один бэкенд-провайдер ("CPU", "CUDA", "Vulkan"...).
  Регистрация: `ggml_backend_register()` — вызывается статическими инициализаторами
  (ggml-backend-reg.cpp) или динамически `ggml_backend_load("libggml-cuda.so")`.
- **dev** = логическое устройство (CUDA0, CUDA1, CPU...). Свойства: тип, память,
  caps (async, events, mmap, host_buffer, fast_async_host_input).
- **backend** = "поток" (stream-объект): на нём выполняются графы. У CUDA backend =
  устройство + stream. `ggml_backend_dev_init(dev, params)` создаёт backend.
- **buft/buffer** = тип/конкретный буфер (VRAM, host, pinned, mmap, multi).
  `usage` (WEIGHTS/COMPUTE/ANY) — подсказка планировщику: веса тянут op к себе.

## 2. Интерфейсы (ggml-backend-impl.h)

Каждый уровень — struct с указателями на функции (vtable по-старинке):

```c
struct ggml_backend_buffer_i { free_buffer, get_base, init_tensor,
                               set/get_tensor(_n), cpy_tensor(_n), clear, ... };
struct ggml_backend_i  { get_name, free, set/get_tensor_async, synchronize,
                         graph_compute, event_record/wait, graph_optimize, ... };
struct ggml_backend_device_i { get_name, get_description, get_memory, get_type,
                               init_backend, get_buffer_type, get_host_buffer_type,
                               buffer_from_host_ptr, supports_op, supports_buft,
                               offload_op, ... };
```

Ключевые контракты:
- `supports_op(dev, tensor)` — может ли устройство выполнить этот op (по `tensor->op`).
- `offload_op(dev, tensor)` — стоит ли выполнять на устройстве, хотя веса на хосте
  (используется планировщиком при `op_offload=true`).
- `graph_compute(backend, cgraph)` — асинхронный запуск графа (для GPU — в stream).
- `graph_optimize(backend, cgraph, params)` — бэкенд может менять порядок узлов и
  добавлять зависимости аллокации (нужно для concurrent streams).

## 3. Планировщик (ggml_backend_sched) — сердце мульти-бэкенда

Файл: ggml-backend.cpp, функции `ggml_backend_sched_*` (struct ggml_backend_sched ~line 1197).

Задача: есть N бэкендов (например, CUDA0, CPU), граф и разбросанные по буферам веса —
решить, где выполнять каждый узел, и обеспечить копирования.

```mermaid
flowchart TB
    G[ggml_cgraph] --> S[ggml_backend_sched_split_graph]
    S --> A["Для каждого узла выбрать backend_id:<br/>1. manual override (set_tensor_backend)<br/>2. где лежит buffer веса (WEIGHTS usage)<br/>3. поддерживает ли op (supports_op)<br/>4. приоритет: меньший индекс бэкенда"]
    A --> B["Разбить граф на split'ы: максим. последовательные блоки узлов<br/>на одном бэкенде (ggml_backend_sched_split)"]
    B --> C["Для входов split'а из чужих буферов: план копирования<br/>(copy_input, prefetch)"]
    C --> D["ggml_backend_sched_alloc_graph:<br/>галокатор на каждый бэкенд (ggml-alloc.c)<br/>выдача offset'ов compute-тензорам"]
    D --> E["ggml_backend_sched_graph_compute:<br/>for split: [copy in] graph_compute(backend_i, split)"]
```

Детали:
- `ggml_backend_sched_new(backends[], bufts[], n, graph_size, parallel, op_offload)`
  — low index = приоритет (обычно GPU первым, CPU fallback).
- `ggml_backend_sched_reserve(sched, measure_graph)` — "примерить" максимальный граф
  и выделить compute-буферы заранее (llama.cpp так делает при инициализации).
- Копирование между бэкендами: `ggml_backend_tensor_copy(_async)`; для весов есть
  callback `copy_callback` (можно лениво копировать).
- `eval_callback` — хук на каждый узел (llama.cpp использует для отладки/профилирования).
- `parallel=true` — параллельное выполнение split'ов (для CPU+GPU overlap; в llama.cpp
  по умолчанию false для decode-графа).
- `graph_size` — размер графа для аллокации (нужен для reserve).

**Важно:** планировщик работает с одним графом целиком и делит его. В рамках
один GPU vs другой GPU (multi-GPU) это "tensor split" (n_gpu_layers + tensor_split
в llama_model_params) — веса физически лежат в разных буферах, планировщик
просто следует за ними.

## 4. Аллокатор (ggml-alloc.c)

`ggml_gallocr` — линейный аллокатор с переиспользованием live-intervals:

- `ggml_gallocr_reserve(graph, node_buffer_ids)` — обход в топ. порядке:
  для каждого вычислительного тензора [birth, death) = [узел создания, последний
  узел-потребитель]; first-fit в массиве буферов.
- `ggml_gallocr_alloc_graph` — выдаёт фактические `tensor->data` offsets.
- `ggml_op_can_inplace(op)` — ops, которые могут писать в память src
  (ADD, MUL, ROPE... в нужных условиях) — экономит VRAM.
- `ggml_backend_alloc_ctx_tensors(ctx, backend)` — для статических тензоров
  (контекст целиком в один буфер: например, KV-кэш, веса).

## 5. Meta-бэкенд (tensor parallelism)

`ggml-backend-meta.cpp`: обёртка над несколькими устройствами как ОДНОМ dev.
Тензоры "split" по оси (QKV-матрица режется по axis-1), allreduce через
`comm` (NCCL у CUDA). Это уровень "1 GPU на процесс" (server router /
`LLAMA_TENSOR_SPLIT`). Для нас с одной V100 неактуально, но знать надо:
`GGML_BACKEND_DEVICE_TYPE_META`.

## 6. Как это выглядит для llama.cpp (связка)

```mermaid
sequenceDiagram
    participant LM as llama_model
    participant CTX as llama_context
    participant S as ggml_backend_sched
    participant AL as ggml_gallocr (per backend)
    participant CU as CUDA backend
    participant CP as CPU backend

    Note over LM: при загрузке:
    LM->>CU: dev_init(CUDA0) -> backend, buffer VRAM (usage=WEIGHTS)
    LM->>CP: dev_init(CPU) -> backend, buffer host (usage=WEIGHTS)
    Note over LM: каждый tensor GGUF -> buffer на "своём" устройстве<br/>(n_gpu_layers, tensor_split, kv_offload)
    Note over CTX: при создании контекста:
    CTX->>S: sched_new({cuda, cpu}, bufts, ...)
    CTX->>S: sched_reserve(measure_graph)  % вычислительные буферы
    Note over CTX: на каждом llama_decode:
    CTX->>S: sched_graph_compute(cgraph)
    S->>AL: alloc (если не было)
    S->>CU: copy in (inputs) + graph_compute(split_gpu)
    S->>CP: copy + graph_compute(split_cpu)
    S-->>CTX: готово (async: synchronize)
```

## 7. Частые вопросы

- **Почему op ушёл на CPU?** `supports_op` вернул false (op не реализован на
  бэкенде) или `offload_op` решил не стоить (маленький op, веса на хосте).
  Лог: `GGML_CUDA_OFFLOADED`/`GGML_CPU_OFFLOADED` (GGML_BACKEND_DEBUG=1).
- **Куда смотрят веса?** `tensor->buffer->buft->device`. Планировщик
  `ggml_backend_sched_backend_from_buffer`.
- **Как добавить свой бэкенд?** Реализовать ggml_backend_i + buffer_i + device_i,
  вызвать `ggml_backend_register` (см. ggml-rpc как пример "простого").
