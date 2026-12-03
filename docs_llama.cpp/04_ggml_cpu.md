# 04. Бэкенд ggml-cpu

Файлы: `ggml/src/ggml-cpu/` (~10k стр). Главный: `ggml-cpu.c` (3988),
обёртка бэкенда: `ggml-cpu.cpp`, SIMD-ядра: `vec.h` + `arch/*`, кванты: `quants.c/h`,
ops: `ops.cpp/h`, треддинг: `ggml-threading.cpp/h`.

## 1. Структура

```
ggml-cpu/
|-- ggml-cpu.c          ядро: plan (ggml_graph_plan), graph_compute, threadpool,
|                       mul_mat (vec_dot dispatch), rope, softmax, все compute_forward
|-- ggml-cpu.cpp        ggml_backend_i: init, supports_op, graph_compute (обёртка cplan)
|-- ggml-cpu-impl.h     struct ggml_compute_params {ith, nth, wsize, wdata, use_ref}
|-- vec.h               SIMD-векторные примитивы: ggml_vec_dot_*, ggml_vec_add_*,
|                       ggml_vec_mad_*... (per arch: x86/ARM/RISC-V/loongarch/...)
|-- quants.c/h          ggml_vec_dot_qXX_f32: dequant + dot для каждого типа кванта
|-- ops.cpp/h           compute_forward для "больших" ops (conv, SSM, mamba, ...)
|-- binary-ops.h/.cpp   бинарные ops (ADD, MUL...) с SIMD
|-- unary-ops.h/.cpp    unar ops (SILU, RELU...) с SIMD
|-- repack.cpp/h        repack весов под быстрые layout (extra buft)
|-- tiled/tiled.*       tiled K-quant matmul (новый, v1.1) - альтернатива vec_dot
|-- amx/                Intel AMX (extra accelerator backend для x86)
|-- hbm.h/cpp           HBM (High Bandwidth Memory) режим для больших матриц
|-- kleidiai/           Arm KleidiAI (ARM-ускорение)
|-- llamafile/          sgemm из llamafile (опция GGML_USE_LLAMAFILE)
|-- spacemit/           RISC-V SpacemiT (IME)
`-- arch/
    |-- x86/            cpu-feats.cpp (cpuid), quants.c (AVX2/AVX512 ядра), repack
    |-- arm/            NEON/SVE ядра
    |-- riscv/          RVV
    |-- loongarch/ powerpc/ s390/ wasm/  - другие архитектуры
    `-- arch-fallback.h - нет SIMD -> скалярные референсы
```

## 2. Модель исполнения (отличается от CUDA!)

CPU-бэкенд считает граф **синхронно, узел за узлом**:

```mermaid
flowchart TB
    P["ggml_graph_plan(cgraph, n_threads, threadpool)"]
    P --> P1["для каждого узла: n_tasks = ggml_get_n_tasks(node, n_threads)<br/>= min(n_threads, ne1/row_chunk...) (rows batch'а делят на задачи)"]
    P --> P2["work_size: общий scratch (dequant src1 в vec_dot_type,<br/>tmp для rope/softmax, tiled ws) - max по узлам"]
    P2 --> GC["ggml_graph_compute(cgraph, cplan):<br/>создаёт threadpool (n_threads)"]
    GC --> LOOP["for node_n in 0..n_nodes:  % все потоки параллельно"]
    LOOP --> FUSE["ggml_cpu_try_fuse_ops: RMS_NORM+MUL -> одно ядро"]
    FUSE --> CF["ggml_compute_forward(&params, node):<br/>switch(node->op) -> ggml_compute_forward_<op>(params, node)"]
    CF --> SPLIT["внутри op: for chunk in n_tasks: chunk = rows [i0, i1)<br/>потоки делят строки dst (иногда и K-размер)"]
    SPLIT --> BARRIER["ggml_barrier (все потоки ждали узел) -> следующий узел"]
```

Ключевые следствия:
- **Потоки не дробят K (hidden dim)**, только строки (токены/head'ы).
- `ggml_compute_params {ith, nth, wsize, wdata}` - что поток знает о себе.
- `wdata` - общий scratch: например, для MUL_MAT с квантовыми src0 src1
  конвертируется в `vec_dot_type` (обычно F32) один раз на весь узел.
- Fusion на CPU: только RMS_NORM+MUL (v1.1); в CUDA fusion шире (см. 05).

## 3. MUL_MAT: сердце CPU-инференса

`ggml_compute_forward_mul_mat` (ggml-cpu.c:1290):

```
src0 = веса [K, N] (квантовый тип)     src1 = активации [K, M] (F32 обычно)
dst  = [N, M] F32

type_traits_cpu[src0->type] = { from_float, vec_dot, vec_dot_type, nrows }
  - F32:  vec_dot_f32,            vec_dot_type=F32
  - Q4_0: vec_dot_q4_0_f32,       vec_dot_type=F32
  - Q4_K: vec_dot_q4_K_f32,       vec_dot_type=F32
  - Q8_1: vec_dot_q8_1_f32,       ...
  (таблица type_traits_cpu[GGML_TYPE_COUNT], ggml-cpu.c:218)
```

Алгоритм (one_chunk, ggml-cpu.c:1196):
1. Если src1 не vec_dot_type - конвертировать в wdata (`from_float`).
2. Блочное тилирование: `blck_0=16 (по N), blck_1=16 (по M)` - для L2-кэша.
3. `vec_dot(ne0, &dst_col[ir0], src0_row + ir0*nb01, src1_col)` -
   одно SIMD-ядро на (row-weights, col-activation): dequant weights на лету,
   dot с activation, accum в F32.
4. Потоки: `ir0/ir1` делятся на `n_tasks` частей.

Особые пути (проверяются сверху вниз в ggml_compute_forward_mul_mat):
- **Hadamard hint** (GGML_HINT_SRC0_IS_HADAMARD) -> FWHT (быстрое преобразование
  Уолла-Хаара) для IQ-квантов (ggml_compute_forward_fwht).
- **tiled** (tiled/tiled.cpp) -> если поддерживается тип: tiled matmul с
  pre-dequant в scratch; `ggml_compute_forward_mul_mat_tiled` вернёт true.
- **extra buffer types** (AMX, repack) -> `ggml_cpu_extra_compute_forward`
  (ggml-cpu.cpp): weights уже в repack-layout, свои ядра (amx/mmq.cpp).
- **llamafile sgemm** (GGML_USE_LLAMAFILE) - F16xQ4_0 и т.п.
- **hbm** (hbm.cpp) - для больших N: блоки с prefetch.

## 4. Кванты и SIMD (quants.c + arch/x86/quants.c)

- Каждый квантовый тип = `block_*` struct (ggml-common.h) + `ggml_vec_dot_<type>_f32`
  ядро в `quants.c` (generic) + `arch/x86/quants.c` (AVX2/AVX512/VNNI) + ARM NEON.
- Для K-квантов (Q4_K) есть суперблоки: 8 sub-blocks по 32 элемента, scales d,
  dmin, scales[8], min[8] - dequant идёт по sub-blocks.
- IQ-кванты (importance matrix): 2-level scale + perm; для них нужен imatrix
  при квантизации (ggml_quantize_requires_imatrix).
- MXFP4/NVFP4 (microscaling): блоки 32/16 с e8m0/e4m3 scale; CPU dequant - F32 path.
  На NVIDIA - через tensor cores (см. 05).

## 5. Треддинг (ggml-threading.cpp/h + threadpool в ggml-cpu.c)

- `ggml_threadpool` - пул потоков с polling/sleep (prio, cpumask, NUMA affinity).
- `GGML_MAX_N_THREADS=512`, `GGML_DEFAULT_N_THREADS=4`.
- NUMA: `set_numa_thread_affinity(ith)` - потоки привязываются к узлам
  (llama.cpp: `--numa`); `strict_cpu` - жёсткая привязка.
- В llama.cpp: `n_threads` (decode, обычно = физические ядра) и
  `n_threads_batch` (prefill, может быть больше - больше задач).
- Barriers между узлами (ggml_barrier) - простой спарсинг-механизм;
  polling-level 0..100 (spin vs sleep).

## 6. Что поддерживает CPU (supports_op)

`ggml_backend_cpu_device_supports_op` (ggml-cpu.cpp:425): по умолчанию true,
кроме ops, которые требуют extra-buft (AMX) в src. Референсные ядра есть
практически на все ops (use_ref=true - fallback, медленнее, без SIMD-оптимизаций).

## 7. Практические заметки для V100 + CPU

- CPU у нас - "второй" бэкенд (offload KQV, мелкие ops, если не хватает VRAM).
- Для CPU важна `n_batch`/`n_ubatch`: prefill считается на CPU медленнее всего.
- `type_k`/`type_v` (KV-кэш квантованный) - работает и на CPU (ggml_type_size).
- Профилирование: `GGML_CPU_DEBUG` / `LLAMA_DEBUG` - лог по ops.
