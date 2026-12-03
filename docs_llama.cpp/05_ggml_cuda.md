# 05. Бэкенд ggml-cuda (NVIDIA) + особенности V100 (sm_70, Volta)

Файлы: `ggml/src/ggml-cuda/` (~31k стр). Главный: `ggml-cuda.cu` (7178),
ядра в отдельных .cu: `mmvq.cu` (GEMV кванты), `mmq.cu` (GEMM кванты),
`mmvf.cu` (GEMV float), `mmf.cu` (GEMM float/tensor cores), `fattn.cu` (flash
attention), `rope.cu`, `softmax.cu`, `cpy.cu`, `convert.cu`, `quantize.cu`,
`topk-moe.cu` и др. Общие: `common.cuh`, `cublas.cuh`, `mmvq.cuh`, `mmq.cuh`.

## 1. Инициализация и устройства

`ggml_cuda_init()` (ggml-cuda.cu:~250):
- Enumerates physical devices (`cudaGetDeviceProperties`).
- `GGML_CUDA_DEVICES` — виртуальные устройства (можно "разрезать" одну физ. GPU
  на несколько виртуальных, round-robin; memory делится).
- Для каждого: `cc = 100*major + 10*minor` (V100 -> **700**), `nsm` (кол-во SM),
  `smpb`/`smpbo` (shared mem per block), `warp_size=32`, VMM (cuMem, для
  virtual memory management), cooperative launch.
- NVML: определение бренда (Quadro/RTX -> `prefer_fp32_acc`).
- `ggml_cuda_highest_compiled_arch(arch)` - constexpr по `__CUDA_ARCH_LIST__`
  (что реально скомпилировано, из CMAKE_CUDA_ARCHITECTURES). **Критично для
  выбора ядер** (см. ниже).

## 2. Выполнение графа

`ggml_backend_cuda_graph_compute` (ggml-cuda.cu:5617):
1. **CUDA Graphs** (опция USE_CUDA_GRAPH, GGML_CUDA_GRAPHS): если граф "тот же"
   (uid + compatibility check) — capture/relaunch cudaGraph, warmup 2 раза.
   Снижает overhead запуска ядер (актуально для decode).
2. `ggml_cuda_graph_evaluate_and_capture`: цикл по узлам; **concurrent streams**
   (fork/join через events) — несколько потоков CUDA параллельно (например,
   MoE-эксперты); `ggml_cuda_graph_optimize` переставляет узлы и добавляет
   alloc-deps.
3. Каждый узел: `ggml_cuda_compute_forward(ctx, node)` — большой switch по
   `node->op` (ggml-cuda.cu:2812) -> конкретное ядро.

**Фьюжн** (fusion): CUDA-бэкенд может склеивать соседние узлы в одно ядро
( MUL_MAT_ID + gate + SiLU + ... ). Управляется `GGML_CUDA_DISABLE_FUSION`.

## 3. GEMM/MATMUL: выбор ядра (ключевое!)

`ggml_cuda_mul_mat` (ggml-cuda.cu:2535) — порядок проверок:

```mermaid
flowchart TB
    A[MUL_MAT: src0=веса, src1=активации F32, dst F32] --> B{FWHT?<br/>Hadamard hint}
    B -- да --> FWHT[ggml_cuda_op_fwht]
    B -- нет --> C{src1/dst не F32<br/>или bad padding?}
    C -- да --> CUBLAS[ggml_cuda_mul_mat_cublas]
    C -- нет --> D{should_use_mmvf?<br/>thin матрица / нет TC}
    D -- да --> MMVF["MMVF: ggml_cuda_mul_mat_vec_f<br/>custom GEMV float, batch<=8"]
    D -- нет --> E{should_use_mmf?<br/>F16/BF16 tensor cores}
    E -- да --> MMF["MMF: ggml_cuda_mul_mat_f<br/>F16/BF16 GEMM"]
    E -- нет --> F{mmq_few?<br/>batch <= 24 строк}
    F -- да --> MMQF["mmq-few.cu: GEMM квантов, мало строк"]
    F -- нет --> G{should_use_mmvq?<br/>batch <= 8}
    G -- да --> MMVQ["MMVQ: ggml_cuda_mul_mat_vec_q<br/>GEMV квантов (декод batch=1)"]
    G -- нет --> H{should_use_mmq?}
    H -- да --> MMQ["MMQ: ggml_cuda_mul_mat_q<br/>GEMM квантов (prefill)"]
    H -- нет --> I{F8_E4M3?}
    I -- да --> FP8[fp8 GEMM]
    I -- нет --> CUBLAS2[cuBLAS fallback]
```

Пороги: `MMVQ_MAX_BATCH_SIZE=8`, `MMVF_MAX_BATCH_SIZE=8`,
`MMQ_DP4A_MAX_BATCH_SIZE=64` (batch, с которого MMQ уступает fp16 tensor cores).
**Итог: decode (batch=1) -> MMVQ; prefill (batch>8) -> MMQ/cuBLAS/MMF.**

### MMVQ (mmvq.cu) — GEMV квантов (decode)
- 1 блок = 1 "строка" src1 (токен) x J колонок src0 (J = tile width, зависит
  от типа и SM); warp'ы делят K.
- Ядра на тип: `mul_mat_vec_q_impl<type, J>` (q4_0, q4_K, iq4_xs, ...).
- **Арх-таблицы параметров**: `get_device_table_id()` — TURING-таблица для
  `__CUDA_ARCH__ >= 700 && < 800` (Volta попадает сюда), GENERIC иначе.
- Для MoE (MUL_MAT_ID): `get_mmvq_mmid_max_batch` — пер-тип batch, с которого
  MMVQ уступает.

### MMQ (mmq.cu) — GEMM квантов (prefill)
- src1 **квантуется на лету** в Q8_1 (или FP4 для NVFP4/MXFP4) в scratch.
- Ядро: `mul_mat_q_impl<type, J, fallback>`; tile I x J; stream-k для
  хвостов; `ggml_cuda_mmq_get_J_best` — выбор J под тип/batch/cc/smpbo.
- **Volta**: `fp16_mma_hardware_available(700)=true`, поэтому
  `should_use_mmq = ne11 < 64 || n_experts > 0`. Для больших batch (prefill)
  MMQ НЕ используется -> путь "dequant + cuBLAS F16" или MMF (tensor cores F16).
- `GGML_CUDA_FORCE_MMQ` — принудить MMQ (для тестов).

### MMVF/MMF (float)
- MMVF (mmvf.cu): custom GEMV F32/F16 — быстрее cuBLAS для тонких матриц
  (KQV в attention) и GPU без tensor cores.
- MMF (mmf.cu): F16/BF16 GEMM через tensor cores (WARP_SIZE MMA), для
  `GGML_PREC_F16/BF16` (src1 в F16).

## 4. Flash Attention (fattn.cu) — критично для V100

`ggml_cuda_get_best_fattn_kernel` (fattn.cu:596) выбирает из:
- `BEST_FATTN_KERNEL_VEC` (100) — векторное ядро (малый batch, decode).
- `BEST_FATTN_KERNEL_TILE` (200) — tile-ядро (средний batch).
- `BEST_FATTN_KERNEL_MMA_F16` (400) — tensor cores F16 (большой batch).

**Для V100 (cc=700, `volta_mma_available` = compiled arch == 700):**
```c
if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
    if (can_use_vector_kernel && Q->ne[1]*gqa_ratio_eff <= 2) return VEC;
    if (Q->ne[1]*gqa_ratio_eff <= 16) return TILE;  // TC на Volta выгодны только
    return MMA_F16;                                 // для достаточно больших матриц
}
```
- GQA-оптимизация (`gqa_ratio_eff`) увеличивает эффективный batch.
- K/V типы: F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/F8_E4M3 (квантованный KV!).
- Head sizes: 40,64,72,80,96,128,112,192,256,320,512,576 (ограничения по V).
- `GGML_CUDA_FA_QUANTS` — какие KV-кванты компилировать (экономит размер .so).

**Важно про Volta vs Turing+**: `turing_mma_available` (cc>=750) даёт доступ к
"тёмным" оптимизациям (sparse gather для decode GQA>4, cp.async). На Volta —
более консервативные пороги (TILE для batch<=16).

## 5. Остальные ключевые ядра

- `rope.cu` — RoPE (normal/NeoX/mrope/imrope), F32/F16, batch.
- `softmax.cu` — SOFT_MAX (F32/F16, logit softcap).
- `norm.cu` — RMS_NORM, L2_NORM, GROUP_NORM (F32/F16/BF16).
- `cpy.cu`/`convert.cu` — CPY/DUP между типами, dequant.
- `set-rows.cuh`/`getrows.cu` — чтение/запись KV-кэша.
- `topk-moe.cu` — TOP_K selection (MoE).
- `gated_delta_net.cu`/`ssm-scan.cu`/`ssm-conv.cu` — SSM/linear-attention ops.
- `allreduce.cu` — tensor parallelism (NCCL).
- `quantize.cu` — квантизация на GPU (imatrix, NVFP4).
- `fwht.cu` — FWHT (Hadamard) для IQ-квантов.
- `cublas.cuh` — обёртки cuBLAS/cuBLASLt (GEMM, batched, F8).

## 6. Архитектурные константы (common.cuh:45)

```
GGML_CUDA_CC_PASCAL=600, DP4A=610, VOLTA=700, TURING=750,
AMPERE=800, GA10X=860, ORIN=870, ADA=890, HOPPER=900,
BLACKWELL=1200, GB10=1210, RUBIN=1300
+ AMD (GCN/CDNA/RDNA с offset 0x1000000), Moore Threads (0x0100000)
```

`volta_mma_available(cc)`: NVIDIA && `highest_compiled_arch(cc) == 700`.
`turing_mma_available(cc)`: NVIDIA && `highest_compiled_arch(cc) >= 750`.

**Следствие для V100:** если собирать с `CMAKE_CUDA_ARCHITECTURES=70` (только
Volta), то `highest_compiled_arch(700)=700` -> `volta_mma_available=true` и
`turing_mma_available=false` -> используются VOLTA-ядра (MMVQ TURING-таблица,
FA volta-ветка). Если собрать с `70;80`, то `highest_compiled_arch(700)=80` ->
`turing_mma_available=true` -> Turing-ядра. Для максимальной оптимизации V100
лучше `CMAKE_CUDA_ARCHITECTURES=70` (или `70-real`).

## 7. Что реально работает на V100 (sm_70)

| Функция | Статус на Volta |
|---------|-----------------|
| K-кванты (Q4_K и т.д.) MMVQ decode | да (TURING-таблица параметров) |
| MMQ prefill | да, но batch<64; иначе dequant+cuBLAS F16 |
| Flash Attention | да: VEC (batch<=2), TILE (<=16), MMA_F16 (bigger) |
| Tensor cores F16 | да (Volta = 1-е поколение TC) |
| KV квантование (Q8_0, F8) | да |
| CUDA Graphs | да (опция GGML_CUDA_GRAPHS) |
| NVFP4/MXFP4 (native fp4) | нет (только Blackwell) |
| cp.async, PDL (Hopper) | нет |
| MoE (MUL_MAT_ID, TOP_K) | да |
| SSM/Mamba (SSM_SCAN/CONV) | да |

## 8. Сборка под V100 (что важно для devops)

- `CMAKE_CUDA_ARCHITECTURES=70` — только V100 (минимальный .so, оптимальные ядра).
- `GGML_CUDA_GRAPHS=ON` — CUDA graphs (меньше overhead, полезно для decode).
- `GGML_CUDA_FA_QUANTS="Q8_0,F8_E4M3"` — только нужные KV-кванты (меньше .so).
- `GGML_CUDA_NO_VMM` — если VMM даёт проблемы (Volta поддерживает, но опция есть).
- `GGML_CUDA_FORCE_MMQ` / `GGML_CUDA_FORCE_CUBLAS` — отладка выбора ядра.
- CUDA Toolkit: нужен cuBLAS, CUDA runtime; V100 требует CUDA >= 11 (Volta
  поддерживается во всех актуальных версиях, но некоторые новые фичи Hopper-only).

## 9. Отладка

- `GGML_CUDA_DEBUG=1` — лог по ядрам, alloc, graph capture.
- `GGML_BACKEND_DEBUG=1` — планировщик (split, offload, копирования).
- `CUDA_LAUNCH_BLOCKING=1` — синхронные запуски (для gdb/asan).
- `LLAMA_DEBUG=1` — лог движка (build_graph, decode).
- Профилирование: `nsys`/`ncu` (NVIDIA Nsight) на бинарнике.
