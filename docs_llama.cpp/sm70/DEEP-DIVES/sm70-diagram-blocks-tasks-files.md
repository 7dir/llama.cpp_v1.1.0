# sm70-diagram-blocks-tasks-files.md — блоки A–H ↔ задачи ↔ файлы ↔ гейты (T26)

> Карта порта: что в каком блоке, какой задачей перенесено, в каких файлах живёт, какой гейт
> подтверждает. Статус на 2026-11-29 (после T24/T26). Детали задач — `SPEC-sm70.md`,
> статусы — `CHANGELOG-sm70.md §3`, env — `ARCHITECTURE-sm70.md §6`.

```mermaid
flowchart TB
  subgraph A["БЛОК A — D256 attention (Split-D prefill + TC decode)"]
    direction LR
    A_T["задачи: T01 · T05 T06 T07 T08 T09 [x]"] --> A_F["файлы: fattn-sm70-d256.cu + {kernel,decode,maskmd}.cuh · хуки fattn.cu (5 точек)"]
    A_F --> A_E["env: D256=1 · DECODE · DEC_Q4 · SPLITS · DEC_WMAX · D256_DEBUG · SM70_DUMP"]
  end
  subgraph B["БЛОК B — skinny small-M GEMM + sm70 dequant"]
    direction LR
    B_T["задачи: T02 · T04a · T13 · T14 [x]"] --> B_F["файлы: dequant-sm70.cuh · convert.cu · {iq,q4k,q8}-skinny.* · q-skinny-common.cuh · common.cuh · ggml-cuda.cu (11 блоков)"]
    B_F --> B_E["env: DEQUANT_FAST=1 (default) · IQ_PARITY · SKINNY=2 · IQ_SKINNY · SKINNY_DEBUG_STOCK"]
  end
  subgraph C["БЛОК C — GDN chunked prefill + prologue"]
    direction LR
    C_T["задачи: T15 · T16 [x]"] --> C_F["файлы: gdn-chunk-sm70.{cu,cuh} + dir · хуки gated_delta_net.cu"]
    C_F --> C_E["env: GDN_CHUNK=1 (default) · GDN_PROLOGUE=0 · _DBG/_NOCACHE"]
  end
  subgraph D["БЛОК D — TP2: P2P allreduce + step profiler"]
    direction LR
    D_T["задачи: T03 (часть) · T19 · T20 · T20a [x]"] --> D_F["файлы: allreduce-p2p.{cu,cuh} · ggml-cuda.cu (проводка) · ggml-step-prof.h ×2 · ggml-backend-meta.cpp · llama-context.cpp"]
    D_F --> D_E["env: STEP_PROF=1 · GGML_CUDA_P2P_AR_* (176 MiB/80)"]
  end
  subgraph E["БЛОК E — server/KV: -kvu + MULTI_SEQ + probe"]
    direction LR
    E_T["задачи: T10 · T11 · T12 [x]"] --> E_F["файлы: server.cpp (+52) · llama-kv-cache.cpp (+13)"]
    E_F --> E_E["env: MULTI_SEQ (auto) · KV_OCC=1 (debug)"]
  end
  subgraph F["БЛОК F — spec-декод (аудит, кода нет)"]
    direction LR
    F_T["задачи: T17 [x] · T18 [~] SKIPPED (D3: #27408 в стоке)"] --> F_F["файлы: — (аудит common/speculative.cpp)"]
    F_F --> F_E["env: —"]
  end
  subgraph G["БЛОК G — tooling/docs/verify"]
    direction LR
    G_T["задачи: T21 · T22 · T23 · T26 [x]"] --> G_F["файлы: verify/ (5) · docs/sm70-*.md (6+2) · README-sm70.md · −baseline/"]
    G_F --> G_E["env: — (standalone nvcc: run.sh 23/23, maskmd 8/8)"]
  end
  subgraph H["БЛОК H — slot-ckpt sidecar (CRC-32)"]
    direction LR
    H_T["задача: T24 [x]"] --> H_F["файлы: server-context.cpp (+328) · common.h (+1) · arg.cpp (+10)"]
    H_F --> H_E["CLI: --slot-save-checkpoints N (default 0 = выкл)"]
  end

  A --> G01["G01 ✅ сборка L0"]
  A --> G02["G02 ✅ rollback/ACCEPT"]
  A --> G03["G03 ⏳ spec A/B (HUMAN)"]
  B --> G05["G05 ⏳ parity 2/4 (HUMAN)"]
  C --> G06["G06 ⏳ GDN A/B (HUMAN)"]
  D --> G08["G08 ✅ TP2 (1239 t/s, без NCCL)"]
  E --> G04["G04 ⏳ kvu (HUMAN)"]
  F --> G07["G07 ⏳ vision (HUMAN)"]
  G --> G09["G09 ⏳ финал (HUMAN)"]
  H --> G10["G10 ⏳ slot-ckpt (HUMAN)"]
  G09 -. "G00 закрыт (D7/T23): self-consistency вместо baseline" .- G00["G00 (не ставится [x])"]

  T25["T25 [HUMAN] ⏳ — XQA / TurboQuant-FP8 / paged<br/>(обсудить позже; дефолт = не портить)"]
  G09 -. "вопрос по цифрам G03/G09" .-> T25

  classDef done fill:#e8f4e8,stroke:#2e7d32;
  classDef wait fill:#fff4e0,stroke:#e65100;
  class A_T,A_F,A_E,B_T,B_F,B_E,C_T,C_F,C_E,D_T,D_F,D_E,E_T,E_F,E_E,F_T,F_F,F_E,G_T,G_F,G_E,H_T,H_F,H_E done;
  class G03,G05,G06,G04,G07,G09,G10,T25 wait;
```

**Легенда:** зелёное = код закрыт (T01–T24, T26; T18 SKIPPED по аудиту) · оранжевое = ждёт HUMAN
(гейты/обсуждение). Сборки и runtime-прогоны — только HUMAN (RUN_TENSOR_0..3, D4).
Порядок слоёв (реверс для rebase) — `BLOCKS-sm70.md §3`; точки интеграции — `ARCHITECTURE-sm70.md §7`.
