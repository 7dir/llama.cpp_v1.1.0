# sm70-diagram-stock-vs-port.md — взаимосвязи: стоковый v1.1.0 vs порт (T26)

> Два среза ОДНОЙ архитектуры: (a) сток — все `LLAMA_SM70_*` off (перенесённый код мёртв,
> entry-гейт `sm70_env_disabled()` — первая проверка в `supported()`), (b) порт — env-gated
> sm70-ветки в тех же точках. Блоки A–H — `BLOCKS-sm70.md`; env-таблица — `ARCHITECTURE-sm70.md §6`.
> Правило (ARCHITECTURE §8.3): `LLAMA_SM70_D256=0` обязан оставаться бит-в-бит стоком (A/B — G02 ✅).

## (a) Стоковый llama.cpp v1.1.0 (без sm70; все env off)

```mermaid
flowchart TB
  HTTP["HTTP / chat / slots"]
  subgraph SRV["llama-server (сток)"]
    SC["server-context.cpp<br/>slots · prompt reuse · checkpoints<br/>slot save/restore: SCKP inline<br/>(--n-ctx-checkpoints, default 32)"]
    SP["common/speculative.cpp<br/>draft-mtp / dflash / dspark"]
  end
  CTX["src/llama-context.cpp<br/>decode loop (graph compute)"]
  KVC["src/llama-kv-cache.cpp<br/>KV q4_0/q8_0/f16 · -kvu unified"]
  subgraph CUDA["ggml-cuda (сток)"]
    FAT["fattn.cu<br/>selector → сток-ядра FA (split-kv)"]
    CONV["convert.cu<br/>сток dequant iq3_s/iq3_xxs/iq4_xs"]
    MM["mul_mat → сток GEMM"]
    GDN["gated_delta_net.cu<br/>сток GDN (+replay #31669)"]
    AR["allreduce → NCCL<br/>(comm_allreduce_nccl; на V100 — B01!)"]
  end
  META["ggml-backend-meta (сток)"]
  HTTP --> SC --> SP --> CTX
  CTX --> KVC
  CTX --> FAT
  CTX --> CONV
  CTX --> MM
  CTX --> GDN
  CTX --> AR
  CTX --> META
  AR -. "TP2: краш на V100<br/>(NCCL без sm_70, B01 DONE→P2P)" .-> B01["B01 [DONE]"]
```

## (b) Порт sm70-attn → v1.1.0 (env-gated; все пути откатываются env)

```mermaid
flowchart TB
  HTTP["HTTP / chat / slots"]
  subgraph SRV["llama-server"]
    SPP["server.cpp (T12, блок E)<br/>auto MULTI_SEQ (unified && np>1)<br/>auto DEC_WMAX = min(np*(1+drafts), 8)"]
    SC["server-context.cpp<br/>SCKP inline (сток, не тронут)<br/>+ sidecar .ckpt (T24, блок H)<br/>--slot-save-checkpoints, CRC-32"]
    SP["common/speculative.cpp<br/>draft-mtp (#27408 покрыт стоком, T17)"]
  end
  CTX["llama-context.cpp<br/>decode loop + step-prof-проба (T20)"]
  KVC["llama-kv-cache.cpp (T11, блок E)<br/>KV + probe LLAMA_SM70_KV_OCC (debug)"]
  subgraph CUDA["ggml-cuda"]
    FAT["fattn.cu: селектор (T05–T07, блок A)<br/>sm70_d256_supported: cc==700 · D256=1<br/>causal · ne[1]≥256 · env!=0"]
    D256["fattn-sm70-d256.cu (T01) · БЛОК A<br/>prefill: Split-D + SplitKV3 (+36% @174k)<br/>decode TC: w≥2 (DECODE, DEC_Q4, SPLITS)<br/>dumper: SM70_DUMP"]
    CONV["convert.cu (T13, блок B)<br/>[DEQUANT_FAST=1] → dequant-sm70.cuh<br/>iq3_s/iq3_xxs/iq4_xs, bit-exact (16/16)<br/>[IQ_PARITY=1]: nbad (G05)"]
    MM["ggml-cuda.cu (T14, T20a)<br/>[SKINNY=2]: *-skinny.cu small-M GEMM<br/>[IQ_SKINNY=1]: IQ-repack (prefill +4%)<br/>P2P: p2p_ar init/free"]
    GDN["gated_delta_net.cu (T16, блок C)<br/>[GDN_CHUNK=1] → gdn-chunk-sm70.cu<br/>[GDN_PROLOGUE=0]: l2norm-fusion"]
    AR["allreduce (T19/T20/T20a, блок D)<br/>1) P2P one-shot: 176 MiB / 80 blks<br/>2) NCCL — fallback (V100: B01)"]
  end
  META["ggml-backend-meta (T19, блок D)<br/>[STEP_PROF=1]: round/subgraph ledger"]
  HTTP --> SPP
  SPP --> SP
  SC --> SP
  SP --> CTX
  CTX --> KVC
  CTX --> FAT
  FAT -- "D256=1 → kernel 500 (BEST_FATTN_KERNEL_SM70_D256)" --> D256
  CTX --> CONV
  CTX --> MM
  CTX --> GDN
  CTX --> AR
  CTX --> META

  classDef sm70 fill:#e8f4e8,stroke:#2e7d32;
  class SPP,SC,D256,CONV,MM,GDN,AR,META,KVC sm70;
```

**Чтение:** зелёное = наши хуки/ветки (блок по подписи). Без env всё зелёное мёртво —
поведение = (a). Ключевые env по блокам — `ARCHITECTURE-sm70.md §6` (24 переменные).
Питфолы: `LD_LIBRARY_PATH=$DST/build/bin` при запуске; FA авто-off в tensor-режиме (v1.1.0).
