# CHANGELOG-sm70.md — перенос оптимизаций sm70-attn (V100 / SM 7.0) в llama.cpp v1.1.0

> **Ветка**: `sm70-port` (7dir/llama.cpp_v1.1.0) · **база**: v1.1.0 (squash `29c71bd`, tag `b1`) ·
> **форк-источник**: 7dir/sm70-attn (main `0a83b8c66`, форк-база `25ae3a9b3`) ·
> **стенд**: 2× Tesla V100-SXM2-16GB, NVLink NV6, CUDA 12.9, Linux.
>
> Процесс (датированные записи, ложный PASS G06, итерации B01) — [`JOURNAL-sm70.md`](JOURNAL-sm70.md).
> Задачи/гейты — [`docs_sm70-attn/TODO-SM70.md`](docs_sm70-attn/TODO-SM70.md).
>
> **Все перенесённые пути env-gated**: при выключенных `LLAMA_SM70_*` поведение бит-в-бит сток
> (перенесённый код мёртв — подтверждено A/B в G02: `D256=0` → тот же путь, что сток).
> **Статус (2026-11-29)**: код T01–T23 закрыт (T18 SKIPPED по аудиту), ждётся T24 (slot-ckpt) +
> ручные гейты G03–G07, G09–G10 (тесты HUMAN позже).

---

## 1. Структура компонентов (что где лежит в $DST)

```
ggml/src/ggml-cuda/
├── fattn-sm70-d256.cu                  ← Блок A: D256 prefill (Split-D + SplitKV3) + decode (TC)
├── fattn-sm70-d256-kernel.cuh          ←   CuTe/FA2-тилы ядра (md5-guard в verify/run.sh: 38ffd5fd…)
├── fattn-sm70-d256-decode.cuh          ←   TC-decode launcher (w≥2, q4_0 in-kernel, splits)
├── fattn-sm70-d256-maskmd.cuh          ←   MaskMD-вариант (non-causal окна)
├── fattn.cu                            ←   ХУКИ: enum(500) + predicate + alloc_size + switch + dumper
├── dequant-sm70.cuh                    ← Блок B: sm70-ядра iq3_s/iq3_xxs/iq4_xs (+ фикс &0xF)
├── convert.cu                          ←   ХУК: dequant-dispatch за LLAMA_SM70_DEQUANT_FAST
├── {iq,q4k,q8}-skinny.{cu,cuh}         ← Блок B: skinny small-M GEMM family (из llama.cpp-v100, MIT)
├── q-skinny-common.cuh + LICENSE.v100-skinny
├── ggml-cuda.cu                        ←   ХУКИ: skinny 11 блоков + P2P-allreduce проводка (Блоки B/D)
├── common.cuh                          ←   ХУК: член q8_skinny_idle_scans (фикс G01, ad03bed31)
├── allreduce-p2p.{cu,cuh}              ← Блок D: one-shot P2P allreduce (176 MiB / 80 blocks)
├── gdn-chunk-sm70.{cu,cuh}             ← Блок C: GDN chunked prefill (+ tilelang-headers в каталоге)
├── gdn-chunk-sm70/  (LICENSE-tilelang) ←   4-я лицензия (MIT, Tile-AI) — errata E8
├── gated_delta_net.cu                  ←   ХУКИ: include + Prologue-аргумент + chunk-dispatch
├── sm70-vendor/{cute,cutlass,flash}    ← vendored CuTe/CUTLASS (Apache-2.0) + FA2 (BSD-3)
└── CMakeLists.txt                      ← регистрация *.cu + OBJECT-таргет ggml-cuda-gdnchunk (sm_70-only)

ggml/src/
├── ggml-step-prof.h                    ← Блок D: host-ledger step-profiler (CUDA-free)
├── ggml-cuda/step-prof.h               ←   CUDA event-ring (capture-safe)
├── ggml-backend-meta.cpp               ←   ХУКИ: prof-тайминги по subgraph'ам (+25)

src/
├── llama-context.cpp                   ← Блок D: ctx-проба decode в step-profiler
└── llama-kv-cache.cpp                  ← Блок E: KV_OCC fragmentation probe (+13)

tools/server/
└── server.cpp                          ← Блок E: auto MULTI_SEQ (unified && np>1) + WMAX-raise (+52)

verify/  (5)                            ← sm70_verify.cu (23), sm70_verify_maskmd.cu (8), run.sh,
                                          kvu_gate.py, mtmd_vision_check.py (+ gdn-скрипты)
docs/sm70-*.md (6) + README-sm70.md     ← документация порта (base v1.1.0, лицензии, quickstart)
```

---

## 2. Диаграмма 1 — что работает в СТОКЕ v1.1.0 (без наших изменений)

```mermaid
flowchart TD
  REQ(["запрос: prefill → decode (сток)"]) --> SS

  subgraph SRV["llama-server (сток v1.1.0)"]
    SS["slot_sched (#32154) · slot save/restore: --slot-save-path<br/>inline-чекапоинты 'SCKP' (:2804/:2840) · - kvu unified pool — уже сток"]
  end

  subgraph MEM["память KV"]
    KV["llama-kv-cells (cell-based)<br/>q4_0 / q8_0 / f16 KV"]
  end

  subgraph ATT["внимание — ggml-cuda/fattn.cu"]
    SEL["ggml_cuda_get_best_fattn_kernel():<br/>NONE / VEC(100) / TILE(200) / MMA_F16(400)"]
    FA["стоковые FA-ядра (q4_0/q8_0 KV)<br/>⚠ head_dim=256 на sm_70 — медленный путь<br/>(быстрого D256-ядра в стоке нет)"]
    SEL --> FA
  end

  subgraph GDN["линейное внимание — gated_delta_net.cu (слои GDN)"]
    GR["replay (#31669) · MMA-путь — только GA10X+/Ada/BW<br/>→ V100 cc700: gdn_path::ar (рекуррентное, без chunking)"]
  end

  subgraph DQ["dequant — convert.cu"]
    DQK["iq3_s / iq3_xxs / iq4_xs — стоковые ядра"]
  end

  subgraph TP["TP2: -sm tensor"]
    AR["allreduce → NCCL (Linux)<br/>⚠ V100 + системный NCCL 2.32.6+cuda13.5 (без sm_70)<br/>→ краш 'named symbol not found' (B01)"]
  end

  subgraph SPEC["spec-декод — common/speculative.cpp"]
    SD["draft-mtp / dflash / dspark / lilicorr (#32016)<br/>+ batch_ext (#32306/#32356); mtmd-фикс #27408 — в стоке"]
  end

  SS --> KV
  KV --> FA
  KV --> GR
  DQK --> FA
  FA --> AR
  GR --> AR
  SD --> FA
```

**Вывод по стоку**: всё «управляющее» уже есть (kvu, cell-KV, slot save/restore с чекапоинтами,
spec-decode с mtmd-фиксом, GDN replay). На V100 болит: (1) head_dim=256 внимание — медленный путь,
(2) TP2 — NCCL без sm_70, (3) GDN prefill без chunking, (4) decode skinny-GEMM без small-M оптимизаций.

---

## 3. Диаграмма 2 — то же самое с нашими улучшениями (по блокам)

```mermaid
flowchart TD
  REQ(["запрос: prefill → decode (spec-verify w≥2)"])

  subgraph B1["Блок A — D256 attention · T01–T09 · LLAMA_SM70_D256=1"]
    A1["fattn.cu: BEST_FATTN_KERNEL_SM70_D256(500)<br/>predicate + alloc + dispatch + dumper (SM70_DUMP)"]
    A2["PREFILL: Split-D D256 + SplitKV3<br/>(kv_len/920, cap 48; min_kv 2048)"]
    A3["DECODE: TC-ядро w≥2, q4_0 in-kernel<br/>(DECODE/DEC_Q4; WMAX auto от server)"]
    A1 --> A2
    A1 --> A3
  end

  subgraph B2["Блок B — skinny GEMM + dequant · T13/T14"]
    B2a["DEQUANT_FAST=1 (default ON): sm70-ядра<br/>iq3_s/iq3_xxs/iq4_xs, фикс &0xF (ac3c27910)"]
    B2b["SKINNY=2: small-M GEMM family (+8.7% decode @174k)<br/>IQ_SKINNY=1: IQ-repack (+4% prefill)<br/>🔒 lazy LUT / internal linkage (be5db6f02) — НЕ 'чистить'"]
  end

  subgraph B3["Блок C — GDN · T15/T16 · LLAMA_SM70_GDN_CHUNK=1 (default ON)"]
    C1["chunked prefill (gdn-chunk-sm70.cu) + replay/MMA-гварды<br/>PROLOGUE=0: l2norm-fusion (bit-exact, gain 0 → off)"]
  end

  subgraph B4["Блок D — TP2 · T20/T20a · без env (автомат)"]
    D1["one-shot P2P allreduce: окно 176 MiB, 80 блоков,<br/>__threadfence, local-source staging (968e69a6d)<br/>мелкие F32 → NVLink БЕЗ NCCL → B01 обходится"]
    D2["STEP_PROF=1: round/subgraph wall-ledger<br/>(ggml-step-prof.h + event-ring)"]
  end

  subgraph B5["Блок E — server/KV · T10–T12"]
    E1["-kvu — стоковый флаг (аудит T10: семантика = форку)<br/>auto MULTI_SEQ=1 при unified && np>1 (T12)<br/>KV_OCC: debug-проба фрагментации KV (T11)"]
  end

  subgraph B6["Блок F — spec-декод · T17/T18"]
    F1["КОДА НЕТ: #27408 (mtmd × dflash) уже в стоке v1.1.0<br/>→ T18 SKIPPED (D3); G07 = runtime-подтверждение"]
  end

  REQ --> A1
  REQ --> C1
  B2a --> REQ
  B2b --> REQ
  E1 --> REQ
  A2 --> D1
  A3 --> D1
  D2 -.тайминги.-> A2
  D2 -.тайминги.-> C1
```

**Rollback**: все env off → бит-в-бит сток (G02 A/B: `=0` → мёртвый код). P2P allreduce — не
env-gated: включается сам при наличии P2P и мелких сообщениях; NCCL-путь остаётся fallback.

---

## 4. Что перенесено (по блокам/задачам, хэши форка-источника)

### Блок A — D256 attention (Layer 0–2; T01, T05–T09)
- 4 ядра: `fattn-sm70-d256.cu` + `{kernel,decode,maskmd}.cuh` (в форке голого `.cuh` нет — errata E1).
- 5 интеграционных точек в `fattn.cu` (T05–T07): externs, `BEST_FATTN_KERNEL_SM70_D256 = 500` в enum,
  predicate `sm70_d256_supported()` (cc==700, D256, causal, ne[1]≥256, env≠0), alloc_size-ветка,
  case в dispatch-switch + dumper `sm70_dump_attn_output` (SM70_DUMP/SM70_DUMP_KV).
- Шаблон — `$SRC/sm70-hook.patch`, применён ВРУЧНУЮ (дрейф fattn.cu: dispatch :844–856, не :822 — E4);
  контроль дрейфа T08: 33/33 sm70-сайта форка имеют пару в DST.
- Аудит T09: ubatch-семантика v1.1.0 (#32713) совместима, гейт w≥2 не трогать.
- Форк-ссылки: `88f0c3fb2` (первый sm70-коммит), `315dbb08e` (causal base из mask — фикс
  nondeterminism @≥30k), `ac3c27910` (в decode-пути).
- **Гейты**: G01 [x] (сборка 0 ошибок), G02 [x] (ACCEPT в логе, ядро engages); G03 [ ] — spec A/B.

### Блок B — skinny GEMM + dequant (Layer 4; T02, T04a, T13, T14)
- 9 файлов: `dequant-sm70.cuh`, `{iq,q4k,q8}-skinny.{cu,cuh}`, `q-skinny-common.cuh`, `LICENSE.v100-skinny`.
- `convert.cu` (+28): dispatch iq3_s/iq3_xxs/iq4_xs за `LLAMA_SM70_DEQUANT_FAST` (default 1),
  фикс `& 0xF` (ac3c27910, LUT-overrun — второй root-cause nondeterminism) на месте.
- `ggml-cuda.cu` (+269): 11 хуков skinny (repack-guard/dispatch, fallback-обёртки, multi-weight fusion,
  3 prepass) — дословно из форка (`ad03bed31` — skinny family из llama.cpp-v100 v100-1.1.1, MIT).
- `common.cuh`: член `q8_skinny_idle_scans` (T04a, без него G01 не собирался).
- 🔒 Лок `6cb842973` (засquashed в `be5db6f02`): LUT iq3_s — internal linkage + lazy per-device init
  (фикс «all-zero IQ3_S weights»); таблицы НЕ «чистить» (errata E11 — сверять по коду).
- **Гейты**: G05 [ ] 2/4: СБОРКА ✓, standalone-паритет 16/16 ALL BIT-EXACT ✓; runtime (IQ_PARITY=1 →
  nbad=0 + sentinel retrieval) — ждёт.

### Блок C — GDN chunked prefill (Layer 5; T15, T16)
- `gdn-chunk-sm70.{cu,cuh}` + каталог tilelang-headers (`LICENSE-tilelang`, MIT — errata E8).
- Хуки в `gated_delta_net.cu` hunk-by-hunk (diff-режим, НЕ замена файла — в v1.1.0 есть GDN replay
  #31669, MMA-путь, GDN_LAUNCH_N; форк-база старше): include, `bool Prologue` в ядре/launch,
  chunk-dispatch в `_impl` за `LLAMA_SM70_GDN_CHUNK` (default 1), prologue за `GDN_PROLOGUE` (default 0).
- Форк-ссылки: `506bc9506` (chunk + Prologue), `2e8a25260` (env-гейт), `76d71f7cc` (bit-exact фикс
  пролога: float4 на lane + 32-wide butterfly).
- **Гейты**: G06 [ ]: bit-exact пролога 0/16384 PASS (HUMAN-nvcc, фикс `<cstdint>`); A/B CHUNK=1 vs =0 — ждёт.
  ⚠ запуск: `LD_LIBRARY_PATH=$DST/build/bin` (иначе библиотеки форка в пути).

### Блок D — TP2 / P2P / profiler (Layer 7; T19, T20, T20a)
- `allreduce-p2p.{cu,cuh}` — байт-в-байт копия форка; 4 фикса сверены (T20): окно 176 MiB (L494),
  80 блоков (L13), local-source staging, `__threadfence()` — коммиты `627961dc0` / `597028032` /
  `4463259d1` / `17cc119fc`.
- **T20a — проводка в `ggml-cuda.cu`** (GAP, которого не было в плане; форк-коммит `968e69a6d`):
  include, член `p2p_ar` в comm_context, free в деструкторе, init в `comm_init`, P2P-попытка в начале
  `comm_allreduce_tensor` ДО `try_allreduce`. Без неё TP2 = только NCCL → B01-краш на V100.
- Step profiler (T19/T20): `ggml-step-prof.h` + `ggml-cuda/step-prof.h` (новые), хуки в
  `ggml-backend-meta.cpp` (+25) и `src/llama-context.cpp` (ctx-проба decode) — из `76d71f7cc` +
  `da38b1363` (CRLF→LF, только содержательные ханки).
- **Гейты**: G08 [x] PASS (tensor `-sm tensor -fit off`: prefill 25.1k/20.27 s = 1239 t/s,
  decode tg 58–80, acceptance 0.524; NCCL-краш не повторился — все allreduce нативным P2P).

### Блок E — server / KV (Layer 3; T10, T11, T12)
- T10: `-kvu/--kv-unified` — **уже в стоке v1.1.0**, семантика = форку (флаг НЕ добавляли).
- T11: KV_OCC probe в `llama-kv-cache.cpp` (+13, дословно из `d93e8cf38`; учтён дрейф #32380).
- T12: MULTI_SEQ-хук в `server_prepare_params()` (+52; из `be5db6f02`+`5df64be37`;
  адаптация `is_router_server` → `role_type != SERVER_ROLE_ROUTER` — дрейф #32154):
  auto `MULTI_SEQ=1` при unified && np>1 (явный -kvu И auto-slots), пользовательское значение не
  перезаписывается, `MULTI_SEQ!=1` → принудительно `D256=0` (position-based путь на shared pool неверен),
  DEC_WMAX auto-raise до min(np×(1+drafts), 8) при spec.
- **Гейты**: G04 [ ]: СБОРКА ✓ @16c915e; runtime `-kvu -np 4` ids ON==OFF (1GPU + TP2) +
  `-kvu`×draft-mtp accept>0 — ждёт (TP2 разблокирован B01-DONE).

### Блок F — spec-декод (Layer 6; T17, T18)
- T17-аудит (grep-маркеры, E12: git log не работает): mtmd-фикс #27408 **ПОКРЫТ стоком v1.1.0**:
  (1) skip M-RoPE embd-batch — стоковый base process() :1222–1227 (наследуют dspark/dflash2/lilicorr);
  (2) zero-fill `fill_holes()` — НЕ нужен: cell-based draft memory (llama-kv-cache.cpp:1310/2169 —
  дыры легальны, M-RoPE-гэпы разрешаются явно); (3) noise block @pos0 — в стоке.
- → **T18 SKIPPED (D3)**, переносить нечего. G07 [ ] остаётся: image request под draft-mtp →
  200 + описание (runtime-подтверждение).

### Блок G — tooling / docs (Layer 8; T21, T22, T23)
- `verify/` (скоуп HUMAN «НУЖЕН+ПОЛЕЗЕН»): `sm70_verify.cu` (23 кейса), `sm70_verify_maskmd.cu` (8),
  `run.sh` (md5-guard 38ffd5fd… — совпадает с ядром DST, re-pin не нужен), `kvu_gate.py`
  (Linux-пути, T22), `mtmd_vision_check.py` (CRLF→LF).
- `docs/sm70-*.md` (6) + `README-sm70.md` (13 правок: base v1.1.0, LICENSE-tilelang в таблицу — E8,
  без sm70gui).
- T23: `baseline/` удалён (решение HUMAN: свой пайплайн проверки позже; G00 заменён — [x] не ставится).
- НЕ перенесено (решение HUMAN): bench/ целиком, debug/A-B-скрипты, 5 micro-тестов, парсеры,
  .ps1/.bat, sm70gui (референс — форк).

### Блок H — новый: slot-ckpt (Layer 9; T24, G10) — **запланировано 2026-11-29, в работе не было**
- Единственная фича форка, не перенесённая и не исключённая: sidecar `<statefile>.ckpt` с CRC-32
  (форк `e6ad13802`), поверх стоковых inline-чекапоинтов (SCKP, `--n-ctx-checkpoints`).
  Задача T24 [AGENT] + гейт G10 [HUMAN] — в TODO-SM70.md (Layer 9).

---

## 5. Env-переменные (по коду $DST, 2026-11-29)

| Переменная | Дефолт | Вкл. | Что делает |
|---|---|---|---|
| `LLAMA_SM70_D256` | `0` | `1` | **Главный гейт**: D256 attention (prefill + decode). `0` = бит-в-бит сток |
| `LLAMA_SM70_D256_DECODE` | `0` | `1` | D256 tensor-core decode для spec-verify ширин w≥2 |
| `LLAMA_SM70_D256_DEC_Q4` | `0` | `1` | q4_0 in-kernel reads в decode-ядре |
| `LLAMA_SM70_D256_Q4_DIRECT` | `0` | `1` | q4_0 in-kernel reads (prefill; −4% prefill, экономит VRAM f16-mirror) |
| `LLAMA_SM70_D256_Q8_DIRECT` | `0` | `1` | q8_0 K/V как raw blocks (VRAM, −9% скорости) |
| `LLAMA_SM70_D256_SPLITS` | `0` (auto) | `>0` | адаптивные KV-splits: `kv_len/920`, cap 48 |
| `LLAMA_SM70_SPLITKV3_MIN_KV` | `2048` | — | порог включения SplitKV3 (fattn-sm70-d256.cu:1004) |
| `LLAMA_SM70_D256_DEC_WMAX` | `8` | — | max-ширина TC-decode; server-хук auto-raise до min(np×(1+drafts), 8) при spec |
| `LLAMA_SM70_D256_MULTI_SEQ` | auto | `1` | server ставит сам (unified && np>1); `!=1` → принудительно D256=0 |
| `LLAMA_SM70_D256_DEBUG` | `0` | `1` | ACCEPT/REJECT-строки в лог |
| `LLAMA_SM70_DEQUANT_FAST` | `1` | `0` | sm70-ядра dequant iq3_s/iq3_xxs/iq4_xs (bit-exact vs сток) |
| `LLAMA_SM70_IQ_PARITY` | `0` | `1` | debug: side-buffer vs сток-ядро по значениям (nbad) |
| `LLAMA_SM70_SKINNY` | `0` | `2` | skinny small-M GEMM family (+8.7% decode @174k; +3.8 GB/card) |
| `LLAMA_SM70_IQ_SKINNY` | `0` | `1` | IQ-repack (+4% prefill @174k; только при SKINNY≠0) |
| `LLAMA_SM70_SKINNY_DEBUG_STOCK` | `0` | `1` | debug: форсировать сток-путь skinny для сравнения |
| `LLAMA_SM70_GDN_CHUNK` | `1` | `0` | GDN chunked prefill (default ON) |
| `LLAMA_SM70_GDN_PROLOGUE` | `0` | `1` | GDN l2norm-prologue fusion (bit-exact, gain 0 → default OFF) |
| `LLAMA_SM70_GDN_PROLOGUE_DBG` / `_NOCACHE` | `0` | `1` | debug-варианты пролога |
| `LLAMA_SM70_STEP_PROF` | `0` | `1` | P0 step profiler (round/subgraph wall-ledger) |
| `LLAMA_SM70_KV_OCC` | `0` | `1` | debug: KV-фрагментация-проба (get_n_kv) |
| `SM70_DUMP` / `SM70_DUMP_KV` | off | on | capture входов/выходов ядра (offline repro) |
| `GGML_CUDA_P2P_AR_MAX_BYTES` / `_NBLOCKS` / `_LL_MAX_BYTES` / `_LL_PAYLOAD` / `GGML_CUDA_P2P_ALLGATHER` | 176 MiB / 80 | — | тюнинг P2P allreduce (allreduce-p2p.cu) |

---

## 6. Статус гейтов (2026-11-29)

| Гейт | Статус | Что ждёт / что пройдено |
|---|---|---|
| G00 baseline | `[ ]` отложен/заменён (T23) | [x] не ставится, прогоны не делать (свой пайплайн HUMAN позже) |
| G01 сборка L0 | `[x]` PASS | build_log3 0 ошибок + runtime layer OK |
| G02 L1 rollback | `[x]` PASS | сборка 40 @bda972e + ACCEPT в логе; «бит-в-бит = baseline» сгорел с G00 |
| G03 spec A/B | `[ ]` ждёт | `--spec-type draft-mtp --spec-draft-n-max 3`: ids DECODE=1 == =0; ускорение на ≥46k |
| G04 kvu | `[ ]` ждёт | `-kvu -np 4`: ids ON==OFF (1GPU + TP2); `-kvu`×draft-mtp accept>0. СБОРКА ✓; TP2 разблокирован |
| G05 parity | `[ ]` 2/4 | СБОРКА ✓, standalone 16/16 bit-exact ✓; ждёт: IQ_PARITY=1 → nbad=0 + sentinel retrieval |
| G06 GDN | `[ ]` ждёт | bit-exact 0/16384 ✓ (HUMAN-nvcc); ждёт A/B CHUNK=1 == =0 (qwen35, prompt_22k, greedy, ctx<30k) |
| G07 vision | `[ ]` ждёт | image request под draft-mtp → 200 + описание; acceptance на тексте не упал |
| G08 TP2 | `[x]` PASS | tensor OK: 1239 t/s prefill @22k, tg 58–80, acceptance 0.524; NCCL-краш не повторился (P2P) |
| G09 финал | `[ ]` ждёт | run.sh 23/23 + maskmd 8/8; determinism 554/22k/174k = два прогона порт-сборки (self-consistency); TP2 perf; production-env в INI |
| G10 slot-ckpt | `[ ]` новый (2026-11-29) | сборка + save/restore с .ckpt: CRC-ошибка при порче, restore без sidecar = сток |

**Блокер**: B01 — **DONE** (NCCL 2.32.6+cuda13.5 без sm_70 → нативный P2P-путь, G08 PASS).

---

## 7. Что НЕ переносится и почему

| Компонент | Источник | Почему не переносится |
|---|---|---|
| XQA decode kernel (3490 LOC) | 1Cat-vLLM | В sm70-attn тоже не перенесён: наш D256 TC-decode покрывает w≥2; выигрыши XQA — в vLLM-scheduling. **T25 [HUMAN] — обсудить позже** |
| TurboQuant / FP8 KV / paged layout | 1Cat-vLLM | Приватные форматы + vLLM-инфра, непереносимы на уровне kernel; несовместимы с KV llama.cpp и D256-ядрами. **T25 [HUMAN]** |
| flash_qla (GDN linear attn) | 1Cat-vLLM | Профилирован в форке: без измеримого gain (архив — отрицательный результат) |
| Код T18 (spec-фиксы #27408) | форк | Покрыт стоком v1.1.0 (аудит T17, D3) — переносить нечего |
| TP_TIMING-проба (`0381c1e18`) | форк | Отладочный env, не в скоупе T19/T20 |
| sm70gui, bench/, debug/A-B-скрипты, micro-тесты, парсеры, .ps1/.bat | форк | Решение HUMAN: свой пайплайн проверки позже; старые тесты = референс |
| `fastmtp.patch` (d2t draft-vocab trim) | форк (не применён) | Решение D2: только улучшения форка |
| baseline/ (G00) | — | Удалён в T23; G00 заменён self-consistency (G09) |

**Заново добавлено 2026-11-29**: T24 (slot-ckpt — порт), T25 (решение по XQA/FP8/paged).

---

## 8. Интеграционные точки (для будущего rebase на новый релиз)

Тезис «обновлять придётся только fattn.cu» **неверен** — точек 10 (указаны строки/объёмы на 2026-11-29):

| # | Файл | Что |
|---|---|---|
| 1 | `ggml/src/ggml-cuda/fattn.cu` | 5 точек: externs, enum(500), predicate, alloc_size, switch+case, dumper |
| 2 | `ggml/src/ggml-cuda/convert.cu` | dequant-dispatch (+28) |
| 3 | `ggml/src/ggml-cuda/ggml-cuda.cu` | skinny 11 блоков (+269) + P2P-проводка (+16) |
| 4 | `ggml/src/ggml-cuda/common.cuh` | член `q8_skinny_idle_scans` (4 строки) |
| 5 | `ggml/src/ggml-cuda/gated_delta_net.cu` | GDN-хуки (include/Prologue/dispatch) |
| 6 | `ggml/src/ggml-cuda/CMakeLists.txt` | регистрация *.cu + OBJECT-таргет `ggml-cuda-gdnchunk` |
| 7 | `ggml/src/ggml-backend-meta.cpp` | step-prof хуки (+25) |
| 8 | `src/llama-context.cpp` | ctx-проба step-prof |
| 9 | `src/llama-kv-cache.cpp` | KV_OCC (+13) |
| 10 | `tools/server/server.cpp` | MULTI_SEQ (+52) |

Новые файлы (fattn-sm70-*, dequant-sm70, skinny-*, allreduce-p2p, gdn-chunk-sm70+dir, sm70-vendor,
ggml-step-prof.h ×2, verify/, docs/) в rebase не конфликтуют.
**Важно**: в DST нет upstream-истории (squash `29c71bd`, E12) — аудит апстрима = grep-маркеры кода.

---

## 9. Известные проблемы и оговорки

1. **NCCL на V100** (B01, DONE): системный NCCL 2.32.6+cuda13.5 без sm_70 → tensor-краш в стоковом
   пути. Обойдено нативным P2P (T20a); `ncclCommInitAll` на старте безвреден. Если когда-то нужен
   сам NCCL на V100 — поставить nvidia-nccl-cu12 (проверка: `cuobjdump --list-elf | grep sm_70`).
2. **FA в tensor-режиме**: авто-выключается (v1.1.0: FA over K/V rows → Meta()); D256-ядро работает.
   Референс форка 1558–1612 t/s против наших 1239–1336 t/s @22k — сравнить при равных условиях (с FA).
3. **LD_LIBRARY_PATH-ловушка**: запускать DST-бинарники только с `LD_LIBRARY_PATH=$DST/build/bin`
   (в ином случае в пути могут оказаться библиотеки форка — тихо гоняется чужой код).
4. **Ложный PASS G06**: llama-cli REPL пишет в TTY, минуя redirect → использовать llama-completion
   + guard `[ -s file ]` (зафиксировано в verify/gdn_chunk_ab.sh).
5. **G00/baseline**: сток-сборка build-sm70 в DST отсутствует (снесена пересборками); сток-эталон
   runtime = порт-сборка со ВСЕМИ env off; истинный сток = сборка дерева на `29c71bd`.
6. **INI-пресеты** (llama-models_{layer,tensor}_x2*.ini) лежат вне репо (корень DEV_llama) —
   production-env для router-режима зафиксировать при G09 (MULTI_SEQ не задавать вручную).

---

## 10. Ключевые решения

| # | Решение | Дата |
|---|---|---|
| D1 | Модель всех гейтов: Qwen3.8-27B-UD-Q4_K_XL + MTP draft (17.6 GB + 1.37 GB) | 2026-11-29 |
| D2 | fastmtp.patch — не в порт | 2026-11-29 |
| D3 | Layer 6: T17-аудит → T18 SKIPPED при подтверждении; G07 остаётся | 2026-11-29 |
| D4 | Сборка/конфигурация/сервер — только HUMAN (RUN_TENSOR_0..3); агент — grep/ls/diff/copy | 2026-11-29 |
| D5 | Удалить origin/porting-sm70-to-v1.1.0-99dd1 — выполнено | 2026-11-29 |
| D6 | Errata E1–E12 — в документы коммитом P1 (95c2296) до ветки — выполнено | 2026-11-29 |
| D7 | G00/baseline — отложен, [x] не ставится; T23 удалил baseline/; G09 = self-consistency | 2026-11-29 |
| D8 | Скоуп verify: «НУЖЕН + ПОЛЕЗЕН + docs», без bench/debug/micro/gui | 2026-11-29 |
| D9 | **slot-ckpt — ПОРТИРОВАТЬ** (T24 [AGENT] + G10 [HUMAN]) | 2026-11-29 |
| D10 | XQA / TurboQuant-FP8 / paged — **T25 [HUMAN], обсудить позже**; дефолт = не портить | 2026-11-29 |
| D11 | Тесты G03–G07 + G09 — HUMAN позже (свой пайплайн) | 2026-11-29 |

---

## 11. Коммиты (задача → хэш $DST)

Только «sm70-port: Txx»-коммиты (HUMAN-логи/попытки tensor-режима в таблицу не включены):

| Задача | Коммит | Задача | Коммит |
|---|---|---|---|
| P1 errata (база ветки) | `95c2296` | T10 аудит -kvu | `b887c0d` |
| T01 attention-ядра (4 cp) | `9ce80ac` | T11 KV_OCC | `a54ea9b` |
| T02 dequant+skinny (9 cp) | `9342983` | T12 MULTI_SEQ | `16c915e` |
| T03 allreduce+GDN+vendor | `0eb26f0` | T13 dequant-dispatch | `b1c5101` |
| T04 CMakeLists | `9b5fab0` | T14 skinny-хуки | `a1521da` |
| T04a common.cuh член | `1560234` | T15 GDN-разведка | `c0695ff` |
| T05 externs+enum | `efc6f6b` | T16 GDN-хуки | `6ac0c58` |
| T06 predicate+selector | `25b07f4` | T17 аудит #27408 | `329db7d` |
| T07 alloc+dispatch+dumper | `0dfba67` | (T18 — SKIPPED, кода нет) | — |
| T08 контроль дрейфа 33/33 | `3eac6bc` | T19 step profiler | `43b6387` |
| T09 аудит ubatch | `37fe434` | T20 AR-константы+ctx-проба | `59bbe5f` |
| | | T20a P2P-проводка | `6ee27a2` |
| | | T21 verify+docs+README | `62d6ec4` |
| | | T22 kvu_gate Linux | `3d7abc9` |
| | | T23 baseline/ удаление | `ea1c91c` |

Гейты HUMAN (сборки/логи): G01 `a57e563`+`d8a861b`, G02 `ef23e56`, G04 `31c86d8`, G05 `d0e9d4d`,
G06 `0ca9dcc`/`b27876b`/`35d88af`, G08 `1157b76`+`e49f7de`, G01+G02→[x] `23e5e19`.
B01: root-cause `2276bdd`, разрешение — в G08.
