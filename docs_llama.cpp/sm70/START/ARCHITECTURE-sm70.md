# ARCHITECTURE-sm70.md — АРХИТЕКТУРА: порт sm70-attn (V100 / SM 7.0) в llama.cpp v1.1.0

> **Файл истины: «как работает проект».** Сюда смотреть, чтобы: (1) ознакомиться с особенностями
> проекта, (2) добавить новую фичу, (3) фиксить баги.
> Задачи/гейты — [SPEC-sm70.md](SPEC-sm70.md) · реестр блоков — [BLOCKS-sm70.md](BLOCKS-sm70.md) ·
> история/коммиты — [CHANGELOG-sm70.md](../HISTORY/CHANGELOG-sm70.md) · цикл агента — [RALPH-LOOP.md](RALPH-LOOP.md) ·
> процесс (архив) — [JOURNAL-sm70.md](../HISTORY/JOURNAL-sm70.md) · блокеры — [BLOCKED.md](../HISTORY/BLOCKED.md).

---

## 1. В двух абзацах

Порт переносит оптимизации для **Tesla V100 (SM 7.0 / Volta)** из форка `7dir/sm70-attn`
(форк-база upstream `25ae3a9b3`, первый форк-коммит `88f0c3fb2`) в чистое дерево
**llama.cpp v1.1.0** (ветка `sm70-port`, upstream-история в DST squashed в `29c71bd`, tag `b1`).
Merge невозможен (расхождение ~933 коммитов, дрейф fattn.cu / gated_delta_net.cu / speculative.cpp)
→ стратегия: **новые файлы копируются дословно, хуки применяются вручную hunk-by-hunk, каждый
компонент за env-переменной** (`LLAMA_SM70_D256=0` → бит-в-бит сток — подтверждено A/B в G02).

Целевая модель: **Qwen3.8-27B** (архитектура qwen3_5: head_dim=256, GQA 6:1, 16 full-attention
слоёв + 48 GDN-слоёв, MTP-1 слой) — именно под неё все ядра. Стенд: 2× V100-SXM2-16GB,
NVLink **NV6**, CUDA 12.9, Linux. Сборку/сервер запускает **HUMAN** (RUN_TENSOR_0..3).

---

## 2. Раскладка файлов (где что лежит)

```
ggml/src/ggml-cuda/
├── fattn-sm70-d256.cu                  ← Блок A: D256 prefill (Split-D + SplitKV3) + TC decode
├── fattn-sm70-d256-kernel.cuh          ←   CuTe/FA2-тилы ядра (md5-guard verify/run.sh: 38ffd5fd…)
├── fattn-sm70-d256-decode.cuh          ←   TC-decode launcher (w≥2, q4_0 in-kernel, splits)
├── fattn-sm70-d256-maskmd.cuh          ←   MaskMD-вариант (non-causal окна)
├── fattn.cu                            ←   ХУКИ: enum(500) + predicate + alloc_size + switch + dumper
├── dequant-sm70.cuh                    ← Блок B: sm70-ядра iq3_s/iq3_xxs/iq4_xs (+фикс &0xF)
├── convert.cu                          ←   ХУК: dequant-dispatch за LLAMA_SM70_DEQUANT_FAST
├── {iq,q4k,q8}-skinny.{cu,cuh}         ← Блок B: skinny small-M GEMM (из llama.cpp-v100, MIT)
├── q-skinny-common.cuh · LICENSE.v100-skinny
├── ggml-cuda.cu                        ←   ХУКИ: skinny (11 блоков) + P2P-allreduce-проводка
├── common.cuh                          ←   ХУК: член q8_skinny_idle_scans
├── allreduce-p2p.{cu,cuh}              ← Блок D: one-shot P2P allreduce (176 MiB / 80 blocks)
├── gdn-chunk-sm70.{cu,cuh}             ← Блок C: GDN chunked prefill
├── gdn-chunk-sm70/                     ←   tilelang-headers + LICENSE-tilelang (MIT, 4-я лицензия)
├── gated_delta_net.cu                  ←   ХУКИ: include + Prologue-аргумент + chunk-dispatch
├── sm70-vendor/{cute,cutlass,flash}    ← vendored CuTe/CUTLASS (Apache-2.0) + FA2 (BSD-3)
└── CMakeLists.txt                      ← регистрация *.cu + OBJECT-таргет ggml-cuda-gdnchunk

ggml/src/ggml-step-prof.h, ggml/src/ggml-cuda/step-prof.h   ← Блок D: step profiler
ggml/src/ggml-backend-meta.cpp                                ← Блок D: prof-хуки (+25)
src/llama-context.cpp                                       ← Блок D: ctx-проба decode
src/llama-kv-cache.cpp                                      ← Блок E: KV_OCC probe (+13)
tools/server/server.cpp                                     ← Блок E: auto MULTI_SEQ (+52)
tools/server/server-context.cpp                             ← Блок H: slot-ckpt (T24 — в работе)
verify/ (5) · docs/sm70-*.md (6) · README-sm70.md           ← Блок G: tooling/доки
```

---

## 3. Диаграмма 1 — СТОК v1.1.0 (без наших изменений)

```mermaid
flowchart TD
  REQ(["запрос: prefill → decode (сток)"]) --> SS

  subgraph SRV["llama-server (сток v1.1.0)"]
    SS["slot_sched (#32154) · slot save/restore: --slot-save-path<br/>inline-чекапоинты 'SCKP' (:2804/:2840) · -kvu unified pool — уже сток"]
  end

  subgraph MEM["память KV"]
    KV["llama-kv-cells (cell-based)<br/>q4_0 / q8_0 / f16 KV"]
  end

  subgraph ATT["внимание — ggml-cuda/fattn.cu"]
    SEL["ggml_cuda_get_best_fattn_kernel():<br/>NONE / VEC(100) / TILE(200) / MMA_F16(400)"]
    FA["стоковые FA-ядра (q4_0/q8_0 KV)<br/>⚠ head_dim=256 на sm_70 — медленный путь"]
    SEL --> FA
  end

  subgraph GDN["линейное внимание — gated_delta_net.cu (слои GDN)"]
    GR["replay (#31669) · MMA-путь — только GA10X+/Ada/BW<br/>→ V100 cc700: gdn_path::ar (рекуррентное, без chunking)"]
  end

  subgraph DQ["dequant — convert.cu"]
    DQK["iq3_s / iq3_xxs / iq4_xs — стоковые ядра"]
  end

  subgraph TP["TP2: -sm tensor"]
    AR["allreduce → NCCL (Linux)<br/>⚠ V100 + NCCL 2.32.6+cuda13.5 (без sm_70) → краш B01"]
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

**Вывод**: «управляющее» уже есть в стоке (kvu, cell-KV, slot save/restore, spec + mtmd-фикс,
GDN replay). На V100 болит: (1) head_dim=256 — медленный путь, (2) TP2 — NCCL без sm_70,
(3) GDN prefill без chunking, (4) small-M GEMM/dequant без Volta-оптимизаций.

## 4. Диаграмма 2 — ПОРТ (с нашими улучшениями, по блокам)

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
    B2b["SKINNY=2: small-M GEMM (+8.7% decode @174k)<br/>IQ_SKINNY=1: IQ-repack (+4% prefill)<br/>🔒 lazy LUT / internal linkage (be5db6f02) — НЕ 'чистить'"]
  end

  subgraph B3["Блок C — GDN · T15/T16 · LLAMA_SM70_GDN_CHUNK=1 (default ON)"]
    C1["chunked prefill (gdn-chunk-sm70.cu) + replay/MMA-гварды<br/>PROLOGUE=0: l2norm-fusion (bit-exact, gain 0 → off)"]
  end

  subgraph B4["Блок D — TP2 · T20/T20a · без env (автомат)"]
    D1["one-shot P2P allreduce: 176 MiB / 80 блоков,<br/>__threadfence, local-source staging (968e69a6d)<br/>мелкие F32 → NVLink БЕЗ NCCL → B01 обходится"]
    D2["STEP_PROF=1: round/subgraph wall-ledger"]
  end

  subgraph B5["Блок E — server/KV · T10–T12"]
    E1["-kvu — стоковый флаг (аудит T10: семантика = форку)<br/>auto MULTI_SEQ=1 при unified && np>1 (T12)<br/>KV_OCC: debug-проба фрагментации KV (T11)"]
  end

  subgraph B6["Блок F — spec-декод · T17/T18"]
    F1["КОДА НЕТ: #27408 (mtmd × dflash) уже в стоке v1.1.0<br/>→ T18 SKIPPED (D3); G07 = runtime-подтверждение"]
  end

  subgraph B8["Блок H — slot-ckpt · T24 (в работе)"]
    H1["sidecar <file>.ckpt (CRC-32 per-blob) поверх стокового<br/>slot save/restore ('SCKP'); форк e6ad13802"]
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

**Rollback**: все env off → бит-в-бит сток. P2P allreduce не env-gated: включается сам при
наличии P2P и мелких сообщениях; NCCL остаётся fallback.

---

## 5. Компоненты по блокам (кратко; детали — CHANGELOG §1, BLOCKS-sm70.md)

| Блок | Что | Env (ключевые) | Статус 2026-11-29 |
|---|---|---|---|
| A | D256 attention: prefill Split-D+SplitKV3, TC decode w≥2, dumper | `LLAMA_SM70_D256=1` (+DECODE/DEC_Q4/SPLITS/…) | ✅ G01/G02 PASS; G03 ждёт (spec A/B) |
| B | skinny small-M GEMM + sm70 dequant (iq3_s/iq3_xxs/iq4_xs) | `DEQUANT_FAST=1` (ON), `SKINNY=2`, `IQ_SKINNY=1` | ✅ G05 2/4 (standalone 16/16 bit-exact); runtime ждёт |
| C | GDN chunked prefill + prologue fusion | `GDN_CHUNK=1` (ON), `GDN_PROLOGUE=0` | ✅ bit-exact 0/16384; G06 A/B ждёт |
| D | P2P allreduce (176 MiB/80 bl) + step profiler | автомат / `STEP_PROF=1` | ✅ G08 PASS (1239 t/s, без NCCL) |
| E | -kvu (сток) + auto MULTI_SEQ + KV_OCC | auto / `KV_OCC=1` (debug) | ✅ сборка; G04 runtime ждёт |
| F | spec-фиксы #27408 | — (кода нет: покрыто стоком) | ✅ T17 аудит → T18 SKIPPED; G07 ждёт |
| G | verify/ + docs + README | — | ✅ (скоуп HUMAN: без bench/debug/gui) |
| H | slot-ckpt sidecar (CRC-32) | — (без env, как в форке) | ⏳ T24 [AGENT] → G10 [HUMAN] |

---

## 6. Env-переменные (полная таблица, по коду $DST)

| Переменная | Дефолт | Вкл. | Что делает |
|---|---|---|---|
| `LLAMA_SM70_D256` | `0` | `1` | **Главный гейт**: D256 attention. `0` = бит-в-бит сток |
| `LLAMA_SM70_D256_DECODE` | `0` | `1` | TC decode для spec-verify ширин w≥2 |
| `LLAMA_SM70_D256_DEC_Q4` | `0` | `1` | q4_0 in-kernel reads в decode |
| `LLAMA_SM70_D256_Q4_DIRECT` | `0` | `1` | q4_0 in-kernel (prefill; −4% prefill, −VRAM f16-mirror) |
| `LLAMA_SM70_D256_Q8_DIRECT` | `0` | `1` | q8_0 K/V raw blocks (−VRAM, −9% скорости) |
| `LLAMA_SM70_D256_SPLITS` | `0` (auto) | `>0` | адаптивные KV-splits: `kv_len/920`, cap 48 |
| `LLAMA_SM70_SPLITKV3_MIN_KV` | `2048` | — | порог SplitKV3 |
| `LLAMA_SM70_D256_DEC_WMAX` | `8` | — | max-ширина TC-decode; server auto-raise до min(np×(1+drafts), 8) |
| `LLAMA_SM70_D256_MULTI_SEQ` | auto | `1` | server сам (unified && np>1); `!=1` → принудительно D256=0 |
| `LLAMA_SM70_D256_DEBUG` | `0` | `1` | ACCEPT/REJECT в лог |
| `LLAMA_SM70_DEQUANT_FAST` | `1` | `0` | sm70 dequant iq3_s/iq3_xxs/iq4_xs (bit-exact vs сток) |
| `LLAMA_SM70_IQ_PARITY` | `0` | `1` | debug: side-buffer vs сток (nbad) |
| `LLAMA_SM70_SKINNY` | `0` | `2` | skinny small-M GEMM (+8.7% decode @174k; +3.8 GB/card) |
| `LLAMA_SM70_IQ_SKINNY` | `0` | `1` | IQ-repack (+4% prefill; только при SKINNY≠0) |
| `LLAMA_SM70_SKINNY_DEBUG_STOCK` | `0` | `1` | debug: форс сток-пути skinny |
| `LLAMA_SM70_GDN_CHUNK` | `1` | `0` | GDN chunked prefill |
| `LLAMA_SM70_GDN_PROLOGUE` | `0` | `1` | l2norm-fusion (bit-exact, gain 0) |
| `LLAMA_SM70_GDN_PROLOGUE_DBG` / `_NOCACHE` | `0` | `1` | debug пролога |
| `LLAMA_SM70_STEP_PROF` | `0` | `1` | P0 step profiler (round/subgraph) |
| `LLAMA_SM70_KV_OCC` | `0` | `1` | debug: KV-фрагментация (get_n_kv) |
| `SM70_DUMP` / `SM70_DUMP_KV` | off | on | capture входов/выходов ядра |
| `GGML_CUDA_P2P_AR_MAX_BYTES` / `_NBLOCKS` / `_LL_MAX_BYTES` / `_LL_PAYLOAD` / `GGML_CUDA_P2P_ALLGATHER` | 176 MiB / 80 | — | тюнинг P2P allreduce |

---

## 7. Интеграционные точки (для rebase на новый релиз / при конфликтах)

Точек **10** (тезис «обновлять только fattn.cu» неверен). Новые файлы (fattn-sm70-*, skinny,
allreduce-p2p, gdn-chunk-sm70, vendor, step-prof.h ×2, verify/, docs/) в rebase не конфликтуют:

| # | Файл | Что |
|---|---|---|
| 1 | `ggml-cuda/fattn.cu` | 5 точек: externs, enum(500), predicate, alloc_size, switch+case, dumper |
| 2 | `ggml-cuda/convert.cu` | dequant-dispatch (+28) |
| 3 | `ggml-cuda/ggml-cuda.cu` | skinny 11 блоков (+269) + P2P-проводка (+16) |
| 4 | `ggml-cuda/common.cuh` | член `q8_skinny_idle_scans` (4 строки) |
| 5 | `ggml-cuda/gated_delta_net.cu` | GDN-хуки (include/Prologue/dispatch) |
| 6 | `ggml-cuda/CMakeLists.txt` | регистрация + OBJECT-таргет `ggml-cuda-gdnchunk` |
| 7 | `ggml/src/ggml-backend-meta.cpp` | step-prof хуки (+25) |
| 8 | `src/llama-context.cpp` | ctx-проба step-prof |
| 9 | `src/llama-kv-cache.cpp` | KV_OCC (+13) |
| 10 | `tools/server/server.cpp` | MULTI_SEQ (+52) |

⚠ В DST нет upstream-истории (squash `29c71bd`, errata E12) — **аудит апстрима = grep-маркеры
кода + diff против $SRC**, `git log` по upstream-файлам не работает.

---

## 8. КАК добавить фичу / ЗАФИКСИТЬ баг (алгоритм)

**0. Определить блок** по [BLOCKS-sm70.md](BLOCKS-sm70.md) §2 («симптом → блок»).
**1. Прочитать** файлы блока (п.2 этого файла) + хвост JOURNAL (был ли похожий случай) +
`docs/sm70-*.md` (деп-дивы: d256-prefill-limit, decode-tc-port-plan, determinism-findings,
gdn-prologue-fusion, kvu-mask-driven, perf-inventory).
**2. Проверить upstream**: возможно, в v1.1.0 уже есть (grep-маркеры, E12). Пример: #27408 —
покрыт сток (T17), переносить не пришлось.
**3. Правило env-gated**: новая оптимизация — только за переменной `LLAMA_SM70_*`,
дефолт = поведение, не ломающее сток (или ON только если bit-exact). `D256=0` обязан
оставаться бит-в-бит стоком.
**4. Минимальный дифф**: не заменять файлы целиком (дрейф v1.1.0!), hunk-by-hunk; не
реформатировать чужой код; в комментариях — хэши форка-источника (сверять по коду, E11).
**5. Локи не трогать**: LUT iq3_s — internal linkage + lazy init (`be5db6f02`/`6cb842973`) —
«не чистить таблицы»; md5-guard ядра в `verify/run.sh` (38ffd5fd…) — если правите
`fattn-sm70-d256-kernel.cu`, re-pin.
**6. Проверка**: cheap-проверка (grep/ls/diff) сразу; runtime — только HUMAN (сборка/сервер).
**7. Фиксация**: [x] в SPEC → 3–5 строк в JOURNAL → коммит `sm70-port: Txx — кратко` →
обновить CHANGELOG (коммит+файлы) и этот файл (если изменилась архитектура).
**8. Новая фича = новая задача**: вписать Txx [AGENT] в SPEC (формат как у T24) + гейт Gxx [HUMAN]
+ пометку в BLOCKS и здесь.

**Питфолы (попадались в этом проекте):**
- **Положение блока и точные типы (T24, 2 ошибки сборки)**: при переносе self-contained-блока
  сверять не только ссылки, но и: (1) ПЕРЕД/ПОСЛЕ — точка вставки ПОСЛЕ всех типов, на которые блок
  ссылается (в форке struct server_slot L261 раньше блока L860+; в v1.1.0 struct на L585 — вставка
  у верха дала `'server_slot' does not name a type`); (2) ТОЧНЫЙ ТИП членов (включая const и
  шаблонные аргументы) — upstream менял хранилище: форк `list<common_prompt_checkpoint>` → v1.1.0
  `list<shared_ptr<const common_prompt_checkpoint>>` (server-slot-sched.h:25, struct server_prompt,
  НЕ server_tokens) — первая адаптация учла shared_ptr, но не const → ошибка на restore-хуке.
  Правило: для каждого типа/члена блока сверять в DST (а) где объявлен, (б) точный тип,
  (в) где определён (header vs .cpp).
- **LD_LIBRARY_PATH-ловушка**: запускать $DST-бинарники только с `LD_LIBRARY_PATH=$DST/build/bin`
  (иначе тихо гоняются библиотеки форка из пути).
- **Ложный PASS A/B**: llama-cli REPL пишет в TTY, минуя redirect → `llama-completion` +
  guard `[ -s file ]` (урок G06, зафиксирован в `verify/gdn_chunk_ab.sh`).
- **CRLF**: части хуков переносились с EOL=CRLF как в форке (T14); editorconfig-checker на
  master споткнётся — секции в `.editorconfig` (решение HUMAN при merge).
- **NCCL на V100** (B01): системный NCCL без sm_70 → tensor-краш в стоковом пути; наш P2P-путь
  его обходит. Если нужен сам NCCL — nvidia-nccl-cu12 (`cuobjdump --list-elf | grep sm_70`).
- **FA в tensor-режиме**: авто-выключается (v1.1.0, layers→Meta()); D256 работает.
- **False-positive «всё перенесли»**: сверку делать ПО ФАЙЛАМ (не по git-методам): см.
  CHANGELOG (сверка с внешним 4-блочным планом: 3 находки — T24, T25, CI).

---

## 9. Провенанс: откуда компоненты в sm70-attn (и что НЕ перенесено)

| Источник | Компонент | Статус в порте |
|---|---|---|
| **1CatAI/1Cat-vLLM** | Split-D N32 D256 prefill + SplitKV3 (edge-fix row_max −1e30) | ✅ Блок A |
| 1Cat-vLLM | XQA decode kernel (3490 LOC) | ❌ не в форке и не в порте: TC-decode покрывает w≥2, выигрыши — в vLLM-scheduling (**T25**) |
| 1Cat-vLLM | TurboQuant / FP8 KV / paged layout | ❌ приватные форматы + vLLM-инфра, непереносимы (**T25**) |
| 1Cat-vLLM | flash_qla (GDN) | ⚠ профилирован в форке: gain 0 → архив |
| **zhinianqin/flash-attention-v100** (BSD-3) | FA2 base layer | ✅ vendor `sm70-vendor/flash` |
| **llama.cpp-v100 v100-1.1.1** (MIT) | skinny small-M GEMM + IQ repack + GDN chunks | ✅ Блоки B/C (`LICENSE.v100-skinny`) |
| **WyvernTKC/llama.cpp-4xV100** (MIT) | one-shot P2P allreduce + 4 фикса (627961dc0/597028032/4463259d1/17cc119fc) | ✅ Блок D |
| **NVIDIA/cutlass** (Apache-2.0) | CuTe/CUTLASS headers | ✅ vendor |
| Оригинальные фиксы форка | context-contamination (K/V strides), mtmd #27408 (в стоке — T17), IQ3_S zero-weights (`be5db6f02`), 2× nondeterminism (`ac3c27910`/`315dbb08e`), TP2 AR-window | ✅ все на месте (сверены T08/T13/T14/T20) |

**Не переносится (решения HUMAN)**: sm70gui, bench/, debug/A-B-скрипты, micro-тесты, парсеры,
.ps1/.bat (референс = форк); `fastmtp.patch` (D2); baseline/ (T23 → self-consistency).
Полный список с причинами — CHANGELOG-sm70.md §4.

---

## 10. Known issues (сводка на 2026-11-29)

1. NCCL без sm_70 на V100 (B01, DONE) — обходится P2P; `ncclCommInitAll` безвреден.
2. FA auto-off в tensor-режиме (v1.1.0); референс форка 1558–1612 t/s vs наши 1239–1336 @22k —
   сравнить при равных условиях (с FA).
3. G00/baseline: сток-сборка build-sm70 в DST отсутствует; сток-эталон runtime = порт со ВСЕМИ
   env off; истинный сток = сборка дерева на `29c71bd`.
4. INI-пресеты (llama-models_*.ini) лежат вне репо (корень DEV_llama) — production-env
   зафиксировать при G09 (MULTI_SEQ не задавать вручную).
