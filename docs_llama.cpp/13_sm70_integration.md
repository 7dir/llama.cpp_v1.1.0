# 13 — Порт sm70: V100 (sm_70) в llama.cpp v1.1.0 (интеграционный дайджест)

> **Что это.** Дайджест проекта «sm70» — оптимизаций под **Tesla V100 (SM 7.0 / Volta)**,
> перенесённых из форка `7dir/sm70-attn` в чистое дерево **llama.cpp v1.1.0**.
> Документ-мост: из него видно, как sm70-код встраивается в стоковую архитектуру
> (docs 01–12), где что лежит, что уже сделано, что осталось и как работать дальше.
>
> **Источник:** полная документация проекта — папка `sm70/` рядом с этим файлом
> (5 файлов истины в `sm70/START/`, деп-дивы в `sm70/DEEP-DIVES/`, история в
> `sm70/HISTORY/`, референсы форка в `sm70/REFERENCE-FORK/`). Этот документ —
> выжимка «главное», не замена. Статус проверен по коду $DST (spot-check) 2026-12-04.

---

## 1. В двух абзацах

Сток v1.1.0 **не имеет tensor-core пути flash-attention для sm_70**: head_dim=256
на V100 идёт по медленному SIMD-пути, TP2 падает (NCCL без sm_70), GDN prefill
без chunking, small-M GEMM/dequant без Volta-оптимизаций. Порт закрывает все
четыре точки и при этом **каждое поведение env-gated**: `LLAMA_SM70_D256=0`
(все env off) даёт **бит-в-бит сток** (подтверждено A/B, гейт G02 PASS).

Порт не merge, а **копирование новых файлов дословно + ручные хуки hunk-by-hunk**
(расхождение историй ~933 коммитов делает merge невозможным). Интеграционные
точки в стоке — ровно 10 файлов (§4). Целевая модель, под которую писались ядра:
**Qwen3.8-27B** (qwen3_5: head_dim=256, GQA 6:1, 16 full-attn + 48 GDN-слоёв,
MTP). Стенд: 2× V100-SXM2 (NVLink NV6), CUDA 12.9, Linux.

**Связь с нашими docs:** sm70 трогает только то, что описано в
05 (ggml-cuda/fattn), 06 (llama-context), 07 (llama-kv-cache), 11 (server) —
и не меняет публичного API. Подробности по каждому блоку — в §13 (кросс-ссылки).

---

## 2. Где лежит код и документация (проверено 2026-12-04)

| Путь | Что | Состояние 2026-12-04 |
|---|---|---|
| `/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git` (**$DST**) | дерево v1.1.0 + порт, ветка `sm70-port` | **жив**: все sm70-файлы и `verify/` на месте, `build/bin` собран; последние коммиты — T24 fix#2 (`b95d745`), T26 (`b0eb5ef`), чистка доков (`62dc47a`) |
| `7dir__sm70-attn_mirror.git` (**$SRC**): обновлённое зеркало автора sm70-attn, main @ `ae5af75c4` | форк-источник | **актуальный источник сверок**: все сверки «против $SRC» — по mirror; прежние `7dir__sm70-attn.git` и `7dir__sm70-attn.git_BAD` — устарели, не использовать (хэш `0a83b8c66` из старых доков в mirror не резолвится) |
| `DEV_DOCs__7dir__llama.cpp_v1.1.0.git/MDs` (**$MDs**) | документация порта | **точная копия** нашей папки `docs_llama.cpp/sm70/` (diff -rq пуст); папка не git-репозиторий, содержит также launch-скрипты HUMAN |
| корень `DEV_llama/` | INI-пресеты `llama-models_{layer,tensor}_x2{,_DEV}.ini`, `build-sm70` (сток-сборка-эталон) | на месте |
| `docs_llama.cpp/sm70/` (эта папка) | копия $MDs внутри нашей серии | актуальна (2026-12-03) |

**Правило запуска (урок G06):** бинарники $DST запускать **только** с
`LD_LIBRARY_PATH=$DST/build/bin` — иначе в пути находятся .so форка и тихо
гоняется чужой код.

---

## 3. Состояние (на 2026-12-03/04)

**Код:** все [AGENT]-задачи T01–T24 + T26 закрыты (T18 SKIPPED по аудиту:
spec-фикс #27408 уже в стоке v1.1.0 — переносить нечего).

**Гейты** (ручные, за HUMAN — решение D11: тесты позже, свой пайплайн):

| Гейт | Статус | Суть |
|---|---|---|
| G00 baseline | закрыт (D7) | заменён self-consistency: два прогона порта |
| G01 сборка L0 | ✅ PASS | 0 ошибок, runtime layer OK |
| G02 rollback L1 | ✅ PASS | `D256=0` → бит-в-бит; `=1` → ACCEPT в логе |
| G03 spec A/B | ⏳ **никогда не гонялся** | ids `DECODE=1`==`=0`; ускорение decode ≥46k |
| G04 kvu | ⏳ | `-kvu -np 4`: ids ON==OFF (1GPU+TP2); ×draft-mtp accept>0 |
| G05 parity | ⏳ 2/4 | standalone 16/16 bit-exact есть; ждёт `IQ_PARITY=1` → nbad=0 + sentinel |
| G06 GDN | ⏳ | bit-exact пролога 0/16384 есть; ждёт A/B `GDN_CHUNK=1`==`=0` |
| G07 vision | ⏳ | image request под draft-mtp → 200 + описание |
| G08 TP2 | ✅ PASS | prefill 1239 t/s @22k, **без NCCL** (P2P) |
| G09 финал | ⏳ | run.sh 23/23 + maskmd 8/8 + determinism 554/22k/174k (1GPU+TP2) + perf |
| G10 slot-ckpt | ⏳ **следующий** | сборка + save/restore `.ckpt` (CRC-ошибка при порче, restore без sidecar = сток) |

**Блокеры:** B01 — **DONE** (NCCL 2.32.6+cuda13.5 без sm_70 → обходится
нативным P2P allreduce; детали в §8).

**Открытые задачи (приоритеты sm70):**
1. **G10** — HUMAN-сборка + прогон slot-ckpt (код готов, T24).
2. **T28** — `verify/sm70_verify.cu`: кейсы gqa=8/16 (prefill; опц. decode) —
   **перед** запуском моделей GLM-4-32B / Gemma3-27B / Qwen3.6-35B-A3B
   (harness сейчас хардкодит геометрию Qwen3.8-27B: hkv=4, heads_q=24, gqa=6, D=256).
3. **T27** — decode-TC гейт `(gqa_d==6 || gqa_d==8)` → `|| gqa_d == 16`
   (1 строка в `fattn-sm70-d256.cu`) + warning `n_head_kv % n_devices != 0`;
   prefill D256 уже принимает любой делимый ratio.
4. **T25 [HUMAN]** — XQA decode / TurboQuant+FP8 KV / paged layout:
   **дефолт = не портить** (TC-decode покрывает w≥2; FP8 KV несовместим с
   D256-прямым чтением q4_0; обсуждение — когда цифры G03/G09 покажут дефицит).
5. Отложенные G03–G07/G09 — свой пайплайн HUMAN.

---

## 4. Интеграционные точки в стоке (10 файлов)

Новые файлы (`fattn-sm70-*`, `*-skinny.*`, `allreduce-p2p.*`, `gdn-chunk-sm70*`,
`sm70-vendor/`, `ggml-step-prof.h` ×2, `verify/`) **в rebase не конфликтуют**.
Трогаются стоковые файлы:

| # | Файл (сток) | Что добавлено sm70 | Размер |
|---|---|---|---|
| 1 | `ggml-cuda/fattn.cu` | 5 точек: externs, enum `BEST_FATTN_KERNEL_SM70_D256=500`, predicate `sm70_d256_supported`, alloc_size-ветка, switch+case + dumper `SM70_DUMP` | ядро интеграции |
| 2 | `ggml-cuda/convert.cu` | dequant-dispatch iq3_s/iq3_xxs/iq4_xs за `DEQUANT_FAST` | +28 |
| 3 | `ggml-cuda/ggml-cuda.cu` | skinny 11 блоков (repack buffer-load + small-M mul_mat) + P2P-проводка (init/free/попытка до `try_allreduce`) | +269/+16 |
| 4 | `ggml-cuda/common.cuh` | член `q8_skinny_idle_scans` | 4 строки |
| 5 | `ggml-cuda/gated_delta_net.cu` | GDN-хуки: include, sizing-call, chunk-dispatch, prologue-аргумент | |
| 6 | `ggml-cuda/CMakeLists.txt` | регистрация .cu + OBJECT-таргет `ggml-cuda-gdnchunk` (sm_70-only, /Zc:__cplusplus) + include-dirs vendor | |
| 7 | `ggml/src/ggml-backend-meta.cpp` | step-prof хуки | +25 |
| 8 | `src/llama-context.cpp` | ctx-проба step-prof (decode) | |
| 9 | `src/llama-kv-cache.cpp` | KV_OCC debug-проба | +13 |
| 10 | `tools/server/server.cpp` | auto `MULTI_SEQ` (unified && np>1) + auto DEC_WMAX | +52 |

Плюс блок H: `tools/server/server-context.cpp` (+328, sidecar `.ckpt`),
`common/common.h` (+1), `common/arg.cpp` (+10, `--slot-save-checkpoints`).

**Золотое правило (ARCHITECTURE §8):** новая оптимизация — только за переменной
`LLAMA_SM70_*`; дефолт = не ломающее сток (ON только если bit-exact);
`D256=0` обязан оставаться бит-в-бит стоком. Минимальный дифф, hunk-by-hunk,
без реформатирования; в комментариях — хэши форка-источника (сверять **по коду**,
не по git: в $DST нет upstream-истории — squash `29c71bd`).

---

## 5. Диаграмма 1 — СТОК v1.1.0 (все env off; перенесённый код мёртв)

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
    AR["allreduce → NCCL<br/>на V100 — B01: краш (см. §8)"]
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
```

Вывод: «управляющее» уже есть в стоке (-kvu, cell-KV, slot save/restore,
spec + mtmd-фикс, GDN replay). На V100 болит именно вычислительное.

## 6. Диаграмма 2 — ПОРТ (env-gated ветки в тех же точках)

```mermaid
flowchart TB
  HTTP["HTTP / chat / slots"]
  subgraph SRV["llama-server"]
    SPP["server.cpp (блок E)<br/>auto MULTI_SEQ (unified && np>1)<br/>auto DEC_WMAX = min(np*(1+drafts), 8)"]
    SC["server-context.cpp<br/>SCKP inline (сток, не тронут)<br/>+ sidecar .ckpt (блок H, CRC-32)"]
    SP["common/speculative.cpp<br/>(не тронут: #27408 в стоке)"]
  end
  CTX["llama-context.cpp<br/>decode loop + step-prof-проба (блок D)"]
  KVC["llama-kv-cache.cpp<br/>KV + probe KV_OCC (блок E, debug)"]
  subgraph CUDA["ggml-cuda"]
    FAT["fattn.cu: селектор (блок A)<br/>sm70_d256_supported: cc==700 · D256=1<br/>causal · ne[1]≥256 · env!=0"]
    D256["fattn-sm70-d256.cu (блок A)<br/>prefill: Split-D + SplitKV3<br/>decode TC: w≥2 · dumper SM70_DUMP"]
    CONV["convert.cu (блок B)<br/>DEQUANT_FAST=1 → dequant-sm70.cuh<br/>iq3_s/iq3_xxs/iq4_xs bit-exact"]
    MM["ggml-cuda.cu (блоки B, D)<br/>SKINNY=2: small-M GEMM<br/>IQ_SKINNY=1: IQ-repack<br/>P2P: p2p_ar init/free"]
    GDN["gated_delta_net.cu (блок C)<br/>GDN_CHUNK=1 → gdn-chunk-sm70.cu<br/>GDN_PROLOGUE=0: l2norm-fusion"]
    AR["allreduce (блок D)<br/>1) P2P one-shot: 176 MiB / 80 blks<br/>2) NCCL — fallback (V100: не запускается)"]
  end
  META["ggml-backend-meta (блок D)<br/>STEP_PROF=1: round/subgraph ledger"]
  HTTP --> SPP
  SPP --> SP
  SC --> SP
  SP --> CTX
  CTX --> KVC
  CTX --> FAT
  FAT -- "D256=1 → kernel 500" --> D256
  CTX --> CONV
  CTX --> MM
  CTX --> GDN
  CTX --> AR
  CTX --> META
```

## 7. Диаграмма 3 — блоки ↔ задачи ↔ файлы ↔ гейты

```mermaid
flowchart TB
  subgraph A["БЛОК A — D256 attention (Split-D prefill + TC decode)"]
    A_T["T01 T05–T09 [x]"] --> A_F["fattn-sm70-d256.cu + {kernel,decode,maskmd}.cuh · хуки fattn.cu (5 точек)"]
  end
  subgraph B["БЛОК B — skinny small-M GEMM + sm70 dequant"]
    B_T["T02 T04a T13 T14 [x]"] --> B_F["dequant-sm70.cuh · convert.cu · {iq,q4k,q8}-skinny.* · ggml-cuda.cu (11 блоков)"]
  end
  subgraph C["БЛОК C — GDN chunked prefill + prologue"]
    C_T["T15 T16 [x]"] --> C_F["gdn-chunk-sm70.{cu,cuh} + dir · хуки gated_delta_net.cu"]
  end
  subgraph D["БЛОК D — TP2: P2P allreduce + step profiler"]
    D_T["T03(часть) T19 T20 T20a [x]"] --> D_F["allreduce-p2p.{cu,cuh} · ggml-cuda.cu · ggml-step-prof.h ×2 · meta · llama-context.cpp"]
  end
  subgraph E["БЛОК E — server/KV: -kvu + MULTI_SEQ + probe"]
    E_T["T10 T11 T12 [x]"] --> E_F["server.cpp (+52) · llama-kv-cache.cpp (+13)"]
  end
  subgraph F["БЛОК F — spec-декод (аудит, кода нет)"]
    F_T["T17 [x] · T18 [~] SKIPPED (D3)"] --> F_F["— (покрыт стоком v1.1.0)"]
  end
  subgraph G["БЛОК G — tooling/docs/verify"]
    G_T["T21 T22 T23 T26 [x]"] --> G_F["verify/ (5) · docs/sm70-*.md (6+2) · README-sm70.md"]
  end
  subgraph H["БЛОК H — slot-ckpt sidecar (CRC-32)"]
    H_T["T24 [x]"] --> H_F["server-context.cpp (+328) · common.h (+1) · arg.cpp (+10)"]
  end
  A --> G01["G01 ✅"] --> G02["G02 ✅"] --> G03["G03 ⏳"]
  B --> G05["G05 ⏳ 2/4"]
  C --> G06["G06 ⏳"]
  D --> G08["G08 ✅ (1239 t/s, без NCCL)"]
  E --> G04["G04 ⏳"]
  F --> G07["G07 ⏳"]
  G --> G09["G09 ⏳ финал"]
  H --> G10["G10 ⏳ следующий"]
  T2728["T27 T28 [ ] — новые модели (gqa 8/16)"] -.-> G09
  T25["T25 [HUMAN] ⏳ — XQA / FP8-KV / paged (дефолт: не портить)"] -.-> G09
```

**Опции (env) по блокам** — полная таблица 24 переменных: `sm70/START/ARCHITECTURE-sm70.md` §6.
Кратко: A: `D256/DECODE/DEC_Q4/SPLITS/DEC_WMAX/D256_DEBUG`; B: `DEQUANT_FAST/IQ_PARITY/SKINNY/IQ_SKINNY`;
C: `GDN_CHUNK/GDN_PROLOGUE`; D: `STEP_PROF/GGML_CUDA_P2P_AR_*`; E: `MULTI_SEQ/KV_OCC`; плюс `SM70_DUMP`.

## 8. Диаграмма 4 — слои порта (порядок переноса; для rebase — обратный)

```mermaid
flowchart LR
  L0["Layer 0: файлы+сборка<br/>(ядра, vendor, CMake)<br/>G01 ✅"] --> L1["Layer 1: роутинг fattn.cu<br/>G02 ✅"]
  L1 --> L2["Layer 2: TC decode<br/>G03 ⏳"]
  L2 --> L3["Layer 3: unified KV / server<br/>G04 ⏳"]
  L3 --> L4["Layer 4: skinny + dequant<br/>G05 ⏳ 2/4"]
  L4 --> L5["Layer 5: GDN<br/>G06 ⏳"]
  L5 --> L6["Layer 6: spec-фиксы — SKIPPED<br/>G07 ⏳"]
  L6 --> L7["Layer 7: TP2 / P2P / profiler<br/>G08 ✅"]
  L7 --> L8["Layer 8: tooling/docs<br/>G09 ⏳"]
  L8 --> L9["Layer 9: slot-ckpt<br/>T24 [x] → G10 ⏳"]
  L9 --> L10["Layer 10: docs-диаграммы<br/>T26 [x]"]
```

---

## 9. Что даёт порт (цифры; все измерены, таблица — sm70/REFERENCE-FORK/README-sm70.md)

**2×V100 TP2 (production, Qwen3.8-27B GSQ-RCO-IQ3_S-mtp, -c 229k, q4_0 KV, MTP-3):**

| prompt | prefill sm70 | prefill сток | gain | decode sm70 | decode сток |
|---:|---:|---:|---:|---:|---:|
| 22k | 1554 | 1404 | +10.7% | 72.8 | 66.8 |
| 46k | 1435 | 1210 | +18.6% | 53.3 | 77.6 |
| 100k | 1129 | 875 | +29.0% | 47.7 | 59.2 |
| 174k | **870** | 638 | **+36.2%** | **46.9** | 36.5 |

- Gain растёт с контекстом: attention = **61% wall @174k** (14% @22k).
- Decode-столбец **нельзя** сравнивать между промптами: MTP-acceptance зависит
  от текста (±15%); валидна только пара по одному промпту (+28.5% @174k).
- **TP2 vs 1 карта:** prefill +52% @22k, +49% @174k.
- **Concurrency-вариант:** skinny-копии весов (+5.9 GB/карту) скупают только
  prefill; без них на тех же 2 картах **4×256k слота** вместо 3 (decode без изменений).
- Kernel-ceiling (деп-дива `sm70-attn-d256-prefill-limit.md`): ядро на 38.7% пика
  V100; MMA и «клей» не перекрываются (133+225 мс). Потолок текущего набора
  инструкций = 225 мс (1.59×) — нужен ping-pong-расписания, не константы.
  Рекомендация: ядро оставить, rewrite — отдельной работой с harness'ом гейтом.

**Опции с нулевым эффектом по умолчанию:** q4-direct (−42% в ядре — только ради
VRAM), GDN prologue (bit-exact, но gain 0 — архив отрицательного результата,
default OFF), Q8_0 KV в TC decode (decode идёт сток-путём).

---

## 10. Корневые причины, найденные в проекте (уроки — читать перед фиксами)

1. **IQ4_XS dequant LUT overrun** (`ac3c27910`): старший ниббле брался без `& 0xF`
   → 32-bit word индексировал 16-позиционную таблицу на 2^28 вперёд → первые
   prefill процесса деquantовали IQ4_XS-весы иначе, чем последующие (нандетерминизм
   ≥30k, «амнезия»). **Урок:** деquant-верификация должна проверять каждый launch,
   отравлять выходы и форсить finite-масштабы (старый «BIT-EXACT» был пуст —
   host-буферы оставались нулями при OOB-фолте).
2. **D256 causal base из padded key count** (`315dbb08e`): `kv_len - q_len` с
   `mask->ne[0]`, padded под тайлы → первые строки видели будущие токены, последние
   — хвост KV **прошлого** запроса (источник меж-запросной «контаминации»).
   Фикс: live key count из последней mask-строки (тот же monotone binary search,
   что в decode).
3. **NCCL без sm_70** (B01): системный NCCL 2.32.6+cuda13.5 содержит ядра только
   sm_75+ (`cuobjdump --list-elf` — доказательство) → TP2-краш `named symbol not
   found` в **стоковом** пути (при `D256=0` краш тот же — не вина порта).
   Решение: нативный one-shot P2P allreduce (176 MiB / 80 блоков, local-source
   staging, `__threadfence`) — NCCL-ядра вообще не запускаются.
4. **All-zero IQ3_S weights** (`6cb842973`/`be5db6f02`): `extern __device__` LUT
   без `-rdc` не связался между TU → таблица читалась нулями (все IQ3_S-весы → 0;
   FFN модели — 144 IQ3_S-тензора; короткие промпты работали, длинные — «пусто»).
   Фикс: internal linkage + lazy init. **Локи: «не чистить» дублированные таблицы.**
5. **TP2 prefill медленнее одной карты** (4 коммита `627961dc0/597028032/4463259d1/
   17cc119fc`): окно AR было 1 MiB, а prefill-partial 11–168 MB → host-staged
   PCIe reduce (1.4 GB/s) = 62% wall. 176 MiB + 80 блоков + self-staging +
   threadfence → 739 → 1558–1612 t/s @22k (AR теперь в пределах шума).

**Методология A/B (важнее, чем кажется):**
- сравнение длинного контекста — **только первые запросы свежих процессов**
  (внутри процесса есть request-зависимый дрейф; правило зафиксировано в
  `sm70-determinism-findings.md`);
- llm-cli REPL пишет в TTY минуя redirect → **ложный PASS A/B** (урок G06):
  `llama-completion` + guard `[ -s file ]`;
- logprob-дрейф судится **по шумовому полу того же build против самого себя**
  (2× него), не по фиксированной 1e-3: смена ubatch M меняет tiling cuBLAS
  (f16-accumulation) → O(0.1) nat — сток «дрейфует» против себя так же.
- Опция `LLAMA_NEAR_TIE_EPS=0.25` (только greedy): при near-tie берётся меньший
  id — воспроизводимость, не корректность. Единственное изменение, трогает сток.

---

## 11. Как добавить фичу / зафиксировать баг (алгоритм из sm70/START/ARCHITECTURE-sm70.md §8)

0. **Определить блок** по таблице «симптом → блок» (`sm70/START/BLOCKS-sm70.md` §2).
1. Прочитать файлы блока + хвост `sm70/HISTORY/JOURNAL-sm70.md` (был ли похожий случай)
   + деп-диву `sm70/DEEP-DIVES/sm70-*.md` по блоку.
2. **Проверить upstream**: возможно, в v1.1.0 уже есть (grep-маркеры; пример:
   #27408 покрыт стоком — T18 SKIPPED).
3. Правило env-gated (§4 выше).
4. Минимальный дифф hunk-by-hunk; хэши форка в комментариях (сверка по коду).
5. Локи не трогать: LUT iq3_s (internal linkage + lazy), md5-guard ядра в
   `verify/run.sh` (re-pin, если правили `fattn-sm70-d256-kernel.cu`).
6. Проверка: read-only (grep/ls/diff) сразу; runtime — только HUMAN (сборка/сервер).
7. Фиксация: `[x]` в SPEC → 3–5 строк в JOURNAL → коммит `sm70-port: Txx — …`
   → обновить CHANGELOG + ARCHITECTURE (если изменилась архитектура).
8. Новая фича = новая задача: Txx в SPEC + гейт Gxx + пометка в BLOCKS и ARCHITECTURE.

**Питфолы (все попадались):**
- при переносе self-contained-блока сверять **позицию вставки** (после всех типов,
  на которые блок ссылается — в v1.1.0 `struct server_slot` на L585, в форке раньше)
  и **точные типы** (upstream менял хранилище: `list<X>` → `list<shared_ptr<const X>>`);
- `LD_LIBRARY_PATH=$DST/build/bin` — всегда;
- FA авто-выключается в tensor-режиме (v1.1.0) — D256 работает;
- CRLF: часть хуков перенесена с CRLF как в форке — editorconfig-checker споткнётся
  (решение HUMAN при merge);
- сверку «всё ли перенесено» делать **по файлам** (grep-маркеры), не по git
  (история squashed).

---

## 12. Проверка: гейты и harness (sm70/REFERENCE-FORK/README-sm70.md, «Validation gates»)

| Гейт | Суть | Статус |
|---|---|---|
| Kernel harness | 23 кейса (dense/f32-out/spiky/pos-major K,V/SplitKV3 edge/q4-direct), CPU f32-референс, md5-pin ядра | 23/23 |
| Mask-driven harness | 8 кейсов unified-pool (slots/holes/interleaved/tail/empty row/SplitKV3-over-mask) | 8/8 |
| Dequant parity | реальные launches, poisoned outputs, все вызовы error-checked: iq3_s/iq3_xxs/iq4_xs bit-exact vs сток | PASS |
| Determinism | одинаковые запросы → bit-identical last-token logprobs (554/22k/174k; 1GPU+TP2) | PASS (форк) |
| GDN prologue bit-exact | fused vs сток rms_norm+scale, 16384 elems | 0 differ |
| Rollback | `LLAMA_SM70_D256=0` → бит-в-бит сток | PASS (G02) |
| Unified-pool e2e | `-kvu -np 4`: identical greedy ids (1GPU+TP2) | PASS (форк) |
| Vision | image под draft-mtp → 200 + описание + acceptance | PASS (форк) |

Все harness — self-contained: `bash verify/run.sh` (standalone `nvcc -arch=sm_70`,
без сервера/модели) + скрипты в `$DST/verify/`.

---

## 13. Кросс-ссылки на main-доки (что читать в 01–12 перед работой по sm70)

| Тема sm70 | Читать сначала (main) | Файл sm70-доков |
|---|---|---|
| D256 attention, селектор fattn, FA-ядра | **05** §fattn | `DEEP-DIVES/sm70-attn-d256-prefill-limit.md`, `sm70-decode-tc-port-plan.md` |
| skinny GEMM / dequant-диспетч | **05** §mmq/convert | `DEEP-DIVES/sm70-determinism-findings.md` (LUT-баг) |
| GDN (gated delta net) | **05** §gdn + **08** (модели qwen3_5) | `DEEP-DIVES/sm70-gdn-prologue-fusion.md` |
| KV-кэш, unified pool, маски | **07** | `DEEP-DIVES/sm70-kvu-mask-driven.md` |
| decode-цикл, batch/ubatch, spec-verify | **06** + **10** | `sm70/START/ARCHITECTURE-sm70.md` |
| TP2, meta-backend, allreduce | **03** §meta + **06** | `sm70/HISTORY/BLOCKED.md` (B01) |
| server: слоты, save/restore, checkpoints | **11** §slots | `sm70/START/SPEC-sm70.md` T24/G10 |
| новые модели (gqa 8/16) | **08** §паттерн модели | `sm70/ARCHIVE/qweN-todos_new_need_analyse.md` (Анализ 12-03) |
| чек-листы «новый op/квант/бэкенд» | **12** §1–4 | `sm70/REFERENCE-FORK/PORTING-SM70.md` (эталон переноса) |

---

## 14. Провенанс и лицензии (почему так, а не иначе)

| Источник | Компонент | Лицензия |
|---|---|---|
| 1CatAI/1Cat-vLLM | Split-D N32 D256 prefill + SplitKV3 (+ edge-fix row_max −1e30) | в vendor-закрытии |
| zhinianqin/flash-attention-v100 | FA2 base layer (`sm70-vendor/flash`) | BSD-3 |
| NVIDIA/cutlass | CuTe/CUTLASS headers (`sm70-vendor/{cute,cutlass}`) | Apache-2.0 |
| llama.cpp-v100 v100-1.1.1 | skinny small-M GEMM + IQ repack + GDN chunks | MIT (`LICENSE.v100-skinny`) |
| WyvernTKC/llama.cpp-4xV100 | one-shot P2P allreduce + 4 фикса окна/блоков | MIT |
| Tile-AI/tilelang | GDN chunked-prefill kernel templates | MIT (`gdn-chunk-sm70/LICENSE-tilelang`) |

**Не переносится (решения HUMAN):** sm70gui (Windows GUI), bench/, debug A/B-скрипты,
micro-тесты, парсеры, `fastmtp.patch`, XQA/TurboQuant-FP8/paged (T25 — дефолт: нет),
CI-чистка editorconfig (решение при merge). Референс для них — форк.

**Хэши форка** (сверять **по коду**, не по git — E11/E12): `88f0c3fb2` (первый
sm70-коммит; база форка `25ae3a9b3`), `315dbb08e`, `ac3c27910`, `be5db6f02`
(squash `6cb842973`), `ad03bed31`, `d93e8cf38`, `5df64be37`, `627961dc0`/
`597028032`/`4463259d1`/`17cc119fc`, `968e69a6d`, `76d71f7cc`/`da38b1363`,
`e6ad13802`. Полная таблица — `sm70/HISTORY/CHANGELOG-sm70.md` §1.

---

## 15. Приоритеты (по решению 2026-12-04)

- **EAGLE-4 — НИЗКИЙ приоритет, лежит для справки** (план фаз: doc 12 §5;
  issue #30925). Берём, только когда понадобится.
- **V100 sm_70 — СЛЕДУЮЩИЙ приоритет** (этот документ):
  1. G10 — сборка + прогон slot-ckpt (HUMAN);
  2. T28 — verify-кейсы gqa=8/16 (перед запуском новых моделей);
  3. T27 — decode-TC гейт +16 (1 строка + warn);
  4. отложенные G03–G07/G09 — когда будет пайплайн HUMAN;
  5. расширение: новые модели (Qwen3.6-35B-A3B / GLM-4 / Gemma3) через
     «делитель весов между двумя картами» — см. §3 и cross-ref в 13 §13.
- Первый PR в upstream: doc 12 §7.3.

---

## 16. Быстрый старт (что открыть первым)

```
1. sm70/README.md                       карта входа (структура $MDs, быстрые действия)
2. sm70/START/RALPH-LOOP.md             цикл агента (промпт для нового окна, запреты)
3. sm70/START/SPEC-sm70.md              ЧТО ДЕЛАТЬ: T01–T28 + гейты, сводка статусов
4. sm70/START/ARCHITECTURE-sm70.md      КАК РАБОТАЕТ: 2 диаграммы, env (24), §8 алгоритм
5. sm70/START/BLOCKS-sm70.md            реестр блоков A–H + «симптом → блок»
6. sm70/HISTORY/CHANGELOG-sm70.md       коммиты, D1–D12, errata E1–E12, гейты
```
