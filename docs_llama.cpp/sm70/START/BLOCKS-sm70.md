# BLOCKS-sm70.md — реестр блоков порта (быстрая справка)

> **Файл истины: «что в каком блоке».** Одна строка на блок: файлы, задачи, гейт, env, статус, эффект.
> Детали — [ARCHITECTURE-sm70.md](ARCHITECTURE-sm70.md) · задачи — [SPEC-sm70.md](SPEC-sm70.md) ·
> история — [CHANGELOG-sm70.md](../HISTORY/CHANGELOG-sm70.md). Статус на 2026-11-29.

## 1. Блоки

| Блок | Назначение | Файлы $DST (ключевые) | Задачи | Гейт | Ключевые env | Статус | Эффект (форк-референс) |
|---|---|---|---|---|---|---|---|
| **A** | D256 attention: prefill Split-D + SplitKV3, TC decode w≥2, dumper | `fattn-sm70-d256.cu` + 3 .cuh; хуки `fattn.cu` | T01, T05–T09 | G01 ✅, G02 ✅, **G03 ⏳** | `D256=1`, `DECODE`, `DEC_Q4`, `SPLITS`, `DEC_WMAX` | ✅ код; A/B spec ждёт | +36% prefill @174k; decode TC 46.9 t/s (форк, locked clocks) |
| **B** | skinny small-M GEMM + sm70 dequant (iq3_s/iq3_xxs/iq4_xs) | `dequant-sm70.cuh`, `convert.cu`, `*-skinny.*`, `ggml-cuda.cu`, `common.cuh` | T02, T04a, T13, T14 | **G05 ⏳ 2/4** | `DEQUANT_FAST=1` (ON), `SKINNY=2`, `IQ_SKINNY=1` | ✅ код; standalone 16/16 bit-exact; runtime ждёт | +8.7% decode @174k (SKINNY), +4% prefill (IQ_SKINNY) |
| **C** | GDN chunked prefill + prologue fusion (48 линейных слоёв qwen3_5) | `gdn-chunk-sm70.{cu,cuh}` + dir; хуки `gated_delta_net.cu` | T15, T16 | **G06 ⏳** | `GDN_CHUNK=1` (ON), `GDN_PROLOGUE=0` | ✅ код; bit-exact 0/16384; A/B ждёт | +1.9–3.4% (форк, locked clocks) |
| **D** | TP2: one-shot P2P allreduce + step profiler | `allreduce-p2p.{cu,cuh}`, `ggml-cuda.cu`, `ggml-step-prof.h`, `ggml-backend-meta.cpp`, `llama-context.cpp` | T03(часть), T19, T20, T20a | G08 ✅ | автомат (P2P) / `STEP_PROF=1` | ✅ PASS (1239 t/s prefill @22k, без NCCL) | 739 → 1558–1612 t/s prefill @22k (форк) |
| **E** | server/KV: -kvu (сток) + auto MULTI_SEQ + KV_OCC probe | `server.cpp`, `llama-kv-cache.cpp` | T10, T11, T12 | **G04 ⏳** | auto / `KV_OCC=1` (debug) | ✅ код, сборка; runtime ждёт | unified pool без position-based-артефактов |
| **F** | spec-декод: mtmd-фикс #27408 (dflash2 × image) | `common/speculative.cpp` (хуки НЕ нужны) | T17 ✅, T18 [~] | **G07 ⏳** | — | ✅ покрыто стоком (аудит D3); runtime-подтверждение ждёт | image request → 200 + описание |
| **G** | tooling/docs: verify/, docs/sm70-*.md, README-sm70.md, диаграммы | `verify/` (5), `docs/` (6+2), `README-sm70.md` | T21, T22, T23, T26 | G09 ⏳ (часть) | — | ✅ (скоуп HUMAN: без bench/debug/gui) | harness 23/23 + maskmd 8/8 |
| **H** | slot-ckpt: sidecar `<file>.ckpt` (CRC-32) поверх стокового save/restore | `tools/server/server-context.cpp`, `common.h`/`arg.cpp` (флаг) | **T24 [x]** | **G10 ⏳** | — (CLI-флаг `--slot-save-checkpoints`, default 0) | ✅ код; ждёт G10 (HUMAN-сборка) | восстановление чекапоинтов после save/restore, CRC-детекция порчи (форк e6ad13802) |

Env-префиксы: `LLAMA_SM70_…` (полная таблица — ARCHITECTURE §6).

## 2. Симптом → блок (для отладки и фиксов)

| Если… | Смотреть блок | Первое, что проверить |
|---|---|---|
| медленный prefill, head_dim=256, V100 | **A** | `D256=1` в логе `ACCEPT` (или `D256_DEBUG=1`); cc==700, ne[1]≥256, causal |
| медленный decode / spec-verify | **A** (+B) | `DECODE=1`, `DEC_Q4=1`; w≥2; `DEC_WMAX` (auto от server при spec) |
| NaN/дрейф логитов на длинном ctx (≥30k) | **A** | фиксы `315dbb08e` (causal base из mask), `ac3c27910` (`&0xF`); `SM70_DUMP` для offline-repro |
| кривые ответы, «амнезия» на контексте | **B** (dequant) / A | `DEQUANT_FAST`: 1 vs 0; `IQ_PARITY=1` → nbad; LUT не «почищен» (лок `be5db6f02`) |
| медленный decode skinny-GEMM / +VRAM | **B** | `SKINNY=2`; `SKINNY_DEBUG_STOCK=1` для A/B; +3.8 GB/card — ожидаемо |
| GDN-слои: prefill медленный / токены отличаются | **C** | `GDN_CHUNK=1` vs `=0` (A/B, G06); bit-exact пролог; `LD_LIBRARY_PATH=$DST/build/bin`! |
| TP2: краш «named symbol not found» / NCCL | **D** | B01: NCCL без sm_70; allreduce должен идти P2P (лог без NCCL-warn); `GGML_CUDA_P2P=1` |
| TP2: prefill медленнее 1 карты | **D** | окно 176 MiB / 80 блоков на месте; `STEP_PROF=1` для ledger |
| multi-slot / -kvu: ids ON≠OFF, accept=0 | **E** | `MULTI_SEQ` auto (unified && np>1); `KV_OCC=1` (фрагментация); G04 |
| image request + draft-mtp → краш/500 | **F** | stок v1.1.0 уже покрывает #27408 (T17); G07; acceptance на тексте |
| save/restore слота: чекапоинты теряются | **H** | T24/G10: sidecar `.ckpt`, CRC-ошибка в логе при порче |
| неопознанный sm70-путь в профиле | **D** | `STEP_PROF=1` (round/subgraph wall-ledger) |

## 3. Порядок слоёв (как переносилось; для rebase — обратный)

```
Layer 0: файлы+сборка (A-ядра, B-файлы, D-файлы, C-файлы, vendor, CMake)   → G01 ✅
Layer 1: роутинг fattn.cu (A)                                              → G02 ✅
Layer 2: TC decode аудит (A)                                               → G03 ⏳
Layer 3: unified KV / server (E)                                           → G04 ⏳
Layer 4: skinny + dequant (B)                                              → G05 ⏳ 2/4
Layer 5: GDN (C)                                                           → G06 ⏳
Layer 6: spec-фиксы (F) — SKIPPED по аудиту                                → G07 ⏳
Layer 7: TP2 / P2P / profiler (D)                                          → G08 ✅
Layer 8: tooling/docs (G)                                                  → G09 ⏳ (финал)
Layer 9: slot-ckpt (H) — пост-сверка                                       → T24 [x] → G10 ⏳
Layer 10: docs-диаграммы (G)                                              → T26 [x]
```
