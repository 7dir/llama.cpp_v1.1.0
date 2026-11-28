# TODO — перенос sm70-attn (Volta, sm_70) → llama.cpp v1.1.0

**Откуда:** https://github.com/7dir/sm70-attn (`main`, база ≈ upstream b11841, окт. 2026)
**Куда:**   https://github.com/7dir/llama.cpp_v1.1.0 (`master` → рабочая ветка `sm70-port`)

📖 **Пошаговая инструкция (как делать каждый слой): [PORTING-SM70-TO-V1.1.0.md](./PORTING-SM70-TO-V1.1.0.md)**
   ([вид на GitHub](https://github.com/7dir/llama.cpp_v1.1.0/blob/master/PORTING-SM70-TO-V1.1.0.md))
📋 Рабочий план с фактическими именами функций/строками v1.1.0: [PORTING-PLAN-RU.md](./PORTING-PLAN-RU.md)
📚 Таблица env-переменных, гейты, архив фиксов: [README-sm70.md](https://github.com/7dir/sm70-attn/blob/main/README-sm70.md)

**Стратегия:** ветки НЕ сливать (~933 коммита расхождения). Standalone-файлы — копировать,
хуки в стоковые файлы — накладывать вручную. Каждый слой = отдельный commit после зелёного гейта.
**Главное правило:** всё за env-переменными; при выключенных / `LLAMA_SM70_D256=0`
вывод бит-в-бит совпадает со стоком v1.1.0.

**Стенд:** 2× Tesla V100 SXM2 16GB (NVLink), CUDA 12.8, Linux.
Сборка на каждом слое: `cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-server -j`

---

## Подготовка
- [ ] `git checkout -b sm70-port`; клонировать `$SRC` (sm70-attn) рядом с `$DST`
- [ ] Снять baseline СТОКА v1.1.0: greedy-токены + logprobs на 554 / 22k / 174k (1 GPU и TP2)
      — эталон для всех rollback-гейтов (НЕ брать baseline от старого форка!)
- [ ] P2P на Linux: `nvidia-smi topo -m` (ожидается NV6) + `p2pBandwidthLatencyTest`
      (TCC-инструкции из README-sm70.md — только для Windows, на Linux не нужны)
- [ ] TP2 запускать с `-fit off` (иначе загрузчик положит слой на CPU)

## Layer 0 + 0b — новые файлы + CMake · [инструкция → Layer 0](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Скопировать: `fattn-sm70-d256*`, `dequant-sm70.cuh`, `{iq,q4k,q8}-skinny.*`,
      `q-skinny-common.cuh`, `allreduce-p2p.*`, `gdn-chunk-sm70*`, `sm70-vendor/`, `LICENSE.v100-skinny`
- [ ] `ggml-cuda/CMakeLists.txt`: зарегистрировать новые `.cu`; `gdn-chunk-sm70.cu` — исключить
      из общего списка и собрать отдельным OBJECT-таргетом `ggml-cuda-gdnchunk` (sm_70-only флаги);
      include-dirs `sm70-vendor` + `gdn-chunk-sm70`
- [ ] ✅ Гейт: сборка проходит; вывод бит-в-бит = baseline (ядра ещё не роутятся)

## Layer 1 — роутинг в fattn.cu, 5 мест · [инструкция → Layer 1](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Экстерны + enum `BEST_FATTN_KERNEL_SM70_D256 = 500` + predicate `sm70_d256_supported()`
      + ветка alloc_size + dispatch-case и `SM70_DUMP`/`SM70_DUMP_KV`
      (реальные имена в v1.1.0: `ggml_cuda_get_best_fattn_kernel()` ~596, alloc ~806, switch ~822–853
      — см. [PORTING-PLAN-RU.md](./PORTING-PLAN-RU.md))
- [ ] Контроль дрейфа: `diff <(grep -n "sm70\|SM70" $SRC/.../fattn.cu) <(grep -n ... $DST/.../fattn.cu)`
- [ ] ✅ Гейт: `LLAMA_SM70_D256=0` → бит-идентично baseline; `=1` на V100+D256-модели →
      ядро реально engages (`LLAMA_SM70_D256_DEBUG=1` показывает ACCEPT)

## Layer 2 — TC-decode в launcher · [инструкция → Layer 2](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Сверить env-логiku в скопированном `fattn-sm70-d256.cu`: `DECODE` / `DEC_Q4` / `SPLITS` / `DEC_WMAX`
- [ ] ⚠️ Сверить семантику ширины ubatch в v1.1.0 (гейт `w>=2`), см. доп. проверки ниже
- [ ] ✅ Гейт: A/B `--spec-type draft-mtp --spec-draft-n-max 3` → greedy ids ON == OFF;
      ускорение decode видно на ≥46k

## Layer 3 — unified KV pool / mask-driven · [инструкция → Layer 3](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Флаг `-kvu` в v1.1.0 УЖЕ ЕСТЬ — не дублировать; сверить семантику с форком
      и решить, нужен ли `--kv-unified-per-slot`
- [ ] `src/llama-kv-cache.cpp`: unified-allocation + probe `LLAMA_SM70_KV_OCC`
- [ ] `server.cpp`: авто-`LLAMA_SM70_D256_MULTI_SEQ=1` при unified + `-np>1`,
      никогда не перезаписывать пользовательское значение; хук должен ловить и
      «unified включился сам при auto-slots», а не только явный `-kvu`
- [ ] ✅ Гейт: адаптированный `verify/kvu_gate.py` — `-kvu -np 4`, ids ON == OFF, 1 GPU и TP2

## Layer 4 — skinny GEMM + IQ repack + fast dequant · [инструкция → Layer 4](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Dequant-dispatch iq3_s/iq3_xxs/iq4_xs за `LLAMA_SM70_DEQUANT_FAST` (default 1);
      убедиться, что на месте фикс `& 0xF` (`ac3c27910`) и poisoned-output launch
- [ ] Хуки репака в buffer-load и mul_mat (small-M): `SKINNY` / `IQ_SKINNY` / `IQ_PARITY` / `DEBUG_STOCK`
- [ ] 🔒 НЕ «чистить» дублированные таблицы между TU: internal linkage + lazy init
      (фикс `6cb842973`, иначе регрессия all-zero-IQ3_S)
- [ ] ✅ Гейт: `sm70_dequant_parity.cu` PASS; `IQ_PARITY=1` → `nbad=0`; sentinel retrieval на длинном промпте

## Layer 5 — GDN chunked prefill (самый конфликтный файл) · [инструкция → Layer 5](./PORTING-SM70-TO-V1.1.0.md)
- [ ] `gated_delta_net.cu`: выделить хуки форка diff'ом относительно его базы, перенести
      hunk-by-hunk: include, sizing-call, gate `LLAMA_SM70_GDN_CHUNK` (default 1),
      prologue-fusion за `LLAMA_SM70_GDN_PROLOGUE` (default **0**, отрицательный перф-результат)
- [ ] ✅ Гейт: `sm70_gdn_prologue_bitexact.cu` → 0/16384; GDN-модель: токены `=1` == `=0`

## Layer 6 — spec-decode fix (mtmd / M-RoPE) · [инструкция → Layer 6](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Сначала проверить апстрим: `git log --oneline -- common/speculative.cpp` + grep mtmd/embedding
      (issue [#27408](https://github.com/ggml-org/llama.cpp/issues/27408) закрыт как stale, НЕ как fixed)
- [ ] Перенести 3 правки: skip embedding batches / noise block @ `pos_max+1` / warning→debug
      — прицелить в рефакторенные варианты dflash/dflash2 (см. доп. проверки)
- [ ] Задокументировать (не фиксить): `draft-dflash × -sm tensor` assert; production для TP2 — `draft-mtp`
- [ ] ✅ Гейт: image request под draft-mtp → 200 + корректное описание (`verify/mtmd_vision_check.py`)

## Layer 7 — meta backend / TP2 / P2P / profiler · [инструкция → Layer 7](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Диффы, НЕ замена файлов: `ggml-backend-meta.cpp`, `ggml-backend-impl.h`,
      `ggml-backend-reg.cpp`, новый `ggml-step-prof.h`; проводка в `llama-context.cpp`
- [ ] Проверить константы allreduce: `AR_MAX_BYTES=176MiB`, `NBLOCKS=80`, local-source staging,
      `__threadfence()` — коммиты `627961dc0` `597028032` `4463259d1` `17cc119fc` не потерять
- [ ] ✅ Гейт: TP2 prefill 22k в пределах шума от AR-skipped; `-sm tensor` end-to-end с draft-mtp

## Layer 8 — инструменты / доки / GUI · [инструкция → Layer 8](./PORTING-SM70-TO-V1.1.0.md)
- [ ] Скопировать `verify/`, `bench/`, `tools/sm70gui`, `docs/sm70-*.md`, `README-sm70.md`
      (обновить в нём номера версий fork-base)
- [ ] ✅ Полный харнесс: `run.sh` 23/23 (re-pin md5, если правились заголовки); maskmd 8/8;
      determinism 554/22k/174k (1 GPU + TP2); rollback `D256=0` == сток

---

## ⚠️ Что ещё проверить: дрейф b11841 → v1.1.0
(по [релиз-нотам v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), 26.11.2026)

- [ ] **Batch API:** `llama_batch` deprecated → `llama_batch_ext`/`llama_process` (#32306, #32356)
      — хуки Layer 6 и verify-скрипты могут не компилироваться/менять семантику
- [ ] **DFlash разделён** на `draft-dflash / draft-dflash2 / draft-dspark / draft-lilicorr` (#32016)
      — фикс mtmd переносить в каждый вариант отдельно; сверить, что `draft-mtp` ещё существует
- [ ] **Частичный апстрим-фикс** #28587 / `03f5725` + «fix non-consecutive position warning
      for M-RoPE» (#32287): проверить, покрыт ли dflash2 и noise-block-база; сравнить с фиксом форка
- [ ] **Server slot_sched refactor** (#32154, #32434): хук `MULTI_SEQ` и авто-подъём `DEC_WMAX`
      (= слоты × (1+drafts)) искать в новом планировщике, а не на строке ~183
- [ ] **«Fit non-causal batches in one ubatch»** (#32713): ширины ubatch изменились — перепроверить гейт `w>=2`
- [ ] **-kvu × спекулятивка:** апстрим [#25345](https://github.com/ggml-org/llama.cpp/issues/25345)
      — unified-пул молча отключал draft; проверить по счётчикам draft/accept, что спекуляция реально работает
- [ ] **CUDA V100 MMQ for MoE** (#32504) + few-row MMQ `MUL_MAT_ID` (#32065) + 64-bit offsets
      в `mul_mat_q` (#32374): skinny-хуки small-M не должны конфликтовать; сделать перф A/B —
      возможно, часть выигрыша уже в апстриме
- [ ] **CUDA fuse NORM+MUL(+ADD)** (#32454): может перекрывать GDN prologue-fusion — сверить до переноса
- [ ] **GDN replay вместо rollback** (#31669) + обновлённый `supports_op` (#32660): перепроверить launch-site Layer 5
- [ ] **SKU-aware FP16/BF16 accumulation gating** (#30672): численность стока на V100 могла измениться
      — ещё раз: baseline снимать на v1.1.0, не на форке
- [ ] **kv-cells** (#32380) и **backend split** (#31775): учесть при переносе `KV_OCC` и meta-бэкенда
- [ ] **Linux-адаптация verify:** `.ps1`/`.bat` → bash; md5-пины в `run.sh` обновить после любой правки заголовков

## Сквозные правила
1. Каждый слой — commit только после зелёного rollback-гейта.
2. Дефолт-off фичи не меняют численность стока вообще.
3. В комментариях перенесённого кода — хэши коммитов `$SRC` (`ac3c27910`, `315dbb08e`, `6cb842973`, …).
4. Перед переносом любого локального куска — grep, нет ли эквивалента в v1.1.0.

## Финальная приёмка
- [ ] 23/23 kernel + 8/8 maskmd + dequant parity PASS + determinism (554/22k/174k, 1 GPU и TP2)
- [ ] Rollback: все env выключены → бит-в-бит сток v1.1.0
- [ ] TP2 prefill 22k ≈ уровень форка (референс 1558–1612 t/s; на Linux перемерить)
- [ ] Прописать production-набор env в INI-пресеты router-режима llama-server
      (`MULTI_SEQ` вручную не задавать — сервер выставит сам)
- [ ] Обновить README-sm70.md: новая база v1.1.0, актуальные гейты и цифры
