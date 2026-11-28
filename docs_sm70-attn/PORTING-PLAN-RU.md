# План порта sm70-attn → llama.cpp_v1.1.0 (рабочий чеклист по слоям) (file:PORTING-PLAN-RU.md)

Рабочая версия инструкции `PORTING-SM70-TO-V1.1.0.md`, привязанная к фактическому
состоянию дерева `/workspace` (проверено 2026-11-28, коммит `29c71bd`).

## Результаты разведки целевого дерева (что уже учтено в плане)

| Факт | Следствие для плана |
|------|---------------------|
| В `ggml/src/ggml-cuda/` **нет** файлов `fattn-sm70-*`, `*-skinny.*`, `allreduce-p2p.*`, `gdn-chunk-sm70*`, `sm70-vendor/`, `dequant-sm70.cuh` | Layer 0 — чистое копирование, конфликтов нет ✅ |
| `common/arg.cpp:1708-1709` — `-kvu/--kv-unified` и `-no-kvu/--no-kv-unified` **уже есть** в v1.1.0 (+ `--kv-unified-per-slot` на строке 1633) | **Layer 3, п.1: опции аргументов НЕ добавлять** — только сверить семантику с форком и портировать хуки KV_OCC / multi-seq |
| `fattn.cu`: enum `best_fattn_kernel` на строках ~572-575 (`NONE=0, TILE=200, VEC=100, MMA_F16=400`) | Слой 1, п.2: новое значение `SM70_D256 = 500` добавляется в этот enum; нумерация строк из инструкции смещена (~535→~572) |
| `fattn.cu`: функция выбора — `ggml_cuda_get_best_fattn_kernel(device, dst)` на строке **596** (в инструкции названа `get_best_fattn_kernel`, ~706) | Слой 1, п.3: predicate вызывается внутри этой функции; attention — имя с префиксом `ggml_cuda_` |
| `fattn.cu`: размер scratch — `ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst)` на строке **806** (в инструкции «scratch-size branch ~770») | Слой 1, п.4: ветка SM70 добавляется в эту функцию |
| `fattn.cu`: dispatch через `switch (kernel)` со `case BEST_FATTN_KERNEL_*` на строках **822-853** | Слой 1, п.5: новый `case` + dump-hook в эту область |
| `ggml/src/ggml-backend-meta.cpp` и `ggml/src/ggml-cuda/gated_delta_net.cu` существуют | Слои 5 и 7 — доработка существующих файлов (diff-режим), не whole-file replacement |

## Порядок работ (каждый шаг = commit после зелёного гейта)

### Шаг 0. Подготовка
- [ ] `git checkout -b sm70-port` в `/workspace`
- [ ] Клонировать `$SRC` (sm70-attn) рядом; `export SRC=... DST=/workspace`
- [ ] Замерить baseline стока: greedy-токены + logprobs на фиксированных промптах
      (554 / 22k / 174k токенов) — эталон для rollback-гейтов всех слоёв

### Шаг 1. Layer 0 — копирование standalone-файлов
- [ ] Скопировать все группы файлов из инструкции (fattn-sm70, dequant-sm70,
      skinny-стек, allreduce-p2p, gdn-chunk-sm70 + sm70-vendor)
- [ ] НЕ билдить. Коммит «chore: import sm70 kernel sources (not yet registered)»

### Шаг 2. Layer 0b — CMakeLists
- [ ] `diff $SRC/ggml/src/ggml-cuda/CMakeLists.txt ggml/src/ggml-cuda/CMakeLists.txt`
- [ ] Зарегистрировать новые `.cu`; исключить `gdn-chunk-sm70.cu` из основного
      списка → OBJECT-таргет `ggml-cuda-gdnchunk` (sm_70-only флаги); include-dirs
      `sm70-vendor`, `gdn-chunk-sm70`; MSVC `/Zc:__cplusplus`
- [ ] ✅ Гейт: сборка проходит; вывод бит-в-бит = baseline (ядра ещё не роутятся)

### Шаг 3. Layer 1 — хук маршрутизации в fattn.cu (5 сайтов, вручную)
- [ ] Экстерны в начало файла (после include'ов, до строки ~30)
- [ ] `BEST_FATTN_KERNEL_SM70_D256 = 500` в enum (строка ~575)
- [ ] Predicate `sm70_d256_supported(cc, dst)` + вызов в
      `ggml_cuda_get_best_fattn_kernel()` (строка ~596)
- [ ] Ветка alloc_size в `ggml_cuda_flash_attn_ext_get_alloc_size()` (~806)
- [ ] Dispatch-case + `SM70_DUMP`/`SM70_DUMP_KV` dumper в switch (~822-853)
- [ ] Контроль дрейфа: `diff <(grep -n "sm70\|SM70" $SRC/.../fattn.cu) <(grep -n ... /workspace/ggml/src/ggml-cuda/fattn.cu)` — у каждого сайта $SRC есть пара
- [ ] ✅ Гейт: `LLAMA_SM70_D256=0` → бит-идентично baseline; `=1` на V100+Qwen D256
      → ядро задействуется (`LLAMA_SM70_D256_DEBUG=1` показывает ACCEPT)

### Шаг 4. Layer 2 — decode-логика в launcher
- [ ] Проверить env- knobs в скопированном `fattn-sm70-d256.cu`: DECODE / DEC_Q4 /
      SPLITS / DEC_WMAX
- [ ] ⚠️ Сверить семантику ширины ubatch FLASH_ATTN_EXT в v1.1.0 (могла измениться
      за 933 коммита) — при необходимости скорректировать гейт `w>=2`
- [ ] ✅ Гейт: A/B `--spec-type draft-mtp --spec-draft-n-max 3`: greedy ids ON==OFF

### Шаг 5. Layer 3 — unified KV pool / mask-driven
- [ ] **ОПЦИЯ `-kvu` УЖЕ В v1.1.0** (`common/arg.cpp:1708`) — сверить поведение с
      форком, не дублировать; проверить достаточно ли `--kv-unified-per-slot`
- [ ] `src/llama-kv-cache.cpp`: unified-pool allocation + probe `LLAMA_SM70_KV_OCC`
- [ ] `tools/server/server.cpp`: авто-`LLAMA_SM70_D256_MULTI_SEQ=1` при `-kvu -np>1`
      без перезаписи пользовательского значения (правило приоритета 1:1)
- [ ] Читать `$SRC/docs/sm70-kvu-mask-driven.md` параллельно
- [ ] ✅ Гейт: адаптированный `verify/kvu_gate.py` — `-kvu -np 4`, ids ON==OFF, 1GPU+TP2

### Шаг 6. Layer 4 — skinny GEMM + IQ repack + fast dequant
- [ ] Деquant-dispatch iq3_s/iq3_xxs/iq4_xs за `LLAMA_SM70_DEQUANT_FAST` (default 1)
- [ ] Убедиться в наличии обоих фиксов: `& 0xF` (ac3c27910) и poisoned-output launch
- [ ] Хуки репака в buffer-load и mul_mat (small-M); env: SKINNY/IQ_SKINNY/IQ_PARITY
- [ ] 🔒 НЕ «чистить» дублированные таблицы между TU — internal linkage + lazy init
      (фикс 6cb842973, иначе регрессия all-zero-IQ3_S)
- [ ] ✅ Гейт: `sm70_dequant_parity.cu` PASS; `IQ_PARITY=1` → nbad=0; sentinel retrieval

### Шаг 7. Layer 5 — GDN chunked prefill (самый конфликтный файл)
- [ ] `diff $SRC/ggml/src/ggml-cuda/gated_delta_net.cu $(git show HEAD:ggml/src/ggml-cuda/gated_delta_net.cu)` — выделить хуки форка относительно его базы
- [ ] Перенести на v1.1.0-версию hunk-by-hunk: include, sizing-call
      `ggml_cuda_gdn_chunk_sm70_n_tokens(...)`, gate `sm70_gdn_chunk_disabled()`,
      prologue-fusion за `LLAMA_SM70_GDN_PROLOGUE` (default **0**)
- [ ] Если v1.1.0 переместил построение GDN-нод в `src/models/` — переадресовать
      prologue-часть; chunk-ядру нужен только launch-site hook
- [ ] ✅ Гейт: bit-exact 0/16384; GDN-модель: токены `GDN_CHUNK=1` == `=0`

### Шаг 8. Layer 6 — spec-decode fix (сначала проверить upstream!)
- [ ] `git log --oneline -- common/speculative.cpp | head -30` и grep mtmd/embedding —
      если ggml-org#27408 уже исправлен в v1.1.0, **слой пропускается целиком**
- [ ] Иначе: 3 правки (skip embedding batches / noise block @ pos_max+1 / warning→debug)
- [ ] Задокументировать ограничение: `draft-dflash × -sm tensor` assert — не фиксить
- [ ] ✅ Гейт: image request под draft-mtp → 200 + корректное описание

### Шаг 9. Layer 7 — meta backend / TP2 / P2P / profiler
- [ ] Диффы (не замена файлов!): `ggml-backend-meta.cpp`, `ggml-backend-impl.h`,
      `ggml-backend-reg.cpp` + новый `ggml-step-prof.h`
- [ ] Проверить константы allreduce-p2p: AR_MAX_BYTES=176MiB, NBLOCKS=80,
      local-source staging, `__threadfence()` (коммиты 627961dc0 597028032 4463259d1 17cc119fc)
- [ ] `src/llama-context.cpp` (~1847): step-prof проводка
- [ ] ✅ Гейт: TP2 prefill 22k в шуме vs AR-skipped; `-sm tensor` end-to-end с draft-mtp

### Шаг 10. Layer 8 — инструменты/док/ GUI
- [ ] Скопировать `verify/`, `bench/`, `tools/sm70gui`, `docs/sm70-*.md`,
      `README-sm70.md` (обновить в нём номера версий fork-base)
- [ ] Полный харнесс: run.sh 23/23 (пере-pin md5 при правке заголовков),
      maskmd 8/8, determinism 554/22k/174k (1GPU+TP2), rollback `D256=0` == сток

## Сквозные правила
1. Каждый слой — отдельный commit; перед следующим — зелёный rollback-гейт.
2. Всё env-gated; дефолт-off не меняет численность стока вообще.
3. В комментариях переносимого кода — ссылки на коммиты `$SRC` (ac3c27910, 315dbb08e, 6cb842973…).
4. Перед портированием любого локального кода проверять, нет ли эквивалента в v1.1.0
   (подтверждено для Layer 3: `-kvu` уже есть; Layer 6 — проверить по git log).
