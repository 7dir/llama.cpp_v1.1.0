# 10_FILE_MAP — классификация всех файлов миграции v1.1.0 → v1.1.1

> Источники данных: `git diff --name-status v1.1.0..v1.1.1` (в $MIR; 940 строк)
> и `git diff --name-status 29c71bd88..sm70-v1.1.1` (в $DST; 254 строки),
> сверено 2026-12-05. Полный список 940 upstream-файлов не перепечатывается —
> он целиком в `git diff --name-status refs/tags/v1.1.0 refs/heads/v1.1.1`
> ($MIR); здесь — **правила** и **исключения**.

---

## A. Конфликтные: меняли ОБА — ручное наложение (12 файлов)

После S1 (swap) в $DST лежит **v1.1.1-версия** каждого файла; на неё
накладываются наши хуки (инструкция — `11_HOOKS.md`).

| # | Файл | Risk | Что сделал upstream (v1.1.0→v1.1.1) | Что сделали мы (база→sm70-v1.1.1) | Куда ляжет |
|---|---|---|---|---|---|
| A1 | `ggml/src/ggml-cuda/ggml-cuda.cu` | **CRITICAL** | переписал mul_mat-область (−337 строк → cublas_impl), **вынес fusion-код в fusion.cu**, supports_op-рефакторинг | 16 хуков: include×2, P2P-проводка (5 мест), skinny (9 мест), step-prof | 11 хуков остаются здесь; **5 блоков → `fusion.cu`** (новый файл) |
| A2 | `ggml/src/ggml-cuda/fattn.cu` | **CRITICAL** | +`compact_mask` (71 строк, L127), селектор: `gqa_ratio_eff`→`ncols2`, новые early-return (bias/kv_rows/softcap), enum +`NONE=0` | 6 хуков: 3 extern, enum `SM70_D256=500`, predicate, селектор, alloc_size, switch+case, dumper | все 6 — в этот же файл, новые якоря (§2.11) |
| A3 | `ggml/src/ggml-cuda/gated_delta_net.cu` | MEDIUM | 2×1 строка: `warp_reduce_sum<lanes_per_col>` → `<…, true>` (L203/L237, replay-ветка) | 11 ханков: Prologue-шаблон (template-параметр), chunk-dispatch (+124), GDN_LAUNCH-макрос, fused-функция | в этот же файл; рядом с upstream-изменениями, но без пересечения |
| A4 | `tools/server/server-context.cpp` | MEDIUM | 12 ханков: +`set_batch_decision` в struct server_slot, `decision.order`→`span`, server_batch (set_span/set_attn_scope), мелкие | 321-строчный sidecar-блок (после `add_mtmd_chunk`, т.е. после `struct server_slot`) + 2 хука (save/load) | в этот же файл; якоря L2823/L3246/L3315 (v1.1.1) |
| A5 | `src/llama-context.cpp` | MEDIUM | decode(): 3 ханка ниже нашей вставки; конструктор (−30 строк); embeddings/encode | 2 ханка: includes (+3), step-prof-проба **в начале** `decode()` | в этот же файл; якорь = сигнатура decode (v1.1.1 L2152) |
| A6 | `ggml/src/ggml-backend-meta.cpp` | MEDIUM | 18 ханков (split-state refactoring, trace get/set_tensor) — **все до old-L2064** | 5 ханков: include, guard-структура в начале graph_compute, subgraph/AR-тайминги | в этот же файл; якоря L2208/L2688 (v1.1.1); зоны не пересекаются |
| A7 | `ggml/src/ggml-cuda/convert.cu` | LOW | q8_0_f16 dequant: +`has_rows`-вариант (новый API rows-конверсии) | include dequant-sm70.cuh, 2 хелпера, 3 dispatch (iq3_xxs/iq3_s/iq4_xs) | в этот же файл; наши функции dequant upstream не трогал |
| A8 | `ggml/src/ggml-cuda/common.cuh` | LOW | 6 ханков: PDL, unroll, mad, device_info, context-структура (добавления) | 4 строки: член `q8_skinny_idle_scans` в `ggml_backend_cuda_context` | в этот же файл; якорь `curr_stream_no` (v1.1.1 L1455) |
| A9 | `src/llama-kv-cache.cpp` | LOW | find_slot/apply_ubatch (L1076–1171), get_v/rope-shift (L1455+, L2252) | 13 строк: KV_OCC-проба в `get_n_kv` | в этот же файл; якорь `result = std::max(std::min(cells.size(), …))` (v1.1.1 L1326) |
| A10 | `tools/server/server.cpp` | LOW | +4 строки в `server_setup_features` (L308/L320) | 52 строки: auto MULTI_SEQ/DEC_WMAX в `server_prepare_params` | в этот же файл; якорь = комментарий `// size the KV pool from --kv-unified-per-slot` (v1.1.1 L138) |
| A11 | `common/arg.cpp` | LOW | 5 ханков (kv_cache_types + 4×1 строка в parser-init, old L2261–2295) | 10 строк: опция `--slot-save-checkpoints` | в этот же файл; якорь: между `--slot-save-path` (end L3695) и `--media-path` (L3697) |
| A12 | `common/common.h` | LOW | 3 ханка: sampling-структура, decision enum, common_batch (L280/L1001/L1121) | 1 строка: `n_slot_save_checkpoints` | в этот же файл; якорь `std::string slot_save_path;` (v1.1.1 L734) |

**Не входят в A** (из наших 15 M): `ggml-cuda/CMakeLists.txt`, `gated_delta_net.cuh`,
`.gitignore` → раздел B.

---

## B. Только наши (upstream v1.1.0→v1.1.1 не трогал) — остаётся НАШ вариант (3 файла)

| Файл | Что в нашем варианте | Действие |
|---|---|---|
| `ggml/src/ggml-cuda/CMakeLists.txt` | +исключение gdn-chunk-sm70.cu из glob, +OBJECT-таргет `ggml-cuda-gdnchunk` (sm_70-only, --expt-relaxed-constexpr), +vendor include-dirs, +MSVC `/Zc:__cplusplus -D_USE_MATH_DEFINES` | **не трогать** (исключён из rsync, S1.1). Совместимость: upstream не менял CMakeLists ggml-cuda вообще. |
| `ggml/src/ggml-cuda/gated_delta_net.cuh` | +`struct ggml_cuda_gdn_prologue`, +декларация `ggml_cuda_op_gated_delta_net_fused` | **не трогать** (исключён из rsync, S1.1). |
| `.gitignore` | +`verify/sm70_dequant_parity`, +`verify/gdn_ab/`, +`a.out` | **не трогать** (исключён из rsync, S1.1). |

Проверка (P0/S1.3): `git diff refs/tags/v1.1.0 refs/heads/v1.1.1 -- <файл>` в $MIR
даёт пусто для всех трёх.

---

## C. Upstream УДАЛИЛ (v1.1.0→v1.1.1) — удалить в $DST после S1 (7 файлов)

| Файл | Блок | Касается нас? |
|---|---|---|
| `ggml/src/ggml-openvino/README.md` | OpenVINO | нет |
| `ggml/src/ggml-openvino/openvino/op/recurrent_cache_update.hpp` | OpenVINO | нет |
| `ggml/src/ggml-openvino/openvino/recurrent_cache_fusion.cpp` | OpenVINO | нет |
| `ggml/src/ggml-openvino/openvino/recurrent_cache_fusion.h` | OpenVINO | нет |
| `scripts/hip/gcn-cdna-vgpr-check.py` | HIP | нет |
| `ui/apps/chat/demo/recorder.ts` | UI | нет |
| `ui/apps/chat/demo/storage.ts` | UI | нет |

```bash
git rm ggml/src/ggml-openvino/README.md \
       ggml/src/ggml-openvino/openvino/op/recurrent_cache_update.hpp \
       ggml/src/ggml-openvino/openvino/recurrent_cache_fusion.cpp \
       ggml/src/ggml-openvino/openvino/recurrent_cache_fusion.h \
       scripts/hip/gcn-cdna-vgpr-check.py \
       ui/apps/chat/demo/recorder.ts \
       ui/apps/chat/demo/storage.ts
```

## D. Upstream ПЕРЕИМЕНОВАЛ (4) — копируются автоматически, внимания не требуют

Все 4 — `ggml/src/ggml-hexagon/htp/hmx-*.h` (R100/R075/R074/R076). Hexagon —
не наш бэкенд; rsync сам положит новые имена, старые имена в $MIR отсутствуют
(в $DST их и не было). Проверка: после S1 `ls ggml/src/ggml-hexagon/htp/ | grep hmx`
→ только новые имена.

---

## E. Простое копирование (~926 файлов) — «скучная масса»

Всё, чего нет в A/B/C/D, приходит из $MIR автоматически (rsync S1.1). По
каталогам (940 = 12 + 7 + 4 + 917, из 917 — 926−7… итог: **917 файлов**
простого копирования + 3 «появятся»):

| Каталог | Кол-во | Что это (кратко) |
|---|---|---|
| `ggml/src/**` (кроме ggml-cuda) | ~254 M + 55 A | ggml-core: новые ops (topk-moe, snake, dsv4-hc, inkling2…), ggml.c (+218), hexagon, rpc, cpu |
| `ggml/include/ggml.h` | 1 M | +67 строк (новые API; наши файлы старые API используют — стабильны) |
| `src/**` | 205 (174 M models + …) | новые/изменённые модели (174), engine (llama-impl.h, graph, memory), sampler, grammar |
| `ui/**` | 250 | web-ui (нам не нужен для сборки: `LLAMA_BUILD_UI=OFF` в кахе — но копируется) |
| `tools/**` | 39 | server (30 M), mtmd (5), llama-bench/quantize/perplexity |
| `tests/**` | 21 | тесты (не собираем: `LLAMA_BUILD_TESTS=OFF`) |
| `common/**` | 21 | jinja (7), parsers (4+2A), sampling, chat, spec |
| `.github/**`, `ci`, `scripts`, `.devops` | 47 | CI (нам не нужен, но копируется) |
| `docs/**`, `models/templates` | 14 | официальная документация + шаблоны |
| `gguf-py/**`, `conversion/**` | 19 | конвертеры (не используем) |
| `vendor/**`, `app`, корневые (CMakeLists.txt, AGENTS.md, …) | ~10 | cpp-httplib, stb, версии |

**E4. Появятся 3 файла** (их не было в нашей базе, т.к. squash-импорт их
пропустил): `benches/dgx-spark/run-aime-120b-t8-x8-high.log`,
`build-xcframework.sh`, `examples/llama.swiftui/llama.swiftui.xcodeproj/project.xcworkspace/xcshareddata/IDEWorkspaceChecks.plist`.
Действие: **ничего** (это стоковые v1.1.1-файлы; в `git status` они появятся как A).

---

## F. Наши НОВЫЕ файлы (239) — остаются в $DST, rsync их не тронет

| Группа | Файлы | Примечание |
|---|---|---|
| Блок A (D256 attention) | `ggml-cuda/fattn-sm70-d256.cu`, `fattn-sm70-d256-{kernel,decode,maskmd}.cuh` | зависят от `fattn-common.cuh` (f16_extra API **не изменился** ✓; `fattn_kernel_t` typedef изменился — **мы его не используем** ✓) |
| Блок B (skinny/dequant) | `ggml-cuda/{iq,q4k,q8}-skinny.{cu,cuh}`, `q-skinny-common.cuh`, `dequant-sm70.cuh`, `LICENSE.v100-skinny` | зависят от `convert.cuh` (+6 строк upstream — аддитивно ✓) |
| Блок C (GDN) | `ggml-cuda/gdn-chunk-sm70.{cu,cuh}`, `ggml-cuda/gdn-chunk-sm70/` (8 файлов tilelang-headers), `LICENSE-tilelang` | собирается OBJECT-таргетом из нашего CMakeLists (B) |
| Блок D (TP2/prof) | `ggml-cuda/allreduce-p2p.{cu,cuh}`, `ggml/src/ggml-step-prof.h`, `ggml-cuda/step-prof.h` | allreduce-p2p.cu включает `unary.cuh` (не менялся ✓) |
| vendor | `ggml-cuda/sm70-vendor/{cute,cutlass,flash}/` (162 файла) | закрываются include-dirs нашего CMakeLists |
| tooling | `verify/` (8: sm70_verify.cu, sm70_verify_maskmd.cu, sm70_gdn_prologue_bitexact.cu, sm70_dequant_parity.cu, run.sh, kvu_gate.py, mtmd_vision_check.py, gdn_chunk_ab.sh) | md5-пины run.sh действительны (ядро не менялось) |
| docs | `docs_llama.cpp/**` (27), `docs/sm70-*.md` (8), `README-sm70.md` | наша документация |
| прочее | `.gitignore`-строки (в B) | — |

Проверка (S1.3d): после rsync `git status --porcelain` **не должен** показывать
изменений ни в одном из файлов этого раздела.

---

## G. Итоговая таблица действий (шпаргалка)

| Действие | Файлов | Где описано |
|---|---|---|
| Копировать из v1.1.1 (автомат, rsync) | 917 + 3 (появятся) | S1.1 |
| Удалить (upstream D) | 7 | S1.2 / §C |
| Ручное наложение хуков | 12 (+fusion.cu — новый, хуки в него) | S2 / `11_HOOKS.md` |
| Оставить наш вариант (upstream не трогал) | 3 | §B (исключения rsync) |
| Не трогать (наши новые) | 239 | §F |
