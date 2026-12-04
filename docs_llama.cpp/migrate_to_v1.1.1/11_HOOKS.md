# 11_HOOKS — пошаговый перенос sm70-хуков (12 конфликтных файлов + fusion.cu)

> **Как читать:** каждый § = один файл = один коммит S2.x. Базис = v1.1.1-версия
> файла (после S1). Текст хуков берётся **дословно** из истории $DST:
> эталонный дифф — `git diff 29c71bd88 sm70-v1.1.1 -- <файл>` (в $DST, до S1
> или с ветки sm70-v1.1.1; после S1 ветка sm70-v1.1.1 всё ещё существует).
> Номер строки «v1.1.1-L…», указанный ниже, — **справочный** (дерево
> $MIR @ `1579b0254`); вставляйте по **тексту якоря** (цитируется рядом).
> После каждого § — «Проверка» (grep-маркеры). Порядок выполнения — S2.1…S2.12.

Общий приём извлечения конкретного хука (пример для arg.cpp):

```bash
cd /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git
git diff 29c71bd88 sm70-v1.1.1 -- common/arg.cpp   # весь дифф файла (1 ханк)
```

---

## 2.1 `common/common.h` — 1 строка (LOW)

**Хук H1** (чанк `@@ -731,6 +731,7 @@`): после строки `    std::string slot_save_path;`
(v1.1.1-L734) вставить:

```cpp
    int32_t n_slot_save_checkpoints = 0; // max number of context checkpoints to persist per slot save (0 = disabled) [T24: fork e6ad13802]
```

**Проверка:** `grep -n "n_slot_save_checkpoints" common/common.h` → 1 строка.

---

## 2.2 `common/arg.cpp` — 10 строк (LOW)

**Хук H1** (чанк `@@ -3681,6 +3681,16 @@`): между `).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_SAVE_PATH"));`
(v1.1.1-L3695) и `add_opt(common_arg(` с `{"--media-path"}` (v1.1.1-L3697)
вставить блок `add_opt(common_arg( {"--slot-save-checkpoints"}, "N", … )` —
дословно из диффа (10 строк, включая комментарий `[T24: fork e6ad13802]`).

**Проверка:** `grep -n "slot-save-checkpoints\|LLAMA_ARG_SLOT_SAVE_CHECKPOINTS" common/arg.cpp` → 2 строки.

---

## 2.3 `tools/server/server.cpp` — 52 строки (LOW)

**Хук H1** (чанк `@@ -135,6 +135,54 @@`): внутри `server_prepare_params`
(v1.1.1-L119), **перед** комментарием
`    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c`
(v1.1.1-L138) вставить 52-строчный блок (auto MULTI_SEQ/DEC_WMAX; форк
`be5db6f02`+`5df64be37`) — дословно из диффа.

Внимание: блок использует `params.speculative.types`, `params.speculative.draft.n_max`,
`params.kv_unified`, `params.n_parallel`, `common_get_env/common_set_env`,
`SRV_INF/SRV_WRN`, `server_role_type`/`SERVER_ROLE_ROUTER` — все эти символы
присутствуют в v1.1.1 (проверено: `server_prepare_params(common_params &, server_role_type)`
сигнатура не изменилась).

**Проверка:** `grep -n "LLAMA_SM70_D256_MULTI_SEQ\|LLAMA_SM70_D256_DEC_WMAX" tools/server/server.cpp` → 4 строки.

---

## 2.4 `ggml/src/ggml-cuda/common.cuh` — 4 строки (LOW)

**Хук H1** (чанк `@@ -1410,6 +1410,10 @@`): в `struct ggml_backend_cuda_context`
(v1.1.1-L1442) после `    int curr_stream_no = 0;` (v1.1.1-L1455),
**перед** `#ifdef USE_CUDA_GRAPH`, вставить:

```cpp
    // number of consecutive q8 skinny prepass scans that found no candidate tensors
    // see ggml_cuda_q8_skinny_prepass() (ported from llama.cpp-v100 v100-1.1.1, MIT; fork commit ad03bed31)
    int q8_skinny_idle_scans = 0;
```

**Проверка:** `grep -n "q8_skinny_idle_scans" ggml/src/ggml-cuda/common.cuh` → 1 строка.
(Член используется в `q8-skinny.cuh`/`q8-skinny.cu` — наши новые файлы.)

---

## 2.5 `ggml/src/ggml-cuda/convert.cu` — include + 2 хелпера + 3 dispatch (LOW)

Upstream в v1.1.1 менял только `dequantize_block_q8_0_f16` (+`has_rows`) и
`to_fp32_cuda`-диспетчер — наши функции не тронуты, хуки накладываются как в v1.1.0.

**Хук H1** (чанк `@@ -1,5 +1,6 @@`): после `#include "dequantize.cuh"` — строка
`#include "dequant-sm70.cuh"`.

**Хук H2** (чанк `@@ -337,15 +338,38 @@`): **перед** `template<typename dst_t>`
функцией `dequantize_row_iq3_xxs_cuda` (после `dequantize_row_iq2_s_cuda`)
вставить блок: комментарий `(sm70) sm_70-tuned dequant kernels…`,
`static bool sm70_dequant_fast()` и `static int64_t sm70_dequant_ctas(int64_t nb)` —
дословно из диффа.

**Хуки H3–H5** (тот же чанк + чанк `@@ -371,6 +395,10 @@`): в телах
`dequantize_row_iq3_xxs_cuda`, `dequantize_row_iq3_s_cuda` (после
`const int nb = k / QK_K;`) и `dequantize_row_iq4_xs_cuda` (после
`const int nb = (k + QK_K - 1) / QK_K;`) — по 4 строки
`if (sm70_dequant_fast()) { dequant_sm70::dequant_*_sm70<dst_t><<<…>>>(vx, y, nb); return; }`.

**Проверка:** `grep -c "sm70_dequant_fast\|dequant_sm70::dequant_" ggml/src/ggml-cuda/convert.cu` → 8.

---

## 2.6 `src/llama-kv-cache.cpp` — 13 строк (LOW)

**Хук H1** (чанк `@@ -1305,6 +1305,19 @@`): в `get_n_kv`, после строки
`        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);`
(v1.1.1-L1326), в пределах того же `for`-цикла, вставить 13-строчный
KV_OCC-проб (форк `d93e8cf38`) — дословно из диффа (начинается
`// Fragmentation probe (LLAMA_SM70_KV_OCC)…`, содержит `static const bool s_occ = getenv("LLAMA_SM70_KV_OCC") != nullptr;`).

**Проверка:** `grep -n "LLAMA_SM70_KV_OCC\|\[kv-occ\]" src/llama-kv-cache.cpp` → 3 строки.

---

## 2.7 `ggml/src/ggml-backend-meta.cpp` — 5 ханков (MEDIUM)

Все 18 upstream-ханков лежат **до** old-L2064 (split-state refactoring);
наши зоны (начало graph_compute + subgraph-цикл) upstream не трогал.
Якоря в v1.1.1 проверены.

**Хук H1** (чанк `@@ -4,9 +4,11 @@`): includes — после `#include "ggml-cpp.h"`
строка `#include "ggml-step-prof.h" // … [sm70-port 76d71f7cc]`;
в `#include <…>`-блоке после `#include <cassert>` — `#include <chrono> // [sm70-port 76d71f7cc]`
(порядок алфавитный: cassert < chrono < cmath — как в диффе).

**Хук H2** (чанк `@@ -2074,6 +2076,18 @@`): в начале
`static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph)`
(v1.1.1-L2208), сразу после `GGML_ASSERT(cgraph->grads == nullptr);` —
12-строчный `struct sm70_meta_prof_guard { … } sm70_meta_prof_g;` — дословно.

**Хуки H3–H5** (чанки `@@ -2552,7 …`, `@@ -2560,8 …`, `@@ -2580,6 …`): в
subgraph-цикле `for (size_t i = 0; i < backend_ctx->n_subgraphs; i++)`
(v1.1.1-L2688):
- H3: до цикла — `ggml_sm70_step_prof & sm70_prof = ggml_sm70_step_prof::get();` +
  `auto sm70_now = [] { return std::chrono::steady_clock::now(); };`, в начало тела
  цикла — `const auto t_sub0 = sm70_now();`, после `for (size_t j …)` —
  `if (sm70_prof.on) { sm70_prof.meta_sub_ms += …; }`;
- H4: в allreduce-ветке (`if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1)`)
  — `const auto t_ar0 = sm70_now();` в начале и `if (sm70_prof.on) { sm70_prof.meta_ar_ms += …; }` в конце.

**Проверка:** `grep -c "sm70_prof\|sm70_meta_prof\|sm70_now" ggml/src/ggml-backend-meta.cpp` → 12.
Внимание: имя `sm70_prof` не должно конфликтовать с новыми переменными
upstream в graph_compute — конфликт **не найден** (в v1.1.1 `grep sm70` по файлу пусто).

---

## 2.8 `src/llama-context.cpp` — 2 ханка (MEDIUM)

Upstream меняет decode **ниже** нашей вставки (old-L2233+ → новые early-exit/
batch-проверки); наша вставка — в **самом начале** функции.

**Хук H1** (чанк `@@ -16,7 +16,10 @@`): includes — `#include <chrono>`,
`#include <cstdio>`, `#include <cstdlib>` с комментариями `[sm70-port 76d71f7cc]`
(вставить по алфавиту как в диффе: chrono после cinttypes, cstdio+cstdlib после cmath).

**Хук H2** (чанк `@@ -2145,6 +2148,49 @@`): в начале
`int llama_context::decode(const llama_batch_ext & batch_inp)` (v1.1.1-L2152),
сразу после `{`, **перед** `if (!memory) {` — 43-строчный
`struct sm70_ctx_prof { … } sm70_ctx_prof_g;` — дословно из диффа.

**Проверка:** `grep -n "sm70_ctx_prof\|LLAMA_SM70_STEP_PROF" src/llama-context.cpp` → 5 строк.

---

## 2.9 `tools/server/server-context.cpp` — 321 строки + 2 хука (MEDIUM)

Upstream-изменения (12 ханков) не пересекаются с нашими зонами. Критично:
структура `server_slot` в v1.1.1 **уросла** (новый метод `set_batch_decision`,
+11 строк) — наш блок должен остаться **после закрытия struct** (`};`),
как и в v1.1.0 (урок T24 fix#1). Тип `server_prompt::checkpoints` в v1.1.1
не изменился (`std::list<std::shared_ptr<const common_prompt_checkpoint>>`,
`server-slot-sched.h:25`) — адаптация T24 fix#2 (const/shared_ptr) остаётся
действительной.

**Хук H1** (чанк `@@ -1028,6 +1031,321 @@`): 321-строчный sidecar-блок
(магик/версия, CRC-32, `slot_ckpt_sidecar_write`, `slot_checkpoints_save_sidecar`,
`slot_checkpoints_load_sidecar`, адаптация shared_ptr в комментариях).
Позиция: **сразу после** функции `add_mtmd_chunk(const server_slot & slot, …)`
(её хвост: `    return true;\n}`), т.е. там, где в v1.1.0 стоял old-L1028.
В v1.1.1 найти: `grep -n "^static bool add_mtmd_chunk" tools/server/server-context.cpp`
→ после её `}` вставить блок дословно (весь чанк из диффа).
Сверка позиции: блок должен идти **после** `};` struct server_slot и
**до** `struct server_context_impl` / `save_slot_checkpoints` (v1.1.1-L2823).

**Хук H2** (чанк `@@ -3223,6 +3541,9 @@`): в save-ветке, **перед**
`size_t nwrite_ckpt = 0;` / `if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt))`
(в v1.1.1 — L3246), вставить:

```cpp
                    // optionally persist context checkpoints as a sidecar file (T24, fork e6ad13802)
                    slot_checkpoints_save_sidecar(filepath, *slot, params_base.n_slot_save_checkpoints);
```

**Хук H3** (чанк `@@ -3294,6 +3615,13 @@`): в restore-ветке, **после**
`slot->prompt.tokens = std::move(restored);` (в v1.1.1 — L3315), вставить:

```cpp
                        // reload persisted context checkpoints (sidecar), if any (T24, fork e6ad13802)
                        slot_checkpoints_load_sidecar(
                                filepath, *slot,
                                params_base.n_slot_save_checkpoints,
                                (size_t) params_base.n_ctx_checkpoints,
                                slot->prompt.checkpoints);
```

**Хук H4** (чанк `@@ -27,8 +27,11 @@`): includes — `#include <cstdint>`,
`#include <iterator>`, `#include <limits>` (по алфавиту, как в диффе).

**Проверка:**
- `grep -n "SLOT_CKPT_MAGIC\|slot_checkpoints_save_sidecar\|slot_checkpoints_load_sidecar" tools/server/server-context.cpp` → 6+ строк;
- `grep -n "slot_checkpoints_save_sidecar(filepath" tools/server/server-context.cpp` → 1 (определение) + 1 (вызов);
- позиция: `grep -n "struct server_slot\b\|struct server_context_impl\|SLOT_CKPT_MAGIC" …` → MAGIC строго между ними.

---

## 2.10 `ggml/src/ggml-cuda/gated_delta_net.cu` — 11 ханков (MEDIUM)

Upstream: только 2 однострочных `warp_reduce_sum<lanes_per_col>` →
`warp_reduce_sum<lanes_per_col, true>` (v1.1.1-L203/L237, replay-ветка) —
**не пересечение** с нашими хуками. НОВОЕ: у `warp_reduce_sum` появился второй
template-параметр (default `false`) — наши вызовы `warp_reduce_sum<warp_size>(…)`
собираются как раньше (default). **Не «подправлять»** наши вызовы.
(`gated_delta_net.cuh` — наш вариант, раздел B, не трогать: там уже есть
`ggml_cuda_gdn_prologue` и `ggml_cuda_op_gated_delta_net_fused`.)

Все 11 ханков — дословно из диффа (чанки `@@ -1,8`, `@@ -24,7`, `@@ -51,7`,
`@@ -139,8`, `@@ -159,6`, `@@ -273,7`, `@@ -283,7`, `@@ -304,29`, `@@ -372,8`,
`@@ -480,10`, `@@ -530,10`); якоря не сдвигаются:

| Хук | Якорь (текст, общий для v1.1.0/v1.1.1) |
|---|---|
| H1 | после `#include "ggml-cuda/common.cuh"` → `#include "gdn-chunk-sm70.cuh" // [sm70-port 506bc9506]`; после `#include <cstdint>` → `#include <cstdlib> // [sm70-port 2e8a25260]` |
| H2 | template-строка `gated_delta_net_cuda`: +`, bool Prologue = false` (между `replay = false` и `cols_per_warp`) |
| H3 | конец сигнатуры ядра: `const gdn_replay_args rep` → `const gdn_replay_args rep,` + `const ggml_cuda_gdn_prologue pro` (последний параметр) |
| H4 | цикл `for (int t = 0; t < n_tokens; t++)`: замена 2 строк `q_t/k_t` на `if constexpr (Prologue) { … } else { … }` (7 строк) |
| H5 | после `q_reg[r] = q_t[i]; …}` (заполнение регистров) — 38-строчный Prologue-блок bit-exact l2norm (фикс `76d71f7cc`) |
| H6 | template-строка `launch_gated_delta_net`: +`, bool Prologue = false` |
| H7 | сигнатура launch: +`const ggml_cuda_gdn_prologue pro` (последний параметр) |
| H8 | switch (S_v): 4 case (16/32/64/128): template-аргументы `…, replay, Prologue` + аргумент вызова `…, rep, pro` (8 строк замен) |
| H9 | перед `ggml_cuda_op_gated_delta_net_impl` — `static bool sm70_gdn_chunk_disabled()` (A/B `GDN_CHUNK`, `2e8a25260`); сигнатура impl: +`const ggml_cuda_gdn_prologue * prologue` |
| H10 | **перед** `#define GDN_LAUNCH_N(…)` — 124-строчный chunk-dispatch-блок (`if (src_pend == nullptr) { … ggml_cuda_gdn_chunk_sm70(ctx, args); … return; }`), + в `GDN_LAUNCH_N`: `launch_gated_delta_net<KDA, KEEP, REPLAY, false>(… …, REP, {}, stream)` |
| H11 | хвост: `ggml_cuda_op_gated_delta_net` → `impl(ctx, dst, nullptr, nullptr)`; `ggml_cuda_op_gated_delta_net_fused_cache` → `impl(ctx, dst, &cache, nullptr)`; **+** новая функция `ggml_cuda_op_gated_delta_net_fused(…)` (4 строки) |

**Проверка:**
- `grep -c "Prologue" ggml/src/ggml-cuda/gated_delta_net.cu` → 12+;
- `grep -n "ggml_cuda_op_gated_delta_net_fused(" ggml/src/ggml-cuda/gated_delta_net.cu` → определение (1) + вызов в impl (0)… итого: `grep -c "ggml_cuda_op_gated_delta_net_fused" …` → 2 (impl-вызов не нужен; функция определена и объявлена в .cuh);
- `grep -n "ggml_cuda_gdn_chunk_sm70(ctx, args)" ggml/src/ggml-cuda/gated_delta_net.cu` → 1.

---

## 2.11 `ggml/src/ggml-cuda/fattn.cu` — 6 хуков (CRITICAL)

**Контекст v1.1.1:** селектор `ggml_cuda_get_best_fattn_kernel` перестроен
(10 upstream-ханков). Наши якоря, найденные и проверенные в v1.1.1
(дерево @1579b0254): enum L620–624; селектор L644–871 (volta-блок L823–831);
`ggml_cuda_flash_attn_ext_get_alloc_size` L886 (якорь `const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);` ~L902);
диспетчер `ggml_cuda_flash_attn_ext` L922 (switch L924–935); `GGML_CUDA_CC_VOLTA`
определён (common.cuh L52, не изменился).

| Хук | Вставка (v1.1.1-якорь) |
|---|---|
| H1 | после `#include "fattn.cuh"` (начало файла) — 14 строк: 5 std-includes + 3 `extern` (`ggml_cuda_sm70_d256_supported/alloc_size/flash_attn_ext_sm70_d256`) + комментарий. Дословно (чанк `@@ -5,6 +5,20 @@`) |
| H2 | enum `best_fattn_kernel`: после `BEST_FATTN_KERNEL_MMA_F16 = 400,` (L623) — `BEST_FATTN_KERNEL_SM70_D256 = 500, // sm70-attn plugin (fattn-sm70-d256.cu; fork commit be7c77734)` |
| H3 | **после** enum, **перед** `static bool ggml_cuda_fattn_kv_type_supported` (L626) — `static bool sm70_d256_supported(const int cc, const ggml_tensor * dst)` (17 строк; читает op_params+1/+2, требует `cc == GGML_CUDA_CC_VOLTA`) |
| H4 | селектор: в блоке `if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {` (L823) — **первой строкой тела**: `if (sm70_d256_supported(cc, dst)) { return BEST_FATTN_KERNEL_SM70_D256; }` (3 строки + комментарий). ВАЖНО: блок в v1.1.1 использует `ncols2` (не `gqa_ratio_eff`) — остальной код блока не трогаем |
| H5 | alloc_size: после `const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);` (~L902), **перед** `bool need_f16_K = false;` — 6 строк: `if (kernel == BEST_FATTN_KERNEL_SM70_D256) { return ggml_cuda_sm70_d256_alloc_size(dst); }` |
| H6a | **перед** `void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst)` (L922) — 83-строчный `sm70_dump_attn_output` (чанк `@@ -839,6 +883,89 @@`), дословно |
| H6b | диспетчер: в switch — `case BEST_FATTN_KERNEL_SM70_D256: ggml_cuda_flash_attn_ext_sm70_d256(ctx, dst); break;` (после case MMA_F16); после `}` switch — `sm70_dump_attn_output(ctx, dst);` |

**Семантический чек (обязательно, до коммита):** убедиться, что в v1.1.1 пути
early-return селектора не «перехватывают» целевую форму Qwen3.8-27B
(causal mask, без bias/softcap, без kv_rows в prefill-случае):
`ggml_flash_attn_ext_has_bias(dst)` false, `bias_is_indexed` false,
`kv_rows` nullptr (не-unified) → доходит до volta-блока. Для `-kvu` (kv_rows
задан): v1.1.1 возвращает NONE **как и v1.1.0** на Volta — поведение
не изменилось (G04-гейт это покрывает).

**Проверка:**
- `grep -n "SM70_D256" ggml/src/ggml-cuda/fattn.cu` → 5 (extern? нет: enum, H4, H5, case, …) — ориентир ≥4;
- `grep -n "sm70_d256_supported(cc, dst)" ggml/src/ggml-cuda/fattn.cu` → 1;
- `grep -n "sm70_dump_attn_output" ggml/src/ggml-cuda/fattn.cu` → 2 (def + вызов);
- `grep -n "GGML_CUDA_CC_VOLTA" ggml/src/ggml-cuda/fattn.cu` → 1.

---

## 2.12 `ggml/src/ggml-cuda/ggml-cuda.cu` + **`fusion.cu`** — 16 хуков (CRITICAL)

**Главное изменение v1.1.1:** fusion-код вынесен в `fusion.cu`/`fusion.cuh`.
16 наших хуков распределяются: **11 — в ggml-cuda.cu** (якоря почти на месте),
**5 блоков — в fusion.cu** (новые якоря ниже). `fusion.cuh` — новый стоковый
файл, наш; в него добавляется **1 декларация** (H16d-заметка).

### 2.12a. Хуки, остающиеся в `ggml-cuda.cu` (11)

| Хук | Вставка (v1.1.1-якорь, проверен) |
|---|---|
| H1 | `#include "ggml-cuda/allreduce-p2p.cuh" // [sm70-port 968e69a6d]` — после `#include "ggml-cuda/allreduce.cuh"` (L5) |
| H2 | 4 include'а (`q4k-skinny.cuh`, `iq-skinny.cuh`, `q8-skinny.cuh`, `step-prof.h`) — после `#include "ggml-cuda/gated_delta_net.cuh"` (L65), **перед** `#include "ggml-cuda/dsv4-hc.cuh"` |
| H3 | в `struct ggml_backend_cuda_comm_context` — после `try_allreduce_fn try_allreduce = nullptr;` (L1382): `ggml_cuda_p2p_ar * p2p_ar = nullptr; // [sm70-port 968e69a6d]` |
| H4 | в деструкторе — после `NCCL_CHECK(ncclCommDestroy(comm));` (L1405) + `#endif // GGML_USE_NCCL`: `ggml_cuda_p2p_ar_free(p2p_ar); // [sm70-port 968e69a6d] (в форке было в comm_free; в v1.1.0 очистка — в деструкторе)` |
| H5 | в `ggml_backend_cuda_comm_init` — перед `return ret;` (L1663; **в конце** функции, после init-chain): 6 строк (комментарий + `ret->p2p_ar = ggml_cuda_p2p_ar_init(ret->dev_ids.data(), ret->dev_ids.size());`) |
| H6 | в `ggml_backend_cuda_comm_allreduce_tensor` — **перед** `return comm_ctx->try_allreduce(comm_ctx, tensors);` (L1757): 6 строк (P2P-попытка: `if (comm_ctx->p2p_ar != nullptr && ggml_cuda_p2p_ar_allreduce(…)) return true;`) |
| H7 | **начало** `ggml_cuda_mul_mat` (v1.1.1: `static bool ggml_cuda_mul_mat(…)` ~L2214; функция теперь возвращает bool): после `GGML_TENSOR_BINARY_OP_LOCALS`, **перед** `if (ggml_cuda_op_mul_mat_use_fwht(dst) …)`: 15 строк repacked-dispatch (3 `if (ggml_cuda_*_skinny_is_repacked(src0)) { ggml_cuda_mul_mat_*_skinny(ctx, src0, src1, dst); return; }`). **Нюанс v1.1.1:** функция возвращает `bool` (scale-fold), не void — в наших `return;`-ветках возвращаем `return;` без значения: в C++17 это допустимо для bool? **НЕТ** — заменить на `return false;` (scale НЕ применялся в-kernel → false). Это единственное осознанное отклонение от дословности (зафиксировать коммитом/комментарием `// v1.1.1: bool return`) |
| H8 | **между** `ggml_cuda_mul_mat` и `ggml_cuda_mul_mat_id_needs_sync` (v1.1.1-L2298): 111-строчный блок (3 skinny-обёртки + `sm70_skinny_debug_stock` + iq-обёртка с гибридной политикой M>64). Дословно (чанк `@@ -2598,6 +2655,111 @@`); forward-декларации из H7-зоны сюда не дублируем (они идут в начале блока, как в диффе) |
| H9 | **начало** `ggml_cuda_compute_forward` (v1.1.1-L2584), после `{`, перед `switch (dst->op)`: 17-строчный repacked-guard (`GGML_ABORT` при чтении repacked-тензора не-MUL_MAT) |
| — | (H10–H16 — в fusion.cu, ниже) | — |

> **S3-fix (E28, 2026-12-05):** ханк с forward-декларациями skinny-диспетчеров
> (3 комментария + 3 `static void ggml_cuda_mul_mat_*_skinny(…);`, `@@ -2367,6 +2402,13 @@`)
> якорится на конец `ggml_cuda_should_fuse_mul_mat_vec_q` — в v1.1.1 эта функция живёт в
> `fusion.cu` (E13). Слепо следуя якорю, декларации попали в fusion.cu (static + неиспользуемы →
> nvcc warning #177), а места вызова (H7) в ggml-cuda.cu остались без деклараций
> («identifier undefined» ×3). Правильное место: **ggml-cuda.cu, перед `ggml_cuda_mul_mat`**
> (fix `319d93030`).

### 2.12b. Блоки, переезжающие в `fusion.cu` (5)

`fusion.cu` в v1.1.1: `ggml_cuda_should_fuse_mul_mat` L33, `should_fuse_mul_mat_vec_f` L114,
`should_fuse_mul_mat_vec_q` L151, `match_shared_expert` L185,
`check_fusion_memory_ranges` L818, `match_moe_weighted_reduction` L894,
`can_fuse` L1027, `try_fuse` L1956 (экспортируемая; в fusion.cuh).
Видимость — **проверено**: fusion.cu уже включает `gated_delta_net.cuh` (наш, раздел B) и, через `fusion.cuh`→`common.cuh`, `ggml-impl.h` (`ggml_node_has_n_uses`, v1.1.1-L756) и `ggml.h`.
**H0f** (в блок includes fusion.cu): `#include "q4k-skinny.cuh"`, `#include "q8-skinny.cuh"`, `#include "iq-skinny.cuh"` (`// [sm70-port]`) — нужны H10–H12 (`*_is_repacked`) и H16 (`*_mul_mat_gated`); fusion.cu сам их не включает.
**H0g** (после includes fusion.cu): `bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst); // [sm70-port] v1.1.1: pass-through из GDN-prologue dispatch (определение — ggml-cuda.cu, H18)`.

| Хук | Вставка (fusion.cu-якорь) |
|---|---|
| H10 | **`should_fuse_mul_mat`** (L33+): после `GGML_ASSERT(ffn_up && ffn_gate && glu);` — 5 строк: `if (ggml_cuda_q4k_skinny_is_repacked(ffn_up->src[0]) || ggml_cuda_q4k_skinny_is_repacked(ffn_gate->src[0])) { return false; }` (+2 комментария). Дословно (чанк `@@ -2228,6 +2247,12 @@`) |
| H11 | **`should_fuse_mul_mat_vec_f`** (L114+): после извлечения `src0/src1/dst` — 4 строки `if (ggml_cuda_q8_skinny_is_repacked(src0) || q4k || iq) return false;` (чанк `@@ -2305,6 +2330,11 @@`) |
| H12 | **`should_fuse_mul_mat_vec_q`** (L151+): в том же месте, что в v1.1.0 — после `src0/src1/dst`, **перед** `const bool is_mul_mat_id = …` — 4 строки того же вида (чанк `@@ -2338,6 +2368,11 @@`). Дословно сверить: в v1.1.0 хук был **до** `const bool bad_padding_clear` |
| H13 | **`ggml_cuda_match_mul_mat_multi`** (61 строк, чанк `@@ -4208,6 +4387,61 @@`): **вставить целиком как новую функцию сразу после конца `ggml_cuda_match_moe_weighted_reduction`** (в v1.1.0 она стояла после этой функции — так и в v1.1.1, L894+; конец функции найти по `}` перед `static bool ggml_cuda_can_fuse`) |
| H14 | **GDN-prologue-блок** (209 строк: `struct ggml_cuda_sm70_gdn_pending` + `thread_local g_sm70_gdn_pending` + `ggml_cuda_match_gdn_prologue` + `ggml_cuda_sm70_gdn_pro_dispatch`, чанк `@@ -4523,6 +4757,209 @@`): **сразу после конца `ggml_cuda_can_fuse`** (L1027+; в v1.1.0 блок стоял между концом can_fuse и определением try_fuse — в v1.1.1 try_fuse уже ниже, L1956, поэтому блок вставляется **сразу после `can_fuse`**, перед следующим `static` — как в v1.1.0: `return false; }` can_fuse → блок → дальше по файлу). **Одна правка при переносе:** `ggml_cuda_env_flag` в v1.1.1 **static в ggml-cuda.cu** (L149) и не виден из fusion.cu — заменить все три вызова (`LLAMA_SM70_GDN_PROLOGUE`, `LLAMA_SM70_GDN_PROLOGUE_DBG` в match; `LLAMA_SM70_GDN_PROLOGUE_NOCACHE` в dispatch) на локальный аналог: `static const bool enabled = [] { const char * e = getenv("LLAMA_SM70_GDN_PROLOGUE"); return e && e[0] == '1'; }();` (2 строки кода, смысл тот же; зафиксировать комментарием `// v1.1.1: env_flag static in ggml-cuda.cu — local getenv`).
**Видимость зависимостей — проверено:** `fusion.cu` уже включает `gated_delta_net.cuh` (наш, раздел B — там `ggml_cuda_gdn_prologue` и `ggml_cuda_op_gated_delta_net_fused`) и, через `fusion.cuh`→`common.cuh`, `ggml-impl.h` (там `ggml_node_has_n_uses`, v1.1.1-L756) — **дополнительные include не нужны**. |
| H15 | **хуки в `try_fuse`** (L1956+): (a) **перед** `// gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache` / `if (node->op == GGML_OP_GATED_DELTA_NET) {` (L1999) — 6 строк: `if (node->op == GGML_OP_RMS_NORM) { ggml_cuda_match_gdn_prologue(cgraph, i); }` (+комментарий); (b) в том же месте — условие GDN-ветки: `if (node->op == GGML_OP_GATED_DELTA_NET && g_sm70_gdn_pending.gdn != node) {` (+2 строки комментария) |
| H16 | **skinny GLU-тройка** (47 строк, чанк `@@ -4780,6 +5226,53 @@`): в try_fuse, **сразу после** замыкания lambda `auto get_bias_tensor = [](const ggml_tensor * bias_node, …) { … return bias_node->src[1]; };` (v1.1.1 — поиск: `auto get_bias_tensor` внутри try_fuse, ~L2197) — блок `if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes) { … ggml_cuda_q4k_skinny_mul_mat_gated / ggml_cuda_q8_skinny_mul_mat_gated … return 2; }` дословно. Использует `ggml_can_fuse_subgraph` + `ggml_cuda_check_fusion_memory_ranges` — оба видны в fusion.cu ✓ |

### 2.12c. Согласование dispatch: `fusion.cuh` + `ggml-cuda.cu` (H17–H18, **проверено по коду**)

Разрешено «уточнить» из черновика: `git show sm70-v1.1.1:…/ggml-cuda.cu | grep sm70_gdn_pro_dispatch`
→ определение L4921 (в fusion-области, static), вызов **L6049 — в граф-цикле**
(перехват `ggml_cuda_compute_forward`: `bool ok = ggml_cuda_sm70_gdn_pro_dispatch(*cuda_ctx, cgraph, node);`,
за ним `if (!ok) { GGML_LOG_ERROR … } GGML_ASSERT(ok);`). В v1.1.1 та же точка переехала в
**ggml-cuda.cu L3468** (`bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);`).

| Хук | Правка |
|---|---|
| H17 | `fusion.cuh` (в конец, `// [sm70-port 76d71f7cc]`): `bool ggml_cuda_sm70_gdn_pro_dispatch(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, ggml_tensor * node);` — определение H14 (fusion.cu) становится видимым из ggml-cuda.cu (fusion.cuh там уже включён, L31 ✓). Блок H14 в fusion.cu — **целиком** (и match, и dispatch): dispatch вызывает `ggml_cuda_try_gdn_cache_fusion` — **static в fusion.cu** (L412, определён ДО точки вставки ✓) и `ggml_cuda_compute_forward` — из ggml-cuda.cu (H18) — оба места видимы только в fusion.cu. **S3-fix (E29):** определение dispatch в fusion.cу должно быть **non-static** (снять `static` с определения H14) — иначе конфликт с extern-декларацией в fusion.cuh («declared 'extern' and later 'static'»; fix `511cdda4d`); это единственное изменение блока H14 сверх E17 |
| H18 | `ggml-cuda.cu`: (1) L2584 `static bool ggml_cuda_compute_forward(` → `bool ggml_cuda_compute_forward(` — **убрать static** (единственное изменение стоковой сигнатуры всей миграции; коллизий имён в TU нет — проверено; комментарий `// [sm70-port] v1.1.1: non-static — pass-through из GDN-prologue dispatch (fusion.cu)`); (2) L3468: `bool ok = ggml_cuda_sm70_gdn_pro_dispatch(*cuda_ctx, cgraph, node); // [sm70-port 76d71f7cc]` (блок `if (!ok)/GGML_ASSERT(ok)` — как есть). Плюс в fusion.cu — forward-декларация H0g (`bool ggml_cuda_compute_forward(…);`) после includes |

### 2.12d. Проверка (по завершении S2.12)

```bash
cd $DST
# ggml-cuda.cu: 11 хуков + H18
grep -c "allreduce-p2p\|skinny\|step-prof" ggml/src/ggml-cuda/ggml-cuda.cu   # ориентир ≥15
grep -n "p2p_ar" ggml/src/ggml-cuda/ggml-cuda.cu                              # 5+ (member, free, init, attempt, decl)
grep -n "static bool ggml_cuda_compute_forward" ggml/src/ggml-cuda/ggml-cuda.cu  # 0 (static убран, H18)
grep -n "sm70_gdn_pro_dispatch(" ggml/src/ggml-cuda/ggml-cuda.cu               # 1 (граф-цикл, L~3468)
# fusion.cu: 5 блоков + include
grep -n "match_mul_mat_multi\|g_sm70_gdn_pending\|match_gdn_prologue\|skinny_mul_mat_gated\|skinny_is_repacked" ggml/src/ggml-cuda/fusion.cu  # все 5 маркеров
grep -n "skinny.cuh" ggml/src/ggml-cuda/fusion.cu                              # 3 (H0f)
grep -n "ggml_cuda_env_flag" ggml/src/ggml-cuda/fusion.cu                     # 0 (заменено локальным getenv)
# fusion.cuh: декларация
grep -n "sm70_gdn_pro_dispatch" ggml/src/ggml-cuda/fusion.cuh                 # 1 (H17)
# сборка — финальный судья (S3)
```

---

## 3. Сводный grep-маркерный аудит (после всех S2, до S3)

```bash
cd $DST
# 1) все 24 env-переменные на месте (см. 13 §7 / ARCHITECTURE §6):
for v in D256 DECODE DEC_Q4 SPLITS DEC_WMAX D256_DEBUG DEQUANT_FAST IQ_PARITY SKINNY IQ_SKINNY GDN_CHUNK GDN_PROLOGUE STEP_PROF MULTI_SEQ KV_OCC; do
  printf "%-12s %s\n" "$v" "$(grep -rl "LLAMA_SM70_$v" ggml/src src tools common --include='*.*' | wc -l)"
done
# 2) 18 наших новых CUDA-файлов + vendor на месте:
ls ggml/src/ggml-cuda/fattn-sm70-d256.cu ggml/src/ggml-cuda/*skinny* ggml/src/ggml-cuda/allreduce-p2p.* ggml/src/ggml-cuda/gdn-chunk-sm70.* ggml/src/ggml-cuda/step-prof.h ggml/src/ggml-step-prof.h
# 3) CRLF/кодировка не сломали (как в порте — допустимо):
file ggml/src/ggml-cuda/ggml-cuda.cu
```
