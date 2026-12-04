# 99_CHECKLIST_ROLLBACK — чек-листы, гейты, откат, errata

> Дополнение к `00_PLAN.md`. Разделы: 1 — чек-лист P0/S1; 2 — чек-лист S2;
> 3 — аудит маркеров; 4 — критерии гейтов S4 (развёрнуто); 5 — откат (git +
> функциональный); 6 — errata E13–E22 (структурные изменения v1.1.1, записать
> в `sm70/HISTORY/CHANGELOG-sm70.md` на S5.2); 7 — обновление документации.

---

## 1. Чек-лист P0 + S1

### P0
- [ ] $DST: `git status --porcelain` → пусто
- [ ] $DST: `git rev-parse --short sm70-v1.1.1` → `9940af624`
- [ ] $MIR: `git branch --show-current` → `v1.1.1`; `git rev-parse --short HEAD` → `1579b0254`
- [ ] $MIR: `git status --porcelain` → пусто
- [ ] тег `pre-migrate-v1.1.1` создан на sm70-v1.1.1
- [ ] ветка `migrate-v1.1.1` создана и активна
- [ ] флаги сборки сохранены: `/tmp/dst_build_flags.txt` (содержит `CMAKE_CUDA_ARCHITECTURES=70-real`, `GGML_CUDA_FA_QUANTS=all`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=ON`, `GGML_CUDA_COMPRESSION_MODE=size`, `GGML_BLAS_VENDOR=OpenBLAS`, `CMAKE_BUILD_TYPE=Release`)

### S1 (после rsync + git rm)
- [ ] `git status --porcelain | wc -l` ≈ 939 (768 M + 164 A + 7 D)
- [ ] `git status --porcelain | grep -c "^??"` → 0 (всё уже в индексе/рабочем дереве отслеживается; rsync положил файлы, git их видит как M/A)
- [ ] `grep -E "^set\(LLAMA_VERSION_PATCH [0-9]+" CMakeLists.txt` → `1`
- [ ] `grep -E "^set\(GGML_VERSION_MAJOR [0-9]+" ggml/CMakeLists.txt` → `2` (ggml 1.2.0)
- [ ] `ls ggml/src/ggml-cuda/fusion.cu ggml/src/ggml-cuda/fusion.cuh` → есть
- [ ] `ls ggml/src/ggml-cuda/fattn-sm70-d256.cu ggml/src/ggml-cuda/sm70-vendor/ ggml/src/ggml-cuda/gdn-chunk-sm70/` → есть, нетронуты
- [ ] `git status --porcelain ggml/src/ggml-cuda/CMakeLists.txt ggml/src/ggml-cuda/gated_delta_net.cuh .gitignore` → пусто (наши варианты целы)
- [ ] 7 удалённых файлов: `git status --porcelain | grep "^D "` → ровно 7
- [ ] `git add -A && git commit` (имя — в 00_PLAN S1.4)
- [ ] `git show --stat HEAD | head -5` — коммит содержит ~939 файлов

---

## 2. Чек-лист S2 (по каждому файлу)

Для каждого из 12 файлов (порядок S2.1…S2.12):
- [ ] дифф-эталон извлечён: `git diff 29c71bd88 sm70-v1.1.1 -- <файл>`
- [ ] хуки наложены по якорям из `11_HOOKS.md` (текст якоря, не номер строки)
- [ ] **позиция вставки** сверена (структуры/функции, на которые ссылается блок, объявлены выше — урок T24 fix#1)
- [ ] grep-маркеры «Проверка» из соответствующего § — пройдены
- [ ] `git diff --stat HEAD` — только этот файл
- [ ] коммит (имя — в таблице 00_PLAN S2)

Дополнительно для S2.12:
- [ ] `ggml_cuda_mul_mat`-ветки: `return false;` (не `return;`) — v1.1.1 bool-return (E14)
- [ ] в fusion.cu: `ggml_cuda_env_flag` **нет** (заменено локальным getenv, E17)
- [ ] вызов/объявление `ggml_cuda_sm70_gdn_pro_dispatch` согласованы по файлам (11_HOOKS §2.12c)
- [ ] `grep -rn "sm70_gdn_pro_dispatch\|g_sm70_gdn_pending" ggml/src/ggml-cuda/` — все вхождения учтены (def + вызовы)

---

## 3. Аудит маркеров (после всех S2)

```bash
cd /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git
# 24 env-переменные (0 = НЕТ — искать, где потерялась):
for v in D256 DECODE DEC_Q4 SPLITS DEC_WMAX D256_DEBUG DEQUANT_FAST IQ_PARITY \
         SKINNY IQ_SKINNY GDN_CHUNK GDN_PROLOGUE STEP_PROF MULTI_SEQ KV_OCC \
         D256_DUMP; do
  n=$(grep -rl "LLAMA_SM70_$v" ggml/src src tools common 2>/dev/null | wc -l)
  [ "$n" -eq 0 ] && echo "MISS: $v"
done
# SM70_DUMP (без LLAMA_ префикса) и GGML_CUDA_P2P_AR_* (блок D):
grep -rl "SM70_DUMP" ggml/src/ggml-cuda/ | wc -l        # ≥1
grep -rn "GGML_CUDA_P2P_AR" ggml/src/ggml-cuda/allreduce-p2p.cu | wc -l  # ≥1 (env-настройки окна)
# 10 интеграционных точек (13 §4) — по одному маркеру на файл:
grep -l "SM70_D256" ggml/src/ggml-cuda/fattn.cu
grep -l "dequant_sm70" ggml/src/ggml-cuda/convert.cu
grep -l "skinny" ggml/src/ggml-cuda/ggml-cuda.cu
grep -l "q8_skinny_idle_scans" ggml/src/ggml-cuda/common.cuh
grep -l "gdn_chunk" ggml/src/ggml-cuda/gated_delta_net.cu
grep -l "ggml-cuda-gdnchunk" ggml/src/ggml-cuda/CMakeLists.txt
grep -l "sm70_meta_prof" ggml/src/ggml-backend-meta.cpp
grep -l "sm70_ctx_prof" src/llama-context.cpp
grep -l "kv-occ" src/llama-kv-cache.cpp
grep -l "MULTI_SEQ" tools/server/server.cpp
grep -l "slot_ckpt" tools/server/server-context.cpp
grep -l "slot-save-checkpoints" common/arg.cpp common/common.h
```
Критерий: все 13 grep-ов вернули путь; список MISS пуст.

---

## 4. Критерии гейтов S4 (развёрнуто)

> Все прогоны — HUMAN, `LD_LIBRARY_PATH=$DST/build/bin` (правило G06 — урок
> ложного PASS; .so форка в пути = чужой код). Методология A/B — 13 §10:
> длинный контекст = только первые запросы свежих процессов; `llama-completion`
> (не REPL); логпроб-дрейф — против шумового пола того же build.

### G-M1 — kernel harness (self-contained, без модели)
- [ ] `cd $DST && bash verify/run.sh` → **23/23** (standalone `nvcc -arch=sm_70`)
- [ ] maskmd → **8/8**
- [ ] md5-пины ядра не перепинаны (ядро не менялось — если пин упал, это баг, а не «нормально»)

### G-M2 — dequant parity
- [ ] `IQ_PARITY=1 verify/sm70_dequant_parity` → **nbad=0** + sentinel retrieval OK
- [ ] (stock iq3_xxs/iq3_s/iq4_xs upstream не менял — паритет обязан сохраниться;
      если упал — сравнить сток-ядра v1.1.0/v1.1.1 на случайных блоках)

### G-M3 — GDN prologue bit-exact
- [ ] `verify/sm70_gdn_prologue_bitexact.cu` (HUMAN-nvcc) → **0 differ / 16384**

### G-M4 — сток-паритет (все env off)
- [ ] референс: **свежая сток-сборка v1.1.1** (чистое дерево $MIR, тот же конфиг S3;
      в отдельный build-каталог, напр. `build-stock-v1.1.1`)
- [ ] порт-сборка с `LLAMA_SM70_D256=0` (+ все остальные sm70-env off)
- [ ] один и тот же запрос (пресет из DEV_llama/*.ini), 1GPU → last-token logprobs
      **bit-identical**
- [ ] TP2-прогон (P2P off-пути не участвуют при env off? — P2P allreduce активен
      **всегда** (не env-gated) — в G-M4 TP2-сравнение делать **только** если сток-
      сборка тоже на P2P… **уточнить**: P2P-проводка (H5/H6) не gated — сток v1.1.1
      на V100 без P2P упадёт в NCCL (B01). Поэтому: G-M4 TP2-часть = сравнение
      порт(P2P) против порт(P2P выключен флагом, если есть) — **если** флага нет,
      G-M4 ограничивается 1GPU, TP2 закрывает G-M5(b))

### G-M5 — функционал (Qwen3.8-27B GSQ-RCO-IQ3_S-mtp, INI-пресеты)
- [ ] (a) 1GPU: prefill+decode, `D256=1` → `SM70 D256 ACCEPT` в логе, токены валидны
- [ ] (b) TP2: prefill 22k — P2P allreduce активен (log `[p2p-ar]`/степ-проф AR-время),
      **без** NCCL-краша, prefill ≈ G08-уровня (1239 t/s @22k, ±10%)
- [ ] (c) `-kvu -np 4` (1GPU и TP2): greedy ids при `MULTI_SEQ=1` == `=0`-сток-пути
      (по смыслу G04: unified-pool mask-driven корректен)
- [ ] (d) slot-ckpt (G10): `--slot-save-checkpoints N` save → `.ckpt` sidecar;
      restore → checkpoints восстановлены; порча байта → CRC-ошибка в логе;
      restore без sidecar = сток-поведение

### G-M6 — perf sanity
- [ ] prefill 22k: порт v1.1.1 vs v1.1.0-порт-цифры (1554 t/s TP2 / 1404 сток-
      v1.1.0-эталон) — отклонение ≤5%
- [ ] prefill 174k: 870 t/s (TP2) ±5%
- [ ] decode — только парой по одному промпту (MTP-acceptance-зависимость)

**FAIL-процедура:** стоп → симптом по `13_sm70_integration.md` §10 и
`sm70/START/BLOCKS-sm70.md` §2 (симптом → блок) → диагностика (STEP_PROF/
SM70_DUMP/KV_OCC уже в порту) → фикс отдельным коммитом на migrate-v1.1.1 →
повтор гейта.

---

## 5. Откат

### 5.1 Git-откат (полный, в любой момент до S5.1)
```bash
cd $DST
git checkout sm70-v1.1.1          # ветка цела (9940af624)
git branch -D migrate-v1.1.1      # отбрасываем миграцию
# тег pre-migrate-v1.1.1 — страховка, если см70-v1.1.1 тоже задет
git reset --hard pre-migrate-v1.1.1
```
### 5.2 Частичный откат (конкретный файл/блок)
Коммиты S2.1…S2.12 линейны: `git revert <hash S2.x>` или `git reset --hard`
на предыдущий S2-коммит (до merge в sm70-v1.1.1).
### 5.3 Функциональный откат (без пересборки — на работающем бинарнике)
Все sm70-пути env-gated: `LLAMA_SM70_D256=0` (+ `DEQUANT_FAST=0`, `SKINNY=0`,
`IQ_SKINNY=0`, `GDN_CHUNK=0`, `STEP_PROF` unset, …) = сток v1.1.1-поведение.
Исключение: P2P allreduce не env-gated (нужен для TP2 на V100, B01) и
`--slot-save-checkpoints 0` (default) = sidecar выключен.
### 5.4 После S5.1 (merge ff в sm70-v1.1.1)
Откат = `git reset --hard pre-migrate-v1.1.1` (+ пересборка). Push отменённой
ветки: `git push origin +pre-migrate-v1.1.1:refs/heads/sm70-v1.1.1` (только по
решению HUMAN).

---

## 6. Errata E13–E22 (внести в `sm70/HISTORY/CHANGELOG-sm70.md` на S5.2)

> Формат как E1–E12: № / расхождение / последствие. [ИСПР.] = учтено в плане.

| # | Расхождение (найденно при анализе v1.1.1) | Последствие / действие |
|---|---|---|
| E13 | **Fusion-код вынесен** из `ggml-cuda.cu` в новые `fusion.cu`/`fusion.cuh` (1901→35 строк); `ggml_cuda_try_fuse` теперь не static (fusion.cuh); добавлена `ggml_cuda_fusion_add_alloc_deps` (вызов из graph_optimize) | 5 sm70-блоков (should_fuse×3, match_mul_mat_multi, GDN-prologue+try_fuse-хуки) переносятся в fusion.cu [ИСПР. — 11_HOOKS §2.12] |
| E14 | `ggml_cuda_mul_mat`/`ggml_cuda_mul_mat_id` теперь возвращают **bool** (scale-fold, NVFP4) | хук-ветки `return;` → `return false;` (scale не fold-ится в skinny-пути) [ИСПР.] |
| E15 | fattn-селектор: `gqa_ratio_eff` → `ncols2` (новый хелпер `…_get_ncols2`); +early-return (indexed bias / kv_rows+mask / softcap); enum +`NONE=0`; +`compact_mask` | D256-хук перекрачен в начало volta-блока; семантика kv_rows на Volta не изменилась (NONE как в v1.1.0) [ИСПР.] |
| E16 | `warp_reduce_sum` — второй template-параметр `only_lane0_is_used` (default false); GDN replay-ветка upstream теперь `<lanes_per_col, true>` | наши `warp_reduce_sum<warp_size>(…)` — не трогать (default) [ИСПР.] |
| E17 | `ggml_cuda_env_flag` — **static в ggml-cuda.cu** (L149), не виден из fusion.cu | GDN-prologue: локальный `getenv`-аналог (2 env) [ИСПР.] |
| E18 | fattn-common.cuh: typedef `fattn_kernel_t` + параметр `fattn_bias_indexed bias`; `vec_dot_KQ_t` на `GGML_CUDA_RESTRICT`; `GGML_CUDA_RESTRICT` перенесён в common.cuh:160 | наши fattn-sm70-* эти API **не используют** (проверено) — ничего делать [ИСПР.] |
| E19 | convert.cu: `dequantize_block_q8_0_f16` +`has_rows` (rows-конверсии); convert.cuh: +`to_fp16_rows_cuda_t` | наши iq3_xxs/iq3_s/iq4_xs-функции не тронуты; G-M2 обязателен [ИСПР.] |
| E20 | `server_slot`: +`set_batch_decision`; `decision.order`→`decision.span`; `server_batch`: +`set_span/set_attn_scope` | sidecar-блок не зависит; тип `checkpoints` не изменился (`list<shared_ptr<const…>>`, server-slot-sched.h:25) [ИСПР.] |
| E21 | `ggml_cuda_flash_attn_ext_f16_extra_data` + `get_f16_extra_data` — **не изменились** | контроль пройден, ничего делать |
| E22 | squash-база $DST не содержала 3 файла v1.1.0 (benches log / build-xcframework.sh / IDEWorkspaceChecks.plist) | после S1 появятся как A — ничего делать |

---

## 7. Обновление документации (S5.2, внутри docs_llama.cpp/)

- [ ] `sm70/HISTORY/CHANGELOG-sm70.md`: раздел «Миграция v1.1.0→v1.1.1» —
      таблица коммитов (S1–S5 + фиксы), ссылки на `migrate_to_v1.1.1/`, errata E13–E22
- [ ] `sm70/START/ARCHITECTURE-sm70.md` §8: пометка «база v1.1.1» + правило
      «fusion.cu — дом fusion-хуков с v1.1.1»
- [ ] `sm70/START/SPEC-sm70.md`: статусы гейтов G02/G08/G10 → «повторить на v1.1.1»
      (G-M1…G-M6)
- [ ] `00_INDEX.md`: строка «Состояние» — pass 8: миграция v1.1.1 (план в
      `migrate_to_v1.1.1/`, статус: план готов / выполнен)
- [ ] `13_sm70_integration.md` §2/§3: $DST-ветка, версия, гейты-статусы
- [ ] `sm70/md-files-dev.md`: пометка о папке `migrate_to_v1.1.1/`
