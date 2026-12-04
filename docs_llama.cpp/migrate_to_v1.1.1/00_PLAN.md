# 00_PLAN — мигрирование sm70-порта с v1.1.0 на v1.1.1 (master-план)

> **Статус:** план готов (анализ 2026-12-05, сверено по git-деревам обоих репозиториев).
> **Что это:** точная последовательность этапов/подзадач для вливания изменений
> v1.1.1 из зеркала в $DST с сохранением всех sm70-наработок (ветка sm70-v1.1.1).
> Метод — **file-swap без git-merge** (по решению: «не нужно сильных усложнений
> со сливом веток через git»). См. также: `10_FILE_MAP.md` (классификация всех
> файлов), `11_HOOKS.md` (инструкции по 12 конфликтным файлам, построчно),
> `99_CHECKLIST_ROLLBACK.md` (чек-листы, гейты, откат, errata).

---

## 1. Источники и точки (сверено 2026-12-05)

| Символ | Путь | Состояние (проверить на P0) |
|---|---|---|
| **$MIR** | `/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_mirror.git` | ветка **v1.1.1 @ `1579b0254`** (= тег `v1.1.1`; аннотированный тег `731c011799` → тот же коммит). **НЕ master**: master @ `34bb65674` — дальше релиза, в эту миграцию **не входит** (решение: мигрируем на v1.1.1, не на master). |
| **$DST** | `/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git` | ветка **sm70-v1.1.1 @ `9940af624`**, рабочая область чистая |
| база форка | тег `v1.1.0` в $MIR: `1715275226`, tree `edfc268` | дерево $DST-основания (squash `29c71bd88`) = этому дереву **минус 3 файла** (см. 10_FILE_MAP §E4): `benches/dgx-spark/run-aime-120b-t8-x8-high.log`, `build-xcframework.sh`, `examples/llama.swiftui/llama.swiftui.xcodeproj/project.xcworkspace/xcshareddata/IDEWorkspaceChecks.plist` |
| $SRC (см70-attn) | `7dir__sm70-attn_mirror.git` @ `ae5af75c4` | **не нужен** для миграции (источник сверок только) |

### 1.1 Почему git-merge невозможен (коротко)

История $DST — squash-импорт: root `29c71bd88` = дерево v1.1.0 одним коммитом,
общих предков с upstream нет (`git merge-base sm70-v1.1.1 <upstream>` пуст).
`git merge --allow-unrelated-hirtual-histories` дал бы «всё против всего»
(940×254 файлов) без смысла. Поэтому: **копируем дерево v1.1.1 поверх, хуки
переносим вручную hunk-by-hunk** — тот же метод, которым был сделан сам порт
(13 §4, ARCHITECTURE §8).

### 1.2 Размеры задачи (факты из diff-ов)

| | v1.1.0 → v1.1.1 (upstream) | база → sm70-v1.1.1 (наши) |
|---|---|---|
| коммитов | 203 | 90 (из них sm70-сущностные — T01–T26) |
| файлов | **940**: 768 M, 161 A, 7 D, 4 R | **254**: 239 A (новые), 15 M (изменённые стоковые) |

Пересечение (то, что меняли **оба**): **12 файлов** → ручное наложение хуков
(`11_HOOKS.md`). Только наши (upstream не трогал): **3 файла** → оставляем наш
вариант. Столкновений по именам между «наши новые» и «upstream новые» — **0**.
Удаления/переименования upstream (openvino/hip/hexagon/ui) — **не касаются** наших
файлов (проверено).

### 1.3 Две структурные перестройки v1.1.1, определяющие план

1. **Fusion-код вынесен из `ggml-cuda.cu` в новые `fusion.cu`/`fusion.cuh`**
   (upstream: 1901 строка в `ggml-cuda.cu` → 35). Сюда ушли
   `ggml_cuda_should_fuse_*`, `ggml_cuda_match_moe_weighted_reduction`,
   `ggml_cuda_can_fuse`, `ggml_cuda_try_fuse` (+ новая функция
   `ggml_cuda_fusion_add_alloc_deps`). Из 16 наших хуков в `ggml-cuda.cu`
   **5 блоков переносятся в `fusion.cu`** (S2.12, `11_HOOKS.md` §2.12).
2. **Реконструкция селектора `ggml_cuda_get_best_fattn_kernel`** в `fattn.cu`:
   `gqa_ratio_eff` → `ncols2` (новый хелпер `..._get_ncols2`), новые early-return
   пути (indexed bias, kv_rows+mask, logit softcap). Наш D256-хук перекрачивается
   на **начало того же volta-блока** — семантика не меняется: пути, которые в
   v1.1.0 не доходили до volta-блока (kv_rows на Volta → NONE), в v1.1.1 те же.
   (Проверено: в v1.1.1 `if (kv_rows) { if (!(... turing_mma_available(cc) && mask)) return NONE; ...}` —
   на V100 идентично v1.1.0; D256 достижим только там, где был достижим.)

Всё остальное — аддитивные изменения upstream (новые модели, topk-moe, snake,
compact-mask, PDL/CC-оптимизации, ui, CI), которые просто копируются.

---

## 2. Карта рисков (сводка; детали — `11_HOOKS.md`)

| Риск | Файл | Почему | Митигация |
|---|---|---|---|
| **CRITICAL** | `ggml/src/ggml-cuda/ggml-cuda.cu` + **`fusion.cu`** (новый) | 5 из 16 хуков меняют дом (fusion.cu); upstream переписал mul_mat/mul_mat_id-область (−337 строк) и вынес fusion | построчная инструкция §2.12; каждый хук — с якорем по **функции**, не по строке; гейты G-M1/G-M5 |
| **CRITICAL** | `ggml/src/ggml-cuda/fattn.cu` | селектор перестроен (10 upstream-ханков в селекторе); 6 наших хуков в этой же функции | перекрачивание §2.11: enum, predicate, селектор, alloc_size, switch, dumper — все якоря найдены и проверены в v1.1.1 |
| MEDIUM | `ggml-cuda/gated_delta_net.cu` | 11 наших хуков (Prologue-шаблон, chunk-dispatch); upstream — 2 однострочных `warp_reduce_sum<lanes_per_col, true>` рядом (не пересекаются) | §2.10; компиляция + G-M3 |
| MEDIUM | `tools/server/server-context.cpp` | 321-строчный sidecar-блок + 2 хука; upstream: +метод `set_batch_decision` в `struct server_slot`, `decision.order`→`decision.span` | якоря проверены в v1.1.1 (L2823/3246/3315); §2.9 |
| MEDIUM | `src/llama-context.cpp` | decode-проба step-prof; upstream изменил тело decode (ниже нашей вставки) | якорь = начало `decode()` (v1.1.1 L2152); §2.8 |
| MEDIUM | `ggml/src/ggml-backend-meta.cpp` | 18 upstream-ханков, но все **до** наших зон (graph_compute/subgraph-цикл не тронуты) | §2.7; якоря L2208/L2688 |
| LOW | `convert.cu`, `common.cuh`, `llama-kv-cache.cpp`, `server.cpp`, `arg.cpp`, `common.h` | зоны не пересекаются; якоря найдены в v1.1.1 | §2.1–2.6 |
| — | `ggml-cuda/CMakeLists.txt`, `gated_delta_net.cuh`, `.gitignore` | **upstream не менял** → оставляем наш вариант как есть (в rsync исключены) | S1.1 |

**Глобальный функциональный откат всегда доступен**: все sm70-пути env-gated
(`LLAMA_SM70_D256=0` … = сток v1.1.1) — 13 §4, «золотое правило».

---

## 3. Этапы и подзадацы

> Порядок строгий: P0 → S1 → S2 → S3 → S4 → S5. Каждый шаг S2 — **отдельный
> git-коммит** (имена заданы ниже) — это и bisect, и частичный откат.
> Сборка/прогон (S3/S4) — за HUMAN (D4). Агент — только grep/ls/diff/copy/patch.

### Этап P0 — Подготовка (10 мин)

| # | Подзадача | Команда / критерий |
|---|---|---|
| P0.1 | Чистота $DST | `cd $DST && git status --porcelain` → пусто; `git rev-parse --short sm70-v1.1.1` → `9940af624` |
| P0.2 | $MIR на v1.1.1 (не master!) | `cd $MIR && git rev-parse --short HEAD` → `1579b0254`; `git branch --show-current` → `v1.1.1`; `git status --porcelain` → пусто |
| P0.3 | Страховочный тег | в $DST: `git tag pre-migrate-v1.1.1 sm70-v1.1.1` |
| P0.4 | Рабочая ветка | в $DST: `git checkout -b migrate-v1.1.1 sm70-v1.1.1` |
| P0.5 | Зафиксировать конфиг сборки | `grep -E "^(GGML_CUDA|CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|GGML_BLAS|GGML_NATIVE|LLAMA_BUILD)" $DST/build/CMakeCache.txt > /tmp/dst_build_flags.txt` (флаги для S3; эталон — текущий $DST/build) |

### Этап S1 — Swap дерева (928 «скучных» файлов)

| # | Подзадача | Команда / критерий |
|---|---|---|
| S1.1 | Копирование v1.1.1-дерева в $DST | см. команду ниже. Исключены ровно 3 файла-«наших» (upstream их не менял) — иначе затрём sm70-правки. `rsync` **без `--delete`**: наши 239 новых файлов (fattn-sm70-*, *-skinny, allreduce-p2p, gdn-chunk, sm70-vendor, ggml-step-prof.h, step-prof.h, verify/, docs_llama.cpp/) в $MIR отсутствуют и остаются на месте. |
| S1.2 | Удалить 7 upstream-удалённых файлов | `git rm` списка из `10_FILE_MAP.md` §C (openvino×3, hip×1, ui×2, ggml-openvino README) |
| S1.3 | Контроль | (a) `git status --porcelain | wc -l` — ожидаемо **≈939** = 768 M (все upstream-изменённые; 12 конфликтных тоже M — в них v1.1.1-базис) + 164 A (161 upstream-новых + 3 «появившихся» из E4) + 7 D (git rm, staged); наши 3 исключённых и 239 наших новых — **не видны** в статусе; (b) версия: `grep LLAMA_VERSION_PATCH CMakeLists.txt` → `1`; `grep GGML_VERSION_MAJOR ggml/CMakeLists.txt` → `2`; (c) новые файлы на месте: `ls ggml/src/ggml-cuda/fusion.cu ggml/src/ggml-cuda/fusion.cuh`; (d) наши новые нетронуты: `git status --porcelain ggml/src/ggml-cuda/fattn-sm70-d256.cu` → пусто |
| S1.4 | Коммит | `git add -A && git commit -m "migrate-v1.1.1: S1 — tree swap (upstream v1.1.1 files only; sm70 files excluded)"` |

Команда S1.1 (точно):

```bash
MIR=/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_mirror.git
DST=/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git
rsync -a \
  --exclude='.git' \
  --exclude='ggml/src/ggml-cuda/CMakeLists.txt' \
  --exclude='ggml/src/ggml-cuda/gated_delta_net.cuh' \
  --exclude='.gitignore' \
  "$MIR/" "$DST/"
```

Почему безопасен: зеркало чистое (git status пусто), build/ в нём нет,
`--delete` не используется. Единственное, что rsync перезапишет из наших —
те 3 файла, что в `--exclude` (их и не трогаем), и 12 конфликтных (им как раз
нужен v1.1.1-базис).

### Этап S2 — Перенос sm70-хуков (12 файлов, 12 коммитов)

Порядок — от LOW к CRITICAL (сначала «безопасные» коммиты, чтобы к концу
оставались только два сложных). **Полные инструкции по каждому файлу —
`11_HOOKS.md`; ниже только порядок, имена коммитов и ключевые проверки.**

| # | Файл | Блок sm70 | Хуки (размер) | Коммит |
|---|---|---|---|---|
| S2.1 | `common/common.h` | H (флаг) | 1 строка (n_slot_save_checkpoints) | `migrate-v1.1.1: S2.1 common.h — n_slot_save_checkpoints` |
| S2.2 | `common/arg.cpp` | H (флаг) | 10 строк (--slot-save-checkpoints) | `... S2.2 arg.cpp — --slot-save-checkpoints` |
| S2.3 | `tools/server/server.cpp` | E | 52 строки (MULTI_SEQ/DEC_WMAX) | `... S2.3 server.cpp — auto MULTI_SEQ/DEC_WMAX` |
| S2.4 | `ggml/src/ggml-cuda/common.cuh` | B | 4 строки (q8_skinny_idle_scans) | `... S2.4 common.cuh — q8_skinny_idle_scans` |
| S2.5 | `ggml/src/ggml-cuda/convert.cu` | B | include + 2 хелпера + 3 dispatch (≈37) | `... S2.5 convert.cu — DEQUANT_FAST dispatch` |
| S2.6 | `src/llama-kv-cache.cpp` | E | 13 строк (KV_OCC probe) | `... S2.6 llama-kv-cache.cpp — KV_OCC probe` |
| S2.7 | `ggml/src/ggml-backend-meta.cpp` | D | 5 ханков (step-prof host) | `... S2.7 ggml-backend-meta.cpp — step-prof hooks` |
| S2.8 | `src/llama-context.cpp` | D | 2 ханка (ctx-проба) | `... S2.8 llama-context.cpp — ctx step-prof probe` |
| S2.9 | `tools/server/server-context.cpp` | H | 321 строк (sidecar) + 2 хука | `... S2.9 server-context.cpp — slot-ckpt sidecar` |
| S2.10 | `ggml/src/ggml-cuda/gated_delta_net.cu` | C | 11 ханков (Prologue + chunk) | `... S2.10 gated_delta_net.cu — GDN prologue+chunk hooks` |
| S2.11 | `ggml/src/ggml-cuda/fattn.cu` | **A** | 6 хуков (enum/predicate/selector/alloc/switch/dumper) | `... S2.11 fattn.cu — SM70 D256 routing` |
| S2.12 | `ggml/src/ggml-cuda/ggml-cuda.cu` + `fusion.cu` | **B+D+C** | 16 хуков, из них 5 блоков → `fusion.cu` | `... S2.12 ggml-cuda.cu+fusion.cu — skinny/P2P/GDN-pro hooks` |

Правила при переносе (из ARCHITECTURE §8 + уроки T24):
- текст хука берём **дословно** из истории sm70-v1.1.1 (команда-извлечение — в
  `11_HOOKS.md` для каждого хука), хэши форка в комментариях сохраняем;
- якорим **по функции/строкам контекста**, не по номерам строк (номера в
  `11_HOOKS.md` — справочные, для v1.1.1 @ 1579b0254);
- **позиция вставки** — сверять: блок должен остаться после всех типов, на
  которые ссылается (урок T24 fix#1: struct server_slot);
- тип `server_prompt::checkpoints` в v1.1.1 = `list<shared_ptr<const ...>>`
  (server-slot-sched.h:25, **не изменился**) — адаптация T24 fix#2 действует;
- CRLF в хуках не «лечим» (как в порте — решение HUMAN при merge, D12-заметка);
- после каждого файла — grep-маркеры из `11_HOOKS.md` (каждый § заканчивается
  «Проверка»); после S2.12 — полный grep-маркерный аудит (99 §3).

### Этап S3 — Сборка (HUMAN)

| # | Подзадача | Команда / критерий |
|---|---|---|
| S3.1 | Ре-конфиг (один конфиг, как E5: 70-real, NCCL, GRAPHS, FA_QUANTS=all, FA=ON, OpenBLAS, Release) | ре-конфиг **в существующем** `$DST/build` (каша cmake-глобов подхватит fusion.cu автоматически; ggml bump 1.1→1.2 требует пере-конфига всё равно): `cmake -B build -S . ` с теми же флагами, что в `/tmp/dst_build_flags.txt` (P0.5). Если что-то из флагов поменяло имя в v1.1.1 — свериться с `cmake -L build | grep -i ggml`. |
| S3.2 | Сборка | `cmake --build build -j$(nproc)` (ccache включён) |
| S3.3 | Критерий | **0 ошибок**. Ожидание: предупреждения (CRLF-хуки, новые warning-запреты v1.1.1 — `LLAMA_ALL_WARNINGS=ON` уже в кахе; если warning→error — фикс минимальный, отдельный коммит `S3-fix`). |
| S3.4 | Артефакты | `build/bin/llama-server`, `llama-cli`, `llama-completion` на месте; `llama-server --version` → v1.1.1 |
| S3.5 | Коммит фиксов (если были) | `git add -A && git commit -m "migrate-v1.1.1: S3 — build fixes"` |

### Этап S4 — Валидация (HUMAN; критерии — 99 §4)

Порядок: сначала self-contained harness (быстро, без модели), потом сток-паритет,
потом функционал, потом perf.

| # | Гейт | Что | Критерий PASS |
|---|---|---|---|
| G-M1 | kernel harness | `bash verify/run.sh` | 23/23 + maskmd 8/8 (md5-пины ядра **действительны**: `fattn-sm70-d256-kernel.cu` не менялся) |
| G-M2 | dequant parity | `verify/sm70_dequant_parity` (`IQ_PARITY=1`) | nbad=0 (сток-ядра iq3_xxs/iq3_s/iq4_xs upstream **не менял** — паритет должен сохраниться) |
| G-M3 | GDN prologue bit-exact | `verify/sm70_gdn_prologue_bitexact.cu` (HUMAN-nvcc, как при G06) | 0 differ / 16384 |
| G-M4 | сток-паритет | **свежая сток-сборка v1.1.1** (без sm70-хуков — чистый $MIR-дерево, тот же конфиг) как референс; все env off (`D256=0` …); идентичный запрос | bit-identical last-token logprobs; логпроб-дрейф судится по шумовому полу build-против-себя (методология 13 §10 — **не** по 1e-3). ВНИМАНИЕ: старая v1.1.0-база (build-sm70) **не годится** — сток-ядра сменились. |
| G-M5 | функционал | Qwen3.8-27B (GSQ-RCO-IQ3_S-mtp), INI-пресеты из корня DEV_llama | (a) `D256=1` prefill+decode ACCEPT в логе; (b) TP2 — P2P allreduce, без NCCL-краша (G08-повтор); (c) `-kvu -np 4` ids ON==OFF (G04-повтор); (d) slot-ckpt: save/restore `.ckpt`, CRC-ошибка при порче, restore без sidecar = сток (G10) |
| G-M6 | perf sanity | те же промпты 22k/174k, 1GPU+TP2 | prefill в пределах **±5%** от v1.1.0-порт-цифр (1554/870 t/s); decode-столбцы — только парой по одному промпту (MTP-acceptance) |

Любой FAIL → стоп, диагностика по `13_sm70_integration.md` §10 (симптом → блок)
+ `sm70/START/BLOCKS-sm70.md` §2; фикс — отдельным коммитом на migrate-v1.1.1.

### Этап S5 — Завершение

| # | Подзадача | Команда / критерий |
|---|---|---|
| S5.1 | Слияние в sm70-v1.1.1 | `git checkout sm70-v1.1.1 && git merge --ff-only migrate-v1.1.1` (migrate-ветка — прямой наследник, ff-чистый) |
| S5.2 | Обновление sm70-документов | `CHANGELOG-sm70.md` — новый раздел «Миграция на v1.1.1» (коммиты S1–S5); errata **E13–E17** (список в 99 §6); `00_INDEX.md` — строка состояния; `13_sm70_integration.md` §2/§3 (ветка, гейты); `md-files-dev.md` — пометка. Коммит `sm70-port: M1 — docs: миграция v1.1.0→v1.1.1 (план выполнен)` |
| S5.3 | Push (по решению HUMAN) | `git push origin sm70-v1.1.1` (и при желании `git push origin migrate-v1.1.1`) |
| S5.4 | Инвентаризация | тег `pre-migrate-v1.1.1` **оставить** (точка отката); тег `post-migrate-v1.1.1` на голове; ветка migrate-v1.1.1 удалить |

---

## 4. Оценка трудозатрат

| Этап | Время | Кто |
|---|---|---|
| P0 | 10 мин | агент |
| S1 | 30 мин (rsync + контроль) | агент (команды S1.2–S1.4) / HUMAN запуск rsync |
| S2 | 4–6 ч (12 файлов; S2.11–S2.12 — 2–3 ч из них) | агент (patch) + HUMAN (коммиты/сверка) |
| S3 | 1–2 h (первая полная сборка CUDA) | HUMAN |
| S4 | 1–2 дня (модель, TP2, прогоны — свой пайплайн HUMAN, D11) | HUMAN |
| S5 | 1 h | агент + HUMAN |

---

## 5. Чего НЕ делаем (явные решения)

1. **Не берём $MIR/master** (34bb65674) — только ветку v1.1.1 (=тег). Следующая
   миграция (v1.1.2/master) — отдельный план тем же методом.
2. **Не делаем git-merge/graft** историй (1.1) — file-swap.
3. **Не чистим** CRLF, editorconfig, LUT-дубликаты (iq-skinny.cuh:43 🔒) —
   локи из ARCHITECTURE §8/10.
4. **Не трогаем** `verify/run.sh` md5-пины (ядро не менялось — re-pin не нужен,
   T22).
5. **Не обновляем** INI-пресеты/скрипты запуска в DEV_llama (вне $DST) до PASS
   G-M4; после — по решению HUMAN.
6. **Не переносим** sm70gui/bench/debug-скрипты/XQA/FP8/paged (D8/D10/T25 —
   дефолт: нет).
