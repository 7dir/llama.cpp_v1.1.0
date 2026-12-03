# md-files-dev.md — перечень md-файлов проекта DEV_llama (обновлено 2026-12-03)

> Инвентаризация всех `.md`: **наши** (порт sm70) + **стоковые** (upstream llama.cpp v1.1.0).
> `2026-12-03`: документы разложены по блокам (вариант Б): `START/` `HISTORY/` `REFERENCE-FORK/` `DEEP-DIVES/` `ARCHIVE/`.
> `2026-11-30/12-02`: код-репо `$DST` очищено от dev-доков (git `ba2222f`, `62dc47a`).
> `$DST = 7dir__llama.cpp_v1.1.0.git` (ветка `sm70-port`) · `$SRC = 7dir__sm70-attn_mirror.git` (форк-источник: обновлённое зеркало автора sm70-attn, main @ ae5af75c4; устарели: `7dir__sm70-attn.git`, `7dir__sm70-attn.git_BAD`) ·
> `$MDs = DEV_DOCs__7dir__llama.cpp_v1.1.0.git/MDs` (документация, вне кода).
> Пометки: 🔴 ОБЯЗАТЕЛЬНО (агент/разработчик) · 🟡 полезно/референс · ⚪ сток (не трогаем) · 🗄 архив.

## 1. Корень DEV_llama (вне репо)

| Файл | Роль |
|---|---|
| `MDs/README.md` | 🟡 карта входа: структура `$MDs`, быстрые действия |
| `md-files-dev.md` | 🟡 этот файл: инвентаризация md |

## 2. $MDs — ФАЙЛЫ ИСТИНЫ порта (START/, D12)

| Файл | Кто про что |
|---|---|
| 🔴 `START/RALPH-LOOP.md` | **СТАРТ СЮДА**. Цикл агента: «Промпт для нового окна» (копировать целиком), жёсткие запреты, правила `старт`/`стоп`, сборка HUMAN (RUN_TENSOR_0..3), текущее состояние |
| 🔴 `START/SPEC-sm70.md` | **ЧТО ДЕЛАТЬ**: список задач T01–T25 + гейты G00–G10, сводка статусов, команда проверки у каждой задачи |
| 🔴 `START/ARCHITECTURE-sm70.md` | **КАК РАБОТАЕТ**: 2 mermaid-диаграммы (сток/порт), файлы по блокам, env-таблица (24), интеграционные точки для rebase, **§8 «Как добавить фичу / зафиксировать баг»**, провенанс, known issues |
| 🔴 `START/BLOCKS-sm70.md` | **РЕЕСТР БЛОКОВ A–H**: файлы/задачи/гейты/env/статус + таблица «симптом → блок» для отладки |

### $MDs — история (HISTORY/)

| Файл | Кто про что |
|---|---|
| 🔴 `HISTORY/CHANGELOG-sm70.md` | **ИСТОРИЯ**: коммиты с файлами, хэши форка, решения D1–D12, статус гейтов, не-переносимое, errata E1–E12, блокеры (append-only) |
| 🗄 `HISTORY/JOURNAL-sm70.md` | архив процесса: датированные записи, промежуточные состояния, ложный PASS G06, итерации B01 (агент читает хвост) |
| 🗄 `HISTORY/BLOCKED.md` | реестр блокеров: B01 [DONE] — NCCL без sm_70 → нативный P2P |

### $MDs — референсы (REFERENCE-FORK/)

| Файл | Кто про что |
|---|---|
| 🟡 `REFERENCE-FORK/PORTING-SM70.md` | переработанный шаг-за-шагом план порта + errata-таблица (референс; errata E1–E12 продублированы в CHANGELOG §5) |
| 🟡 `REFERENCE-FORK/README-sm70-attn.md` | README форка sm70-attn (референс) |
| 🟡 `REFERENCE-FORK/README-sm70.md` | документация порта: base v1.1.0, quickstart, tooling, лиценз (LICENSE-tilelang E8), commit chain |

### $MDs — деп-дивы (DEEP-DIVES/)

| Файл | Кто про что |
|---|---|
| 🟡 `DEEP-DIVES/sm70-attn-d256-prefill-limit.md` | деп-дива: D256 prefill (Split-D/SplitKV3) |
| 🟡 `DEEP-DIVES/sm70-decode-tc-port-plan.md` | деп-дива: TC decode (w≥2) |
| 🟡 `DEEP-DIVES/sm70-determinism-findings.md` | деп-дива: детерминизм/нандетерминизм-фиксы |
| 🟡 `DEEP-DIVES/sm70-gdn-prologue-fusion.md` | деп-дива: GDN chunked + prologue |
| 🟡 `DEEP-DIVES/sm70-kvu-mask-driven.md` | деп-дива: unified KV / mask-driven |
| 🟡 `DEEP-DIVES/sm70-perf-inventory.md` | деп-дива: perf-инвентарь форка (референс-цифры) |
| 🟡 `DEEP-DIVES/sm70-diagram-stock-vs-port.md` | T26: 2 mermaid — сток v1.1.0 vs порт (env-gated ветки по блокам) |
| 🟡 `DEEP-DIVES/sm70-diagram-blocks-tasks-files.md` | T26: mermaid — блоки A–H ↔ задачи ↔ файлы ↔ гейты |
| 🟡 `$DST/ggml/src/ggml-cuda/sm70-vendor/README.md` | vendor-каталог (CuTe/CUTLASS/FA2-headers, лицензии) — живёт в коде |

### $MDs — архив (ARCHIVE/)

| Файл | Кто про что |
|---|---|
| 🗄 `ARCHIVE/PORTING-SM70-TO-V1.1.0.md` | старый план порта (предшественник REFERENCE-FORK/PORTING-SM70.md; сверка по файлам, E-ошибки — в CHANGELOG) |
| 🗄 `ARCHIVE/qweN-todos_new_need_analyse.md` | исходный чат-план (2026-11-30): «новые модели через изменение делителя весов между двумя картами» (Threadripper 1920X + 2×V100, NUMA, cmake, тест-план) + блок «Анализ 2026-12-03» по коду v1.1.0-порта; живые пункты вынесены в `START/SPEC-sm70.md` Layer 10 (T27/T28) |

### $DST — стоковые (upstream v1.1.0; ⚪ не трогаем, читаем при работе с кодом)

| Файл | Кто про что |
|---|---|
| 🔴 `AGENTS.md` | **stock-инструкция для ИИ/разработчика**: правила контрибьюта, простота > хитрость, ответственность за код |
| 🟡 `CLAUDE.md` | stock: однострочник «сначала AGENTS.md» |
| 🟡 `CONTRIBUTING.md`, `SECURITY.md`, `README.md` | stock: процесс контрибьюта / security policy / главный README |
| ⚪ `docs/build.md`, `docs/install.md` | stock: сборка/установка (у нас свой RUN_TENSOR_0/1) |
| ⚪ `docs/development/` (`debugging-tests.md`, `HOWTO-add-model.md`, `parsing.md`, `token_generation_performance_tips.md`) | stock: разработка — читать при трогании стока |
| ⚪ `docs/backend/` (CUDA-FEDORA, OPENCL, SYCL, CANN, VirtGPU, snapdragon, …) | stock: бэкенды — только если дело в бэкенде |
| ⚪ `docs/multi-gpu.md` | stock: TP/мульти-GPU (связано с блоком D) |
| ⚪ `docs/speculative.md` | stock: speculative decoding (связано с блоками A/F, G03/G07) |
| ⚪ `docs/multimodal.md` + `docs/multimodal/*` | stock: vision (связано с G07) |
| ⚪ `docs/preset.md`, `docs/completions.md`, `docs/ops.md`, `docs/models.md`, `docs/release.md`, `docs/docker.md`, `docs/build-profiling.md` | stock: пресеты, CLI, ops, модели, релизы, docker, профилирование |
| ⚪ `tools/server/README.md`, `tools/server/README-dev.md`, `tools/server/tests/README.md`, `tools/server/bench/README.md` | stock: сервер (T24 трогает `tools/server/server-context.cpp`) |
| ⚪ `tools/cli/README.md`, `tools/completion/README.md`, `tools/llama-bench/README.md`, `tools/mtmd/README.md`+`README-dev.md`+`debug/mtmd-debug.md`, остальные `tools/*/README.md` | stock: инструменты |
| ⚪ `examples/*/README.md`, `ci/README*.md`, `skills/*/SKILL.md`, `ui/README.md` + `ui/apps/chat/*` (AGENTS/DESIGN/README/SKILL), `benches/*/…md`, `common/jinja/README.md`, `grammars/README.md`, `models/templates/README.md`, `gguf-py/README.md`, `tests/fusion/README.md`, `.github/pull_request_template.md`, `vendor/hash/rotate-bits/LICENSE.md` | stock: прочее |
| ⚪ `build/ui/**` | артефакты сборки — дубли `ui/`, не читать |

## 3. $SRC — форк (7dir__sm70-attn_mirror.git): старые md (референс, не трогаем)

| Файл | Кто про что |
|---|---|
| 🟡 `docs/sm70-*.md` (6 шт) | исходники наших деп-див (в `$MDs/DEEP-DIVES/` скопированы в T21) |
| 🟡 `docs/tcc-tp2-findings.md` | **только в форке**: TCC/TP2-находки (не переносился — референс для блока D) |
| 🟡 `docs/q4-layout-audit.md` | **только в форке**: аудит q4-лейаутов (референс для блока B/dequant) |
| 🗄 `README-sm70.md` | README форка (в `$MDs/REFERENCE-FORK/` — переписан под v1.1.0) |
| 🗄 `tools/sm70gui/README.md` | sm70gui — **НЕ переносится** (D8) |
| 🟡 `AGENTS.md`, `CLAUDE.md` | stock форка (= upstream, дубли $DST) |
| ⚪ прочий stock (`docs/`, `tools/`, `examples/`, `ui/` …) | дубли стока v1.1.0; `build-sm70/ui/**` — артефакты, не читать |

## 4. История переименований (D12 2026-11-29 → разложение по блокам 2026-12-03)

| Старый | Новый | Где |
|---|---|---|
| корень $DST (до `ba2222f` 11-30) | `START/`, `HISTORY/`, `REFERENCE-FORK/`, `DEEP-DIVES/`, `ARCHIVE/` | $MDs (2026-12-03) |
| $DST `docs/sm70-*.md` (до `62dc47a` 12-02) | `$MDs/DEEP-DIVES/sm70-*.md` | $MDs (2026-12-03) |
| `ARCHIVE/qweN-todos3.md` | `ARCHIVE/qweN-todos_new_need_analyse.md` (+ «Анализ 2026-12-03», живое → T27/T28) | $MDs (2026-12-03) |
| `docs_sm70-attn/TODO-SM70.md` | `START/SPEC-sm70.md` | $MDs |
| `docs_sm70-attn/PROMPT-sm70.md` | `START/RALPH-LOOP.md` | $MDs (удалён) |
| `TODOs/NEW-WINDOW-PROMPT.md`, `TODOs/TODO-INTRO-1.md`, `TODOs/TODO-2.md` | раздел «Промпт для нового окна» в RALPH-LOOP.md | TODOs/ (удалены, история в git репо TODOs) |
| `TODO-REVIEW-ALL.md` | `HISTORY/CHANGELOG-sm70.md` + T24/T25 | $MDs (удалён 2026-11-29) |
| `docs_sm70-attn/PORTING-SM70.md` | `REFERENCE-FORK/PORTING-SM70.md` | $MDs (2026-12-03) |

## 5. ЧТО БРАТЬ (минимум по протоколу START/RALPH-LOOP.md)

1. **Старт нового окна** — ровно 4 файла: `$MDs/START/RALPH-LOOP.md` (промпт) →
   `$MDs/START/SPEC-sm70.md` (задачи) → хвост `$MDs/HISTORY/JOURNAL-sm70.md` → `$MDs/HISTORY/BLOCKED.md`.
2. **Фича/баг** — `START/BLOCKS-sm70.md §2` (симптом → блок) → `START/ARCHITECTURE-sm70.md §8`
   (алгоритм) → деп-дива `DEEP-DIVES/sm70-*.md` по блоку.
3. **«что ещё не сделано»** — `START/SPEC-sm70.md` (сводка) + `HISTORY/CHANGELOG-sm70.md §3` (гейты).
4. **Работа с стоком** — `$DST/AGENTS.md` + `$DST/docs/development/*` + `$DST/docs/backend/CUDA*` (stock).
5. **Референс форка** — `$SRC/docs/sm70-*`, `tcc-tp2-findings.md`, `q4-layout-audit.md` (только чтение;
   код сверять по хэшами из `HISTORY/CHANGELOG-sm70.md` §1, E11).
