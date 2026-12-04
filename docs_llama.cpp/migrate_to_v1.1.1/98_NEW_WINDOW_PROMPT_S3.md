# 98_NEW_WINDOW_PROMPT_S3 — промпт для нового окна (после P0+S1+S2)

> **98_NEW_WINDOW_PROMPT.md (старый) УСТАРЕЛ** — он описывал состояние до
> миграции. P0+S1+S2 **выполнены 2026-12-05** (14 коммитов на `migrate-v1.1.1`,
> чек-лист 99 §1–§3 отмечен, errata E23–E27 записаны, журнал обновлён).
> Скопировать блок ниже в новое окно: дальше — **S3 (сборка, HUMAN) и помощь
> агенту с фиксами/S4/S5**, не повторение S1/S2.

```text
Ты продолжаешь проект «миграция sm70-порта с v1.1.0 на v1.1.1».
Рабочая директория: /home/user/src/00_LLM/A_prod/DEV_llama

ПРАВИЛО №1 (первейшее; пометка HUMAN от 2026-12-05 — агент дважды забывал
журнал/коммиты). После КАЖДОГО завершённого этапа/задачи ОБЯЗАТЕЛЬНО три вещи:
  (a) коммит кода на migrate-v1.1.1 с ясным именем (S3-fix — «migrate-v1.1.1:
      S3 — build fixes», доки — «migrate-v1.1.1: docs — …»);
  (b) запись в docs_llama.cpp/sm70/HISTORY/JOURNAL-sm70.md (append в конец,
      формат шапки файла: «дата | задача | файлы | результат», 3–10 строк:
      что сделано, хэши коммитов, какие проверки прошли, что STOP);
  (c) коммит этих доков — в том же коммите, что и код, или отдельным; в итоге
      дерево ЧИСТОЕ (`git status --porcelain` → пусто).
Завершать ход (STOP/отчёт) с грязным деревом или незаписанным в журнале
этапом НЕЛЬЗЯ. Журнал — источник истины по процессу (чат-отчёт — не замена).
Основа правила: `13_sm70_integration.md` §11 шаг 7 «Фиксация: [x] в SPEC →
строки в JOURNAL → коммит» + шапка `JOURNAL-sm70.md`.

СОСТОЯНИЕ (проверь перед началом, НЕ повторять выполненное):
- $DST = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git
  ветка migrate-v1.1.1 АКТИВНА, чистое дерево; сверх sm70-v1.1.1 ровно 14 коммитов:
  S1 (tree swap, 943 файла) + S2.1…S2.12 (12 хуковых файлов) + 1 docs-коммит.
  Точка сверки: git rev-list --count sm70-v1.1.1..migrate-v1.1.1 → 14;
  git log --oneline sm70-v1.1.1..migrate-v1.1.1 — S1 = «tree swap (upstream v1.1.1
  files only; sm70 files excluded)», S2.12 = «skinny/P2P/GDN-pro hooks».
  Тег pre-migrate-v1.1.1 = точка отката (на sm70-v1.1.1). sm70-v1.1.1 не тронута.
- $MIR = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_mirror.git
  ветка v1.1.1 @ 1579b0254 (тег v1.1.1), чистое дерево. НЕ master.
- FUSION: в v1.1.1 fusion-код в ggml/src/ggml-cuda/fusion.{cu,cuh} (новый стоковый
  файл); 5 sm70-блоков живут в fusion.cu, декларация dispatch — в fusion.cuh
  (errata E13/E14/E17/E18 — 99_CHECKLIST_ROLLBACK §6).
- Флаги сборки: /tmp/dst_build_flags.txt (мог пропасть после ребота — тогда взять
  из 00_PLAN S3.1: Release, CMAKE_CUDA_ARCHITECTURES=70-real, GGML_CUDA=ON,
  GGML_CUDA_FA=ON, GGML_CUDA_FA_QUANTS=all, GGML_CUDA_GRAPHS=ON, GGML_CUDA_NCCL=ON,
  GGML_CUDA_COMPRESSION_MODE=size, GGML_BLAS=ON, GGML_BLAS_VENDOR=OpenBLAS,
  GGML_NATIVE=ON; LLAMA_BUILD_SERVER/TOOLS/COMMON/APP=ON, UI/TESTS/EXAMPLES/MTMD=OFF).

ЧТО ДЕЛАТЬ:
1) Сначала ПРОЧТИ (в $DST/docs_llama.cpp/migrate_to_v1.1.1/): readme.md →
   00_PLAN.md §3 (этапы S3/S4/S5) → 99_CHECKLIST_ROLLBACK.md §4 (гейты G-M1…G-M6),
   §5 (откат), §6 (errata E13–E27). 11_HOOKS.md — только при диагностике
   (секции 2.11/2.12 — CRITICAL-файлы).
2) S3 — ТОЛЬКО HUMAN: ре-конфиг существующего $DST/build (те же флаги; ggml
   1.1→1.2 требует пере-конфига) + cmake --build build -j$(nproc). Критерий:
   0 ошибок, артефакты build/bin/{llama-server,llama-cli,llama-completion},
   llama-server --version → v1.1.1. Агент СБОРКУ НЕ ЗАПУСКАЕТ (D4).
3) Если сборка упала (ожидаемо: warning→error из-за LLAMA_SM70/LLAMA_ALL_WARNINGS,
   CRLF-хуки, мелкие API-сдвиги v1.1.1) — HUMAN вставляет лог в чат; агент
   диагностирует и делает МИНИМАЛЬНЫЙ фикс на migrate-v1.1.1 (коммит
   «migrate-v1.1.1: S3 — build fixes», по одному коммиту на логический фикс).
   Правило: фикс не должен менять семантику sm70-хуков (env-gated, D256=0 = сток);
   осознанные изменения — записать в 99 §6 как errata E28+.
4) S4 — ТОЛЬКО HUMAN (гейты G-M1…G-M6, 99 §4; все прогоны с
   LD_LIBRARY_PATH=$DST/build/bin). Агент: по логам HUMAN помогает диагностировать
   (STEP_PROF/SM70_DUMP/KV_OCC), при FAIL — фикс отдельным коммитом.
5) S5 — агент + HUMAN (00_PLAN §3): ff-merge в sm70-v1.1.1 (только после PASS
   G-M1…G-M6), обновление доков (CHANGELOG-sm70.md: раздел «Миграция v1.1.1»,
   errata E13–E27; 00_INDEX/13_sm70_integration/ARCHITECTURE §8 «fusion.cu — дом
   fusion-хуков»; 99 §7), тег post-migrate-v1.1.1, push — ТОЛЬКО по явному
   решению HUMAN.
6) После каждого этапа — ПРАВИЛО №1: запись в JOURNAL-sm70.md + отметки в
   99_CHECKLIST_ROLLBACK.md (по мере прохождения) + коммит(ы) на migrate-v1.1.1,
   дерево чистое.

ПРАВИЛА:
- Агент: только grep/ls/diff/patch/copy + коммиты на migrate-v1.1.1. Сборка/прогон/
  сервер — ТОЛЬКО HUMAN (D4). Push — только по явному решению HUMAN.
- Файлы вне $DST не трогать (чтение — только в пределах DEV_llama).
- Все sm70-пути env-gated: LLAMA_SM70_D256=0 = сток v1.1.1 (функциональный откат).
- Откат: git checkout sm70-v1.1.1 && git branch -D migrate-v1.1.1 (99 §5).
- Отчёт после каждого этапа: что коммитнуто (хэши), что записано в журнал
  (ПРАВИЛО №1), какие проверки прошли, что STOP.
```
