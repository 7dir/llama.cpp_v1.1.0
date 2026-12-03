# Карта входа — документация порта (реорганизация 2026-12-03; ранее 2026-11-29, D12)

Стартовые файлы (`NEW-WINDOW-PROMPT.md`, `TODO-INTRO-1.md`, `TODO-2.md`, `TODO-REVIEW-ALL.md`)
переработаны: **всё, что было источником истины, живёт в `$MDs`**. Код-репо `$DST` за 11-30/12-02
очищено от dev-доков (git `ba2222f` «clear move md and sh», `62dc47a` «remove_docs_dev»);
содержимое перенесено в `$MDs` с разделением на блоки.

```
MDs  = /home/user/src/00_LLM/A_prod/DEV_llama/DEV_DOCs__7dir__llama.cpp_v1.1.0.git/MDs
DST  = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git   (ветка sm70-port, код)
SRC  = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn_mirror.git   (форк-источник: обновлённое зеркало автора sm70-attn, main @ ae5af75c4)
       УСТАРЕЛИ (не использовать): 7dir__sm70-attn.git (main @ 0a83b8c66), 7dir__sm70-attn.git_BAD
```

## Структура $MDs (2026-12-03)

```
MDs/
├── README.md, md-files-dev.md     ← индексы (этот файл + инвентаризация)
├── START/        ← 4 файла истины: RALPH-LOOP · SPEC · ARCHITECTURE · BLOCKS
├── HISTORY/      ← CHANGELOG · JOURNAL · BLOCKED
├── REFERENCE-FORK/ ← PORTING-SM70.md · README-sm70-attn.md · README-sm70.md
├── DEEP-DIVES/   ← sm70-*.md (8 деп-див по компонентам)
└── ARCHIVE/      ← PORTING-SM70-TO-V1.1.0.md (старый план) · qweN-todos_new_need_analyse.md (+анализ 12-03)
```

## Файлы истины ($MDs/START)

| Файл | Для чего смотреть |
|---|---|
| `$MDs/START/RALPH-LOOP.md` | **СТАРТ СЮДА**: цикл агента — скопировать «Промпт для нового окна» в новое окно агента; что писать в сессии (`старт`/`стоп`/`G0X прошёл`); сборка HUMAN (RUN_TENSOR_0..3) |
| `$MDs/START/SPEC-sm70.md` | **Список задач (SPEC)**: сводка статусов (T01–T25, G00–G10) + каждая задача с командой и проверкой |
| `$MDs/START/ARCHITECTURE-sm70.md` | **АРХИТЕКТУРА**: как работает (2 диаграммы mermaid), компоненты по блокам A–H, env-таблица (24), интеграционные точки, **§8 «Как добавить фичу / зафиксировать баг»**, провенанс, known issues |
| `$MDs/START/BLOCKS-sm70.md` | **Реестр блоков** A–H: файлы/задачи/гейты/env/статус/эффект + таблица «симптом → блок» для отладки |

## Архивы и референсы

| Файл | Статус |
|---|---|
| `$MDs/HISTORY/CHANGELOG-sm70.md` | append-only: коммиты с файлами, решения D1–D12, errata E1–E12, блокеры |
| `$MDs/HISTORY/JOURNAL-sm70.md` | архив процесса (датированные записи, промежуточные состояния, ложный PASS G06) |
| `$MDs/HISTORY/BLOCKED.md` | реестр блокеров (B01 — DONE: NCCL без sm_70 → нативный P2P) |
| `$MDs/REFERENCE-FORK/PORTING-SM70.md` | оригинальный шаг-за-шагом план + errata-таблица (референс) |
| `$MDs/REFERENCE-FORK/README-sm70.md` | документация порта под v1.1.0 (quickstart, лицензии, commit chain) |
| `$MDs/REFERENCE-FORK/README-sm70-attn.md` | README форка sm70-attn (исходник) |
| `$MDs/DEEP-DIVES/sm70-*.md` | деп-дивы по компонентам (D256 prefill, TC decode, детерминизм, GDN, mask-driven, perf, 2 диаграммы T26) |
| `$MDs/ARCHIVE/PORTING-SM70-TO-V1.1.0.md` | старый план порта (предшественник REFERENCE-FORK/PORTING-SM70.md) |
| `$MDs/ARCHIVE/qweN-todos_new_need_analyse.md` | исходный чат-план (2026-11-30) «новые модели / делитель весов между картами» + «Анализ 2026-12-03» по коду порта; живое вынесено в T27/T28 (SPEC Layer 10) |
| `$DST/verify/` | harness (23 кейса + maskmd 8/8), A/B-скрипты G04/G06/G07 (остаётся в код-репо) |

## Быстрые действия

- **Новое окно агента** → скопировать `$MDs/START/RALPH-LOOP.md` (блок «Промпт для нового окна»).
- **Статус «что ещё не сделано»** → `$MDs/START/SPEC-sm70.md` (сводка статусов); гейты
  G03–G07, G09, G10 — ручные, отложены HUMAN (D11).
- **Добавить фичу / фиксить баг** → `$MDs/START/ARCHITECTURE-sm70.md` §8 (алгоритм)
  + `$MDs/START/BLOCKS-sm70.md` §2 (симптом → блок).
- **Сборка/сервер** — только HUMAN: RUN_TENSOR_0..3 (справка в `$MDs/START/RALPH-LOOP.md`);
  запуск бинарников только с `LD_LIBRARY_PATH=$DST/build/bin`.
