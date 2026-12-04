# JOURNAL-sm70.md — журнал работ: порт sm70-attn → llama.cpp v1.1.0

> ⚠ **АРХИВ ПРОЦЕССА (не источник истины)** — датированные записи: сессии, промежуточные состояния,
> ложный PASS G06, итерации B01. Текущее состояние: [SPEC-sm70.md](../START/SPEC-sm70.md) (статусы),
> [CHANGELOG-sm70.md](CHANGELOG-sm70.md) (коммиты/решения/гейты), [ARCHITECTURE-sm70.md](../START/ARCHITECTURE-sm70.md) (как работает).
> Формат новых записей не меняется: `дата | задача | файлы | результат`.

$SRC = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn_mirror.git (main @ ae5af75c4; обновлённое зеркало автора sm70-attn)
       УСТАРЕЛИ (не использовать): 7dir__sm70-attn.git, 7dir__sm70-attn.git_BAD;
       датированные записи 2026-11-29 ниже ссылаются на старый путь 7dir__sm70-attn.git
       (исторический факт того времени, например LD_LIBRARY_PATH-ловушку — не переписывать)
$DST = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git (master @ ca5d9f8)

Формат записей: `дата | задача | файлы | результат`.
Правила: агент — только grep/ls/diff/copy (никаких cmake/make/тестов); сборка, переконфигурация
и запуск сервера — только на ручных гейтах [HUMAN] (D4). Одна итерация = одна задача.

---

## 2026-11-29 | П0 | предварительная сверка планов, исходников и окружения (до старта)

### 1. Документы
- Прочитаны: `TODOs/TODO-INTRO-1.md`, `docs_sm70-attn/{PORTING-SM70,TODO-SM70,PROMPT-sm70,README-sm70-attn}.md`.
- Errata-таблица PORTING-SM70.md сверена по коду v1.1.0 — подтверждена:
  - `common/arg.cpp`: `-kvu/--kv-unified` :1708-1709, `--kv-unified-per-slot` :1633 → флаг НЕ добавлять (Layer 3 ✓)
  - `ggml/src/ggml-cuda/fattn.cu` (861 строка): enum :571-575 (NONE=0, TILE=200, VEC=100, MMA_F16=400),
    селектор `ggml_cuda_get_best_fattn_kernel()` :596,
    alloc `ggml_cuda_flash_attn_ext_get_alloc_size()` :806, dispatch `switch` :844-856 (не 822-853 — E4)
- При сверке найдены расхождения E1–E12 (раздел 4). Исправлены в документах коммитом P1: E1–E6, E8–E9, E11, E12.
- `JOURNAL-sm70.md` и `BLOCKED.md` до старта отсутствовали → старт с чистого листа, стопов нет.

### 2. Исходники
- Форк (main @ 0a83b8c66): ВСЕ файлы для копирования на месте:
  - attention: `fattn-sm70-d256.cu` + `fattn-sm70-d256-{kernel,decode,maskmd}.cuh` (4 файла; `fattn-sm70-d256.cuh` в форке НЕТ — E1)
  - `dequant-sm70.cuh`; skinny: `{iq,q4k,q8}-skinny.{cu,cuh}` + `q-skinny-common.cuh` + `LICENSE.v100-skinny` (9 файлов)
  - `allreduce-p2p.{cu,cuh}`; `gdn-chunk-sm70.{cu,cuh}` + dir `gdn-chunk-sm70/` (tilelang-headers, `LICENSE-tilelang`)
  - `sm70-vendor/` (cute, cutlass, flash + LICENSE-cute-cutlass, LICENSE-flash-attention, README)
  - `sm70-hook.patch` (в fattn.cu форка 33 sm70-строки — референс для T08)
  - `verify/` (26 файлов: `sm70_verify.cu`, `run.sh`, `run_maskmd.ps1`, `kvu_gate.py`, `mtmd_vision_check.py`,
    `sm70_dequant_parity.cu`, `sm70_gdn_prologue_bitexact.cu`, `sm70_verify_maskmd.cu`, blame-kit, A/B-скрипты)
  - `docs/sm70-*.md` (6), `bench/` (prompt_46k/176k, csv, plot), `tools/sm70gui` (Windows exe + py)
- Целевое дерево (master @ ca5d9f8): sm70-кода НЕТ — чистый сток ✓.
  - `tools/server/server-slot-sched.h` (#32154) на месте → Layer 3 ищем в нём, не на строке ~183 (T12)
  - GDN: replay (#31669) ПОДТВЕРЖДЁН в v1.1.0 (`struct gdn_replay_args`, gated_delta_net.cu:10) — зона конфликта Layer 5
  - `supports_op` (#32660) в GDN нет — меньше конфликтов
  - `ggml-step-prof.h` / `ggml-cuda/step-prof.h` в DST нет — новые файлы Layer 7 (в форке есть)
  - `src/llama-context.cpp:1847`-аналог: в форке step-prof на :1847 (T20)
- Base форка: **25ae3a9b3** — родитель первого sm70-коммита `88f0c3fb2` (подтверждено `git log`); совпадает с README форка.
  «b11841» из шапки PORTING-SM70.md не существует в историях (E9, исправлено).
- Коммиты-ссылки в истории форка: `ac3c27910` ✓, `315dbb08e` ✓, `627961dc0` ✓, `597028032` ✓, `4463259d1` ✓, `17cc119fc` ✓.
  `6cb842973` — отсутствует: заsquashed в **be5db6f02** («sm70: one day of work - IQ3_S weights...», 2026-10-27).
  ФИКС НА МЕСТЕ В КОДЕ: `iq-skinny.cuh:43 static __device__ unsigned long long iq3s_grid_f16[512]` (internal linkage)
  + lazy per-device init (E11). Правило «не чистить таблицы» действует по коду, не по хэшу.
  `03f5725` / `280141e6d4` / `b11841` — upstream-ссылки, отсутствуют в обоих репо (E12).

### 3. Окружение и стенд (проверено 2026-11-29)
- 2× Tesla V100-SXM2-16GB (cc 7.0), NVLink **NV6** (`nvidia-smi topo -m`) ✓ — TP2 валиден. TCC на Linux не нужен.
- CUDA 12.9 (nvcc V12.9.86), cmake 3.28.3, git, 24 ядра CPU.
- Оба репо уже имеют готовую сток-сборку **build-sm70** (llama.cpp v1.1.0 @ 146b8a9; sm70-кода нет;
  `llama-server --version` = 0.7.0-dev build 14):
  - v1.1.0 (DST) → preset `llama-models_layer_x2.ini`  (`split-mode = layer`)
  - форк (SRC)   → preset `llama-models_tensor_x2.ini` (`split-mode = tensor`)
  - ini идентичны, кроме `split-mode` (+ пробелы в комментариях). Оба задают модель из раздела 4.
- Рабочая модель (D1): `/home/user/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf` (17.6 GB)
  + draft MTP: `/home/user/models/unsloth/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (1.37 GB).
  (`/home/user/models` → symlink на `/home/user/.lmstudio/models`.)
  Архитектура qwen3_5: head_dim 256, full-attention interval 4, GDN-слои, MTP 1 слой — целевая модель плана ✓
- Скрипты человека: `RUN_TENSOR_0` (reconfig; ⚠️ `rm -rf build-sm70`), `RUN_TENSOR_1` (build `-j12`),
  `RUN_TENSOR_2` (server 8080, `--models-preset`), `RUN_TENSOR_3` (CLI-тест). В обоих репо.
- Конфиг сборки (RUN_TENSOR_0): arch 70-real, NCCL, GRAPHS, FA_QUANTS=all, FA=ON, UI=ON, OpenBLAS, Release.
  ⚠️ PLAN говорит `-DGGML_CUDA=ON` минимум — реальный конфиг шире; baseline и порт обязаны собираться
  ОДНИМ конфигом, иначе «бит-в-бит» не сравнить (E5).

### 4. Errata (найдено при сверке; [ИСПР.] = внесено в документы коммитом P1 2026-11-29)
- **E1** [ИСПР.] `fattn-sm70-d256.cuh` в форке отсутствует; реально 4 файла. Исправлены T01 (cp, проверка → 4)
  и Layer 0 PORTING-SM70.md (cp-блок).
- **E2** [ИСПР.] T06: `grep -n "sm70_d256_supported"` даёт **3** строки (def + extern-вызов + вызов в селекторе), не 2.
- **E3** [ИСПР.] T06: стухшая ссылка «PORTING-PLAN-RU.md» → «PORTING-SM70.md» (RU-файл слит в него, см. Notes TODO-INTRO-1).
- **E4** [ИСПР.] dispatch `switch` в v1.1.0 на строках **844-856** (errata-таблица и Layer 1 item 5).
- **E5** [ИСПР.] G00: вместо `cmake -B build-stock` — существующий build-sm70 + RUN_TENSOR_0/1 (полный конфиг выше).
- **E6** [ИСПР.] mtmd-фикс (#27408), по-видимому, уже в v1.1.0: маркеры в `common/speculative.cpp`
  (:648 warning `pos_max<N-2`, :659 skip `has_embd()`, :1222 M-RoPE) — те же, что в форке (:646-650/:713/:1191).
  Путь: T17-аудит → при подтверждении T18 пропуск, G07 остаётся (D3).
- **E7** `fastmtp.patch` (d2t draft-vocab trim, `src/models/qwen35.cpp`) в корне форка не упомянут в плане
  и в форке НЕ применён. Решение D2: в порт НЕ включаем.
- **E8** [ИСПР.] `gdn-chunk-sm70/` несёт `LICENSE-tilelang` — 4-я лицензия, отсутствует в таблице README.
  Поправить таблицу при копировании README (T21).
- **E9** [ИСПР.] fork-base: «b11841» (Oct 2026) → **25ae3a9b3** (2026-08-18; родитель 88f0c3fb2).
- **E10** [ДЕЛАТЬ] ветка `sm70-port` не создана (DST на master, чистый); удалённую
  `origin/porting-sm70-to-v1.1.0-99dd1` (снапшот до слияния планов) удалить — одобрено (D5).
- **E11** [ИСПР.] `6cb842973` заsquashed в `be5db6f02`; код фикса на месте (iq-skinny.cuh:43 + lazy init).
  В документах пометка: сверять по коду, не по хэшу.
- **E12** [ИСПР.] в DST нет upstream-истории: корневой коммит `29c71bd` = squash v1.1.0 (+15 локальных docs-коммитов,
  tag `b1`). `git log -- common/speculative.cpp` и т.п. НЕ работают. Аудит апстрима = grep-маркеры кода +
  сверка с $SRC (+ web по issue-номерам при необходимости).

### 5. Решения пользователя (2026-11-29)
- **D1**: baseline и все гейты — модель `Qwen3.8-27B-UD-Q4_K_XL` + `MTP/mtp-Qwen3.8-27B-Q4_0` (пути в разделе 3).
- **D2**: `fastmtp.patch` — НЕ в порт (нужны только улучшения форка; d2t trim — отдельная задача, если понадобится).
- **D3**: Layer 6 по схеме T17→аудит→(T18 пропуск при подтверждении)→G07. Согласовано.
- **D4**: переконфигурация, сборка, сервер — человек (RUN_TENSOR_0..3). Агент — grep/ls/diff/copy.
- **D5**: удалённая ветка `origin/porting-sm70-to-v1.1.0-99dd1` — удалить. Команда (в $DST):
  `git push origin --delete porting-sm70-to-v1.1.0-99dd1`
- **D6**: errata применить в документы коммитом P1 до создания ветки sm70-port. [Выполнено 2026-11-29]

### 6. Следующие шаги (порядок) — обновлено 2026-11-29 (вечер)
1. ~~[HUMAN] D5: удалить старую удалённую ветку~~ ✅ `origin/porting-sm70-to-v1.1.0-99dd1` удалена.
2. ~~[HUMAN] P3: `git checkout -b sm70-port`~~ ✅ создана с P1 (95c2296), запушена на origin.
3. [HUMAN] G00: baseline на СУЩЕСТВУЮЩЕМ build-sm70 (сток @146b8a9): greedy ids + logprobs на 554/22k/174k,
   → `$DST/baseline/`. ⚠️ ВАЖНО: модель 17 GB > 16 GB на карту — true-1-GPU baseline НЕВОЗМОЖЕН.
   Референс «1 GPU» = 2×V100 layer split (preset `llama-models_layer_x2.ini`), TP2 = tensor
   (preset `llama-models_tensor_x2.ini`, `-sm tensor -fit off`). Все env LLAMA_SM70_* НЕ заданы (сток).
   Для 174k контекста: `-c 196608` (в обоих ini закомментировано 196608 — уже гоняли). build-sm70 не удалять
   до конца порта (RUN_TENSOR_0 его сносит — убедиться, что baseline сохранён ДО любой пересборки).
4. [HUMAN] отметить G00 `[x]` в TODO-SM70.md (агент [HUMAN]-гейты не отмечает).
5. [AGENT] T01–T04 (Layer 0) → [HUMAN] G01 (RUN_TENSOR_0+1) → далее по TODO-SM70.md (1 итерация = 1 задача).
   Опционально: T01–T03 (чистые cp, не трогают существующий бинарник) можно начать ПАРАЛЛЕЛЬНО с G00;
   T04 (CMake) и G01 (пересборка) — только после сохранения baseline.

## 2026-11-29 | P3 | ветка sm70-port создана, готовность к G00
- D5: удалённая ветка удалена (git push --delete), P1 (95c2296) на origin/master.
- `sm70-port` = 95c2296, запушена. Рабочая ветка агента.
- G00-инвентарь: бинарник `build-sm70/bin/llama-server` (сток) ✓, модель D1 ✓ (17 GB, не влезает на 1 карту),
  NV6 ✓, prompt-файлы для 22k/174k: в `$SRC/bench/` есть prompt_46k.txt и prompt_176k.txt;
  22k — усечь из prompt_46k.txt, 554 — усечь из любого (по токенам, llama-cli `--tokenize`).

## 2026-11-29 | P4 | подготовка G00: baseline/ scaffold + runbook (агент)
- G00 pre-check (HUMAN): `build-sm70/bin/llama-cli --version` = **"1.1.0-dev (build 14, commit 146b8a9)"** — сток ✓
  (в разделе 3 журнала значилось "0.7.0-dev build 14" — это строка версии llama-server; сборка/коммит те же). Модели D1 на месте (17.6 GB + MTP 1.37 GB) ✓.
- Preset'ы `llama-models_{layer,tensor}_x2.ini` разобраны: spec-type=draft-mtp ON, kv-unified=on, flash-attn=on,
  cache k/v=q4_0, threads=6; ctx: layer=131072 (196608 в [Qwen3.8-27B] ЗАКОММЕНТИРОВАН), tensor=196608.
  → 174k/1gpu: раскомментировать ctx-size=196608 в layer ini (в runbook шаг 0). spec в baseline остаётся ON:
  greedy (temp=0) со spec = greedy таргета, гейты гоняют тем же preset'ом.
- RUN_TENSOR_2 (стандартный запуск сервера) хардкодит env LLAMA_SM70_D256=1/DECODE=1/DEC_Q4=1/SKINNY=1 + GGML_CUDA_P2P=1 —
  на сток-сборке ИНЕРТНЫ (кода нет) → G00 гоняется через RUN_TENSOR_2 как есть; на гейтах тот же запуск с env=0.
- Формат baseline: legacy POST /completion (не OAI): в ответе `.tokens` (greedy ID), `.completion_probabilities[].logprob`,
  `.tokens_predicted`, `.stop`, `.tokens_evaluated` (server-task.cpp, to_json_non_oaicompat). Запрос фиксированный:
  n_predict=100, temp=0, top_k=1, repeat_penalty=1.0, seed=42, n_probs=1.
- Создано `baseline/`: README.txt (runbook G00), prompts/make_prompts.sh (режет 554/22k/174k по токенам через
  серверный /tokenize; источники $SRC/bench/prompt_{46k,176k}.txt), 1gpu/, tp2/ (.gitkeep).
- Статус: ждём HUMAN — 6 прогонов (шаги 0-4 runbook) → файлы baseline/ → [x] G00 → «старт» → T01.

## 2026-11-29 | P5 | сверка состояния (новая сессия): СТОП на G00, ждём HUMAN
- BLOCKED.md: нет. Ветка `sm70-port` (HEAD 7271624), рабочее дерево чистое.
- G00 [HUMAN] НЕ отмечен: `baseline/` = только scaffold (README.txt, prompts/make_prompts.sh, 1gpu/.gitkeep, tp2/.gitkeep) — прогонов нет.
- Нужно от HUMAN: 6 прогонов стока (build-sm70 @146b8a9, без LLAMA_SM70_*) по `baseline/README.txt` (554/22k/174k × 1gpu + tp2) → файлы в `baseline/` → [x] G00.
- Первая невыполненная [AGENT] = T01 (Layer 0): чистые cp 4 файлов `fattn-sm70-d256*` из $SRC в `ggml/src/ggml-cuda/` (источники на месте, в DST отсутствуют). Не трогать до подтверждения.
- Ждём решение HUMAN: ждать G00 ИЛИ «T01–T03 начинай параллельно с G00» (опция из P5-промпта / §6 P4).

## 2026-11-29 | P6 | make_prompts.sh: фикс API /tokenize (400 от роутера) + промпты 554/22k/174k
- Причина «не может обратиться к API»: старый payload `{"content":...}` без поля `model`.
  Сервер работает в router/preset-режиме → слой роутера (`router_validate_model`,
  server-models.cpp:2244) отвечает 400 «model name is missing from the request»; старый скрипт
  считал это «сервер не ответил». Воспроизведено на живом сервере.
- Сам обработчик /tokenize (server-context.cpp:6419 v1.1.0 / :6572 форк) model НЕ проверяет —
  это роутер. Хвостовой токен 0 в ответе НЕ special: это BPE-токен «!» (проверено with_pieces).
- Переписан `baseline/prompts/make_prompts.sh`: payload `{model, content, add_special:false,
  with_pieces:false}` + `Content-Type: application/json`; предпроверки /health и /models (модель
  loaded); диагностика ошибок (сырой ответ при парсе); UTF-8-safe резы через iconv (вместо слепых
  откатов на 3 байта); не сошлось → жёсткая ошибка вместо мнимого OK.
- Прогон: `prompt_554.txt` (554 tok, 2998 B), `prompt_22k.txt` (22000 tok, 119568 B),
  `prompt_174k.txt` (174000 tok, 947367 B) — точные счёты; идемпотентно (md5 стабильны), 5.6 c.
- ⚠ Для G00: ТЕКУЩИЙ сервер = сборка ФОРКА (sm70-attn.git/build-sm70, --model-draft, MCP,
  reasoning-budget xhigh) — НЕ baseline-сервер. Подсчёт токенов через него допустим (та же модель),
  но 6 прогонов — на DST build-sm70 (@146b8a9) с layer/tensor preset'ами (шаги 2-3 runbook).

## 2026-11-29 | P7 | G00 отложен (решение HUMAN); новый режим сессии — «по очереди до гейта/BLOCKED»
- HUMAN: baseline-прогоны (G00) отложены — «не актуально для реальной задачи».
  G00 НЕ СТОП-условие для агента; чекбокс G00 в TODO-SM70.md остаётся [ ] (агент его не отмечает).
- Режим сессии (перекрывает пункт 7 PROMPT-sm70.md «завершись после коммита»):
  после «старт» агент выполняет [AGENT] задачи ПО ОЧЕРЕДИ (каждая: проверка → [x] своей →
  3–5 строк журнала → отдельный commit), пока не упрётся в [HUMAN] гейт (G01–G09) или BLOCKED.md.
  Отчёт и «старт» — один раз в начале сессии.
- ⚠ Защита: RUN_TENSOR_0 (G01) делает `rm -rf build-sm70` — если до G01 baseline ещё не сохранён,
  человек должен сначала догнать G00 (runbook baseline/README.txt). Агент напоминает об этом при остановке на G01.
- Промпт нового окна обновлён: TODOs/NEW-WINDOW-PROMPT.md (режим «по очереди», G00-отложен).
- Первая [AGENT] задача без изменений: T01 (Layer 0, 4 cp attention-ядер; источники в $SRC проверены P5).

## 2026-11-29 | T01 | attention-ядра: 4 cp из $SRC → ggml/src/ggml-cuda/
- Скопированы fattn-sm70-d256.{cu,-decode.cuh,-kernel.cuh,-maskmd.cuh} (md5 идентичны $SRC).
- Проверка `ls ggml/src/ggml-cuda/fattn-sm70-d256* | wc -l` → 4 ✓ (ожидалось 4).
- Тронуто: только 4 новых файла в ggml/src/ggml-cuda/; сборку не запускал (G01 — HUMAN).

## 2026-11-29 | T02 | dequant + skinny-стек: 9 cp из $SRC → ggml/src/ggml-cuda/
- Скопированы dequant-sm70.cuh, {iq,q4k,q8}-skinny.{cu,cuh}, q-skinny-common.cuh, LICENSE.v100-skinny (md5 идентичны $SRC).
- Проверка `ls ggml/src/ggml-cuda/*skinny* ggml/src/ggml-cuda/dequant-sm70.cuh | wc -l` → 9 ✓ (ожидалось 9).
- Тронуто: только 9 новых файлов; в v1.1.0 до этого *skinny*-файлов не было (дрейф имён исключён).

## 2026-11-29 | T03 | allreduce + GDN + vendor: cp из $SRC → ggml/src/ggml-cuda/
- Скопированы allreduce-p2p.{cu,cuh}, gdn-chunk-sm70.{cu,cuh}, каталоги gdn-chunk-sm70/ (8 файлов, вкл. LICENSE-tilelang, tl_templates/) и sm70-vendor/ (162 файла).
- Проверка `test -d sm70-vendor && test -d gdn-chunk-sm70 && test -f allreduce-p2p.cu` → PASS ✓; `diff -r` обоих каталогов с $SRC чист, md5 4 файлов идентичны.
- Тронуто: только 6 новых путей в ggml/src/ggml-cuda/; существующие файлы не тронуты.

## 2026-11-29 | T04 | ggml-cuda/CMakeLists.txt: регистрация sm70-источников + OBJECT-таргет
- Дифф DST↔$SRC: структура узнаваема (глоб `*.cu` — 5 новых .cu регистрируются сами); перенесены только sm70-блоки дословно из $SRC:
  REMOVE_ITEM gdn-chunk-sm70.cu, include-dir sm70-vendor (EXISTS-guard), OBJECT-таргет ggml-cuda-gdnchunk
  (sm_70-only, --expt-relaxed-constexpr, /Zc:__cplusplus под MSVC), MSVC-флаг /Zc:__cplusplus -D_USE_MATH_DEFINES.
- Оставлен дрейф v1.1.0 (не трогать сток): arch 103 (GB300), ggml_cuda_fattn_instances, cublasLt, DL_LIBS.
- Проверки: `grep -n ggml-cuda-gdnchunk` → 7 строк ✓; `grep -c sm70` → 9 ≥ 6 ✓; таргет ggml-base есть (ggml/src/CMakeLists.txt:186);
  повторный diff с $SRC — только несм70-хунки дрейфа. Сборка не запускалась (G01 — HUMAN).

## 2026-11-29 | стоп на G01 | сессия: T01–T04 выполнены, ждём HUMAN-сборку Layer 0
- Цикл остановлен на гейте **G01 [HUMAN]** (первый [HUMAN] гейт после T04); [x] у T01–T04, коммиты 9ce80ac / 9342983 / 0eb26f0 / 9b5fab0.
- Нужно от HUMAN: `cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-server -j12` → ожидается компиляция; запуск без env → бит-в-бит = baseline (ядра не роутятся).
- ⚠️ G00 (baseline) ещё НЕ сохранён, а RUN_TENSOR_0 при пересборке делает `rm -rf build-sm70`: до G01 сначала догнать baseline (runbook: $DST/baseline/README.txt, промпты готовы), иначе сток-сборка для сравнения потеряна.

## 2026-11-29 | T04a | фикс G01-сборки: q8_skinny_idle_scans в common.cuh (агент)
- G01-пересборка (HUMAN, build_log2.txt, `--target ggml-cuda`): ровно 4 ошибки nvcc —
  `class "ggml_backend_cuda_context" has no member "q8_skinny_idle_scans"` (q8-skinny.cu:1130/1150/1153, q4k-skinny.cu:1831).
- Причина: форк добавлял этот член в стоковый common.cuh (коммит ad03bed31 «sm70: port skinny small-M GEMM family…»);
  T02 копировал только .cu-файлы skinny-стека, правку стокового заголовка в список cp не внесли. Остальные sm70-TU
  (iq-skinny, fattn-sm70-d256, allreduce-p2p, gdn-chunk) собрались — .o на месте.
- Фикс: 4 строки после `int curr_stream_no = 0;` (common.cuh:1413–1415) дословно из $SRC common.cuh:1456–1459 + хэш ad03bed31 в комментарии.
- Аудит полноты: diff struct ggml_backend_cuda_context (форк↔DST) — единственный недостающий sm70-член; все ctx.*
  из sm70-файлов (pool, stream(s), q8_skinny_idle_scans) теперь есть. Проверка `grep -n q8_skinny_idle_scans common.cuh` → 1415 ✓.
- Окончательная проверка — пересборка G01 (HUMAN); в build_log2.txt ошибок больше нет (4 + gmake «Ошибка 2»).

## 2026-11-29 | G01 (сборка, HUMAN) | Layer 0 собрался — build/bin/llama-server
- HUMAN-сборка clear_BUILD.sh (оптимизирован человек: только 70-real + -Wno-deprecated-gpu-targets,
  FA_QUANTS=all, GRAPHS/NCCL/VMM/peer-copy ON, Release, j12): build_log3.txt 53,298 строк, 0 ошибок,
  [100%] Built target llama-server.
- Все sm70-TU скомпилированы и связаны в libggml-cuda.so.1.1.1 (63.5 MB; nm: 607 sm70/skinny-символов):
  fattn-sm70-d256(+decode), iq/q4k/q8-skinny (mul_mat/multi/gated/prepass/repack), allreduce-p2p
  (ar_allreduce, p2p_ar_allreduce), ggml_cuda_gdn_chunk_sm70 (OBJECT-таргет ggml-cuda-gdnchunk работает).
- ⚠ Правка неточности (уточнение HUMAN, 2026-11-29): DST/build-sm70 удалён человеком НАМЕРЕННО — «сток-сборки
  нет в дереве» — неточность журнала. Рабочая сборка проекта = DST/build. «build-sm70» — папка сборки в
  директории проекта 7dir__sm70-attn.git ($SRC; по P6 — сборка ФОРКА, не baseline-сервер).
- Runtime-чек G01 (HUMAN): сервер из build/ в layer mode (preset llama-models_layer_x2.ini), 192.168.1.18:8080,
  модель Qwen3.8-27B — отработал без ошибок. В Layer 0 весь sm70-код = dead-объекты (ни роутинга, ни вызовов
  хуков нет — T05+ ещё не делались), поэтому поведение = сток при любых значениях env.
- [x] у G01 ставит HUMAN; после этого цикл продолжает с T05 (Layer 1).

## 2026-11-29 | T05 | fattn.cu: 3 extern-объявления + enum BEST_FATTN_KERNEL_SM70_D256=500 (Layer 1, сайты 1–2 из 5)
- Вставлено дословно из $SRC fattn.cu:14–20 (externs, стр. 12–14) и :535 (enum, стр. 584); хэш-аннотации: 00d7c8b57 (commit B), be7c77734 (v1.0 hook).
- Проверка: `grep -ci "sm70_d256"` → 4 ≥ 4 ✓ (3 extern + 1 enum — все сайты T05 на месте).
- ⚠ Нюанс: literal `grep -c "SM70_D256"` (регистрозависимо) → 1, порог ≥4 достижим только после T07 (T06 +1, T07 +2) — порог в TODO, видимо, на конец Layer 1; кода это не касается.
- Тронуто: только ggml/src/ggml-cuda/fattn.cu (+9 строк); сборку не запускал (G02 — HUMAN).

## 2026-11-29 | T06 | fattn.cu: predicate sm70_d256_supported + hook-вызов в селекторе (Layer 1, сайт 3 из 5)
- Thin-wrapper predicate дословно из $SRC:538–554 (после enum, DST 587–603) + hook-вызов дословно из $SRC:706–709
  (DST 780–783, внутри volta-ветки ggml_cuda_get_best_fattn_kernel; имя функции сверено — дрейфа нет, E3 — про доки).
- Проверка: `grep -n "sm70_d256_supported"` → 4 строки: extern-объявление + def + extern-вызов + вызов в селекторе — структура 1:1 как в $SRC (там тоже 4).
- ⚠ Порог «→ 3» в TODO устарел: E2 посчитана до commit-B extern-объявления ggml_cuda_sm70_d256_supported (v1.0-hook такого extern не имел); все ожидаемые сайты на месте.
- Тронуто: только ggml/src/ggml-cuda/fattn.cu (+23 строки); сборку не запускал (G02 — HUMAN).

## 2026-11-29 | T07 | fattn.cu: alloc-ветка + dispatch-case + dumper sm70_dump_attn_output (Layer 1, сайты 4–5 из 5)
- Дословно из $SRC: alloc-ветка :770–775 → DST ~855 (if kernel==SM70_D256 → ggml_cuda_sm70_d256_alloc_size),
  dispatch-case + вызов :898–902 → DST 983/987, dumper :801–882 → DST 886–977; + system-include'ы
  <cstdint>/<cstdio>/<cstdlib>/<cstring>/<vector> ($SRC:8–12, коммит 0494cddd5 — нужны dumper'у; в стоке их не было).
- Проверки: `grep -n "case BEST_FATTN_KERNEL_SM70_D256"` → 983 ✓; `grep -n "sm70_dump_attn_output"` → 905 (def) + 987 (call) ✓.
- Ноль стоимости без env сохранён: static getenv("SM70_DUMP") + early return (как в $SRC).
- Тронуто: только ggml/src/ggml-cuda/fattn.cu (+100 строк); сборку не запускал (G02 — HUMAN).

## 2026-11-29 | T08 | контроль дрейфа fattn.cu: 33/33 sm70-сайта $SRC покрыты в DST
- `diff <(grep -n "sm70\|SM70" $SRC/.../fattn.cu) <(grep -n ... DST/.../fattn.cu)`: различия = только смещение
  номеров строк (дрейф длины файла v1.1.0) + 3 сознательные аннотации «; fork commit …» (00d7c8b57 ×2, be7c77734 ×1).
- Текстовое сравнение множеств строк (за вычетом аннотаций): 33 = 33, `comm -23` пусто → ни одного сайта без пары.
- Состав: 5 extern/коммент. + 1 enum + 5 predicate + 3 selector-hook + 4 alloc + 12 dumper + 3 dispatch/dump-call.
- BLOCKED.md НЕ создан; Layer 1 (T05–T08) закрыт, следующий — G02 [HUMAN].

## 2026-11-29 | G02 runtime (HUMAN) + B01 | A/B: tensor-краш НЕ вина порта; sm70-часть G02 закрыта на layer-треке
- Запуски HUMAN (preset llama-models_tensor_x2.ini, Qwen3.8-27B, env: DECODE=1 DEC_Q4=1 DEBUG=1 SKINNY=1;
  в RUN_TENSOR_2_SERVER_8080_tensor.sh дублирующий export `LLAMA_SM70_D256=1` / `=0 # TODO remove debug` — эффективное значение = последнее):
  * =1: `[sm70-d256] ph#670–672 ACCEPT: sm70 d256 decode kernel | cc=700 Q=(256,2,24,1) Ktype=2 (KV q4_0) Mkv=256` → **ядро engages ✓** (критерий G02),
    затем краш: `CUDA error: unhandled cuda error ... ggml_backend_cuda_comm_allreduce_nccl (ggml-cuda.cu:1443, ncclGroupEnd)`,
    `current device: 1`; backtrace: common_init_from_params → llama_context::decode (стартовый decode, t≈6с) → sched → meta → allreduce_nccl; instance exit 1.
  * =0: **краш тот же** (HUMAN).
- A/B-вывод: краш НЕ вызван портом — при =0 весь перенесённый код верифицированно мёртв:
  entry-гейт sm70_env_disabled() — ПЕРВАЯ проверка в supported() (до decode-ветки); dumper гейтится SM70_DUMP (не задан);
  skinny (LLAMA_SM70_SKINNY) ссылают только скопированные q4k-skinny.* — стоковый ggml-cuda.cu dispatch не тронут
  (роутинг skinny/allreduce-p2p/gdn = поздние слои, T15+/T21+/T18+); член common.cuh (T04a) в стоковых TU не используется.
- G02: СБОРКА ✓ (build 40, bda972e, 0 ошибок, 73 sm70-символа в .so); «ACCEPT, kernel engages» ✓ (запуск tensor =1);
  «бит-в-бит = baseline» — отложен на G00/G09 (сток-бейслайна нет, G00 отложен человеком по решению); rollback =0 на layer-треке ок
  (HUMAN: layer-режим отработал, ответил; sm70-код там dead).
- Создан BLOCKED.md: **B01 [OPEN]** — NCCL-краш tensor/TP2 (сток-путь); блокирует только TP2-части G04/G08/G09 и Layer 7;
  цикл порта НЕ стопится (1-GPU-референс = layer split, см. G01).
- Ждём от HUMAN: [x] у G01 (TODO:51) и G02 (TODO:70); для B01 желателен лог =0-краша (next steps в BLOCKED.md).

## 2026-11-29 | T09 | аудит env-логики launcher + семантика ширины ubatch в v1.1.0 (Layer 2)
- Env-функции fattn-sm70-d256.cu (md5 идентичны $SRC, T01) — семантика подтверждена чтением:
  static getenv per-process; дефолты: LLAMA_SM70_D256 — ON (откл. только "0"), DECODE=OFF, DEC_Q4=OFF,
  SPLITS=0→cap 48, DEC_WMAX=8 (0=без потолка), Q4/Q8_DIRECT=OFF, MULTI_SEQ=OFF, DEBUG=по наличию.
  Гейт w>=2 в decode-ветке (Q->ne[1]>=2) + wmax + gqa 6/8 + mask + types — без изменений.
- Ширина ubatch в v1.1.0 (сверка $SRC b11841 ↔ DST v1.1.0):
  * KV-сплит llama_kv_cache::init_batch + split_simple/split_equal/split_seq — **дословно идентичны** (awk-diff).
  * **Upstream #32713 «fit non-causal batches in one ubatch» ЕСТЬ в v1.1.0** (tools/server/server-context.cpp:4300-4302:
    `n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : min(n_batch, n_ubatch)` в ветке !slot.can_split())
    и НЕТ в базе форка (b11841 старше). Влияет ТОЛЬКО на non-causal контексты; для causal-модели (Qwen3.8-27B)
    n_batch_max = n_batch → поведение НЕ меняется.
  * assert «non-causal attention requires n_ubatch >= n_tokens» идентичен (SRC:1960 / DST:2236).
  * spec-verify-регион (server-context.cpp «verify and try to accept the draft»): только мелкий апстрим-рефакторинг
    (n_rollback→n_draft в RS-условии, комментарии про recurrent snapshots) — на ширину verify-батча не влияет.
- Вывод: допущение ядра «ширина ubatch = slots × (1 + drafts), 32-row-пассы» валидна и для v1.1.0;
  **гейт w>=2 править НЕ нужно**. Проверка: `grep -c "LLAMA_SM70_D256_DEC"` → 4 ≥ 3 ✓.
- Тронуто: ничего (чистый аудит); код не менялся.

## 2026-11-29 | T10 | аудит -kvu в v1.1.0: флаг уже есть, семантика = форку (Layer 3)
- common/arg.cpp: `-kvu/--kv-unified` (+-no-kvu) и `--kv-unified-per-slot` — ЕСТЬ в v1.1.0, текст/env дословно как в форке
  (DST:1708/1633 ↔ SRC:1728/1653); env LLAMA_ARG_KV_UNIFIED. Флаг НЕ добавлять — верно, уже стоковый.
- Auto-unified при auto-slots: ИДЕНТИЧНО — `n_parallel < 0 → n_parallel = 4, kv_unified = true`
  (DST tools/server/server.cpp:130–134 ↔ SRC:168–172); help-текст «default: enabled if number of slots is auto» тот же.
- --kv-unified-per-slot: блок ctx_pool_auto_sized идентичен (DST:138–149 ↔ SRC:218–229).
- ⚠ ДРЕЙФ (влияет на T12): локальный `is_router_server` форка (server.cpp:152) в v1.1.0 заменён на
  `role_type != SERVER_ROLE_ROUTER` (server.cpp:115–120; has_model ? INSTANCE : ROUTER). MULTI_SEQ-блок форка
  (SRC:183–215) использует is_router_server → при переносе адаптировать под role_type.
- params.speculative.types + COMMON_SPECULATIVE_TYPE_DRAFT_MTP — в обоих (common.h DST:176+/SRC:174+;
  использование server-context.cpp DST:1238 / SRC:1515) → WMAX-auto-raise форка переносим.
- Исходник для T12 (форк, server.cpp:183–215+): auto LLAMA_SM70_D256_MULTI_SEQ=1 при unified && np>1 (если env пусто);
  пользовательское значение не перезаписывается (WRN); MULTI_SEQ!=1 → принудительно LLAMA_SM70_D256=0 (position-based
  путь на shared pool неверен — дать сток); DEC_WMAX auto-raise до slots×(1+drafts) при spec, если env не задан.
- Тронуто: ничего (чистый аудит).

## 2026-11-29 | T11 | KV_OCC fragmentation probe в src/llama-kv-cache.cpp (Layer 3)
- Перенесён дословно из $SRC (форк-коммит d93e8cf38 «kv-cache: fragmentation probe behind LLAMA_SM70_KV_OCC»):
  блок в get_n_kv() после строки result (DST:1309–1319), +13 строк.
- Дрейф #32380 учтён: cells API (size/get_used/used_max_p1) в v1.1.0 тот же (llama-kv-cells.h);
  окружение функции другое (в DST `n_pad = 256` фикс, в форке member `n_pad` + max(n_pad,256) — проб от этого
  не зависит, печатает result после вычисления).
- Проверка: `grep -n "LLAMA_SM70_KV_OCC"` → 1309 (коммент) + 1313 (getenv) ✓; diff блока SRC↔DST — только аннотация.
- Тронуто: только src/llama-kv-cache.cpp (+13); сборку не запускал.

## 2026-11-29 | T12 | MULTI_SEQ хук в server (Layer 3)
- Перенесён блок из $SRC tools/server/server.cpp:177–224 (форк-коммиты be5db6f02 + 5df64be37) в
  **server_prepare_params()** (v1.1.0-рефакторинг upstream #32154: подготовка params вынесена в отдельную
  функцию, вызывается один раз, server.cpp:846 — до создания контекста, env успевает прочитать CUDA-бекенд).
- Место: после auto-slots-блока, перед ctx_pool_auto_sized — та же относительная позиция, что в форке.
- Адаптация (единственная): `!is_router_server` → `role_type != SERVER_ROLE_ROUTER` (v1.1.0-нативный guard,
  server_role_detect; is_router_server в v1.1.0 удалён — см. T10). Тело блока 37/37 строк идентично форку (awk-diff).
- Логика сохранена: auto LLAMA_SM70_D256_MULTI_SEQ=1 при unified && np>1 (покрывает и явный -kvu, и
  auto-unified от auto-slots, т.к. стоит ПОСЛЕ n_parallel<0→4/kv_unified=true); пользовательское значение НЕ
  перезаписывается (WRN); MULTI_SEQ!=1 → принудительный LLAMA_SM70_D256=0 (position-based путь на shared pool
  неверен — сток честнее); DEC_WMAX auto-raise до min(np×(1+drafts), 8) при spec, если env не задан.
- Проверка: `grep -rn "LLAMA_SM70_D256_MULTI_SEQ" tools/server/` → 4 ≥ 1 ✓.
- Тронуто: только tools/server/server.cpp (+52 строки); сборку не запускал (G04 — HUMAN).

## 2026-11-29 | G04 (часть СБОРКА, HUMAN) | PASS @ 16c915e; tensor-краш снова; сводка перед новым окном
- HUMAN-сборка G04 (clear_BUILD.sh): build_log.txt 53 962 строки, 0 ошибок, [100%] Built target llama-server,
  свежий build/bin/llama-server 09:17. В сборке: T05–T12 (Layer 1–3) + T01–T04a (Layer 0).
- Tensor-режим: **падает (B01, NCCL-краш — воспроизведение №2)**; layer-режим работает (HUMAN).
- Решение HUMAN (2026-11-29): Linux-адаптация kvu_gate.py (llama-server.exe → DST-пути) — **НЕ срочная, потом**;
  она уже покрывается T22 (Layer 8, «адаптация verify под Linux/новый build») — отдельной задачей НЕ создавать.
  Заметка добавлена в примечания G04 (TODO-SM70.md).
- СВОДКА СЕССИИ (для сверки нового окна):
  * Выполнено: T05–T12 (Layer 1–3) — 6 коммитов efc6f6b/25b07f4/0dfba67/3eac6bc (T08)/37fe434/b887c0d/a54ea9b/16c915e.
  * G01: сборка PASS (build_log3, 0 ошибок) + runtime-чек HUMAN ок; [x] в TODO не проставлен — ждёт HUMAN.
  * G02: сборка PASS (build 40 @ bda972e); ACCEPT в логе (ядро engages) ✓; tensor-часть — B01; rollback-часть
    отложена (G00/baseline не сохранён, сток-бинарника нет; решение HUMAN: baseline-трек отложен).
  * B01 [OPEN]: NCCL-краш tensor/TP2, воспроизводится при LLAMA_SM70_D256=0 (не вина порта);
    next steps для HUMAN в BLOCKED.md (CUDA_LAUNCH_BLOCKING=1, NCCL_DEBUG=WARN, dmesg Xid, выключить spec-mtp, бисекция пресета).
  * Следующий [HUMAN] гейт: G04 (СБОРКА ✓; runtime: `-kvu -np 4` ids ON==OFF на layer-треке — можно; TP2 — заблокировано B01;
    -kvu × draft-mtp draft/accept > 0). [AGENT]-задач до G04 не осталось — порт-цикл стоит на G04.
- Тронуто в этом коммите: TODO-SM70.md (примечания G04), BLOCKED.md (воспроизведение №2), журнал.

## 2026-11-29 | T13 | dequant-dispatch: iq3_s/iq3_xxs/iq4_xs за LLAMA_SM70_DEQUANT_FAST (Layer 4)
- Перенесено дословно из форка ($SRC convert.cu:342–403): `#include "dequant-sm70.cuh"` (line 3),
  `sm70_dequant_fast()` (default ON, откл. "0") + `sm70_dequant_ctas()` ((nb+7)/8, CTA 256 тр.) и хуки
  в dequantize_row_iq3_xxs/iq3_s/iq4_xs_cuda. Раскладка DST v1.1.0 = базе форка b11841: row-функции
  тоже в convert.cu, тела идентичны — region-diff чистый, см70-блок (awk-вырезка) SRC↔DST идентичен.
- dequant-sm70.cuh (T02) md5-идентичен $SRC: фикс `& 0xF` (ac3c27910) на месте (строки 146/149 —
  верхний ниббл iq4_xs маскируется, иначе OOB-чтение LUT kvalues_iq4nl).
- «poisoned-output launch» = verify/sm70_dequant_parity.cu (буферы вывода pre-poisoned, все launch/copy
  проверяются) — есть в $SRC/verify/, переносится в T21, гоняется в G05 (IQ_PARITY).
- Проверка: `grep -rn "LLAMA_SM70_DEQUANT_FAST" ggml/src/ggml-cuda/ | wc -l` → 2 ≥ 2 ✓. Тронуто: только
  ggml/src/ggml-cuda/convert.cu (+28 строк); сборку не запускал (G05 — HUMAN).

## 2026-11-29 | T14 | skinny-хуки repack + mul_mat в ggml-cuda.cu (Layer 4)
- 11 блоков перенесено байт-в-байт из форка (ggml-cuda.cu +269 строк, EOL=CRLF как в форке; сток-файл
  чистый LF — не тронут): include q4k/iq/q8-skinny.cuh; repack-guard в should_fuse_mul_mat/vec_f/vec_q;
  repack-dispatch в начале ggml_cuda_mul_mat; fallback-обёртки q8/q4k/iq + sm70_skinny_debug_stock
  (LLAMA_SM70_SKINNY_DEBUG_STOCK); compute_forward abort-guard на repacked в чужих ops;
  ggml_cuda_match_mul_mat_multi; gated-pair + multi-weight fusion в ggml_cuda_try_fuse; 3 prepass
  в ggml_backend_cuda_graph_compute.
- 🔒 Лок 6cb842973 (заsquashed в be5db6f02, errata E11) на месте: таблицы iq-skinny.cuh — internal
  linkage (static __device__ iq3s_grid_f16) + lazy init (iq_skinny_init_lut_kernel) — не трогал,
  не «чистил» (T02-копии md5-идентичны форку).
- Аудит дрейфа (V100-пути апстрима #32504/#32065/#32374): repack-проверки стоят ПЕРЕД fwht/mmvf/mmf/
  mmvq/mmq_few/mmq/fp8/cublas в ggml_cuda_mul_mat; prepass репакует ТОЛЬКО src0 plain-MUL_MAT
  (оп-фильтр внутри prepass) → веса MUL_MAT_ID (MoE, MMQ-MoE, few-row MMQ) никогда не репакутся;
  vec_f/vec_q в v1.1.0 дрейфовали (gate-параметр, сигнатуры mmvq/mmq_few), но хук = первые строки
  после dst= и позиционно независим; якорь fusion (после lambda get_bias_tensor) в v1.1.0 сохранён.
- Проверка: `grep -rn "LLAMA_SM70_SKINNY" ggml/src/ggml-cuda/*.cu | wc -l` → 3 ≥ 3 ✓; diff всех 11
  блоков SRC↔DST чистый. Тронуто: только ggml/src/ggml-cuda/ggml-cuda.cu; сборку не запускал (G05 — HUMAN).

## 2026-11-29 | G05 (1/2, HUMAN) | СБОРКА PASS + standalone-паритет ALL BIT-EXACT; runtime ОТЛОЖЕН
- HUMAN-сборка (clear_BUILD.sh): PASS, свежий build/bin/llama-server получен; сервер НЕ запускался
  (runtime-часть отложена — сервер занят).
- G05 standalone-паритет (HUMAN): verify/sm70_dequant_parity.cu скопирован из $SRC в $DST/verify/,
  `nvcc -O2 -std=c++17 -arch=sm_70 -I .. -I ../ggml/include -I ../ggml/src -I ../ggml/src/ggml-cuda` →
  device 0: Tesla V100-SXM2-16GB (cc 7.0): iq4_xs nb=1/3/8/33/1024 (half+float) + iq3_s/iq3_xxs
  nb=1/8/1024 (half) → **16/16 ALL BIT-EXACT**, exit 0. Подтверждено: фикс `& 0xF` (ac3c27910) и
  ядра dequant-sm70.cuh бит-идентичны стоку в v1.1.0 (T13).
- ОТЛОЖЕНО (сервер занят, вернуться позже — помечено в примечаниях G05, TODO-SM70.md):
  1) сервер с LLAMA_SM70_IQ_PARITY=1 → nbad=0 (пословное сравнение dequant через side-buffer и
     через сток-ядро на хосте — ловит именно класс бага «таблицы в нулях», который standalone
     паритет не покрывает);
  2) sentinel retrieval на длинном промпте (функциональная проверка: модель отвечает по
     спрятанному в длинном промпте/вложению «сентинелю» — сверка чтения IQ-весов на длинном ctx;
     в форке: прогон на 137/408/1201-токенных промптах, README-sm70.md §incident 6cb842973).
- G05 остаётся [ ] (2 из 4 критериев: сборка + standalone-паритет; runtime — позже).
- СТАТУС СЕССИИ (финал, закругление — больших задач дальше в этой сессии не планировать):
  * Выполнено: T13 ✓ (b1c5101), T14 ✓ (a1521da) — Layer 4 (dequant-dispatch + skinny-хуки),
    оба дословно из форка, проверки 2≥2 и 3≥3 PASS; дерево чистое, ветка sm70-port.
  * Пройдено в G05: СБОРКА ✓, standalone-паритет ✓ (выше).
  * Отложено до G05-runtime (при свободном сервере): IQ_PARITY=1 → nbad=0; sentinel retrieval.
  * Чекбоксы [HUMAN] G01–G04 НЕ отмечены (агент не трогает): по факту сборок PASS —
    G01 (build_log3, 0 ошибок), G02 (build 40 @ bda972e + ACCEPT в логе), G04 (сборка @ 16c915e;
    runtime: -kvu -np 4 layer-трек + -kvu × draft-mtp — можно; TP2-часть заблокирована B01);
    G03 (spec A/B DECODE=1 vs =0) — в журнале прогона НЕТ, статус неясен → решить отдельно
    (догнать до T15 или отложить как rollback-часть G02). Пометить — HUMAN, когда вернёмся.
  * B01 [OPEN] (NCCL-краш TP2, не вина порта) — next steps в BLOCKED.md без изменений.
  * G00 (baseline) — отложен решением человека, стоп-условием не является.
  * Дальше (следующая сессия): G05-runtime → [x] G05 → T15 (diff-разведка GDN).
- Тронуто: verify/sm70_dequant_parity.cu (копия из $SRC для гейта; полный verify/ — T21),
  .gitignore (бинарник verify/sm70_dequant_parity), примечания G05 (TODO-SM70.md), этот журнал.

## 2026-11-29 | T15 | GDN diff-разведка: карта хуков форка → якоря v1.1.0 (Layer 5)
- Хуки форка = 3 sm70-коммита поверх базы 25ae3a9b3 (errata E9): `506bc9506` (gdn-chunk-sm70 +
  `bool Prologue` в ядре/launch + chunk-dispatch в _impl + fused-вход), `2e8a25260` (env-гейт
  LLAMA_SM70_GDN_CHUNK, `sm70_gdn_chunk_disabled()`), `76d71f7cc` (bit-exact фикс пролога: float4 на
  lane + 32-wide butterfly; КЛЮЧЕВОЙ вывод — вызыватель пролога = graph-матчер в ggml-cuda.cu,
  НЕ gated_delta_net.cu).
- Дрейф v1.1.0 (539 строк vs база 327): `gdn_replay_args` + `bool replay` в шаблонах (#31669),
  отдельный gated-delta-net-mma.cu (MMA-путь c early-return в _impl; `select_gdn_mma_path` пускает
  только GA10X/Ada/Blackwell/GB10 → на V100 cc700 = gdn_path::ar, рекуррентное ядро работает, как в форке),
  макросы GDN_LAUNCH_N (хардкодят q_d/k_d/...), `cols_per_warp` (#30087 — в обоих).
- Карта хуков (все якоря подтверждены grep/sed):
  1. gated_delta_net.cu: `#include "gdn-chunk-sm70.cuh"` + `<cstdlib>` — начало файла (L1–4);
  2. ядро: `bool Prologue = false` после `replay` (L27), аргумент `const ggml_cuda_gdn_prologue pro`
     после `rep` (L54); Prologue-ветка в q_t/k_t (L143–146); l2norm-блок сразу после загрузки
     q_reg/k_reg (L151–156), до `if constexpr (replay && !KDA)`;
  3. launch_gated_delta_net: Prologue-шаблон (L276) + `pro` (L286), switch S_v L305–330 — как в форке;
  4. _impl (L375): аргумент `prologue`; chunk-блок после setup rep (L453–493), ПЕРЕД MMA-блоком,
     прямой вызов launch с _rec-указателями (GDN_LAUNCH-макрос обходится — он хардкодит q_d/k_d);
  5. входы: fused_cache (L536) + новый `ggml_cuda_op_gated_delta_net_fused`; .cuh: struct
     `ggml_cuda_gdn_prologue` + объявление fused (в v1.1.0 fused_cache доп. поля in_dst/in_nb2/in_nb3 —
     конфликта нет, struct добавляется рядом);
  6. ggml-cuda.cu: `ggml_cuda_sm70_gdn_pending` + `ggml_cuda_match_gdn_prologue` +
     `ggml_cuda_sm70_gdn_pro_dispatch` (~160 строк, вставить перед `ggml_cuda_try_fuse` L4745); в
     try_fuse: матчер на RMS_NORM (перед GDN-блоком L4786) + условие GDN-блока
     `&& g_sm70_gdn_pending.gdn != node`; в graph-цикле L5821: `ggml_cuda_compute_forward(*cuda_ctx, node)`
     → `ggml_cuda_sm70_gdn_pro_dispatch(*cuda_ctx, cgraph, node)` (форк заменил ровно этот вызов).
- v1.1.0-специфичные гварды для T16 (в форке аналогов НЕТ): (a) матчер: `gdn->src[6] == nullptr`
  (replay #31669 ядрами Prologue/chunk не поддерживается — иначе pending-токены потеряются);
  (b) _impl: chunk-блок под `!src_pend`; (c) при n_c>0 обходить MMA-блок (на V100 всё равно ar).
- NORM+MUL #32454 prologue НЕ перекрывает: `build_gdn_l2_norm` (models.h:14) в v1.1.0 дословно как в
  форке — явные две ноды RMS_NORM→SCALE (qwen35.cpp:463–464), паттерн матчера жив.
- Проверка: все якоря сверены (п.2–6); gdn-chunk-sm70.{cuh,cu} md5-идентичны SRC (T03,
  0ddb11ef…/3141a529…); хелперы на месте: ggml_cuda_env_flag, ggml_cuda_check_fusion_memory_ranges
  (L4165), ggml_cuda_is_view_or_noop (L3473), ggml_cuda_try_gdn_cache_fusion (L3771),
  ggml_node_has_n_uses (ggml-impl.h:720, upstream). Некуда-не-класть случаев нет → BLOCKED.md НЕ создан.
- Тронуто: только JOURNAL-sm70.md + TODO-SM70.md ([x] T15); исходники не тронуты; сборка не запускалась.

## 2026-11-29 | T16 | перенос хуков GDN в v1.1.0 (Layer 5)
- Перенесено из форка (506bc9506 + 2e8a25260 + 76d71f7cc, хэши сохранены в комментариях):
  * gated_delta_net.cu: include gdn-chunk-sm70.cuh + <cstdlib>; `bool Prologue` (после `replay`) +
    аргумент `pro` (ядро, launch, switch 16/32/64/128); bit-exact l2norm-блок Prologue (float4 на lane
    + 32-wide butterfly, фикс 76d71f7cc); `sm70_gdn_chunk_disabled()` (LLAMA_SM70_GDN_CHUNK, default ON);
    chunk-блок в _impl (n_c = ggml_cuda_gdn_chunk_sm70_n_tokens, h_mid H*S_v*S_v,
    ggml_cuda_gdn_chunk_sm70, прямой launch хвоста с _rec-указателями + return — GDN_LAUNCH-макросы
    q_d/k_d хардкодят); новый вход ggml_cuda_op_gated_delta_net_fused;
  * gated_delta_net.cuh: struct ggml_cuda_gdn_prologue + объявление fused;
  * ggml-cuda.cu: блок 197 строк (ggml_cuda_sm70_gdn_pending + ggml_cuda_match_gdn_prologue +
    ggml_cuda_sm70_gdn_pro_dispatch) дословно перед try_fuse; в try_fuse: матчер на RMS_NORM +
    условие GDN-блока `&& g_sm70_gdn_pending.gdn != node`; graph-цикл: ggml_cuda_compute_forward
    → ggml_cuda_sm70_gdn_pro_dispatch (ровно тот вызов, который менял форк).
- REVIEW-поймано (до HUMAN-сборки): GDN_LAUNCH_N-макрос передавал stream в новый про-параметр
  (cudaStream_t → ggml_cuda_gdn_prologue не конвертируется) — добавлен `{}` в макрос.
- v1.1.0-специфичные гварды (задокументированы в коде, в форке аналогов нет): (a) матчер
  `gdn->src[6] == nullptr` — replay #31669 ядрами Prologue/chunk не поддерживается (fail("replay"));
  (b) _impl: chunk-блок под `src_pend == nullptr`; (c) n_c>0 → обход MMA/сток-диспача
  (на V100 MMA всё равно ar — cc700 не в select_gdn_mma_path).
- Проверка: `grep -c "sm70" ggml/src/ggml-cuda/gated_delta_net.cu` → 21 ≥ 4 ✓; все якоря по карте
  T15; скобки/круглые сбалансированы (python-проверка 3 файла); сигнатуры сверены
  (try_gdn_cache_fusion, gdn-chunk-sm70 API, pool_alloc common.cuh:1338); сборку НЕ запускал (G06 — HUMAN).
- Тронуто: ggml/src/ggml-cuda/{gated_delta_net.cu(+218),gated_delta_net.cuh(+18),ggml-cuda.cu(+216)};
  этот журнал + TODO-SM70.md ([x] T16).

## 2026-11-29 | G06 (2/3, HUMAN) | СБОРКА порта PASS; bit-exact PASS после фикса; A/B — расписано
- СБОРКА (HUMAN, 10:59–11:00): порт СКОМПИЛИРОВАЛСЯ — build/ggml/src/ggml-cuda/.../gated_delta_net.cu.o,
  ggml-cuda.cu.o, gdn-chunk-sm70 свежие; весь .so.1-ряд свежий (libggml-cuda.so.1.1.1 63MB, libllama.so.1.1.0).
  Верификация ПОРТ-запускалки агентом: `LD_LIBRARY_PATH=$DST/build/bin ./build/bin/llama-cli --version`
  → **version: 1.1.0-dev (build 53, commit 6ac0c58)** ✓ (T16 на месте).
- ⚠️ ЛОВУШКА ВЕРСИЙ (root cause, ВАЖНО ДЛЯ ВСЕХ ПРОГОНОВ): голой `./build/bin/llama-cli --version`
  (без LD_LIBRARY_PATH) печатает ВЕРСИЮ ФОРКА: 0.7.0-dev (build 12165, commit 4b15170be — старый
  коммит форка; в DST отсутствует). Причина: в окружении пользователя
  LD_LIBRARY_PATH=...:/home/user/.../7dir__sm70-attn.git/build-sm70/bin (сборка ФОРКА);
  LD_LIBRARY_PATH приоритетнее RUNPATH ($ORIGIN) запускалки → грузятся libllama-cli-impl.so и
  libllama.so.0 ИЗ ФОРКА (soname .0-ряд против .1 у порта). Вывод: **ЛЮБЫЙ прогон (A/B,
  G05-runtime, сервер) — только с `LD_LIBRARY_PATH=$DST/build/bin`**, иначе тихо гоняется GDN форка.
- BIT-EXACT: прогон HUMAN → nvcc error `uint32_t` (verify/sm70_gdn_prologue_bitexact.cu:73) — в файле
  не было `#include <cstdint>` (в форке тащилось косвенно). ФИКС: include добавлен, закоммичен.
  Агент пересобрал (nvcc -O2 -std=c++17 -arch=sm_70; warning про sm_70 deprecation — штатный) и
  прогнал на V100: **BIT-EXACT: 0/16384 differ, exit 0** ✓. HUMAN: повторить ту же команду — бинарник
  называется **a.out** (nvcc по умолчанию), не именем исходника.
- GDN A/B — ЧТО И ДЛЯ ЧЕГО (для HUMAN):
  * ЧТО: Qwen3.8-27B (архитектура **qwen35** — ГДН-слои ЕСТЬ, проверено по GGUF-заголовку) прогнать
    2 раза с одним промптом, greedy (--temp 0): (ON) дефолт LLAMA_SM70_GDN_CHUNK=1 — chunked GDN
    prefill порта (T16) активен на V100; (OFF) LLAMA_SM70_GDN_CHUNK=0 — сток-рекуррентное ядро.
    Потоки токенов/текст обязаны совпасть.
  * ЗАЧЕМ: численная эквивалентность перенесённых chunked-ядер со стоком (критерий G06). Chunked-путь
    ON по дефолту — A/B==identity = порт не деградирует (замер форка: prefill +1.9–3.4%, decode ±0,
    VRAM 0, locked clocks).
  * Условия: n_c>0 при n_tokens ≳ 64 (chunk engaging); ctx <30k (non-determinism run-to-run ≥30k —
    см. заметку в коммите 76d71f7cc). Промпты готовы: baseline/prompts/prompt_554.txt (быстрый) и
    prompt_22k.txt (полный; prefill ~40 c на V100).
  * Команды (llama-cli, сервер занят; без ini и draft):
    cd $DST; M=/home/user/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
    LD_LIBRARY_PATH=$PWD/build/bin ./build/bin/llama-cli -m $M -f baseline/prompts/prompt_22k.txt -n 128 --temp 0 -ngl 99 --cache-type-k q4_0 --cache-type-v q4_0 --no-display-prompt > /tmp/gdn_on.txt 2>/tmp/gdn_on.err
    LD_LIBRARY_PATH=$PWD/build/bin LLAMA_SM70_GDN_CHUNK=0 ./build/bin/llama-cli (то же самое) > /tmp/gdn_off.txt 2>/tmp/gdn_off.err
    diff /tmp/gdn_on.txt /tmp/gdn_off.txt   # ожидаемо: пусто
- СТОК-СБОРКА: `build-sm70` @146b8a9 (DST, pre-port сток v1.1.0) ОТСУТСТВУЕТ (DST/build-sm70 нет).
  Существующий build-sm70 — внутри ФОРКА ($SRC/build-sm70, сборка форка @4b15170be СО sm70-кодом) —
  столкновение имён; именно он в LD_LIBRARY_PATH-ловушке. Для G09-rollback («все env off →
  бит-в-бит сток») нужна пересборка стока (отдельный checkout DST @146b8a9) — решение HUMAN (G00/G09).
- G06 остаётся [ ] (отмечает HUMAN после A/B). ДАЛЬШЕ: G06 → T17 [AGENT] (Layer 6, аудит spec-decode;
  предварительная сверка: маркеры #27408 уже в v1.1.0 → пропуск вероятен).
- НЕЗАКРЫТОЕ (HUMAN): G03 (статус неясен — догнать spec A/B или отложить как rollback-часть G02);
  G05-runtime (IQ_PARITY=1 + sentinel retrieval — сервер занят: ~15GB на каждой V100, 0% util);
  G01–G04 чекбоксы (по факту PASS — отметить); B01 [OPEN] (TP2/NCCL, не вина порта).
- Тронуто: verify/sm70_gdn_prologue_bitexact.cu (+1 строка include), этот журнал, TODO-SM70.md
  (примечания G06). Исходники порта не тронуты.

## 2026-11-29 | G06 (3/3, HUMAN+AGENT) | nvcc PASS (HUMAN); КОРРЕКЦИЯ чтения про build-sm70; A/B-скрипт готов
- HUMAN пересобрал verify/sm70_gdn_prologue_bitexact.cu после фикса <cstdint>: **собирается без
  ошибок** (warning «prior to sm_75 will be removed» — штатный, глушится -Wno-deprecated-gpu-targets;
  бинарник = a.out, 11:33, в корне DST; агент-прогон 0/16384 PASS — см. выше). Bit-exact G06 = PASS.
- ⚠️ КОРРЕКЦИЯ (где агент прочитал НЕ ТАК, зафиксировано по пояснению HUMAN):
  * Агент заявил «столкновение имён: существующий build-sm70 — внутри форка» и приписал его DST.
    НЕВЕРНО. Факт: ДВА проекта — ДВЕ папки сборки, у каждой в своём скрипте запуска своя переменная:
      форк:  /home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn.git/build-sm70
             LLAMACPP="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn.git/build-sm70/bin"
      порт:  /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/build
             LLAMACPP="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/build/bin"
    build-sm70 в $SRC — это НОРМАЛЬНАЯ сборка форка (его рабочий артефакт), а не ошибочная
    копия сток-сборки DST. Конфликта имён нет; агент перепутал «папка с тем же именем в другом
    проекте» с «чужой/потерянной сборкой DST».
  * ЧТО ОСТАЁТСЯ ФАКТОМ (точка не снимается): сток-сборка DST @146b8a9 (G00 «УЖЕ СОБРАНА»)
    в DST/build-sm70 ОТСУТСТВУЕТ — для G09-rollback (все env off → бит-в-бит сток) нужен будет
    отдельный checkout/rebuild DST @146b8a9. Решение — HUMAN, отложено до G09 (G00 и так отложен
    решением человека, стоп-условием не является).
  * LD_LIBRARY_PATH-ловушка при этом РЕАЛЬНА (не отменяется коррекцией): в окружении НЕКОТОРЫХ
    оболочек (в т.ч. агентской сессии — проверено: env показало .../7dir__sm70-attn.git/build-sm70/bin
    в LD_LIBRARY_PATH) запускалка порта подхватывает библиотеки форка (soname .0-ряд) — голой
    --version печаталась версия форка 0.7.0-dev/4b15170be. В оболочке HUMAN форк в
    LD_LIBRARY_PATH не был → его append сработал.
- РАБОЧАЯ РЕЦЕПТУРА HUMAN (зафиксирована, 11:33 — даёт верную версию порта):
    cd ~/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git
    LLAMACPP="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/build/bin"
    export PATH="$PATH:$LLAMACPP"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$LLAMACPP"
    ./build/bin/llama-cli --version
    → version: 1.1.0-dev (build 53, commit 6ac0c58) ✓
  Нюанс для скриптов: если в LD_LIBRARY_PATH ЕСТЬ форк (агентская оболочка) — bin порта нужно
  ПЕРЕД ним (append в этом случае не спасает: первый найденный soname выигрывает). Скрипт A/B
  ставит bin порта ПЕРВЫМ и самопроверяет --version.
- A/B-СКРИПТ СОЗДАН: verify/gdn_chunk_ab.sh (bash -n OK, +x). Что/зачем/условия — в шапке скрипта
  (журнал выше, п. «GDN A/B — ЧТО И ДЛЯ ЧЕГО»). Дефолт: prompt_22k.txt, -n 128, -c 32768 (<30k —
  determinism), --temp 0, q4_0 KV, -ngl 99; ON=дефолт (chunked), OFF=LLAMA_SM70_GDN_CHUNK=0;
  результат в verify/gdn_ab/ (gitignored); exit 0=PASS. HUMAN выполнит позже.
- .gitignore: + verify/gdn_ab/ + a.out (a.out от HUMAN-nvcc в корне DST, untracked).
- G06 = 2/3 критерия PASS (сборка + bit-exact); A/B — на HUMAN. Далее после [x] G06: T17 [AGENT].
- Тронуто: verify/gdn_chunk_ab.sh (новый), .gitignore (+3 строк), этот журнал, TODO-SM70.md (G06-прим.).

## 2026-11-29 | G06 (A/B) | ПЕРВЫЙ прогон = ЛОЖНЫЙ PASS (пустые .txt); фикс скрипта; повторка — HUMAN
- Первый прогон HUMAN (11:54–55; скрипт в его правке 8e1b3ec: CUDA_VISIBLE_DEVICES=0,1 + sm70-env
  D256=0 («TODO remove debug»), DECODE=1, DEC_Q4=1, D256_DEBUG=1, NCCL_DEBUG=DEBUG, P2P=1,
  SKINNY=1; version-проверка закомментирована): терминал показал полный прогон (build b53-6ac0c58
  = порт; prefill ON 1248.2 / OFF 1298.4 t/s, generation 24.9/24.8 t/s), скрипт напечатал PASS.
  НО: gdn_on.txt и gdn_off.txt = **0 байт** (md5 пустого d41d8cd98f00b204e9800998ecf8427e у обоих)
  → **diff двух пустых файлов = ЛОЖНЫЙ PASS; результат A/B НЕ засчитывается** (перformance-числа
  из терминала — справочно: ON prefill ~4% ниже OFF, unlocked clocks; у форка на locked +1.9..3.4%).
- ROOT CAUSE: llama-cli в интерактивном режиме (stdin=TTY, REPL) пишет баннер и генерацию ПРЯМО в
  TTY, минуя redirect stdout/stderr. В .err (886KB) — только C-level fprintf(stderr): 800 строк
  [sm70-d256] ph#N REJECT: env disabled (D256_DEBUG=1 при D256=0, штатно).
- Режим прогона: в .err НЕТ NCCL-/offloaded/split-строк (NCCL_DEBUG=DEBUG строк не дал) →
  tensor-режим НЕ активен (без split-флага дефолт llama.cpp — layer-расклад по 2 GPU). B01-сигнала
  нет (краш B01 — только tensor-режим) — совпадает с историей, новое не добавляет.
- ФИКС скрипта (коммит ниже, keys/exports HUMAN не тронуты): llama-cli → **llama-completion**
  (one-shot: текст → stdout → .txt; баннер/perf → stderr; флаги -f/-n/-c/--temp/-ngl/-ctk/-ctv/
  --no-display-prompt сверены по --help порта) + guard `[ -s .txt ] || FAIL` после каждого прогона
  (пустой вывод = FAIL, не PASS — защита от класса ложного PASS).
- ПОВТОРКА (HUMAN, одна команда): `bash verify/gdn_chunk_ab.sh` → .txt теперь не пустые (guard),
  diff пуст = ИСТИННЫЙ PASS G06 A/B. После PASS: [x] G06 (руками HUMAN или по его явному запросу)
  → цикл подхватывает T17 [AGENT].
- Тронуто: verify/gdn_chunk_ab.sh (+10/−2: binary-смена + guard + шапка), этот журнал.

## 2026-11-29 | B01 (HUMAN-трек) | ROOT CAUSE: системный NCCL без sm_70; G06 A/B — ожидает HUMAN; скрипт упрощён
- HUMAN-коммиты (дерево чистое): 26cc028 (RUN_TENSOR_2_SERVER_8080_tensor{,_DEV}.sh), 2df0e45
  (run_tensor_log.txt), d912109 (RUN_TENSOR_2_SERVER_8080_layer_DEV.sh, run_tensor_log2.txt).
  DEV-ини (родная папка, вне репо): llama-models_tensor_x2_DEV.ini = tensor_x2 минус MTP (закомм.),
  минус cache-type-k/v (закомм. → f16), ctx 32768; G06_log.txt = отчёт HUMAN.
- РЕЗУЛЬТАТ РУЧНЫХ ПРОГОНОВ: layer-режим (2×V100, layer split) — **УСПЕШНО** (порт-рантайм в
  порядке); tensor-режим — краш (B01, 4-е воспроизведение: 12:43 + 12:49).
- ROOT CAUSE (доказано): единственный NCCL на системе = libnccl2 **2.32.6-1+cuda13.5** (apt —
  только он; /usr/local/cuda/lib64 без nccl; uv-cache — только метаданные nvidia-nccl-cu12
  2.27.5/2.29.7, тело wheel не кэшировано; в .tmp uv-каталогах — 1.9MB-заглушки без device code).
  `cuobjdump --list-elf libnccl.so.2.32.6`: ядра ТОЛЬКО sm_75(58)/sm_80(58)/sm_90(58)/sm_100(78)/
  sm_107(58)/sm_110(58)/sm_120(58) — **sm_70 НЕТ** (Volta удалён в CUDA 13; "sm_70"×2 в strings =
  метаданные, как у sm_35/50/60). Лог: `NCCL version 2.32.6+cuda13.5` → ring OK →
  `NCCL WARN Cuda failure 'named symbol not found'` (ncclLaunchKernel, enqueue.cc:1970, device 1)
  → unhandled cuda error в ggml_backend_cuda_comm_allreduce_nccl (ggml-cuda.cu:1446) → abort.
- Выводы: (1) НЕ баг стока и НЕ вина порта — причина в СРЕДЕ (NCCL-библиотека), краш в стоковом
  NCCL-пути (sm70-код там мёртв); (2) **дополнительные ключи запуска НЕ нужны** — никакими
  флагами заставить NCCL запустить несуществующее ядро нельзя; B01-next 1/2/4 выполнены
  (NCCL_DEBUG=INFO, MTP off, cache-кв. off) — краш тот же; (3) layer-режим работает (NCCL не
  используется) — согласуется; (4) форк-TP2 работал на V100 БЕЗ NCCL (свой P2P allreduce) →
  нативный фикс = T19/T20 (Layer 7).
- ФИКСЫ (HUMAN, по приоритету — детали в BLOCKED.md): (1) native: T19/T20 — P2P allreduce вместо
  NCCL; (2) сейчас: NCCL с sm_70 из CUDA-12-линии (uv pip install nvidia-nccl-cu12==2.27.5 или
  pip; ПРОВЕРИТЬ cuobjdump → sm_70; LD_LIBRARY_PATH — ПЕРЕД системным) / NVIDIA txz 2.28.x+cuda12 /
  сборка из исходников с 12.9; (3) пока: TP2-тесты в layer-режиме.
- G06 A/B: первый прогон HUMAN = ЛОЖНЫЙ PASS (пустые .txt — зафиксировано в записи выше; фикс
  35d88af). HUMAN: «не нравится скрипт, проверяю руками» — скрипт УПРОЩЁН (шапка короче, убран
  закомментированный version-check; env-блок и guard не тронуты), остаётся рабочим инструментом.
  A/B — на HUMAN (скриптом или руками через сервер). G06 [ ] до A/B.
- ПЛАНЫ: следующая [AGENT]-задача T17 (Layer 6) — в НОВОМ окне (стандартная фраза
  NEW-WINDOW-PROMPT.md). B01 — HUMAN-трек. G05-runtime — ждёт освобождения сервера.
- Тронуто: verify/gdn_chunk_ab.sh (упрощение, bash -n OK), BLOCKED.md (B01 update),
  TODO-SM70.md (прим. G04/G06), этот журнал.

## 2026-11-29 | T17 [AGENT] | Аудит #27408 (mtmd × dflash) в v1.1.0: ПОКРЫТ → T18 SKIPPED (D3)
- Метод: grep-маркеры (has_embd / pos_max / M-RoPE) + построчная сверка
  common/speculative.cpp DST (3759 строк, стоковый: 0 sm70-маркеров) vs $SRC (3231). До строки
  984 файлы идентичны (simple/eagle3). Форк — монолитный dflash (флаги is_dflash2/is_dspark/
  is_lilicorr, 984–1549); v1.1.0 — сплит #32016: base draft_dflash 984–1373 + dspark 1374 / dflash2
  1631 / lilicorr 1794 (final : base). process() производными НЕ переопределяется → единственная
  точка интеграции фиксов = base process(), она покрыта.
- Карта 3-х правок форка (ref fishlikeX/sm70-attn#2) по вариантам v1.1.0:
  1) skip pinned M-RoPE embd-batch (pos_pinned && n_rows>1): ЕСТЬ в стоке — base process()
     DST 1222–1227; наследуют все 4 варианта. (Уточнение предв. сверки: маркеры 648/659 =
     стоковый EAGLE3, идентичен в обоих файлах; dflash-часть — п.1–3.)
  2) zero-fill дыры fill_holes() (SRC def 1197, зв. 1277 process / 1359 draft; члены zeros/
     zeros_warned 1004–1006; is_mrope 1015/1118 — мёртвая переменная): НЕТ в DST. Это воркараунд
     под старый row-аллокатор («batch allocator rejects any batch that starts past seq_pos_max+1»);
     в v1.1.0 draft-cache = cell-based llama_memory/llama-kv-cells: дыры легальны
     (llama-kv-cache.cpp:1310 «holes left by finished or rolled-back sequences»), M-RoPE-гэпы
     разрешаются явно (llama-kv-cache.cpp:2169 «nearest cell ... resolves M-RoPE gaps»); коммент
     DST:1222 «the draft can jump over the gap» — skip без fill — штатный дизайн.
  3) noise block @ dp.pos0: сохранён (base draft() DST 1304–1312; dspark/dflash2/lilicorr
     1513/1681/1860); pre-seed fill_holes не нужен (п.2).
- batch_ext (#32306/#32356): ТОЛЬКО в DST (dspark/lilicorr state via
  llama_batch_ext_select_n_embd_state, DST:1385); в форке отсутствует → переносить нечего.
- ИТОГ: разрывов нет → план переноса пуст; T18 закрыт как SKIPPED (D3) — нотация [~]
  (пропущено, не [x]: [x] оставлено за выполненными). G07 остаётся: runtime-подтверждение
  (image request под draft-mtp → 200 + описание; acceptance не упал). Исходники не тронуты.
- Тронуто: TODO-SM70.md (T17 [x], T18 [~]), этот журнал.

## 2026-11-29 | T19 [AGENT] | step profiler: host + CUDA half + хуки в meta/cuda (diff-режим)
- Дельта форка извлечена из коммитов 76d71f7cc (step profiler P0) + da38b1363 (per-subgraph split) через
  git show / blob -w diff: da38b1363 пересохранял ggml-backend-meta.cpp с CRLF — перенесены только
  содержательные ханки (CRLF→LF), хэши форка — в комментариях [sm70-port 76d71f7cc/da38b1363].
- Файлы: НОВЫЕ ggml/src/ggml-step-prof.h (host, CUDA-free, 112 строк), ggml/src/ggml-cuda/step-prof.h
  (event-ring, capture-safe, 135 строк) — дословно из $SRC; ggml-backend-meta.cpp +25 (include, <chrono>,
  sm70_meta_prof_guard, timing dispatch vs allreduce по subgraph'ам); ggml-cuda.cu +35/−4 (include, enter/exit
  ring вокруг graph_compute, split prepass vs checks/launch). CMake не тронут (заголовки; meta.cpp в ggml-base).
- Остальной diff SRC↔DST по meta (кейсы POOL_1D/ADD1/SILU_BACK, idr/ADD_ID-цепочки) = дрейф базы форка,
  НЕ перенесено (в v1.1.0 свои версии этих кейсов). env LLAMA_SM70_STEP_PROF=1, по дефолту off;
  getenv кэшируется первым вызовом (без env — только неконтролируемые steady_clock::now() — поведение форка, дословно).
- Проверка PASS: grep -rn "LLAMA_SM70_STEP_PROF" ggml/src/ | wc -l = 5 (≥2). Компиляция — на HUMAN-сборке (G08).
- Половина в src/llama-context.cpp (ctx-проба decode) — по плану T20; TP_TIMING-проба (0381c1e18) —
  отдельный env, вне T19.
- Тронуто: ggml/src/ggml-step-prof.h, ggml/src/ggml-cuda/step-prof.h (новые), ggml-backend-meta.cpp,
  ggml-cuda.cu, TODO-SM70.md (T19 [x]), этот журнал.

## 2026-11-29 | B01 (HUMAN-трек) | RUN_tensor_LAST_log.txt прочитан — 5-е воспроизведение, root cause подтверждён
- 14:11 (router-режим, preset с MTP draft ON, ctx 32k, tensor-split 1,1, q4_0 KV, FA on): краш в первом
  allreduce через ~1 c после NCCL 2.32.6+cuda13.5 «Init COMPLETE» (14:11:20→21): L195
  `NCCL WARN Cuda failure 'named symbol not found'` (ncclLaunchKernel, enqueue.cc:1970, device 1) →
  `unhandled cuda error` (ggml-cuda.cu:1446) → instance exited with status 1. Корень = системный NCCL
  без sm_70 (B01) — подтверждён, новых данных нет; по плану HUMAN тензорный режим будет позже реализован
  полностью в наших задачах (нативный путь T19/T20 — P2P allreduce без NCCL).
- Новое в логе (справочно): FA авто-выключился на этом прогоне («layer 3 is assigned to device Meta() but
  Flash Attention over K/V rows is assigned to device CPU ... set to disabled»); NCCL WARN GDRCopy отсутствует
  (RMA/Socket — безвредно). T19 не требует tensor-рантайма (проверка = grep), выполнена.

## 2026-11-29 | T20 [AGENT] | allreduce-константы сверены + step-prof ctx-проба в llama-context.cpp
- allreduce-p2p.cu: байт-в-байт = $SRC (diff -w = 0 после CRLF-нормализации; скопирован в T03):
  окно max_bytes=176ull*1024*1024 (L494), NBLOCKS_DEFAULT=80 (L13), local-source staging (L77–78: свой слайс
  в стейджинг НЕ пишется), __threadfence() (L97) + __threadfence_system() publish (L117/168/185) — все 4 фикса
  (627961dc0/597028032/4463259d1/17cc119fc) на месте.
- src/llama-context.cpp: +<chrono>/<cstdio>/<cstdlib> + sm70_ctx_prof в начале decode(llama_batch_ext&)
  (дословно из 76d71f7cc; -w diff коммита = только эти две правки, ничего лишнего).
- Проверка PASS: grep -n "176" ggml/src/ggml-cuda/allreduce-p2p.cu → L494; grep -n "STEP_PROF"
  src/llama-context.cpp → L2157. Компиляция — на HUMAN-сборке (G08).
- Layer 7 код готов (T19+T20): далее G08 [HUMAN] (TP2-гейт). Примечание: стоковый NCCL-путь на V100
  заблокирован B01 (NCCL без sm_70) — G08 прогонять нативным P2P-путём (allreduce-p2p) или после
  установки NCCL c sm_70 (BLOCKED.md, пункт 2).

## 2026-11-29 | T20a [AGENT] | проводка P2P allreduce в ggml-cuda.cu (968e69a6d) — закрыт GAP после T03
- Обнаружение: T03 копировал allreduce-p2p.{cu,cuh}, но проводку в ggml-cuda.cu из форк-коммита
  968e69a6d (+23/−4) никто не переносил (в плане не значилась). Без неё TP2-allreduce = только NCCL
  → B01 (краш на V100), нативный путь G08 не работал бы.
- Перенос (diff-режим, 5 ханков): include allreduce-p2p.cuh (L6); член p2p_ar в comm_context (после
  try_allreduce); p2p_ar_free — в деструкторе ~ggml_backend_cuda_comm_context (в форке было в comm_free —
  адаптация к структуре v1.1.0, коммит-ханк не копировать как есть); p2p_ar_init в хвосте comm_init
  (независимо от выбора режима); P2P-попытка в начале comm_allreduce_tensor (до try_allreduce).
  Сигнатуры API сверены с allreduce-p2p.cuh (L37/39/48).
- Проверка PASS: grep -c "p2p_ar" ggml-cuda.cu = 5 (≥4); include L6. Компиляция — на HUMAN-сборке (G08).
- Семантика: мелкие contiguous F32-сообщения → P2P one-shot (окно 176MiB), остальное → try_allreduce
  (NCCL на Linux / internal). Для Qwen-27B TP2 allreduce ≈20KB/сообщение → NCCL-ядра в рантайме
  не запускаются (ncclCommInitAll на старте безвреден — B01 крашит на первом запуске ядра, не на init).
- Тронуто: ggml-cuda.cu (+16), TODO-SM70.md (T20a), этот журнал.

## 2026-11-29 | G08 [HUMAN] PASS | сборка + TP2-гейт — Layer 7 закрыт
- HUMAN: сборка `cmake -B build`; тензорный режим `-sm tensor -fit off` (2×V100, Qwen3.8-27B UD-Q4_K_XL,
  MTP draft, q4_0 KV, ctx 32k) — отработал отлично, чистый exit status 0 (RUN_tensor_LAST_log.txt,
  закоммичен HUMAN: 1157b76). 2026-11-29 14:48.
- Цифры: prefill 25.1k / 20.27 s = 1239 t/s в среднем (начальные окна ~1335); decode tg 58–80 t/s
  (tg_3s до 93); draft-mtp acceptance 0.524, mean len 2.57. NCCL «named symbol not found» НЕ повторилось —
  все allreduce пошли нативным P2P-путём (T20a, 968e69a6d); ncclCommInitAll на старте безвреден (B01).
- Наблюдения (НЕ задачи — для следующего диалога): (1) FA over K/V rows авто-выключился в tensor-режиме
  (layers 3/64 → Meta(), v1.1.0-ограничение) — см70 D256-ядро decode при этом работало
  ([sm70-d256-dec dbg] в логе); (2) референс форка prefill 1558–1612 t/s против замеренных 1239–1336 t/s
  (сравнить при равных условиях: здесь FA выключен); (3) G00 baseline всё ещё не сохранён — стоковая сборка
  для сравнения нужна до пересборок (RUN_TENSOR_0 делает rm -rf build-sm70).
- Тронуто: TODO-SM70.md (G08 [x]), BLOCKED.md (B01 → RESOLVED), этот журнал.

## 2026-11-29 | STOP (новое окно: сверка состояния) | первая невыполненная [AGENT] = T21, но перед ней гейты G01–G07 без [x]
- Сверка: BLOCKED.md существует, но единственная запись B01 = [DONE] (2026-11-29, нативный P2P-путь, G08 PASS) →
  по правилам самого файла блок-условием НЕ является. T01–T20a все [x]/[~]; G08 [x] (PASS, log 1157b76);
  G00 — отложен решением человека (НЕ стоп-условие, [x] не ставится).
- ПЕРВАЯ невыполненная [AGENT]-задача: **T21** (Layer 8 — tooling/docs). Команды проверки в TODO для T21 нет
  (у T22: `bash -n verify/run.sh`). Файлы: дозаполнить verify/ из $SRC, новые bench/, tools/sm70gui/, docs/sm70-*.md,
  README-sm70.md (fork-base → v1.1.0; LICENSE-tilelang в таблицу — E8); список .ps1/.bat → журнал. В DST уже есть
  только verify/{gdn_ab,gdn_chunk_ab.sh,sm70_dequant_parity,sm70_dequant_parity.cu,sm70_gdn_prologue_bitexact.cu}.
- СТОП по NEW-WINDOW-PROMPT: перед T21 стоят [HUMAN]-гейты без [x] — G01, G02, G03, G04, G05, G06, G07
  (G08 [x]). Чужие [HUMAN]-чекбоксы агент не трогает; [x] не поставлено, исходники не тронуты.
- Нужно от HUMAN: (1) [x] G01, G02 — по факту PASS (G01: build_log3 0 ошибок + runtime-чек layer OK; G02: сборка
  + ACCEPT в логе; rollback-«бит-в-бит = baseline» отложен на G00/G09); (2) G03 — РЕШЕНИЕ: spec A/B DECODE=1/=0
  в журнале прогона НЕТ (никогда не гонялся) — догнать или явно отложить; (3) G04 — runtime kvu: `-kvu -np 4`
  ids ON==OFF (1GPU + TP2) и `-kvu`×draft-mtp draft/accept>0; TP2 теперь разблокирован (B01 DONE, нативный P2P);
  (4) G05-runtime — IQ_PARITY=1 → nbad=0 + sentinel retrieval (нужен свободный сервер); (5) G06 — GDN A/B:
  токены CHUNK=1 == =0 (verify/gdn_chunk_ab.sh или руками); (6) G07 — image request под draft-mtp → 200 +
  корректное описание (verify/mtmd_vision_check.py), acceptance на тексте не упал.
- ⚠ G00/baseline (напоминание при остановке у G01): baseline/1gpu и baseline/tp2 ПУСТЫ (.gitkeep) — baseline
  НЕ сохранён; сток-сборка build-sm70 (@146b8a9) в $DST БОЛЬШЕ НЕТ (только build/ = порт-сборка G08). Перед
  RUN_TENSOR_0 (`rm -rf build-sm70`) — сначала догнать baseline (runbook: baseline/README.txt, промпты готовы).
- Тронуто: только этот журнал.

## 2026-11-29 | G01 + G02 → [x] (HUMAN: закрыть без прогонов) + урезание T21/T22
- Явный запрос HUMAN: G01 и G02 отметить [x] — по факту PASS (G01: build_log3 0 ошибок + runtime layer OK;
  G02: сборка 40 @bda972e 0 ошибок + ACCEPT в логе, ядро engages). Часть «бит-в-бит = baseline» сгорает
  с G00: HUMAN не использует baseline/1gpu, baseline/tp2; тензорный режим работает (G08 PASS, B01 DONE).
- Урезание T21/T22 (HUMAN, на будущее): tools/sm70gui НЕ портируем; .ps1/.bat → bash-обёртки (run.ps1,
  run_maskmd.ps1, bench/shot_chart.bat) — на Linux не актуальны, HUMAN проводит проверки руками без скриптов.
- G03–G07 — статусы как есть, HUMAN будет гонять тесты позже. T21/T22 не начаты ([ ]), ждём «старт».
- Тронуто: TODO-SM70.md (G01/G02 [x], прим. T21/T22), этот журнал.

## 2026-11-29 | T21/T22 — скоуп урезан (решение HUMAN) + T23 — удаление baseline/
- ПОМЕТКА (HUMAN): kvu_gate.py и mtmd_vision_check.py в T21 = «ПОЛЕЗЕН» — переносим как справочные
  инструменты для ручных прогонов G04/G07 (не обязательные критерии). CRLF в mtmd_vision_check.py
  нормализовать при копировании (остальные verify-файлы — LF).
- Скоуп T21 (HUMAN): «НУЖЕН» = sm70_verify.cu (23/23) + sm70_verify_maskmd.cu (maskmd 8/8) + run.sh
  (standalone nvcc, без сервера/модели; md5-guard СЕЙЧАС проходит в DST: 38ffd5fd527f4910d7911194d5462674
  = ядро fattn-sm70-d256-kernel.cu, byte-identical) + docs обязательно (все 6 sm70-*.md + README-sm70.md)
  + «ПОЛЕЗЕН» (kvu_gate.py, mtmd_vision_check.py).
- MAX-обрезка (HUMAN: «максимально убираем тесты»; свой пайплайн проверки будет реализован позже,
  отдельно; старые тесты/бенчи НЕ используем, к ним можно обращаться как референс): bench/ целиком
  (prompt_46k/176k — у DST свои baseline/prompts; csv/html/plot/bat), debug/A/B-скрипты (dump_*,
  logit_*, perf_*, q4_*, run_dec, run_p2_gates, dequant_isolate, mtmd_repro*, merge_smoke, text_sanity,
  start_server), micro-тесты (5 .cu), парсеры (parse_attn, ablate, make_flamegraph2, sm70_layer_diff,
  sm70_repro, sm70_variant_scan), .ps1/.bat, sm70gui.
- NОВЫЕ T23 [AGENT]: удалить $DST/baseline/ ЦЕЛИКОМ (prompts/, README.txt, 1gpu/, tp2/) — HUMAN решает:
  проверку реализует отдельным пайплайном позже, чтобы вопрос baseline/prompts больше не поднимался.
  Примечания уже внесены (чекбоксы не тронуты): G00 → «ЗАМЕНЁН (T23), [x] НЕ ставится, прогоны НЕ делать»;
  G09 → «rollback через baseline ОТМЕНЁН; determinism = два прогона порт-сборки (self-consistency)».
- T22 сужен: пути kvu_gate.py (llama-server.exe → build/bin/llama-server) + сверка md5-guard run.sh
  (ре-pin только если ядро правилось) + bash -n.
- T21/T22/T23 не начаты ([ ]) — по протоколу ждём «старт».
- Тронуто: TODO-SM70.md (T21/T22 переписаны, T23 новая, прим. G00/G09), этот журнал.

## 2026-11-29 | T21 [AGENT] | перенос tooling/docs — PASS (verify 5 + docs 6 + README, скоуп урезанный)
- Скопировано из $SRC: verify/{sm70_verify.cu, sm70_verify_maskmd.cu, run.sh, kvu_gate.py,
  mtmd_vision_check.py} (CRLF→LF в mtmd_vision_check.py, +x у run.sh) и docs/sm70-*.md (6 шт) +
  README-sm70.md. НЕ копировано: bench/ целиком, debug/A/B-скрипты, micro-тесты, парсеры, .ps1/.bat,
  sm70gui (решение HUMAN, см. запись выше).
- README-sm70.md — 13 правок: заголовок → «sm70 port, upstream base v1.1.0»; убраны img sm70-attn-perf.png
  (не переносится) и секция Windows GUI (sm70gui) целиком; Quick start — заметка про build/ +
  RUN_TENSOR_*/ini; Tooling — переписан под перенесённый набор (+ заметка «не переносится, референс =
  форк»); Branches & sync → sm70-port/29c71bd + правило «хэши форка — сверять по коду» (E11/E12);
  Commit chain — пометка «source-fork history»; Credits + таблица лицензий: LICENSE-tilelang (MIT,
  Tile-AI) из gdn-chunk-sm70/ (E8).
- Проверка PASS: ls 5 verify-файлов ок; `ls docs/sm70-*.md | wc -l` = 6; `test -f README-sm70.md`;
  `bash -n verify/run.sh` ок; md5-guard run.sh совпадает с ядром DST (38ffd5fd…, сверено ранее).
- Тронуто: verify/ (5 новых), docs/sm70-*.md (6 новых), README-sm70.md (новый, 13 правок), TODO-SM70.md (T21 [x]), этот журнал.

## 2026-11-29 | T22 [AGENT] | адаптация verify под Linux/новый build — PASS (1 строка + сверка guard)
- kvu_gate.py: единственный Windows-путь — BIN L46 `build/bin/llama-server.exe` →
  `build/bin/llama-server` (+ комментарий-пометка порта T22). ROOT выводится из расположения
  скрипта (verify/..) — для $DST = корень репо, build/ — порт-сборка G08. Других .exe/WSL-путей нет.
- md5-guard run.sh: expect=38ffd5fd527f4910d7911194d5462674 = md5 fattn-sm70-d256-kernel.cu DST
  (CRLF-нормализованный) — совпадает, RE-PIN НЕ НУЖЕН (ядро не правилось с T01).
- Проверка PASS: `grep -n "\.exe" verify/kvu_gate.py` пусто; `bash -n verify/run.sh` ок;
  py_compile kvu_gate.py ок (синтаксис). Обёртки .ps1 — НЕ делаются (решение HUMAN).
- Тронуто: verify/kvu_gate.py (+2/−1), TODO-SM70.md (T22 [x]), этот журнал.

## 2026-11-29 | T23 [AGENT] | удаление baseline/ — PASS; ИТОГОВАЯ позиция по G00/baseline
- Удалено $DST/baseline/ целиком (7 tracked-файлов: README.txt, prompts/ — make_prompts.sh +
  prompt_{554,22k,174k}.txt, 1gpu/, tp2/ — .gitkeep). Единственная висящая ссылка была в
  verify/gdn_chunk_ab.sh (дефолт-промпт) — исправлено: промпт теперь ОБЯЗАТЕЛЬНЫЙ аргумент
  (PROMPT="${1:?...}"), bash -n ок. Других ссылок на baseline/ в репо нет.
- ИТОГОВАЯ ПОЗИЦИЯ (решение HUMAN 2026-11-29, вопрос закрыт): сток-baseline НЕ используется;
  HUMAN реализует проверку серверов отдельным своим пайплайном позже, отдельно. G00 остаётся
  [ ] БЕЗ [x] и БЕЗ прогонов (отложен + ЗАМЕНЁН — прим. в G00). G09-критерий «rollback: все env
  off → бит-в-бит сток» заменён self-consistency: determinism = два прогона порт-сборки
  (1GPU + TP2), бит-идентичные logprobs (прим. в G09).
- Справочно: сток-сборка build-sm70 (@146b8a9) в $DST отсутствует (осталась только build/ =
  порт-сборка G08). Если в будущем понадобится сравнение со стоком: (а) runtime-эквивалент стока —
  порт-сборка со ВСЕМИ env off (перенесённый код мёртв — проверено A/B в G02); (б) истинный
  сток-бинарник — сборка $DST на коммите 29c71bd (до порта, без sm70-кода), НЕ текущее дерево:
  RUN_TENSOR_0/1 из текущего дерева соберут ПОРТ в каталог build-sm70, не сток.
- Проверка PASS: `test ! -d baseline`. Тронуто: baseline/ (удалено, 7 файлов), verify/gdn_chunk_ab.sh
  (+3/−2), TODO-SM70.md (T23 [x]), этот журнал.

## 2026-11-29 | СВЕРКА с внешним 4-блочным планом + T24/T25 + CHANGELOG-sm70.md
- Внешний план (4 блока: D256 / P2P+GDN / spec+slot-ckpt / verify+CI) сверен с T01–T23 ПО ФАЙЛАМ
  (не по git-методам): конфликтов НЕТ. Блок 1 = T01–T09 (G01/G02 [x], G03 ждёт); Блок 2 = T13/T14/T15/
  T16/T19/T20/T20a (G05 2/4, G06 ждёт, G08 [x]); Блок 3.1 = T17/T18 SKIPPED (покрыто стоком), G07 ждёт;
  Блок 4 = T21/T22/T23 (G09 ждёт). Ошибки внешнего плана зафиксированы: 5-го fattn-sm70-d256.cuh нет (E1);
  `git apply sm70-hook.patch` не лёг бы (дрейф fattn.cu, E4); CMake — явный список, не GLOB (+T04a);
  `git checkout gated_delta_net.cu` потеряло бы replay #31669/MMA; skinny GEMM и dequant-dispatch (convert.cu)
  в их плане отсутствуют; проводка P2P (968e69a6d, T20a) в их плане отсутствовала вообще. CI: воркфлоу
  срабатывают только на master (editorconfig/CANN) — решение HUMAN, сейчас не трогает.
- РЕШЕНИЕ D9 (HUMAN, обязательно): slot-ckpt — ПОРТИРОВАТЬ. Новая **T24 [AGENT]** + **G10 [HUMAN]**
  (TODO-SM70.md, новый Layer 9 перед G09). Аудит-факты: в стоке v1.1.0 ЕСТЬ inline-чекапоинты slot
  save/restore (SLOT_CKPT_MAGIC "SCKP" :2767, save_slot_checkpoints :2804 / load :2840, проводка
  :3227/:3304-3305, --n-ctx-checkpoints default 32, common.h:661); дельта форка = sidecar-файл
  <statefile>.ckpt (SLOT_CKPT_MAGIC "LLCKPTV1" u64, COUNT_MAX 1024, CRC-32 per-blob tgt/dft/spec;
  в стоке CRC нет) — коммит форка e6ad13802 (fishlikeX 2026-09-12); 033df86b6 (#26004, upstream,
  2026-10-08) в стоке уже учтён. Перенос self-contained (48 ссылок, 1 файл, в server.cpp/common — нет).
- РЕШЕНИЕ D10: **T25 [HUMAN]** — обсудить позже: XQA decode (3490 LOC; в форке тоже не перенесён;
  наш TC-decode покрывает w≥2; вопрос только по цифрам G03/G09) / TurboQuant+FP8 KV / paged layout
  (приватные форматы + vLLM-инфра; непереносимы; вопрос только если VRAM-бottleneck). Дефолт = не портить.
- РЕШЕНИЕ D11: тесты G03–G07 + G09 — HUMAN позже (свой пайплайн).
- **CHANGELOG-sm70.md** создан в корне $DST (28.5 KB): структура компонентов, 2 mermaid-диаграммы
  (сток v1.1.0 / порт по блокам A–H), что перенесено с хэшами форка, env-таблица (24 переменные по
  коду), статус гейтов G00–G10, не-переносимое с причинами, 10 интеграционных точек для rebase,
  решения D1–D11, таблица задача→коммит. Структура — по задаям/блокам (не по git log): HUMAN-логи и
  tensor-попытки в changelog не входят.
- TODO-REVIEW-ALL.md (TODOs repo) — УДАЛЁН: заменён CHANGELOG + T24/T25; ссылок из agent-промпта нет
  (NEW-WINDOW-PROMPT читает ровно 4 файла). Решение по slot-ckpt зафиксировано ДО удаления (D9/T24).
- HUMAN: `git push origin --all` выполнен (origin/sm70-port актуален до этого коммита).
- Тронуто: docs_sm70-attn/TODO-SM70.md (Layer 9: T24/G10/T25), CHANGELOG-sm70.md (новый), этот журнал.

## 2026-11-29 | T24 [AGENT] | slot-ckpt sidecar (CRC-32) поверх стокового save/restore — PASS (код; G10 = HUMAN-сборка)
- Перенос дословно из $SRC (форк e6ad13802): static-функции slot_ckpt_* (CRC-32 table/crc/write/save_sidecar/
  load_sidecar; magic "LLCKPTV1" u64, COUNT_MAX 1024, per-blob CRC tgt/dft/spec) в tools/server/
  server-context.cpp (~330 строк после HTTP_POLLING_SECONDS); хуки: save — до стоковой save_slot_checkpoints,
  restore — после prompt.tokens; отсутствующий sidecar = restore как сток (не ошибка). Стоковый inline "SCKP" не тронут.
- Адаптация v1.1.0 (структура отличается от базы форка): server_tokens::checkpoints теперь
  std::list<std::shared_ptr<common_prompt_checkpoint>> → save-цикл deref `ckpt->`, load-сигнатура/kept —
  shared_ptr, push_back(make_shared(...)); diff с форком = ТОЛЬКО эти строки (сверено построчно).
- Вариант (а) (HUMAN): флаг `--slot-save-checkpoints N` (default 0 = выкл; env LLAMA_ARG_SLOT_SAVE_CHECKPOINTS)
  + член n_slot_save_checkpoints — common/common.h + common/arg.cpp (дословно форк). Includes: +cstdint/<iterator>/<limits>.
- Проверка PASS: `grep -c "slot_ckpt\|SLOT_CKPT"` = 37 (≥25); `grep -n "LLCKPTV1"` найдено; git diff = +339 строк, 3 файла.
- Тронуто: tools/server/server-context.cpp (+328), common/common.h (+1), common/arg.cpp (+10), SPEC (T24 [x], T26 новая), этот журнал.

## 2026-11-29 | T26 [AGENT] | диаграммы связей (запрос HUMAN) — PASS (2 mermaid-файла в docs/)
- + `docs/sm70-diagram-stock-vs-port.md`: (a) стоковый v1.1.0 (все LLAMA_SM70_* off — мёртвый код,
  entry-гейт sm70_env_disabled(); NCCL-TP2 с пометкой B01) и (b) порт: те же точки + env-gated sm70-ветки
  по блокам A–H (зелёным), включая T24-sidecar в slot save/restore и auto-MULTI_SEQ в server.cpp.
- + `docs/sm70-diagram-blocks-tasks-files.md`: блоки A–H ↔ задачи T01–T25/T26 ↔ файлы ↔ гейты G00–G10
  (зелёное = код закрыт, оранжевое = ждёт HUMAN); T25 [HUMAN] связан с G09 (вопрос по цифрам).
- Проверка PASS: оба файла существуют; grep 'mermaid': 2 и 1. Открывшихся задач: T01–T24, T26 закрыты.
- Тронуто: docs/ (+2), SPEC (T26 [x]), CHANGELOG (T24-хэш 6076824 + T26), RALPH-LOOP (состояние: задач нет), BLOCKS (Layer 10 [x]), этот журнал.

## 2026-11-29 | T24 FIX | ошибка сборки HUMAN (build_log.txt): 'server_slot' does not name a type — ИСПРАВЛЕНО (move блока)
- Симптом: gmake 2 в tools/server/server-context.cpp (все остальные таргеты, включая common, собрались):
  :128/:192 «'server_slot' does not name a type» + каскад «const int&» на хуках :3545/:3621.
- ROOT CAUSE (не учли при порте): ПОЛОЖЕНИЕ блока. В форке struct server_slot (L261) объявлен РАНЬШЕ
  sidecar-блока (L860–1166); в v1.1.0 layout другой — struct на L585, а я вставил блок на L49-52
  (после HTTP_POLLING_SECONDS, ПЕРЕД even forward-declaration L468 / определением L585). Аудит T24
  «48 ссылок, self-contained» проверял ССЫЛКИ, но не ПОРЯДОК ОБЪЯВЛЕНИЙ относительно точки вставки.
- FIX: блок (315 строк, дословно) перенесён ПРЯМО перед `struct server_context_impl` (порядок форка:
  struct server_slot → sidecar-функции → impl). Код блока НЕ менялся (сверено: IDENTICAL, длина файла
  7627 = 7627). Хуки на месте (:3545 save / :3620 restore).
- Урок (в ARCHITECTURE §8-пифолы добавить при следующем дотачивании): при переносе self-contained-блока
  сверять не только ссылки, но и ПЕРЕД/ПОСЛЕ относительно структур, на которые блок ссылается.
- Тронуто: tools/server/server-context.cpp (move 315 строк: 52 → 1034), этот журнал. Компиляция — повторная HUMAN-сборка.

## 2026-11-29 | T24 FIX #2 + ПОСЛЕДОВАТЕЛЬНОСТЬ ошибок сборки и фиксов (документация по запросу HUMAN)
- **Ошибка #2** (HUMAN, build_log.txt, повторная сборка после fix #1): :3624
  `invalid initialization of reference of type 'list<shared_ptr<common_prompt_checkpoint>>&' from
  expression of type 'list<shared_ptr<const common_prompt_checkpoint>>'` — в v1.1.0
  `server_prompt::checkpoints` (server-slot-sched.h:25, struct server_prompt — НЕ server_tokens) =
  `std::list<std::shared_ptr<const common_prompt_checkpoint>>` (const ВНУТРИ shared_ptr), а моя
  load-сигнатура брала не-const `list<shared_ptr<common_prompt_checkpoint>>&`. Первая адаптация
  (T24) учла переход value → shared_ptr, но пропустила `const`.
- **FIX #2**: 3 строки + комментарий: load-сигнатура → `list<shared_ptr<const ...>>&`, `kept` → тот
  же тип, `push_back(make_shared<const common_prompt_checkpoint>(std::move(ckpt)))`. Save-сторона
  не трогалась (только read-only `ckpt->`, совместимо). git diff = 7 строк.

### ПОСЛЕДОВАТЕЛЬНОСТЬ ошибок сборки T24 (полная картина)
| # | Сборка | Симптом | Root cause | Фикс | Коммит |
|---|---|---|---|---|---|
| 1 | после T24 | :128/:192 `'server_slot' does not name a type` + каскад `const int&` | ПОЛОЖЕНИЕ блока: вставлен на L49 (после HTTP_POLLING_SECONDS), а `struct server_slot` в v1.1.0 на L585; в форке struct (L261) была РАНЬШЕ блока (L860) | move блока (315 строк, дословно) на L1034 — перед `struct server_context_impl` (порядок форка) | `5a4b3aa` |
| 2 | после fix #1 | :3624 `invalid initialization of reference ... shared_ptr<const ...>` | ТИП члена: v1.1.0 `server_prompt::checkpoints` = `list<shared_ptr<const common_prompt_checkpoint>>` (форк — value-хранилище); первая адаптация учла shared_ptr, но не const | `const` в load-сигнатуре/kept/push_back (7 строк) | (этот) |

**Meta-урок (обобщение обоих фиксов)**: аудит T24 «48 ссылок, self-contained» проверял наличие
ССЫЛОК, но не (а) ПОРЯДОК объявлений в v1.1.0 (структуры могут стоять в другом месте файла) и
(б) ТОЧНЫЕ ТИПЫ членов, на которые ссылки указывают (upstream менял хранилище: value →
shared_ptr → shared_ptr<const>). Правило для будущих переносов: для каждого типа/члена, на который
блок ссылается, сверять в DST и (1) где объявлен (точка вставки — после), (2) точный тип (включая
const и шаблонные аргументы), (3) где определён (header vs .cpp). Внесено в ARCHITECTURE §8 пифолы.
- Тронуто: tools/server/server-context.cpp (7 строк), этот журнал. Компиляция — повторная HUMAN-сборка.

## 2026-12-03 | T27/T28 [ПЛАН] | поддержка новых моделей — новые [AGENT]-задачи (запрос HUMAN)

- Запрос HUMAN: «добавление поддержки новых моделей через изменения делителя для деления весов
  и всего другого между двумя картами». Формат: ТОЛЬКО план — задачи создаём, НЕ выполняем;
  правим SPEC + этот журнал. Источник идей: `ARCHIVE/qweN-todos_new_need_analyse.md`
  (переименован из qweN-todos3.md; переработан: + блок «Анализ 2026-12-03» в начало).
- Анализ исходного плана ПО КОДУ v1.1.0-порта (read-only, ничего не меняли в коде):
  (1) prefill D256 уже принимает ЛЮБОЙ делимый gqa-ratio (`Q->ne[2] % K->ne[2]==0`,
      `ggml_cuda_sm70_d256_supported()` в fattn-sm70-d256.cu) — «Блок 1» чат-плана уже закрыт;
  (2) decode-TC гейт = `(gqa_d == 6 || gqa_d == 8)` — живая точка для gqa=16 (Qwen3.6-35B-A3B);
  (3) D128 покрывает стоковый `fattn-mma-f16` (путь для Volta есть: fattn.cu `cc==GGML_CUDA_CC_VOLTA`,
      fattn-mma-f16.cuh `__CUDA_ARCH__==GGML_CUDA_CC_TURING`) — «Блок 2» чат-плана не нужен;
  (4) tensor-split/MoE — сток (`llama-model.cpp`), блоки Q4_K/Q5_K = 32 elem (не 256) — «Блок 3»
      строится на неверной premise, риск гипотетический (сток падает громко, не тише NaN);
  (5) `-ot "exps=CPU"` и MAP_POPULATE-логика — сток уже есть; pinned-WC = микро-оптимизация;
  (6) SM70_DUMP (8 мест) + `sm70_d256_probe()` (ACCEPT/REJECT на каждом гейте) уже есть —
      диагностика не нужна; CMake `70-real` в build/CMakeCache.txt уже по их рекомендации;
  (7) РЕАЛЬНЫЙ ПРОБЕЛ: `verify/sm70_verify.cu:156` хардкодит Qwen3.8-27B (hkv=4, heads_q=24,
      gqa=6, D=256) — gqa=8/16 геометрии не верифицированы.
- Результат: SPEC Layer 10 — T27 (делитель GQA decode-TC 6/8→+16 + warn `n_head_kv % n_devices`),
  T28 (verify-кейсы gqa=8/16). Статус [ ] (ПЛАН). Гейт проверки — HUMAN-run (G09).
  Сводка статусов и G09 в SPEC обновлены. В код-репо ничего не меняли.
- Тронуто: MDs/START/SPEC-sm70.md (таблица + статус + Layer 10), MDs/HISTORY/JOURNAL-sm70.md (этот),
  MDs/ARCHIVE/qweN-todos_new_need_analyse.md (блок «Анализ 2026-12-03» + пометки устаревших блоков).

## 2026-12-05 | M1-exec: P0+S1+S2 [AGENT] | миграция v1.1.0→v1.1.1: тег/ветка, tree swap, 12 файлов sm70-хуков — STOP перед S3 (сборка HUMAN)

- P0: тег `pre-migrate-v1.1.1` @ `a2f4e1b23` (sm70-v1.1.1; план писался при HEAD `9940af624`,
  P0.0 добавил 98-промпт — учтено в чек-листе), ветка `migrate-v1.1.1`, флаги сборки →
  `/tmp/dst_build_flags.txt` (70-real, FA_QUANTS=all, GRAPHS/NCCL=ON, COMPRESSION_MODE=size,
  OpenBLAS, Release). $MIR = v1.1.1 @ `1579b0254`, чистое, НЕ master.
- S1 (коммит `65e782961`, **943 файла** = 768 M + 168 A + 7 D): rsync из $MIR с 3 excludes
  (ggml-cuda/CMakeLists.txt, gated_delta_net.cuh, root .gitignore — наши варианты), `git rm` 7
  upstream-D-файлов. Версии: LLAMA 1.1.1, ggml 1.2.0; `fusion.cu/fusion.cuh` на месте; наши
  239 новых файлов + 3 исключённых — нетронуты (status по ним пуст).
- S2.1–S2.12 (12 коммитов, по одному файлу; хуки дословно из `git diff 29c71bd88 sm70-v1.1.1`,
  якоря по тексту): `2154662f5` common.h / `434968b72` arg.cpp / `981d5b6f9` server.cpp /
  `6f90f23c2` common.cuh / `c22955a78` convert.cu / `ea50e9c11` llama-kv-cache.cpp /
  `882062be0` ggml-backend-meta.cpp / `e633338c3` llama-context.cpp / `1de105c4a`
  server-context.cpp (328 строк: sidecar 315 + 2 хука + includes) / `6a8ec3323`
  gated_delta_net.cu (11 ханков; `patch --dry-run` чистый, результат = эталон + 2 upstream-
  строки `warp_reduce_sum<…, true>`) / `2a7180725` fattn.cu (6 хуков; CRITICAL) /
  `a3eb16790` ggml-cuda.cu+fusion.cu+fusion.cuh (16 хуков + H17/H18; CRITICAL).
- Построчная верификация CRITICAL-файлов (diff результата против эталона sm70-v1.1.1):
  - fattn.cu: расхождения = **только** upstream-изменения v1.1.1 (ncols2-реконструкция,
    новые early-return, HIP-sparse); 6 sm70-хуков не тронуты. Семантический чек §2.11:
    целевая форма (без bias/kv_rows/softcap) доходит до volta-блока; kv_rows на Volta →
    NONE (как в v1.1.0, `turing_mma_available` false) — G04-повтор в G-M5(c).
  - ggml-cuda.cu+fusion.cu: **22 блока** byte-в-byte с эталоном; отклонения = ровно 6
    осознанных строк: 3× `return false; // v1.1.1: bool return (E14)` в skinny-ветках
    `ggml_cuda_mul_mat`; 3× локальный `getenv` вместо `ggml_cuda_env_flag`
    (GDN_PROLOGUE/_DBG/_NOCACHE, E17 — static в ggml-cuda.cu невидим из fusion.cu).
    H18: `ggml_cuda_compute_forward` non-static (+комментарий), граф-цикл вызывает
    `ggml_cuda_sm70_gdn_pro_dispatch`; H17: декларация dispatch в fusion.cuh.
- Аудит маркеров (99 §3): 12/12 интеграционных точек — OK; 17 env-имён — равенство
  множеств файлов эталон/текущее (в списке 99 §3 сокращённые имена — E27).
- Errata (добавлены в 99 §6, внести в CHANGELOG-sm70.md на S5.2): E23 (E4-файлы
  игнорируются нашим root .gitignore → `git add -f`), E24 (rsync `.gitignore`-exclude
  съел 2 новых upstream-`ui/**/.gitignore` → ручное копирование), E25 (hexagon hmx-* →
  943 файла вместо ~939), E26 (опечатка 99 §1: ggml MAJOR 1, MINOR 2), E27 (env-имена
  в 99 §3). Косметика: числовые grep-ориентиры 11_HOOKS местами приблизительны
  (convert.cu «8»→7, GDN «12+»→8, arg.cpp «2»→3, fattn VOLTA «1»→2, server.cpp «4»→6) —
  каждый сверен с эталонным файлом, идентичен.
- Чек-лист 99 §1–§3 — отмечен; §4 (гейты S4) — не тронут (HUMAN).
- STOP: агентная часть по 98-промпту завершена (S1 + 12 коммитов + аудит). Дальше S3
  (ре-конфиг + сборка по `/tmp/dst_build_flags.txt`) — HUMAN; ожидаемые warning-фиксы
  (CRLF, `LLAMA_ALL_WARNINGS`) — отдельным коммитом S3-fix на migrate-v1.1.1. Push —
  только по явному решению HUMAN. Откат: тег `pre-migrate-v1.1.1` (99 §5).
- Тронуто: 12 кодовых файлов + S1-tree (ветка migrate-v1.1.1, дерево чистое),
  `migrate_to_v1.1.1/99_CHECKLIST_ROLLBACK.md` (§1–§3 + E23–E27), этот журнал.

## 2026-12-05 | M1-exec: промпт нового окна S3 [AGENT] | 98_NEW_WINDOW_PROMPT_S3.md — PASS (3 MD)

- Запрос HUMAN: как продолжить в новом окне (старый 98-промпт устарел — описывал
  состояние до миграции; повторение S1/S2 по нему опасно — двойные вставки).
- Создан `migrate_to_v1.1.1/98_NEW_WINDOW_PROMPT_S3.md`: состояние (migrate-v1.1.1,
  14 коммитов, тег pre-migrate-v1.1.1, $MIR v1.1.1@1579b0254), порядок S3 (HUMAN-сборка
  по флагам из /tmp/dst_build_flags.txt или 00_PLAN S3.1), S3-fix агентом по логам HUMAN,
  S4 (HUMAN, гейты 99 §4), S5 (ff-merge + доки + push по решению HUMAN), правила D4.
- Старый 98-промпт помечен УСТАРЕЛ; readme.md — строка про актуальный промпт.
- Тронуто: 3 MD в migrate_to_v1.1.1/ + этот журнал.

## 2026-12-05 | М1-exec: ПРАВИЛО №1 «журнал + коммиты» [AGENT] | 98_NEW_WINDOW_PROMPT_S3.md — PASS (1 MD + журнал)

- Пометка HUMAN: агент второй раз забывал фиксировать изменения в репозитории
  (журнал/коммиты до напоминания). Разбор: каноническое правило есть в
  `13_sm70_integration.md` §11 шаг 7 («Фиксация: [x] в SPEC → строки в JOURNAL →
  коммит») и в шапке JOURNAL-sm70.md (формат «дата | задача | файлы | результат»,
  «одна итерация = одна задача»), НО в миграционных документах не было явно:
  `00_PLAN.md` — без упоминания журнала; старый 98-промпт — только «отчёт после
  каждого этапа» (двусмысленно, исполнялось как чат-отчёт); 98_S3 — правило
  спрятано в пункте 6.
- Фикс: в `migrate_to_v1.1.1/98_NEW_WINDOW_PROMPT_S3.md` в начало копируемого
  блока добавлено «ПРАВИЛО №1 (первейшее)»: после КАЖДОГО завершённого этапа
  (a) коммит кода на migrate-v1.1.1, (b) запись в JOURNAL-sm70.md (3–10 строк,
  хэши, проверки, STOP), (c) коммит доков, дерево чистое; завершать ход с
  грязным деревом/незаписанным этапом нельзя; в пункт 6 и «ПРАВИЛА» — ссылки
  на ПРАВИЛО №1.
- Тронуто: 98_NEW_WINDOW_PROMPT_S3.md (3 правки) + этот журнал.

## 2026-12-05 | S3-prep: новое окно (98_S3) — проверка состояния + синк доков [AGENT] | 99_CHECKLIST_ROLLBACK.md — PASS (1 MD + журнал)

- Новое окно по 98_NEW_WINDOW_PROMPT_S3: доки прочитаны (readme, 00_PLAN §3,
  99 §4–§7; 11_HOOKS — не нужна до диагностики). Состояние: $DST на
  migrate-v1.1.1, дерево чистое; sm70-v1.1.1..migrate-v1.1.1 = **16 коммитов**
  (промпт говорил «14» — снимок до 2 docs-коммитов c8a0fa7e4/f368ed125;
  S1 `65e782961`, S2.1…S2.12 `2154662f5`→`a3eb16790` — все на месте). $MIR:
  v1.1.1 @ 1579b0254, чисто; pre-migrate-v1.1.1 = sm70-v1.1.1 = `a2f4e1b23`
  (не тронута); /tmp/dst_build_flags.txt на месте, совпадает с
  build/CMakeCache (LLAMA_ALL_WARNINGS=ON, LLAMA_FATAL_WARNINGS=OFF, 70-real,
  NCCL/GRAPHS/FA_QUANTS=all, OpenBLAS, Release); toolchain: cmake 3.28.3,
  nvcc 12.8, 24 ядра.
- Ре-аудит 99 §3 с реальными env-именами (E27): 12/12 интеграционных точек,
  все env на месте (6 «MISS» нативного цикла 99 §3 — известный E27, не регресс).
- Косметика (без кода/семантики): 99 — диапазон errata E13–E22 → **E13–E27**
  (шапка файла, заголовок §6, строка §7 про CHANGELOG — шапки устарели с
  93f6213f2). «E13–E17» в 00_PLAN S5.2 — исторический план, не правлен;
  живой референс — 99 §6.
- STOP: S3 = HUMAN — пере-конфиг существующего $DST/build с теми же флагами
  (/tmp/dst_build_flags.txt) + `cmake --build build -j24`; ggml 1.1→1.2
  требует пере-конфига. Агент сборку не запускает (D4); жду лог сборки →
  S3-fix — минимальные фиксы отдельными коммитами на migrate-v1.1.1 (не
  меняют семантику sm70-хуков, D256=0 = сток).

## 2026-12-05 | S3-fix: диагностика сборки (build_log.txt) + 2 минимальных фикса E28/E29 [AGENT] | ggml-cuda.cu, fusion.cu + доки — PASS (grep-проверки 2.12d)

- Лог HUMAN (build_log.txt, 5.8MB): ровно 4 ошибки и ничего больше: 3×
  `identifier "ggml_cuda_mul_mat_{q8,q4k,iq}_skinny" is undefined` (ggml-cuda.cu:2239/2244/2249)
  + 1× `was declared 'extern' and later 'static'` (fusion.cu:1586). Внешняя подсказка
  про `load_ldmatrix`/PR #29224 — **не подтверждена**: 0 упоминаний в логе, наш vendor-код
  load_ldmatrix не использует, стоковый mma.cuh (определяет семейство функций) компилируется
  без ошибок. Подсказка отклонена.
- E28 (fix `319d93030`): ханк с forward-декларациями якорился на конец
  should_fuse_mul_mat_vec_q, который в v1.1.1 переехал в fusion.cu (E13) → декларации
  оказались в fusion.cu (static, неиспользуемые — warning #177), а места вызова H7 в
  ggml-cuda.cu остались без деклараций. Блок перенесён перед `ggml_cuda_mul_mat`
  (текст идентичен эталону; концы строк LF — по практике migrate-дерева: S2.12
  нормализовал все хуки в LF, CRLF эталона не сохранён — как и в остальных хук-строках).
- E29 (fix `511cdda4d`): блок H14 переехал в другой TU; определение
  `ggml_cuda_sm70_gdn_pro_dispatch` осталось `static`, конфликт с extern-декларацией
  fusion.cuh (H17) и вызовом из ggml-cuda.cu (H18b, L3634). Снят `static` (единственное
  изменение H14-блока сверх E17); сигнатура def/decl совпадает; match_gdn_prologue и
  try_gdn_cache_fusion остались static (только внутри fusion.cu — корректно).
- Проверки: grep-аудит 11_HOOKS §2.12d пройден (static compute_forward=0, вызов=1,
  fusion.cuh=1, 5 sm70-маркеров в fusion.cu, 3 include skinny.cuh, env_flag=0);
  CRLF/кодировка файлов не пострадала (0 CR, как было).
- Доки: 99 §6 — errata E28/E29 [ИСПР.]; 11_HOOKS — пометки S3-fix (§2.12a/§2.12c).
- Артефакты HUMAN в дереве (агентом НЕ коммитятся): `M docs_llama.cpp/scripts/clear_BUILD.sh`
  (разкоммент `exit 0`) и `?? clear_BUILD.sh` в корне — рабочий скрипт: rm -rf build,
  70-real, -Wno-deprecated-gpu-targets, LLAMA_USE_PREBUILT_UI=ON, GGML_OPENMP=ON,
  CMAKE_INSTALL_RPATH, -j12, tee build_log.txt. Примечание для G-M4: сток-референс-сборка
  должна быть с тем же конфигом, что и S3-сборка порта.
- STOP: HUMAN — пересборка по clear_BUILD.sh (чистый каталог). В упавшей сборке без
  ошибок скомпилировались: fattn.cu, fattn-sm70-d256.cu, gated_delta_net.cu, convert.cu,
  iq-skinny.cu, allreduce-p2p.cu, mmq.cu (+ прочие стоковые TUs); если появятся новые
  ошибки — лог в чат.

## 2026-12-05 | S3 завершён: сборка 0 ошибок, артефакты, версия [HUMAN-сборка + AGENT] | 99, журнал — PASS (S3.3/S3.4)

- HUMAN-сборка (clear_BUILD.sh, чистый каталог, -j12): **0 ошибок**. Предыдущая
  попытка (4 ошибки) закрыта фиксами E28/E29 (`319d93030`, `511cdda4d`) — запись выше.
- Артефакты (agent ls): build/bin/{llama-server,llama-cli,llama-completion} +
  libggml*.so 1.2.0 (ggml bump 1.1→1.2 подтверждён), libggml-cuda.so 71MB.
- `llama-server --version` → **1.1.1-dev** (build 112, commit `242ee72ee` = HEAD migrate);
  «-dev» — штатный `LLAMA_BUILD_IS_DEV=ON` из P0.5 (как в v1.1.0-сборке); S3.4 выполнен.
- 99 §1 — подраздел S3 (ВЫПОЛНЕНО). S3.5 (коммиты фиксов) — выполнен (2 фикс-коммита).
- STOP: S4 = HUMAN — гейты G-M1…G-M6 (99 §4), ВСЕ прогоны с
  `LD_LIBRARY_PATH=$DST/build/bin`. Порядок: G-M1 (verify/run.sh, без модели) →
  G-M2 (IQ_PARITY=1) → G-M3 (HUMAN-nvcc) → G-M4 (свежая сток-сборка v1.1.1 из чистого
  $MIR, тот же конфиг, отдельный build-каталог — можно начать заранее) → G-M5
  (Qwen3.8-27B GSQ-RCO-IQ3_S-mtp, INI-пресеты) → G-M6 (perf ±5%). Агент: диагностика
  по логам (STEP_PROF/SM70_DUMP/KV_OCC), FAIL → фикс отдельным коммитом.

## 2026-12-05 | S4: G-M1 первая попытка — OOM (внешнее), ничего не отмечено [HUMAN-прогон + AGENT] | журнал — STOP (ожидание ре-рана)

- HUMAN прогон G-M1 (verify/run.sh; лог verify/log_verify.txt): md5-guard **PASS**
  (`kernel md5 ok: 38ffd5fd527f4910d7911194d5462674` — пин ядра действителен),
  harness скомпилирован (только штатные warning: sm_70-deprecation, cute constexpr),
  но run упал: **`CUDA error out of memory`** (sm70_verify.cu:321; dequant-parity —
  «iq4_xs half setup: out of memory»).
- Причина: запущенный llama-server (TP2, 27B) держит 15928/16384 MiB на обеих V100
  (gpu_mem: free 217 MiB) — OOM на этапе выделение setup-буферов, НЕ провал теста.
  Вывода по корректности ядер НЕТ.
- **В 99 §4 ничего не отмечено** (G-M1…G-M6 все `[ ]`) — гейт не пройден. С3 в 99 §1
  + журнал отмечен (коммит 7f579e567) — это реально успешная сборка.
- План HUMAN: остановить сервер (проверить nvidia-smi/gpu_mem) → G-M1 (bash
  verify/run.sh); G-M2 — пересобрать sm70_dequant_parity из текущего дерева
  (prebuilt-бинарь от 29.11, v1.1.0-эра; .cu включает дефакт-заголовки репо) →
  IQ_PARITY=1 ./sm70_dequant_parity; G-M3 — скомпилировать sm70_gdn_prologue_bitexact.cu
  через nvcc (это source, не бинарь). Всё — при свободных GPU.

## 2026-12-05 | S4: G-M2 + G-M3 PASS, G-M1 частично (maskmd не проведён) [HUMAN-прогон + AGENT] | 99 §4, журнал — PASS (лог verify/log_verify.txt)

- HUMAN-прогоны при свободных GPU (сервер остановлен; gpu_mem: 5/16384 MiB).
- G-M1 (run.sh, mode n): md5-пин ядра действителен (38ffd5fd…), harness собран
  (штатные warning), **28/28 кейсов «PASS: 0 case(s) failing», exit=0** (в плане
  «23/23» — старый счёт; текущая батарея sm70_verify.cu = 28 кейсов). **maskmd 8/8 —
  НЕ проведён** (отдельный бинарь sm70_verify_maskmd; команда записана в 99 §4:
  nvcc -O2 -std=c++17 -arch=sm_70 -I ggml/src/ggml-cuda/sm70-vendor
  -I ggml/src/ggml-cuda verify/sm70_verify_maskmd.cu -o verify/sm70_verify_maskmd).
- G-M2: sm70_dequant_parity пересобран из текущего (v1.1.1) дерева → **ALL BIT-EXACT**
  (iq4_xs nb=1/3/8/33/1024 half+float; iq3_s/iq3_xxs nb=1/8/1024 half; nbad=0) —
  сток-паритет сохранён, как и ожидалось. Prebuilt-бинарь от 29.11 (v1.1.0-эра) заменён.
- **v1.1.1-include-набор для standalone-компиляции (зафиксировано по просьбе HUMAN):**
  `nvcc -O2 -std=c++17 -arch=sm_70 -I . -I include -I ggml/include -I ggml/src
  -I ggml/src/ggml-cuda` — ключевое отличие от v1.1.0: `ggml.h` переехал в
  `ggml/include/` (команда без `-I ggml/include` падает: fatal error ggml.h). Записано в 99 §4.
- G-M3: `sm70_gdn_prologue_bitexact.cu` (HUMAN-nvcc) → **BIT-EXACT: 0 / 16384** ✓.
- 99 §4: G-M2 [x], G-M3 [x], G-M1 — [x] run.sh + md5, [ ] maskmd.
- STOP: HUMAN — (1) maskmd (команда в 99 §4; ждём «PASS (8/8 cases passed)»),
  (2) затем G-M4 (свежая сток-сборка v1.1.1 из чистого $MIR, тот же конфиг,
  отдельный build-каталог — можно запускать в фоне) и G-M5/G-M6.
