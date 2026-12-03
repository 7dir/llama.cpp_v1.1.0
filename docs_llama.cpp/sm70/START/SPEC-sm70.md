# SPEC-sm70.md — список задач (SPEC): порт sm70-attn → llama.cpp v1.1.0

> **Файл истины: «что делать».** Единственный источник задач и гейтов.
> Формат для агента (НЕ ломать): первая строка `- [ ] **Txx [AGENT]**` = текущая задача (grep-якорь).
> `[x]` выполнено · `[~]` пропущено по аудиту · `[ ]` не начато. Гейт [HUMAN] — человек (сборка/тесты),
> агент его чекбоксы не трогает. Гейт красный → НЕ отмечать; вписать перед ним задачу-фикс с буквой
> (напр. T07a [AGENT]) — цикл подхватит её сам. Всё env-gated; сток не менять.
>
> Файлы истины: [ARCHITECTURE-sm70.md](ARCHITECTURE-sm70.md) (как работает) ·
> [BLOCKS-sm70.md](BLOCKS-sm70.md) (реестр блоков) · [CHANGELOG-sm70.md](../HISTORY/CHANGELOG-sm70.md) (коммиты/решения) ·
> [RALPH-LOOP.md](RALPH-LOOP.md) (цикл агента) · [JOURNAL-sm70.md](../HISTORY/JOURNAL-sm70.md) (архив процесса) ·
> оригинальный план: [PORTING-SM70.md](../REFERENCE-FORK/PORTING-SM70.md).

## Сводка статусов (2026-11-29) — код завершён, ждёт ручные гейты

> Обновление 2026-12-03: + **T27/T28** (Layer 10) — поддержка новых моделей (изменение делителей GQA + verify);
> статус [ ] = план, НЕ выполнены (запрос HUMAN; анализ — ARCHIVE/qweN-todos_new_need_analyse.md).

| Задача | Статус | Коммит | Блок | Гейт | Задача | Статус | Коммит | Блок | Гейт |
|---|---|---|---|---|---|---|---|---|---|
| T01 | [x] | `9ce80ac` | A | G01 ✅ | T13 | [x] | `b1c5101` | B | G05 ⏳ 2/4 |
| T02 | [x] | `9342983` | B | G01 ✅ | T14 | [x] | `a1521da` | B | G05 ⏳ 2/4 |
| T03 | [x] | `0eb26f0` | B,C,D | G01 ✅ | T15 | [x] | `c0695ff` | C | G06 ⏳ |
| T04 | [x] | `9b5fab0` | A,B,C | G01 ✅ | T16 | [x] | `6ac0c58` | C | G06 ⏳ |
| T04a | [x] | `1560234` | B | G01 ✅ | T17 | [x] | `329db7d` | F | G07 ⏳ |
| T05 | [x] | `efc6f6b` | A | G02 ✅ | T18 | [~] SKIPPED | — | F | G07 ⏳ |
| T06 | [x] | `25b07f4` | A | G02 ✅ | T19 | [x] | `43b6387` | D | G08 ✅ |
| T07 | [x] | `0dfba67` | A | G02 ✅ | T20 | [x] | `59bbe5f` | D | G08 ✅ |
| T08 | [x] | `3eac6bc` | A | G02 ✅ | T20a | [x] | `6ee27a2` | D | G08 ✅ |
| T09 | [x] | `37fe434` | A | G03 ⏳ | T21 | [x] | `62d6ec4` | G | G09 ⏳ |
| T10 | [x] | `b887c0d` | E | G04 ⏳ | T22 | [x] | `3d7abc9` | G | G09 ⏳ |
| T11 | [x] | `a54ea9b` | E | G04 ⏳ | T23 | [x] | `ea1c91c` | — | G00 закрыт |
| T12 | [x] | `16c915e` | E | G04 ⏳ | **T24** | [x] | `6076824` | H | **G10** ⏳ |
| | | | | | G00–G02 | ✅/закрыт | | | **G10 [HUMAN]** ⏳ |
| | | | | | T25 | [HUMAN] ⏳ | | | **G09 [HUMAN]** ⏳ финал |
| | | | | | T26 | [x] | (этот) | G | — (docs) |
| | | | | | T27 | [ ] | — | A,D | G09 ⏳ HUMAN-run |
| | | | | | T28 | [ ] | — | A | G09 ⏳ HUMAN-run |

**Открытые [AGENT]-задачи: T27, T28 (Layer 10, 2026-12-03 — поддержка новых моделей; ПЛАН, не выполнены).**
Остальные: T01–T24, T26 закрыты; T18 SKIPPED по аудиту.
Гейты G03–G07, G09 — отложены HUMAN (D11: тесты позже, свой пайплайн); агент на них НЕ останавливается (RALPH-LOOP.md).

> Сверка планов 2026-11-29 (P1): errata E1–E12 и решения D1–D11 — в [CHANGELOG-sm70.md](../HISTORY/CHANGELOG-sm70.md) §2/§5;
> расхождения E1–E6, E8–E9, E11, E12 внесены в этот файл и REFERENCE-FORK/PORTING-SM70.md.

## Подготовка
## Подготовка
- [ ] **G00 [HUMAN]** — стенд, ветка, baseline стока (errata E5: сборка стока уже есть)
      `git checkout -b sm70-port`; форк уже рядом: `export SRC=/home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn_mirror.git` (обновлённое зеркало автора; 7dir__sm70-attn.git и _BAD — устарели)
      сток-сборка `build-sm70` (@146b8a9, без sm70-кода) УЖЕ СОБРАНА — пересборка не нужна, пока дерево не менялось;
      при пересборке: `RUN_TENSOR_0_config_build_sm70-attn.sh` (⚠️ `rm -rf build-sm70`!) + `RUN_TENSOR_1_build_sm70-attn.sh`
      baseline: greedy-токены + logprobs на 554/22k/174k, модель `Qwen3.8-27B-UD-Q4_K_XL` + MTP draft (D1),
      1 GPU (preset `llama-models_layer_x2.ini`) и TP2 `-sm tensor -fit off` (preset `llama-models_tensor_x2.ini`) → в `baseline/`
      `nvidia-smi topo -m` → NV6 уже подтверждён 2026-11-29 (TCC не нужен, это Linux)
      ожидать: baseline-файлы сохранены; build-sm70 НЕ удалять до конца порта
      примечание (2026-11-29, HUMAN): ЗАМЕНЁН — baseline/ удаляется в T23; HUMAN реализует проверку
      отдельным пайплайном позже; [x] НЕ ставится, прогоны НЕ делать

## Layer 0 — файлы и сборка
- [x] **T01 [AGENT]** — скопировать attention-ядра (4 файла; `fattn-sm70-d256.cuh` в форке нет — errata E1)
      `cp $SRC/ggml/src/ggml-cuda/fattn-sm70-d256.cu $SRC/ggml/src/ggml-cuda/fattn-sm70-d256-{decode,kernel,maskmd}.cuh ggml/src/ggml-cuda/`
      проверка: `ls ggml/src/ggml-cuda/fattn-sm70-d256* | wc -l` → 4
- [x] **T02 [AGENT]** — скопировать dequant + skinny-стек
      `cp $SRC/ggml/src/ggml-cuda/dequant-sm70.cuh $SRC/ggml/src/ggml-cuda/{iq,q4k,q8}-skinny.{cu,cuh} $SRC/ggml/src/ggml-cuda/q-skinny-common.cuh $SRC/ggml/src/ggml-cuda/LICENSE.v100-skinny ggml/src/ggml-cuda/`
      проверка: `ls ggml/src/ggml-cuda/*skinny* ggml/src/ggml-cuda/dequant-sm70.cuh | wc -l` → 9
- [x] **T03 [AGENT]** — скопировать allreduce + GDN + vendor
      `cp $SRC/ggml/src/ggml-cuda/allreduce-p2p.{cu,cuh} ggml/src/ggml-cuda/`
      `cp -r $SRC/ggml/src/ggml-cuda/gdn-chunk-sm70 $SRC/ggml/src/ggml-cuda/gdn-chunk-sm70.{cu,cuh} $SRC/ggml/src/ggml-cuda/sm70-vendor ggml/src/ggml-cuda/`
      проверка: `test -d ggml/src/ggml-cuda/sm70-vendor && test -d ggml/src/ggml-cuda/gdn-chunk-sm70 && test -f ggml/src/ggml-cuda/allreduce-p2p.cu`
- [x] **T04 [AGENT]** — CMakeLists: регистрация + OBJECT-таргет
      файл: ggml/src/ggml-cuda/CMakeLists.txt (сначала `diff` с $SRC-версией)
      зарегистрировать fattn-sm70-d256.cu, *-skinny.cu, allreduce-p2p.cu; gdn-chunk-sm70.cu —
      REMOVE_ITEM из общего списка + OBJECT-таргет ggml-cuda-gdnchunk (sm_70-only, /Zc:__cplusplus);
      PRIVATE include-dirs: sm70-vendor, gdn-chunk-sm70
      проверка: `grep -n "ggml-cuda-gdnchunk" ggml/src/ggml-cuda/CMakeLists.txt` найдено; `grep -c sm70 ...` ≥ 6
      стоп: структура CMakeLists неузнаваема → BLOCKED.md
- [x] **T04a [AGENT]** — фикс G01-сборки: член `q8_skinny_idle_scans` в struct ggml_backend_cuda_context
      ошибка nvcc (build_log2.txt): `class "ggml_backend_cuda_context" has no member "q8_skinny_idle_scans"`
      в q8-skinny.cu:1130/1150/1153 и q4k-skinny.cu:1831 — форк добавлял этот член в стоковый common.cuh
      (коммит ad03bed31 «sm70: port skinny small-M GEMM family from llama.cpp-v100 v100-1.1.1 (MIT)»);
      T02 копировал .cu-файлы, но правку стокового заголовка в список cp не внесли.
      фикс: вставить 4 строки (комментарий + `int q8_skinny_idle_scans = 0;`) после `int curr_stream_no = 0;`
      дословно из $SRC common.cuh:1456-1459; единственный недостающий член (аудит diff-а структур +
      всех ctx.* в sm70-файлах: pool/stream(s) — в v1.1.0 есть)
      проверка: `grep -n "q8_skinny_idle_scans" ggml/src/ggml-cuda/common.cuh` найдено;
      окончательная проверка — пересборка G01 (HUMAN)
- [x] **G01 [HUMAN]** — 🔨 СБОРКА Layer 0 (2026-11-29 PASS: build_log3 0 ошибок + runtime layer OK;
      «бит-в-бит = baseline» — сгорает с G00, решение HUMAN)
      `cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-server -j12`
      ожидать: компилируется; запуск без env → вывод бит-в-бит = baseline (ядра ещё не роутятся)

## Layer 1 — роутинг fattn.cu (шаблон: $SRC/sm70-hook.patch)
- [x] **T05 [AGENT]** — externs + enum
      ggml/src/ggml-cuda/fattn.cu: 3 extern-объявления после include'ов; `BEST_FATTN_KERNEL_SM70_D256 = 500` в enum (~572)
      проверка: `grep -c "SM70_D256" ggml/src/ggml-cuda/fattn.cu` ≥ 4
- [x] **T06 [AGENT]** — predicate + вызов в селекторе
      `sm70_d256_supported(cc,dst)`: cc==700, D256, causal, ne[1]>=256, env!=0;
      вызов внутри `ggml_cuda_get_best_fattn_kernel()` (~596, имена сверить по PORTING-SM70.md — errata E3)
      проверка: `grep -n "sm70_d256_supported" ggml/src/ggml-cuda/fattn.cu | wc -l` → 3 (def + extern-вызов + вызов — errata E2)
- [x] **T07 [AGENT]** — alloc_size + dispatch + dumper
      ветка в `ggml_cuda_flash_attn_ext_get_alloc_size()` (~806); case в switch (~822–853);
      перенести `sm70_dump_attn_output` (SM70_DUMP/SM70_DUMP_KV, ноль стоимости без env)
      проверка: `grep -n "case BEST_FATTN_KERNEL_SM70_D256" ...` и `grep -n "sm70_dump_attn_output" ...` найдены
- [x] **T08 [AGENT]** — контроль дрейфа
      `diff <(grep -n "sm70\|SM70" $SRC/ggml/src/ggml-cuda/fattn.cu) <(grep -n "sm70\|SM70" ggml/src/ggml-cuda/fattn.cu)`
      записать отчёт в JOURNAL: у каждого сайта $SRC есть пара; чего нет — BLOCKED.md
- [x] **G02 [HUMAN]** — 🔨 СБОРКА + rollback Layer 1 (2026-11-29 PASS: сборка 40 @bda972e 0 ошибок + ACCEPT
      в логе, ядро engages; «бит-в-бит = baseline» — сгорает с G00, решение HUMAN)
      сборка; `LLAMA_SM70_D256=0` → greedy бит-в-бит = baseline
      `LLAMA_SM70_D256=1 LLAMA_SM70_D256_DEBUG=1` на V100 + D256-модель → в логе ACCEPT, ядро engages

## Layer 2 — TC decode
- [x] **T09 [AGENT]** — аудит launcher + ширина ubatch
      сверить env-логiku DECODE/DEC_Q4/SPLITS/DEC_WMAX в скопированном fattn-sm70-d256.cu;
      проверить семантику ширины ubatch в v1.1.0 (апстрим #32713 «fit non-causal batches in one ubatch»);
      при расхождении поправить гейт w>=2; вывод — в JOURNAL
      проверка: `grep -c "LLAMA_SM70_D256_DEC" ggml/src/ggml-cuda/fattn-sm70-d256.cu` ≥ 3
- [ ] **G03 [HUMAN]** — 🔨 СБОРКА + spec A/B
      `--spec-type draft-mtp --spec-draft-n-max 3`: greedy ids DECODE=1 == =0 на коротком ctx;
      ускорение decode видно на ≥46k

## Layer 3 — unified KV / mask-driven
- [x] **T10 [AGENT]** — аудит -kvu в v1.1.0 (флаг НЕ добавлять)
      common/arg.cpp ~1708: -kvu/--kv-unified уже есть + --kv-unified-per-slot;
      сравнить семантику с форком (в т.ч. auto-unified при auto-slots) → заметка в JOURNAL
- [x] **T11 [AGENT]** — KV_OCC probe
      src/llama-kv-cache.cpp: перенести probe LLAMA_SM70_KV_OCC из $SRC (учесть апстрим #32380 kv-cells)
      проверка: `grep -n "LLAMA_SM70_KV_OCC" src/llama-kv-cache.cpp` найдено
- [x] **T12 [AGENT]** — MULTI_SEQ хук в server
      авто-LLAMA_SM70_D256_MULTI_SEQ=1 при unified + np>1; ловить и авто-unified (auto-slots),
      не только явный -kvu; НИКОГДА не перезаписывать пользовательское значение;
      искать место в новом slot_sched (апстрим #32154), не на строке ~183
      проверка: `grep -rn "LLAMA_SM70_D256_MULTI_SEQ" tools/server/ | wc -l` ≥ 1
- [ ] **G04 [HUMAN]** — 🔨 СБОРКА + kvu-гейт
      адаптировать $SRC/verify/kvu_gate.py под новый build; `-kvu -np 4`: ids ON==OFF, 1 GPU и TP2;
      проверить -kvu × draft-mtp: счётчики draft/accept > 0 (апстрим баг #25345)
      примечания (2026-11-29): СБОРКА PASS @ 16c915e (build_log.txt, 0 ошибок); tensor-часть гейта
      заблокирована B01 (NCCL-краш, layer-режим работает); Linux-адаптация kvu_gate.py (llama-server.exe →
      $DST/build/bin/llama-server) — НЕ срочная, делать позже, отдельной задачей [AGENT]
      (12:43/12:49 @6ac0c58: B01 воспроизведён 4-й раз (MTP off, cache-кв. off) — ROOT CAUSE: системный
      NCCL 2.32.6+cuda13.5 без sm_70 ('named symbol not found'); ключи запуска не помогут; BLOCKED.md)


## Layer 4 — skinny + dequant
- [x] **T13 [AGENT]** — dequant-dispatch
      подключить dequant-sm70.cuh к iq3_s/iq3_xxs/iq4_xs за LLAMA_SM70_DEQUANT_FAST (default 1);
      убедиться: фикс `& 0xF` (ac3c27910) и poisoned-output launch на месте
      проверка: `grep -n "0xF" ggml/src/ggml-cuda/dequant-sm70.cuh` найдено; `grep -rn "LLAMA_SM70_DEQUANT_FAST" ggml/src/ggml-cuda/ | wc -l` ≥ 2
- [x] **T14 [AGENT]** — skinny-хуки repack + mul_mat
      хуки в buffer-load и small-M mul_mat; 🔒 таблицы internal linkage + lazy init (6cb842973; в истории форка
      заsquashed в be5db6f02 — сверять по коду: iq-skinny.cuh:43, errata E11) НЕ «чистить»;
      аудит конфликта с новыми V100-путями апстрима (#32504 MMQ MoE, #32065, #32374) → JOURNAL
      проверка: `grep -rn "LLAMA_SM70_SKINNY" ggml/src/ggml-cuda/*.cu | wc -l` ≥ 3
- [ ] **G05 [HUMAN]** — 🔨 СБОРКА + parity
      `nvcc -arch=sm_70 verify/sm70_dequant_parity.cu` → PASS; сервер с IQ_PARITY=1 → nbad=0;
      sentinel retrieval на длинном промпте работает
      примечания (2026-11-29): СБОРКА PASS (clear_BUILD, HUMAN); standalone-паритет
      verify/sm70_dequant_parity.cu (скопирован из $SRC в $DST/verify/) — 16/16 ALL BIT-EXACT
      на V100 sm_70. Runtime-часть ОТЛОЖЕНА (сервер занят): сервер с IQ_PARITY=1 → nbad=0
      (нумерное сравнение dequant side-buffer vs сток-ядро) и sentinel retrieval на длинном
      промпте (функционал: ответ по спрятанному в длинном промпте «сентинелю», сверка
      чтения IQ-весов на длинном ctx). G05 остаётся [ ] до runtime-прогона; журнал 2026-11-29.

## Layer 5 — GDN (самый конфликтный)
- [x] **T15 [AGENT]** — diff-разведка GDN
      выделить хуки форка в gated_delta_net.cu относительно его базы (`git -C $SRC show 25ae3a9b3:ggml/src/ggml-cuda/gated_delta_net.cu`;
      база = 25ae3a9b3 — errata E9); сверить с v1.1.0 (GDN replay #31669 ПОДТВЕРЖДЁН в v1.1.0: `gdn_replay_args`, gated_delta_net.cu:10;
      supports_op #32660, fuse NORM+MUL #32454 — возможно перекрывает prologue);
      карта хуков → JOURNAL; некуда класть → BLOCKED.md
- [x] **T16 [AGENT]** — перенос хуков GDN
      include gdn-chunk-sm70.cuh; sizing-call ggml_cuda_gdn_chunk_sm70_n_tokens; gate
      LLAMA_SM70_GDN_CHUNK (default 1); prologue за LLAMA_SM70_GDN_PROLOGUE (default 0!)
      проверка: `grep -c "sm70" ggml/src/ggml-cuda/gated_delta_net.cu` ≥ 4
- [ ] **G06 [HUMAN]** — 🔨 СБОРКА + GDN-гейт
      verify/sm70_gdn_prologue_bitexact.cu → 0/16384 differ; GDN-модель: токены CHUNK=1 == =0
      примечания (2026-11-29): СБОРКА PASS @6ac0c58 (порт-запускалка: 1.1.0-dev build 53, commit 6ac0c58;
      ⚠️ запускать ТОЛЬКО с LD_LIBRARY_PATH=$DST/build/bin — иначе в LD_LIBRARY_PATH лежит сборка форка
      и тихо гоняется GDN форка). Bit-exact: nvcc-error uint32_t → фикс #include <cstdint>; агент-прогон
      0/16384 PASS (бинарник = a.out!). GDN A/B: что/зачем/команды — журнал 2026-11-29 (модель qwen35 =
      GDN-модель, prompt_22k, greedy, ctx<30k). G06 → T17.
      (обновлено 11:33: HUMAN nvcc — без ошибок; А/B-скрипт готов: verify/gdn_chunk_ab.sh — HUMAN запускает позже;
       коррекция: build-sm70 в $SRC = нормальная сборка форка (свой LLAMACPP), конфликт имён не было — журнал G06 3/3). A/B: первый прогон HUMAN = ЛОЖНЫЙ PASS (пустые .txt, REPL→TTY) — скрипт исправлен (llama-completion + guard)
      и упрощён; HUMAN проверяет руками (layer-сервер УСПЕШНО; tensor = B01). G06 [ ] до A/B.


## Layer 6 — spec-decode fix
- [x] **T17 [AGENT]** — аудит апстрима (сначала проверить!)
      git log в DST не работает (история squashed в 29c71bd — errata E12): аудит = grep-маркеры
      (skip `has_embd()`, `pos_max<N` warning, M-RoPE) в common/speculative.cpp + построчная сверка с $SRC/common/speculative.cpp;
      покрыт ли mtmd-фикс (#27408; 03f5725 — upstream-хэш, в репо отсутствует) для dflash2;
      учесть batch_ext (#32306/#32356) и сплит dflash/dflash2/dspark/lilicorr (#32016);
      план переноса по вариантам → JOURNAL; если всё покрыто — закрыть T18 как SKIPPED (D3), G07 остаётся.
      Предварительная сверка 2026-11-29: маркеры #27408 уже в v1.1.0 (speculative.cpp:648/659/1222) → пропуск вероятен
- [~] **T18 [AGENT]** — перенос 3 правок (ТОЛЬКО если T17 нашёл разрыв; иначе SKIPPED — D3)
      **SKIPPED (D3, 2026-11-29)**: T17-аудит — разрыва нет: #27408 покрыт v1.1.0 (skip M-RoPE —
      стоковый base process() 1222–1227, наследуют dspark/dflash2/lilicorr; zero-fill fill_holes
      не нужен — cell-based memory: дыры легальны, llama-kv-cache.cpp:1310/2169; noise @ pos0
      сохранён). Детали: JOURNAL-sm70.md (запись T17). Г07 остаётся.
      skip embedding batches + zero-fill; noise block @ pos_max+1 в draft-кэше; warning→debug;
      прицелить в нужные варианты; задокументировать draft-dflash × -sm tensor assert (не фиксить)
      проверка: `grep -c "pos_max" common/speculative.cpp` выросло vs до правки (число в JOURNAL)
- [ ] **G07 [HUMAN]** — 🔨 СБОРКА + vision-гейт
      image request под draft-mtp → 200 + корректное описание (verify/mtmd_vision_check.py);
      acceptance на тексте не упал

## Layer 7 — TP2 / P2P / profiler
- [x] **T19 [AGENT]** — meta backend + profiler (diff-режим, не замена файлов)
      ggml-backend-meta.cpp / -impl.h / -reg.cpp + новый ggml-step-prof.h;
      env-gated хуки LLAMA_SM70_STEP_PROF, ноль стоимости без env
      проверка: `grep -rn "LLAMA_SM70_STEP_PROF" ggml/src/ | wc -l` ≥ 2
- [x] **T20 [AGENT]** — allreduce-константы + проводка
      проверить AR_MAX_BYTES=176MiB, NBLOCKS=80, local-source staging, __threadfence()
      (коммиты 627961dc0 597028032 4463259d1 17cc119fc); step-prof в src/llama-context.cpp
      проверка: `grep -n "176" ggml/src/ggml-cuda/allreduce-p2p.cu` найдено; `grep -n "STEP_PROF" src/llama-context.cpp` найдено
- [x] **T20a [AGENT]** — проводка P2P allreduce в ggml-cuda.cu (968e69a6d; GAP — T03 копировал только allreduce-p2p.{cu,cuh})
      без проводки TP2-allreduce идёт только через NCCL (B01: краш на V100, системный NCCL без sm_70) →
      нативный путь G08 не работает. Портировать (diff-режим, коммит 968e69a6d, +23/−4):
      (1) `#include "ggml-cuda/allreduce-p2p.cuh"` после `#include "ggml-cuda/allreduce.cuh"`;
      (2) член `ggml_cuda_p2p_ar * p2p_ar = nullptr;` в `ggml_backend_cuda_comm_context` (после try_allreduce);
      (3) `ggml_cuda_p2p_ar_free(p2p_ar)` — в v1.1.0 очистка в деструкторе ~ggml_backend_cuda_comm_context()
      (в форке было в comm_free — адаптация к структуре v1.1.0, не копировать коммит-ханк как есть);
      (4) `ret->p2p_ar = ggml_cuda_p2p_ar_init(ret->dev_ids.data(), ret->dev_ids.size());` в хвосте
      ggml_backend_cuda_comm_init (перед `return ret;`);
      (5) P2P-попытка в начале `ggml_backend_cuda_comm_allreduce_tensor` (до `try_allreduce`):
      `if (comm_ctx->p2p_ar && ggml_cuda_p2p_ar_allreduce(...)) return true;`
      проверка: `grep -c "p2p_ar" ggml/src/ggml-cuda/ggml-cuda.cu` ≥ 4; `grep -n "allreduce-p2p.cuh" ggml/src/ggml-cuda/ggml-cuda.cu` найдено
- [x] **G08 [HUMAN]** — 🔨 СБОРКА + TP2-гейт (2026-11-29: `cmake -B build`, tensor `-sm tensor -fit off` OK, log в коммите 1157b76)
      2×V100 `-sm tensor -fit off`: prefill 22k в пределах шума от AR-skipped;
      end-to-end с draft-mtp; референс форка 1558–1612 t/s (перемерить на Linux)

## Layer 8 — инструменты и финал
- [x] **T21 [AGENT]** — перенос tooling/docs (скоуп урезан HUMAN 2026-11-29: только «НУЖЕН» + docs + «ПОЛЕЗЕН»)
      verify/ (НУЖЕН — критерии G09, standalone nvcc без сервера): sm70_verify.cu (23/23),
      sm70_verify_maskmd.cu (maskmd 8/8), run.sh (md5-guard уже проходит в DST: 38ffd5fd527f4910d7911194d5462674);
      verify/ (ПОЛЕЗЕН — пометка в журнале, справочно для ручных прогонов G04/G07): kvu_gate.py,
      mtmd_vision_check.py (CRLF → LF при копировании);
      docs/ (обязательно, все 6): sm70-attn-d256-prefill-limit.md, sm70-decode-tc-port-plan.md,
      sm70-determinism-findings.md, sm70-gdn-prologue-fusion.md, sm70-kvu-mask-driven.md,
      sm70-perf-inventory.md; README-sm70.md (fork-base → v1.1.0; LICENSE-tilelang в таблицу лицензий
      из gdn-chunk-sm70/ — errata E8; quickstart/пути под $DST/build; упоминания sm70gui и
      неперенесённых скриптов убрать/поправить);
      НЕ переносится (HUMAN: свой пайплайн проверки позже, отдельно; старые тесты/бенчи НЕ используем,
      к ним можно обращаться как референс): bench/ целиком (prompt_46k/176k, csv, html, plot, bat),
      debug/A/B-скрипты (dump_*, logit_*, perf_*, q4_*, run_dec.sh, run_p2_gates.sh, dequant_isolate.sh,
      mtmd_repro{.sh,.py}, merge_smoke.sh, text_sanity.py, start_server.sh), micro-тесты
      (sm70_attn_micro.cu, sm70_gemm_micro.cu, sm70_mma_peak.cu, sm70_dec_verify.cu,
      sm70_gdn_prologue_microtest.cu), парсеры/утилиты (parse_attn.py, ablate.py, make_flamegraph2.py,
      sm70_layer_diff.py, sm70_repro.py, sm70_variant_scan.py), .ps1/.bat (run.ps1, run_maskmd.ps1,
      bench/shot_chart.bat), tools/sm70gui
      проверка: `ls verify/sm70_verify.cu verify/sm70_verify_maskmd.cu verify/run.sh verify/kvu_gate.py verify/mtmd_vision_check.py`
      + `ls docs/sm70-*.md | wc -l` → 6 + `test -f README-sm70.md` + `bash -n verify/run.sh`
- [x] **T22 [AGENT]** — адаптация verify под Linux/новый build (скоуп урезан HUMAN 2026-11-29)
      пути в kvu_gate.py: llama-server.exe → $DST/build/bin/llama-server (WSL2-пути убрать);
      md5-guard run.sh — сверить с ядром DST (сейчас совпадает: 38ffd5fd…; re-pin, только если ядро правилось);
      bash-обёртки для .ps1 — НЕ делаем (HUMAN: на будущее, проверяет руками)
      проверка: `bash -n verify/run.sh` ок; `grep -n "\.exe" verify/kvu_gate.py` пусто
- [x] **T23 [AGENT]** — удаление baseline/ (решение HUMAN 2026-11-29; примечания G00/G09 уже внесены)
      HUMAN реализует проверку отдельно, своим пайплайном позже; чтобы вопрос baseline/prompts
      больше не поднимался: удалить $DST/baseline/ целиком (prompts/, README.txt, 1gpu/, tp2/);
      журнал: итоговая позиция по G00/baseline
      проверка: `test ! -d baseline`
## Layer 9 — пост-сверка (задачи после сверки с внешним 4-блочным планом, 2026-11-29)

> Источник: сверка внешнего плана (4 блока) с T01–T23 — полный разбор в CHANGELOG-sm70.md.
> T24 — единственная фича форка, которую НЕ переносили и НЕ исключали явно (slot-ckpt).
> T25 — обсуждение компонентов, не перенесённых даже в форке (XQA / TurboQuant-FP8 / paged).

- [x] **T24 [AGENT]** — slot-ckpt: sidecar `<statefile>.ckpt` (CRC-32) поверх стокового save/restore
      ВЫПОЛНЕНО 2026-11-29 (код; G10 — HUMAN-сборка): перенос дословно из $SRC (форк e6ad13802),
      адаптация v1.1.0: checkpoints = list<shared_ptr> (save-deref `ckpt->`, load → make_shared);
      вариант (а) HUMAN: флаг `--slot-save-checkpoints` (common.h/arg.cpp, default 0 = выкл);
      хуки: save — до save_slot_checkpoints, restore — после prompt.tokens (sidecar нет = сток).
      Проверка PASS: grep-count 37 (≥25), LLCKPTV1 найден; diff с форком = только shared_ptr-строки.
      FIX #1 (2026-11-29, HUMAN build_log.txt): «'server_slot' does not name a type» — блок был
      вставлен ПЕРЕД определением struct server_slot (v1.1.0: L585; в форке struct раньше блока).
      Блок (315 строк, дословно) перенесён перед `struct server_context_impl` — порядок как в форке;
      код не менялся (сверено IDENTICAL). Коммит 5a4b3aa.
      FIX #2 (2026-11-29, HUMAN build_log.txt): «invalid initialization of reference ... shared_ptr<const»
      — в v1.1.0 server_prompt::checkpoints = list<shared_ptr<const common_prompt_checkpoint>>;
      `const` добавлен в load-сигнатуру/kept/push_back (7 строк). Последовательность ошибок и
      meta-урок — JOURNAL-sm70.md (запись T24 FIX #2).
      Аудит СНАЧАЛА (протокол): в стоке v1.1.0 ЕСТЬ context checkpoints в slot save/restore —
      inline-аппендикс В ФАЙЛЕ состояния: SLOT_CKPT_MAGIC "SCKP" (server-context.cpp:2767-2768),
      save_slot_checkpoints :2804 / load_slot_checkpoints :2840, проводка :3227/:3304-3305,
      `--n-ctx-checkpoints` (common/common.h:661, default 32). Дельта форка (коммит e6ad13802,
      fishlikeX 2026-09-12): отдельный SIDECAR-файл `<statefile>.ckpt` (файл состояния НЕ трогается),
      magic "LLCKPTV1" (u64), COUNT_MAX 1024, CRC-32 на каждый blob (tgt/dft/spec) — в стоке CRC нет
      (только magic + truncation-check). (033df86b6 #26004 — upstream, в стоке уже учтён.)
      Перенос (diff-режим, ОДИН файл — $SRC/tools/server/server-context.cpp ~L860–1160; self-contained:
      48 ссылок, в server.cpp/common ссылок НЕТ):
      (1) static-функции: slot_ckpt_crc32_table / slot_ckpt_crc32 / slot_ckpt_sidecar_write /
          slot_checkpoints_save_sidecar / slot_checkpoints_load_sidecar — дословно с комментами;
      (2) хуки в стоковый save/restore-путь (якоря :3227 save / :3304-3305 restore — имена сверить):
          запись sidecar после сохранения файла состояния; чтение sidecar при restore;
          отсутствующий sidecar — НЕ ошибка (restore как есть, stock-поведение);
      (3) env-гейта НЕТ (в форке нет); CRC-таблица — thread-safe static, ноль стоимости без save.
      проверка: `grep -c "slot_ckpt\|SLOT_CKPT" tools/server/server-context.cpp` ≥ 25;
      `grep -n "LLCKPTV1" tools/server/server-context.cpp` найдено. Компиляция — на HUMAN-сборке (G10).
- [x] **T26 [AGENT]** — диаграммы связей (запрос HUMAN 2026-11-29): 2 mermaid-файла в docs/
      ВЫПОЛНЕНО 2026-11-29: + `docs/sm70-diagram-stock-vs-port.md` (2 mermaid: сток vs порт),
      + `docs/sm70-diagram-blocks-tasks-files.md` (1 mermaid: блоки↔задачи↔файлы↔гейты). Проверка PASS.
      (1) `docs/sm70-diagram-stock-vs-port.md` — 2 диаграммы: (a) стоковый v1.1.0 (все LLAMA_SM70_* off —
          бит-в-бит сток) и (b) порт с env-gated sm70-ветками: server → speculative → llama-context →
          kv-cache → ggml-cuda (fattn/convert/mul_mat/GDN/allreduce) + slot save/restore (SCKP + sidecar);
      (2) `docs/sm70-diagram-blocks-tasks-files.md` — диаграмма блоков A–H ↔ задачи T01–T25 ↔ файлы ↔
          гейты G00–G10 (с ключевыми env по блокам);
      проверка: `test -f docs/sm70-diagram-stock-vs-port.md && test -f docs/sm70-diagram-blocks-tasks-files.md`
      + `grep -c 'mermaid'` в каждом ≥ 1 (в первом ≥ 2)
- [ ] **G10 [HUMAN]** — 🔨 СБОРКА + slot-ckpt-гейт
      сервер с `--slot-save-path`: сохранить слот (с чекапоинтами) → `<file>` + `<file>.ckpt`
      (SRV_INF "saved N context checkpoint(s)"); рестарт сервера → restore: чекапоинты восстановлены
      (SRV_INF "restored N context checkpoint(s)"), prefix/spec-реюз работает (acceptance не упал);
      повредить .ckpt (1 байт) → CRC-ошибка в логе, restore продолжается БЕЗ чекапоинтов (не ошибка);
      удалить .ckpt → restore как сток. (Критерии G04/G07 на этот путь не влияют — отдельный прогон.)
- [ ] **T25 [HUMAN]** — ОБСУДИТЬ ПОЗЖЕ (решение): XQA decode / TurboQuant+FP8 KV / paged layout
      Что это (таблица ARCHITECTURE-sm70.md §10 «Провенанс»; в sm70-attn тоже НЕ перенесены):
      - **XQA decode** (1Cat-vLLM, 3490 LOC): отдельный decode-ядро vLLM-семейства.
        Наш D256 TC-decode (LLAMA_SM70_D256_DECODE=1) покрывает verify-ширины w≥2; выигрыши XQA —
        в vLLM-scheduling, не в ядре. Вопрос «надо ли»: только если цифры G03/G09 (длинный ctx, TP2)
        покажут дефицит TC-decode.
      - **TurboQuant / FP8 KV / paged layout**: приватные форматы квантования KV + vLLM-инфраструктура —
        НЕ переносятся на уровне kernel; несовместимы с KV llama.cpp (q4_0/q8_0/f16) и с нашими D256-
        ядрами (прямое чтение q4_0 в decode). Вопрос «надо ли»: только если VRAM станет узким местом
        (q4_0 KV уже = ¼ от f16; FP8 ≈ ½ от f16).
      Дефолт: НЕ портить (согласуется с sm70-attn). Если понадобится — отдельная задача с оценкой порта.
      ⚠ До решения эта информация живёт здесь + CHANGELOG-sm70.md §«Не переносится»
      (TODO-REVIEW-ALL.md удалён 2026-11-29 — заменён).

- [ ] **G09 [HUMAN]** — 🏁 ФИНАЛЬНАЯ приёмка
      run.sh 23/23 (+ T28: кейсы gqa=8/16); maskmd 8/8; determinism 554/22k/174k (1 GPU + TP2);
      rollback: все env off → бит-в-бит сток-сборка (build-sm70 @G00); TP2 perf;
      примечание (2026-11-29, HUMAN): rollback через baseline ОТМЕНЁН (baseline/ удаляется в T23);
      determinism — два прогона порт-сборки (self-consistency), baseline-сравнение не требуется;
      прописать production-env в INI-пресеты router-режима llama-server (MULTI_SEQ не задавать вручную);
      примечание (2026-12-03): приёмка новых моделей (gqa=8/16, T27/T28) — отдельный прогон HUMAN

## Layer 10 — поддержка новых моделей (запрос HUMAN 2026-12-03)

> Формулировка HUMAN: «добавление поддержки новых моделей через изменения делителя для деления
> весов и всего другого между двумя картами». Анализ исходного плана (ARCHIVE/qweN-todos_new_need_analyse.md)
> по коду v1.1.0-порта: ~70% уже закрыто портом/стоком — prefill D256 принимает ЛЮБОЙ делимый gqa-ratio
> (`Q->ne[2] % K->ne[2]==0`), D128 покрывает стоковый `fattn-mma-f16` (есть путь для Volta), CMake `70-real`,
> tensor-split/MoE — сток, SM70_DUMP/probe уже есть. Живое — только T27 (делитель GQA decode-TC) + T28 (verify).
> Всё env-gated; сток не менять. Статус [ ] = ПЛАН (не выполнены; агент делает по циклу RALPH-LOOP.md).

- [ ] **T27 [AGENT]** — новые модели: делитель GQA decode-TC (6/8 → +16) + гейт `n_head_kv % n_devices`
      Что: гейт decode-TC сейчас `(gqa_d == 6 || gqa_d == 8)` (`fattn-sm70-d256.cu`, `ok_d`) — модели с
      gqa=16 (напр. Qwen3.6-35B-A3B) в decode уходят в стоковый SIMT vec. Prefill D256 ЛЮБОЙ делимый ratio
      уже принимает — узкое место только decode-TC. Изменение (1 строка гейта):
      `(gqa_d == 6 || gqa_d == 8 || gqa_d == 16)`. + предупреждение (НЕ assert) при `n_head_kv % n_devices != 0`
      (головы KV не делятся между двумя картами) — точка: D256-гейт / загрузка модели (блоки A/D).
      Файлы: `ggml/src/ggml-cuda/fattn-sm70-d256.cu` (гейт); опц. `fattn.cu` / `src/llama-model.cpp` (warn).
      env: `LLAMA_SM70_D256_DECODE` (существующий гейт, default off) — ничего нового не вводим.
      проверка (агент, read-only): `grep -n "gqa_d == 6 || gqa_d == 8" ggml/src/ggml-cuda/fattn-sm70-d256.cu`
      → после правки строка содержит `16`. Сборка — HUMAN (G03/G10); прогон gqa=16 модели — HUMAN (G09).
      ⚠ До HUMAN-прогона на реальной gqa=16 модели [x] НЕ ставить (см. T28).

- [ ] **T28 [AGENT]** — новые модели: verify/sm70_verify.cu — кейсы gqa=8/16 (prefill D256; опц. decode)
      Что: harness хардкодит геометрию Qwen3.8-27B (`hkv=4, heads_q=24, gqa=6, D=256`, `sm70_verify.cu:156`).
      Перед запуском gqa=8/16 моделей (GLM-4-32B gqa=8, Gemma3-27B gqa=8, Qwen3.6-35B-A3B gqa=16) D256-ядро
      на этих геометриях НЕ верифицировано — это единственный реальный пробел из анализа.
      Изменение: параметризовать кейсы (head_dim, n_head, n_head_kv, gqa) + добавить gqa=8 и gqa=16
      (prefill; опц. decode w≥2). Стартовый набор геометрий — из исходного плана (блок 5), НО геометрию
      сверить с GGUF целевой модели перед [x] (нумерация n_head/n_head_kv в чат-плане приближённая).
      Файлы: `verify/sm70_verify.cu` (+ опц. `verify/run.sh`).
      проверка: run.sh — новые кейсы PASS (bit-exact vs CPU f32, < 1e-3, без NaN) — прогон HUMAN (G09).
      Зависимость: prefill-кейсы gqa=8/16 — независимы; decode-кейс gqa=16 — после T27 (гейт).
