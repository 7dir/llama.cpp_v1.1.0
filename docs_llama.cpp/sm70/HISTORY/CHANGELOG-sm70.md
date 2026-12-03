# CHANGELOG-sm70.md — история порта: коммиты с файлами, решения, гейты, errata

> **Файл истины: «что когда изменилось».** Append-only история: коммиты (с файлами), решения,
> статус гейтов, не-перенесённое, errata.
> Как работает сейчас — [ARCHITECTURE-sm70.md](../START/ARCHITECTURE-sm70.md) · блоки — [BLOCKS-sm70.md](../START/BLOCKS-sm70.md) ·
> задачи — [SPEC-sm70.md](../START/SPEC-sm70.md) · цикл агента — [RALPH-LOOP.md](../START/RALPH-LOOP.md) ·
> процесс (датированные записи, ложный PASS G06, итерации B01) — [JOURNAL-sm70.md](JOURNAL-sm70.md) (архив).
>
> **Статус (2026-11-29)**: код T01–T24, T26 закрыт (T18 SKIPPED по аудиту); открытых [AGENT]-задач нет;
> ручные гейты G03–G07, G09, G10 — за HUMAN (D11: тесты позже). Все пути env-gated:
> `LLAMA_SM70_D256=0` → бит-в-бит сток (A/B в G02).

---

## 1. Коммиты (задача → коммит → файлы)

Ветка `sm70-port` (база `95c2296` = P1, до неё — docs-коммиты на master). Файлы — по `git show`.
Каждый [AGENT]-коммит также обновляет JOURNAL-sm70.md и SPEC (ex-TODO-SM70) — в таблице не показаны.

| Коммит | Задача | Файлы (сущностные) |
|---|---|---|
| `95c2296` | P1 — errata E1–E12 в документы | `JOURNAL-sm70.md` (новый), `docs_sm70-attn/PORTING-SM70.md`, `docs_sm70-attn/TODO-SM70.md` |
| `9ce80ac` | T01 — attention-ядра | + `fattn-sm70-d256.cu`, `fattn-sm70-d256-{kernel,decode,maskmd}.cuh` (4 файла, cp дословно) |
| `9342983` | T02 — dequant + skinny | + `dequant-sm70.cuh`, `{iq,q4k,q8}-skinny.{cu,cuh}`, `q-skinny-common.cuh`, `LICENSE.v100-skinny` (9) |
| `0eb26f0` | T03 — allreduce + GDN + vendor | + `allreduce-p2p.{cu,cuh}`, `gdn-chunk-sm70.{cu,cuh}` + dir (tilelang-headers, `LICENSE-tilelang`), `sm70-vendor/{cute,cutlass,flash}/` (~150 хедеров + 2 лицензии + README) |
| `9b5fab0` | T04 — CMake | `ggml-cuda/CMakeLists.txt` (регистрация 3 .cu; `gdn-chunk-sm70.cu` → OBJECT-таргет `ggml-cuda-gdnchunk` sm_70-only; include-dirs) |
| `1560234` | T04a — фикс G01 | `ggml-cuda/common.cuh` (+4: член `q8_skinny_idle_scans`, форк `ad03bed31`) |
| `efc6f6b` | T05 | `ggml-cuda/fattn.cu` (3 extern + enum `BEST_FATTN_KERNEL_SM70_D256=500`) |
| `25b07f4` | T06 | `ggml-cuda/fattn.cu` (predicate `sm70_d256_supported` + вызов в селекторе) |
| `0dfba67` | T07 | `ggml-cuda/fattn.cu` (alloc_size-ветка + case в switch + dumper `sm70_dump_attn_output`) |
| `3eac6bc` | T08 — контроль дрейфа | (аудит: 33/33 sm70-сайта форка имеют пару в DST; кода нет) |
| `37fe434` | T09 — аудит ubatch | (аудит: #32713 в v1.1.0, гейт w≥2 не трогать; кода нет) |
| `b887c0d` | T10 — аудит -kvu | (аудит: флаг стоковый, семантика = форку; кода нет) |
| `a54ea9b` | T11 — KV_OCC | `src/llama-kv-cache.cpp` (+13, дословно из форка `d93e8cf38`) |
| `16c915e` | T12 — MULTI_SEQ | `tools/server/server.cpp` (+52 в `server_prepare_params`; форк `be5db6f02`+`5df64be37`; guard `role_type`) |
| `b1c5101` | T13 — dequant-dispatch | `ggml-cuda/convert.cu` (+28: `DEQUANT_FAST` default ON, iq3_s/iq3_xxs/iq4_xs) |
| `a1521da` | T14 — skinny-хуки | `ggml-cuda/ggml-cuda.cu` (+269: 11 блоков дословно; CRLF как в форке; сток-LF-файл не тронут) |
| `c0695ff` | T15 — GDN-разведка | (карта хуков в JOURNAL; кода нет) |
| `6ac0c58` | T16 — GDN-хуки | `ggml-cuda/gated_delta_net.cu`, `gated_delta_net.cuh`, `ggml-cuda.cu` (include, Prologue, chunk-dispatch; гварды replay/MMA) |
| `329db7d` | T17 — аудит #27408 | (аудит: покрыт стоком → T18 SKIPPED; кода нет) |
| `43b6387` | T19 — step profiler | + `ggml/src/ggml-step-prof.h`, `ggml-cuda/step-prof.h` (новые); `ggml-backend-meta.cpp` (+25); `ggml-cuda.cu` (+35/−4) |
| `59bbe5f` | T20 — AR-константы + ctx-проба | `src/llama-context.cpp` (sm70_ctx_prof в decode); всеreduce-p2p сверен (176 MiB/80/staging/threadfence = форк) |
| `6ee27a2` | T20a — P2P-проводка (GAP) | `ggml-cuda/ggml-cuda.cu` (+16: include, член `p2p_ar`, free/init, P2P-попытка до `try_allreduce`; форк `968e69a6d`) |
| `62d6ec4` | T21 — tooling/docs | + `verify/{sm70_verify.cu, sm70_verify_maskmd.cu, run.sh, kvu_gate.py, mtmd_vision_check.py}`, `docs/sm70-*.md` (6), `README-sm70.md` |
| `3d7abc9` | T22 — Linux-адаптация | `verify/kvu_gate.py` (+2/−1: путь `build/bin/llama-server`); md5-guard run.sh совпадает (re-pin не нужен) |
| `ea1c91c` | T23 — удаление baseline/ | − `baseline/` (7 файлов: README, prompts/{make_prompts.sh, prompt_{554,22k,174k}.txt}, 1gpu/, tp2/); `verify/gdn_chunk_ab.sh` (промпт → обязательный аргумент) |
| `df2a850` | сверка с внешним 4-блочным планом | + `CHANGELOG-sm70.md`; SPEC: Layer 9 (T24/G10/T25); решения D9–D11 |
| (этот) | D12 — реорганизация доков | + `ARCHITECTURE-sm70.md`, `BLOCKS-sm70.md`, `RALPH-LOOP.md`; `docs_sm70-attn/TODO-SM70.md` → `SPEC-sm70.md` (сводка статусов); − `docs_sm70-attn/PROMPT-sm70.md` (в RALPH-LOOP); ссылки обновлены |
| `6076824` | T24 — slot-ckpt sidecar (CRC-32) | `tools/server/server-context.cpp` (+328: slot_ckpt_* + 2 хука; форк `e6ad13802`, адаптация: checkpoints = list<shared_ptr<const>>), `common/common.h` (+1: n_slot_save_checkpoints), `common/arg.cpp` (+10: `--slot-save-checkpoints`) |
| `5a4b3aa` | T24 fix#1 — ошибка сборки | `tools/server/server-context.cpp` (move блока 315 строк L52→L1034, после struct server_slot; код не менялся) |
| (этот) | T24 fix#2 — ошибка сборки | `tools/server/server-context.cpp` (7 строк: `const` в load-сигнатуре/kept/push_back — v1.1.0 `server_prompt::checkpoints` = `list<shared_ptr<const common_prompt_checkpoint>>`) |
| (этот) | T26 — диаграммы связей | + `docs/sm70-diagram-stock-vs-port.md` (2 mermaid: сток vs порт), `docs/sm70-diagram-blocks-tasks-files.md` (1 mermaid: блоки↔задачи↔файлы↔гейты) |

**Вспомогательные коммиты G06 A/B** (скрипт `verify/gdn_chunk_ab.sh`): `0ca9dcc`, `b27876b`,
`6f8c9ed`, `8e1b3ec`, `35d88af` (ловля ложного PASS: REPL→TTY → `llama-completion` + guard `[ -s ]`).

**Коммиты HUMAN** (сборки/логи, не часть порта): `a57e563`/`d8a861b` (G01), `ef23e56` (G02 A/B),
`31c86d8` (G04 сборка @16c915e), `d0e9d4d` (G05 1/2), `1157b76` (G08 log), `e49f7de` (G08 [x]),
`23e5e19` (G01+G02 → [x]), `26cc028`/`2df0e45`/`d912109` (tensor/layer run-скрипты + логи),
`2276bdd` (B01 root-cause), `bda972e`/`1a9b193`/`665c461`/`6bf54fe`/`4caedb1` (clear_BUILD.sh),
остальные — рабочие логи.

### Хэши форка-источника (сверять по коду, errata E11)

| Хэш форка | Что внёс | Где в DST |
|---|---|---|
| `88f0c3fb2` | первый sm70-коммит (база форка `25ae3a9b3`) | все блоки |
| `315dbb08e` | D256 prefill: causal base из mask (фикс nondeterminism @≥30k) | `fattn-sm70-d256.cu` |
| `ac3c27910` | IQ4_XS dequant LUT: `& 0xF` (фикс OOB-чтения LUT) | `dequant-sm70.cuh` |
| `be5db6f02` | (squash `6cb842973`): IQ3_S zero-weights — internal linkage + lazy init | `iq-skinny.cuh:43` 🔒 не «чистить» |
| `ad03bed31` | skinny small-M GEMM family (llama.cpp-v100, MIT) | `*-skinny.*`, `common.cuh` |
| `d93e8cf38` | KV_OCC fragmentation probe | `llama-kv-cache.cpp` |
| `5df64be37` | MULTI_SEQ/WMAX-поднятия | `server.cpp` |
| `506bc9506` / `2e8a25260` / `76d71f7cc` | GDN: chunk+Prologue / env-гейт / bit-exact пролог | `gdn-chunk-sm70*`, `gated_delta_net.cu` |
| `627961dc0` / `597028032` / `4463259d1` / `17cc119fc` | P2P AR: окно 176 MiB / 80 блоков / staging / threadfence | `allreduce-p2p.cu` |
| `968e69a6d` | P2P-проводка в ggml-cuda.cu | `ggml-cuda.cu` (T20a) |
| `76d71f7cc` + `da38b1363` | step profiler P0 + per-subgraph split | `ggml-step-prof.h`, `ggml-cuda/step-prof.h`, meta/cuda |
| `e6ad13802` | slot-ckpt sidecar (CRC-32) — **T24 [x]** | `server-context.cpp` (+328, адаптация shared_ptr), `common.h`/`arg.cpp` (флаг) |
| `033df86b6` (#26004, upstream) | preserve checkpoints across save/restore | в стоке v1.1.0 учтён |

---

## 2. Решения (D1–D12)

| # | Решение | Дата |
|---|---|---|
| D1 | Модель всех гейтов: Qwen3.8-27B-UD-Q4_K_XL + MTP draft (17.6 GB + 1.37 GB) | 2026-11-29 |
| D2 | `fastmtp.patch` (d2t trim) — не в порт | 2026-11-29 |
| D3 | Layer 6: T17-аудит → T18 SKIPPED при подтверждении; G07 остаётся | 2026-11-29 |
| D4 | Сборка/конфигурация/сервер — только HUMAN (RUN_TENSOR_0..3); агент — grep/ls/diff/copy | 2026-11-29 |
| D5 | Удалить `origin/porting-sm70-to-v1.1.0-99dd1` — выполнено | 2026-11-29 |
| D6 | Errata E1–E12 в документы коммитом P1 (95c2296) до ветки — выполнено | 2026-11-29 |
| D7 | G00/baseline — отложен, [x] не ставится; T23 удалил baseline/; G09 = self-consistency (2 прогона порта) | 2026-11-29 |
| D8 | Скоуп verify: «НУЖЕН + ПОЛЕЗЕН + docs», без bench/debug/micro/gui | 2026-11-29 |
| D9 | **slot-ckpt — ПОРТИРОВАТЬ** (T24 [AGENT] + G10 [HUMAN]) | 2026-11-29 |
| D10 | XQA / TurboQuant-FP8 / paged — **T25 [HUMAN], обсудить позже**; дефолт = не портить | 2026-11-29 |
| D11 | Тесты G03–G07 + G09 — HUMAN позже (свой пайплайн) | 2026-11-29 |
| D12 | Реорганизация документации: 5 файлов истины (ARCHITECTURE/BLOCKS/SPEC/RALPH-LOOP/CHANGELOG); `TODO-SM70.md` → `SPEC-sm70.md`; `PROMPT-sm70.md` → `RALPH-LOOP.md`; TODOs/ — только README-карта | 2026-11-29 |

---

## 3. Статус гейтов (на 2026-11-29; детали критериев — SPEC-sm70.md)

| Гейт | Статус | Что ждёт / пройдено |
|---|---|---|
| G00 baseline | `[ ]` закрыт (D7/T23) | [x] не ставится, прогоны не делать (self-consistency в G09) |
| G01 сборка L0 | `[x]` PASS | build_log3 0 ошибок + runtime layer OK |
| G02 L1 rollback | `[x]` PASS | сборка 40 @bda972e + ACCEPT в логе; «бит-в-бит = baseline» сгорел с G00 |
| G03 spec A/B | `[ ]` отложен (D11) | ids DECODE=1 == =0 (`--spec-draft-n-max 3`); ускорение на ≥46k. **Никогда не гонялся** |
| G04 kvu | `[ ]` отложен (D11) | `-kvu -np 4` ids ON==OFF (1GPU+TP2); `-kvu`×draft-mtp accept>0. СБОРКА ✓; TP2 разблокирован (B01) |
| G05 parity | `[ ]` отложен, 2/4 | СБОРКА ✓, standalone 16/16 bit-exact ✓; ждёт: `IQ_PARITY=1` → nbad=0 + sentinel retrieval |
| G06 GDN | `[ ]` отложен (D11) | bit-exact пролога 0/16384 ✓ (HUMAN-nvcc); ждёт A/B `GDN_CHUNK=1` == `=0` (⚠ LD_LIBRARY_PATH) |
| G07 vision | `[ ]` отложен (D11) | image request под draft-mtp → 200 + описание (`verify/mtmd_vision_check.py`); acceptance не упал |
| G08 TP2 | `[x]` PASS | tensor: prefill 1239 t/s @22k, tg 58–80, acceptance 0.524; NCCL-краш не повторился (P2P) |
| G09 финал | `[ ]` отложен (D11) | run.sh 23/23 + maskmd 8/8; determinism 554/22k/174k = 2 прогона порта (1GPU+TP2); TP2 perf; production-env в INI |
| G10 slot-ckpt | `[ ]` новый (D9) | код готов (T24, `6076824`): сборка + save/restore `.ckpt`: CRC-ошибка при порче; restore без sidecar = сток |

**Блокеры**: B01 — **DONE** (NCCL 2.32.6+cuda13.5 без sm_70 → нативный P2P, G08 PASS). Детали — BLOCKED.md.

---

## 4. Что НЕ переносится (с причинами)

| Компонент | Источник | Причина |
|---|---|---|
| XQA decode kernel (3490 LOC) | 1Cat-vLLM | В sm70-attn тоже не перенесён; TC-decode покрывает w≥2; выигрыши — в vLLM-scheduling. **T25 [HUMAN]** |
| TurboQuant / FP8 KV / paged layout | 1Cat-vLLM | Приватные форматы + vLLM-инфра; несовместимы с KV llama.cpp и D256-ядрами. **T25 [HUMAN]** |
| flash_qla (GDN linear attn) | 1Cat-vLLM | Профилирован в форке: gain 0 (архив-антирезультат) |
| Код T18 (spec-фиксы #27408) | форк | Покрыт стоком v1.1.0 (аудит T17, D3) |
| TP_TIMING-проба (`0381c1e18`) | форк | Отладочный env, вне скоупа T19/T20 |
| sm70gui, bench/, debug/A-B-скрипты, micro-тесты, парсеры, .ps1/.bat | форк | D8: свой пайплайн проверки позже; старые тесты = референс |
| `fastmtp.patch` (d2t draft-vocab trim) | форк (не применён) | D2 |
| baseline/ (G00) | — | T23: G00 заменён self-consistency (D7) |
| CI-чистка (editorconfig/CANN) | — | воркфлоу срабатывают только на master; решение HUMAN при merge (D12-заметка) |

---

## 5. Errata E1–E12 (найденные при сверке P0; [ИСПР.] = внесено в документы)

| # | Расхождение | Последствие |
|---|---|---|
| E1 | `fattn-sm70-d256.cuh` в форке **нет** (4 файла, не 5) | T01: cp 4 файлов, проверка `→ 4` |
| E2 | T06 grep даёт **3** строки (def + extern-вызов + вызов) | проверка `→ 3` |
| E3 | стухшая ссылка «PORTING-PLAN-RU.md» | → «PORTING-SM70.md» (RU-файл слит) |
| E4 | dispatch-switch в v1.1.0 на **:844–856** (не 822–853) | T07 по реальному месту |
| E5 | G00: не `cmake -B build-stock`, а существующая build-sm70 + RUN_TENSOR_0/1; **один конфиг** (70-real, NCCL, GRAPHS, FA_QUANTS=all, FA=ON, UI=ON, OpenBLAS, Release) | иначе «бит-в-бит» не сравнить |
| E6 | mtmd-фикс #27408, по-видимому, уже в v1.1.0 (маркеры :648/:659/:1222) | T17-аудит → T18 SKIPPED (D3) |
| E7 | `fastmtp.patch` в плане не упомянут, в форке не применён | D2: не в порт |
| E8 | `gdn-chunk-sm70/` несёт `LICENSE-tilelang` — 4-я лицензия | таблица лицензий (README-sm70.md) |
| E9 | fork-base: «b11841» (не существует) → **25ae3a9b3** (2026-08-18) | T15 diff против правильной базы |
| E10 | ветка sm70-port не создана; удалённая `porting-sm70-to-v1.1.0-99dd1` — удалить | D5 (выполнено); P3: ветка с P1 |
| E11 | `6cb842973` заsquashed в `be5db6f02`; код фикса на месте (`iq-skinny.cuh:43`) | **сверять по коду, не по хэшу**; 🔒 не «чистить» таблицы |
| E12 | в DST нет upstream-истории (root `29c71bd` = squash v1.1.0) | аудит апстрима = grep-маркеры + diff против $SRC |

---

## 6. Блокеры (сводка; полный текст — BLOCKED.md)

- **B01 [DONE]** (2026-11-29): TP2-краш `named symbol not found` — ROOT CAUSE: системный
  NCCL 2.32.6+cuda13.5 **без sm_70** (cuobjdump-доказательство: ядра только sm_75+). НЕ баг
  стока и НЕ вина порта (при `D256=0` краш тот же). **Решение**: нативный P2P-путь (T20a,
  `968e69a6d`) — все allreduce идут по NVLink, NCCL-ядра не запускаются → G08 PASS.
  Если когда-то нужен сам NCCL на V100: nvidia-nccl-cu12 (проверка `cuobjdump --list-elf | grep sm_70`).
