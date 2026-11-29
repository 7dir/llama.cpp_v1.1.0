# BLOCKED.md — проблемы вне критического пути порта

> Формат: B## [статус] заголовок — обнаружено / симптом / доказательства / почему важно / next steps (HUMAN).
> Статусы: [OPEN] / [WIP] / [DONE]. Порт-цикл останавливается здесь, только если запись
> напрямую блокирует следующую [AGENT]-задачу (см. NEW-WINDOW-PROMPT.md).

## B01 [DONE] tensor (TP2): NCCL-краш в allreduce — РАЗРЕШЕНО 2026-11-29 (G08 PASS, нативный P2P-путь)

- **Обнаружено**: 2026-11-29, G02 runtime (DST build 40 @ bda972e, preset `llama-models_tensor_x2.ini`,
  2×V100-SXM2-16GB NVLink, Qwen3.8-27B, `GGML_CUDA_P2P=1`).
- **Симптом**: краш в стартовом decode (~6 с после старта; backtrace: `common_init_from_params →
  llama_context::decode → sched_graph_compute_async → ggml_backend_meta_graph_compute →
  ggml_backend_cuda_comm_allreduce_nccl`, ggml-cuda.cu:1443 `ncclGroupEnd()`):
  `CUDA error: unhandled cuda error (run with NCCL_DEBUG=INFO for details)`, `current device: 1`;
  сервер: `instance name=Qwen3.8-27B exited with status 1`.
- **A/B (2026-11-29)**:
  - `LLAMA_SM70_D256=1` — краш после `[sm70-d256] ph#670–672 ACCEPT` (ядро отработало, затем NCCL-ошибка);
  - `LLAMA_SM70_D256=0` — **краш тот же**.
  - 2026-11-29 (обновление): воспроизведено и в G04-сборке @ 16c915e (HUMAN: «падает в режиме tensor»;
    layer-режим работает).
  При =0 весь перенесённый sm70-код мёртв (entry-гейт `sm70_env_disabled()` — первая проверка в
  `supported()`, до decode-ветки; dumper гейтится `SM70_DUMP`; роутинга skinny/allreduce-p2p/gdn в DST нет)
  → **краш не вина порта**, это стоковый TP2/NCCL-путь (или конфиг/железо).
- **Почему важно**: до закрытия B01 не выполняются TP2-части: G04 (kvu-гейт «1 GPU и TP2»), G08 (TP2-гейт
  целиком), G09 (determinism/perf на TP2). Layer-трек (1-GPU-референс = layer split) не затронут.
  Layer 7 (P2P allreduce / TP2, T21+) тоже потребует рабочего tensor-станда.
- **Next steps (HUMAN, отдельный трек)**:
  1. Запуск =0 с `CUDA_LAUNCH_BLOCKING=1` и `NCCL_DEBUG=WARN` (вместо DEBUG, меньше шума), лог в файл:
     `... llama-server ... 2>&1 | tee build_log_tensor_env0.txt` — ошибка всплывёт на реально виновном ядре,
     а не маской NCCL «unhandled cuda error».
  2. Исключить spec-mtp: закомментировать `spec-type = draft-mtp` в ini (краш в стартовом decode при включённом MTP).
  3. `dmesg | grep -iE "xid|nvlink"` — Xid / NVLink-события.
  4. Если продолжится — бисекция пресета по одному: `flash-attn = off`, `cache-type-k/v = f16`, `ubatch-size = 128`.
  5. Если B01 воспроизведётся на сток-сборке (29c71bd, G00) — окончательно: сток/конфиг/железо, не порт;
     при необходимости — upstream-отчёт.
- **Связь с портом**: G02 sm70-часть закрыта на layer-треке (журнал 2026-11-29); B01 не блокирует T09+
  (Layer 2–3 — код, 1-GPU runtime).

### Обновление 2026-11-29 (4-е воспроизведение; ROOT CAUSE найден — системный NCCL без sm_70)
- **Воспроизведение** (HUMAN, @6ac0c58, build/bin): RUN_TENSOR_2_SERVER_8080_tensor_DEV.sh +
  llama-models_tensor_x2_DEV.ini (MTP off, cache-type-k/v off → f16, ctx 32768, tensor 1,1,
  flash-attn on, D256=1): 12:43 и 12:49 (run_tensor_log{,2}.txt) — краш в
  ggml_backend_cuda_comm_allreduce_nccl (ggml-cuda.cu:1446). layer-режим (RUN_TENSOR_2_
  SERVER_8080_layer_DEV.sh, llama-models_layer_x2.ini) — **УСПЕШНО** (порт-рантайм в порядке).
- **ROOT CAUSE (доказано)**: системный NCCL = `libnccl2 2.32.6-1+cuda13.5` (единственный на
  системе: apt-кандидат только он; /usr/local/cuda/lib64 — без nccl; в uv-cache — только
  метаданные nvidia-nccl-cu12 2.27.5/2.29.7, тело wheel не кэшировано).
  `cuobjdump --list-elf /usr/lib/x86_64-linux-gnu/libnccl.so.2.32.6` → встроенные ядра ТОЛЬКО
  sm_75(58) sm_80(58) sm_90(58) sm_100(78) sm_107(58) sm_110(58) sm_120(58) — **sm_70 НЕТ**
  (Volta удалён в CUDA 13; "sm_70"×2 в strings = метаданные, как у sm_35/50/60). Лог:
  `NCCL version 2.32.6+cuda13.5` → ring-сетап OK → первое запуск ядра:
  `NCCL WARN Cuda failure 'named symbol not found'` (ncclLaunchKernel, enqueue.cc:1970, device 1)
  → `unhandled cuda error` → abort. Т.е. ядра NCCL для V100 (sm_70) в библиотеке не существует.
- **Выводы**: (1) НЕ баг стока llama.cpp и НЕ вина порта — причина в СРЕДЕ (NCCL-библиотека
  системы), а не в коде (краш в стоковом NCCL-пути, sm70-код в этом пути мёртв);
  (2) **дополнительные ключи запуска НЕ нужны** — никакими флагами заставить NCCL запустить
  несуществующее ядро нельзя; next-steps 1/2/4 выполнены (NCCL_DEBUG=INFO, MTP off,
  cache-кв. off) — краш тот же → не конфиг/MTP; (3) layer-режим работает (NCCL не используется) —
  согласуется; (4) форк-TP2 работал на V100 БЕЗ NCCL (свой P2P allreduce) — нативный фикс = T19/T20.
- **Next steps (HUMAN, по приоритету)**:
  1. **NATIVE (в плане порта)**: T19/T20 (Layer 7) — перенос P2P allreduce форка вместо NCCL →
     tensor на V100 без NCCL (G08-референс форка 1558–1612 t/s получен именно так).
  2. **СЕЙЧАС (разблокировать tensor-тесты)**: NCCL с sm_70 из CUDA-12-линии —
     `uv pip install nvidia-nccl-cu12==2.27.5` (uv стоит; нужна сеть) или pip; ПРОВЕРИТЬ:
     `cuobjdump --list-elf .../nvidia/nccl/lib/libnccl.so.2 | grep -oE "sm_[0-9]+" | sort -u`
     (ожидать sm_70); затем в launch-скрипт: `export LD_LIBRARY_PATH="/путь/к/lib:$LD_LIBRARY_PATH"`
     (ПЕРЕД системным). Альтернативы: NVIDIA txz nccl 2.28.x+cuda12 (developer.nvidia.com, логин)
     или сборка NCCL из исходников с CUDA 12.9 (sm_70 гарантированно).
  3. **ПОКА**: все TP2-тесты в layer-режиме (работает).
- Статус [OPEN] без изменений: TP2-части G04/G08/G09 блокируются, пока нет пункта 1 или 2.

### РАЗРЕШЕНИЕ 2026-11-29 (G08 PASS — пункт 1 выполнен)
- HUMAN: сборка `cmake -B build`, тензорный режим `-sm tensor -fit off` (2×V100, Qwen3.8-27B,
  MTP draft, q4_0 KV, ctx 32k) — **работает**, чистый exit status 0 (RUN_tensor_LAST_log.txt,
  коммит 1157b76). Prefill ~1239–1335 t/s, decode tg 58–80 t/s, NCCL-краш не воспроизводится:
  все allreduce пошли нативным P2P-путём (T20a, форк-коммит 968e69a6d; мелкие сообщения →
  one-shot P2P, NCCL-ядра в рантайме не запускаются).
- TP2-части G04/G08 разблокированы (G08 PASS); G09 (determinism/perf на TP2) — в новом диалоге.
- Подробности: JOURNAL-sm70.md (запись G08).
