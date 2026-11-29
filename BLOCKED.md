# BLOCKED.md — проблемы вне критического пути порта

> Формат: B## [статус] заголовок — обнаружено / симптом / доказательства / почему важно / next steps (HUMAN).
> Статусы: [OPEN] / [WIP] / [DONE]. Порт-цикл останавливается здесь, только если запись
> напрямую блокирует следующую [AGENT]-задачу (см. NEW-WINDOW-PROMPT.md).

## B01 [OPEN] tensor (TP2): NCCL-краш в allreduce — воспроизводится при LLAMA_SM70_D256=0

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
