#!/usr/bin/env bash
# G06 GDN A/B (T16): Qwen3.8-27B (qwen35 = GDN-модель), один промпт, greedy (--temp 0):
#   ON  = дефолт (LLAMA_SM70_GDN_CHUNK=1) — chunked-ядра порта
#   OFF = LLAMA_SM70_GDN_CHUNK=0 — сток-рекуррентное ядро
# Ожидаемо: diff пуст = токены идентичны (chunked-путь ON по умолчанию — identity).
# Запуск:  bash verify/gdn_chunk_ab.sh <prompt_file> [n_predict] [ctx_size]
# Промпт — ОБЯЗАТЕЛЬНЫЙ аргумент (baseline/ удалён в T23, 2026-11-29; дефолт 128 32768,
# ctx < 30k — determinism)
# Результаты: verify/gdn_ab/ (gitignored). Подробности: JOURNAL-sm70.md 2026-11-29 (G06).
# Важно: llama-completion (one-shot), НЕ llama-cli — REPL пишет в TTY, минуя redirect,
#        → пустые .txt → ложный PASS (поймано 2026-11-29).
set -euo pipefail

# DST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git"

M="${M:-/home/user/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
PROMPT="${1:?usage: bash verify/gdn_chunk_ab.sh <prompt_file> [n_predict] [ctx_size]}"
N="${2:-128}"
C="${3:-32768}"

# LLAMACPP="$DST/build/bin"
# bin порта ПЕРВЫМ в LD_LIBRARY_PATH (ловушка выше); остальное — как было
# export LD_LIBRARY_PATH="$LLAMACPP${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

LLAMACPP="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/build/bin"
export PATH="$PATH:$LLAMACPP"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$LLAMACPP"

# --- CUDA / 2x V100 NVLink ---
export CUDA_VISIBLE_DEVICES="0,1"

# --- sm70-attn оптимизации (КРИТИЧНО!) ---
export LLAMA_SM70_D256=1
export LLAMA_SM70_D256=0 # TODO remove debug

export LLAMA_SM70_D256_DECODE=1
export LLAMA_SM70_D256_DEC_Q4=1
export LLAMA_SM70_D256_Q8_DIRECT=0
export LLAMA_SM70_D256_Q4_DIRECT=0

export LLAMA_SM70_D256_DEBUG=1
export NCCL_DEBUG=DEBUG

export GGML_CUDA_P2P=1

# DENSE
export LLAMA_SM70_SKINNY=1

OUTDIR="$DST/verify/gdn_ab"
mkdir -p "$OUTDIR"

common=(-m "$M" -f "$PROMPT" -n "$N" -c "$C" --temp 0 -ngl 99
        --cache-type-k q4_0 --cache-type-v q4_0 --no-display-prompt)

echo "== ON : дефолт, chunked GDN (LLAMA_SM70_GDN_CHUNK не задан / =1)"
"$DST/build/bin/llama-completion" "${common[@]}" > "$OUTDIR/gdn_on.txt"  2> "$OUTDIR/gdn_on.err"
[ -s "$OUTDIR/gdn_on.txt" ] || { echo "FAIL: gdn_on.txt пуст — вывод не записался (см. журнал G06)"; exit 1; }

echo "== OFF: LLAMA_SM70_GDN_CHUNK=0, сток-рекуррент"
LLAMA_SM70_GDN_CHUNK=0 "$DST/build/bin/llama-completion" "${common[@]}" > "$OUTDIR/gdn_off.txt" 2> "$OUTDIR/gdn_off.err"
[ -s "$OUTDIR/gdn_off.txt" ] || { echo "FAIL: gdn_off.txt пуст — вывод не записался (см. журнал G06)"; exit 1; }

echo "== diff (ожидаемо пусто)"
if diff -u "$OUTDIR/gdn_on.txt" "$OUTDIR/gdn_off.txt" > "$OUTDIR/gdn_ab.diff"; then
    echo "PASS: выходы идентичны (G06 GDN A/B)"
else
    echo "FAIL: выходы различаются — см. $OUTDIR/gdn_ab.diff и *_err"
    exit 1
fi
echo "результаты: $OUTDIR/"
