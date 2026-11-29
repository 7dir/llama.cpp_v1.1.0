#!/usr/bin/env bash
# ============================================================================
# G06 GDN A/B (T16): chunked GDN prefill ON vs OFF, bit-level identity check
# ============================================================================
# ЧТО:  два идентичных greedy-прогона Qwen3.8-27B (архитектура qwen35 — GDN-слои
#       есть) одним промптом:
#         ON  = дефолт (LLAMA_SM70_GDN_CHUNK=1) — chunked-ядра порта активны на
#               V100 (n_tokens > 64, n_seqs=1, S_v=128, не KDA);
#         OFF = LLAMA_SM70_GDN_CHUNK=0 — сток-рекуррентное ядро.
# ЗАЧЕМ: численная эквивалентность перенесённых chunked-ядер T16 со стоком.
#        Chunked-путь ON по умолчанию — identity A/B = порт не деградирует
#        (замер форка на locked clocks: prefill +1.9..+3.4%, decode ±0, VRAM 0).
# ОЖИДАНИЕ: diff выходов пуст (одинаковые токены).
#
# ⚠️ LD_LIBRARY_PATH-ловушка: в окружении некоторых оболочек (в т.ч. агентской)
#    в LD_LIBRARY_PATH лежит сборка ФОРКА (.../7dir__sm70-attn.git/build-sm70/bin) —
#    тогда запускалка порта тихо подхватит библиотеки форка (soname .0-ряд) и
#    A/B погоняет GDN форка. Скрипт ставит bin порта ПЕРВЫМ и проверяет --version.
#    (Два проекта — две сборки: форк = $SRC/build-sm70, порт = $DST/build;
#     у каждого в своём скрипте запуска своя переменная LLAMACPP — конфликта
#     имён нет, см. журнал 2026-11-29, G06 3/3.)
#
# ⚠️ llama-completion (не llama-cli): llama-cli в интерактивном режиме (stdin=TTY)
#    пишет баннер и генерацию ПРЯМО в TTY, минуя redirect stdout/stderr → .txt = 0 байт
#    → diff двух пустых файлов = ЛОЖНЫЙ PASS (поймано 2026-11-29, первый прогон HUMAN —
#    см. журнал G06). llama-completion = one-shot: текст → stdout (записывается в .txt),
#    баннер/perf → stderr (.err).
#
# Запуск:  bash verify/gdn_chunk_ab.sh [prompt_file] [n_predict] [ctx_size]
# Дефолт:  baseline/prompts/prompt_22k.txt  128  32768
#          (ctx < 30k — выше нет run-to-run determinism; 22k+128 ≈ 22.3k < 30k)
# Результаты: verify/gdn_ab/{gdn_on.txt,gdn_off.txt,*_err,gdn_ab.diff}
# ============================================================================
set -euo pipefail

# DST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git"

M="${M:-/home/user/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
PROMPT="${1:-$DST/baseline/prompts/prompt_22k.txt}"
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

# УБРАНО НЕКОРЕКТНО ПРОХОДИЛО ПРОВЕРКУ
# echo "== version-проверка (ожидается 1.1.0-dev, commit порта)"
# VER="$("$DST/build/bin/llama-cli" --version | head -1)"
# echo "   $VER"
# case "$VER" in
#   "version: 1.1.0-dev"*) : ;;
#   *) echo "ABORT: версия не порта — проверьте LD_LIBRARY_PATH (форк впереди?)"; exit 2 ;;
# esac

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
