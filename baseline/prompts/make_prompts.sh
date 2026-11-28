#!/usr/bin/env bash
# ============================================================================
# make_prompts.sh — базовые промпты G00 с точным числом токенов (554 / 22k / 174k)
#
# ТРЕБОВАНИЕ: llama-server запущен (RUN_TENSOR_2) на $HOST, модель загружена —
#             подсчёт токенов через /tokenize (ТОТ ЖЕ токенайзер, что модель).
# Запуск:     bash make_prompts.sh
# Результат:  prompt_554.txt, prompt_22k.txt, prompt_174k.txt в этом каталоге.
# Источники:  $SRC/bench/prompt_46k.txt (554, 22k), $SRC/bench/prompt_176k.txt (174k)
#
# Метод: оценка отношения байты/токен по первым 100k байт + линейная доводка
# (токенизация BPE стабильна на префиксах — сходится за 1-3 итерации).
# Счёт через /tokenize может отличаться от .tokens_evaluated в /completion на ±1
# (BOS) — некритично: промпты фиксированы файлами, гейты сравнивают по файлам.
# ============================================================================
set -euo pipefail

HOST="${HOST:-127.0.0.1:8080}"
SRC_BENCH="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn.git/bench"
OUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

count_tokens() {  # $1=файл -> число токенов (0 = ошибка запроса)
  jq -n --rawfile t "$1" '{content: $t}' > "$TMP/req.json"
  local out
  if ! out=$(curl -s --max-time 300 "http://$HOST/tokenize" -d @"$TMP/req.json"); then
    echo 0; return
  fi
  echo "$out" | jq '.tokens | length' 2>/dev/null || echo 0
}

make_prompt() {  # $1=источник $2=целевых_токенов $3=выход
  local src="$1" n="$2" out="$3"
  local size sample ts r cut c i
  size=$(wc -c < "$src")

  sample=$(( size < 100000 ? size : 100000 ))
  head -c "$sample" "$src" > "$TMP/sample.txt"
  ts=$(count_tokens "$TMP/sample.txt")
  if [ "$ts" -eq 0 ]; then
    echo "ОШИБКА: /tokenize не ответил (сервер $HOST не запущен?)" >&2
    exit 1
  fi
  r=$(awk -v s="$sample" -v t="$ts" 'BEGIN{printf "%.4f", s/t}')
  echo "  $(basename "$src"): ~$(awk -v r="$r" 'BEGIN{printf "%.1f", r}') байт/токен"

  cut=$(awk -v n="$n" -v r="$r" -v size="$size" 'BEGIN{c=int(n*r); if(c>size)c=size; print c}')
  for i in 1 2 3 4 5 6 7 8; do
    head -c "$cut" "$src" > "$TMP/cut.txt"
    c=$(count_tokens "$TMP/cut.txt")
    if [ "$c" -eq "$n" ]; then break; fi
    if [ "$c" -eq 0 ]; then
      cut=$(( cut > 3 ? cut - 3 : 0 ))   # разрез в середине UTF-8 — откат
      continue
    fi
    cut=$(awk -v cut="$cut" -v n="$n" -v c="$c" -v r="$r" -v size="$size" \
          'BEGIN{c2=cut+(n-c)*r; if(c2<0)c2=0; if(c2>size)c2=size; print int(c2)}')
  done
  head -c "$cut" "$src" > "$out"
  c=$(count_tokens "$out")
  echo "OK  $out : $c tok (цель $n), $cut B"
}

echo "Готовлю промпты (сервер: $HOST)..."
make_prompt "$SRC_BENCH/prompt_46k.txt"    554 "$OUT_DIR/prompt_554.txt"
make_prompt "$SRC_BENCH/prompt_46k.txt"  22000 "$OUT_DIR/prompt_22k.txt"
make_prompt "$SRC_BENCH/prompt_176k.txt" 174000 "$OUT_DIR/prompt_174k.txt"
echo "Готово: $OUT_DIR"
