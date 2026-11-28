#!/usr/bin/env bash
# ============================================================================
# make_prompts.sh — базовые промпты G00 с точным числом токенов (554 / 22k / 174k)
#
# ТРЕБОВАНИЕ: llama-server запущен на $HOST (router-режим, --models-preset),
#             модель $MODEL загружена — подсчёт токенов через /tokenize
#             (ТОТ ЖЕ токенайзер, что модель).
# Запуск:     bash make_prompts.sh
# Результат:  prompt_554.txt, prompt_22k.txt, prompt_174k.txt в этом каталоге.
# Источники:  $SRC/bench/prompt_46k.txt (554, 22k), $SRC/bench/prompt_176k.txt (174k)
#
# API (сверено с живым сервером 2026-11-29):
#   POST http://$HOST/tokenize,  Content-Type: application/json
#   {"model":"Qwen3.8-27B","content":"...","add_special":false,"with_pieces":false}
#   → {"tokens":[...]} ;  число токенов = length(.tokens)
#   ⚠ В router-режиме (preset'ы) слой роутера ОБЯЗАТЕЛЬНО требует поле "model"
#     (без него → 400 "model name is missing from the request").
#     Старая версия скрипта шлала только {"content":...} — в этом была причина
#     «не может обратиться к API».
#
# Метод: оценка отношения байты/токен по первым 100k байт + линейная доводка
# (токенизация BPE стабильна на префиксах — сходится за 1-3 итерации).
# Режезы только по границам UTF-8 (проверка iconv), чтобы не резать символ.
# Счёт через /tokenize может отличаться от .tokens_evaluated в /completion
# на ±1 (BOS) — некритично: промпты фиксированы файлами, гейты сравнивают по файлам.
# ============================================================================
set -euo pipefail

HOST="${HOST:-192.168.1.18:8080}"
MODEL="${MODEL:-Qwen3.8-27B}"
SRC_BENCH="${SRC_BENCH:-/home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn.git/bench}"
OUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

die() { echo "ОШИБКА: $*" >&2; exit 1; }

# --- предпроверка: сервер жив, модель $MODEL загружена ---
health="$(curl -s --max-time 10 "http://$HOST/health" || true)"
echo "$health" | jq -e '.status=="ok"' >/dev/null 2>&1 \
  || die "сервер $HOST не ответил на /health (ответ: ${health:-пусто})"
curl -s --max-time 10 "http://$HOST/models" \
  | jq -e --arg m "$MODEL" '.data[] | select(.id==$m and .status.value=="loaded")' \
  >/dev/null 2>&1 \
  || die "модель '$MODEL' не найдена в /models или не загружена (запущен ли сервер с preset'ом?)"
echo "Сервер $HOST: OK, модель '$MODEL' загружена."

count_tokens() {  # $1=файл -> число токенов; при ошибке запроса — выход с диагностикой
  local out n
  jq -n --arg m "$MODEL" --rawfile t "$1" \
    '{model:$m, content:$t, add_special:false, with_pieces:false}' > "$TMP/req.json"
  out="$(curl -s --max-time 300 -X POST "http://$HOST/tokenize" \
          -H "Content-Type: application/json" -d @"$TMP/req.json")" \
    || die "curl на http://$HOST/tokenize упал (сеть/таймаут)"
  n="$(echo "$out" | jq '.tokens | length' 2>/dev/null)" \
    || die "/tokenize вернул не JSON с .tokens: $(echo "$out" | head -c 300)"
  echo "$n"
}

utf8_cut() {  # $1=источник $2=байт -> префикс в $TMP/cut.txt (целое число UTF-8 символов)
             # печатает фактическое число байт
  local src="$1" n="$2" i c
  for i in 0 1 2 3; do
    c=$(( n - i )); [ "$c" -lt 0 ] && c=0
    head -c "$c" "$src" > "$TMP/cut.txt"
    if iconv -f UTF-8 -t UTF-8 "$TMP/cut.txt" >/dev/null 2>&1; then
      echo "$c"; return 0
    fi
  done
  # источник валидный UTF-8 (проверяется раньше) → до сюда не дойти
  echo "$(( n > 3 ? n - 3 : 0 ))"
}

make_prompt() {  # $1=источник $2=целевых_токенов $3=выход
  local src="$1" n="$2" out="$3"
  local size sample ts r cut c
  size=$(wc -c < "$src")
  [ "$size" -gt 0 ] || die "$src пуст"
  iconv -f UTF-8 -t UTF-8 "$src" >/dev/null 2>&1 || die "$src — не валидный UTF-8"

  sample=$(( size < 100000 ? size : 100000 ))
  head -c "$sample" "$src" > "$TMP/sample.txt"
  sample=$(utf8_cut "$TMP/sample.txt" "$sample")
  ts=$(count_tokens "$TMP/cut.txt")
  [ "$ts" -gt 0 ] || die "подсчёт вернул 0 токенов для сэмпла ($sample B)"
  r=$(awk -v s="$sample" -v t="$ts" 'BEGIN{printf "%.4f", s/t}')
  echo "  $(basename "$src"): ~$(awk -v r="$r" 'BEGIN{printf "%.2f", r}') байт/токен (сэмпл $sample B = $ts tok)"

  cut=$(awk -v n="$n" -v r="$r" -v size="$size" 'BEGIN{c=int(n*r); if(c>size)c=size; print c}')
  local i
  for i in 1 2 3 4 5 6 7 8; do
    utf8_cut "$src" "$cut" > /dev/null
    c=$(count_tokens "$TMP/cut.txt")
    if [ "$c" -eq "$n" ]; then break; fi
    echo "    итер $i: $c tok (цель $n) → корректирую"
    cut=$(awk -v cut="$cut" -v n="$n" -v c="$c" -v r="$r" -v size="$size" \
          'BEGIN{c2=cut+(n-c)*r; if(c2<0)c2=0; if(c2>size)c2=size; print int(c2)}')
  done

  cp "$TMP/cut.txt" "$out"
  c=$(count_tokens "$out")
  if [ "$c" -ne "$n" ]; then
    die "не сошлось: $out = $c tok, цель $n (проверьте модель/токенайзер)"
  fi
  echo "OK  $out : $c tok (цель $n), $(wc -c < "$out") B"
}

echo "Готовлю промпты (сервер: $HOST, модель: $MODEL)..."
make_prompt "$SRC_BENCH/prompt_46k.txt"    554 "$OUT_DIR/prompt_554.txt"
make_prompt "$SRC_BENCH/prompt_46k.txt"  22000 "$OUT_DIR/prompt_22k.txt"
make_prompt "$SRC_BENCH/prompt_176k.txt" 174000 "$OUT_DIR/prompt_174k.txt"
echo "Готово: $OUT_DIR"
