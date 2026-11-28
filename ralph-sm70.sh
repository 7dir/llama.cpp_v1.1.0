#!/usr/bin/env bash
# Ralph-loop: 1 итерация = 1 AGENT-задача. На [HUMAN]-гейте цикл останавливается.
set -euo pipefail
cd "$(dirname "$0")"
TODO=TODO-SM70.md
MAX_ITERS=${MAX_ITERS:-25}
: "${SRC:?задай export SRC=/path/to/sm70-attn}"
export SRC DST="$PWD"

# ⚠️ Подставь свой запуск агента (deepseek-harness поверх llama-server, отдельный INI-пресет):
AGENT_CMD=${AGENT_CMD:-'deepseek-harness --prompt-file PROMPT-sm70.md'}
# вариант со stdin: AGENT_CMD='cat PROMPT-sm70.md | my-agent-cli --stdin'

[[ $(git branch --show-current) == sm70-port ]] || { echo "Нужна ветка sm70-port (G00)"; exit 1; }

fails=0
for ((i=1; i<=MAX_ITERS; i++)); do
  [[ -f BLOCKED.md ]] && { echo "⛔ BLOCKED.md — разбери вручную, удали файл, запусти снова"; exit 2; }

  next=$(grep -nE '^- \[ \] \*\*[TG][0-9]+ \[(AGENT|HUMAN)\]' "$TODO" | head -1 || true)
  [[ -z "$next" ]] && { echo "✅ Все задачи отмечены — порт завершён"; exit 0; }

  ln=${next%%:*}
  id=$(sed -n "${ln}p" "$TODO" | grep -oE '[TG][0-9]+' | head -1)

  if [[ "$next" == *"[HUMAN]"* ]]; then
    echo "🧑 РУЧНОЙ ГЕЙТ $id — цикл остановлен. Выполни руками:"
    echo
    awk -v s="$ln" 'NR>=s { if (NR==s) {print; next} if ($0 ~ /^      /) print; else exit }' "$TODO"
    echo
    echo "Гейт зелёный → поставь [x] у $id и запусти ./ralph-sm70.sh снова."
    echo "Гейт красный → НЕ отмечай; впиши перед гейтом задачу-фикс (например T07a [AGENT])."
    exit 0
  fi

  echo "▶ итерация $i/$MAX_ITERS: $id"
  eval "$AGENT_CMD"

  if grep -qE "^- \[x\] \*\*$id \[AGENT\]" "$TODO"; then
    fails=0
    [[ -n $(git status --porcelain) ]] && { git add -A; git commit -m "sm70-port: $id (auto-commit)"; }
  else
    fails=$((fails+1))
    echo "⚠ $id не отмечена агентом (провал $fails/2)"
    if (( fails >= 2 )); then echo "Два провала подряд — стоп, смотри JOURNAL/BLOCKED"; exit 3; fi
  fi
done
echo "Лимит итераций исчерпан — запусти снова"
