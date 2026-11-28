#!/usr/bin/env bash
# usage: ./gate-cli.sh prompt.txt [CTX] [N] [single|tp2]
# пример: NGL=24 ./gate-cli.sh "$SRC/bench/prompt_46k.txt" 49152 128 single
set -euo pipefail
cd "$(dirname "$0")"; source ./sm70-test-env.sh
P=${1:?файл с промптом}; CTX=${2:-4096}; N=${3:-128}; MODE=${4:-single}
NGL=${NGL:-99}                       # single + 27B: NGL=24
[[ -x "$BIN_STOCK/llama-cli" ]] || { echo "нет build-stock — сначала G00"; exit 1; }
OUT="gates-out/$(date +%m%d-%H%M%S)"; mkdir -p "$OUT"

COMMON=(-m "$MODEL" -f "$P" -n "$N" -c "$CTX" -b "$B" -ub "$UB" -t "$T" -tb "$TB"
        -ngl "$NGL" -fa on -ctk q4_0 -ctv q4_0 --temp 0 --seed 42 --no-display-prompt)
if [[ $MODE == tp2 ]]; then
  export CUDA_VISIBLE_DEVICES=0,1
  "$BIN_PORT/llama-cli" --help 2>&1 | grep -q tensor || { echo "нет -sm tensor: Layer 7 не портирован"; exit 1; }
  COMMON+=(-sm tensor -ts 1,1)
  "$BIN_PORT/llama-cli" --help 2>&1 | grep -q -- '-fit' && COMMON+=(-fit off)
else
  export CUDA_VISIBLE_DEVICES=0; COMMON+=(-sm none)
fi

run(){ local bin=$1 tag=$2; use_bin "$bin"
  "$bin/llama-cli" "${COMMON[@]}" >"$OUT/$tag.txt" 2>"$OUT/$tag.log"; }

sm70_off; run "$BIN_STOCK" stock
sm70_off; run "$BIN_PORT"  port-off
sm70_on;  run "$BIN_PORT"  port-on
sm70_on; export LLAMA_SM70_D256_DEBUG=1; run "$BIN_PORT" port-on-dbg

echo "== rollback  stock vs port-off:"; diff "$OUT/stock.txt" "$OUT/port-off.txt" && echo PASS || echo FAIL
echo "== numerics  port-off vs port-on:"; diff "$OUT/port-off.txt" "$OUT/port-on.txt" && echo PASS || echo FAIL
echo "== engagement ACCEPT-проб:"; grep -c "ACCEPT" "$OUT/port-on-dbg.log" || echo 0
echo "артефакты: $OUT/"
