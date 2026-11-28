#!/usr/bin/env bash
# usage: MODE=sm70|stock GPUS=single|tp2 NP=1 CTX=8192 SPEC=1 KVU=0 PORT=8091 NGL=24 ./run-port-server.sh
set -euo pipefail
cd "$(dirname "$0")"; source ./sm70-test-env.sh
MODE=${MODE:-sm70}; GPUS=${GPUS:-single}; NP=${NP:-1}; CTX=${CTX:-8192}
SPEC=${SPEC:-1}; KVU=${KVU:-0}; PORT=${PORT:-8091}; NGL=${NGL:-99}
[[ $MODE == stock ]] && sm70_off || sm70_on
use_bin "$BIN_PORT"
ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" -c "$CTX" -np "$NP"
  -b "$B" -ub "$UB" -t "$T" -tb "$TB" -ngl "$NGL" -fa on -ctk q4_0 -ctv q4_0
  --no-context-shift --no-cache-prompt --metrics --slots --props)
[[ $SPEC == 1 ]] && ARGS+=(--spec-type draft-mtp --spec-draft-model "$DRAFT" --spec-draft-n-max 3)
[[ $KVU == 1 ]] && ARGS+=(--kv-unified)
if [[ $GPUS == tp2 ]]; then export CUDA_VISIBLE_DEVICES=0,1; ARGS+=(-sm tensor -ts 1,1 -fit off)
else export CUDA_VISIBLE_DEVICES=0; ARGS+=(-sm none); fi
echo "MODE=$MODE GPUS=$GPUS NP=$NP CTX=$CTX SPEC=$SPEC KVU=$KVU PORT=$PORT NGL=$NGL"
exec "$BIN_PORT/llama-server" "${ARGS[@]}"
