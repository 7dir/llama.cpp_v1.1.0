#!/usr/bin/env bash

# sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P
# CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb

# RUN_TENSOR_sm70-attn.sh
echo RUN_TENSOR_sm70-attn.sh

set -euo pipefail


LLAMACPP="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/build/bin"
export PATH="$PATH:$LLAMACPP"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$LLAMACPP"

# --- CUDA / 2x V100 NVLink ---
export CUDA_VISIBLE_DEVICES="0,1"

# --- sm70-attn оптимизации (КРИТИЧНО!) ---
export LLAMA_SM70_D256=1
export LLAMA_SM70_D256_DECODE=1
export LLAMA_SM70_D256_DEC_Q4=1
export LLAMA_SM70_D256_Q8_DIRECT=0
export LLAMA_SM70_D256_Q4_DIRECT=0

export LLAMA_SM70_D256_DEBUG=0
export NCCL_DEBUG=INFO

export GGML_CUDA_P2P=1

# DENSE
export LLAMA_SM70_SKINNY=1
# MOE
# export LLAMA_SM70_SKINNY=0

# --- router / server ---
export LLAMA_ARG_MODELS_MAX=1
export LLAMA_ARG_HOST="0.0.0.0"
export LLAMA_ARG_PORT="8080"
export LLAMA_ARG_THREADS=6
export LLAMA_ARG_THREADS_BATCH=6
export LLAMA_ARG_LOG_VERBOSITY=3
#export GGML_LOG_LEVEL=2
#export LLAMA_LOG_LEVEL=2

MODELS_DIR="/home/user/.lmstudio/models"
PRESET_FILE="/home/user/src/00_LLM/A_prod/DEV_llama/llama-models_layer_x2.ini"

exec "$LLAMACPP/llama-server" \
  --models-preset "$PRESET_FILE" \
  --models-max 1 \
  --props --metrics

