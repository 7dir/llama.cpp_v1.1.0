#!/usr/bin/env bash

# sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P
# CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb

# RUN_TENSOR_sm70-attn.sh
echo RUN_TENSOR_sm70-attn.sh

set -euo pipefail

export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export CUDA_HOME=/usr/local/cuda

export TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_CUDA_ARCHITECTURES=70

LLAMACPP="/home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/build/bin"
export PATH="$PATH:$LLAMACPP"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$LLAMACPP"

# --- CUDA / 2x V100 NVLink ---
export CUDA_VISIBLE_DEVICES="0,1"

# --- sm70-attn оптимизации (КРИТИЧНО!) ---
export LLAMA_SM70_D256=1
# export LLAMA_SM70_D256=0 # TODO remove debug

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
PRESET_FILE="/home/user/src/00_LLM/A_prod/DEV_llama/llama-models_tensor_x2_DEV.ini"

# DEV

exec "$LLAMACPP/llama-server" \
  --models-preset "$PRESET_FILE" \
  --models-max 1 \
  --props --metrics


# exec "$LLAMACPP/llama-server" --help
# exit

# Вариант 1: «Максимальная скорость и кэш» (Молниеносный префилл)
# Жертвуем: Глубиной рассуждений и длинной историей диалога.
# Получаем: Префилл за доли секунды, 95%+ попаданий в кэш, модель не «тупит» из-за переполненного контекста.
# Логика: Мы жестко ограничиваем мышление и говорим серверу держать в кэше только системный промпт и инструменты, а всё остальное сдвигать.
# Флаги запуска:

# exec "$LLAMACPP/llama-server" \
#   --models-preset "$PRESET_FILE" \
#   --models-max 1 \
#   --no-reasoning-preserve \
#   --cache-reuse 256 \
#   --cache-ram 8192 \
#   -ctxcp 32 -cms 2048 \
#   --keep 4096 \
#   --no-context-shift \
#   --agent --tools all --mcp-servers-config /home/user/src/00_LLM/A_prod/DEV_llama/mcp.json \
#   --allow-unauthenticated-tools \
#   --props --metrics


  #  \
  # --log-prompts-dir /tmp/llama-prompts

# Вариант 2: «Максимальное качество рассуждений» (Для сложных агентных задач)
# Жертвуем: Скоростью префилла на длинных диалогах и частью оперативной памяти.
# Получаем: Модель может действительно «подумать» над сложной задачей, не обрываясь на полуслове.
# Логика: Мы даём большой бюджет на размышления, но всё равно запрещаем накапливать их в истории бесконечно, чтобы не убить контекстное окно.
# Флаги запуска:

# exec "$LLAMACPP/llama-server" \
#   --models-preset "$PRESET_FILE" \
#   --models-max 1 \
#   --no-reasoning-preserve \
#   --reasoning-effort xhigh \
#   --reasoning-budget 8192 \
#   --cache-reuse 512 \
#   --cache-ram 8192 \
#   --ctxcp 16 -cms 8192 \
#   --agent --tools all --mcp-servers-config mcp.json \
#   --metrics

# # OLD

# exec "$LLAMACPP/llama-server" \
#   --models-preset "$PRESET_FILE" \
#   --models-max 1 \
#   --no-reasoning-preserve \
#   --reasoning-effort medium \
#   --reasoning-budget 4096 \
#   --reasoning-budget-message "Бюджет размышлений исчерпан. Переходим к ответу." \
#   --reasoning-format deepseek \
#   --cache-reuse 256 \
#   --cache-ram 8192 \
#   -ctxcp 16 -cms 4096 \
#   --no-context-shift \
#   --agent --tools all --mcp-servers-config mcp.json \
#   --props --metrics \
#   --log-prompts-dir /tmp/llama-prompts


  # --lora "$MODELS_DIR/unsloth/Qwen3.8-27b-Terse-Coder-LoRA-q8_0.gguf" \

  # --mcp-servers-json {"mcpServers":{"searxng":{"command":"mcp-searxng","env":{"SEARXNG_URL":"http://192.168.1.10:8888"}}}} \

# === P2P / NVLink ===
# export GGML_CUDA_P2P_AR_MAX_BYTES=176M
# export GGML_CUDA_P2P_AR_NBLOCKS=80
# export GGML_CUDA_AR_P2P_MAX_BYTES=16777216

# === SplitKV3 ===
# export LLAMA_SM70_SPLITKV3_MIN_KV=2048

