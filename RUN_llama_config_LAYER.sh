#!/usr/bin/env bash

# sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P
# CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb

# cd /home/user/src/00_LLM/A_prod/llama.cpp_SRC
# pwd
# sudo apt install -y libnccl2 libnccl-dev libopenblas-openmp-dev

#set -e
# ===== 3. Конфигурация CMake =====
echo ""
echo "⚙️  Конфигурация CMake для sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P... build"

# Очищаем предыдущую сборку
rm -rf build

# Создаём директорию сборки
mkdir -p build


cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_CUDA_FLAGS="-Wno-deprecated-gpu-targets" \
  -DCMAKE_CUDA_ARCHITECTURES="70-real" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_INSTALL_RPATH="/usr/local/cuda/lib64:\$ORIGIN" \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=OpenBLAS \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_NCCL=ON \
  -DGGML_CUDA_NO_PEER_COPY=OFF \
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_CUDA_NO_VMM=OFF \
  -DGGML_NATIVE=ON \
  -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF

#cmake --build build --config Release -j 12 -- -O

  # -DGGML_CUDA_NO_VMM=OFF \
  # -DGGML_CUDA_NO_PEER_COPY=OFF \
  # -DLLAMA_BUILD_UI=OFF \
  # -DLLAMA_USE_PREBUILT_UI=ON \
  # -DGGML_CUDA_NCCL=ON \
  # -DGGML_CUDA_NO_PEER_COPY=OFF \

# # Увеличить очередь CUDA команд (важно для multi-GPU)
# export CUDA_SCALE_LAUNCH_QUEUES=4x
# # Включить P2P для NVLink
# export GGML_CUDA_P2P=1
# # Принудительно использовать FP32 для cuBLAS (V100 специфика)
# export GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32
# # Unified memory (если не хватает VRAM)
# export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1

# # Запуск с поддержкой P2P, Unified Memory и принудительным FP32 для cuBLAS
# export CUDA_SCALE_LAUNCH_QUEUES=2x
# export GGML_CUDA_P2P=1
# export GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32
# export GGML_CUDA_ENABLE_UNIFIED_MEMORY=0
# export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
