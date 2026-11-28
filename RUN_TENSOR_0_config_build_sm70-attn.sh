#!/usr/bin/env bash

# sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P
# CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb

# sudo apt install -y libnccl2 libnccl-dev libopenblas-openmp-dev

#set -e
# ===== 3. Конфигурация CMake =====
echo ""
echo "⚙️  Конфигурация CMake для V100 + NVLink..."

# (./TENSOR_config_build_sm70-attn.sh) 2>&1 | tee build_full_UI.log

# Очищаем предыдущую сборку
rm -rf build-sm70

# Создаём директорию сборки
mkdir -p build-sm70

cmake -B build-sm70 \
  -DCMAKE_CUDA_FLAGS="-Wno-deprecated-gpu-targets" \
  -DCMAKE_CUDA_ARCHITECTURES="70-real" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_INSTALL_RPATH="/usr/local/cuda/lib64:\$ORIGIN" \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_NCCL=ON \
  -DGGML_CUDA_NO_VMM=OFF \
  -DGGML_CUDA_NO_PEER_COPY=OFF \
  -DGGML_CUDA_FA_QUANTS=all \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_NATIVE=ON \
  -DGGML_OPENMP=ON \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=OpenBLAS \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=ON \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF

#cmake --build build-sm70 --config Release -j 12 -- -O

  # -DLLAMA_BUILD_UI=OFF \
  # -DLLAMA_BUILD_WEBUI=OFF \
  # -DLLAMA_USE_PREBUILT_UI=OFF \
