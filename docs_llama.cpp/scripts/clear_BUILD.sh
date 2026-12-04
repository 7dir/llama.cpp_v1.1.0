#cd /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git/

echo set work dir
#exit 0
echo rm build
rm -rf build
mkdir -p build

export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export CUDA_HOME=/usr/local/cuda

export TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_CUDA_ARCHITECTURES=70

echo CONFIGURE
cmake -B build \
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
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DLLAMA_USE_PREBUILT_UI=ON

# -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=ON

echo BUILD
cmake --build build --config Release -j12 2>&1 | tee build_log.txt
