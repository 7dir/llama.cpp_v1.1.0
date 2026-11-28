rm -rf build && mkdir -p build && cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-server -j12
