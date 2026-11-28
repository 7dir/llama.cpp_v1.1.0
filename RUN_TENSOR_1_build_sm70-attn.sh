#!/usr/bin/env bash

# sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P
# CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb

echo ""
echo "⚙️  Конфигурация CMake для V100 + NVLink..."

cmake --build build-sm70 --config Release -j 12 -- -O
