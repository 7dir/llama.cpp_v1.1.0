#!/usr/bin/env bash

# sm_70 Volta Tesla V100 16gb x2 NVLink(v2) SlimSaS x8x8 PCIe v3 P2P
# CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb

# RUN_TENSOR_sm70-attn.sh

curl -s http://192.168.1.18:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B",
    "messages": [
      {"role": "user", "content": "Привет! Напиши кто ты и что умеешь."}
    ],
    "max_tokens": 512
  }' | jq .
