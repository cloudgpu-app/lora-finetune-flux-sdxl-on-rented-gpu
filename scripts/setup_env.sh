#!/usr/bin/env bash
set -euo pipefail

# Verify CUDA driver and create an isolated venv for diffusion LoRA training.
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "nvidia-smi not found (run this script on a rented CUDA GPU instance)."
fi

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision accelerate diffusers peft bitsandbytes safetensors datasets

echo "Environment ready. Export HF_TOKEN=REPLACE_WITH_YOUR_HF_TOKEN before pulling gated checkpoints."
