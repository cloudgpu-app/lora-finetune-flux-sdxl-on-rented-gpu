# FLUX.1 & SDXL LoRA Fine-Tuning Starter on Rented GPUs

[![CI](https://github.com/cloudgpu-app/lora-finetune-flux-sdxl-on-rented-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/cloudgpu-app/lora-finetune-flux-sdxl-on-rented-gpu/actions/workflows/ci.yml)

Estimate VRAM requirements, validate image/caption datasets, and bootstrap reproducible **FLUX.1-dev** and **SDXL** LoRA fine-tuning runs on dedicated rented CUDA GPUs.

- Rent dedicated GPUs for LoRA fine-tuning: [cloudgpu.app/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Popular card tiers: [RTX 4090 (24 GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=github&utm_medium=github&utm_campaign=v4) · [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=github&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/rent-l40s?utm_source=github&utm_medium=github&utm_campaign=v4)
- Billing & live availability: per-minute billing (1-minute minimum, stops when destroyed) — see current pricing on [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) and live stock on [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
- Also planning LLM LoRA / QLoRA / full fine-tuning? Check exact memory requirements across 100 open-weight models in the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (e.g. [Llama 3.3 70B](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=github&utm_medium=github&utm_campaign=v4), [Qwen3 32B](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Quickstart

### 1. Estimate VRAM before renting a card (runs locally on CPU)

```bash
python3 vram_preflight.py --model flux-dev --dtype fp8 --resolution 1024 --batch-size 1 --rank 16
python3 vram_preflight.py --model flux-dev --dtype bf16 --resolution 1024 --batch-size 2 --rank 32 --no-cache-te
python3 vram_preflight.py --model sdxl --dtype bf16 --resolution 1024 --batch-size 2 --rank 32
```

### 2. Validate your image + `.txt` caption dataset locally

Catch missing or empty `.txt` caption files before paying for GPU minutes:

```bash
python3 scripts/validate_dataset.py ./my_dataset
```

### 3. Reference profiles

| Profile | Model | Precision | Typical GPU Tier |
|---|---|---|---|
| [`configs/flux_lora_24gb.toml`](configs/flux_lora_24gb.toml) | FLUX.1-dev | `fp8` + cached text encoders | 24 GB (`RTX 4090`) |
| [`configs/flux_lora_48gb.toml`](configs/flux_lora_48gb.toml) | FLUX.1-dev | `bf16` (`bs=2`, `r=32`) | 48 GB (`RTX 4090 48GB` / `L40S`) |
| [`configs/sdxl_lora_24gb.toml`](configs/sdxl_lora_24gb.toml) | SDXL 1.0 | `bf16` (`bs=2`, `r=32`) | 24 GB (`RTX 4090` / `RTX 3090`) |

### 4. Bootstrap the CUDA environment on your rented GPU

```bash
bash scripts/setup_env.sh
export HF_TOKEN=REPLACE_WITH_YOUR_HF_TOKEN
```

## Troubleshooting Common Failures

- **`bitsandbytes` / CUDA mismatch on Windows or non-CUDA setups**: running on a Linux CUDA GPU instance avoids local ROCm / Windows wheel conflicts.
- **OOM during text encoding**: set `cache_text_encoder_outputs = true` and `cache_latents_to_disk = true` so T5-XXL / CLIP do not stay resident alongside the DiT backbone.
- **Remember to destroy the instance** after downloading your `.safetensors` LoRA checkpoint — per-minute billing stops when the instance is destroyed.

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```

## Disclosure

Maintained by the CloudGPU team. All tokens in configs and scripts are placeholders; never commit secrets.

## License

MIT. See [LICENSE](LICENSE).
