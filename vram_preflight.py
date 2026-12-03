#!/usr/bin/env python3
"""VRAM preflight estimator for FLUX.1 and SDXL LoRA fine-tuning on rented GPUs."""

import argparse
import json
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    text_encoder_gb_bf16: float
    vae_gb_bf16: float


MODEL_SPECS = {
    "flux-dev": ModelSpec("FLUX.1-dev", 12.0, 9.5, 0.35),
    "flux-schnell": ModelSpec("FLUX.1-schnell", 12.0, 9.5, 0.35),
    "sdxl": ModelSpec("SDXL 1.0", 2.6, 1.8, 0.35),
}

DTYPE_BPP = {"bf16": 2.0, "fp8": 1.05, "nf4": 0.62}
OPT_BYTES_PER_TRAINABLE = {"adamw": 8.0, "adamw8bit": 2.0, "adafactor": 4.0}


def estimate_lora_vram(
    model: str = "flux-dev",
    dtype: str = "fp8",
    resolution: int = 1024,
    batch_size: int = 1,
    rank: int = 16,
    optimizer: str = "adamw8bit",
    gradient_checkpointing: bool = True,
    cache_text_encoder: bool = True,
) -> dict:
    if model not in MODEL_SPECS:
        raise ValueError(f"Unsupported model: {model}. Choose from {sorted(MODEL_SPECS)}")
    if dtype not in DTYPE_BPP:
        raise ValueError(f"Unsupported dtype: {dtype}. Choose from {sorted(DTYPE_BPP)}")
    if optimizer not in OPT_BYTES_PER_TRAINABLE:
        raise ValueError(f"Unsupported optimizer: {optimizer}. Choose from {sorted(OPT_BYTES_PER_TRAINABLE)}")
    if resolution < 256 or resolution % 64 != 0:
        raise ValueError("resolution must be >= 256 and divisible by 64")
    if batch_size < 1 or rank < 1:
        raise ValueError("batch_size and rank must be >= 1")

    spec = MODEL_SPECS[model]
    base_weights_gb = (spec.params_b * 1e9 * DTYPE_BPP[dtype]) / (1024 ** 3)
    text_enc_gb = 0.0 if cache_text_encoder else spec.text_encoder_gb_bf16

    # Trainable LoRA parameter count scales roughly linearly with rank and model size
    lora_params = int((spec.params_b / 12.0) * 60_000_000 * (rank / 16.0))
    lora_state_gb = (lora_params * (4.0 + 4.0 + OPT_BYTES_PER_TRAINABLE[optimizer])) / (1024 ** 3)

    mp = (resolution / 1024.0) ** 2
    act_scale = 2.4 if gradient_checkpointing else 7.2
    activations_gb = act_scale * mp * batch_size * (1.0 if model.startswith("flux") else 0.55)
    overhead_gb = 1.6 + spec.vae_gb_bf16

    total_gb = round(base_weights_gb + text_enc_gb + lora_state_gb + activations_gb + overhead_gb, 2)
    tiers = [
        (24, "RTX 4090 (24 GB)"),
        (32, "RTX 5090 (32 GB)"),
        (48, "RTX 4090 48GB / L40S (48 GB)"),
        (80, "A100 80GB / H100 (80 GB)"),
    ]
    recommended = next((label for cap, label in tiers if total_gb <= cap * 0.92), "80 GB+ GPU or reduce batch/resolution")
    return {
        "model": spec.name,
        "dtype": dtype,
        "resolution": resolution,
        "batch_size": batch_size,
        "rank": rank,
        "optimizer": optimizer,
        "gradient_checkpointing": gradient_checkpointing,
        "cache_text_encoder": cache_text_encoder,
        "base_weights_gb": round(base_weights_gb, 2),
        "text_encoder_gb": round(text_enc_gb, 2),
        "lora_state_gb": round(lora_state_gb, 2),
        "activations_gb": round(activations_gb, 2),
        "estimated_vram_gb": total_gb,
        "recommended_gpu": recommended,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Estimate VRAM for FLUX.1 / SDXL LoRA fine-tuning.")
    p.add_argument("--model", choices=sorted(MODEL_SPECS), default="flux-dev")
    p.add_argument("--dtype", choices=sorted(DTYPE_BPP), default="fp8")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--optimizer", choices=sorted(OPT_BYTES_PER_TRAINABLE), default="adamw8bit")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--no-cache-te", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    res = estimate_lora_vram(
        model=args.model,
        dtype=args.dtype,
        resolution=args.resolution,
        batch_size=args.batch_size,
        rank=args.rank,
        optimizer=args.optimizer,
        gradient_checkpointing=not args.no_grad_ckpt,
        cache_text_encoder=not args.no_cache_te,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"{res['model']} ({res['dtype']}, {res['resolution']}px, bs={res['batch_size']}, r={res['rank']}, {res['optimizer']}) "
            f"-> ~{res['estimated_vram_gb']} GB VRAM | Recommended: {res['recommended_gpu']}"
        )


if __name__ == "__main__":
    main()
