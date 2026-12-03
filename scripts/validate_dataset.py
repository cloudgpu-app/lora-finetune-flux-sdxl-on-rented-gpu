#!/usr/bin/env python3
"""Validate image + .txt caption pairs before launching a FLUX/SDXL LoRA training run."""

import argparse
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def validate_dataset(dataset_dir: Path) -> dict:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    images = sorted(p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    missing_captions = []
    empty_captions = []
    valid_pairs = 0

    for img in images:
        cap = img.with_suffix(".txt")
        if not cap.exists():
            missing_captions.append(img.name)
            continue
        text = cap.read_text(encoding="utf-8").strip()
        if not text:
            empty_captions.append(cap.name)
            continue
        valid_pairs += 1

    return {
        "total_images": len(images),
        "valid_pairs": valid_pairs,
        "missing_captions": missing_captions,
        "empty_captions": empty_captions,
        "ok": len(images) > 0 and not missing_captions and not empty_captions,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Check LoRA image/caption dataset pairs.")
    p.add_argument("dataset_dir", type=Path)
    args = p.parse_args()
    report = validate_dataset(args.dataset_dir)
    print(report)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
