#!/usr/bin/env python3
"""Build a Reinhard LAB stain reference from representative H&E patches."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-root", action="append", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--max-patches", type=int, default=400)
    parser.add_argument("--pixels-per-patch", type=int, default=20000)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260617)
    return parser.parse_args()


def reservoir_patch_paths(roots: list[Path], max_patches: int, seed: int) -> tuple[list[Path], int]:
    rng = random.Random(seed)
    sample: list[Path] = []
    seen = 0
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            if Path(dirpath).name != "patches":
                continue
            for filename in filenames:
                if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                    continue
                path = Path(dirpath) / filename
                seen += 1
                if len(sample) < max_patches:
                    sample.append(path)
                else:
                    idx = rng.randrange(seen)
                    if idx < max_patches:
                        sample[idx] = path
    sample.sort()
    return sample, seen


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    return (saturation > 10) & (value > 25) & (value < 248)


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    paths, paths_seen = reservoir_patch_paths(args.patch_root, args.max_patches, args.seed)
    if not paths:
        raise FileNotFoundError("no patch images found under --patch-root")

    sums = np.zeros(3, dtype=np.float64)
    sums_sq = np.zeros(3, dtype=np.float64)
    n_pixels = 0
    patches_used = 0
    skipped_low_tissue = 0

    for path in paths:
        rgb = load_rgb(path)
        mask = tissue_mask(rgb)
        tissue_fraction = float(mask.mean())
        if tissue_fraction < args.min_tissue_fraction:
            skipped_low_tissue += 1
            continue
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        pixels = lab[mask]
        if pixels.shape[0] > args.pixels_per_patch:
            idx = rng.choice(pixels.shape[0], size=args.pixels_per_patch, replace=False)
            pixels = pixels[idx]
        sums += pixels.sum(axis=0)
        sums_sq += np.square(pixels).sum(axis=0)
        n_pixels += int(pixels.shape[0])
        patches_used += 1

    if n_pixels == 0:
        raise RuntimeError("no tissue pixels collected; relax --min-tissue-fraction")

    mean = sums / n_pixels
    variance = np.maximum(sums_sq / n_pixels - np.square(mean), 1e-6)
    std = np.sqrt(variance)
    result = {
        "method": "reinhard_lab",
        "color_space": "OpenCV RGB2LAB uint8 scale",
        "target_mean": [float(x) for x in mean],
        "target_std": [float(x) for x in std],
        "patch_roots": [str(path) for path in args.patch_root],
        "paths_seen": int(paths_seen),
        "patches_sampled": int(len(paths)),
        "patches_used": int(patches_used),
        "skipped_low_tissue": int(skipped_low_tissue),
        "n_pixels": int(n_pixels),
        "min_tissue_fraction": float(args.min_tissue_fraction),
        "pixels_per_patch": int(args.pixels_per_patch),
        "seed": int(args.seed),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
