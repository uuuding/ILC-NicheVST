#!/usr/bin/env python3
"""Normalize patch images to a Reinhard LAB reference while preserving layout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--reference-json", required=True, type=Path)
    parser.add_argument("--out-summary", default=None, type=Path)
    parser.add_argument("--slide-list", default=None, type=Path)
    parser.add_argument("--copy-masks", action="store_true")
    parser.add_argument("--min-tissue-fraction", type=float, default=0.05)
    parser.add_argument("--patch-glob", default="*.png")
    return parser.parse_args()


def read_slide_filter(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    values: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        first = line.split("\t")[0].split(",")[0]
        if first.lower() in {"slide_id", "slide", "patient_id"}:
            continue
        values.add(first)
    return values


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def save_rgb(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    return (saturation > 8) & (value > 20) & (value < 250)


def normalize_reinhard(rgb: np.ndarray, target_mean: np.ndarray, target_std: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    mask = tissue_mask(rgb)
    tissue_fraction = float(mask.mean())
    if not np.any(mask):
        return rgb.copy(), {
            "tissue_fraction": tissue_fraction,
            "status": "no_tissue",
        }

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    pixels = lab[mask]
    source_mean = pixels.mean(axis=0)
    source_std = np.maximum(pixels.std(axis=0), 1.0)
    normalized_lab = lab.copy()
    normalized_pixels = (pixels - source_mean) / source_std * target_std + target_mean
    normalized_lab[mask] = np.clip(normalized_pixels, 0, 255)
    normalized_rgb = cv2.cvtColor(normalized_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return normalized_rgb, {
        "tissue_fraction": tissue_fraction,
        "status": "normalized",
        "source_mean": [float(x) for x in source_mean],
        "source_std": [float(x) for x in source_std],
    }


def discover_slide_dirs(source_root: Path, slide_filter: set[str] | None = None) -> list[Path]:
    slide_dirs = sorted(path for path in source_root.iterdir() if (path / "patches").is_dir())
    if slide_filter is not None:
        slide_dirs = [path for path in slide_dirs if path.name in slide_filter]
    return slide_dirs


def main() -> int:
    args = parse_args()
    reference = json.loads(args.reference_json.read_text(encoding="utf-8"))
    target_mean = np.asarray(reference["target_mean"], dtype=np.float32)
    target_std = np.asarray(reference["target_std"], dtype=np.float32)

    slide_dirs = discover_slide_dirs(args.source_root, read_slide_filter(args.slide_list))
    if not slide_dirs:
        raise FileNotFoundError(f"no slide patch directories under {args.source_root}")
    args.out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "source_root": str(args.source_root),
        "out_root": str(args.out_root),
        "reference_json": str(args.reference_json),
        "target_mean": reference["target_mean"],
        "target_std": reference["target_std"],
        "copy_masks": bool(args.copy_masks),
        "min_tissue_fraction": float(args.min_tissue_fraction),
        "slides": {},
        "n_patches": 0,
        "n_normalized": 0,
        "n_copied_low_tissue": 0,
    }

    for slide_dir in tqdm(slide_dirs, desc="normalize:slides"):
        slide_id = slide_dir.name
        patch_paths = sorted((slide_dir / "patches").glob(args.patch_glob))
        out_patch_dir = args.out_root / slide_id / "patches"
        out_patch_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir = args.out_root / slide_id / "masks"
        if args.copy_masks and (slide_dir / "masks").is_dir():
            out_mask_dir.mkdir(parents=True, exist_ok=True)
        slide_stats = {
            "patches": 0,
            "normalized": 0,
            "copied_low_tissue": 0,
            "mean_tissue_fraction": 0.0,
        }
        tissue_sum = 0.0
        for patch_path in tqdm(patch_paths, desc=f"{slide_id}:patches", leave=False):
            rgb = load_rgb(patch_path)
            normalized, stats = normalize_reinhard(rgb, target_mean, target_std)
            tissue_fraction = float(stats["tissue_fraction"])
            if tissue_fraction < args.min_tissue_fraction:
                normalized = rgb
                slide_stats["copied_low_tissue"] += 1
                summary["n_copied_low_tissue"] = int(summary["n_copied_low_tissue"]) + 1
            else:
                slide_stats["normalized"] += 1
                summary["n_normalized"] = int(summary["n_normalized"]) + 1
            save_rgb(normalized, out_patch_dir / patch_path.name)
            if args.copy_masks:
                mask_path = slide_dir / "masks" / patch_path.name
                if mask_path.exists():
                    shutil.copy2(mask_path, out_mask_dir / mask_path.name)
            slide_stats["patches"] += 1
            summary["n_patches"] = int(summary["n_patches"]) + 1
            tissue_sum += tissue_fraction
        if slide_stats["patches"]:
            slide_stats["mean_tissue_fraction"] = float(tissue_sum / slide_stats["patches"])
        summary["slides"][slide_id] = slide_stats

    out_summary = args.out_summary or args.out_root / "reinhard_normalization_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
