#!/usr/bin/env python3
"""Extract tissue-containing WSI patches without running segmentation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from wsi_readers import open_slide_reader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-tsv", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--out-summary", default=None, type=Path)
    parser.add_argument("--slide-list", default=None, type=Path)
    parser.add_argument("--path-col", default="path")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--backend", choices=["auto", "openslide", "pil", "kfb"], default="auto")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--patch-sample-mode", choices=["first", "random", "dense"], default="dense")
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--max-patches-per-slide", type=int, default=0)
    parser.add_argument("--max-patch-attempts-per-slide", type=int, default=0)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.20)
    parser.add_argument("--tissue-downsample-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--skip-existing-slide", action="store_true")
    parser.add_argument("--sep", default="\t")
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


def read_manifest(args: argparse.Namespace) -> pd.DataFrame:
    manifest = pd.read_csv(args.manifest_tsv, sep=args.sep, dtype=str).fillna("")
    for col in [args.path_col, args.slide_col, args.patient_col]:
        if col not in manifest.columns:
            raise ValueError(f"manifest missing column {col!r}")
    slide_filter = read_slide_filter(args.slide_list)
    if slide_filter is not None:
        manifest = manifest[
            manifest[args.slide_col].isin(slide_filter)
            | manifest[args.patient_col].isin(slide_filter)
            | manifest[args.path_col].map(lambda value: Path(str(value)).name in slide_filter)
        ].copy()
    manifest = manifest.drop_duplicates(subset=[args.slide_col]).reset_index(drop=True)
    if args.max_slides > 0:
        manifest = manifest.head(args.max_slides).copy()
    if manifest.empty:
        raise FileNotFoundError("no slides left after manifest filtering")
    return manifest


def iter_patch_coords(width: int, height: int, patch_size: int, stride: int) -> list[tuple[int, int]]:
    xs = list(range(0, max(1, width - patch_size + 1), stride))
    ys = list(range(0, max(1, height - patch_size + 1), stride))
    if xs[-1] != max(0, width - patch_size):
        xs.append(max(0, width - patch_size))
    if ys[-1] != max(0, height - patch_size):
        ys.append(max(0, height - patch_size))
    return [(x, y) for y in ys for x in xs]


def select_patch_coords(
    coords: list[tuple[int, int]],
    mode: str,
    max_attempts: int,
    seed: int,
) -> list[tuple[int, int]]:
    if mode in {"first", "dense"}:
        return coords if max_attempts <= 0 else coords[:max_attempts]
    rng = random.Random(seed)
    coords = list(coords)
    rng.shuffle(coords)
    return coords if max_attempts <= 0 else coords[:max_attempts]


def tissue_fraction(image: Image.Image, downsample_size: int) -> float:
    small = image.resize((downsample_size, downsample_size), resample=Image.Resampling.BILINEAR)
    rgb = np.asarray(small.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    tissue = ((saturation > 0.05) & (value < 0.93) & (value > 0.08)) | (value < 0.78)
    return float(tissue.mean())


def main() -> int:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(args)

    summary: dict[str, object] = {
        "manifest_tsv": str(args.manifest_tsv),
        "slide_list": str(args.slide_list) if args.slide_list else None,
        "out_root": str(args.out_root),
        "backend": args.backend,
        "patch_size": int(args.patch_size),
        "stride": int(args.stride),
        "patch_sample_mode": args.patch_sample_mode,
        "max_patches_per_slide": int(args.max_patches_per_slide),
        "max_patch_attempts_per_slide": int(args.max_patch_attempts_per_slide),
        "min_tissue_fraction": float(args.min_tissue_fraction),
        "n_slides_requested": int(len(manifest)),
        "n_slides_processed": 0,
        "n_patches_saved": 0,
        "slide_stats": {},
    }

    for slide_idx, row in enumerate(tqdm(list(manifest.itertuples(index=False)), desc="extract:slides"), start=1):
        row_dict = row._asdict()
        slide_id = str(row_dict[args.slide_col])
        slide_path = Path(str(row_dict[args.path_col]))
        slide_dir = args.out_root / slide_id
        patch_dir = slide_dir / "patches"
        patch_manifest = slide_dir / "patch_manifest.tsv"
        if args.skip_existing_slide and patch_manifest.exists() and patch_manifest.stat().st_size > 0:
            existing = sum(1 for _ in patch_dir.glob("*.png")) if patch_dir.is_dir() else 0
            summary["n_slides_processed"] = int(summary["n_slides_processed"]) + 1
            summary["n_patches_saved"] = int(summary["n_patches_saved"]) + existing
            summary["slide_stats"][slide_id] = {"status": "skipped_existing", "patches_saved": existing}
            continue
        patch_dir.mkdir(parents=True, exist_ok=True)

        stats: dict[str, object] = {
            "path": str(slide_path),
            "patches_attempted": 0,
            "patches_accepted": 0,
            "patches_saved": 0,
            "patch_read_errors": 0,
        }
        rows: list[dict[str, object]] = []
        reader = open_slide_reader(slide_path, args.backend)
        try:
            stats["slide_width"] = int(reader.width)
            stats["slide_height"] = int(reader.height)
            coords = iter_patch_coords(reader.width, reader.height, args.patch_size, args.stride)
            attempts = int(args.max_patch_attempts_per_slide)
            if args.patch_sample_mode in {"first", "dense"} and args.max_patches_per_slide > 0:
                attempts = max(attempts, args.max_patches_per_slide * 20)
            selected = select_patch_coords(coords, args.patch_sample_mode, attempts, args.seed + slide_idx)
            for patch_x, patch_y in tqdm(selected, desc=f"{slide_id}:patches", leave=False):
                if args.max_patches_per_slide > 0 and int(stats["patches_accepted"]) >= args.max_patches_per_slide:
                    break
                stats["patches_attempted"] = int(stats["patches_attempted"]) + 1
                try:
                    patch = reader.read_region(patch_x, patch_y, args.patch_size, args.patch_size)
                except Exception as exc:  # noqa: BLE001
                    stats["patch_read_errors"] = int(stats["patch_read_errors"]) + 1
                    print(f"WARNING: skip unreadable patch slide={slide_id} x={patch_x} y={patch_y}: {exc}", flush=True)
                    try:
                        reader.close()
                    except Exception:
                        pass
                    reader = open_slide_reader(slide_path, args.backend)
                    continue
                frac = tissue_fraction(patch, args.tissue_downsample_size)
                if frac < float(args.min_tissue_fraction):
                    continue
                stats["patches_accepted"] = int(stats["patches_accepted"]) + 1
                patch_id = f"{slide_id}_x{patch_x:06d}_y{patch_y:06d}"
                patch_path = patch_dir / f"{patch_id}.png"
                patch.save(patch_path)
                stats["patches_saved"] = int(stats["patches_saved"]) + 1
                rows.append(
                    {
                        "slide_id": slide_id,
                        "patch_id": patch_id,
                        "patch_path": str(patch_path),
                        "patch_x": int(patch_x),
                        "patch_y": int(patch_y),
                        "tissue_fraction": frac,
                    }
                )
                patch.close()
        finally:
            reader.close()

        pd.DataFrame(rows).to_csv(patch_manifest, sep="\t", index=False)
        summary["n_slides_processed"] = int(summary["n_slides_processed"]) + 1
        summary["n_patches_saved"] = int(summary["n_patches_saved"]) + int(stats["patches_saved"])
        summary["slide_stats"][slide_id] = stats

    out_summary = args.out_summary or args.out_root / "extract_wsi_tissue_patches_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
