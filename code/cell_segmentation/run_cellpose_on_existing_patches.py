#!/usr/bin/env python3
"""Run Cellpose on an existing {slide}/patches directory tree."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--out-summary", default=None, type=Path)
    parser.add_argument("--slide-list", default=None, type=Path)
    parser.add_argument("--patch-glob", default="*.png")
    parser.add_argument("--max-patches-per-slide", type=int, default=0)
    parser.add_argument("--patch-sample-mode", choices=["first", "random", "dense"], default="dense")
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-type", default="cyto")
    parser.add_argument("--api", choices=["cellpose_model", "cellpose", "auto"], default="cellpose_model")
    parser.add_argument("--pretrained-model", default=None)
    parser.add_argument("--diameter", type=float, default=0.0)
    parser.add_argument("--channels", nargs=2, type=int, default=[0, 0], metavar=("CYTO", "NUC"))
    parser.add_argument("--auto-channels", action="store_true")
    parser.add_argument(
        "--seg-preprocess",
        choices=["none", "lab_clahe", "hematoxylin", "hematoxylin_clahe", "hematoxylin_inverted_clahe"],
        default="none",
        help="Preprocess image for Cellpose only. Copied patches remain unchanged for downstream Cell9 classification.",
    )
    parser.add_argument("--seg-clahe-clip-limit", type=float, default=2.0)
    parser.add_argument("--seg-clahe-tile-size", type=int, default=8)
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    parser.add_argument("--min-cell-area", type=int, default=8)
    parser.add_argument(
        "--max-cell-area",
        type=int,
        default=0,
        help="Drop Cellpose instances larger than this pixel area. <=0 disables the upper bound.",
    )
    parser.add_argument("--exclude-edge-cells", action="store_true")
    parser.add_argument("--copy-patches", action="store_true")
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


def discover_slides(source_root: Path, slide_filter: set[str] | None) -> list[Path]:
    slide_dirs = sorted(path for path in source_root.iterdir() if (path / "patches").is_dir())
    if slide_filter is not None:
        slide_dirs = [path for path in slide_dirs if path.name in slide_filter]
    if not slide_dirs:
        raise FileNotFoundError(f"no slide patch directories under {source_root}")
    return slide_dirs


def select_patches(paths: list[Path], max_patches: int, mode: str, seed: int) -> list[Path]:
    if max_patches <= 0 or len(paths) <= max_patches:
        return paths
    if mode == "first":
        return paths[:max_patches]
    if mode == "random":
        rng = random.Random(seed)
        return sorted(rng.sample(paths, max_patches))
    return paths[:max_patches]


def resolve_cellpose_gpu(device: str) -> bool:
    if device == "cpu":
        return False
    if device.startswith("cuda"):
        return True
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def clahe_gray(gray: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
    import cv2

    tile_size = max(2, int(tile_size))
    gray = np.asarray(gray, dtype=np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_size, tile_size))
    return clahe.apply(gray)


def lab_clahe_rgb(rgb: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe_gray(lab[:, :, 0], clip_limit, tile_size)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def hematoxylin_od_gray(rgb: np.ndarray) -> np.ndarray:
    """Approximate hematoxylin optical-density projection for H&E nuclei."""

    rgb_float = (rgb.astype(np.float32) + 1.0) / 255.0
    od = -np.log(np.clip(rgb_float, 1e-6, 1.0))
    h_vec = np.asarray([0.650, 0.704, 0.286], dtype=np.float32)
    h_vec = h_vec / np.linalg.norm(h_vec)
    h = od @ h_vec
    tissue = np.any(od > 0.08, axis=2)
    values = h[tissue] if np.any(tissue) else h.reshape(-1)
    lo, hi = np.percentile(values, [1.0, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(h.min()), float(h.max())
    if hi <= lo:
        return np.zeros(h.shape, dtype=np.uint8)
    gray = (np.clip((h - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    return gray


def preprocess_for_cellpose(
    rgb: np.ndarray,
    mode: str,
    clip_limit: float,
    tile_size: int,
) -> np.ndarray:
    if mode == "none":
        return rgb
    if mode == "lab_clahe":
        return lab_clahe_rgb(rgb, clip_limit, tile_size)
    if mode in {"hematoxylin", "hematoxylin_clahe", "hematoxylin_inverted_clahe"}:
        gray = hematoxylin_od_gray(rgb)
        if mode in {"hematoxylin_clahe", "hematoxylin_inverted_clahe"}:
            gray = clahe_gray(gray, clip_limit, tile_size)
        if mode == "hematoxylin_inverted_clahe":
            gray = 255 - gray
        return np.repeat(gray[:, :, None], 3, axis=2)
    raise ValueError(f"unsupported seg_preprocess mode: {mode}")


def load_cellpose_model(model_type: str, device: str, pretrained_model: str | None = None, api: str = "cellpose_model") -> Any:
    from cellpose import models

    gpu = resolve_cellpose_gpu(device)
    if pretrained_model is not None:
        value = str(pretrained_model)
        if Path(value).is_file():
            value = str(Path(value))
        return models.CellposeModel(gpu=gpu, pretrained_model=value)
    errors: list[str] = []
    if api == "cellpose_model":
        cls_order = ["CellposeModel"]
    elif api == "cellpose":
        cls_order = ["Cellpose"]
    else:
        cls_order = ["CellposeModel", "Cellpose"]
    for cls_name in cls_order:
        cls = getattr(models, cls_name, None)
        if cls is None:
            continue
        for kwargs in [{"gpu": gpu, "model_type": model_type}, {"gpu": gpu, "pretrained_model": model_type}]:
            try:
                return cls(**kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{cls_name}({kwargs}): {exc}")
    raise RuntimeError(f"could not create Cellpose model: {' | '.join(errors)}")


def filter_and_relabel_mask(mask: np.ndarray, min_cell_area: int, max_cell_area: int = 0) -> np.ndarray:
    mask = np.asarray(mask)
    out = np.zeros(mask.shape, dtype=np.uint16)
    ids, counts = np.unique(mask, return_counts=True)
    next_id = 1
    for instance_id, count in zip(ids.tolist(), counts.tolist()):
        if int(instance_id) == 0 or int(count) < int(min_cell_area):
            continue
        if int(max_cell_area) > 0 and int(count) > int(max_cell_area):
            continue
        if next_id > np.iinfo(np.uint16).max:
            raise OverflowError("too many Cellpose instances for uint16 PNG mask")
        out[mask == instance_id] = next_id
        next_id += 1
    return out


def run_cellpose_on_patch(
    model: Any,
    patch: Image.Image,
    diameter: float,
    channels: list[int] | None,
    flow_threshold: float,
    cellprob_threshold: float,
    min_cell_area: int,
    max_cell_area: int,
    exclude_edge_cells: bool,
    seg_preprocess: str,
    seg_clahe_clip_limit: float,
    seg_clahe_tile_size: int,
) -> np.ndarray:
    image = np.asarray(patch.convert("RGB"), dtype=np.uint8)
    image = preprocess_for_cellpose(
        image,
        mode=seg_preprocess,
        clip_limit=seg_clahe_clip_limit,
        tile_size=seg_clahe_tile_size,
    )
    diameter_value = None if diameter <= 0 else float(diameter)
    kwargs: dict[str, Any] = {
        "diameter": diameter_value,
        "channels": channels,
        "flow_threshold": float(flow_threshold),
        "cellprob_threshold": float(cellprob_threshold),
        "min_size": int(min_cell_area),
    }
    attempts = [
        kwargs,
        {key: value for key, value in kwargs.items() if key != "min_size"},
        {key: value for key, value in kwargs.items() if key not in {"min_size", "channels"}},
    ]
    errors: list[str] = []
    for attempt in attempts:
        try:
            result = model.eval(image, **attempt)
            break
        except TypeError as exc:
            errors.append(str(exc))
    else:
        raise TypeError(f"Cellpose eval failed: {' | '.join(errors)}")
    masks = result[0] if isinstance(result, tuple) else result
    masks = np.asarray(masks)
    if masks.ndim > 2:
        masks = np.squeeze(masks)
    if masks.ndim != 2:
        raise ValueError(f"unexpected mask shape: {masks.shape}")
    if exclude_edge_cells and np.any(masks > 0):
        try:
            from cellpose import utils

            masks = utils.remove_edge_cells(masks)
        except Exception:
            pass
    return filter_and_relabel_mask(masks, min_cell_area, max_cell_area)


def count_instances(mask: np.ndarray) -> int:
    ids = np.unique(mask)
    return int(np.sum(ids > 0))


def save_uint16_png(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint16, copy=False), mode="I;16").save(path)


def main() -> int:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    model = load_cellpose_model(args.model_type, args.device, args.pretrained_model, args.api)
    slide_dirs = discover_slides(args.source_root, read_slide_filter(args.slide_list))
    summary: dict[str, object] = {
        "source_root": str(args.source_root),
        "out_root": str(args.out_root),
        "model_type": args.model_type,
        "api": args.api,
        "pretrained_model": args.pretrained_model,
        "diameter": None if args.diameter <= 0 else float(args.diameter),
        "channels": None if args.auto_channels else list(args.channels),
        "seg_preprocess": args.seg_preprocess,
        "seg_clahe_clip_limit": float(args.seg_clahe_clip_limit),
        "seg_clahe_tile_size": int(args.seg_clahe_tile_size),
        "flow_threshold": float(args.flow_threshold),
        "cellprob_threshold": float(args.cellprob_threshold),
        "min_cell_area": int(args.min_cell_area),
        "max_cell_area": int(args.max_cell_area),
        "n_slides_processed": 0,
        "n_patches_processed": 0,
        "n_patches_with_cells": 0,
        "n_cells": 0,
        "slide_stats": {},
    }
    for slide_idx, slide_dir in enumerate(tqdm(slide_dirs, desc="cellpose:slides"), start=1):
        slide_id = slide_dir.name
        patch_paths = sorted((slide_dir / "patches").glob(args.patch_glob))
        patch_paths = select_patches(
            patch_paths,
            args.max_patches_per_slide,
            args.patch_sample_mode,
            args.seed + slide_idx,
        )
        out_patch_dir = args.out_root / slide_id / "patches"
        out_mask_dir = args.out_root / slide_id / "masks"
        out_patch_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)
        slide_stats = {
            "patches_available": len(patch_paths),
            "patches_processed": 0,
            "patches_with_cells": 0,
            "cells": 0,
        }
        for patch_path in tqdm(patch_paths, desc=f"{slide_id}:patches", leave=False):
            patch = Image.open(patch_path).convert("RGB")
            try:
                mask = run_cellpose_on_patch(
                    model=model,
                    patch=patch,
                    diameter=args.diameter,
                    channels=None if args.auto_channels else list(args.channels),
                    flow_threshold=args.flow_threshold,
                    cellprob_threshold=args.cellprob_threshold,
                    min_cell_area=args.min_cell_area,
                    max_cell_area=args.max_cell_area,
                    exclude_edge_cells=args.exclude_edge_cells,
                    seg_preprocess=args.seg_preprocess,
                    seg_clahe_clip_limit=args.seg_clahe_clip_limit,
                    seg_clahe_tile_size=args.seg_clahe_tile_size,
                )
            finally:
                patch.close()
            n_instances = count_instances(mask)
            if args.copy_patches:
                shutil.copy2(patch_path, out_patch_dir / patch_path.name)
            else:
                if not (out_patch_dir / patch_path.name).exists():
                    shutil.copy2(patch_path, out_patch_dir / patch_path.name)
            save_uint16_png(mask, out_mask_dir / patch_path.name)
            slide_stats["patches_processed"] += 1
            slide_stats["cells"] += n_instances
            if n_instances > 0:
                slide_stats["patches_with_cells"] += 1
        summary["n_slides_processed"] = int(summary["n_slides_processed"]) + 1
        summary["n_patches_processed"] = int(summary["n_patches_processed"]) + slide_stats["patches_processed"]
        summary["n_patches_with_cells"] = int(summary["n_patches_with_cells"]) + slide_stats["patches_with_cells"]
        summary["n_cells"] = int(summary["n_cells"]) + slide_stats["cells"]
        summary["slide_stats"][slide_id] = slide_stats

    out_summary = args.out_summary or args.out_root / "cellpose_existing_patches_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
