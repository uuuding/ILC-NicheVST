from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from infer_wsi_segmentation_cell_classifier import (
    iter_patch_coords,
    open_slide_reader,
    patch_tissue_fraction,
    read_slide_filter,
    select_patch_coords,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tile WSI files and run Cellpose to create ZheYi-style patch/mask directories: "
            "{out_root}/{slide_id}/patches/*.png and {out_root}/{slide_id}/masks/*.png. "
            "Mask pixels are 0 for background and 1..N for cell instance IDs."
        )
    )
    parser.add_argument("--manifest-tsv", required=True, type=Path, help="TSV with WSI path and slide metadata.")
    parser.add_argument("--out-root", required=True, type=Path, help="Output patchmask root.")
    parser.add_argument("--out-summary", default=None, type=Path)
    parser.add_argument("--slide-list", default=None, type=Path, help="Optional newline/TSV/CSV list of slide IDs.")
    parser.add_argument("--path-col", default="path")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--backend", choices=["auto", "kfb", "pyvips", "openslide", "vips-cli", "pil"], default="auto")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--patch-sample-mode", choices=["first", "random", "dense"], default="random")
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--max-patches-per-slide", type=int, default=100)
    parser.add_argument("--max-patch-attempts-per-slide", type=int, default=5000)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.20)
    parser.add_argument("--tissue-downsample-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu. Use CUDA_VISIBLE_DEVICES to choose a GPU.")
    parser.add_argument("--model-type", default="cyto", help="Cellpose model type, e.g. cyto, cyto2, nuclei.")
    parser.add_argument("--api", choices=["cellpose_model", "cellpose", "auto"], default="cellpose_model")
    parser.add_argument(
        "--pretrained-model",
        default=None,
        help="Optional local Cellpose model file or built-in model name, e.g. cpsam.",
    )
    parser.add_argument("--diameter", type=float, default=0.0, help="<=0 lets Cellpose estimate diameter.")
    parser.add_argument("--channels", nargs=2, type=int, default=[0, 0], metavar=("CYTO", "NUC"))
    parser.add_argument("--auto-channels", action="store_true", help="Pass channels=None to Cellpose, matching cellpose_seg.py.")
    parser.add_argument("--estimate-diameter", action="store_true", help="Explicitly call model.estimate_diameter before eval.")
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    parser.add_argument("--min-cell-area", type=int, default=8, help="Filter/relabel Cellpose instances smaller than this.")
    parser.add_argument("--exclude-edge-cells", action="store_true", help="Remove Cellpose masks touching patch edges.")
    parser.add_argument("--skip-empty-masks", action="store_true", help="Do not save patches where Cellpose finds no cells.")
    parser.add_argument("--save-overlay-dir", default=None, type=Path, help="Optional QC overlay root.")
    return parser.parse_args()


def read_manifest(args: argparse.Namespace) -> pd.DataFrame:
    manifest = pd.read_csv(args.manifest_tsv, sep="\t", dtype=str).fillna("")
    for col in [args.path_col, args.slide_col, args.patient_col]:
        if col not in manifest.columns:
            raise ValueError(f"manifest missing column {col!r}")
    slide_filter = read_slide_filter(args.slide_list)
    if slide_filter is not None:
        manifest = manifest[
            manifest[args.slide_col].isin(slide_filter)
            | manifest[args.patient_col].isin(slide_filter)
            | manifest[args.path_col].map(lambda x: Path(str(x)).name in slide_filter)
        ].copy()
    manifest = manifest.drop_duplicates(subset=[args.slide_col]).copy()
    if args.max_slides > 0:
        manifest = manifest.head(args.max_slides).copy()
    if manifest.empty:
        raise FileNotFoundError("no slides left after manifest filtering")
    return manifest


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


def load_cellpose_model(model_type: str, device: str, pretrained_model: str | None = None, api: str = "cellpose_model") -> Any:
    try:
        from cellpose import models
    except ImportError as exc:
        raise ImportError(
            "Cellpose is not installed in this environment. Install it in sthelar_encoder, "
            "for example: pip install cellpose"
        ) from exc

    gpu = resolve_cellpose_gpu(device)
    if pretrained_model is not None:
        pretrained_path = Path(pretrained_model)
        pretrained_value = str(pretrained_path) if pretrained_path.is_file() else str(pretrained_model)
        return models.CellposeModel(gpu=gpu, pretrained_model=pretrained_value)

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
            except Exception as exc:  # noqa: BLE001 - version compatibility diagnostics.
                errors.append(f"{cls_name}({kwargs}): {exc}")
    raise RuntimeError(f"could not create Cellpose model; tried common constructors: {' | '.join(errors)}")


def run_cellpose_on_patch(
    model: Any,
    patch: Image.Image,
    diameter: float,
    channels: list[int] | None,
    estimate_diameter: bool,
    flow_threshold: float,
    cellprob_threshold: float,
    min_cell_area: int,
    exclude_edge_cells: bool,
) -> np.ndarray:
    image = np.asarray(patch.convert("RGB"), dtype=np.uint8)
    diameter_value = None if diameter <= 0 else float(diameter)
    if diameter_value is None and estimate_diameter and hasattr(model, "estimate_diameter"):
        try:
            diameter_value = float(model.estimate_diameter(image))
        except Exception:
            diameter_value = 30.0
    base_kwargs: dict[str, Any] = {
        "diameter": diameter_value,
        "channels": channels,
        "flow_threshold": float(flow_threshold),
        "cellprob_threshold": float(cellprob_threshold),
        "min_size": int(min_cell_area),
    }
    eval_attempts = [
        base_kwargs,
        {key: value for key, value in base_kwargs.items() if key != "min_size"},
        {key: value for key, value in base_kwargs.items() if key not in {"min_size", "channels"}},
    ]
    errors: list[str] = []
    for kwargs in eval_attempts:
        try:
            result = model.eval(image, **kwargs)
            break
        except TypeError as exc:
            errors.append(str(exc))
    else:
        raise TypeError(f"Cellpose eval failed with common argument sets: {' | '.join(errors)}")
    masks = result[0] if isinstance(result, tuple) else result
    masks = np.asarray(masks)
    if masks.ndim > 2:
        masks = np.squeeze(masks)
    if masks.ndim != 2:
        raise ValueError(f"Cellpose returned an unexpected mask shape: {masks.shape}")
    if exclude_edge_cells and np.any(masks > 0):
        try:
            from cellpose import utils

            masks = utils.remove_edge_cells(masks)
        except Exception:
            pass
    return filter_and_relabel_mask(masks, min_cell_area=min_cell_area)


def filter_and_relabel_mask(mask: np.ndarray, min_cell_area: int) -> np.ndarray:
    mask = np.asarray(mask)
    out = np.zeros(mask.shape, dtype=np.uint16)
    ids, counts = np.unique(mask, return_counts=True)
    next_id = 1
    for instance_id, count in zip(ids.tolist(), counts.tolist()):
        if int(instance_id) == 0 or int(count) < int(min_cell_area):
            continue
        if next_id > np.iinfo(np.uint16).max:
            raise OverflowError("too many Cellpose instances for uint16 PNG mask")
        out[mask == instance_id] = next_id
        next_id += 1
    return out


def count_instances(mask: np.ndarray) -> int:
    ids = np.unique(mask)
    return int(np.sum(ids > 0))


def save_uint16_png(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint16, copy=False), mode="I;16").save(path)


def save_overlay(patch: Image.Image, mask: np.ndarray, path: Path) -> None:
    image = np.asarray(patch.convert("RGB"), dtype=np.uint8).copy()
    edge = np.zeros(mask.shape, dtype=bool)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[1:, :] |= mask[1:, :] != mask[:-1, :]
    edge &= mask > 0
    image[edge] = np.array([255, 0, 0], dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path)


def main() -> int:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.save_overlay_dir is not None:
        args.save_overlay_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args)
    model = load_cellpose_model(args.model_type, args.device, args.pretrained_model, args.api)
    out_summary = args.out_summary or args.out_root / "cellpose_patchmask_summary.json"
    processed_slides_path = args.out_root / "processed_slides.txt"

    summary: dict[str, Any] = {
        "manifest_tsv": str(args.manifest_tsv),
        "out_root": str(args.out_root),
        "backend": args.backend,
        "patch_size": int(args.patch_size),
        "stride": int(args.stride),
        "patch_sample_mode": args.patch_sample_mode,
        "max_patches_per_slide": int(args.max_patches_per_slide),
        "min_tissue_fraction": float(args.min_tissue_fraction),
        "model_type": args.model_type,
        "api": args.api,
        "pretrained_model": args.pretrained_model,
        "diameter": None if args.diameter <= 0 else float(args.diameter),
        "channels": None if args.auto_channels else list(args.channels),
        "auto_channels": bool(args.auto_channels),
        "estimate_diameter": bool(args.estimate_diameter),
        "flow_threshold": float(args.flow_threshold),
        "cellprob_threshold": float(args.cellprob_threshold),
        "min_cell_area": int(args.min_cell_area),
        "exclude_edge_cells": bool(args.exclude_edge_cells),
        "n_slides_requested": int(len(manifest)),
        "n_slides_processed": 0,
        "n_patches_saved": 0,
        "n_patches_with_cells": 0,
        "n_cells": 0,
        "slide_stats": {},
    }

    processed_slides: list[str] = []
    for slide_idx, (_, row) in enumerate(tqdm(manifest.iterrows(), total=len(manifest), desc="cellpose:slides"), start=1):
        row_dict = row.to_dict()
        slide_path = Path(str(row_dict[args.path_col]))
        slide_id = str(row_dict[args.slide_col])
        slide_dir = args.out_root / slide_id
        patch_dir = slide_dir / "patches"
        mask_dir = slide_dir / "masks"
        patch_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        slide_stats: dict[str, Any] = {
            "patches_attempted": 0,
            "patches_accepted": 0,
            "patches_saved": 0,
            "patches_with_cells": 0,
            "patch_read_errors": 0,
            "cells": 0,
        }

        reader = open_slide_reader(slide_path, args.backend)
        try:
            slide_stats["slide_width"] = int(reader.width)
            slide_stats["slide_height"] = int(reader.height)
            coords = iter_patch_coords(reader.width, reader.height, args.patch_size, args.stride)
            attempts = int(args.max_patch_attempts_per_slide)
            if args.patch_sample_mode in {"first", "dense"} and args.max_patches_per_slide > 0:
                attempts = max(attempts, args.max_patches_per_slide * 20)
            selected = select_patch_coords(coords, args.patch_sample_mode, attempts, args.seed + slide_idx)

            for patch_x, patch_y in tqdm(selected, desc=f"{slide_id}:patches", leave=False):
                if args.max_patches_per_slide > 0 and slide_stats["patches_accepted"] >= args.max_patches_per_slide:
                    break
                slide_stats["patches_attempted"] += 1
                try:
                    patch = reader.read_region(patch_x, patch_y, args.patch_size, args.patch_size)
                except Exception as exc:
                    slide_stats["patch_read_errors"] += 1
                    print(
                        f"WARNING: skip unreadable patch slide={slide_id} x={patch_x} y={patch_y}: {exc}",
                        flush=True,
                    )
                    # OpenSlide errors can latch; reopen so one corrupt tile does not poison the slide.
                    try:
                        reader.close()
                    except Exception:
                        pass
                    reader = open_slide_reader(slide_path, args.backend)
                    continue
                tissue_fraction = patch_tissue_fraction(patch, args.tissue_downsample_size)
                if tissue_fraction < float(args.min_tissue_fraction):
                    continue

                slide_stats["patches_accepted"] += 1
                mask = run_cellpose_on_patch(
                    model=model,
                    patch=patch,
                    diameter=args.diameter,
                    channels=None if args.auto_channels else list(args.channels),
                    estimate_diameter=args.estimate_diameter,
                    flow_threshold=args.flow_threshold,
                    cellprob_threshold=args.cellprob_threshold,
                    min_cell_area=args.min_cell_area,
                    exclude_edge_cells=args.exclude_edge_cells,
                )
                n_instances = count_instances(mask)
                if n_instances == 0 and args.skip_empty_masks:
                    continue

                patch_id = f"{slide_id}_x{patch_x:06d}_y{patch_y:06d}"
                patch_path = patch_dir / f"{patch_id}.png"
                mask_path = mask_dir / f"{patch_id}.png"
                patch.save(patch_path)
                save_uint16_png(mask, mask_path)
                if args.save_overlay_dir is not None:
                    save_overlay(patch, mask, args.save_overlay_dir / slide_id / f"{patch_id}_overlay.png")

                slide_stats["patches_saved"] += 1
                slide_stats["cells"] += n_instances
                if n_instances > 0:
                    slide_stats["patches_with_cells"] += 1

        finally:
            reader.close()

        processed_slides.append(slide_id)
        summary["n_slides_processed"] += 1
        summary["n_patches_saved"] += int(slide_stats["patches_saved"])
        summary["n_patches_with_cells"] += int(slide_stats["patches_with_cells"])
        summary["n_cells"] += int(slide_stats["cells"])
        summary["slide_stats"][slide_id] = slide_stats

    processed_slides_path.write_text("\n".join(processed_slides) + "\n", encoding="utf-8")
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
