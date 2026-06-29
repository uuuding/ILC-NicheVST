#!/usr/bin/env python3
"""Classify patch-mask cells with patch-level L-channel normalization and Fib/Epi weights."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


CELL9_NON_DEAD = [
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
    "Specialized",
    "Melanocyte",
]


def discover_inference_root() -> Path:
    root = Path(__file__).resolve().parent
    if (root / "base_classifier/infer_patchmask_cell_classifier.py").is_file():
        return root
    raise FileNotFoundError("Cannot locate packaged Cell9 inference support code")


ST_ROOT = discover_inference_root()
sys.path.insert(0, str(ST_ROOT))
SPEC = importlib.util.spec_from_file_location(
    "base_patchmask_classifier",
    ST_ROOT / "base_classifier/infer_patchmask_cell_classifier.py",
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Cannot import base patchmask classifier")
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)

from sthelar_he_cell_encoder.sthelar_fine_labels import (  # noqa: E402
    STHELAR_COARSE5_CELL_TYPES,
    STHELAR_FINE_CELL_TYPES,
    aggregate_fine_probabilities_to_coarse5,
)


def parse_weight(text: str) -> tuple[str, float]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Expected CELL_TYPE=WEIGHT")
    key, value = text.split("=", 1)
    key = key.strip()
    if key not in STHELAR_FINE_CELL_TYPES:
        raise argparse.ArgumentTypeError(f"Unknown Cell9 type: {key}")
    return key, float(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--classifier-checkpoint", required=True)
    parser.add_argument("--out-tsv", required=True)
    parser.add_argument("--out-summary", default=None)
    parser.add_argument("--slide-list", default=None)
    parser.add_argument("--patch-glob", default="*.png")
    parser.add_argument("--min-cell-area", type=int, default=12)
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--max-patches-per-slide", type=int, default=0)
    parser.add_argument("--max-cells-per-slide", type=int, default=0)
    parser.add_argument("--max-cells-per-patch", type=int, default=0)
    parser.add_argument("--patch-sample-mode", choices=["first", "random", "dense"], default="dense")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--metadata-tsv", default=None)
    parser.add_argument("--metadata-join-col", default="slide_id")
    parser.add_argument("--metadata-columns", nargs="*", default=None)
    parser.add_argument("--reinhard-reference-json", required=True, type=Path)
    parser.add_argument("--cell9-weight", action="append", default=[], type=parse_weight)
    return parser.parse_args()


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    return (saturation > 8) & (value > 20) & (value < 250)


def reinhard_l_only(image: Image.Image, target_mean: np.ndarray, target_std: np.ndarray) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    mask = tissue_mask(rgb)
    if not np.any(mask):
        return image.convert("RGB")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    pixels = lab[mask]
    source_mean = pixels.mean(axis=0)
    source_std = np.maximum(pixels.std(axis=0), 1.0)
    out = lab.copy()
    out[mask, 0] = (pixels[:, 0] - source_mean[0]) / source_std[0] * target_std[0] + target_mean[0]
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), mode="RGB")


def build_weights(cell_types: list[str], pairs: list[tuple[str, float]]) -> np.ndarray:
    weights = np.ones(len(cell_types), dtype=np.float64)
    index = {cell_type: idx for idx, cell_type in enumerate(cell_types)}
    for cell_type, weight in pairs:
        weights[index[cell_type]] = float(weight)
    return weights


def adjust_probabilities(prob_vec: np.ndarray, cell_types: list[str], weights: np.ndarray) -> np.ndarray:
    out = np.asarray(prob_vec, dtype=np.float64).copy()
    if "Dead" not in cell_types:
        weighted = np.maximum(out, 0.0) * weights
        return weighted / max(float(weighted.sum()), 1e-12)
    dead_idx = cell_types.index("Dead")
    dead_prob = float(np.clip(out[dead_idx], 0.0, 1.0))
    non_dead_idx = [idx for idx, cell_type in enumerate(cell_types) if cell_type != "Dead"]
    weighted = np.maximum(out[non_dead_idx], 0.0) * weights[non_dead_idx]
    weighted = weighted / max(float(weighted.sum()), 1e-12) * (1.0 - dead_prob)
    out[non_dead_idx] = weighted
    out[dead_idx] = dead_prob
    return out


def classify_components_weighted(
    image: Image.Image,
    components: list[dict[str, float | int]],
    classifier: object,
    checkpoint: dict[str, object],
    device: object,
    batch_size: int,
    weights: np.ndarray,
) -> list[dict[str, float | str]]:
    import torch

    from sthelar_he_cell_encoder.dataset import build_cell_transform, crop_center_with_padding

    if not components:
        return []
    cell_types = list(checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))
    crop_size = int(checkpoint.get("crop_size", 128))
    image_size = int(checkpoint.get("image_size", crop_size))
    augment_mode = str(checkpoint.get("augment_mode", "light"))
    normalize_mode = str(checkpoint.get("normalize_mode", "sthelar"))
    head_mode = str(checkpoint.get("head_mode", "softmax"))
    transform = build_cell_transform(
        image_size=image_size,
        train=False,
        augment_mode=augment_mode,
        normalize_mode=normalize_mode,
    )

    rows: list[dict[str, float | str]] = []
    for start in range(0, len(components), batch_size):
        chunk = components[start : start + batch_size]
        crops = [
            transform(
                crop_center_with_padding(
                    image=image,
                    center_x=float(component["center_x"]),
                    center_y=float(component["center_y"]),
                    crop_size=crop_size,
                )
            )
            for component in chunk
        ]
        batch = torch.stack(crops, dim=0).to(device)
        with torch.no_grad():
            logits = classifier(batch)
            if head_mode == "one_vs_rest":
                probs = torch.sigmoid(logits).cpu().numpy()
            elif head_mode == "softmax":
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            else:
                raise ValueError(f"unsupported classifier head_mode={head_mode!r}")

        adjusted_probs = np.vstack([adjust_probabilities(prob_vec, cell_types, weights) for prob_vec in probs])
        pred = adjusted_probs.argmax(axis=1)
        for component, prob_vec, pred_idx in zip(chunk, adjusted_probs, pred):
            fine_probabilities = {cell_type: float(prob_vec[idx]) for idx, cell_type in enumerate(cell_types)}
            coarse_probabilities = aggregate_fine_probabilities_to_coarse5(fine_probabilities)
            coarse_values = np.array(
                [coarse_probabilities[f"coarse5_{cell_type}"] for cell_type in STHELAR_COARSE5_CELL_TYPES],
                dtype=np.float32,
            )
            coarse_pred_idx = int(coarse_values.argmax())
            row: dict[str, float | str] = {
                **component,
                "pred_type": cell_types[int(pred_idx)],
                "pred_confidence": float(prob_vec[int(pred_idx)]),
                "coarse5_pred_type": STHELAR_COARSE5_CELL_TYPES[coarse_pred_idx],
                "coarse5_pred_confidence": float(coarse_values[coarse_pred_idx]),
            }
            for idx, cell_type in enumerate(cell_types):
                row[f"prob_{cell_type}"] = float(prob_vec[idx])
                row[f"onehot_{cell_type}"] = int(idx == int(pred_idx))
            row.update(coarse_probabilities)
            for idx, cell_type in enumerate(STHELAR_COARSE5_CELL_TYPES):
                row[f"coarse5_onehot_{cell_type}"] = int(idx == int(coarse_pred_idx))
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    root_dir = Path(args.root_dir)
    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_summary = Path(args.out_summary) if args.out_summary else out_tsv.with_name(f"{out_tsv.stem}_summary.json")

    import torch

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    classifier, checkpoint = base.load_classifier(args.classifier_checkpoint, device)
    cell_types = list(checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))
    weights = build_weights(cell_types, args.cell9_weight)

    reference = json.loads(args.reinhard_reference_json.read_text(encoding="utf-8"))
    target_mean = np.asarray(reference["target_mean"], dtype=np.float32)
    target_std = np.asarray(reference["target_std"], dtype=np.float32)

    metadata, metadata_fields = base.load_metadata(args)
    slide_dirs = base.discover_slides(root_dir, base.read_slide_list(args.slide_list), args.max_slides)

    fieldnames = [
        "level",
        "slide_id",
        "patient_id",
        "image",
        "patch_id",
        "patch_path",
        "mask_path",
        "cell_id",
        "candidate_id",
        "instance_id",
        "image_width",
        "image_height",
        "patch_x",
        "patch_y",
        "center_x",
        "center_y",
        "hires_x",
        "hires_y",
        "bbox_x0",
        "bbox_y0",
        "bbox_x1",
        "bbox_y1",
        "global_bbox_x0",
        "global_bbox_y0",
        "global_bbox_x1",
        "global_bbox_y1",
        "cell_area_px",
        *metadata_fields,
        "pred_type",
        "pred_confidence",
        "coarse5_pred_type",
        "coarse5_pred_confidence",
        *[f"prob_{cell_type}" for cell_type in cell_types],
        *[f"onehot_{cell_type}" for cell_type in cell_types],
        *[f"coarse5_{cell_type}" for cell_type in STHELAR_COARSE5_CELL_TYPES],
        *[f"coarse5_onehot_{cell_type}" for cell_type in STHELAR_COARSE5_CELL_TYPES],
    ]

    summary: dict[str, object] = {
        "root_dir": str(root_dir),
        "classifier_checkpoint": str(args.classifier_checkpoint),
        "out_tsv": str(out_tsv),
        "n_slides_requested": len(slide_dirs),
        "n_slides_processed": 0,
        "n_patches_processed": 0,
        "n_cells_written": 0,
        "min_cell_area": int(args.min_cell_area),
        "max_patches_per_slide": int(args.max_patches_per_slide),
        "max_cells_per_slide": int(args.max_cells_per_slide),
        "patch_sample_mode": args.patch_sample_mode,
        "preprocess": "reinhard_l_only",
        "reinhard_reference_json": str(args.reinhard_reference_json),
        "cell9_weights": {cell_type: float(weights[idx]) for idx, cell_type in enumerate(cell_types)},
        "slide_stats": {},
    }

    with out_tsv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for slide_idx, slide_dir in enumerate(tqdm(slide_dirs, desc="patchmask:slides"), start=1):
            slide_id = slide_dir.name
            all_pairs = base.list_patch_mask_pairs(slide_dir, args.patch_glob)
            pairs = base.select_pairs(
                pairs=all_pairs,
                max_patches=args.max_patches_per_slide,
                mode=args.patch_sample_mode,
                seed=args.seed + slide_idx,
                min_cell_area=args.min_cell_area,
            )
            slide_stats = Counter({"patches_available": len(all_pairs)})
            candidate_counter = 0
            metadata_row = metadata.get(slide_id, {})
            for patch_path, mask_path in tqdm(pairs, desc=f"{slide_id}:patches", leave=False):
                if args.max_cells_per_slide > 0 and candidate_counter >= args.max_cells_per_slide:
                    break
                patch_x, patch_y = base.parse_patch_xy(patch_path, slide_id)
                raw_image = Image.open(patch_path).convert("RGB")
                image = reinhard_l_only(raw_image, target_mean, target_std)
                mask = np.array(Image.open(mask_path))
                components = base.components_from_instance_mask(mask, args.min_cell_area, args.max_cells_per_patch)
                if args.max_cells_per_slide > 0:
                    remaining = args.max_cells_per_slide - candidate_counter
                    components = components[:remaining]
                if not components:
                    slide_stats["patches_empty"] += 1
                    continue
                rows = classify_components_weighted(
                    image=image,
                    components=components,
                    classifier=classifier,
                    checkpoint=checkpoint,
                    device=device,
                    batch_size=args.batch_size,
                    weights=weights,
                )
                patch_id = patch_path.stem
                for row in rows:
                    candidate_counter += 1
                    global_center_x = patch_x + float(row["center_x"])
                    global_center_y = patch_y + float(row["center_y"])
                    cell_id = f"{slide_id}__x{patch_x:06d}_y{patch_y:06d}__c{int(row['instance_id']):04d}"
                    writer.writerow(
                        {
                            "level": "cell_candidate",
                            "slide_id": slide_id,
                            "patient_id": slide_id,
                            "image": patch_path.name,
                            "patch_id": patch_id,
                            "patch_path": str(patch_path),
                            "mask_path": str(mask_path),
                            "cell_id": cell_id,
                            "candidate_id": candidate_counter,
                            "image_width": image.width,
                            "image_height": image.height,
                            "patch_x": patch_x,
                            "patch_y": patch_y,
                            "hires_x": global_center_x,
                            "hires_y": global_center_y,
                            "global_bbox_x0": patch_x + float(row["bbox_x0"]),
                            "global_bbox_y0": patch_y + float(row["bbox_y0"]),
                            "global_bbox_x1": patch_x + float(row["bbox_x1"]),
                            "global_bbox_y1": patch_y + float(row["bbox_y1"]),
                            **metadata_row,
                            **row,
                        }
                    )
                slide_stats["patches_processed"] += 1
                slide_stats["cells_written"] += len(rows)

            summary["n_slides_processed"] = int(summary["n_slides_processed"]) + 1
            summary["n_patches_processed"] = int(summary["n_patches_processed"]) + int(slide_stats["patches_processed"])
            summary["n_cells_written"] = int(summary["n_cells_written"]) + int(slide_stats["cells_written"])
            summary["slide_stats"][slide_id] = dict(slide_stats)

    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
