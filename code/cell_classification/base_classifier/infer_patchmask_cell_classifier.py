from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from sthelar_he_cell_encoder.sthelar_fine_labels import (
    STHELAR_COARSE5_CELL_TYPES,
    STHELAR_FINE_CELL_TYPES,
    aggregate_fine_probabilities_to_coarse5,
)


PATCH_COORD_RE = re.compile(r"^(?P<slide>.+)_x(?P<x>\d+)_y(?P<y>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify cells from precomputed 512-patch instance masks. Expected layout: "
            "{root}/{slide_id}/patches/*.png and {root}/{slide_id}/masks/*.png."
        )
    )
    parser.add_argument("--root-dir", required=True, help="Patch/mask root directory.")
    parser.add_argument("--classifier-checkpoint", default=None, help="Trained STHELAR cell classifier checkpoint.")
    parser.add_argument("--out-tsv", required=True)
    parser.add_argument("--out-summary", default=None)
    parser.add_argument("--slide-list", default=None, help="Optional newline/TSV/CSV list of slide IDs in the first column.")
    parser.add_argument("--patch-glob", default="*.png")
    parser.add_argument("--min-cell-area", type=int, default=12)
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--max-patches-per-slide", type=int, default=0)
    parser.add_argument("--max-cells-per-slide", type=int, default=0)
    parser.add_argument("--max-cells-per-patch", type=int, default=0)
    parser.add_argument("--patch-sample-mode", choices=["first", "random", "dense"], default="first")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-classify", action="store_true", help="Only export geometry columns; skip classifier inference.")
    parser.add_argument("--metadata-tsv", default=None, help="Optional slide-level metadata TSV.")
    parser.add_argument("--metadata-join-col", default="slide_id")
    parser.add_argument(
        "--metadata-columns",
        nargs="*",
        default=None,
        help="Metadata columns to append. Default: append all non-join columns.",
    )
    return parser.parse_args()


def read_slide_list(path: str | None) -> list[str] | None:
    if path is None:
        return None
    slides: list[str] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first = line.split("\t")[0].split(",")[0]
            if first.lower() in {"slide_id", "slide", "case_id", "patient_id"}:
                continue
            slides.append(first)
    return slides


def load_metadata(args: argparse.Namespace) -> tuple[dict[str, dict[str, str]], list[str]]:
    if not args.metadata_tsv:
        return {}, []
    meta = pd.read_csv(args.metadata_tsv, sep="\t", dtype=str).fillna("")
    join_col = args.metadata_join_col
    if join_col not in meta.columns:
        raise ValueError(f"metadata missing join column: {join_col}")
    if args.metadata_columns is None:
        cols = [col for col in meta.columns if col != join_col]
    else:
        missing = [col for col in args.metadata_columns if col not in meta.columns]
        if missing:
            raise ValueError(f"metadata missing requested columns: {missing}")
        cols = list(args.metadata_columns)
    meta = meta.drop_duplicates(subset=[join_col])
    records = {
        str(row[join_col]): {f"metadata_{col}": str(row[col]) for col in cols}
        for _, row in meta.iterrows()
    }
    return records, [f"metadata_{col}" for col in cols]


def discover_slides(root_dir: Path, slide_list: list[str] | None, max_slides: int) -> list[Path]:
    if slide_list is None:
        slide_dirs = sorted(path for path in root_dir.iterdir() if (path / "patches").is_dir() and (path / "masks").is_dir())
    else:
        slide_dirs = [root_dir / slide_id for slide_id in slide_list]
        missing = [path.name for path in slide_dirs if not (path / "patches").is_dir() or not (path / "masks").is_dir()]
        if missing:
            raise FileNotFoundError(f"missing slide patch/mask dirs for: {missing[:10]}")
    if max_slides > 0:
        slide_dirs = slide_dirs[:max_slides]
    if not slide_dirs:
        raise FileNotFoundError(f"no slide directories found under {root_dir}")
    return slide_dirs


def parse_patch_xy(path: Path, slide_id: str) -> tuple[int, int]:
    match = PATCH_COORD_RE.match(path.stem)
    if match is None:
        raise ValueError(f"patch filename does not contain _xNNN_yNNN coordinates: {path.name}")
    if match.group("slide") != slide_id:
        # Some processed cohorts may alter slide directory names. Coordinates are still valid.
        pass
    return int(match.group("x")), int(match.group("y"))


def list_patch_mask_pairs(slide_dir: Path, patch_glob: str) -> list[tuple[Path, Path]]:
    patch_dir = slide_dir / "patches"
    mask_dir = slide_dir / "masks"
    patches = {path.name: path for path in patch_dir.glob(patch_glob)}
    masks = {path.name: path for path in mask_dir.glob(patch_glob)}
    common = sorted(set(patches).intersection(masks))
    if not common:
        raise FileNotFoundError(f"no matching patch/mask PNGs for {slide_dir}")
    return [(patches[name], masks[name]) for name in common]


def mask_instance_count(mask_path: Path, min_cell_area: int) -> int:
    mask = np.array(Image.open(mask_path))
    ids, counts = np.unique(mask, return_counts=True)
    return int(np.sum((ids > 0) & (counts >= min_cell_area)))


def select_pairs(
    pairs: list[tuple[Path, Path]],
    max_patches: int,
    mode: str,
    seed: int,
    min_cell_area: int,
) -> list[tuple[Path, Path]]:
    if max_patches <= 0 or len(pairs) <= max_patches:
        return pairs
    if mode == "first":
        return pairs[:max_patches]
    if mode == "random":
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(pairs), size=max_patches, replace=False).tolist())
        return [pairs[idx] for idx in indices]
    scored = [(mask_instance_count(mask_path, min_cell_area), patch_path, mask_path) for patch_path, mask_path in pairs]
    scored.sort(key=lambda row: (row[0], row[1].name), reverse=True)
    return [(patch_path, mask_path) for _, patch_path, mask_path in scored[:max_patches]]


def components_from_instance_mask(
    mask: np.ndarray,
    min_cell_area: int,
    max_cells_per_patch: int,
) -> list[dict[str, float | int]]:
    ys_all, xs_all = np.nonzero(mask)
    if ys_all.size == 0:
        return []
    ids_all = mask[ys_all, xs_all].astype(np.int64, copy=False)
    components: list[dict[str, float | int]] = []
    for instance_id in np.unique(ids_all):
        cell_mask = ids_all == instance_id
        area = int(cell_mask.sum())
        if area < min_cell_area:
            continue
        xs = xs_all[cell_mask]
        ys = ys_all[cell_mask]
        components.append(
            {
                "instance_id": int(instance_id),
                "center_x": float(xs.mean()),
                "center_y": float(ys.mean()),
                "bbox_x0": int(xs.min()),
                "bbox_y0": int(ys.min()),
                "bbox_x1": int(xs.max() + 1),
                "bbox_y1": int(ys.max() + 1),
                "cell_area_px": area,
            }
        )
    components.sort(key=lambda row: (int(row["cell_area_px"]), int(row["instance_id"])), reverse=True)
    if max_cells_per_patch > 0:
        components = components[:max_cells_per_patch]
    return components


def load_classifier(checkpoint_path: str, device: object) -> tuple[object, dict[str, object]]:
    import torch

    from sthelar_he_cell_encoder.models import build_patch_model

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone = str(checkpoint.get("backbone", "resnet18"))
    cell_types = list(checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))
    model = build_patch_model(backbone, out_dim=len(cell_types), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def classify_components(
    image: Image.Image,
    components: list[dict[str, float | int]],
    classifier: object,
    checkpoint: dict[str, object],
    device: object,
    batch_size: int,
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

        pred = probs.argmax(axis=1)
        for component, prob_vec, pred_idx in zip(chunk, probs, pred):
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


def geometry_rows(components: list[dict[str, float | int]]) -> list[dict[str, float | int]]:
    return [dict(component) for component in components]


def main() -> None:
    args = parse_args()
    root_dir = Path(args.root_dir)
    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_summary = Path(args.out_summary) if args.out_summary else out_tsv.with_name(f"{out_tsv.stem}_summary.json")

    device = None
    classifier = None
    checkpoint: dict[str, object] = {}
    cell_types = list(STHELAR_FINE_CELL_TYPES)
    if not args.no_classify:
        import torch

        if args.classifier_checkpoint is None:
            raise ValueError("--classifier-checkpoint is required unless --no-classify is set")
        device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        if device_name == "auto":
            device_name = "cpu"
        device = torch.device(device_name)
        classifier, checkpoint = load_classifier(args.classifier_checkpoint, device)
        cell_types = list(checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))

    metadata, metadata_fields = load_metadata(args)
    slide_dirs = discover_slides(root_dir, read_slide_list(args.slide_list), args.max_slides)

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
    ]
    if not args.no_classify:
        fieldnames.extend(
            [
                "pred_type",
                "pred_confidence",
                "coarse5_pred_type",
                "coarse5_pred_confidence",
                *[f"prob_{cell_type}" for cell_type in cell_types],
                *[f"onehot_{cell_type}" for cell_type in cell_types],
                *[f"coarse5_{cell_type}" for cell_type in STHELAR_COARSE5_CELL_TYPES],
                *[f"coarse5_onehot_{cell_type}" for cell_type in STHELAR_COARSE5_CELL_TYPES],
            ]
        )

    summary: dict[str, object] = {
        "root_dir": str(root_dir),
        "classifier_checkpoint": str(args.classifier_checkpoint) if args.classifier_checkpoint else None,
        "out_tsv": str(out_tsv),
        "n_slides_requested": len(slide_dirs),
        "n_slides_processed": 0,
        "n_patches_processed": 0,
        "n_cells_written": 0,
        "min_cell_area": int(args.min_cell_area),
        "max_patches_per_slide": int(args.max_patches_per_slide),
        "max_cells_per_slide": int(args.max_cells_per_slide),
        "patch_sample_mode": args.patch_sample_mode,
        "slide_stats": {},
    }

    with out_tsv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()

        for slide_idx, slide_dir in enumerate(tqdm(slide_dirs, desc="patchmask:slides"), start=1):
            slide_id = slide_dir.name
            all_pairs = list_patch_mask_pairs(slide_dir, args.patch_glob)
            pairs = select_pairs(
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
                patch_x, patch_y = parse_patch_xy(patch_path, slide_id)
                image = Image.open(patch_path).convert("RGB")
                mask = np.array(Image.open(mask_path))
                components = components_from_instance_mask(mask, args.min_cell_area, args.max_cells_per_patch)
                if args.max_cells_per_slide > 0:
                    remaining = args.max_cells_per_slide - candidate_counter
                    components = components[:remaining]
                if not components:
                    slide_stats["patches_empty"] += 1
                    continue

                if args.no_classify:
                    rows = geometry_rows(components)
                else:
                    assert classifier is not None
                    rows = classify_components(
                        image=image,
                        components=components,
                        classifier=classifier,
                        checkpoint=checkpoint,
                        device=device,
                        batch_size=args.batch_size,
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
