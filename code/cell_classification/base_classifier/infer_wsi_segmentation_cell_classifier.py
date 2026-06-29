from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

from sthelar_he_cell_encoder.dataset import build_cell_transform, crop_center_with_padding, normalization_stats
from sthelar_he_cell_encoder.models import build_patch_model, build_segmentation_model
from sthelar_he_cell_encoder.sthelar_fine_labels import (
    STHELAR_COARSE5_CELL_TYPES,
    STHELAR_FINE_CELL_TYPES,
    aggregate_fine_probabilities_to_coarse5,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tile WSI files, run a STHELAR binary/aux U-Net segmenter, classify detected "
            "cell candidates with a cell9 encoder, and export a graph-ready cell table."
        )
    )
    parser.add_argument("--manifest-tsv", required=True, type=Path, help="TSV with at least path, slide_id, patient_id.")
    parser.add_argument("--out-tsv", required=True, type=Path)
    parser.add_argument("--out-summary", default=None, type=Path)
    parser.add_argument("--seg-checkpoint", required=True, type=Path)
    parser.add_argument("--classifier-checkpoint", required=True, type=Path)
    parser.add_argument("--slide-list", default=None, type=Path, help="Optional newline/TSV/CSV list of slide IDs.")
    parser.add_argument("--path-col", default="path")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--metadata-columns", nargs="*", default=None, help="Default: all manifest columns except path.")
    parser.add_argument("--backend", choices=["auto", "kfb", "pyvips", "openslide", "vips-cli", "pil"], default="auto")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--patch-sample-mode", choices=["first", "random", "dense"], default="random")
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--max-patches-per-slide", type=int, default=200)
    parser.add_argument("--max-patch-attempts-per-slide", type=int, default=10000)
    parser.add_argument("--max-cells-per-slide", type=int, default=0)
    parser.add_argument("--max-candidates-per-patch", type=int, default=0)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.20)
    parser.add_argument("--tissue-downsample-size", type=int, default=128)
    parser.add_argument("--seg-threshold", type=float, default=None)
    parser.add_argument("--min-area", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-patch-dir", default=None, type=Path)
    parser.add_argument("--save-mask-dir", default=None, type=Path)
    return parser.parse_args()


def read_slide_filter(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    values: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first = line.split("\t")[0].split(",")[0]
            if first.lower() in {"slide_id", "slide", "patient_id", "file_name"}:
                continue
            values.add(first)
    return values


def read_manifest(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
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
    if args.max_slides > 0:
        manifest = manifest.drop_duplicates(subset=[args.slide_col]).head(args.max_slides).copy()
    if manifest.empty:
        raise FileNotFoundError("no slides left after manifest filtering")
    if args.metadata_columns is None:
        metadata_cols = [col for col in manifest.columns if col != args.path_col]
    else:
        missing = [col for col in args.metadata_columns if col not in manifest.columns]
        if missing:
            raise ValueError(f"manifest missing requested metadata columns: {missing}")
        metadata_cols = list(args.metadata_columns)
    return manifest, metadata_cols


class SlideReader:
    width: int
    height: int

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        raise NotImplementedError

    def close(self) -> None:
        pass


class PyVipsSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        import pyvips  # type: ignore

        self._pyvips = pyvips
        self.path = path
        try:
            self.image = pyvips.Image.new_from_file(f"{path}[level=0]", access="random")
        except Exception:
            self.image = pyvips.Image.new_from_file(str(path), access="random")
        if self.image.bands > 3:
            self.image = self.image.extract_band(0, n=3)
        if self.image.bands == 1:
            self.image = self.image.bandjoin([self.image, self.image])
        if self.image.format != "uchar":
            self.image = self.image.cast("uchar")
        self.width = int(self.image.width)
        self.height = int(self.image.height)

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        crop_w = min(width, max(0, self.width - x))
        crop_h = min(height, max(0, self.height - y))
        patch = Image.new("RGB", (width, height), (255, 255, 255))
        if crop_w <= 0 or crop_h <= 0:
            return patch
        region = self.image.crop(int(x), int(y), int(crop_w), int(crop_h))
        if region.bands > 3:
            region = region.extract_band(0, n=3)
        if region.bands == 1:
            region = region.bandjoin([region, region])
        if region.format != "uchar":
            region = region.cast("uchar")
        arr = np.ndarray(
            buffer=region.write_to_memory(),
            dtype=np.uint8,
            shape=(region.height, region.width, region.bands),
        )
        patch.paste(Image.fromarray(arr[:, :, :3], mode="RGB"), (0, 0))
        return patch


class OpenSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        import openslide  # type: ignore

        self.slide = openslide.OpenSlide(str(path))
        self.width, self.height = map(int, self.slide.dimensions)

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        return self.slide.read_region((int(x), int(y)), 0, (int(width), int(height))).convert("RGB")

    def close(self) -> None:
        self.slide.close()


class KfbSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        from kfbreader import KFBSlide  # type: ignore

        self.slide = KFBSlide(str(path))
        self.width, self.height = map(int, self.slide.level_dimensions[0])

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        crop_w = min(width, max(0, self.width - x))
        crop_h = min(height, max(0, self.height - y))
        patch = Image.new("RGB", (width, height), (255, 255, 255))
        if crop_w <= 0 or crop_h <= 0:
            return patch
        region = self.slide.read_region((int(x), int(y)), 0, (int(crop_w), int(crop_h)))
        if isinstance(region, Image.Image):
            image = region.convert("RGB")
        else:
            image = Image.fromarray(np.asarray(region)).convert("RGB")
        patch.paste(image, (0, 0))
        return patch

    def close(self) -> None:
        self.slide.close()


class VipsCliSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        if shutil.which("vips") is None or shutil.which("vipsheader") is None:
            raise RuntimeError("vips/vipsheader command is not available")
        self.path = path
        source = f"{path}[level=0]"
        self.width = int(subprocess.check_output(["vipsheader", "-f", "width", source], text=True).strip())
        self.height = int(subprocess.check_output(["vipsheader", "-f", "height", source], text=True).strip())

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        crop_w = min(width, max(0, self.width - x))
        crop_h = min(height, max(0, self.height - y))
        patch = Image.new("RGB", (width, height), (255, 255, 255))
        if crop_w <= 0 or crop_h <= 0:
            return patch
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                ["vips", "crop", f"{self.path}[level=0]", str(tmp_path), str(int(x)), str(int(y)), str(crop_w), str(crop_h)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            patch.paste(Image.open(tmp_path).convert("RGB"), (0, 0))
            return patch
        finally:
            tmp_path.unlink(missing_ok=True)


class PilSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        self.image = Image.open(path).convert("RGB")
        self.width = int(self.image.width)
        self.height = int(self.image.height)

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        patch = Image.new("RGB", (width, height), (255, 255, 255))
        crop = self.image.crop((x, y, min(x + width, self.width), min(y + height, self.height)))
        patch.paste(crop, (0, 0))
        return patch

    def close(self) -> None:
        self.image.close()


def open_slide_reader(path: Path, backend: str) -> SlideReader:
    errors: list[str] = []
    if backend == "auto":
        candidates = ["kfb", "pyvips", "openslide", "vips-cli", "pil"] if path.suffix.lower() == ".kfb" else [
            "pyvips",
            "openslide",
            "vips-cli",
            "pil",
        ]
    else:
        candidates = [backend]
    for candidate in candidates:
        try:
            if candidate == "kfb":
                return KfbSlideReader(path)
            if candidate == "pyvips":
                return PyVipsSlideReader(path)
            if candidate == "openslide":
                return OpenSlideReader(path)
            if candidate == "vips-cli":
                return VipsCliSlideReader(path)
            if candidate == "pil":
                return PilSlideReader(path)
        except Exception as exc:  # noqa: BLE001 - collect backend diagnostics for server setup.
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError(f"could not open slide {path}; tried {candidates}; errors: {' | '.join(errors)}")


def patch_tissue_fraction(image: Image.Image, downsample_size: int) -> float:
    small = image.resize((downsample_size, downsample_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small.convert("RGB"), dtype=np.float32) / 255.0
    maxc = arr.max(axis=2)
    minc = arr.min(axis=2)
    saturation = (maxc - minc) / np.maximum(maxc, 1e-6)
    brightness = arr.mean(axis=2)
    tissue = ((saturation > 0.05) & (brightness < 0.93)) | (brightness < 0.78)
    return float(tissue.mean())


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
    if mode == "first" or mode == "dense":
        return coords if max_attempts <= 0 else coords[:max_attempts]
    rng = np.random.default_rng(seed)
    indices = np.arange(len(coords))
    rng.shuffle(indices)
    if max_attempts > 0:
        indices = indices[:max_attempts]
    return [coords[int(idx)] for idx in indices]


def preprocess_segmentation_image(image: Image.Image, image_size: int, normalize_mode: str) -> torch.Tensor:
    mean, std = normalization_stats(normalize_mode)
    resized = TF.resize(image.convert("RGB"), [image_size, image_size], interpolation=InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, mean=mean, std=std)


def components_from_probability(
    prob: np.ndarray,
    threshold: float,
    min_area: int,
    orig_width: int,
    orig_height: int,
    max_candidates: int,
) -> list[dict[str, float | int]]:
    mask = prob >= float(threshold)
    labels, n_labels = ndi.label(mask)
    scale_x = float(orig_width) / float(prob.shape[1])
    scale_y = float(orig_height) / float(prob.shape[0])
    components: list[dict[str, float | int]] = []
    for label_id in range(1, n_labels + 1):
        ys, xs = np.where(labels == label_id)
        area = int(xs.size)
        if area < min_area:
            continue
        score = float(prob[ys, xs].mean())
        components.append(
            {
                "instance_id": int(label_id),
                "center_x": float(xs.mean() * scale_x),
                "center_y": float(ys.mean() * scale_y),
                "bbox_x0": float(xs.min() * scale_x),
                "bbox_y0": float(ys.min() * scale_y),
                "bbox_x1": float((xs.max() + 1) * scale_x),
                "bbox_y1": float((ys.max() + 1) * scale_y),
                "cell_area_px": float(area),
                "seg_score_mean": score,
            }
        )
    components.sort(key=lambda row: (float(row["seg_score_mean"]), float(row["cell_area_px"])), reverse=True)
    if max_candidates > 0:
        components = components[:max_candidates]
    return components


def load_segmenter(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any], float]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_name = str(checkpoint.get("model_name", "light_unet"))
    base_channels = int(checkpoint.get("base_channels", 32))
    model = build_segmentation_model(model_name, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    threshold = float(checkpoint.get("threshold", 0.5))
    return model, checkpoint, threshold


def load_classifier(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone = str(checkpoint.get("backbone", "resnet18"))
    cell_types = list(checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))
    model = build_patch_model(backbone, out_dim=len(cell_types), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def segment_patch(
    patch: Image.Image,
    segmenter: torch.nn.Module,
    seg_checkpoint: dict[str, Any],
    threshold: float,
    min_area: int,
    max_candidates: int,
    device: torch.device,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    image_size = int(seg_checkpoint.get("image_size", 256))
    normalize_mode = str(seg_checkpoint.get("normalize_mode", "sthelar"))
    tensor = preprocess_segmentation_image(patch, image_size, normalize_mode).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = segmenter(tensor)
        mask_logits = logits[:, 0:1]
        prob = torch.sigmoid(mask_logits)[0, 0].cpu().numpy()
    components = components_from_probability(
        prob=prob,
        threshold=threshold,
        min_area=min_area,
        orig_width=patch.width,
        orig_height=patch.height,
        max_candidates=max_candidates,
    )
    return prob, components


def classify_components(
    patch: Image.Image,
    components: list[dict[str, float | int]],
    classifier: torch.nn.Module,
    checkpoint: dict[str, Any],
    device: torch.device,
    batch_size: int,
) -> list[dict[str, float | str | int]]:
    if not components:
        return []
    cell_types = list(checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))
    crop_size = int(checkpoint.get("crop_size", 128))
    image_size = int(checkpoint.get("image_size", crop_size))
    augment_mode = str(checkpoint.get("augment_mode", "light"))
    normalize_mode = str(checkpoint.get("normalize_mode", "sthelar"))
    head_mode = str(checkpoint.get("head_mode", "softmax"))
    transform = build_cell_transform(image_size=image_size, train=False, augment_mode=augment_mode, normalize_mode=normalize_mode)

    rows: list[dict[str, float | str | int]] = []
    for start in range(0, len(components), batch_size):
        chunk = components[start : start + batch_size]
        crops = [
            transform(
                crop_center_with_padding(
                    image=patch,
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
        for component, prob_vec, pred_idx in zip(chunk, probs, pred, strict=False):
            fine_probabilities = {cell_type: float(prob_vec[idx]) for idx, cell_type in enumerate(cell_types)}
            coarse_probabilities = aggregate_fine_probabilities_to_coarse5(fine_probabilities)
            coarse_values = np.array(
                [coarse_probabilities[f"coarse5_{cell_type}"] for cell_type in STHELAR_COARSE5_CELL_TYPES],
                dtype=np.float32,
            )
            coarse_pred_idx = int(coarse_values.argmax())
            row: dict[str, float | str | int] = {
                **component,
                "pred_type": cell_types[int(pred_idx)],
                "pred_confidence": float(prob_vec[int(pred_idx)]),
                "coarse5_pred_type": STHELAR_COARSE5_CELL_TYPES[coarse_pred_idx],
                "coarse5_pred_confidence": float(coarse_values[coarse_pred_idx]),
            }
            for idx, cell_type in enumerate(cell_types):
                row[f"prob_{cell_type}"] = float(prob_vec[idx])
            row.update(coarse_probabilities)
            rows.append(row)
    return rows


def write_optional_patch(path: Path | None, slide_id: str, patch_id: str, patch: Image.Image) -> str:
    if path is None:
        return ""
    out = path / slide_id / f"{patch_id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    patch.save(out)
    return str(out)


def write_optional_mask(path: Path | None, slide_id: str, patch_id: str, prob: np.ndarray, threshold: float, size: tuple[int, int]) -> str:
    if path is None:
        return ""
    out = path / slide_id / f"{patch_id}_mask.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    mask = (prob >= threshold).astype(np.uint8) * 255
    Image.fromarray(mask, mode="L").resize(size, resample=Image.Resampling.NEAREST).save(out)
    return str(out)


def main() -> int:
    args = parse_args()
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    if args.save_patch_dir:
        args.save_patch_dir.mkdir(parents=True, exist_ok=True)
    if args.save_mask_dir:
        args.save_mask_dir.mkdir(parents=True, exist_ok=True)

    manifest, metadata_cols = read_manifest(args)
    device = torch.device(args.device)
    segmenter, seg_checkpoint, default_threshold = load_segmenter(args.seg_checkpoint, device)
    threshold = float(args.seg_threshold if args.seg_threshold is not None else default_threshold)
    classifier, classifier_checkpoint = load_classifier(args.classifier_checkpoint, device)
    cell_types = list(classifier_checkpoint.get("cell_types", STHELAR_FINE_CELL_TYPES))

    metadata_fields = [f"metadata_{col}" for col in metadata_cols if col not in {args.slide_col, args.patient_col}]
    fieldnames = [
        "level",
        "slide_id",
        "patient_id",
        "wsi_path",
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
        "seg_score_mean",
        "tissue_fraction",
        *metadata_fields,
        "pred_type",
        "pred_confidence",
        "coarse5_pred_type",
        "coarse5_pred_confidence",
        *[f"prob_{cell_type}" for cell_type in cell_types],
        *[f"coarse5_{cell_type}" for cell_type in STHELAR_COARSE5_CELL_TYPES],
    ]

    summary: dict[str, Any] = {
        "manifest_tsv": str(args.manifest_tsv),
        "out_tsv": str(args.out_tsv),
        "seg_checkpoint": str(args.seg_checkpoint),
        "classifier_checkpoint": str(args.classifier_checkpoint),
        "backend": args.backend,
        "threshold": threshold,
        "patch_size": int(args.patch_size),
        "stride": int(args.stride),
        "max_patches_per_slide": int(args.max_patches_per_slide),
        "min_tissue_fraction": float(args.min_tissue_fraction),
        "n_slides_requested": int(len(manifest)),
        "n_slides_processed": 0,
        "n_patches_accepted": 0,
        "n_cells_written": 0,
        "slide_stats": {},
    }

    with args.out_tsv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for slide_idx, (_, row) in enumerate(tqdm(manifest.iterrows(), total=len(manifest), desc="wsi:slides"), start=1):
            row_dict = row.to_dict()
            slide_path = Path(str(row_dict[args.path_col]))
            slide_id = str(row_dict[args.slide_col])
            patient_id = str(row_dict[args.patient_col])
            metadata = {
                f"metadata_{col}": str(row_dict[col])
                for col in metadata_cols
                if col not in {args.slide_col, args.patient_col}
            }
            slide_stats: dict[str, Any] = {
                "patches_attempted": 0,
                "patches_accepted": 0,
                "patches_with_candidates": 0,
                "cells_written": 0,
            }
            reader = open_slide_reader(slide_path, args.backend)
            try:
                slide_stats["slide_width"] = int(reader.width)
                slide_stats["slide_height"] = int(reader.height)
                coords = iter_patch_coords(reader.width, reader.height, args.patch_size, args.stride)
                attempts = args.max_patch_attempts_per_slide
                if args.patch_sample_mode in {"first", "dense"} and args.max_patches_per_slide > 0:
                    attempts = max(attempts, args.max_patches_per_slide * 20)
                selected = select_patch_coords(coords, args.patch_sample_mode, attempts, args.seed + slide_idx)
                candidate_counter = 0
                for patch_x, patch_y in tqdm(selected, desc=f"{slide_id}:patches", leave=False):
                    if args.max_patches_per_slide > 0 and slide_stats["patches_accepted"] >= args.max_patches_per_slide:
                        break
                    if args.max_cells_per_slide > 0 and candidate_counter >= args.max_cells_per_slide:
                        break
                    slide_stats["patches_attempted"] += 1
                    patch = reader.read_region(patch_x, patch_y, args.patch_size, args.patch_size)
                    tissue_fraction = patch_tissue_fraction(patch, args.tissue_downsample_size)
                    if tissue_fraction < float(args.min_tissue_fraction):
                        continue
                    patch_id = f"{slide_id}_x{patch_x:06d}_y{patch_y:06d}"
                    prob, components = segment_patch(
                        patch=patch,
                        segmenter=segmenter,
                        seg_checkpoint=seg_checkpoint,
                        threshold=threshold,
                        min_area=args.min_area,
                        max_candidates=args.max_candidates_per_patch,
                        device=device,
                    )
                    if args.max_cells_per_slide > 0:
                        components = components[: max(0, args.max_cells_per_slide - candidate_counter)]
                    patch_path_out = write_optional_patch(args.save_patch_dir, slide_id, patch_id, patch)
                    mask_path_out = write_optional_mask(args.save_mask_dir, slide_id, patch_id, prob, threshold, patch.size)
                    slide_stats["patches_accepted"] += 1
                    if not components:
                        continue
                    slide_stats["patches_with_candidates"] += 1
                    classified = classify_components(
                        patch=patch,
                        components=components,
                        classifier=classifier,
                        checkpoint=classifier_checkpoint,
                        device=device,
                        batch_size=args.batch_size,
                    )
                    for component in classified:
                        candidate_counter += 1
                        hires_x = patch_x + float(component["center_x"])
                        hires_y = patch_y + float(component["center_y"])
                        cell_id = f"{slide_id}__x{patch_x:06d}_y{patch_y:06d}__c{int(component['instance_id']):04d}"
                        writer.writerow(
                            {
                                "level": "cell_candidate",
                                "slide_id": slide_id,
                                "patient_id": patient_id,
                                "wsi_path": str(slide_path),
                                "image": f"{patch_id}.png",
                                "patch_id": patch_id,
                                "patch_path": patch_path_out,
                                "mask_path": mask_path_out,
                                "cell_id": cell_id,
                                "candidate_id": candidate_counter,
                                "image_width": patch.width,
                                "image_height": patch.height,
                                "patch_x": patch_x,
                                "patch_y": patch_y,
                                "hires_x": hires_x,
                                "hires_y": hires_y,
                                "global_bbox_x0": patch_x + float(component["bbox_x0"]),
                                "global_bbox_y0": patch_y + float(component["bbox_y0"]),
                                "global_bbox_x1": patch_x + float(component["bbox_x1"]),
                                "global_bbox_y1": patch_y + float(component["bbox_y1"]),
                                "tissue_fraction": tissue_fraction,
                                **metadata,
                                **component,
                            }
                        )
                    slide_stats["cells_written"] += len(classified)
                summary["n_slides_processed"] += 1
                summary["n_patches_accepted"] += int(slide_stats["patches_accepted"])
                summary["n_cells_written"] += int(slide_stats["cells_written"])
                summary["slide_stats"][slide_id] = slide_stats
            finally:
                reader.close()

    out_summary = args.out_summary or args.out_tsv.with_name(f"{args.out_tsv.stem}_summary.json")
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
