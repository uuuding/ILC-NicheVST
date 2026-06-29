from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from . import CELL_TYPES
from .sthelar_fine_labels import STHELAR_FINE_CELL_TYPES


@dataclass(frozen=True)
class SthelarPaths:
    base_dir: Path
    image_dir: Path
    train_csv: Path
    valid_csv: Path
    test_csv: Path


def resolve_sthelar_paths(base_dir: str | Path) -> SthelarPaths:
    base = Path(base_dir)
    grouped = base / "finetuning_CellViT_grouped"
    return SthelarPaths(
        base_dir=base,
        image_dir=base / "data" / "unzipped" / "images",
        train_csv=grouped / "cell_count_train.csv",
        valid_csv=grouped / "cell_count_valid.csv",
        test_csv=grouped / "cell_count_test.csv",
    )


def normalization_stats(mode: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if mode == "sthelar":
        return (0.7540, 0.4862, 0.7668), (0.1938, 0.2146, 0.1284)
    if mode == "imagenet":
        return (0.4850, 0.4560, 0.4060), (0.2290, 0.2240, 0.2250)
    if mode == "none":
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    raise ValueError(f"Unsupported normalize_mode={mode!r}")


def build_default_transform(image_size: int, train: bool, normalize_mode: str = "sthelar") -> transforms.Compose:
    mean, std = normalization_stats(normalize_mode)
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_cell_transform(image_size: int, train: bool, augment_mode: str = "light", normalize_mode: str = "sthelar") -> transforms.Compose:
    mean, std = normalization_stats(normalize_mode)
    if train and augment_mode == "none":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    if train and augment_mode == "strong":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=180),
                transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.16, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    if train and augment_mode != "light":
        raise ValueError(f"Unsupported augment_mode={augment_mode!r}")
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class SthelarCompositionDataset(Dataset):
    """STHELAR_40x patch dataset for broad cell-composition prediction."""

    def __init__(
        self,
        csv_path: str | Path,
        image_dir: str | Path,
        image_size: int = 224,
        train: bool = False,
        min_cells: int = 1,
        check_images: bool = False,
        max_samples: int | None = None,
        seed: int = 7,
        normalize_mode: str = "sthelar",
        transform=None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)
        self.transform = transform or build_default_transform(image_size=image_size, train=train, normalize_mode=normalize_mode)

        df = pd.read_csv(self.csv_path)
        missing_cols = ["Image", *CELL_TYPES]
        missing_cols = [col for col in missing_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"{self.csv_path} is missing columns: {missing_cols}")

        df["total_cells"] = df[CELL_TYPES].sum(axis=1)
        df = df[df["total_cells"] >= min_cells].copy()
        df["image_path"] = df["Image"].map(lambda name: str(self.image_dir / name))
        if check_images:
            df = df[df["image_path"].map(lambda p: Path(p).exists())]
        if max_samples is not None and max_samples > 0 and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=seed)
        df = df.reset_index(drop=True)

        if df.empty:
            raise ValueError(f"No usable rows found in {self.csv_path} with image_dir={self.image_dir}")

        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.df.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image_tensor = self.transform(image)

        counts = row[CELL_TYPES].to_numpy(dtype=np.float32)
        total = float(max(counts.sum(), 1.0))
        proportions = counts / total

        return {
            "image": image_tensor,
            "target": torch.from_numpy(proportions),
            "counts": torch.from_numpy(counts),
            "total_cells": torch.tensor(total, dtype=torch.float32),
            "image_name": str(row["Image"]),
        }


def crop_center_with_padding(image: Image.Image, center_x: float, center_y: float, crop_size: int) -> Image.Image:
    half = crop_size / 2.0
    x0 = int(round(center_x - half))
    y0 = int(round(center_y - half))
    x1 = x0 + crop_size
    y1 = y0 + crop_size

    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(image.width, x1)
    src_y1 = min(image.height, y1)

    patch = Image.new("RGB", (crop_size, crop_size), (255, 255, 255))
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return patch

    cropped = image.crop((src_x0, src_y0, src_x1, src_y1))
    patch.paste(cropped, (src_x0 - x0, src_y0 - y0))
    return patch


def load_sparse_npz_map(obj, prefix: str) -> np.ndarray:
    """Load a sparse STHELAR map stored as CSR arrays in an NPZ file."""

    from scipy import sparse

    return sparse.csr_matrix(
        (
            obj[f"{prefix}_data"],
            obj[f"{prefix}_indices"],
            obj[f"{prefix}_indptr"],
        ),
        shape=tuple(obj[f"{prefix}_shape"]),
    ).toarray()


def build_instance_center_heatmap(inst_map: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Build a soft center heatmap from an instance-id map."""

    from scipy import ndimage as ndi

    inst_map = np.asarray(inst_map)
    heatmap = np.zeros(inst_map.shape, dtype=np.float32)
    labels = np.asarray([label for label in np.unique(inst_map) if label > 0], dtype=np.int64)
    if labels.size == 0:
        return heatmap
    centers = ndi.center_of_mass(np.ones_like(inst_map, dtype=np.float32), labels=inst_map, index=labels)
    for center_y, center_x in centers:
        if not np.isfinite(center_y) or not np.isfinite(center_x):
            continue
        y = int(round(float(center_y)))
        x = int(round(float(center_x)))
        if 0 <= y < heatmap.shape[0] and 0 <= x < heatmap.shape[1]:
            heatmap[y, x] = 1.0
    if sigma > 0:
        heatmap = ndi.gaussian_filter(heatmap, sigma=float(sigma)).astype(np.float32)
        max_value = float(heatmap.max())
        if max_value > 0:
            heatmap /= max_value
    return heatmap


def build_instance_boundary_map(inst_map: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Build a thin boundary target from an instance-id map."""

    from scipy import ndimage as ndi

    inst_map = np.asarray(inst_map)
    mask = inst_map > 0
    boundary = mask & ~ndi.binary_erosion(mask, iterations=1)
    vertical = (inst_map[1:, :] != inst_map[:-1, :]) & (inst_map[1:, :] > 0) & (inst_map[:-1, :] > 0)
    horizontal = (inst_map[:, 1:] != inst_map[:, :-1]) & (inst_map[:, 1:] > 0) & (inst_map[:, :-1] > 0)
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    if dilation > 0 and boundary.any():
        boundary = ndi.binary_dilation(boundary, iterations=int(dilation))
    return boundary.astype(np.float32)


def build_auxiliary_segmentation_target(inst_map: np.ndarray, center_sigma: float = 2.0, boundary_dilation: int = 1) -> np.ndarray:
    """Return HxWx3 target channels: foreground mask, center heatmap, boundary."""

    mask = (inst_map > 0).astype(np.float32)
    center = build_instance_center_heatmap(inst_map, sigma=center_sigma)
    boundary = build_instance_boundary_map(inst_map, dilation=boundary_dilation)
    return np.stack([mask, center, boundary], axis=-1).astype(np.float32)


class SegmentationPairTransform:
    """Paired image/mask transform for STHELAR binary cell-instance masks."""

    def __init__(
        self,
        image_size: int = 256,
        train: bool = False,
        augment_mode: str = "light",
        normalize_mode: str = "sthelar",
    ) -> None:
        self.image_size = int(image_size)
        self.train = bool(train)
        self.augment_mode = str(augment_mode)
        mean, std = normalization_stats(normalize_mode)
        self.mean = mean
        self.std = std
        self.color_jitter = transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)
        self.strong_color_jitter = transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.16, hue=0.03)
        if self.augment_mode not in {"none", "light", "strong"}:
            raise ValueError(f"Unsupported augment_mode={augment_mode!r}")

    def __call__(self, image: Image.Image, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        image = image.convert("RGB")
        target = np.asarray(mask, dtype=np.float32)
        if target.ndim == 2:
            target = target[..., None]
        if target.ndim != 3:
            raise ValueError(f"Expected 2D or 3D segmentation target, got shape={target.shape}")
        target_images = [
            Image.fromarray((np.clip(target[..., channel], 0.0, 1.0) * 255).astype(np.uint8), mode="L")
            for channel in range(target.shape[-1])
        ]
        image = TF.resize(image, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
        resized_target_images = []
        for channel, target_image in enumerate(target_images):
            interpolation = InterpolationMode.BILINEAR if target.shape[-1] == 3 and channel == 1 else InterpolationMode.NEAREST
            resized_target_images.append(TF.resize(target_image, [self.image_size, self.image_size], interpolation=interpolation))

        if self.train and self.augment_mode != "none":
            if random.random() < 0.5:
                image = TF.hflip(image)
                resized_target_images = [TF.hflip(target_image) for target_image in resized_target_images]
            if random.random() < 0.5:
                image = TF.vflip(image)
                resized_target_images = [TF.vflip(target_image) for target_image in resized_target_images]
            if self.augment_mode == "strong":
                angle = random.choice([0, 90, 180, 270])
                if angle:
                    image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
                    resized_target_images = [
                        TF.rotate(target_image, angle, interpolation=InterpolationMode.NEAREST)
                        for target_image in resized_target_images
                    ]
                image = self.strong_color_jitter(image)
            else:
                image = self.color_jitter(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)
        target_tensors = []
        for channel, target_image in enumerate(resized_target_images):
            target_tensor = TF.to_tensor(target_image).float()
            if target.shape[-1] == 1 or channel in {0, 2}:
                target_tensor = (target_tensor > 0.5).float()
            target_tensors.append(target_tensor)
        mask_tensor = torch.cat(target_tensors, dim=0)
        return image_tensor, mask_tensor


class SthelarSegmentationDataset(Dataset):
    """STHELAR patch-level binary cell/nucleus segmentation dataset.

    The target is `inst_map > 0`, which gives a practical nuclei/cell-candidate
    mask. It is intentionally binary: downstream cell ecology comes from the
    classifier run on detected centroids, not from semantic segmentation.
    """

    def __init__(
        self,
        split_csv: str | Path,
        image_dir: str | Path,
        label_dir: str | Path,
        image_size: int = 256,
        train: bool = False,
        max_samples: int | None = None,
        seed: int = 7,
        augment_mode: str = "light",
        normalize_mode: str = "sthelar",
        target_mode: str = "binary",
        center_sigma: float = 2.0,
        boundary_dilation: int = 1,
        min_foreground_pixels: int = 1,
        check_files: bool = False,
        transform=None,
    ) -> None:
        self.split_csv = Path(split_csv)
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform or SegmentationPairTransform(
            image_size=image_size,
            train=train,
            augment_mode=augment_mode,
            normalize_mode=normalize_mode,
        )
        self.min_foreground_pixels = int(min_foreground_pixels)
        if target_mode not in {"binary", "aux"}:
            raise ValueError(f"Unsupported target_mode={target_mode!r}")
        self.target_mode = str(target_mode)
        self.center_sigma = float(center_sigma)
        self.boundary_dilation = int(boundary_dilation)

        df = pd.read_csv(self.split_csv)
        if "Image" not in df.columns:
            raise ValueError(f"{self.split_csv} is missing required column: Image")
        df = df[["Image"]].copy()
        df["image_path"] = df["Image"].map(lambda name: str(self.image_dir / str(name)))
        df["label_path"] = df["Image"].map(lambda name: str(self.label_dir / f"{Path(str(name)).stem}.npz"))
        if check_files:
            df = df[df["image_path"].map(lambda p: Path(p).exists()) & df["label_path"].map(lambda p: Path(p).exists())]
        if max_samples is not None and max_samples > 0 and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=seed)
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No usable segmentation rows found in {self.split_csv}")
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.df.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        with np.load(row["label_path"], allow_pickle=True) as obj:
            inst_map = load_sparse_npz_map(obj, "inst_map")
        mask = inst_map > 0
        if self.min_foreground_pixels > 1 and int(mask.sum()) < self.min_foreground_pixels:
            inst_map = np.zeros_like(inst_map)
            mask = np.zeros_like(mask, dtype=bool)
        target = (
            build_auxiliary_segmentation_target(
                inst_map,
                center_sigma=self.center_sigma,
                boundary_dilation=self.boundary_dilation,
            )
            if self.target_mode == "aux"
            else mask
        )
        image_tensor, mask_tensor = self.transform(image, target)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_name": str(row["Image"]),
        }


class SthelarCellDataset(Dataset):
    """STHELAR single-cell crop dataset using instance-derived fine labels."""

    def __init__(
        self,
        manifest_path: str | Path,
        image_dir: str | Path,
        crop_size: int = 96,
        image_size: int = 96,
        train: bool = False,
        max_samples: int | None = None,
        seed: int = 7,
        augment_mode: str = "light",
        normalize_mode: str = "sthelar",
        transform=None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.image_dir = Path(image_dir)
        self.crop_size = int(crop_size)
        self.transform = transform or build_cell_transform(
            image_size=image_size,
            train=train,
            augment_mode=augment_mode,
            normalize_mode=normalize_mode,
        )

        df = pd.read_csv(self.manifest_path, sep="\t")
        required = {"image", "cell_id", "center_x", "center_y", "type_id", "type_name"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"{self.manifest_path} is missing columns: {missing}")

        df["type_id"] = df["type_id"].astype(int)
        df = df[(df["type_id"] >= 1) & (df["type_id"] <= len(STHELAR_FINE_CELL_TYPES))].copy()
        df["target"] = df["type_id"] - 1
        df["image_path"] = df["image"].map(lambda name: str(self.image_dir / name))
        if max_samples is not None and max_samples > 0 and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=seed)
        df = df.reset_index(drop=True)

        if df.empty:
            raise ValueError(f"No usable cell rows found in {self.manifest_path}")

        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row = self.df.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        patch = crop_center_with_padding(
            image=image,
            center_x=float(row["center_x"]),
            center_y=float(row["center_y"]),
            crop_size=self.crop_size,
        )
        image_tensor = self.transform(patch)
        return {
            "image": image_tensor,
            "target": torch.tensor(int(row["target"]), dtype=torch.long),
            "image_name": str(row["image"]),
            "cell_id": int(row["cell_id"]),
            "type_name": str(row["type_name"]),
        }


class SthelarCachedCellDataset(Dataset):
    """STHELAR single-cell dataset reading pre-staged crop images."""

    def __init__(
        self,
        manifest_path: str | Path,
        crop_dir: str | Path,
        image_size: int = 96,
        train: bool = False,
        max_samples: int | None = None,
        seed: int = 7,
        augment_mode: str = "light",
        normalize_mode: str = "sthelar",
        transform=None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.crop_dir = Path(crop_dir)
        self.transform = transform or build_cell_transform(
            image_size=image_size,
            train=train,
            augment_mode=augment_mode,
            normalize_mode=normalize_mode,
        )

        df = pd.read_csv(self.manifest_path, sep="\t")
        required = {"image", "cell_id", "type_id", "type_name"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"{self.manifest_path} is missing columns: {missing}")

        df["type_id"] = df["type_id"].astype(int)
        df = df[(df["type_id"] >= 1) & (df["type_id"] <= len(STHELAR_FINE_CELL_TYPES))].copy()
        df["target"] = df["type_id"] - 1
        df["crop_relpath"] = df.apply(cell_crop_relpath, axis=1)
        df["crop_path"] = df["crop_relpath"].map(lambda rel: str(self.crop_dir / rel))
        if max_samples is not None and max_samples > 0 and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=seed)
        df = df.reset_index(drop=True)

        if df.empty:
            raise ValueError(f"No usable cached cell rows found in {self.manifest_path}")

        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row = self.df.iloc[index]
        image = Image.open(row["crop_path"]).convert("RGB")
        image_tensor = self.transform(image)
        return {
            "image": image_tensor,
            "target": torch.tensor(int(row["target"]), dtype=torch.long),
            "image_name": str(row["image"]),
            "cell_id": int(row["cell_id"]),
            "type_name": str(row["type_name"]),
        }


def cell_crop_relpath(row) -> Path:
    stem = Path(str(row["image"])).stem
    type_name = str(row["type_name"])
    cell_id = int(row["cell_id"])
    # Keep directories moderately sized and human-browsable.
    return Path(type_name) / stem[:2] / stem / f"{stem}_cell{cell_id}.jpg"
