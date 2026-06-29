#!/usr/bin/env python3
"""Lightweight WSI reader helpers for SVS/KFB thumbnails and crops."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def configure_kfbreader_paths(kfbreader_root: Path | None = None, jpeg_root: Path | None = None) -> None:
    roots = []
    if kfbreader_root is not None:
        roots.extend([kfbreader_root, kfbreader_root / "KFBreader"])
    env_root = os.environ.get("KFBREADER_ROOT")
    if env_root:
        root = Path(env_root)
        roots.extend([root, root / "KFBreader"])
    for root in roots:
        root_str = str(root)
        if root.exists() and root_str not in sys.path:
            sys.path.insert(0, root_str)

    ld_parts = []
    if jpeg_root is not None:
        ld_parts.append(str(jpeg_root))
    env_jpeg = os.environ.get("JPEG9")
    if env_jpeg:
        ld_parts.append(env_jpeg)
    for root in roots:
        if root.exists():
            ld_parts.append(str(root))
    if ld_parts:
        current = os.environ.get("LD_LIBRARY_PATH", "")
        merged = [part for part in ld_parts if part]
        if current:
            merged.append(current)
        os.environ["LD_LIBRARY_PATH"] = ":".join(merged)


class SlideReader:
    width: int
    height: int

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        raise NotImplementedError

    def get_thumbnail(self, downsample: float) -> Image.Image:
        raise NotImplementedError

    def close(self) -> None:
        pass


def _image_from_region(region: object) -> Image.Image:
    if isinstance(region, Image.Image):
        return region.convert("RGB")
    return Image.fromarray(np.asarray(region)).convert("RGB")


class OpenSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        import openslide  # type: ignore

        self.slide = openslide.OpenSlide(str(path))
        self.width, self.height = map(int, self.slide.dimensions)

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        return self.slide.read_region((int(x), int(y)), 0, (int(width), int(height))).convert("RGB")

    def get_thumbnail(self, downsample: float) -> Image.Image:
        thumb_size = (
            max(1, int(round(self.width / float(downsample)))),
            max(1, int(round(self.height / float(downsample)))),
        )
        return self.slide.get_thumbnail(thumb_size).convert("RGB")

    def close(self) -> None:
        self.slide.close()


class KfbSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        from kfbreader import KFBSlide  # type: ignore

        self.slide = KFBSlide(str(path))
        self.width, self.height = map(int, self.slide.level_dimensions[0])
        self.level_dimensions = list(getattr(self.slide, "level_dimensions", [(self.width, self.height)]))
        self.level_downsamples = list(getattr(self.slide, "level_downsamples", []))
        if not self.level_downsamples:
            self.level_downsamples = [float(self.width) / float(dim[0]) for dim in self.level_dimensions]

    def read_region(self, x: int, y: int, width: int, height: int) -> Image.Image:
        crop_w = min(width, max(0, self.width - x))
        crop_h = min(height, max(0, self.height - y))
        patch = Image.new("RGB", (width, height), (255, 255, 255))
        if crop_w <= 0 or crop_h <= 0:
            return patch
        region = self.slide.read_region((int(x), int(y)), 0, (int(crop_w), int(crop_h)))
        patch.paste(_image_from_region(region), (0, 0))
        return patch

    def get_thumbnail(self, downsample: float) -> Image.Image:
        if hasattr(self.slide, "get_thumbnail"):
            thumb_size = (
                max(1, int(round(self.width / float(downsample)))),
                max(1, int(round(self.height / float(downsample)))),
            )
            try:
                return _image_from_region(self.slide.get_thumbnail(thumb_size))
            except Exception:  # noqa: BLE001
                pass

        best_level = 0
        for idx, ds in enumerate(self.level_downsamples):
            best_level = idx
            if float(ds) >= float(downsample):
                break
        level_w, level_h = map(int, self.level_dimensions[best_level])
        region = self.slide.read_region((0, 0), int(best_level), (level_w, level_h))
        image = _image_from_region(region)
        target_size = (
            max(1, int(round(self.width / float(downsample)))),
            max(1, int(round(self.height / float(downsample)))),
        )
        if image.size != target_size:
            image = image.resize(target_size, resample=Image.Resampling.BILINEAR)
        return image

    def close(self) -> None:
        self.slide.close()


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

    def get_thumbnail(self, downsample: float) -> Image.Image:
        target_size = (
            max(1, int(round(self.width / float(downsample)))),
            max(1, int(round(self.height / float(downsample)))),
        )
        return self.image.resize(target_size, resample=Image.Resampling.BILINEAR)

    def close(self) -> None:
        self.image.close()


def open_slide_reader(path: Path, backend: str = "auto") -> SlideReader:
    suffix = path.suffix.lower()
    if backend == "auto":
        candidates = ["kfb", "openslide", "pil"] if suffix == ".kfb" else ["openslide", "pil"]
    else:
        candidates = [backend]
    errors: list[str] = []
    for candidate in candidates:
        try:
            if candidate == "kfb":
                return KfbSlideReader(path)
            if candidate == "openslide":
                return OpenSlideReader(path)
            if candidate == "pil":
                return PilSlideReader(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError(f"could not open slide {path}; tried {candidates}; errors: {' | '.join(errors)}")
