#!/usr/bin/env python3
"""Render review-facing three-column panels for representative ILC115 markers.

Each marker gets one figure with representative slides as rows:
1. original H&E WSI thumbnail;
2. full scale-matched Cell9 microenvironment cluster polygons;
3. marker-relevant Cell9 cells inside those windows on a plain spatial canvas.

The middle column reconstructs the established root-Voronoi visualization from
all compact-cluster roots for the marker's own scale. Polygon color is the
cluster dominant Cell9 type; marker-hit clusters are outlined in black. A WSI
H&E foreground mask limits polygons to actual tissue rather than cell-position
artifacts in blank background.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter


CELL9_COLORS = {
    "Epithelial": "#56B4E9",
    "Fibroblast_Myofibroblast": "#009E73",
    "Myeloid": "#E69F00",
    "Blood_vessel": "#D55E00",
    "T_NK": "#CC79A7",
    "B_Plasma": "#F0E442",
    "Specialized": "#999999",
    "Melanocyte": "#0072B2",
}

DISPLAY_NAMES = {
    "T_NK": "T / NK",
    "B_Plasma": "B / plasma",
    "Myeloid": "Myeloid",
    "Blood_vessel": "Blood vessel",
    "Fibroblast_Myofibroblast": "Fibroblast / myofibroblast",
    "Epithelial": "Epithelial",
    "Specialized": "Specialized",
    "Melanocyte": "Melanocyte",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-config", required=True, type=Path)
    parser.add_argument("--multiscale-root", required=True, type=Path)
    parser.add_argument("--slide-manifest", required=True, type=Path)
    parser.add_argument("--split-cell-dir", required=True, type=Path)
    parser.add_argument("--wsi-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--rows-per-marker", type=int, default=4)
    parser.add_argument("--thumbnail-max-side", type=int, default=1800)
    parser.add_argument("--cluster-map-max-side", type=int, default=1300)
    parser.add_argument("--cluster-map-alpha", type=float, default=0.86)
    parser.add_argument("--cluster-map-boundary-width", type=int, default=1)
    parser.add_argument("--max-hit-clusters", type=int, default=160)
    parser.add_argument("--max-cells-per-type", type=int, default=18000)
    parser.add_argument("--cell-chunksize", type=int, default=400000)
    parser.add_argument("--cell-point-size", type=float, default=1.0)
    parser.add_argument("--cluster-alpha", type=float, default=0.58)
    parser.add_argument("--cluster-padding", type=float, default=0.0)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def require_table(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty table: {path}")
    return pd.read_csv(path, sep="\t", low_memory=False)


def parse_phenotype(text: str) -> list[tuple[str, float, float]]:
    result = []
    pattern = r"([^=;\s]+)=\[\s*([^,\]]+)\s*,\s*([^\]]+)\s*\]"
    for cell_type, low, high in re.findall(pattern, str(text)):
        result.append((cell_type, float(low), float(high)))
    if not result:
        raise ValueError(f"Could not parse phenotype: {text!r}")
    return result


def family_key(value: str) -> tuple[str, ...]:
    return tuple(sorted(part.strip() for part in str(value).split("+") if part.strip()))


def scale_paths(root: Path, scale: str) -> tuple[Path, Path]:
    graph = root / "scales" / scale / "adaptive_microenvironment_graph"
    return graph / "microenvironment_clusters.tsv", graph / "microenvironment_subspaces.tsv"


def load_scale(root: Path, scale: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cluster_path, subspace_path = scale_paths(root, scale)
    clusters = require_table(cluster_path)
    subspaces = require_table(subspace_path)
    required_cluster = {"slide_id", "cluster_uid", "root_x", "root_y"}
    required_subspace = {"slide_id", "cluster_uid", "subspace_id"}
    if missing := required_cluster - set(clusters.columns):
        raise ValueError(f"{cluster_path} missing {sorted(missing)}")
    if missing := required_subspace - set(subspaces.columns):
        raise ValueError(f"{subspace_path} missing {sorted(missing)}")
    numeric = [
        "root_x", "root_y", "n_cells", "bbox_x0", "bbox_y0", "bbox_x1",
        "bbox_y1", "radius",
    ]
    for frame in (clusters, subspaces):
        for col in frame.columns:
            if col in numeric or col.startswith("coord_"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
    clusters["slide_id"] = clusters["slide_id"].astype(str)
    clusters["cluster_uid"] = clusters["cluster_uid"].astype(str)
    subspaces["slide_id"] = subspaces["slide_id"].astype(str)
    subspaces["cluster_uid"] = subspaces["cluster_uid"].astype(str)
    return clusters, subspaces


def marker_hits(
    marker: pd.Series,
    clusters: pd.DataFrame,
    subspaces: pd.DataFrame,
) -> pd.DataFrame:
    phenotype = parse_phenotype(marker["phenotype"])
    target_key = family_key(marker["family"])
    family_mask = subspaces["subspace_id"].astype(str).map(family_key) == target_key
    hits = subspaces.loc[family_mask].copy()
    for cell_type, low, high in phenotype:
        coord = f"coord_{cell_type}"
        if coord not in hits.columns:
            raise ValueError(f"Subspace table lacks {coord} for {marker['marker_id']}")
        hits = hits[hits[coord].between(low, high, inclusive="both")].copy()
    if hits.empty:
        return hits
    distance = np.zeros(len(hits), dtype=float)
    for cell_type, low, high in phenotype:
        center = (low + high) / 2.0
        width = max(high - low, 1e-6)
        distance += ((hits[f"coord_{cell_type}"].to_numpy(float) - center) / width) ** 2
    hits["interval_distance"] = np.sqrt(distance)
    geometry_cols = [
        "slide_id", "cluster_uid", "root_x", "root_y", "n_cells", "bbox_x0",
        "bbox_y0", "bbox_x1", "bbox_y1", "radius",
    ]
    geometry_cols = [col for col in geometry_cols if col in clusters.columns]
    return hits.merge(
        clusters[geometry_cols].drop_duplicates(["slide_id", "cluster_uid"]),
        on=["slide_id", "cluster_uid"],
        how="inner",
        suffixes=("_subspace", ""),
    )


def normalize_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    if "slide_id" not in frame.columns:
        raise ValueError("Slide manifest needs slide_id")
    frame = frame.copy()
    frame["slide_id"] = frame["slide_id"].astype(str)
    label_col = next(
        (col for col in ["ln_group", "ln_metastasis_group", "label", "response"] if col in frame.columns),
        None,
    )
    if label_col is None:
        raise ValueError("Slide manifest needs LN label column")
    frame["ln_label"] = frame[label_col].astype(str)
    if "filename" not in frame.columns:
        frame["filename"] = ""
    if "path" not in frame.columns:
        frame["path"] = ""
    return frame.drop_duplicates("slide_id", keep="first")


def choose_slides(
    hits: pd.DataFrame,
    tendency: str,
    manifest: pd.DataFrame,
    rows: int,
) -> tuple[list[str], pd.DataFrame]:
    if hits.empty:
        return [], pd.DataFrame()
    summary = (
        hits.groupby("slide_id", as_index=False)
        .agg(
            hit_clusters=("cluster_uid", "nunique"),
            hit_cells=("n_cells", "sum") if "n_cells" in hits.columns else ("cluster_uid", "size"),
            interval_distance=("interval_distance", "median"),
        )
        .merge(manifest[["slide_id", "ln_label"]], on="slide_id", how="left")
    )
    target = summary[summary["ln_label"].astype(str) == str(tendency)].copy()
    if target.empty:
        target = summary.copy()
    target = target.sort_values(
        ["hit_cells", "hit_clusters", "interval_distance"],
        ascending=[False, False, True],
    )
    return target["slide_id"].head(rows).tolist(), summary


def infer_column(header: list[str], candidates: list[str], description: str) -> str:
    for col in candidates:
        if col in header:
            return col
    raise ValueError(f"Could not infer {description}; candidates={candidates}, columns={header}")


def hit_windows(hits: pd.DataFrame, padding: float) -> list[tuple[float, float, float, float]]:
    windows = []
    for row in hits.itertuples(index=False):
        bbox = [getattr(row, col, np.nan) for col in ["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]]
        if all(pd.notna(value) for value in bbox):
            x0, y0, x1, y1 = map(float, bbox)
        else:
            radius = float(getattr(row, "radius", 512.0) or 512.0)
            x = float(getattr(row, "root_x"))
            y = float(getattr(row, "root_y"))
            x0, y0, x1, y1 = x - radius, y - radius, x + radius, y + radius
        windows.append((x0 - padding, y0 - padding, x1 + padding, y1 + padding))
    return windows


def points_in_windows(
    x: np.ndarray,
    y: np.ndarray,
    windows: list[tuple[float, float, float, float]],
) -> np.ndarray:
    keep = np.zeros(len(x), dtype=bool)
    for x0, y0, x1, y1 in windows:
        keep |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return keep


def load_marker_cells(
    cell_path: Path,
    cell_types: list[str],
    windows: list[tuple[float, float, float, float]],
    chunksize: int,
    max_per_type: int,
    seed: int,
) -> tuple[pd.DataFrame, str, str]:
    header = pd.read_csv(cell_path, sep="\t", nrows=0).columns.tolist()
    x_col = infer_column(header, ["hires_x", "center_x", "x_fullres", "x"], "cell x coordinate")
    y_col = infer_column(header, ["hires_y", "center_y", "y_fullres", "y"], "cell y coordinate")
    type_col = infer_column(
        header,
        ["pred_type_deadprob85", "pred_type", "cell_type", "predicted_type"],
        "Cell9 label",
    )
    frames = []
    usecols = [x_col, y_col, type_col]
    for chunk in pd.read_csv(cell_path, sep="\t", usecols=usecols, chunksize=chunksize, low_memory=False):
        chunk[x_col] = pd.to_numeric(chunk[x_col], errors="coerce")
        chunk[y_col] = pd.to_numeric(chunk[y_col], errors="coerce")
        chunk = chunk.dropna(subset=[x_col, y_col])
        chunk = chunk[chunk[type_col].astype(str).isin(cell_types)]
        if chunk.empty:
            continue
        keep = points_in_windows(
            chunk[x_col].to_numpy(float), chunk[y_col].to_numpy(float), windows
        )
        if keep.any():
            frames.append(chunk.loc[keep].copy())
    if not frames:
        return pd.DataFrame(columns=[x_col, y_col, "cell_type"]), x_col, y_col
    cells = pd.concat(frames, ignore_index=True).rename(columns={type_col: "cell_type"})
    sampled = []
    for index, cell_type in enumerate(cell_types):
        subset = cells[cells["cell_type"].astype(str) == cell_type]
        if len(subset) > max_per_type:
            subset = subset.sample(max_per_type, random_state=seed + index)
        sampled.append(subset)
    return pd.concat(sampled, ignore_index=True), x_col, y_col


def resolve_wsi(
    slide_id: str,
    manifest: pd.DataFrame,
    wsi_root: Path,
    cache: dict[str, Path],
) -> Path:
    if slide_id in cache:
        return cache[slide_id]
    row = manifest.set_index("slide_id").loc[slide_id]
    direct = Path(str(row.get("path", "")))
    if direct.is_file():
        cache[slide_id] = direct
        return direct
    filename = str(row.get("filename", "")).strip()
    if filename:
        candidate = wsi_root / filename
        if candidate.is_file():
            cache[slide_id] = candidate
            return candidate
        matches = list(wsi_root.rglob(filename))
        if matches:
            cache[slide_id] = matches[0]
            return matches[0]
    stem_variants = {slide_id, slide_id.replace("_", "-"), slide_id.replace("_", ",")}
    for ext in [".svs", ".ndpi", ".tif", ".tiff"]:
        for stem in stem_variants:
            matches = list(wsi_root.rglob(f"{stem}{ext}"))
            if matches:
                cache[slide_id] = matches[0]
                return matches[0]
    raise FileNotFoundError(f"Could not resolve WSI for slide {slide_id}")


def get_thumbnail(
    slide_id: str,
    wsi_path: Path,
    out_dir: Path,
    max_side: int,
) -> tuple[Image.Image, int, int]:
    thumb_path = out_dir / "thumbnails" / f"{slide_id}.jpg"
    meta_path = out_dir / "thumbnails" / f"{slide_id}.json"
    if thumb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return Image.open(thumb_path).convert("RGB"), int(meta["width"]), int(meta["height"])
    try:
        import openslide
    except ImportError as exc:
        raise RuntimeError("openslide-python is required to render WSI thumbnails") from exc
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    slide = openslide.OpenSlide(str(wsi_path))
    try:
        width, height = map(int, slide.dimensions)
        ratio = min(max_side / max(width, height), 1.0)
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        image = slide.get_thumbnail(size).convert("RGB")
    finally:
        slide.close()
    image.save(thumb_path, quality=90)
    meta_path.write_text(
        json.dumps({"width": width, "height": height, "wsi_path": str(wsi_path)}, indent=2),
        encoding="utf-8",
    )
    return image, width, height


def setup_axis(ax: plt.Axes, width: int, height: int) -> None:
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def show_he(ax: plt.Axes, image: Image.Image, width: int, height: int, alpha: float = 1.0) -> None:
    ax.imshow(image, extent=(0, width, height, 0), interpolation="bilinear", alpha=alpha)
    setup_axis(ax, width, height)


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    raw = value.strip().lstrip("#")
    return tuple(int(raw[index : index + 2], 16) for index in range(0, 6, 2))


def load_slide_cell_coords(cell_path: Path, chunksize: int) -> pd.DataFrame:
    """Load only coordinates needed for the tissue silhouette of a polygon map."""
    header = pd.read_csv(cell_path, sep="\t", nrows=0).columns.tolist()
    x_col = infer_column(header, ["hires_x", "center_x", "x_fullres", "x"], "cell x coordinate")
    y_col = infer_column(header, ["hires_y", "center_y", "y_fullres", "y"], "cell y coordinate")
    frames = []
    for chunk in pd.read_csv(
        cell_path, sep="\t", usecols=[x_col, y_col], chunksize=chunksize, low_memory=False
    ):
        chunk[x_col] = pd.to_numeric(chunk[x_col], errors="coerce")
        chunk[y_col] = pd.to_numeric(chunk[y_col], errors="coerce")
        chunk = chunk.dropna(subset=[x_col, y_col])
        if not chunk.empty:
            frames.append(chunk.rename(columns={x_col: "x", y_col: "y"}))
    if not frames:
        raise RuntimeError(f"No valid cell coordinates in {cell_path}")
    return pd.concat(frames, ignore_index=True)


def polygon_extent(clusters: pd.DataFrame, coords: pd.DataFrame, padding_frac: float = 0.025) -> tuple[float, float, float, float]:
    xs = np.concatenate([clusters["root_x"].to_numpy(float), coords["x"].to_numpy(float)])
    ys = np.concatenate([clusters["root_y"].to_numpy(float), coords["y"].to_numpy(float)])
    x0, x1 = float(np.nanmin(xs)), float(np.nanmax(xs))
    y0, y1 = float(np.nanmin(ys)), float(np.nanmax(ys))
    pad = max(x1 - x0, y1 - y0, 1.0) * padding_frac
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def polygon_geometry(extent: tuple[float, float, float, float], max_side: int) -> tuple[int, int, float]:
    x0, y0, x1, y1 = extent
    width, height = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    scale = min(1.0, float(max_side) / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale)), scale


def tissue_mask_from_coords(
    coords: pd.DataFrame,
    extent: tuple[float, float, float, float],
    shape: tuple[int, int],
    scale: float,
) -> np.ndarray:
    """Recreate the cell-supported tissue silhouette used in prior global maps."""
    height, width = shape
    x0, y0, _, _ = extent
    xs = np.round((coords["x"].to_numpy(float) - x0) * scale).astype(np.int32)
    ys = np.round((coords["y"].to_numpy(float) - y0) * scale).astype(np.int32)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[ys[valid], xs[valid]] = 255
    image = Image.fromarray(mask, mode="L")
    image = image.filter(ImageFilter.MaxFilter(37))
    image = image.filter(ImageFilter.GaussianBlur(2.0))
    tissue = np.asarray(image) >= 12
    try:
        from scipy import ndimage as ndi

        tissue = ndi.binary_fill_holes(tissue)
    except Exception:
        pass
    return tissue


def thumbnail_crop_for_extent(
    image: Image.Image,
    wsi_width: int,
    wsi_height: int,
    extent: tuple[float, float, float, float],
    out_width: int,
    out_height: int,
) -> Image.Image:
    """Resample a WSI-thumbnail crop to the cluster-map coordinate extent."""
    x0, y0, x1, y1 = extent
    sx = image.width / max(float(wsi_width), 1.0)
    sy = image.height / max(float(wsi_height), 1.0)
    left, top = math.floor(x0 * sx), math.floor(y0 * sy)
    right, bottom = math.ceil(x1 * sx), math.ceil(y1 * sy)
    canvas = Image.new("RGB", (max(1, right - left), max(1, bottom - top)), color="white")
    valid_left, valid_top = max(0, left), max(0, top)
    valid_right, valid_bottom = min(image.width, right), min(image.height, bottom)
    if valid_right > valid_left and valid_bottom > valid_top:
        crop = image.crop((valid_left, valid_top, valid_right, valid_bottom))
        canvas.paste(crop, (valid_left - left, valid_top - top))
    return canvas.resize((out_width, out_height), resample=Image.Resampling.BILINEAR)


def tissue_mask_from_he_thumbnail(
    image: Image.Image,
    wsi_width: int,
    wsi_height: int,
    extent: tuple[float, float, float, float],
    shape: tuple[int, int],
) -> np.ndarray:
    """Identify actual H&E tissue, excluding blank slide background and debris."""
    height, width = shape
    crop = thumbnail_crop_for_extent(image, wsi_width, wsi_height, extent, width, height)
    pixels = np.asarray(crop.convert("RGB"), dtype=np.int16)
    intensity = pixels.mean(axis=2)
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    tissue = ((intensity < 238) & (chroma > 10)) | (intensity < 210)
    try:
        from scipy import ndimage as ndi

        tissue = ndi.binary_opening(tissue, structure=np.ones((3, 3), dtype=bool))
        tissue = ndi.binary_closing(tissue, structure=np.ones((3, 3), dtype=bool))
        labels, n_labels = ndi.label(tissue)
        if n_labels:
            sizes = np.bincount(labels.ravel())
            minimum = max(36, int(tissue.size * 0.00004))
            keep = sizes >= minimum
            keep[0] = False
            tissue = keep[labels]
    except Exception:
        pass
    return tissue


def nearest_root_labels(centers: np.ndarray, tissue: np.ndarray, chunk_size: int = 750000) -> np.ndarray:
    from scipy.spatial import cKDTree

    ys, xs = np.nonzero(tissue)
    labels = np.full(tissue.shape, -1, dtype=np.int32)
    if not len(xs):
        return labels
    tree = cKDTree(centers)
    for start in range(0, len(xs), chunk_size):
        end = min(start + chunk_size, len(xs))
        _, indices = tree.query(np.column_stack([xs[start:end], ys[start:end]]), k=1)
        labels[ys[start:end], xs[start:end]] = indices.astype(np.int32, copy=False)
    return labels


def region_boundary(labels: np.ndarray, width: int = 1) -> np.ndarray:
    valid = labels >= 0
    boundary = np.zeros(labels.shape, dtype=bool)
    delta_y = (labels[:-1, :] != labels[1:, :]) & valid[:-1, :] & valid[1:, :]
    delta_x = (labels[:, :-1] != labels[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    boundary[:-1, :] |= delta_y
    boundary[1:, :] |= delta_y
    boundary[:, :-1] |= delta_x
    boundary[:, 1:] |= delta_x
    if width > 1:
        size = width if width % 2 else width + 1
        boundary = np.asarray(
            Image.fromarray(boundary.astype(np.uint8) * 255, mode="L").filter(ImageFilter.MaxFilter(size))
        ) > 0
    return boundary


def marker_hit_outline(labels: np.ndarray, hit_indices: set[int]) -> np.ndarray:
    if not hit_indices:
        return np.zeros(labels.shape, dtype=bool)
    hit = np.isin(labels, list(hit_indices))
    padded = np.pad(hit, 1, mode="constant", constant_values=False)
    interior = hit.copy()
    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        interior &= padded[1 + dy : 1 + dy + hit.shape[0], 1 + dx : 1 + dx + hit.shape[1]]
    outline = hit & ~interior
    return np.asarray(
        Image.fromarray(outline.astype(np.uint8) * 255, mode="L").filter(ImageFilter.MaxFilter(3))
    ) > 0


def get_cluster_polygon_map(
    args: argparse.Namespace,
    scale: str,
    slide_id: str,
    slide_clusters: pd.DataFrame,
    cell_path: Path,
    he_thumbnail: Image.Image,
    wsi_width: int,
    wsi_height: int,
    cache: dict[tuple[str, str], tuple[np.ndarray, list[str], Path]],
) -> tuple[np.ndarray, list[str], Path]:
    """Build/cache the same root-Voronoi map used by prior global cluster figures."""
    key = (scale, slide_id)
    if key in cache:
        return cache[key]
    map_path = args.out_dir / "cluster_polygon_maps" / scale / f"{slide_id}__global_cell9_microenvironment.png"
    map_path.parent.mkdir(parents=True, exist_ok=True)
    clusters = slide_clusters.sort_values("cluster_uid").reset_index(drop=True).copy()
    coords = load_slide_cell_coords(cell_path, args.cell_chunksize)
    extent = polygon_extent(clusters, coords)
    width, height, scale_factor = polygon_geometry(extent, args.cluster_map_max_side)
    x0, y0, _, _ = extent
    centers = np.column_stack(
        [
            (clusters["root_x"].to_numpy(float) - x0) * scale_factor,
            (clusters["root_y"].to_numpy(float) - y0) * scale_factor,
        ]
    ).astype(np.float32)
    tissue = tissue_mask_from_he_thumbnail(
        he_thumbnail, wsi_width, wsi_height, extent, (height, width)
    )
    if not tissue.any():
        tissue = tissue_mask_from_coords(coords, extent, (height, width), scale_factor)
    labels = nearest_root_labels(centers, tissue)
    outside = np.asarray(hex_to_rgb("#FFFFFF"), dtype=np.float32)
    background = np.asarray(hex_to_rgb("#F7FAF3"), dtype=np.float32)
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:, :] = outside
    canvas[tissue] = background
    cluster_types = clusters["dominant_type"].fillna("Unknown").astype(str).tolist()
    colors = np.asarray(
        [hex_to_rgb(CELL9_COLORS.get(cell_type, "#D8DEE9")) for cell_type in cluster_types],
        dtype=np.float32,
    )
    valid = labels >= 0
    canvas[valid] = canvas[valid] * (1.0 - args.cluster_map_alpha) + colors[labels[valid]] * args.cluster_map_alpha
    boundaries = region_boundary(labels, args.cluster_map_boundary_width)
    boundary_color = np.asarray(hex_to_rgb("#5B665F"), dtype=np.float32)
    canvas[boundaries] = canvas[boundaries] * 0.22 + boundary_color * 0.78
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").save(map_path)
    value = (labels, clusters["cluster_uid"].astype(str).tolist(), map_path)
    cache[key] = value
    return value


def draw_cluster_polygons(
    ax: plt.Axes,
    labels: np.ndarray,
    cluster_uids: list[str],
    map_path: Path,
    hit_cluster_uids: set[str],
) -> None:
    canvas = np.asarray(Image.open(map_path).convert("RGB")).copy()
    indices = {index for index, cluster_uid in enumerate(cluster_uids) if cluster_uid in hit_cluster_uids}
    outline = marker_hit_outline(labels, indices)
    canvas[outline] = np.asarray(hex_to_rgb("#161616"), dtype=np.uint8)
    ax.imshow(canvas, interpolation="nearest")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_cells(
    ax: plt.Axes,
    width: int,
    height: int,
    cells: pd.DataFrame,
    x_col: str,
    y_col: str,
    cell_types: list[str],
    point_size: float,
) -> None:
    ax.set_facecolor("white")
    setup_axis(ax, width, height)
    for cell_type in cell_types:
        subset = cells[cells["cell_type"].astype(str) == cell_type]
        if subset.empty:
            continue
        ax.scatter(
            subset[x_col], subset[y_col], s=point_size,
            c=CELL9_COLORS[cell_type], alpha=0.82, linewidths=0, rasterized=True,
        )


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def render_marker(
    args: argparse.Namespace,
    marker: pd.Series,
    hits: pd.DataFrame,
    all_clusters: pd.DataFrame,
    selected_slides: list[str],
    manifest: pd.DataFrame,
    wsi_cache: dict[str, Path],
    polygon_cache: dict[tuple[str, str], tuple[np.ndarray, list[str], Path]],
) -> tuple[Path, list[dict[str, object]]]:
    phenotype = parse_phenotype(marker["phenotype"])
    cell_types = [item[0] for item in phenotype]
    n_rows = len(selected_slides)
    if n_rows == 0:
        raise RuntimeError(f"No representative slides for {marker['marker_id']}")
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(16.2, max(4.2, n_rows * 4.05)),
        squeeze=False, constrained_layout=False,
    )
    panel_rows = []
    for row_index, slide_id in enumerate(selected_slides):
        slide_hits = hits[hits["slide_id"] == slide_id].copy()
        slide_hits = slide_hits.sort_values(
            ["interval_distance", "n_cells"], ascending=[True, False]
        ).head(args.max_hit_clusters)
        wsi_path = resolve_wsi(slide_id, manifest, args.wsi_root, wsi_cache)
        image, width, height = get_thumbnail(
            slide_id, wsi_path, args.out_dir, args.thumbnail_max_side
        )
        windows = hit_windows(slide_hits, args.cluster_padding)
        cell_path = args.split_cell_dir / f"{slide_id}.tsv"
        if not cell_path.exists():
            raise FileNotFoundError(f"Missing split cell table: {cell_path}")
        slide_clusters = all_clusters[all_clusters["slide_id"] == slide_id].copy()
        if slide_clusters.empty:
            raise RuntimeError(f"No {marker['scale']} clusters for slide {slide_id}")
        polygon_labels, polygon_cluster_uids, polygon_path = get_cluster_polygon_map(
            args, str(marker["scale"]), slide_id, slide_clusters, cell_path,
            image, width, height, polygon_cache,
        )
        cells, x_col, y_col = load_marker_cells(
            cell_path, cell_types, windows, args.cell_chunksize,
            args.max_cells_per_type, args.seed + row_index,
        )
        show_he(axes[row_index, 0], image, width, height)
        draw_cluster_polygons(
            axes[row_index, 1], polygon_labels, polygon_cluster_uids, polygon_path,
            set(slide_hits["cluster_uid"].astype(str)),
        )
        draw_cells(
            axes[row_index, 2], width, height, cells,
            x_col, y_col, cell_types, args.cell_point_size,
        )
        label = manifest.set_index("slide_id").loc[slide_id, "ln_label"]
        axes[row_index, 0].text(
            -0.025, 0.5, f"{slide_id}\n{label}", transform=axes[row_index, 0].transAxes,
            ha="right", va="center", fontsize=8.5, color="#303030",
        )
        panel_rows.append(
            {
                "order": int(marker["order"]),
                "marker_id": marker["marker_id"],
                "family": marker["family"],
                "tendency": marker["tendency"],
                "scale": marker["scale"],
                "slide_id": slide_id,
                "ln_label": label,
                "hit_clusters_shown": int(len(slide_hits)),
                "marker_cells_shown": int(len(cells)),
                "wsi_path": str(wsi_path),
                "cluster_polygon_map": str(polygon_path),
            }
        )
    for column, title in enumerate(
        [
            "Original H&E",
            "Scale-matched Cell9 cluster polygons",
            "Marker-hit Cell9 cells",
        ]
    ):
        axes[0, column].set_title(title, fontsize=12, pad=8, color="#202020")
    p_value = float(marker["slide_level_p"])
    fig.suptitle(
        f"{marker['tendency']}-high | {marker['family']} | {marker['scale']} / {marker['marker_id']}\n"
        f"{marker['phenotype']} | slide-level p={p_value:.4g}\n{marker['interpretation']}",
        fontsize=13, y=0.990, color="#202020",
    )
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=6,
               markerfacecolor=CELL9_COLORS[cell_type], markeredgewidth=0,
               label=DISPLAY_NAMES[cell_type])
        for cell_type in CELL9_COLORS
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4,
        frameon=False, bbox_to_anchor=(0.5, 0.038), fontsize=8.2,
    )
    fig.text(
        0.5, 0.008,
        "Middle: root-Voronoi cluster polygons for this marker scale; color = dominant Cell9 type, black outline = marker hit. "
        "Right: marker-relevant cells after the P(Dead)>0.85 exclusion on a plain spatial canvas.",
        ha="center", va="bottom", fontsize=7.5, color="#666666",
    )
    fig.subplots_adjust(left=0.09, right=0.995, top=0.875, bottom=0.115, wspace=0.025, hspace=0.10)
    filename = (
        f"{int(marker['order']):02d}_{marker['tendency']}_{safe_name(marker['family'])}_"
        f"{marker['scale']}_{marker['marker_id']}_three_column.png"
    )
    output = args.out_dir / filename
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output, panel_rows


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    markers = require_table(args.marker_config).sort_values("order").reset_index(drop=True)
    manifest = normalize_manifest(require_table(args.slide_manifest))
    scale_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    wsi_cache: dict[str, Path] = {}
    polygon_cache: dict[tuple[str, str], tuple[np.ndarray, list[str], Path]] = {}
    figure_rows = []
    panel_rows = []
    for _, marker in markers.iterrows():
        scale = str(marker["scale"])
        if scale not in scale_cache:
            scale_cache[scale] = load_scale(args.multiscale_root, scale)
        clusters, subspaces = scale_cache[scale]
        hits = marker_hits(marker, clusters, subspaces)
        selected, slide_summary = choose_slides(
            hits, str(marker["tendency"]), manifest, args.rows_per_marker
        )
        print(
            f"[marker] {marker['marker_id']} {marker['family']} hits={len(hits)} "
            f"slides={selected}", flush=True,
        )
        output, rows = render_marker(
            args, marker, hits, clusters, selected, manifest, wsi_cache, polygon_cache
        )
        panel_rows.extend(rows)
        figure_rows.append(
            {
                "order": int(marker["order"]),
                "tendency": marker["tendency"],
                "scale": scale,
                "marker_id": marker["marker_id"],
                "family": marker["family"],
                "phenotype": marker["phenotype"],
                "slide_level_p": float(marker["slide_level_p"]),
                "n_hit_clusters_all_slides": int(len(hits)),
                "n_hit_slides": int(hits["slide_id"].nunique()) if not hits.empty else 0,
                "representative_slides": ",".join(selected),
                "figure": str(output),
            }
        )
        if not slide_summary.empty:
            summary_path = args.out_dir / (
                f"{int(marker['order']):02d}_{marker['marker_id']}_slide_hit_summary.tsv"
            )
            slide_summary.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame(figure_rows).to_csv(
        args.out_dir / "marker_three_column_figure_manifest.tsv", sep="\t", index=False
    )
    pd.DataFrame(panel_rows).to_csv(
        args.out_dir / "marker_three_column_panel_rows.tsv", sep="\t", index=False
    )
    run_manifest = {
        "stage": "export_ilc115_marker_three_column_panels",
        "marker_config": str(args.marker_config),
        "multiscale_root": str(args.multiscale_root),
        "slide_manifest": str(args.slide_manifest),
        "split_cell_dir": str(args.split_cell_dir),
        "wsi_root": str(args.wsi_root),
        "out_dir": str(args.out_dir),
        "n_markers": len(figure_rows),
        "n_panel_rows": len(panel_rows),
        "cluster_geometry_note": "root-Voronoi polygons over all scale-matched compact-cluster roots, clipped to H&E tissue foreground; marker hits outlined",
        "dead_gate": "P(Dead)>0.85 excluded; remaining eight Cell9 classes visualized",
    }
    (args.out_dir / "marker_three_column_run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(run_manifest, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
