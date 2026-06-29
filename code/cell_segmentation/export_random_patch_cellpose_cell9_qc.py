#!/usr/bin/env python3
"""Random patch-level QC for Cellpose segmentation and Cell9 classification.

The script streams a large cell table, reservoir-samples complete patch groups,
and renders patch images with segmentation masks and Cell9 class colors.
"""

from __future__ import annotations

import argparse
import math
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


CELL9_TYPES = [
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
    "Specialized",
    "Melanocyte",
    "Dead",
]

NON_DEAD_TYPES = [cell_type for cell_type in CELL9_TYPES if cell_type != "Dead"]

COLORS = {
    "T_NK": "#1B9E77",
    "B_Plasma": "#66C2A4",
    "Myeloid": "#E6A700",
    "Blood_vessel": "#FF7F00",
    "Fibroblast_Myofibroblast": "#E7298A",
    "Epithelial": "#6A3D9A",
    "Specialized": "#E78AC3",
    "Melanocyte": "#17BECF",
    "Dead": "#9ECAE1",
}

ABBREV = {
    "T_NK": "T/NK",
    "B_Plasma": "B/Pl",
    "Myeloid": "Mye",
    "Blood_vessel": "BV",
    "Fibroblast_Myofibroblast": "Fib",
    "Epithelial": "Epi",
    "Specialized": "Spec",
    "Melanocyte": "Mel",
    "Dead": "Dead",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--n-patches", type=int, default=36)
    parser.add_argument("--min-cells", type=int, default=25)
    parser.add_argument("--chunksize", type=int, default=800_000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--stratify-col", default="")
    parser.add_argument(
        "--per-stratum",
        default="",
        help="Optional comma-separated counts, e.g. ILC10_pilot=18,ILC50_new=18.",
    )
    parser.add_argument("--dead-prob-threshold", type=float, default=0.85)
    parser.add_argument("--grid-cols", type=int, default=6)
    parser.add_argument("--individual-dpi", type=int, default=170)
    parser.add_argument("--grid-dpi", type=int, default=190)
    parser.add_argument("--mask-alpha", type=float, default=0.26)
    parser.add_argument("--point-size", type=float, default=8.0)
    parser.add_argument("--sep", default="\t")
    return parser.parse_args()


def read_header(path: Path, sep: str) -> list[str]:
    return pd.read_csv(path, sep=sep, nrows=0).columns.tolist()


def parse_per_stratum(text: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Bad --per-stratum item: {item!r}")
        key, value = item.split("=", 1)
        result[key.strip()] = int(value)
    return result


def needed_columns(header: list[str], stratify_col: str) -> list[str]:
    wanted = [
        "slide_id",
        "patch_id",
        "patch_path",
        "mask_path",
        "instance_id",
        "center_x",
        "center_y",
        "cell_area_px",
        "pred_type",
        "pred_confidence",
        "prob_Dead",
    ]
    wanted.extend(f"prob_{cell_type}" for cell_type in NON_DEAD_TYPES)
    if stratify_col:
        wanted.append(stratify_col)
    return [col for col in wanted if col in header]


def derive_dead85_type(frame: pd.DataFrame, threshold: float) -> pd.Series:
    prob_cols = [f"prob_{cell_type}" for cell_type in NON_DEAD_TYPES if f"prob_{cell_type}" in frame.columns]
    if "prob_Dead" not in frame.columns or not prob_cols:
        return frame.get("pred_type", pd.Series(["Unknown"] * len(frame), index=frame.index)).astype(str)

    probs = frame[prob_cols].apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    best = probs.idxmax(axis=1).str.replace("prob_", "", regex=False)
    dead_prob = pd.to_numeric(frame["prob_Dead"], errors="coerce").fillna(0.0)
    return pd.Series(np.where(dead_prob > threshold, "Dead", best), index=frame.index)


def complete_patch_groups(chunks: list[pd.DataFrame], patch_col: str) -> tuple[list[pd.DataFrame], pd.DataFrame | None]:
    if not chunks:
        return [], None
    frame = pd.concat(chunks, ignore_index=True)
    if frame.empty:
        return [], None
    patch_values = frame[patch_col].astype(str)
    last_patch = patch_values.iloc[-1]
    is_last = patch_values == last_patch
    carry = frame[is_last].copy()
    body = frame[~is_last].copy()
    groups = [group.copy() for _, group in body.groupby(patch_col, sort=False)]
    return groups, carry


def patch_record(group: pd.DataFrame, stratify_col: str, threshold: float) -> dict:
    group = group.copy()
    group["display_type"] = derive_dead85_type(group, threshold)
    counts = Counter(group["display_type"].astype(str))
    dead_count = counts.get("Dead", 0)
    top_type, top_count = counts.most_common(1)[0]
    first = group.iloc[0]
    record = {
        "patch_id": str(first.get("patch_id", "")),
        "slide_id": str(first.get("slide_id", "")),
        "patch_path": str(first.get("patch_path", "")),
        "mask_path": str(first.get("mask_path", "")),
        "n_cells": int(len(group)),
        "dead85_count": int(dead_count),
        "dead85_fraction": float(dead_count / max(1, len(group))),
        "top_type": str(top_type),
        "top_type_count": int(top_count),
        "top_type_fraction": float(top_count / max(1, len(group))),
        "stratum": str(first.get(stratify_col, "all")) if stratify_col else "all",
        "cells": group,
    }
    return record


def reservoir_add(
    reservoirs: dict[str, list[dict]],
    seen: dict[str, int],
    record: dict,
    targets: dict[str, int],
    default_target: int,
    rng: random.Random,
) -> None:
    stratum = str(record["stratum"])
    target = targets.get(stratum, default_target)
    if target <= 0:
        return
    seen[stratum] += 1
    bucket = reservoirs[stratum]
    if len(bucket) < target:
        bucket.append(record)
        return
    idx = rng.randrange(seen[stratum])
    if idx < target:
        bucket[idx] = record


def sample_patches(args: argparse.Namespace) -> tuple[list[dict], dict[str, int]]:
    header = read_header(args.cell_table, args.sep)
    stratify_col = args.stratify_col if args.stratify_col in header else ""
    targets = parse_per_stratum(args.per_stratum)
    if targets and not stratify_col:
        raise ValueError("--per-stratum requires a valid --stratify-col")

    usecols = needed_columns(header, stratify_col)
    if "patch_id" not in usecols:
        raise ValueError("cell table must contain patch_id")
    rng = random.Random(args.seed)
    default_target = args.n_patches if not targets else 0
    reservoirs: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    carry: pd.DataFrame | None = None

    reader = pd.read_csv(args.cell_table, sep=args.sep, usecols=usecols, chunksize=args.chunksize)
    for chunk_index, chunk in enumerate(reader, start=1):
        chunks = []
        if carry is not None and not carry.empty:
            chunks.append(carry)
        chunks.append(chunk)
        groups, carry = complete_patch_groups(chunks, "patch_id")
        for group in groups:
            if len(group) < args.min_cells:
                continue
            record = patch_record(group, stratify_col, args.dead_prob_threshold)
            if not Path(record["patch_path"]).exists() or not Path(record["mask_path"]).exists():
                continue
            reservoir_add(reservoirs, seen, record, targets, default_target, rng)
        if chunk_index % 25 == 0:
            print(f"[scan] chunks={chunk_index} seen={dict(seen)} selected={sum(len(v) for v in reservoirs.values())}", flush=True)

    if carry is not None and len(carry) >= args.min_cells:
        record = patch_record(carry, stratify_col, args.dead_prob_threshold)
        if Path(record["patch_path"]).exists() and Path(record["mask_path"]).exists():
            reservoir_add(reservoirs, seen, record, targets, default_target, rng)

    records = []
    for stratum in sorted(reservoirs):
        records.extend(reservoirs[stratum])
    rng.shuffle(records)
    if not targets:
        records = records[: args.n_patches]
    return records, dict(seen)


def hex_to_rgb01(hex_color: str) -> np.ndarray:
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def load_image_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, 512 * 1024 * 1024)
    PngImagePlugin.MAX_TEXT_MEMORY = max(PngImagePlugin.MAX_TEXT_MEMORY, 1024 * 1024 * 1024)
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def load_mask(path: str) -> np.ndarray:
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(np.int64, copy=False)


def make_overlay(image: np.ndarray, mask: np.ndarray, cells: pd.DataFrame, alpha: float) -> np.ndarray:
    base = image.astype(np.float32) / 255.0
    overlay = base.copy()
    if "instance_id" not in cells.columns:
        return overlay

    label_to_type = {}
    for _, row in cells.iterrows():
        try:
            label = int(row["instance_id"])
        except Exception:
            continue
        label_to_type[label] = str(row.get("display_type", "Unknown"))

    color_layer = np.zeros_like(base)
    colored = np.zeros(mask.shape, dtype=bool)
    for label, cell_type in label_to_type.items():
        if label <= 0:
            continue
        region = mask == label
        if not region.any():
            continue
        color_layer[region] = hex_to_rgb01(COLORS.get(cell_type, "#FFFFFF"))
        colored |= region

    overlay[colored] = (1.0 - alpha) * overlay[colored] + alpha * color_layer[colored]
    edge = (mask > 0) & (
        (mask != np.roll(mask, 1, axis=0))
        | (mask != np.roll(mask, -1, axis=0))
        | (mask != np.roll(mask, 1, axis=1))
        | (mask != np.roll(mask, -1, axis=1))
    )
    overlay[edge] = 0.05
    return np.clip(overlay, 0, 1)


def patch_title(record: dict) -> str:
    slide = record["slide_id"]
    if len(slide) > 19:
        slide = slide[:18] + "..."
    title = (
        f"{record['stratum']} | {slide}\n"
        f"n={record['n_cells']} dead85={record['dead85_fraction']:.0%} "
        f"top={ABBREV.get(record['top_type'], record['top_type'])}({record['top_type_fraction']:.0%})"
    )
    return title


def draw_patch(ax: plt.Axes, record: dict, args: argparse.Namespace, show_title: bool = True) -> None:
    image = load_image_rgb(record["patch_path"])
    mask = load_mask(record["mask_path"])
    cells = record["cells"].copy()
    overlay = make_overlay(image, mask, cells, args.mask_alpha)
    ax.imshow(overlay)

    for cell_type, group in cells.groupby("display_type", sort=False):
        if "center_x" not in group.columns or "center_y" not in group.columns:
            continue
        x = pd.to_numeric(group["center_x"], errors="coerce")
        y = pd.to_numeric(group["center_y"], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.any():
            ax.scatter(
                x[ok],
                y[ok],
                s=args.point_size,
                c=COLORS.get(str(cell_type), "#FFFFFF"),
                edgecolors="white",
                linewidths=0.18,
                alpha=0.82,
            )
    if show_title:
        ax.set_title(patch_title(record), fontsize=7, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)


def save_individual(record: dict, args: argparse.Namespace, index: int) -> Path:
    fig, ax = plt.subplots(figsize=(4.0, 4.25), dpi=args.individual_dpi)
    draw_patch(ax, record, args, show_title=True)
    fig.tight_layout(pad=0.2)
    path = args.out_dir / "individual_patches" / f"patch_qc_{index:03d}_{record['patch_id']}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_grid(records: list[dict], args: argparse.Namespace) -> Path:
    cols = max(1, int(args.grid_cols))
    rows = math.ceil(len(records) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.25, rows * 2.45), dpi=args.grid_dpi)
    axes_arr = np.asarray(axes).reshape(rows, cols)
    for ax in axes_arr.ravel():
        ax.axis("off")
    for idx, record in enumerate(records):
        ax = axes_arr.ravel()[idx]
        ax.axis("on")
        draw_patch(ax, record, args, show_title=True)

    handles = [
        Line2D([0], [0], marker="o", color="none", label=f"{ABBREV.get(t, t)}={t}", markerfacecolor=COLORS[t], markersize=5)
        for t in CELL9_TYPES
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.suptitle(
        "Random patch QC: Cellpose mask outlines + Cell9 dead85-gated labels",
        fontsize=12,
        y=0.996,
    )
    fig.text(
        0.5,
        0.024,
        textwrap.fill(
            f"Dead gate shown here: prob_Dead > {args.dead_prob_threshold:g} => Dead; otherwise highest non-Dead Cell9 probability. "
            "Colored translucent regions follow mask instances; dots are cell centers.",
            150,
        ),
        ha="center",
        va="bottom",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.985), pad=0.28)
    path = args.out_dir / f"random_patch_cellpose_cell9_qc_n{len(records)}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_manifest(records: list[dict], seen: dict[str, int], args: argparse.Namespace) -> Path:
    rows = []
    for idx, record in enumerate(records, start=1):
        row = {key: value for key, value in record.items() if key != "cells"}
        row["index"] = idx
        row["seen_complete_patches_in_stratum"] = seen.get(str(record["stratum"]), 0)
        rows.append(row)
    manifest = pd.DataFrame(rows)
    path = args.out_dir / "random_patch_cellpose_cell9_qc_manifest.tsv"
    manifest.to_csv(path, sep=args.sep, index=False)
    return path


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records, seen = sample_patches(args)
    if not records:
        raise RuntimeError("No patch records selected.")
    individual_paths = [save_individual(record, args, idx) for idx, record in enumerate(records, start=1)]
    grid_path = save_grid(records, args)
    manifest_path = write_manifest(records, seen, args)
    print(f"selected={len(records)}")
    print(f"seen={seen}")
    print(f"grid={grid_path}")
    print(f"manifest={manifest_path}")
    print(f"individual_dir={individual_paths[0].parent if individual_paths else ''}")


if __name__ == "__main__":
    main()
