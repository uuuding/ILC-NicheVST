#!/usr/bin/env python3
"""Visual audit of aligned H&E Cell9 hard labels against CARD spot fractions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


TYPE_COLORS = {
    "Blood_vessel": "#3182bd",
    "Fibroblast_Myofibroblast": "#e7298a",
    "Epithelial": "#fdbf11",
    "T_NK": "#2ca25f",
    "B_Plasma": "#756bb1",
    "Myeloid": "#d95f0e",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spot-table",
        type=Path,
        required=True,
        help="panel_B_pnas_spot_local_proportions.tsv from affine-aligned analysis.",
    )
    parser.add_argument(
        "--spatial-table",
        type=Path,
        required=True,
        help="panel_B_pnas_spatial_consistency_by_slide.tsv from affine-aligned analysis.",
    )
    parser.add_argument("--cell-dir", type=Path, required=True)
    parser.add_argument("--ndpi-dir", type=Path, required=True)
    parser.add_argument(
        "--examples",
        default="ST65:Epithelial,ST56:Blood_vessel,ST33:Fibroblast_Myofibroblast",
        help="Comma-separated slide_id:Cell9_type examples.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def parse_examples(text: str) -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    for item in text.split(","):
        slide_id, cell_type = item.strip().split(":", maxsplit=1)
        examples.append((slide_id, cell_type))
    return examples


def load_cells(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=["hires_x", "hires_y", "pred_type_deadprob85"],
    )
    frame["hires_x"] = pd.to_numeric(frame["hires_x"], errors="coerce")
    frame["hires_y"] = pd.to_numeric(frame["hires_y"], errors="coerce")
    return frame.dropna(subset=["hires_x", "hires_y"]).reset_index(drop=True)


def add_thumbnail(axis, thumbnail: np.ndarray) -> None:
    axis.imshow(thumbnail)
    axis.set_xticks([])
    axis.set_yticks([])


def draw_cell_map(
    axis,
    thumbnail: np.ndarray,
    cells: pd.DataFrame,
    ndpi_width: int,
    ndpi_height: int,
    cell_type: str,
) -> None:
    add_thumbnail(axis, thumbnail)
    width, height = thumbnail.shape[1], thumbnail.shape[0]
    sample = cells
    if len(sample) > 70000:
        sample = sample.sample(70000, random_state=11)
    axis.scatter(
        sample["hires_x"] / ndpi_width * width,
        sample["hires_y"] / ndpi_height * height,
        s=0.45,
        color="#4b5563",
        alpha=0.24,
        linewidths=0,
        rasterized=True,
    )
    selected = cells[cells["pred_type_deadprob85"].eq(cell_type)]
    axis.scatter(
        selected["hires_x"] / ndpi_width * width,
        selected["hires_y"] / ndpi_height * height,
        s=1.0,
        color=TYPE_COLORS[cell_type],
        alpha=0.75,
        linewidths=0,
        rasterized=True,
    )
    axis.set_title("H&E Cell9 centroids\ngray = all retained; color = selected type", fontsize=8)


def draw_spot_map(
    axis,
    thumbnail: np.ndarray,
    spots: pd.DataFrame,
    ndpi_width: int,
    ndpi_height: int,
    column: str,
    title: str,
    vmax: float,
) -> None:
    add_thumbnail(axis, thumbnail)
    width, height = thumbnail.shape[1], thumbnail.shape[0]
    values = spots[column].to_numpy(dtype=float)
    valid = np.isfinite(values)
    scatter = axis.scatter(
        spots.loc[valid, "x_ndpi"] / ndpi_width * width,
        spots.loc[valid, "y_ndpi"] / ndpi_height * height,
        c=values[valid],
        cmap="magma",
        vmin=0.0,
        vmax=vmax,
        s=7,
        alpha=0.86,
        linewidths=0,
        rasterized=True,
    )
    axis.set_title(title, fontsize=8)
    return scatter


def main() -> None:
    import openslide

    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    examples = parse_examples(args.examples)
    spots = pd.read_csv(args.spot_table, sep="\t")
    spatial = pd.read_csv(args.spatial_table, sep="\t")

    figure, axes = plt.subplots(len(examples), 4, figsize=(16, 4.1 * len(examples)), dpi=220)
    if len(examples) == 1:
        axes = np.asarray([axes])

    for row_index, (slide_id, cell_type) in enumerate(examples):
        row_axes = axes[row_index]
        card_column = f"card_common_{cell_type}"
        he_column = f"he_local_common_{cell_type}"
        slide_spots = spots[spots["slide_id"].eq(slide_id)].copy()
        if slide_spots.empty:
            raise ValueError(f"No spot records for {slide_id}")
        cells = load_cells(args.cell_dir / f"{slide_id}.tsv")
        ndpi = openslide.OpenSlide(str(args.ndpi_dir / f"{slide_id}.ndpi"))
        ndpi_width, ndpi_height = ndpi.dimensions
        thumbnail = np.asarray(ndpi.get_thumbnail((850, 850)).convert("RGB"))
        draw_cell_map(row_axes[0], thumbnail, cells, ndpi_width, ndpi_height, cell_type)

        values = np.concatenate(
            [
                slide_spots[card_column].to_numpy(dtype=float),
                slide_spots[he_column].to_numpy(dtype=float),
            ]
        )
        vmax = float(np.nanquantile(values, 0.98)) if np.isfinite(values).any() else 1.0
        vmax = max(vmax, 0.05)
        scatter = draw_spot_map(
            row_axes[1], thumbnail, slide_spots, ndpi_width, ndpi_height, card_column,
            "Visium/CARD fraction at spot", vmax,
        )
        draw_spot_map(
            row_axes[2], thumbnail, slide_spots, ndpi_width, ndpi_height, he_column,
            "H&E hard-label fraction in matching spot", vmax,
        )
        colorbar = figure.colorbar(scatter, ax=[row_axes[1], row_axes[2]], fraction=0.023, pad=0.015)
        colorbar.ax.tick_params(labelsize=7)

        x = slide_spots[card_column].to_numpy(dtype=float)
        y = slide_spots[he_column].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        metric = spatial[
            spatial["slide_id"].eq(slide_id) & spatial["cell_type"].eq(cell_type)
        ].iloc[0]
        row_axes[3].scatter(x[valid], y[valid], s=5, alpha=0.32, color=TYPE_COLORS[cell_type], linewidths=0)
        high = max(float(np.nanmax(x[valid])), float(np.nanmax(y[valid])), 0.05)
        row_axes[3].plot([0, high], [0, high], "--", lw=0.8, color="#4b5563")
        row_axes[3].set_xlim(0, high)
        row_axes[3].set_ylim(0, high)
        row_axes[3].set_xlabel("CARD fraction", fontsize=8)
        row_axes[3].set_ylabel("H&E hard-label fraction", fontsize=8)
        row_axes[3].set_title(
            f"{slide_id} {cell_type}\n"
            f"spot Spearman={metric['spearman_r']:.2f}; valid spots={int(metric['n_spots_valid'])}",
            fontsize=8,
        )
        row_axes[3].grid(color="#e5e7eb", linewidth=0.5)
        median_count = float(np.nanmedian(slide_spots["he_local_common6_cells"]))
        row_axes[0].text(
            0.01, 0.01, f"Median Common6 hard cells/spot: {median_count:.0f}",
            transform=row_axes[0].transAxes, fontsize=7, color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
        ndpi.close()

    figure.suptitle(
        "PNAS aligned visual audit: CARD spot fractions versus H&E Cell9 hard-label fractions",
        fontsize=13,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(args.out_dir / "pnas_card_vs_he_hardlabel_spot_examples.png", bbox_inches="tight")
    plt.close(figure)

    counts = spots["he_local_common6_cells"].to_numpy(dtype=float)
    slide_medians = spots.groupby("slide_id")["he_local_common6_cells"].median().sort_values()
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=220)
    axes[0].hist(np.clip(counts[np.isfinite(counts)], 0, 80), bins=np.arange(-0.5, 81.5, 1), color="#4c78a8")
    axes[0].axvline(np.nanmedian(counts), color="#b91c1c", linestyle="--", linewidth=1.2, label=f"median={np.nanmedian(counts):.0f}")
    axes[0].set_xlabel("Retained Common6 hard-classified cells per Visium spot")
    axes[0].set_ylabel("Number of spots")
    axes[0].set_title("Sparse hard-cell sampling at native Visium spot scale")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#e5e7eb", linewidth=0.6)
    axes[1].boxplot(slide_medians.to_numpy(), vert=False, widths=0.5)
    axes[1].scatter(slide_medians, np.ones(len(slide_medians)), s=15, alpha=0.55, color="#4c78a8")
    axes[1].set_yticks([])
    axes[1].set_xlabel("Per-slide median Common6 hard cells per spot")
    axes[1].set_title("Between-slide variability")
    axes[1].grid(axis="x", color="#e5e7eb", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(args.out_dir / "pnas_he_hardlabel_cells_per_spot.png", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
