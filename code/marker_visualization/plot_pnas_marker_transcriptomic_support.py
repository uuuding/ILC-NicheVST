#!/usr/bin/env python3
"""Plot H&E marker-hit spots alongside PNAS Visium stromal expression."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


FIBROBLAST_GENES = [
    "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "COL6A2",
    "COL5A1", "FAP", "ACTA2", "TAGLN", "PDGFRB",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment-table", type=Path, required=True)
    parser.add_argument("--gene-by-slide-table", type=Path, required=True)
    parser.add_argument("--expression-table", type=Path, required=True)
    parser.add_argument("--ndpi-spot-table", type=Path, required=True)
    parser.add_argument("--ndpi-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--marker-keys", default="P16_mid_v3_KDM00079,P17_mid_v3_KDM00173")
    parser.add_argument("--top-slides-per-marker", type=int, default=4)
    parser.add_argument("--thumbnail-max-px", type=int, default=1100)
    parser.add_argument("--spot-size", type=float, default=8.0)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def robust_zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - median), axis=0)
    scale = np.where(mad > 1e-8, 1.4826 * mad, np.nanstd(values, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    return (values - median) / scale


def add_background(axis: plt.Axes, thumbnail: np.ndarray) -> None:
    axis.imshow(thumbnail, extent=(0, 1, 1, 0))
    axis.set_xlim(0, 1)
    axis.set_ylim(1, 0)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def expression_scatter(
    axis: plt.Axes,
    spots: pd.DataFrame,
    column: str,
    width: int,
    height: int,
    spot_size: float,
    title: str,
) -> None:
    values = pd.to_numeric(spots[column], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        axis.set_title(f"{title}\n(no values)", fontsize=9)
        return
    low, high = np.nanquantile(values[valid], [0.05, 0.95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(np.nanmin(values[valid])), float(np.nanmax(values[valid]) + 1e-8)
    scatter = axis.scatter(
        spots.loc[valid, "x_ndpi"] / width,
        spots.loc[valid, "y_ndpi"] / height,
        c=values[valid],
        s=spot_size,
        cmap="magma",
        vmin=low,
        vmax=high,
        edgecolors="none",
        alpha=0.88,
        rasterized=True,
    )
    axis.set_title(title, fontsize=9)
    plt.colorbar(scatter, ax=axis, fraction=0.040, pad=0.015)


def main() -> None:
    import openslide

    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    marker_keys = [value.strip() for value in args.marker_keys.split(",") if value.strip()]
    assignments = pd.read_csv(args.assignment_table, sep="\t", dtype={"slide_id": str})
    assignments = assignments[assignments["marker_key"].isin(marker_keys)].copy()
    assignments["is_hit"] = assignments["is_hit"].astype(str).str.lower().isin({"true", "1"})

    gene_by_slide = pd.read_csv(args.gene_by_slide_table, sep="\t", dtype={"slide_id": str})
    gene_by_slide = gene_by_slide[
        gene_by_slide["marker_key"].isin(marker_keys)
        & gene_by_slide["gene"].isin({"LUM", "COL1A1"})
    ].copy()
    rankings = (
        gene_by_slide.groupby(["marker_key", "slide_id"], as_index=False)["hit_minus_control"]
        .mean()
        .sort_values(["marker_key", "hit_minus_control"], ascending=[True, False])
    )

    expression_columns = ["spot", "LUM", "COL1A1", *FIBROBLAST_GENES]
    expression_columns = list(dict.fromkeys(expression_columns))
    expression = pd.read_csv(args.expression_table, sep="\t", usecols=expression_columns)
    coordinates = pd.read_csv(
        args.ndpi_spot_table,
        sep="\t",
        usecols=["spot", "slide_id", "x_ndpi", "y_ndpi"],
        dtype={"slide_id": str},
    ).drop_duplicates("spot")
    spots = coordinates.merge(expression, on="spot", how="inner", validate="one_to_one")

    manifest_rows: list[dict[str, object]] = []
    for marker_key in marker_keys:
        selected = rankings[rankings["marker_key"].eq(marker_key)].head(args.top_slides_per_marker)
        slide_ids = selected["slide_id"].tolist()
        if not slide_ids:
            continue
        figure, axes = plt.subplots(
            len(slide_ids), 5,
            figsize=(17.5, 3.35 * len(slide_ids)),
            dpi=args.dpi,
            squeeze=False,
        )
        for row_index, slide_id in enumerate(slide_ids):
            slide_spots = spots[spots["slide_id"].eq(slide_id)].copy()
            slide_assignment = assignments[
                assignments["marker_key"].eq(marker_key)
                & assignments["slide_id"].eq(slide_id)
            ][["spot", "is_hit"]]
            slide_spots = slide_spots.merge(slide_assignment, on="spot", how="left")
            slide_spots["is_hit"] = slide_spots["is_hit"].fillna(False).astype(bool)
            present_fib = [gene for gene in FIBROBLAST_GENES if gene in slide_spots.columns]
            slide_spots["CAF_stromal_score"] = robust_zscore(
                slide_spots[present_fib].to_numpy(dtype=float)
            ).mean(axis=1)

            ndpi_path = args.ndpi_dir / f"{slide_id}.ndpi"
            slide = openslide.OpenSlide(str(ndpi_path))
            width, height = slide.dimensions
            thumbnail = np.asarray(
                slide.get_thumbnail((args.thumbnail_max_px, args.thumbnail_max_px)).convert("RGB")
            )
            slide.close()
            for axis in axes[row_index]:
                add_background(axis, thumbnail)
            axes[row_index, 0].set_title(f"{slide_id} H&E", fontsize=9)

            non_hit = ~slide_spots["is_hit"].to_numpy(dtype=bool)
            axes[row_index, 1].scatter(
                slide_spots.loc[non_hit, "x_ndpi"] / width,
                slide_spots.loc[non_hit, "y_ndpi"] / height,
                s=max(1.5, args.spot_size * 0.45),
                color="#A6ADB4",
                alpha=0.30,
                edgecolors="none",
                rasterized=True,
            )
            axes[row_index, 1].scatter(
                slide_spots.loc[slide_spots["is_hit"], "x_ndpi"] / width,
                slide_spots.loc[slide_spots["is_hit"], "y_ndpi"] / height,
                s=args.spot_size,
                color="#00A67E",
                alpha=0.90,
                edgecolors="white",
                linewidths=0.12,
                rasterized=True,
            )
            n_hit = int(slide_spots["is_hit"].sum())
            axes[row_index, 1].set_title(f"Marker-hit spots (n={n_hit})", fontsize=9)
            expression_scatter(
                axes[row_index, 2], slide_spots, "LUM", width, height,
                args.spot_size, "LUM normalized expression",
            )
            expression_scatter(
                axes[row_index, 3], slide_spots, "COL1A1", width, height,
                args.spot_size, "COL1A1 normalized expression",
            )
            expression_scatter(
                axes[row_index, 4], slide_spots, "CAF_stromal_score", width, height,
                args.spot_size, "CAF/stromal gene-set score",
            )
            marker_difference = float(
                selected.loc[selected["slide_id"].eq(slide_id), "hit_minus_control"].iloc[0]
            )
            axes[row_index, 0].set_ylabel(
                f"mean(LUM,COL1A1)\nhit-control={marker_difference:+.3f}",
                fontsize=8,
            )
            manifest_rows.append(
                {
                    "marker_key": marker_key,
                    "slide_id": slide_id,
                    "n_hit_spots": n_hit,
                    "selection_score_mean_LUM_COL1A1_difference": marker_difference,
                    "ndpi_path": str(ndpi_path),
                }
            )

        figure.suptitle(
            f"PNAS transcriptomic support for ILC115 marker {marker_key}",
            fontsize=13,
            y=0.998,
        )
        figure.tight_layout(rect=(0.01, 0.01, 0.99, 0.985), h_pad=0.7, w_pad=0.8)
        output = args.out_dir / f"{marker_key}_top_spatial_transcriptomic_support.png"
        figure.savefig(output, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        print(output)

    pd.DataFrame(manifest_rows).to_csv(
        args.out_dir / "pnas_marker_transcriptomic_support_figure_manifest.tsv",
        sep="\t",
        index=False,
    )


if __name__ == "__main__":
    main()
