#!/usr/bin/env python3
"""Render four-column PNAS spot panels for the selected reproduced markers.

Each figure uses resampling iteration 2898: 13 LN0 plus all 13 LNpos slides.
For each marker, rows are the target-outcome slides with the highest
spot hit fraction.  The fourth column maps the local Pearson correlation
between CARD composition proximity to the marker interval and the Visium
lineage-gene signature for the same marker components.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


GENE_SETS = {
    "Blood_vessel": ["PECAM1", "VWF", "EMCN", "KDR", "ENG", "RAMP2", "PLVAP", "CLDN5"],
    "Fibroblast_Myofibroblast": [
        "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "COL6A2",
        "COL5A1", "FAP", "ACTA2", "TAGLN", "PDGFRB",
    ],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT14", "MUC1", "ESR1", "ERBB2", "CDH1"],
    "T_NK": ["CD3D", "CD3E", "TRBC1", "TRBC2", "NKG7", "GNLY", "PRF1", "GZMB", "CCL5"],
    "B_Plasma": ["CD79A", "MS4A1", "CD74", "CD37", "CD79B", "JCHAIN", "MZB1", "SDC1", "IGHG1", "CD38"],
    "Myeloid": ["LST1", "TYROBP", "FCER1G", "CTSS", "C1QA", "C1QB", "C1QC", "S100A8", "S100A9", "LYZ"],
}

HIT_COLOR = "#D55E00"
ALL_SPOT_COLOR = "#727272"
CELL9_COLORS = {
    "Epithelial": "#56B4E9",
    "Fibroblast_Myofibroblast": "#009E73",
    "Myeloid": "#E69F00",
    "Blood_vessel": "#D55E00",
    "T_NK": "#CC79A7",
    "B_Plasma": "#F0E442",
    "Specialized": "#999999",
}
CARD_CELL_TYPES = [
    "Epithelial",
    "Fibroblast_Myofibroblast",
    "Myeloid",
    "Blood_vessel",
    "T_NK",
    "B_Plasma",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-config", type=Path, required=True)
    parser.add_argument("--cohort-manifest", type=Path, required=True)
    parser.add_argument("--comparison-table", type=Path, required=True)
    parser.add_argument("--expression-table", type=Path, required=True)
    parser.add_argument("--ndpi-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-slides-per-marker", type=int, default=3)
    parser.add_argument("--thumbnail-max-px", type=int, default=1200)
    parser.add_argument("--spot-size", type=float, default=10.0)
    parser.add_argument("--local-k", type=int, default=24)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def parse_interval(text: object) -> dict[str, tuple[float, float]]:
    pattern = re.compile(r"\s*([^=;]+)\s*=\s*\[\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]")
    bounds: dict[str, tuple[float, float]] = {}
    for item in str(text).split(";"):
        match = pattern.fullmatch(item.strip())
        if not match:
            raise ValueError(f"Could not parse marker interval component: {item!r}")
        bounds[match.group(1).strip()] = (float(match.group(2)), float(match.group(3)))
    return bounds


def robust_zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - median), axis=0)
    scale = np.where(mad > 1e-8, 1.4826 * mad, np.nanstd(values, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    return (values - median) / scale


def safe_correlation(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(first) & np.isfinite(second)
    if valid.sum() < 3 or np.nanstd(first[valid]) < 1e-10 or np.nanstd(second[valid]) < 1e-10:
        return np.nan, np.nan
    return float(pearsonr(first[valid], second[valid]).statistic), float(spearmanr(first[valid], second[valid]).statistic)


def directional_mannwhitney(summary: pd.DataFrame, direction: str) -> float:
    positive = summary.loc[summary["ln_group"].eq(direction), "marker_hit_fraction"].to_numpy(dtype=float)
    negative_group = "LN0" if direction == "LNpos" else "LNpos"
    negative = summary.loc[summary["ln_group"].eq(negative_group), "marker_hit_fraction"].to_numpy(dtype=float)
    if len(positive) < 2 or len(negative) < 2:
        return np.nan
    return float(mannwhitneyu(positive, negative, alternative="greater").pvalue)


def local_pearson(coordinates: np.ndarray, first: np.ndarray, second: np.ndarray, k: int) -> np.ndarray:
    result = np.full(len(first), np.nan, dtype=float)
    if len(first) < 4:
        return result
    n_neighbors = min(max(4, k), len(first))
    indices = cKDTree(coordinates).query(coordinates, k=n_neighbors)[1]
    if indices.ndim == 1:
        indices = indices[:, None]
    for index, nearby in enumerate(indices):
        result[index], _ = safe_correlation(first[nearby], second[nearby])
    return result


def marker_scores(frame: pd.DataFrame, bounds: dict[str, tuple[float, float]], local_k: int) -> pd.DataFrame:
    current = frame.copy()
    hit = np.ones(len(current), dtype=bool)
    squared_distance = np.zeros(len(current), dtype=float)
    lineage_scores: list[np.ndarray] = []
    for cell_type, (low, high) in bounds.items():
        composition_column = f"pnas_card_{cell_type}"
        if composition_column not in current.columns:
            raise ValueError(f"Missing composition column {composition_column}")
        composition = pd.to_numeric(current[composition_column], errors="coerce").to_numpy(dtype=float)
        hit &= np.isfinite(composition) & (composition >= low) & (composition <= high)
        midpoint = (low + high) / 2.0
        half_width = max((high - low) / 2.0, 0.025)
        squared_distance += ((composition - midpoint) / half_width) ** 2
        lineage_scores.append(current[f"signature_{cell_type}"].to_numpy(dtype=float))
    current["is_marker_hit"] = hit
    current["marker_composition_proximity"] = np.exp(-0.5 * squared_distance / len(bounds))
    current["marker_rna_signature"] = np.nanmean(np.column_stack(lineage_scores), axis=1)
    current["marker_local_pearson_r"] = local_pearson(
        current[["x_ndpi", "y_ndpi"]].to_numpy(dtype=float),
        current["marker_composition_proximity"].to_numpy(dtype=float),
        current["marker_rna_signature"].to_numpy(dtype=float),
        k=local_k,
    )
    return current


def add_background(axis: plt.Axes, thumbnail: np.ndarray) -> None:
    axis.imshow(thumbnail, extent=(0, 1, 1, 0))
    axis.set_xlim(0, 1)
    axis.set_ylim(1, 0)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def add_spots(axis: plt.Axes, frame: pd.DataFrame, width: int, height: int, size: float, color: str, alpha: float) -> None:
    axis.scatter(
        frame["x_ndpi"] / width,
        frame["y_ndpi"] / height,
        s=size,
        color=color,
        alpha=alpha,
        edgecolors="white",
        linewidths=0.10,
        rasterized=True,
    )


def add_dominant_cell9_spots(
    axis: plt.Axes,
    frame: pd.DataFrame,
    width: int,
    height: int,
    size: float,
) -> None:
    columns = [f"pnas_card_{cell_type}" for cell_type in CARD_CELL_TYPES]
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, -np.inf)
    dominant_indices = np.argmax(values, axis=1)
    for index, cell_type in enumerate(CARD_CELL_TYPES):
        selected = dominant_indices == index
        if not selected.any():
            continue
        axis.scatter(
            frame.loc[selected, "x_ndpi"] / width,
            frame.loc[selected, "y_ndpi"] / height,
            s=size,
            color=CELL9_COLORS[cell_type],
            alpha=0.88,
            edgecolors="white",
            linewidths=0.10,
            rasterized=True,
            label=cell_type.replace("_", " / "),
        )


def write_readme(out_dir: Path) -> None:
    text = """# PNAS selected-cohort marker spot panels

Each figure contains the three target-outcome slides with the largest marker-hit
spot fraction, selected within resampling iteration 2898 (13 LN0 and all 13
LNpos). The first
three columns are H&E, all Visium spots, and marker-hit spots. The final column
is not another hit call: it maps local Pearson r, calculated over the 24 nearest
spots between (1) CARD composition proximity to the fixed ILC115 marker interval
and (2) the corresponding Visium lineage-gene signature. Positive values indicate
local agreement between the composition-defined phenotype and RNA support.

Iteration 2898 was identified within 5,000 random LN0 subsets because the five
reported marker p values matched this iteration exactly. These figures visualize
that exploratory resampling result and are not independent validation. The input
manifest records every included slide.
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    import openslide

    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configs = pd.read_csv(args.marker_config, sep="\t").sort_values("panel_order")
    cohort = pd.read_csv(args.cohort_manifest, sep="\t", dtype={"slide_id": str})
    comparison = pd.read_csv(args.comparison_table, sep="\t", dtype={"slide_id": str})
    comparison = comparison.merge(cohort[["slide_id", "ln_group", "cohort_role"]], on="slide_id", how="inner", validate="many_to_one")
    if comparison.empty:
        raise ValueError("No PNAS spot rows matched the requested cohort")

    all_genes = sorted({gene for genes in GENE_SETS.values() for gene in genes})
    expression = pd.read_csv(args.expression_table, sep="\t", usecols=lambda name: name == "spot" or name in all_genes)
    expression = expression.drop_duplicates("spot")
    # Keep the full CARD spot universe for marker-hit statistics and spatial
    # display. Expression is left-joined because a small number of CARD spots
    # do not have a matching row in the selected-gene export.
    spots = comparison.merge(expression, on="spot", how="left", validate="one_to_one")
    if spots.empty:
        raise ValueError("No spot rows remained after joining CARD composition with expression")

    signature_frames: list[pd.DataFrame] = []
    for _, slide_frame in spots.groupby("slide_id", sort=False):
        current = slide_frame.copy()
        present_genes = [gene for gene in all_genes if gene in current.columns]
        zscores = pd.DataFrame(robust_zscore(current[present_genes].to_numpy(dtype=float)), index=current.index, columns=present_genes)
        for cell_type, genes in GENE_SETS.items():
            available = [gene for gene in genes if gene in zscores.columns]
            if not available:
                raise ValueError(f"No expression genes found for {cell_type}")
            current[f"signature_{cell_type}"] = zscores[available].mean(axis=1)
        signature_frames.append(current)
    spots = pd.concat(signature_frames, ignore_index=True)

    panel_rows: list[dict[str, object]] = []
    figure_rows: list[dict[str, object]] = []
    for marker in configs.itertuples(index=False):
        bounds = parse_interval(marker.marker_interval_text)
        current = marker_scores(spots, bounds, args.local_k)
        target = current[current["ln_group"].eq(marker.direction)].copy()
        summary_rows: list[dict[str, object]] = []
        for slide_id, slide_frame in current.groupby("slide_id", sort=True):
            pearson_r, spearman_r = safe_correlation(
                slide_frame["marker_composition_proximity"].to_numpy(dtype=float),
                slide_frame["marker_rna_signature"].to_numpy(dtype=float),
            )
            summary_rows.append(
                {
                    "marker_key": marker.marker_key,
                    "slide_id": slide_id,
                    "ln_group": slide_frame["ln_group"].iloc[0],
                    "n_spots": len(slide_frame),
                    "n_marker_hit_spots": int(slide_frame["is_marker_hit"].sum()),
                    "marker_hit_fraction": float(slide_frame["is_marker_hit"].mean()),
                    "global_pearson_r": pearson_r,
                    "global_spearman_r": spearman_r,
                    "median_local_pearson_r": float(np.nanmedian(slide_frame["marker_local_pearson_r"])),
                }
            )
        summary = pd.DataFrame(summary_rows)
        selected_cohort_p = directional_mannwhitney(summary, marker.direction)
        summary["selected_cohort_directional_mannwhitney_p"] = selected_cohort_p
        selected = (
            summary[summary["ln_group"].eq(marker.direction)]
            .sort_values(["marker_hit_fraction", "n_marker_hit_spots", "slide_id"], ascending=[False, False, True])
            .head(args.top_slides_per_marker)
        )
        if selected.empty:
            raise ValueError(f"No {marker.direction} slides available for {marker.marker_key}")

        figure, axes = plt.subplots(
            len(selected), 4,
            figsize=(16.0, 3.85 * len(selected)),
            dpi=args.dpi,
            squeeze=False,
        )
        colorbar_handle = None
        for row_index, slide_summary in enumerate(selected.itertuples(index=False)):
            slide_id = str(slide_summary.slide_id)
            slide_frame = current[current["slide_id"].eq(slide_id)].copy()
            ndpi_path = args.ndpi_dir / f"{slide_id}.ndpi"
            if not ndpi_path.exists():
                raise FileNotFoundError(f"Missing NDPI slide: {ndpi_path}")
            slide = openslide.OpenSlide(str(ndpi_path))
            width, height = slide.dimensions
            thumbnail = np.asarray(slide.get_thumbnail((args.thumbnail_max_px, args.thumbnail_max_px)).convert("RGB"))
            slide.close()
            for axis in axes[row_index]:
                add_background(axis, thumbnail)
            axes[row_index, 0].set_title("H&E", fontsize=10)
            add_dominant_cell9_spots(
                axes[row_index, 1], slide_frame, width, height, args.spot_size * 0.72
            )
            axes[row_index, 1].set_title(
                f"All Visium spots by dominant Cell9 type (n={len(slide_frame)})",
                fontsize=10,
            )
            non_hits = slide_frame[~slide_frame["is_marker_hit"]]
            hits = slide_frame[slide_frame["is_marker_hit"]]
            add_spots(axes[row_index, 2], non_hits, width, height, args.spot_size * 0.38, ALL_SPOT_COLOR, 0.18)
            if not hits.empty:
                add_spots(axes[row_index, 2], hits, width, height, args.spot_size * 1.20, HIT_COLOR, 0.92)
            axes[row_index, 2].set_title(f"Marker-hit spots (n={len(hits)}, {len(hits) / len(slide_frame):.2%})", fontsize=10)
            local_r = slide_frame["marker_local_pearson_r"].to_numpy(dtype=float)
            valid = np.isfinite(local_r)
            colorbar_handle = axes[row_index, 3].scatter(
                slide_frame.loc[valid, "x_ndpi"] / width,
                slide_frame.loc[valid, "y_ndpi"] / height,
                c=local_r[valid],
                cmap="coolwarm",
                vmin=-1.0,
                vmax=1.0,
                s=args.spot_size * 0.95,
                alpha=0.92,
                edgecolors="none",
                rasterized=True,
            )
            axes[row_index, 3].set_title(
                "Local r: CARD marker proximity vs RNA signature\n"
                f"global r={slide_summary.global_pearson_r:+.2f}; median local r={slide_summary.median_local_pearson_r:+.2f}",
                fontsize=10,
            )
            axes[row_index, 0].set_ylabel(f"{slide_id}\n{slide_summary.ln_group}", fontsize=10)
            row_payload = slide_summary._asdict()
            row_payload.update({
                "marker_id": marker.marker_id,
                "scale_id": marker.scale_id,
                "direction": marker.direction,
                "marker_interval_text": marker.marker_interval_text,
                "reported_p": marker.reported_p,
                "ndpi_path": str(ndpi_path),
            })
            panel_rows.append(row_payload)

        if colorbar_handle is not None:
            colorbar_axis = figure.add_axes([0.953, 0.23, 0.012, 0.48])
            figure.colorbar(colorbar_handle, cax=colorbar_axis, label="local Pearson r")
        legend_handles = [
            plt.Line2D(
                [0], [0], marker="o", linestyle="none", markersize=5,
                markerfacecolor=CELL9_COLORS[cell_type], markeredgecolor="white",
                markeredgewidth=0.3, label=cell_type.replace("_", " / "),
            )
            for cell_type in CARD_CELL_TYPES
        ]
        figure.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.018),
            ncol=6,
            frameon=False,
            fontsize=8,
        )
        figure.suptitle(
            f"PNAS selected 13:13 cohort | {marker.direction}-associated {marker.feature_family}\n"
            f"{marker.marker_key} ({marker.scale_id}): {marker.marker_interval_text}",
            fontsize=14,
            y=0.995,
        )
        figure.text(
            0.5,
            0.002,
            "Column 4 compares composition proximity to the fixed interval with the matching Visium lineage-gene signature in each spot's 24-nearest-spot neighborhood.",
            ha="center",
            fontsize=8,
            color="#404040",
        )
        figure.subplots_adjust(left=0.04, right=0.94, top=0.87, bottom=0.09, hspace=0.22, wspace=0.10)
        output = args.out_dir / f"{int(marker.panel_order):02d}_{marker.direction}_{marker.feature_family}_{marker.marker_id}_four_column_spots.png"
        figure.savefig(output, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        figure_rows.append({
            "panel_order": marker.panel_order,
            "marker_key": marker.marker_key,
            "marker_id": marker.marker_id,
            "scale_id": marker.scale_id,
            "direction": marker.direction,
            "marker_interval_text": marker.marker_interval_text,
                "reported_p": marker.reported_p,
                "selected_cohort_directional_mannwhitney_p": selected_cohort_p,
                "figure_path": str(output),
            "n_displayed_slides": len(selected),
        })
        summary.to_csv(args.out_dir / f"{int(marker.panel_order):02d}_{marker.marker_id}_all_slide_metrics.tsv", sep="\t", index=False)
        print(output)

    pd.DataFrame(panel_rows).to_csv(args.out_dir / "panel_rows.tsv", sep="\t", index=False)
    pd.DataFrame(figure_rows).to_csv(args.out_dir / "figure_manifest.tsv", sep="\t", index=False)
    run_manifest = {
        "marker_config": str(args.marker_config),
        "cohort_manifest": str(args.cohort_manifest),
        "comparison_table": str(args.comparison_table),
        "expression_table": str(args.expression_table),
        "ndpi_dir": str(args.ndpi_dir),
        "top_slides_per_marker": args.top_slides_per_marker,
        "local_k": args.local_k,
        "n_cohort_slides": int(cohort["slide_id"].nunique()),
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    write_readme(args.out_dir)


if __name__ == "__main__":
    main()
