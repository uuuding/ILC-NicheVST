#!/usr/bin/env python3
"""Summarize Cell9 proportions overall and relative to predicted tumor regions."""

from __future__ import annotations

import argparse
import json
import math
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu


CELL_TYPES = [
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
    "Specialized",
    "Melanocyte",
]
CELL_LABELS = ["T/NK", "B/Plasma", "Myeloid", "Vessel", "Fib/CAF", "Epithelial", "Specialized", "Melanocyte"]
REGIONS = ["overall", "tumor", "non_tumor", "boundary"]
COMPARTMENTS = ["core", "margin", "non"]
DISTANCE_BINS = ["outside_far", "outside_mid", "outside_near", "inside_near", "inside_mid", "inside_far"]
DISTANCE_LABELS = ["<-2", "-2 to -1", "-1 to 0", "0 to 1", "1 to 2", ">2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-tsv", required=True, type=Path)
    parser.add_argument("--cell-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--tumor-grid-dir", type=Path)
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--positive-label", default="LNpos")
    parser.add_argument("--negative-label", default="LN0")
    parser.add_argument("--tumor-threshold", type=float, default=0.5)
    parser.add_argument("--dead-prob-threshold", type=float, default=0.85)
    parser.add_argument("--min-grid-tissue-fraction", type=float, default=0.05)
    parser.add_argument("--boundary-width-grid-steps", type=float, default=1.0)
    parser.add_argument("--max-map-distance-grid-steps", type=float, default=2.0)
    parser.add_argument("--chunksize", type=int, default=400_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def canonical_slide_id(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_").lower()


def infer_grid_spacing(grid: pd.DataFrame) -> float:
    diffs: list[float] = []
    for col in ("center_x", "center_y"):
        values = np.sort(pd.to_numeric(grid[col], errors="coerce").dropna().unique())
        positive = np.diff(values)
        positive = positive[positive > 0]
        if len(positive):
            diffs.append(float(np.median(positive)))
    if not diffs:
        raise ValueError("cannot infer tumor grid spacing")
    return float(np.median(diffs))


def bh_adjust(values: pd.Series) -> np.ndarray:
    p = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def locate_tables(directory: Path, suffix: str = ".tsv") -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in directory.glob(f"*{suffix}"):
        name = path.stem
        for ending in ("_tumor_probability_grid",):
            if name.endswith(ending):
                name = name[: -len(ending)]
        key = canonical_slide_id(name)
        if key.startswith("split_deadprob85") or key.startswith("all_tumor_probability"):
            continue
        index[key] = path
    return index


def load_grid(path: Path, min_tissue: float) -> pd.DataFrame:
    wanted = {"center_x", "center_y", "tumor_probability", "tumor_pred", "tissue_fraction", "empty_crop"}
    grid = pd.read_csv(path, sep="\t", usecols=lambda col: col in wanted)
    if "empty_crop" in grid:
        grid = grid[pd.to_numeric(grid["empty_crop"], errors="coerce").fillna(1.0) <= 0]
    if "tissue_fraction" in grid:
        grid = grid[pd.to_numeric(grid["tissue_fraction"], errors="coerce").fillna(0.0) >= min_tissue]
    required = {"center_x", "center_y", "tumor_probability"}
    missing = required - set(grid.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return grid.dropna(subset=list(required)).copy()


def empty_counts() -> dict[str, dict[str, int]]:
    return {region: {cell_type: 0 for cell_type in CELL_TYPES} for region in REGIONS}


def empty_compartment_counts() -> dict[str, dict[str, int]]:
    return {region: {cell_type: 0 for cell_type in CELL_TYPES} for region in COMPARTMENTS}


def count_values(target: dict[str, int], values: pd.Series) -> None:
    for cell_type, count in values.value_counts().items():
        if cell_type in target:
            target[cell_type] += int(count)


def process_slide(task: dict[str, object]) -> dict[str, object]:
    slide_id = str(task["slide_id"])
    cell_path = Path(str(task["cell_path"]))
    grid_path = Path(str(task["grid_path"])) if task.get("grid_path") else None
    chunksize = int(task["chunksize"])
    dead_threshold = float(task["dead_threshold"])
    tumor_threshold = float(task["tumor_threshold"])
    boundary_steps = float(task["boundary_steps"])
    max_map_steps = float(task["max_map_steps"])
    min_grid_tissue = float(task["min_grid_tissue"])

    counts = empty_counts()
    compartment_counts = empty_compartment_counts()
    distance_counts = {name: {cell_type: 0 for cell_type in CELL_TYPES} for name in DISTANCE_BINS}
    n_input = n_kept = n_mapped = n_unmapped = 0
    grid_spacing = float("nan")
    all_tree = tumor_tree = non_tree = None
    all_probs = None

    if grid_path is not None:
        grid = load_grid(grid_path, min_grid_tissue)
        if grid.empty:
            raise ValueError(f"empty tumor grid after filtering: {grid_path}")
        grid_spacing = infer_grid_spacing(grid)
        xy = grid[["center_x", "center_y"]].to_numpy(dtype=float)
        all_tree = cKDTree(xy)
        all_probs = pd.to_numeric(grid["tumor_probability"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        tumor_mask = all_probs >= tumor_threshold
        if tumor_mask.any():
            tumor_tree = cKDTree(xy[tumor_mask])
        if (~tumor_mask).any():
            non_tree = cKDTree(xy[~tumor_mask])

    wanted = {"pred_type_deadprob85", "pred_type", "prob_Dead", "center_x", "center_y", "hires_x", "hires_y"}
    reader = pd.read_csv(cell_path, sep="\t", usecols=lambda col: col in wanted, chunksize=chunksize)
    for chunk in reader:
        n_input += len(chunk)
        type_col = "pred_type_deadprob85" if "pred_type_deadprob85" in chunk else "pred_type"
        cell_types = chunk[type_col].astype(str)
        keep = cell_types.isin(CELL_TYPES)
        if "prob_Dead" in chunk:
            keep &= pd.to_numeric(chunk["prob_Dead"], errors="coerce").fillna(1.0) <= dead_threshold
        chunk = chunk.loc[keep].copy()
        cell_types = chunk[type_col].astype(str)
        n_kept += len(chunk)
        count_values(counts["overall"], cell_types)
        if grid_path is None or chunk.empty:
            continue

        x_col = "hires_x" if "hires_x" in chunk else "center_x"
        y_col = "hires_y" if "hires_y" in chunk else "center_y"
        xy = chunk[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        valid_xy = np.isfinite(xy).all(axis=1)
        nearest_dist = np.full(len(chunk), np.inf)
        nearest_idx = np.zeros(len(chunk), dtype=int)
        if valid_xy.any():
            nearest_dist[valid_xy], nearest_idx[valid_xy] = all_tree.query(xy[valid_xy], k=1)
        mapped = valid_xy & (nearest_dist <= max_map_steps * grid_spacing)
        n_mapped += int(mapped.sum())
        n_unmapped += int((~mapped).sum())
        if not mapped.any():
            continue

        mapped_types = cell_types.iloc[np.flatnonzero(mapped)].reset_index(drop=True)
        mapped_xy = xy[mapped]
        mapped_prob = all_probs[nearest_idx[mapped]]
        is_tumor = mapped_prob >= tumor_threshold
        count_values(counts["tumor"], mapped_types[is_tumor])
        count_values(counts["non_tumor"], mapped_types[~is_tumor])

        if tumor_tree is None:
            signed_steps = np.full(len(mapped_xy), -np.inf)
        elif non_tree is None:
            signed_steps = np.full(len(mapped_xy), np.inf)
        else:
            dist_tumor = tumor_tree.query(mapped_xy, k=1)[0]
            dist_non = non_tree.query(mapped_xy, k=1)[0]
            signed_steps = (dist_non - dist_tumor) / (2.0 * grid_spacing)

        boundary = np.isfinite(signed_steps) & (np.abs(signed_steps) <= boundary_steps)
        count_values(counts["boundary"], mapped_types[boundary])
        count_values(compartment_counts["core"], mapped_types[is_tumor & ~boundary])
        count_values(compartment_counts["margin"], mapped_types[boundary])
        count_values(compartment_counts["non"], mapped_types[~is_tumor & ~boundary])
        bin_index = np.digitize(signed_steps, [-2.0, -1.0, 0.0, 1.0, 2.0], right=True)
        for idx, bin_name in enumerate(DISTANCE_BINS):
            count_values(distance_counts[bin_name], mapped_types[bin_index == idx])

    return {
        "slide_id": slide_id,
        "counts": counts,
        "compartment_counts": compartment_counts,
        "distance_counts": distance_counts,
        "n_input": n_input,
        "n_kept": n_kept,
        "n_mapped": n_mapped,
        "n_unmapped": n_unmapped,
        "grid_spacing_px": grid_spacing,
        "cell_path": str(cell_path),
        "grid_path": str(grid_path) if grid_path else "",
    }


def build_long_tables(
    results: list[dict[str, object]],
    meta: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta_index = meta.set_index(args.slide_col).to_dict("index")
    region_rows: list[dict[str, object]] = []
    distance_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    compartment_rows: list[dict[str, object]] = []
    reliability_rows: list[dict[str, object]] = []
    for result in results:
        slide_id = str(result["slide_id"])
        info = meta_index[slide_id]
        base = {
            args.slide_col: slide_id,
            args.response_col: info[args.response_col],
            args.patient_col: info.get(args.patient_col, slide_id),
        }
        qc_rows.append({**base, **{key: result[key] for key in ["n_input", "n_kept", "n_mapped", "n_unmapped", "grid_spacing_px", "cell_path", "grid_path"]}})
        counts = result["counts"]
        for region, type_counts in counts.items():
            denominator = int(sum(type_counts.values()))
            for cell_type in CELL_TYPES:
                count = int(type_counts[cell_type])
                region_rows.append({
                    **base,
                    "region": region,
                    "cell_type": cell_type,
                    "cell_count": count,
                    "region_cell_count": denominator,
                    "cell_proportion": count / denominator if denominator else float("nan"),
                })
        compartment_counts = result["compartment_counts"]
        compartment_totals = {
            compartment: int(sum(type_counts.values()))
            for compartment, type_counts in compartment_counts.items()
        }
        n_mapped_compartments = int(sum(compartment_totals.values()))
        reliability_rows.append(
            {
                **base,
                "n_core": compartment_totals["core"],
                "n_margin": compartment_totals["margin"],
                "n_non": compartment_totals["non"],
                "n_mapped_compartments": n_mapped_compartments,
                "fraction_core": compartment_totals["core"] / n_mapped_compartments if n_mapped_compartments else float("nan"),
                "fraction_margin": compartment_totals["margin"] / n_mapped_compartments if n_mapped_compartments else float("nan"),
                "fraction_non": compartment_totals["non"] / n_mapped_compartments if n_mapped_compartments else float("nan"),
            }
        )
        for compartment, type_counts in compartment_counts.items():
            denominator = compartment_totals[compartment]
            for cell_type in CELL_TYPES:
                count = int(type_counts[cell_type])
                compartment_rows.append(
                    {
                        **base,
                        "compartment": compartment,
                        "cell_type": cell_type,
                        "cell_count": count,
                        "compartment_cell_count": denominator,
                        "cell_proportion": count / denominator if denominator else float("nan"),
                    }
                )
        for distance_bin, type_counts in result["distance_counts"].items():
            denominator = int(sum(type_counts.values()))
            for cell_type in CELL_TYPES:
                count = int(type_counts[cell_type])
                distance_rows.append({
                    **base,
                    "distance_bin": distance_bin,
                    "distance_bin_label": DISTANCE_LABELS[DISTANCE_BINS.index(distance_bin)],
                    "cell_type": cell_type,
                    "cell_count": count,
                    "bin_cell_count": denominator,
                    "cell_proportion": count / denominator if denominator else float("nan"),
                })
    return (
        pd.DataFrame(region_rows),
        pd.DataFrame(distance_rows),
        pd.DataFrame(qc_rows),
        pd.DataFrame(compartment_rows),
        pd.DataFrame(reliability_rows),
    )


def compare_groups(data: pd.DataFrame, category_col: str, categories: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for category in categories:
        for cell_type in CELL_TYPES:
            part = data[(data[category_col] == category) & (data["cell_type"] == cell_type)]
            pos = part.loc[part[args.response_col] == args.positive_label, "cell_proportion"].dropna().to_numpy(dtype=float)
            neg = part.loc[part[args.response_col] == args.negative_label, "cell_proportion"].dropna().to_numpy(dtype=float)
            if len(pos) and len(neg):
                test = mannwhitneyu(pos, neg, alternative="two-sided")
                auc = float(test.statistic / (len(pos) * len(neg)))
                p_value = float(test.pvalue)
            else:
                auc = p_value = float("nan")
            eps = 1e-8
            rows.append({
                category_col: category,
                "cell_type": cell_type,
                "n_LNpos": len(pos),
                "n_LN0": len(neg),
                "LNpos_mean": float(np.mean(pos)) if len(pos) else float("nan"),
                "LN0_mean": float(np.mean(neg)) if len(neg) else float("nan"),
                "LNpos_median": float(np.median(pos)) if len(pos) else float("nan"),
                "LN0_median": float(np.median(neg)) if len(neg) else float("nan"),
                "mean_difference": float(np.mean(pos) - np.mean(neg)) if len(pos) and len(neg) else float("nan"),
                "log2_mean_fold_change": float(np.log2((np.mean(pos) + eps) / (np.mean(neg) + eps))) if len(pos) and len(neg) else float("nan"),
                "mannwhitney_u": float(auc * len(pos) * len(neg)) if np.isfinite(auc) else float("nan"),
                "mannwhitney_p": p_value,
                "auc_LNpos_higher": auc,
                "rank_biserial_LNpos_higher": 2.0 * auc - 1.0 if np.isfinite(auc) else float("nan"),
            })
    out = pd.DataFrame(rows)
    out["fdr_bh_global"] = bh_adjust(out["mannwhitney_p"])
    out["fdr_bh_within_region"] = out.groupby(category_col, group_keys=False)["mannwhitney_p"].transform(lambda s: bh_adjust(s))
    return out


def significance_label(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_region_boxplots(data: pd.DataFrame, stats: pd.DataFrame, out_path: Path, args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    colors = {args.negative_label: "#159A80", args.positive_label: "#D84A87"}
    fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharey=False)
    for ax, region in zip(axes.flat, REGIONS):
        part = data[data["region"] == region]
        positions = np.arange(len(CELL_TYPES), dtype=float)
        width = 0.30
        ymax = 0.0
        for offset, group in [(-width / 1.7, args.negative_label), (width / 1.7, args.positive_label)]:
            values = [part[(part["cell_type"] == cell_type) & (part[args.response_col] == group)]["cell_proportion"].dropna().to_numpy() * 100 for cell_type in CELL_TYPES]
            valid_values = [value if len(value) else np.array([np.nan]) for value in values]
            boxes = ax.boxplot(valid_values, positions=positions + offset, widths=width, patch_artist=True, showfliers=False, manage_ticks=False)
            for box in boxes["boxes"]:
                box.set(facecolor=colors[group], alpha=0.30, edgecolor=colors[group], linewidth=1.1)
            for median in boxes["medians"]:
                median.set(color=colors[group], linewidth=1.5)
            for idx, value in enumerate(values):
                if len(value):
                    jitter = rng.normal(0, 0.025, len(value))
                    ax.scatter(np.full(len(value), positions[idx] + offset) + jitter, value, s=12, alpha=0.55, color=colors[group], edgecolors="none")
                    ymax = max(ymax, float(np.nanmax(value)))
        region_stats = stats[stats["region"] == region].set_index("cell_type")
        for idx, cell_type in enumerate(CELL_TYPES):
            p = float(region_stats.loc[cell_type, "mannwhitney_p"])
            label = significance_label(p)
            if label:
                ax.text(idx, ymax * 1.04 if ymax else 0.1, label, ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(region.replace("_", " ").title(), fontsize=13, fontweight="bold")
        ax.set_xticks(positions)
        ax.set_xticklabels(CELL_LABELS, rotation=28, ha="right")
        ax.set_ylabel("Cell proportion within region (%)")
        ax.grid(axis="y", color="#D9DEE5", linewidth=0.7, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[group], markersize=8, label=group) for group in [args.negative_label, args.positive_label]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False)
    fig.suptitle("ILC balanced discovery cohort: Cell9 composition by predicted tumor region", fontsize=16, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_effect_heatmap(stats: pd.DataFrame, out_path: Path) -> None:
    matrix = stats.pivot(index="region", columns="cell_type", values="log2_mean_fold_change").reindex(index=REGIONS, columns=CELL_TYPES)
    p_matrix = stats.pivot(index="region", columns="cell_type", values="mannwhitney_p").reindex(index=REGIONS, columns=CELL_TYPES)
    limit = max(0.25, float(np.nanpercentile(np.abs(matrix.to_numpy()), 95)))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for row in range(len(REGIONS)):
        for col in range(len(CELL_TYPES)):
            value = matrix.iloc[row, col]
            p = p_matrix.iloc[row, col]
            ax.text(col, row, f"{value:+.2f}\n{significance_label(p)}", ha="center", va="center", fontsize=8, color="black")
    ax.set_xticks(np.arange(len(CELL_TYPES)), CELL_LABELS, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(REGIONS)), [region.replace("_", " ").title() for region in REGIONS])
    ax.set_title("LNpos vs LN0 cell-composition effect by region\n(log2 mean fold change; stars denote unadjusted Mann-Whitney P)", fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("log2(LNpos mean / LN0 mean)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_distance_gradient(data: pd.DataFrame, out_path: Path, args: argparse.Namespace) -> None:
    colors = {args.negative_label: "#159A80", args.positive_label: "#D84A87"}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    x = np.arange(len(DISTANCE_BINS))
    for ax, cell_type, label in zip(axes.flat, CELL_TYPES, CELL_LABELS):
        part = data[data["cell_type"] == cell_type]
        for group in [args.negative_label, args.positive_label]:
            means = []
            sems = []
            for distance_bin in DISTANCE_BINS:
                values = part[(part[args.response_col] == group) & (part["distance_bin"] == distance_bin)]["cell_proportion"].dropna().to_numpy(dtype=float) * 100
                means.append(float(np.mean(values)) if len(values) else np.nan)
                sems.append(float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0)
            ax.errorbar(x, means, yerr=sems, marker="o", markersize=4, linewidth=1.6, capsize=2, color=colors[group], label=group)
        ax.axvline(2.5, color="#7D8793", linestyle="--", linewidth=0.8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks(x, DISTANCE_LABELS, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Cell proportion (%)")
        ax.grid(axis="y", color="#D9DEE5", linewidth=0.6, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False)
    fig.suptitle("Cell composition gradient across the predicted tumor boundary\nDistance is expressed in tumor-grid steps; negative = outside, positive = inside", fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.045, 1, 0.91))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.label_tsv, sep="\t")
    required = {args.slide_col, args.response_col}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"label table missing columns: {sorted(missing)}")
    if args.patient_col not in meta:
        meta[args.patient_col] = meta[args.slide_col]
    meta = meta[meta[args.response_col].astype(str).isin([args.positive_label, args.negative_label])].copy()
    meta[args.slide_col] = meta[args.slide_col].astype(str)
    meta = meta.drop_duplicates(args.slide_col)

    cell_index = locate_tables(args.cell_dir)
    grid_index = locate_tables(args.tumor_grid_dir) if args.tumor_grid_dir else {}
    tasks: list[dict[str, object]] = []
    missing_cells: list[str] = []
    missing_grids: list[str] = []
    for slide_id in meta[args.slide_col]:
        key = canonical_slide_id(slide_id)
        cell_path = cell_index.get(key)
        if cell_path is None:
            missing_cells.append(slide_id)
            continue
        grid_path = grid_index.get(key) if args.tumor_grid_dir else None
        if args.tumor_grid_dir and grid_path is None:
            missing_grids.append(slide_id)
            continue
        tasks.append({
            "slide_id": slide_id,
            "cell_path": str(cell_path),
            "grid_path": str(grid_path) if grid_path else "",
            "chunksize": args.chunksize,
            "dead_threshold": args.dead_prob_threshold,
            "tumor_threshold": args.tumor_threshold,
            "boundary_steps": args.boundary_width_grid_steps,
            "max_map_steps": args.max_map_distance_grid_steps,
            "min_grid_tissue": args.min_grid_tissue_fraction,
        })
    if missing_cells or missing_grids:
        raise FileNotFoundError(json.dumps({"missing_cell_tables": missing_cells, "missing_tumor_grids": missing_grids}, ensure_ascii=False))

    results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_map = {executor.submit(process_slide, task): task["slide_id"] for task in tasks}
        for future in as_completed(future_map):
            result = future.result()
            results.append(result)
            print(f"[done] {result['slide_id']} kept={result['n_kept']} mapped={result['n_mapped']}", flush=True)
    results.sort(key=lambda item: str(item["slide_id"]))

    region, distance, qc, compartments, reliability = build_long_tables(results, meta, args)
    region_stats = compare_groups(region, "region", REGIONS, args)
    distance_stats = compare_groups(distance, "distance_bin", DISTANCE_BINS, args) if args.tumor_grid_dir else pd.DataFrame()
    region.to_csv(args.out_dir / "celltype_region_slide_proportions.tsv", sep="\t", index=False)
    region_stats.to_csv(args.out_dir / "celltype_region_ln_group_statistics.tsv", sep="\t", index=False)
    qc.to_csv(args.out_dir / "celltype_region_mapping_qc.tsv", sep="\t", index=False)
    if args.tumor_grid_dir:
        compartments.to_csv(args.out_dir / "celltype_compartment_slide_proportions.tsv", sep="\t", index=False)
        reliability.to_csv(args.out_dir / "celltype_compartment_reliability_wide.tsv", sep="\t", index=False)
        distance.to_csv(args.out_dir / "celltype_tumor_boundary_distance_slide_proportions.tsv", sep="\t", index=False)
        distance_stats.to_csv(args.out_dir / "celltype_tumor_boundary_distance_ln_group_statistics.tsv", sep="\t", index=False)
        plot_region_boxplots(region, region_stats, args.out_dir / "celltype_region_ln_group_boxplots.png", args)
        plot_effect_heatmap(region_stats, args.out_dir / "celltype_region_effect_heatmap.png")
        plot_distance_gradient(distance, args.out_dir / "celltype_tumor_boundary_distance_gradient.png", args)

    manifest = {
        "label_tsv": str(args.label_tsv),
        "cell_dir": str(args.cell_dir),
        "tumor_grid_dir": str(args.tumor_grid_dir) if args.tumor_grid_dir else None,
        "n_slides": len(results),
        "cell_types": CELL_TYPES,
        "dead_probability_rule": f"exclude P(Dead) > {args.dead_prob_threshold}",
        "tumor_threshold": args.tumor_threshold if args.tumor_grid_dir else None,
        "boundary_definition": f"absolute signed distance <= {args.boundary_width_grid_steps} tumor-grid steps" if args.tumor_grid_dir else None,
        "exclusive_compartment_definition": {
            "core": "tumor probability >= threshold and outside the boundary band",
            "margin": "absolute signed distance <= boundary width in tumor-grid steps",
            "non": "tumor probability < threshold and outside the boundary band",
        } if args.tumor_grid_dir else None,
        "signed_distance_definition": "(distance to nearest non-tumor grid point - distance to nearest tumor grid point) / (2 * grid spacing)",
    }
    (args.out_dir / "celltype_region_run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
