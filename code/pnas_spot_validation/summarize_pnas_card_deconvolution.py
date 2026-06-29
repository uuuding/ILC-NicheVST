#!/usr/bin/env python3
"""Summarize and visualize PNAS ILC CARD deconvolution outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CELL9_COLS = [
    "CARD_Cell9approx_Blood_vessel",
    "CARD_Cell9approx_Fibroblast_Myofibroblast",
    "CARD_Cell9approx_Epithelial",
    "CARD_Cell9approx_T_NK",
    "CARD_Cell9approx_B_Plasma",
    "CARD_Cell9approx_Myeloid",
]

MORPH_COLS = [
    "Tumor",
    "Fat_tissue",
    "High_TILs_stroma",
    "Cellular_stroma",
    "Acellular_stroma",
    "Vessels",
    "Canal_galactophore",
    "In_situ",
    "Nerve",
    "Lymphocyte",
    "Microcalcification",
]

COLOR = {
    "Blood_vessel": "#1f78b4",
    "Fibroblast_Myofibroblast": "#e78ac3",
    "Epithelial": "#fdb462",
    "T_NK": "#33a02c",
    "B_Plasma": "#6a3d9a",
    "Myeloid": "#b15928",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xy-table", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tumor-threshold", type=float, default=0.5)
    return parser.parse_args()


def pretty_col(col: str) -> str:
    return col.replace("CARD_Cell9approx_", "").replace("_", " ")


def add_scores(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    bv = out["CARD_Cell9approx_Blood_vessel"]
    fib = out["CARD_Cell9approx_Fibroblast_Myofibroblast"]
    epi = out["CARD_Cell9approx_Epithelial"]
    tnk = out["CARD_Cell9approx_T_NK"]
    mye = out["CARD_Cell9approx_Myeloid"]
    out["score_BV_Fib_product"] = bv * fib
    out["score_TNK_Fib_product"] = tnk * fib
    out["score_TNK_Epi_product"] = tnk * epi
    out["score_Myeloid_Epi_product"] = mye * epi
    out["score_BV_Fib_sum"] = bv + fib
    return out


def plot_global_bar(sample_means: pd.DataFrame, out_path: Path) -> None:
    means = sample_means[CELL9_COLS].mean().sort_values(ascending=False)
    labels = [pretty_col(c) for c in means.index]
    colors = [COLOR.get(l.replace(" ", "_"), "#999999") for l in labels]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(labels, means.values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Mean CARD proportion per sample")
    ax.set_title("PNAS ILC ST CARD deconvolution: Cell9-approx composition")
    ax.set_ylim(0, max(0.55, means.max() * 1.18))
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_heatmap(sample_means: pd.DataFrame, out_path: Path) -> None:
    table = sample_means.set_index("sample_id")[CELL9_COLS].copy()
    table = table.loc[table.mean(axis=1).sort_index().index]
    values = table.to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 9.5))
    im = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=np.quantile(values, 0.98))
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels([f"ST{s}" for s in table.index], fontsize=7)
    ax.set_xticks(range(len(CELL9_COLS)))
    ax.set_xticklabels([pretty_col(c) for c in CELL9_COLS], rotation=35, ha="right", fontsize=8)
    ax.set_title("PNAS ILC ST CARD Cell9-approx composition by sample")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Mean proportion")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_correlation(data: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    morph = [c for c in MORPH_COLS if c in data.columns]
    cols = morph + CELL9_COLS
    corr = data[cols].corr(method="spearman").loc[morph, CELL9_COLS]
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-0.7, vmax=0.7)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=8)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels([pretty_col(c) for c in corr.columns], rotation=35, ha="right", fontsize=8)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Spot-level Spearman correlation: morphology vs CARD cell composition")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Spearman rho")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return corr


def plot_region_box(data: pd.DataFrame, out_path: Path, tumor_threshold: float) -> pd.DataFrame:
    table = data.copy()
    table["region"] = np.where(table["Tumor"] >= tumor_threshold, "Tumor>=0.5", "Tumor<0.5")
    rows = []
    for col in CELL9_COLS:
        for sample_id, sample_data in table.groupby("sample_id"):
            for region, sub in sample_data.groupby("region"):
                if len(sub):
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "region": region,
                            "cell_type": pretty_col(col),
                            "mean_proportion": sub[col].mean(),
                            "n_spots": len(sub),
                        }
                    )
    region = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=False)
    axes = axes.ravel()
    for ax, cell_type in zip(axes, [pretty_col(c) for c in CELL9_COLS]):
        vals = [
            region[(region["cell_type"] == cell_type) & (region["region"] == r)]["mean_proportion"].values
            for r in ["Tumor<0.5", "Tumor>=0.5"]
        ]
        ax.boxplot(vals, labels=["non-tumor", "tumor"], widths=0.55, showfliers=False)
        for xi, arr in enumerate(vals, 1):
            ax.scatter(
                np.random.default_rng(13 + xi).normal(xi, 0.035, size=len(arr)),
                arr,
                s=8,
                alpha=0.55,
                color="#333333",
                linewidths=0,
            )
        ax.set_title(cell_type, fontsize=9)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.suptitle("PNAS CARD composition inside vs outside annotated tumor spots", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return region


def plot_spatial_examples(data: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    score_cols = [
        "Tumor",
        "score_BV_Fib_product",
        "score_TNK_Fib_product",
        "score_TNK_Epi_product",
        "score_Myeloid_Epi_product",
    ]
    sample_scores = (
        data.groupby("sample_id")[score_cols]
        .agg(["mean", lambda x: np.quantile(x, 0.95)])
        .reset_index()
    )
    sample_scores.columns = [
        "sample_id" if a == "sample_id" else f"{a}_{'q95' if b == '<lambda_0>' else b}"
        for a, b in sample_scores.columns
    ]
    pick_cols = [
        "score_BV_Fib_product_q95",
        "score_TNK_Fib_product_q95",
        "score_TNK_Epi_product_q95",
    ]
    picks = []
    for col in pick_cols:
        sample_id = sample_scores.sort_values(col, ascending=False).iloc[0]["sample_id"]
        if sample_id not in picks:
            picks.append(sample_id)
    for sample_id in sample_scores.sort_values("Tumor_mean", ascending=False)["sample_id"]:
        if sample_id not in picks:
            picks.append(sample_id)
        if len(picks) >= 4:
            break

    panel_cols = [
        ("Tumor", "Tumor annotation"),
        ("score_BV_Fib_product", "BV x Fib"),
        ("score_TNK_Fib_product", "T/NK x Fib"),
        ("score_TNK_Epi_product", "T/NK x Epi"),
        ("score_Myeloid_Epi_product", "Myeloid x Epi"),
    ]
    fig, axes = plt.subplots(len(picks), len(panel_cols), figsize=(12, 2.35 * len(picks)))
    if len(picks) == 1:
        axes = axes[np.newaxis, :]
    for r, sample_id in enumerate(picks):
        sub = data[data["sample_id"] == sample_id].copy()
        x = sub["x_fullres"].to_numpy()
        y = sub["y_fullres"].to_numpy()
        for c, (col, title) in enumerate(panel_cols):
            ax = axes[r, c]
            vals = sub[col].to_numpy()
            vmax = np.quantile(vals, 0.98) if np.any(vals > 0) else 1
            sc = ax.scatter(x, y, c=vals, s=5, cmap="magma", vmin=0, vmax=vmax, linewidths=0)
            ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.text(0.0, 0.5, f"ST{sample_id}", transform=ax.transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle("PNAS spot-level CARD/morphology spatial examples", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return sample_scores.sort_values("score_BV_Fib_product_q95", ascending=False)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.xy_table, sep="\t", dtype={"sample_id": str})
    data = add_scores(data)

    sample_means = data.groupby("sample_id", as_index=False)[CELL9_COLS].mean()
    sample_means.to_csv(args.out_dir / "pnas_card_cell9approx_sample_means.tsv", sep="\t", index=False)

    global_rows = []
    for col in CELL9_COLS:
        global_rows.append(
            {
                "cell_type": pretty_col(col),
                "spot_mean": data[col].mean(),
                "sample_mean": sample_means[col].mean(),
                "sample_sd": sample_means[col].std(ddof=1),
            }
        )
    pd.DataFrame(global_rows).to_csv(args.out_dir / "pnas_card_cell9approx_global_summary.tsv", sep="\t", index=False)

    score_cols = [
        "score_BV_Fib_product",
        "score_TNK_Fib_product",
        "score_TNK_Epi_product",
        "score_Myeloid_Epi_product",
        "score_BV_Fib_sum",
    ]
    score_sample = data.groupby("sample_id")[score_cols].agg(["mean", "max", lambda x: np.quantile(x, 0.95)])
    score_sample.columns = [
        f"{a}_{'q95' if b == '<lambda_0>' else b}" for a, b in score_sample.columns
    ]
    score_sample.reset_index().to_csv(args.out_dir / "pnas_card_marker_proxy_sample_scores.tsv", sep="\t", index=False)

    plot_global_bar(sample_means, args.out_dir / "pnas_card_cell9approx_global_bar.png")
    plot_heatmap(sample_means, args.out_dir / "pnas_card_cell9approx_sample_heatmap.png")
    corr = plot_correlation(data, args.out_dir / "pnas_card_morphology_celltype_correlation_heatmap.png")
    corr.to_csv(args.out_dir / "pnas_card_morphology_celltype_spearman.tsv", sep="\t")
    region = plot_region_box(data, args.out_dir / "pnas_card_tumor_vs_nontumor_boxplots.png", args.tumor_threshold)
    region.to_csv(args.out_dir / "pnas_card_tumor_vs_nontumor_sample_means.tsv", sep="\t", index=False)
    ranked = plot_spatial_examples(data, args.out_dir / "pnas_card_spatial_pattern_examples.png")
    ranked.to_csv(args.out_dir / "pnas_card_spatial_example_sample_ranking.tsv", sep="\t", index=False)

    manifest = {
        "xy_table": str(args.xy_table),
        "out_dir": str(args.out_dir),
        "n_spots": int(len(data)),
        "n_samples": int(data["sample_id"].nunique()),
        "tumor_threshold": args.tumor_threshold,
        "cell9_approx_columns": CELL9_COLS,
    }
    pd.Series(manifest, dtype="object").to_json(args.out_dir / "pnas_card_deconvolution_manifest.json", indent=2)
    print(manifest)


if __name__ == "__main__":
    main()
