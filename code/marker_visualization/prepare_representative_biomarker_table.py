#!/usr/bin/env python3
"""Create a compact, review-facing biomarker shortlist from the fixed marker panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CURATION = {
    1: ("Vascular-epithelial interface", "Blood-vessel-rich niche with a low epithelial fraction"),
    3: ("Fine T/NK-epithelial niche", "Compact immune-epithelial co-localization"),
    4: ("Fine T/NK-myeloid niche", "Compact mixed innate/adaptive immune neighborhood"),
    7: ("Core T/NK-epithelial niche", "Selected m07 spatial feature used by the prediction model"),
    12: ("Coarse perivascular-stromal niche", "Large-scale blood-vessel plus fibroblast/CAF ecology"),
    16: ("Mid-scale perivascular-stromal niche", "Cross-scale recurrence of the blood-vessel plus fibroblast/CAF ecology"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-tsv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def bh_adjust(values: pd.Series) -> np.ndarray:
    p = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p), dtype=float)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(args.panel_tsv, sep="\t")
    panel["discovery_panel_fdr_bh"] = bh_adjust(panel["mannwhitney_p_slide"])
    chosen = panel[panel["panel_rank"].isin(CURATION)].copy()
    chosen["biological_label"] = chosen["panel_rank"].map(lambda value: CURATION[int(value)][0])
    chosen["interpretive_hint"] = chosen["panel_rank"].map(lambda value: CURATION[int(value)][1])
    chosen["LNpos_to_LN0_mean_ratio"] = (
        pd.to_numeric(chosen["positive_mean_marker_burden"], errors="coerce")
        / pd.to_numeric(chosen["negative_mean_marker_burden"], errors="coerce")
    )
    chosen["log2_LNpos_to_LN0_mean_ratio"] = np.log2(chosen["LNpos_to_LN0_mean_ratio"])
    columns = [
        "panel_rank",
        "scale_id",
        "marker_id",
        "biological_label",
        "subspace_id",
        "marker_interval_text",
        "slide_tendency",
        "mannwhitney_p_slide",
        "discovery_panel_fdr_bh",
        "auc_positive_higher",
        "positive_mean_marker_burden",
        "negative_mean_marker_burden",
        "LNpos_to_LN0_mean_ratio",
        "log2_LNpos_to_LN0_mean_ratio",
        "positive_mean_marker_hits",
        "negative_mean_marker_hits",
        "interpretive_hint",
    ]
    chosen = chosen[columns].sort_values("panel_rank")
    chosen.to_csv(args.out_dir / "representative_biomarkers_with_statistics.tsv", sep="\t", index=False)

    plot = chosen.sort_values("log2_LNpos_to_LN0_mean_ratio")
    labels = [f"{row.marker_id} | {row.biological_label}\n{row.scale_id}" for row in plot.itertuples()]
    colors = ["#D84A87" if "T/NK" in label else "#2A7F9E" for label in plot["biological_label"]]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    y = np.arange(len(plot))
    ax.barh(y, plot["log2_LNpos_to_LN0_mean_ratio"], color=colors, alpha=0.88)
    for idx, row in enumerate(plot.itertuples()):
        ax.text(row.log2_LNpos_to_LN0_mean_ratio + 0.025, idx, f"P={row.mannwhitney_p_slide:.3g}", va="center", fontsize=9)
    ax.axvline(0, color="#727B86", linewidth=0.9)
    ax.set_yticks(y, labels)
    ax.set_xlabel("log2 mean marker burden ratio (LNpos / LN0)")
    ax.set_title("Representative spatial biomarkers from the balanced 26:26 discovery cohort", fontweight="bold")
    ax.grid(axis="x", color="#D9DEE5", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "representative_biomarkers_effects.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
