#!/usr/bin/env python3
"""Summarize Cell9 cell tables after a prob_Dead threshold gate."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--group-col", default="slide_id")
    parser.add_argument("--patch-col", default="patch_id")
    parser.add_argument("--dead-prob-threshold", type=float, default=0.85)
    parser.add_argument("--reference-group", default="")
    parser.add_argument("--sep", default="\t")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.cell_table, sep=args.sep)
    if args.group_col not in frame.columns:
        raise ValueError(f"missing group column: {args.group_col}")
    if "prob_Dead" not in frame.columns:
        raise ValueError("missing prob_Dead column")

    cell_types = [col.replace("prob_", "") for col in frame.columns if col.startswith("prob_")]
    non_dead = [cell_type for cell_type in cell_types if cell_type != "Dead"]
    non_dead_prob_cols = [f"prob_{cell_type}" for cell_type in non_dead]
    if not non_dead_prob_cols:
        raise ValueError("no non-Dead probability columns found")

    frame["prob_Dead_num"] = pd.to_numeric(frame["prob_Dead"], errors="coerce").fillna(0.0)
    frame["dead85"] = frame["prob_Dead_num"] > float(args.dead_prob_threshold)
    probs = frame[non_dead_prob_cols].apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    frame["dead85_gated_type"] = np.where(
        frame["dead85"],
        "Dead",
        probs.idxmax(axis=1).str.replace("prob_", "", regex=False),
    )

    rows: list[dict[str, object]] = []
    for setting, group in frame.groupby(args.group_col, sort=False):
        raw = int(len(group))
        dead = int(group["dead85"].sum())
        non_dead_count = raw - dead
        rows.append(
            {
                args.group_col: setting,
                "raw_cells": raw,
                "dead85_cells": dead,
                "non_dead85_cells": non_dead_count,
                "dead85_fraction": dead / raw if raw else np.nan,
                "mean_prob_Dead": float(group["prob_Dead_num"].mean()) if raw else np.nan,
                "median_prob_Dead": float(group["prob_Dead_num"].median()) if raw else np.nan,
            }
        )
    summary = pd.DataFrame(rows)

    reference = args.reference_group or str(summary[args.group_col].iloc[0])
    if reference in set(summary[args.group_col].astype(str)):
        ref_row = summary[summary[args.group_col].astype(str) == reference].iloc[0]
        summary["raw_ratio_vs_reference"] = summary["raw_cells"] / float(ref_row["raw_cells"])
        summary["non_dead85_ratio_vs_reference"] = summary["non_dead85_cells"] / float(ref_row["non_dead85_cells"])

    summary_path = args.out_dir / "cell9_dead85_count_summary.tsv"
    summary.to_csv(summary_path, sep=args.sep, index=False)

    type_counts = (
        frame.groupby([args.group_col, "dead85_gated_type"], sort=False)
        .size()
        .rename("n")
        .reset_index()
    )
    type_counts_path = args.out_dir / "cell9_dead85_type_counts.tsv"
    type_counts.to_csv(type_counts_path, sep=args.sep, index=False)

    if args.patch_col in frame.columns:
        patch_counts = (
            frame.groupby([args.group_col, args.patch_col], sort=False)
            .agg(raw_cells=("cell_id", "size"), dead85_cells=("dead85", "sum"))
            .reset_index()
        )
        patch_counts["non_dead85_cells"] = patch_counts["raw_cells"] - patch_counts["dead85_cells"]
        patch_counts.to_csv(args.out_dir / "cell9_dead85_patch_counts.tsv", sep=args.sep, index=False)

    print(summary.to_string(index=False))
    print(f"summary={summary_path}")
    print(f"type_counts={type_counts_path}")


if __name__ == "__main__":
    main()
