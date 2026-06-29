#!/usr/bin/env python3
"""Prepare matched CARD and OOF-H&E PNAS spot tables for balanced marker mining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COMMON6 = [
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
]
CELL9_EXTRA = ["Specialized", "Melanocyte", "Dead"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-spot-table", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--positive-label", default="LNpos")
    parser.add_argument("--negative-label", default="LN0")
    return parser.parse_args()


def normalize_rows(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    total = values.sum(axis=1)
    keep = total > 0
    result = frame.loc[keep].copy()
    result.loc[:, columns] = values.loc[keep].div(total.loc[keep], axis=0)
    return result


def build_spot_table(
    comparison: pd.DataFrame,
    manifest: pd.DataFrame,
    source_prefix: str,
    source_name: str,
) -> pd.DataFrame:
    columns = [f"{source_prefix}{cell_type}" for cell_type in COMMON6]
    missing = [column for column in columns if column not in comparison.columns]
    if missing:
        raise ValueError(f"Comparison table missing {source_name} columns: {missing}")
    base_columns = ["spot", "slide_id", "x_ndpi", "y_ndpi", "spot_radius_ndpi_px", *columns]
    spots = comparison[base_columns].merge(
        manifest[["slide_id", "patient_id", "ln_group"]],
        on="slide_id",
        how="inner",
        validate="many_to_one",
    )
    spots = normalize_rows(spots, columns)
    spots = spots.rename(columns={f"{source_prefix}{cell_type}": f"prob_{cell_type}" for cell_type in COMMON6})
    for cell_type in CELL9_EXTRA:
        spots[f"prob_{cell_type}"] = 0.0
    spots["spot_id"] = spots["slide_id"].astype(str) + "__" + spots["spot"].astype(str)
    spots["center_x"] = pd.to_numeric(spots["x_ndpi"], errors="coerce")
    spots["center_y"] = pd.to_numeric(spots["y_ndpi"], errors="coerce")
    spots["source_representation"] = source_name
    keep = [
        "slide_id",
        "patient_id",
        "ln_group",
        "spot_id",
        "spot",
        "center_x",
        "center_y",
        "spot_radius_ndpi_px",
        "source_representation",
        *[f"prob_{cell_type}" for cell_type in [*COMMON6, *CELL9_EXTRA]],
    ]
    return spots.dropna(subset=["center_x", "center_y"]).loc[:, keep].sort_values(["slide_id", "spot_id"])


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(args.comparison_spot_table, sep="\t", dtype={"slide_id": str, "spot": str})
    required = {"slide_id", "spot", "x_ndpi", "y_ndpi", "spot_radius_ndpi_px"}
    missing = sorted(required - set(comparison.columns))
    if missing:
        raise ValueError(f"Comparison spot table missing columns: {missing}")

    reference = pd.read_csv(args.reference_manifest, sep="\t", dtype=str)
    required = {"slide_id", "ln_group"}
    missing = sorted(required - set(reference.columns))
    if missing:
        raise ValueError(f"Reference manifest missing columns: {missing}")
    if "patient_id" not in reference.columns:
        reference["patient_id"] = reference["slide_id"]
    reference = reference.drop_duplicates("slide_id").copy()
    aligned_slides = set(comparison["slide_id"].dropna().astype(str))
    selected = reference[reference["slide_id"].isin(aligned_slides)].copy()
    selected["patient_id"] = selected["patient_id"].fillna(selected["slide_id"])
    selected = selected[selected["ln_group"].isin([args.negative_label, args.positive_label])].copy()
    counts = selected["ln_group"].value_counts()
    n_negative = int(counts.get(args.negative_label, 0))
    n_positive = int(counts.get(args.positive_label, 0))
    if n_negative == 0 or n_positive == 0 or n_negative != n_positive:
        raise ValueError(
            "Reference manifest does not yield a balanced aligned subset: "
            f"{args.negative_label}={n_negative}, {args.positive_label}={n_positive}"
        )
    rank = {args.negative_label: 0, args.positive_label: 1}
    selected = selected.sort_values(["ln_group", "slide_id"], key=lambda series: series.map(rank).fillna(9) if series.name == "ln_group" else series).reset_index(drop=True)
    selected.to_csv(args.out_dir / "pnas_aligned_balanced12v12_manifest.tsv", sep="\t", index=False)

    tables = {
        "card_common6": ("pnas_card_", "PNAS_CARD_Common6"),
        "he_oof_adapted_common6": ("adapted_oof_", "H&E_OOF_adapted_Common6"),
    }
    output_summaries: dict[str, object] = {}
    for name, (prefix, display_name) in tables.items():
        table = build_spot_table(comparison, selected, prefix, display_name)
        output_path = args.out_dir / f"pnas_{name}_spots_balanced{n_negative}v{n_positive}.tsv"
        table.to_csv(output_path, sep="\t", index=False)
        output_summaries[name] = {
            "path": str(output_path),
            "n_spots": int(len(table)),
            "slides_by_group": table.groupby("ln_group")["slide_id"].nunique().to_dict(),
            "spots_by_group": table.groupby("ln_group").size().to_dict(),
            "median_spot_radius_ndpi_px": float(table["spot_radius_ndpi_px"].median()),
        }

    manifest = {
        "stage": "prepare_pnas_aligned_balanced_spot_mining_inputs",
        "comparison_spot_table": str(args.comparison_spot_table),
        "reference_manifest": str(args.reference_manifest),
        "out_dir": str(args.out_dir),
        "selection_rule": "reuse prior CARD balanced13v13 selection after excluding slides without accepted OOF coordinate alignment",
        "excluded_from_reference_due_to_no_oof_alignment": sorted(set(reference["slide_id"]) - aligned_slides),
        "n_selected_per_group": n_negative,
        "selected_slides_by_group": selected.groupby("ln_group")["slide_id"].apply(list).to_dict(),
        "probability_order": [*COMMON6, *CELL9_EXTRA],
        "tables": output_summaries,
    }
    (args.out_dir / "pnas_aligned_balanced_spot_prepare_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
