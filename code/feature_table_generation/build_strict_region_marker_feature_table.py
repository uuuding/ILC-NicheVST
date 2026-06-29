#!/usr/bin/env python3
"""Assemble strict Cell9 compartment and representative-marker features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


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
MARKERS = ["KDM01779", "KDM03125", "KDM00047", "KDM00001"]
COMPARTMENTS = ["core", "margin", "non"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-region-table", required=True, type=Path)
    parser.add_argument("--cell-compartment-table", required=True, type=Path)
    parser.add_argument("--reliability-table", required=True, type=Path)
    parser.add_argument("--marker-wide-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    return parser.parse_args()


def pivot_cell_proportions(
    table: pd.DataFrame,
    index_cols: list[str],
    category_col: str,
    category: str,
    prefix: str,
) -> pd.DataFrame:
    part = table[table[category_col] == category].copy()
    wide = part.pivot_table(
        index=index_cols,
        columns="cell_type",
        values="cell_proportion",
        aggfunc="first",
    ).reset_index()
    for cell_type in CELL_TYPES:
        if cell_type not in wide:
            wide[cell_type] = 0.0
    return wide[index_cols + CELL_TYPES].rename(
        columns={cell_type: f"{prefix}_{cell_type}" for cell_type in CELL_TYPES}
    )


def find_marker_feature(columns: list[str], marker: str, suffix: str) -> str:
    matches = [column for column in columns if f"_{marker}_" in column and column.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one {marker} {suffix} feature, found {matches}")
    return matches[0]


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    regions = pd.read_csv(args.cell_region_table, sep="\t")
    compartments = pd.read_csv(args.cell_compartment_table, sep="\t")
    reliability = pd.read_csv(args.reliability_table, sep="\t")
    markers = pd.read_csv(args.marker_wide_table, sep="\t")
    index_cols = [args.slide_col, args.response_col, "patient_id"]

    output = pivot_cell_proportions(regions, index_cols, "region", "overall", "cellprop_overall")
    for compartment in COMPARTMENTS:
        part = pivot_cell_proportions(
            compartments,
            index_cols,
            "compartment",
            compartment,
            f"cellprop_{compartment}",
        )
        output = output.merge(part, on=index_cols, how="left", validate="one_to_one")

    reliability_cols = [
        args.slide_col,
        "n_core",
        "n_margin",
        "n_non",
        "n_mapped_compartments",
        "fraction_core",
        "fraction_margin",
        "fraction_non",
    ]
    output = output.merge(
        reliability[reliability_cols], on=args.slide_col, how="left", validate="one_to_one"
    )

    feature_dictionary: list[dict[str, object]] = []
    for index, cell_type in enumerate(CELL_TYPES):
        alias = f"cell_prop_{index}"
        source = f"cellprop_overall_{cell_type}"
        output[alias] = output[source]
        feature_dictionary.append(
            {
                "feature_name": alias,
                "source_feature": source,
                "definition": f"Overall proportion of non-Dead Cell9 class {cell_type}",
            }
        )

    marker_columns = markers.columns.tolist()
    marker_keep = markers[[args.slide_col]].copy()
    for marker in MARKERS:
        for compartment in COMPARTMENTS:
            source = find_marker_feature(marker_columns, marker, f"__{compartment}_burden")
            target = f"bm_{compartment}_{marker}"
            marker_keep[target] = pd.to_numeric(markers[source], errors="coerce").fillna(0.0)
            feature_dictionary.append(
                {
                    "feature_name": target,
                    "source_feature": source,
                    "definition": f"{marker} hit clusters in exclusive {compartment} compartment / all marker-subspace clusters",
                }
            )
        source = find_marker_feature(marker_columns, marker, "__hit_mean_tumor_prob")
        target = f"bm_mean_tumor_prob_{marker}"
        marker_keep[target] = pd.to_numeric(markers[source], errors="coerce").fillna(0.0)
        feature_dictionary.append(
            {
                "feature_name": target,
                "source_feature": source,
                "definition": f"Mean predicted tumor probability among {marker} hit clusters",
            }
        )
    output = output.merge(marker_keep, on=args.slide_col, how="left", validate="one_to_one")

    numeric_cols = [
        column
        for column in output.columns
        if column not in {args.slide_col, args.response_col, "patient_id"}
    ]
    output[numeric_cols] = output[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    output.to_csv(args.out_dir / "strict_region_marker_features.tsv", sep="\t", index=False)
    pd.DataFrame(feature_dictionary).to_csv(
        args.out_dir / "strict_region_marker_feature_dictionary.tsv", sep="\t", index=False
    )
    manifest = {
        "cell_region_table": str(args.cell_region_table),
        "cell_compartment_table": str(args.cell_compartment_table),
        "reliability_table": str(args.reliability_table),
        "marker_wide_table": str(args.marker_wide_table),
        "output_table": str(args.out_dir / "strict_region_marker_features.tsv"),
        "n_slides": int(len(output)),
        "cell_classes": CELL_TYPES,
        "cell_prop_dimension": 8,
        "dead_class_note": "Dead is classified upstream but excluded from mining only when P(Dead)>0.85; it is intentionally not a composition feature.",
        "representative_markers": MARKERS,
        "compartments": {
            "core": "tumor probability >= 0.5 and outside the one-grid-step margin",
            "margin": "absolute signed distance to predicted tumor boundary <= one grid step",
            "non": "tumor probability < 0.5 and outside the one-grid-step margin",
        },
    }
    (args.out_dir / "strict_region_marker_feature_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
