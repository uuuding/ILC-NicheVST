#!/usr/bin/env python3
"""Prepare balanced PNAS CARD spot tables for Cell9-style marker mining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CELL9_ORDER = [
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

CARD_TO_CELL9_COL = {
    "Blood_vessel": "CARD_Cell9approx_Blood_vessel",
    "Fibroblast_Myofibroblast": "CARD_Cell9approx_Fibroblast_Myofibroblast",
    "Epithelial": "CARD_Cell9approx_Epithelial",
    "T_NK": "CARD_Cell9approx_T_NK",
    "B_Plasma": "CARD_Cell9approx_B_Plasma",
    "Myeloid": "CARD_Cell9approx_Myeloid",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spot-table", required=True, type=Path)
    parser.add_argument("--label-tsv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--positive-label", default="LNpos")
    parser.add_argument("--negative-label", default="LN0")
    parser.add_argument("--negative-n", type=int, default=0, help="0 means match positive count.")
    return parser.parse_args()


def clean_ident(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.upper().startswith("ST"):
        text = text[2:]
    return text


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_dir = args.out_dir / "split_spots_by_slide"
    split_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(args.label_tsv, sep="\t", dtype=str)
    if "orig_ident" not in labels.columns:
        labels["orig_ident"] = labels["slide_id"].map(clean_ident)
    labels["_orig_ident_clean"] = labels["orig_ident"].map(clean_ident)

    pos = labels[labels["ln_group"].astype(str) == args.positive_label].copy()
    neg = labels[labels["ln_group"].astype(str) == args.negative_label].copy()
    neg_n = args.negative_n or len(pos)
    if len(neg) < neg_n:
        raise ValueError(f"Not enough negative slides: requested {neg_n}, found {len(neg)}")
    neg_sel = neg.sample(n=neg_n, random_state=args.seed).copy()

    selected = pd.concat([neg_sel, pos], ignore_index=True)
    rank = {args.negative_label: 0, args.positive_label: 1}
    selected["_rank"] = selected["ln_group"].map(rank).fillna(9).astype(int)
    selected = selected.sort_values(["_rank", "slide_id"]).drop(columns=["_rank"])
    selected["patient_id"] = selected.get("patient_id", selected["slide_id"]).fillna(selected["slide_id"])
    selected_manifest = args.out_dir / "pnas_card_balanced13v13_manifest.tsv"
    selected.to_csv(selected_manifest, sep="\t", index=False)

    use_cols = [
        "spot",
        "sample_id",
        "x_fullres",
        "y_fullres",
        "Tumor",
        "Necrosis",
        "Fat_tissue",
        "High_TILs_stroma",
        "Cellular_stroma",
        "Acellular_stroma",
        "Vessels",
        "Out",
        *CARD_TO_CELL9_COL.values(),
    ]
    spot = pd.read_csv(args.spot_table, sep="\t", dtype={"sample_id": str}, usecols=lambda c: c in use_cols)
    spot["_orig_ident_clean"] = spot["sample_id"].map(clean_ident)
    selected_ids = set(selected["_orig_ident_clean"])
    spot = spot[spot["_orig_ident_clean"].isin(selected_ids)].copy()
    label_map = selected.set_index("_orig_ident_clean")
    spot["slide_id"] = spot["_orig_ident_clean"].map(label_map["slide_id"])
    spot["patient_id"] = spot["_orig_ident_clean"].map(label_map["patient_id"])
    spot["ln_group"] = spot["_orig_ident_clean"].map(label_map["ln_group"])
    spot["spot_id"] = spot["slide_id"].astype(str) + "__" + spot["spot"].astype(str)
    spot["center_x"] = pd.to_numeric(spot["x_fullres"], errors="coerce")
    spot["center_y"] = pd.to_numeric(spot["y_fullres"], errors="coerce")
    spot = spot.dropna(subset=["slide_id", "center_x", "center_y"]).copy()

    for cell_type in CELL9_ORDER:
        out_col = f"prob_{cell_type}"
        source = CARD_TO_CELL9_COL.get(cell_type)
        if source and source in spot.columns:
            spot[out_col] = pd.to_numeric(spot[source], errors="coerce").fillna(0.0)
        else:
            spot[out_col] = 0.0

    keep_cols = [
        "slide_id",
        "patient_id",
        "ln_group",
        "spot_id",
        "spot",
        "sample_id",
        "center_x",
        "center_y",
        "Tumor",
        "Necrosis",
        "Fat_tissue",
        "High_TILs_stroma",
        "Cellular_stroma",
        "Acellular_stroma",
        "Vessels",
        "Out",
        *[f"prob_{cell_type}" for cell_type in CELL9_ORDER],
    ]
    spot_out = spot[keep_cols].sort_values(["slide_id", "spot_id"])
    spot_table = args.out_dir / "pnas_card_cell9approx_spots_balanced13v13.tsv"
    spot_out.to_csv(spot_table, sep="\t", index=False)

    for slide_id, sub in spot_out.groupby("slide_id", sort=True):
        sub.to_csv(split_dir / f"{slide_id}.tsv", sep="\t", index=False)

    summary = {
        "stage": "prepare_pnas_card_balanced_spot_tables",
        "spot_table": str(args.spot_table),
        "label_tsv": str(args.label_tsv),
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "positive_label": args.positive_label,
        "negative_label": args.negative_label,
        "n_positive_slides": int(len(pos)),
        "n_negative_slides_available": int(len(neg)),
        "n_negative_slides_selected": int(len(neg_sel)),
        "selected_manifest": str(selected_manifest),
        "balanced_spot_table": str(spot_table),
        "split_dir": str(split_dir),
        "n_spots": int(len(spot_out)),
        "n_selected_slides": int(spot_out["slide_id"].nunique()),
        "spot_counts_by_group": spot_out.groupby("ln_group").size().to_dict(),
        "selected_slides_by_group": selected.groupby("ln_group")["slide_id"].apply(list).to_dict(),
        "probability_columns": [f"prob_{cell_type}" for cell_type in CELL9_ORDER],
        "excluded_zero_cell_types_for_mining": ["Dead", "Specialized", "Melanocyte"],
    }
    (args.out_dir / "pnas_card_balanced13v13_prepare_manifest.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
