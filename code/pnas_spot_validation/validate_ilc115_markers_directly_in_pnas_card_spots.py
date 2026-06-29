#!/usr/bin/env python3
"""Test fixed ILC115 composition intervals directly in PNAS CARD spots."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


CARD_PREFIX = "CARD_Cell9approx_"
SUPPORTED_TYPES = {
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-panel", type=Path, required=True)
    parser.add_argument("--spot-table", type=Path, required=True)
    parser.add_argument("--balanced-label-table", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tolerances", default="0,0.05")
    parser.add_argument("--keep-column", default="keep_for_doctor_review")
    parser.add_argument("--keep-value", default="yes")
    parser.add_argument("--allow-unbalanced-labels", action="store_true")
    return parser.parse_args()


def parse_interval(text: str) -> dict[str, tuple[float, float]]:
    pattern = re.compile(r"\s*([^=;]+)\s*=\s*\[\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]")
    result: dict[str, tuple[float, float]] = {}
    for part in str(text).split(";"):
        match = pattern.fullmatch(part.strip())
        if not match:
            raise ValueError(f"Cannot parse interval component: {part!r}")
        result[match.group(1).strip()] = (float(match.group(2)), float(match.group(3)))
    return result


def slide_id_from_sample(value: object) -> str:
    text = str(value).strip()
    if text.upper().startswith("ST"):
        return text.upper()
    return f"ST{int(float(text))}"


def bh_adjust(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = pd.to_numeric(values, errors="coerce").dropna()
    if valid.empty:
        return result
    order = valid.sort_values().index
    ranked = valid.loc[order].to_numpy()
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result.loc[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def main() -> int:
    args = parse_args()
    tolerances = [float(value.strip()) for value in args.tolerances.split(",") if value.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(args.marker_panel, sep="\t")
    if args.keep_column in panel.columns:
        panel = panel[
            panel[args.keep_column].astype(str).str.lower().eq(args.keep_value.lower())
        ].copy()
    panel["interval_bounds"] = panel["marker_interval_text"].map(parse_interval)
    panel = panel[
        panel["interval_bounds"].map(lambda bounds: set(bounds) <= SUPPORTED_TYPES)
    ].copy()

    labels = pd.read_csv(args.balanced_label_table, sep="\t", dtype=str)
    labels = labels[labels["ln_group"].isin(["LN0", "LNpos"])].copy()
    labels = labels.drop_duplicates("slide_id")
    if (
        not args.allow_unbalanced_labels
        and labels.groupby("ln_group")["slide_id"].nunique().nunique() != 1
    ):
        raise ValueError("Balanced label table is not 1:1 for LN0 and LNpos")

    required_columns = [
        "spot",
        "sample_id",
        "in_tissue",
        *[f"{CARD_PREFIX}{cell_type}" for cell_type in sorted(SUPPORTED_TYPES)],
    ]
    spots = pd.read_csv(args.spot_table, sep="\t", usecols=required_columns)
    spots = spots[pd.to_numeric(spots["in_tissue"], errors="coerce").fillna(0).eq(1)].copy()
    spots["slide_id"] = spots["sample_id"].map(slide_id_from_sample)
    spots = spots.merge(labels[["slide_id", "ln_group"]], on="slide_id", how="inner")
    for cell_type in SUPPORTED_TYPES:
        column = f"{CARD_PREFIX}{cell_type}"
        spots[column] = pd.to_numeric(spots[column], errors="coerce")
    spots = spots.dropna(subset=[f"{CARD_PREFIX}{cell_type}" for cell_type in SUPPORTED_TYPES])

    slide_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for marker in panel.itertuples(index=False):
        marker_key = f"P{int(marker.panel_rank):02d}_{marker.scale_id}_{marker.marker_id}"
        bounds: dict[str, tuple[float, float]] = marker.interval_bounds
        for tolerance in tolerances:
            hit = np.ones(len(spots), dtype=bool)
            for cell_type, (low, high) in bounds.items():
                values = spots[f"{CARD_PREFIX}{cell_type}"].to_numpy(dtype=float)
                hit &= values >= max(0.0, low - tolerance)
                hit &= values <= min(1.0, high + tolerance)
            current = spots[["slide_id", "ln_group"]].copy()
            current["is_hit"] = hit
            per_slide = (
                current.groupby(["slide_id", "ln_group"], as_index=False)["is_hit"]
                .agg(n_spots="size", n_hit_spots="sum")
            )
            per_slide["hit_fraction"] = per_slide["n_hit_spots"] / per_slide["n_spots"]
            for row in per_slide.itertuples(index=False):
                slide_rows.append(
                    {
                        "marker_key": marker_key,
                        "panel_rank": int(marker.panel_rank),
                        "scale_id": marker.scale_id,
                        "marker_id": marker.marker_id,
                        "feature_family": marker.feature_family,
                        "marker_interval_text": marker.marker_interval_text,
                        "ilc115_slide_tendency": marker.slide_tendency,
                        "tolerance": tolerance,
                        "slide_id": row.slide_id,
                        "ln_group": row.ln_group,
                        "n_spots": int(row.n_spots),
                        "n_hit_spots": int(row.n_hit_spots),
                        "hit_fraction": float(row.hit_fraction),
                    }
                )

            pos = per_slide.loc[per_slide["ln_group"].eq("LNpos"), "hit_fraction"].to_numpy()
            neg = per_slide.loc[per_slide["ln_group"].eq("LN0"), "hit_fraction"].to_numpy()
            tendency = str(marker.slide_tendency)
            alternative = "greater" if tendency == "LNpos_high" else "less"
            if len(pos) and len(neg):
                test = stats.mannwhitneyu(pos, neg, alternative=alternative)
                p_directional = float(test.pvalue)
                auc_positive_higher = float(
                    stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
                    / (len(pos) * len(neg))
                )
            else:
                p_directional = np.nan
                auc_positive_higher = np.nan
            summary_rows.append(
                {
                    "marker_key": marker_key,
                    "panel_rank": int(marker.panel_rank),
                    "scale_id": marker.scale_id,
                    "marker_id": marker.marker_id,
                    "feature_family": marker.feature_family,
                    "marker_interval_text": marker.marker_interval_text,
                    "ilc115_slide_tendency": tendency,
                    "tolerance": tolerance,
                    "n_ln0_slides": int(len(neg)),
                    "n_lnpos_slides": int(len(pos)),
                    "n_ln0_slides_with_hits": int(np.sum(neg > 0)),
                    "n_lnpos_slides_with_hits": int(np.sum(pos > 0)),
                    "total_hit_spots": int(hit.sum()),
                    "ln0_mean_hit_fraction": float(np.mean(neg)),
                    "lnpos_mean_hit_fraction": float(np.mean(pos)),
                    "delta_lnpos_minus_ln0": float(np.mean(pos) - np.mean(neg)),
                    "auc_positive_higher": auc_positive_higher,
                    "mannwhitney_p_directional": p_directional,
                }
            )

    by_slide = pd.DataFrame(slide_rows)
    summary = pd.DataFrame(summary_rows)
    summary["mannwhitney_fdr_directional"] = summary.groupby("tolerance", group_keys=False)[
        "mannwhitney_p_directional"
    ].apply(bh_adjust)
    summary["direction_reproduced_nominal_p_lt_0.10"] = summary[
        "mannwhitney_p_directional"
    ].lt(0.10)
    summary = summary.sort_values(
        ["tolerance", "mannwhitney_p_directional", "panel_rank"], na_position="last"
    )

    by_slide.to_csv(args.out_dir / "ilc115_marker_card_spot_hits_by_slide.tsv", sep="\t", index=False)
    summary.to_csv(args.out_dir / "ilc115_marker_card_spot_reproduction_summary.tsv", sep="\t", index=False)
    manifest = {
        "stage": "validate_ilc115_markers_directly_in_pnas_card_spots",
        "marker_panel": str(args.marker_panel),
        "spot_table": str(args.spot_table),
        "balanced_label_table": str(args.balanced_label_table),
        "n_markers": int(len(panel)),
        "n_spots": int(len(spots)),
        "n_slides": int(spots["slide_id"].nunique()),
        "tolerances": tolerances,
        "statistical_unit": "per-slide fraction of CARD spots matching the fixed ILC115 interval",
        "directional_test": "Mann-Whitney U in the prespecified ILC115 slide tendency",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(summary.head(30).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
