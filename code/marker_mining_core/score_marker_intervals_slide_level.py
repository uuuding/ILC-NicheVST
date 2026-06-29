#!/usr/bin/env python3
"""Score mined marker intervals at slide level.

The mining scripts discover marker intervals from microenvironment subspace
points. This script applies those intervals back to a subspace table and
computes one marker burden per slide, then tests prognosis groups at slide
level. This avoids treating many clusters from the same WSI as independent
samples when reporting marker significance.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import mannwhitneyu
except Exception:  # pragma: no cover
    mannwhitneyu = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subspace-table", required=True, type=Path)
    parser.add_argument("--marker-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="prognosis_group")
    parser.add_argument("--positive-label", default="poor")
    parser.add_argument("--negative-label", default="good")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument(
        "--score-metric",
        choices=["marker_hits", "marker_burden", "marker_hits_per_1000"],
        default="marker_hits",
        help=(
            "Slide-level value used for group testing. `marker_hits` matches the marker count definition: "
            "number of clusters in a slide that satisfy the marker interval."
        ),
    )
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument(
        "--min-slides-per-group",
        type=int,
        default=3,
        help="Minimum number of slides with nonzero denominator per group.",
    )
    parser.add_argument(
        "--min-total-subspace-points-per-slide",
        type=int,
        default=1,
        help="Drop slide/subspace denominators smaller than this value.",
    )
    return parser.parse_args()


def parse_marker_intervals(row: pd.Series) -> list[dict[str, float | str]]:
    if "marker_interval_json" in row.index and pd.notna(row["marker_interval_json"]):
        return json.loads(str(row["marker_interval_json"]))
    text = str(row.get("marker_interval_text", ""))
    intervals = []
    for cell_type, low, high in re.findall(r"([^=;\s]+)=\[(.*?),(.*?)\]", text):
        intervals.append({"cell_type": cell_type, "low": float(low), "high": float(high)})
    return intervals


def auc_higher(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos), dtype=bool), np.zeros(len(neg), dtype=bool)])
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    idx = 0
    while idx < len(values):
        j = idx + 1
        while j < len(values) and values[order[j]] == values[order[idx]]:
            j += 1
        ranks[order[idx:j]] = (idx + j + 1) / 2.0
        idx = j
    pos_ranks = ranks[labels]
    return float((pos_ranks.sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def mannwhitney_p(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0 or mannwhitneyu is None:
        return float("nan")
    try:
        return float(mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def marker_mask(sub: pd.DataFrame, intervals: list[dict[str, float | str]]) -> np.ndarray:
    if not intervals:
        return np.zeros(len(sub), dtype=bool)
    mask = np.ones(len(sub), dtype=bool)
    for item in intervals:
        col = f"coord_{item['cell_type']}"
        if col not in sub.columns:
            return np.zeros(len(sub), dtype=bool)
        values = pd.to_numeric(sub[col], errors="coerce").fillna(-1.0).to_numpy(dtype=float)
        mask &= (values >= float(item["low"])) & (values <= float(item["high"]))
    return mask


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.subspace_table.exists():
        raise FileNotFoundError(f"subspace table not found: {args.subspace_table}")
    if not args.marker_table.exists():
        raise FileNotFoundError(f"marker table not found: {args.marker_table}")

    subspaces = pd.read_csv(args.subspace_table, sep=args.sep)
    markers = pd.read_csv(args.marker_table, sep=args.sep)
    required_subspace_cols = {args.slide_col, args.response_col, "subspace_id"}
    missing = sorted(required_subspace_cols - set(subspaces.columns))
    if missing:
        raise ValueError(f"subspace table missing columns: {missing}")
    if "subspace_id" not in markers.columns:
        raise ValueError("marker table missing subspace_id")
    if "marker_id" not in markers.columns:
        markers = markers.copy()
        markers.insert(0, "marker_id", [f"MK{i:05d}" for i in range(1, len(markers) + 1)])

    slide_rows = []
    stat_rows = []
    grouped_subspaces = {str(k): v.copy() for k, v in subspaces.groupby("subspace_id", sort=False)}

    for marker in markers.itertuples(index=False):
        marker_row = pd.Series(marker._asdict())
        marker_id = str(marker_row["marker_id"])
        subspace_id = str(marker_row["subspace_id"])
        sub = grouped_subspaces.get(subspace_id)
        if sub is None or sub.empty:
            continue
        intervals = parse_marker_intervals(marker_row)
        mask = marker_mask(sub, intervals)

        denom = (
            sub.groupby([args.slide_col, args.response_col], dropna=False)
            .size()
            .reset_index(name="subspace_points")
        )
        if args.patient_col in sub.columns:
            patient_map = (
                sub[[args.slide_col, args.patient_col]]
                .drop_duplicates(args.slide_col)
                .set_index(args.slide_col)[args.patient_col]
            )
            denom[args.patient_col] = denom[args.slide_col].map(patient_map)

        hits = (
            sub.loc[mask]
            .groupby(args.slide_col, dropna=False)
            .size()
            .reset_index(name="marker_hits")
        )
        burden = denom.merge(hits, on=args.slide_col, how="left")
        burden["marker_hits"] = burden["marker_hits"].fillna(0).astype(int)
        burden = burden[burden["subspace_points"] >= args.min_total_subspace_points_per_slide].copy()
        if burden.empty:
            continue
        burden["marker_burden"] = burden["marker_hits"] / burden["subspace_points"]
        burden["marker_hits_per_1000"] = 1000.0 * burden["marker_burden"]
        burden.insert(0, "marker_id", marker_id)
        burden.insert(1, "subspace_id", subspace_id)
        if "marker_interval_text" in marker_row.index:
            burden["marker_interval_text"] = marker_row["marker_interval_text"]
        slide_rows.append(burden)

        labels = burden[args.response_col].astype(str)
        pos = burden.loc[labels == args.positive_label, args.score_metric].to_numpy(dtype=float)
        neg = burden.loc[labels == args.negative_label, args.score_metric].to_numpy(dtype=float)
        p_value = mannwhitney_p(pos, neg) if len(pos) >= args.min_slides_per_group and len(neg) >= args.min_slides_per_group else float("nan")
        stat = marker_row.to_dict()
        stat.update(
            {
                "slide_score_metric": args.score_metric,
                "n_positive_slides": int(len(pos)),
                "n_negative_slides": int(len(neg)),
                "positive_mean_slide_score": float(np.mean(pos)) if len(pos) else float("nan"),
                "negative_mean_slide_score": float(np.mean(neg)) if len(neg) else float("nan"),
                "positive_median_slide_score": float(np.median(pos)) if len(pos) else float("nan"),
                "negative_median_slide_score": float(np.median(neg)) if len(neg) else float("nan"),
                "delta_positive_minus_negative": (
                    float(np.mean(pos) - np.mean(neg)) if len(pos) and len(neg) else float("nan")
                ),
                "logfc_mean_slide_score": (
                    float(math.log2((np.mean(pos) + args.epsilon) / (np.mean(neg) + args.epsilon)))
                    if len(pos) and len(neg)
                    else float("nan")
                ),
                "auc_positive_higher": auc_higher(pos, neg),
                "mannwhitney_p_slide": p_value,
                "positive_mean_marker_hits": float(
                    burden.loc[labels == args.positive_label, "marker_hits"].mean()
                )
                if len(pos)
                else float("nan"),
                "negative_mean_marker_hits": float(
                    burden.loc[labels == args.negative_label, "marker_hits"].mean()
                )
                if len(neg)
                else float("nan"),
                "positive_mean_marker_burden": float(
                    burden.loc[labels == args.positive_label, "marker_burden"].mean()
                )
                if len(pos)
                else float("nan"),
                "negative_mean_marker_burden": float(
                    burden.loc[labels == args.negative_label, "marker_burden"].mean()
                )
                if len(neg)
                else float("nan"),
                "total_marker_hits": int(burden["marker_hits"].sum()),
                "total_subspace_points": int(burden["subspace_points"].sum()),
            }
        )
        stat_rows.append(stat)

    slide_scores = pd.concat(slide_rows, ignore_index=True) if slide_rows else pd.DataFrame()
    stats = pd.DataFrame(stat_rows)
    if not stats.empty:
        stats = stats.sort_values(["mannwhitney_p_slide", "fisher_p"], ascending=[True, True], na_position="last")

    slide_scores.to_csv(args.out_dir / "marker_slide_burden.tsv", sep="\t", index=False)
    stats.to_csv(args.out_dir / "marker_intervals_with_slide_level_p.tsv", sep="\t", index=False)

    summary = {
        "subspace_table": str(args.subspace_table),
        "marker_table": str(args.marker_table),
        "out_dir": str(args.out_dir),
        "n_markers_input": int(len(markers)),
        "n_markers_scored": int(len(stats)),
        "n_slide_marker_rows": int(len(slide_scores)),
        "response_col": args.response_col,
        "positive_label": args.positive_label,
        "negative_label": args.negative_label,
        "score_metric": args.score_metric,
        "test": f"Mann-Whitney U over slide-level {args.score_metric}",
    }
    (args.out_dir / "slide_level_marker_scoring_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
