#!/usr/bin/env python3
"""Build slide-level classifier features from a fixed marker panel.

The marker panel is discovered on a training/balanced discovery set. This
script applies the fixed marker intervals to another multiscale graph output
and converts every slide into a feature vector.

V0 features are marker burdens. Optionally, V1 can also include mean Cell9
composition of marker-hit clusters.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning


CELL9_TYPES = [
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
    "Specialized",
    "Melanocyte",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-tsv", required=True, type=Path)
    parser.add_argument("--multiscale-root", required=True, type=Path)
    parser.add_argument("--label-tsv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--keep-col", default="keep_for_classifier_v1")
    parser.add_argument("--keep-values", default="yes", help="Comma-separated values to keep from --keep-col.")
    parser.add_argument("--max-panel-rank", type=int, default=None)
    parser.add_argument(
        "--include-hit-composition",
        action="store_true",
        help="Also add per-marker mean Cell9 composition among marker-hit clusters.",
    )
    parser.add_argument(
        "--fill-missing-burden",
        type=float,
        default=0.0,
        help="Burden value for slide/marker pairs with no matching subspace points.",
    )
    return parser.parse_args()


def parse_marker_intervals(row: pd.Series) -> list[dict[str, float | str]]:
    if "marker_interval_json" in row.index and pd.notna(row["marker_interval_json"]):
        return json.loads(str(row["marker_interval_json"]))
    text = str(row.get("marker_interval_text", ""))
    intervals: list[dict[str, float | str]] = []
    for cell_type, low, high in re.findall(r"([^=;\s]+)=\[(.*?),(.*?)\]", text):
        intervals.append({"cell_type": cell_type, "low": float(low), "high": float(high)})
    return intervals


def safe_feature_name(value: object) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return name or "NA"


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


def load_panel(args: argparse.Namespace) -> pd.DataFrame:
    panel = pd.read_csv(args.panel_tsv, sep=args.sep)
    if args.keep_col in panel.columns:
        keep_values = {v.strip() for v in args.keep_values.split(",") if v.strip()}
        panel = panel[panel[args.keep_col].astype(str).isin(keep_values)].copy()
    if args.max_panel_rank is not None and "panel_rank" in panel.columns:
        panel = panel[pd.to_numeric(panel["panel_rank"], errors="coerce") <= args.max_panel_rank].copy()
    required = {"scale_id", "marker_id", "subspace_id", "marker_interval_text"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"panel missing columns: {missing}")
    if "panel_rank" not in panel.columns:
        panel.insert(0, "panel_rank", np.arange(1, len(panel) + 1))
    panel["panel_rank"] = pd.to_numeric(panel["panel_rank"], errors="coerce").astype(int)
    return panel.sort_values(["panel_rank", "scale_id", "marker_id"]).reset_index(drop=True)


def load_slide_meta(args: argparse.Namespace) -> pd.DataFrame:
    labels = pd.read_csv(args.label_tsv, sep=args.sep)
    required = {args.slide_col, args.response_col}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"label table missing columns: {missing}")
    cols = [args.slide_col, args.response_col]
    if args.patient_col in labels.columns:
        cols.append(args.patient_col)
    meta = labels[cols].drop_duplicates(args.slide_col).copy()
    if args.patient_col not in meta.columns:
        meta[args.patient_col] = meta[args.slide_col]
    return meta.sort_values(args.slide_col).reset_index(drop=True)


def add_feature(
    wide: pd.DataFrame,
    feature_name: str,
    values: pd.Series,
    slide_col: str,
    fill_value: float,
) -> None:
    mapped = wide[slide_col].map(values)
    wide[feature_name] = pd.to_numeric(mapped, errors="coerce").fillna(fill_value).astype(float)


def main() -> int:
    args = parse_args()
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(args)
    slide_meta = load_slide_meta(args)
    wide = slide_meta.copy()

    long_rows: list[pd.DataFrame] = []
    feature_rows: list[dict[str, object]] = []
    composition_cols = [f"composition_{cell_type}" for cell_type in CELL9_TYPES]

    for scale_id, scale_panel in panel.groupby("scale_id", sort=False):
        scale_dir = args.multiscale_root / "scales" / str(scale_id) / "adaptive_microenvironment_graph"
        subspace_path = scale_dir / "microenvironment_subspaces.tsv"
        cluster_path = scale_dir / "microenvironment_clusters.tsv"
        if not subspace_path.exists():
            raise FileNotFoundError(f"missing subspace table for scale {scale_id}: {subspace_path}")

        subspaces = pd.read_csv(subspace_path, sep=args.sep)
        required_sub_cols = {args.slide_col, args.response_col, "subspace_id", "cluster_uid"}
        missing = sorted(required_sub_cols - set(subspaces.columns))
        if missing:
            raise ValueError(f"{subspace_path} missing columns: {missing}")

        clusters = None
        if args.include_hit_composition:
            if not cluster_path.exists():
                raise FileNotFoundError(f"missing cluster table for composition features: {cluster_path}")
            clusters = pd.read_csv(
                cluster_path,
                sep=args.sep,
                usecols=lambda c: c in {"cluster_uid", args.slide_col, *composition_cols},
            )
            missing_comp = sorted(set(composition_cols) - set(clusters.columns))
            if missing_comp:
                raise ValueError(f"{cluster_path} missing composition columns: {missing_comp}")

        grouped_subspaces = {str(k): v.copy() for k, v in subspaces.groupby("subspace_id", sort=False)}

        for marker in scale_panel.itertuples(index=False):
            row = pd.Series(marker._asdict())
            panel_rank = int(row["panel_rank"])
            marker_id = str(row["marker_id"])
            subspace_id = str(row["subspace_id"])
            feature_prefix = (
                f"m{panel_rank:02d}_{safe_feature_name(scale_id)}_"
                f"{safe_feature_name(marker_id)}_{safe_feature_name(subspace_id)}"
            )

            sub = grouped_subspaces.get(subspace_id)
            intervals = parse_marker_intervals(row)
            if sub is None or sub.empty:
                denom = pd.Series(dtype=float)
                hits = pd.Series(dtype=float)
                hit_clusters = pd.DataFrame(columns=["cluster_uid", args.slide_col])
            else:
                denom = sub.groupby(args.slide_col, dropna=False).size()
                mask = marker_mask(sub, intervals)
                hit_sub = sub.loc[mask, ["cluster_uid", args.slide_col]].copy()
                hit_clusters = hit_sub.drop_duplicates("cluster_uid")
                hits = hit_clusters.groupby(args.slide_col, dropna=False).size()

            marker_long = slide_meta.copy()
            marker_long.insert(0, "panel_rank", panel_rank)
            marker_long.insert(1, "scale_id", scale_id)
            marker_long.insert(2, "marker_id", marker_id)
            marker_long.insert(3, "subspace_id", subspace_id)
            marker_long.insert(4, "marker_interval_text", row.get("marker_interval_text", ""))
            marker_long["subspace_points"] = (
                marker_long[args.slide_col].map(denom).fillna(0).astype(int)
            )
            marker_long["marker_hits"] = marker_long[args.slide_col].map(hits).fillna(0).astype(int)
            marker_long["marker_burden"] = np.where(
                marker_long["subspace_points"] > 0,
                marker_long["marker_hits"] / marker_long["subspace_points"],
                args.fill_missing_burden,
            )
            marker_long["marker_hits_per_1000"] = 1000.0 * marker_long["marker_burden"]
            long_rows.append(marker_long)

            burden_by_slide = marker_long.set_index(args.slide_col)["marker_burden"]
            hits_by_slide = marker_long.set_index(args.slide_col)["marker_hits"]
            denom_by_slide = marker_long.set_index(args.slide_col)["subspace_points"]
            add_feature(wide, f"{feature_prefix}__burden", burden_by_slide, args.slide_col, args.fill_missing_burden)
            add_feature(wide, f"{feature_prefix}__hits", hits_by_slide, args.slide_col, 0.0)
            add_feature(wide, f"{feature_prefix}__subspace_points", denom_by_slide, args.slide_col, 0.0)
            feature_rows.append(
                {
                    "feature_name": f"{feature_prefix}__burden",
                    "feature_kind": "marker_burden",
                    "panel_rank": panel_rank,
                    "scale_id": scale_id,
                    "marker_id": marker_id,
                    "subspace_id": subspace_id,
                    "marker_interval_text": row.get("marker_interval_text", ""),
                }
            )

            if args.include_hit_composition and clusters is not None:
                hit_comp = hit_clusters[["cluster_uid"]].merge(clusters, on="cluster_uid", how="inner")
                comp_means = hit_comp.groupby(args.slide_col, dropna=False)[composition_cols].mean()
                for cell_type, comp_col in zip(CELL9_TYPES, composition_cols):
                    feature_name = f"{feature_prefix}__hit_mean_{safe_feature_name(cell_type)}"
                    values = comp_means[comp_col] if comp_col in comp_means.columns else pd.Series(dtype=float)
                    add_feature(wide, feature_name, values, args.slide_col, 0.0)
                    feature_rows.append(
                        {
                            "feature_name": feature_name,
                            "feature_kind": "hit_mean_composition",
                            "panel_rank": panel_rank,
                            "scale_id": scale_id,
                            "marker_id": marker_id,
                            "subspace_id": subspace_id,
                            "cell_type": cell_type,
                            "marker_interval_text": row.get("marker_interval_text", ""),
                        }
                    )

    long = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    features = pd.DataFrame(feature_rows)

    panel.to_csv(args.out_dir / "marker_panel_used.tsv", sep=args.sep, index=False)
    long.to_csv(args.out_dir / "marker_panel_slide_features_long.tsv", sep=args.sep, index=False)
    wide.to_csv(args.out_dir / "marker_panel_slide_features_wide.tsv", sep=args.sep, index=False)
    features.to_csv(args.out_dir / "marker_panel_feature_manifest.tsv", sep=args.sep, index=False)

    manifest = {
        "panel_tsv": str(args.panel_tsv),
        "multiscale_root": str(args.multiscale_root),
        "label_tsv": str(args.label_tsv),
        "out_dir": str(args.out_dir),
        "n_panel_markers": int(len(panel)),
        "n_slides": int(len(slide_meta)),
        "n_features": int(len(features)),
        "include_hit_composition": bool(args.include_hit_composition),
        "feature_table": str(args.out_dir / "marker_panel_slide_features_wide.tsv"),
        "long_table": str(args.out_dir / "marker_panel_slide_features_long.tsv"),
    }
    (args.out_dir / "marker_panel_slide_features_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
