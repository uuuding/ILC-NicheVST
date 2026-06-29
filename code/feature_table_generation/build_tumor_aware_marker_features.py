#!/usr/bin/env python3
"""Build tumor-aware slide-level classifier features from a fixed marker panel.

This extends the baseline marker burden features by mapping every marker-hit
cluster to a slide-level tumor probability grid. For each marker, the default
features are:

- tumor_in_burden: hit clusters inside predicted tumor / marker subspace points
- tumor_out_burden: hit clusters outside predicted tumor / marker subspace points

Optional summary features can also be exported:

- hit_mean_tumor_prob: mean tumor probability among marker-hit clusters
- hit_tumor_in_fraction: fraction of marker-hit clusters inside predicted tumor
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
from sklearn.neighbors import NearestNeighbors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-tsv", required=True, type=Path)
    parser.add_argument("--multiscale-root", required=True, type=Path)
    parser.add_argument("--label-tsv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--tumor-grid-dir", type=Path, default=None)
    parser.add_argument("--tumor-grid-table", type=Path, default=None)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--keep-col", default="keep_for_classifier_v1")
    parser.add_argument("--keep-values", default="yes")
    parser.add_argument("--max-panel-rank", type=int, default=None)
    parser.add_argument("--fill-missing-burden", type=float, default=0.0)
    parser.add_argument("--tumor-prob-col", default="tumor_probability")
    parser.add_argument("--tumor-threshold", type=float, default=0.5)
    parser.add_argument("--boundary-width-grid-steps", type=float, default=1.0)
    parser.add_argument("--center-x-col", default="center_x")
    parser.add_argument("--center-y-col", default="center_y")
    parser.add_argument("--cluster-x-col", default="root_x")
    parser.add_argument("--cluster-y-col", default="root_y")
    parser.add_argument("--min-tissue-fraction", type=float, default=0.0)
    parser.add_argument(
        "--include-hit-mean-tumor-prob",
        action="store_true",
        help="Add per-marker mean tumor probability among marker-hit clusters.",
    )
    parser.add_argument(
        "--include-hit-tumor-in-fraction",
        action="store_true",
        help="Add per-marker fraction of hit clusters inside tumor.",
    )
    parser.add_argument(
        "--allow-missing-grids",
        action="store_true",
        help="Allow slides without tumor grids; their tumor-aware features become zero.",
    )
    return parser.parse_args()


def canonical_slide_id(value: object) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_").lower()
    return name or "na"


def safe_feature_name(value: object) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return name or "NA"


def parse_marker_intervals(row: pd.Series) -> list[dict[str, float | str]]:
    if "marker_interval_json" in row.index and pd.notna(row["marker_interval_json"]):
        return json.loads(str(row["marker_interval_json"]))
    text = str(row.get("marker_interval_text", ""))
    intervals: list[dict[str, float | str]] = []
    for cell_type, low, high in re.findall(r"([^=;\s]+)=\[(.*?),(.*?)\]", text):
        intervals.append({"cell_type": cell_type, "low": float(low), "high": float(high)})
    return intervals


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
    meta["slide_key"] = meta[args.slide_col].map(canonical_slide_id)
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


def load_grid_file(
    path: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    keep_cols = {
        args.slide_col,
        args.center_x_col,
        args.center_y_col,
        args.tumor_prob_col,
        "tissue_fraction",
        "empty_crop",
        "image_name",
    }
    grid = pd.read_csv(path, sep=args.sep, usecols=lambda c: c in keep_cols)
    if args.slide_col not in grid.columns:
        if "image_name" in grid.columns:
            grid[args.slide_col] = Path(str(grid["image_name"].iloc[0])).stem
        else:
            grid[args.slide_col] = path.name.replace("_tumor_probability_grid.tsv", "")
    required = {args.slide_col, args.center_x_col, args.center_y_col, args.tumor_prob_col}
    missing = sorted(required - set(grid.columns))
    if missing:
        raise ValueError(f"{path} missing tumor grid columns: {missing}")
    if "tissue_fraction" in grid.columns:
        tissue = pd.to_numeric(grid["tissue_fraction"], errors="coerce").fillna(0.0)
        grid = grid.loc[tissue >= args.min_tissue_fraction].copy()
    if "empty_crop" in grid.columns:
        empty_crop = pd.to_numeric(grid["empty_crop"], errors="coerce").fillna(0.0)
        grid = grid.loc[empty_crop <= 0].copy()
    grid = grid.dropna(subset=[args.center_x_col, args.center_y_col, args.tumor_prob_col]).copy()
    grid["slide_key"] = grid[args.slide_col].map(canonical_slide_id)
    return grid


def load_tumor_grid_index(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    if bool(args.tumor_grid_dir) == bool(args.tumor_grid_table):
        raise ValueError("provide exactly one of --tumor-grid-dir or --tumor-grid-table")

    index: dict[str, list[pd.DataFrame]] = {}
    if args.tumor_grid_dir is not None:
        paths = sorted(args.tumor_grid_dir.glob("*_tumor_probability_grid.tsv"))
        if not paths:
            raise FileNotFoundError(f"no tumor grid files found in {args.tumor_grid_dir}")
        for path in paths:
            grid = load_grid_file(path, args)
            if grid.empty:
                continue
            for slide_key, part in grid.groupby("slide_key", sort=False):
                index.setdefault(slide_key, []).append(part.copy())
    else:
        grid = load_grid_file(args.tumor_grid_table, args)
        if grid.empty:
            raise ValueError(f"tumor grid table is empty after filtering: {args.tumor_grid_table}")
        for slide_key, part in grid.groupby("slide_key", sort=False):
            index.setdefault(slide_key, []).append(part.copy())

    merged: dict[str, pd.DataFrame] = {}
    for slide_key, frames in index.items():
        keep_cols = [args.slide_col, "slide_key", args.center_x_col, args.center_y_col, args.tumor_prob_col]
        merged[slide_key] = pd.concat(frames, ignore_index=True)[keep_cols].drop_duplicates().reset_index(drop=True)
    return merged


def infer_grid_spacing(grid_xy: np.ndarray) -> float:
    diffs: list[float] = []
    for axis in range(2):
        values = np.unique(grid_xy[:, axis])
        values.sort()
        positive = np.diff(values)
        positive = positive[positive > 0]
        if len(positive):
            diffs.append(float(np.median(positive)))
    if not diffs:
        raise ValueError("cannot infer tumor-grid spacing")
    return float(np.median(diffs))


def build_cluster_tumor_map(
    clusters: pd.DataFrame,
    tumor_grids: dict[str, pd.DataFrame],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    work = clusters[["cluster_uid", args.slide_col, args.cluster_x_col, args.cluster_y_col]].copy()
    work["slide_key"] = work[args.slide_col].map(canonical_slide_id)

    missing_keys: list[str] = []
    mapped_parts: list[pd.DataFrame] = []
    qc_rows: list[dict[str, object]] = []

    for slide_key, slide_clusters in work.groupby("slide_key", sort=False):
        grid = tumor_grids.get(slide_key)
        if grid is None or grid.empty:
            missing_keys.append(slide_key)
            continue

        cluster_xy = slide_clusters[[args.cluster_x_col, args.cluster_y_col]].apply(pd.to_numeric, errors="coerce")
        cluster_xy = cluster_xy.fillna(-1.0).to_numpy(dtype=float)
        grid_xy = grid[[args.center_x_col, args.center_y_col]].apply(pd.to_numeric, errors="coerce")
        grid_xy = grid_xy.fillna(-1.0).to_numpy(dtype=float)
        if len(grid_xy) == 0:
            missing_keys.append(slide_key)
            continue

        nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nn.fit(grid_xy)
        dist, idx = nn.kneighbors(cluster_xy)
        matched = grid.iloc[idx[:, 0]].reset_index(drop=True)
        part = slide_clusters[["cluster_uid", args.slide_col]].reset_index(drop=True).copy()
        part["slide_key"] = slide_key
        part["cluster_tumor_probability"] = pd.to_numeric(
            matched[args.tumor_prob_col],
            errors="coerce",
        ).fillna(0.0)
        part["cluster_tumor_in"] = part["cluster_tumor_probability"] >= args.tumor_threshold
        part["nearest_tumor_grid_distance"] = dist[:, 0].astype(float)
        grid_spacing = infer_grid_spacing(grid_xy)
        grid_prob = pd.to_numeric(grid[args.tumor_prob_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        tumor_mask = grid_prob >= args.tumor_threshold
        if tumor_mask.any() and (~tumor_mask).any():
            tumor_nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(grid_xy[tumor_mask])
            non_nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(grid_xy[~tumor_mask])
            dist_tumor = tumor_nn.kneighbors(cluster_xy, return_distance=True)[0][:, 0]
            dist_non = non_nn.kneighbors(cluster_xy, return_distance=True)[0][:, 0]
            signed_steps = (dist_non - dist_tumor) / (2.0 * grid_spacing)
        elif tumor_mask.any():
            signed_steps = np.full(len(cluster_xy), np.inf)
        else:
            signed_steps = np.full(len(cluster_xy), -np.inf)
        margin = np.isfinite(signed_steps) & (np.abs(signed_steps) <= args.boundary_width_grid_steps)
        part["cluster_signed_boundary_distance_steps"] = signed_steps
        part["cluster_compartment"] = np.where(
            margin,
            "margin",
            np.where(part["cluster_tumor_in"].to_numpy(), "core", "non"),
        )
        mapped_parts.append(part)

        qc_rows.append(
            {
                "slide_key": slide_key,
                "slide_id_grid": str(matched[args.slide_col].iloc[0]) if not matched.empty else "",
                "n_clusters": int(len(slide_clusters)),
                "n_grid_points": int(len(grid)),
                "mean_nearest_tumor_grid_distance": float(np.mean(dist[:, 0])) if len(dist) else float("nan"),
                "median_nearest_tumor_grid_distance": float(np.median(dist[:, 0])) if len(dist) else float("nan"),
                "grid_spacing": grid_spacing,
                "n_core_clusters": int((part["cluster_compartment"] == "core").sum()),
                "n_margin_clusters": int((part["cluster_compartment"] == "margin").sum()),
                "n_non_clusters": int((part["cluster_compartment"] == "non").sum()),
            }
        )

    cluster_tumor = (
        pd.concat(mapped_parts, ignore_index=True)
        if mapped_parts
        else pd.DataFrame(
            columns=[
                "cluster_uid",
                args.slide_col,
                "slide_key",
                "cluster_tumor_probability",
                "cluster_tumor_in",
                "nearest_tumor_grid_distance",
                "cluster_signed_boundary_distance_steps",
                "cluster_compartment",
            ]
        )
    )
    qc = pd.DataFrame(qc_rows)
    return cluster_tumor, sorted(set(missing_keys)), qc


def main() -> int:
    args = parse_args()
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(args)
    slide_meta = load_slide_meta(args)
    tumor_grids = load_tumor_grid_index(args)
    slide_keys_keep = set(slide_meta["slide_key"])

    wide = slide_meta[[args.slide_col, args.response_col, args.patient_col]].copy()
    long_rows: list[pd.DataFrame] = []
    feature_rows: list[dict[str, object]] = []
    qc_rows: list[pd.DataFrame] = []
    missing_grid_slide_keys_total: set[str] = set()

    for scale_id, scale_panel in panel.groupby("scale_id", sort=False):
        scale_dir = args.multiscale_root / "scales" / str(scale_id) / "adaptive_microenvironment_graph"
        subspace_path = scale_dir / "microenvironment_subspaces.tsv"
        cluster_path = scale_dir / "microenvironment_clusters.tsv"
        if not subspace_path.exists():
            raise FileNotFoundError(f"missing subspace table for scale {scale_id}: {subspace_path}")
        if not cluster_path.exists():
            raise FileNotFoundError(f"missing cluster table for scale {scale_id}: {cluster_path}")

        subspaces = pd.read_csv(subspace_path, sep=args.sep)
        required_sub_cols = {args.slide_col, args.response_col, "subspace_id", "cluster_uid"}
        missing_sub = sorted(required_sub_cols - set(subspaces.columns))
        if missing_sub:
            raise ValueError(f"{subspace_path} missing columns: {missing_sub}")
        subspaces["slide_key"] = subspaces[args.slide_col].map(canonical_slide_id)
        subspaces = subspaces.loc[subspaces["slide_key"].isin(slide_keys_keep)].copy()

        clusters = pd.read_csv(
            cluster_path,
            sep=args.sep,
            usecols=lambda c: c in {"cluster_uid", args.slide_col, args.cluster_x_col, args.cluster_y_col},
        )
        required_cluster_cols = {"cluster_uid", args.slide_col, args.cluster_x_col, args.cluster_y_col}
        missing_cluster = sorted(required_cluster_cols - set(clusters.columns))
        if missing_cluster:
            raise ValueError(f"{cluster_path} missing columns: {missing_cluster}")
        clusters["slide_key"] = clusters[args.slide_col].map(canonical_slide_id)
        clusters = clusters.loc[clusters["slide_key"].isin(slide_keys_keep)].copy()

        cluster_tumor, missing_keys, scale_qc = build_cluster_tumor_map(clusters, tumor_grids, args)
        if missing_keys and not args.allow_missing_grids:
            raise FileNotFoundError(
                f"missing tumor grids for scale {scale_id} slides: {missing_keys[:8]}"
                + (" ..." if len(missing_keys) > 8 else "")
            )
        missing_grid_slide_keys_total.update(missing_keys)
        if not scale_qc.empty:
            scale_qc.insert(0, "scale_id", scale_id)
            qc_rows.append(scale_qc)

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
                hit_clusters = pd.DataFrame(columns=["cluster_uid", args.slide_col])
            else:
                denom = sub.groupby(args.slide_col, dropna=False).size()
                mask = marker_mask(sub, intervals)
                hit_sub = sub.loc[mask, ["cluster_uid", args.slide_col]].copy()
                hit_clusters = hit_sub.drop_duplicates("cluster_uid")

            hit_with_tumor = hit_clusters.merge(
                cluster_tumor[
                    [
                        "cluster_uid",
                        "cluster_tumor_probability",
                        "cluster_tumor_in",
                        "cluster_signed_boundary_distance_steps",
                        "cluster_compartment",
                    ]
                ],
                on="cluster_uid",
                how="left",
            )
            hit_with_tumor["tumor_mapped"] = hit_with_tumor["cluster_tumor_probability"].notna()

            in_hits = (
                hit_with_tumor.loc[hit_with_tumor["tumor_mapped"] & hit_with_tumor["cluster_tumor_in"]]
                .groupby(args.slide_col, dropna=False)
                .size()
            )
            out_hits = (
                hit_with_tumor.loc[hit_with_tumor["tumor_mapped"] & ~hit_with_tumor["cluster_tumor_in"]]
                .groupby(args.slide_col, dropna=False)
                .size()
            )
            compartment_hits = {
                compartment: (
                    hit_with_tumor.loc[
                        hit_with_tumor["tumor_mapped"]
                        & (hit_with_tumor["cluster_compartment"] == compartment)
                    ]
                    .groupby(args.slide_col, dropna=False)
                    .size()
                )
                for compartment in ("core", "margin", "non")
            }
            mapped_hits = (
                hit_with_tumor.loc[hit_with_tumor["tumor_mapped"]]
                .groupby(args.slide_col, dropna=False)
                .size()
            )
            total_hits = hit_clusters.groupby(args.slide_col, dropna=False).size()
            mean_tumor_prob = (
                hit_with_tumor.loc[hit_with_tumor["tumor_mapped"]]
                .groupby(args.slide_col, dropna=False)["cluster_tumor_probability"]
                .mean()
            )

            marker_long = slide_meta.copy()
            marker_long.insert(0, "panel_rank", panel_rank)
            marker_long.insert(1, "scale_id", scale_id)
            marker_long.insert(2, "marker_id", marker_id)
            marker_long.insert(3, "subspace_id", subspace_id)
            marker_long.insert(4, "marker_interval_text", row.get("marker_interval_text", ""))
            marker_long["subspace_points"] = marker_long[args.slide_col].map(denom).fillna(0).astype(int)
            marker_long["marker_hits"] = marker_long[args.slide_col].map(total_hits).fillna(0).astype(int)
            marker_long["marker_hits_with_tumor_map"] = marker_long[args.slide_col].map(mapped_hits).fillna(0).astype(int)
            marker_long["marker_tumor_in_hits"] = marker_long[args.slide_col].map(in_hits).fillna(0).astype(int)
            marker_long["marker_tumor_out_hits"] = marker_long[args.slide_col].map(out_hits).fillna(0).astype(int)
            for compartment in ("core", "margin", "non"):
                marker_long[f"marker_{compartment}_hits"] = (
                    marker_long[args.slide_col].map(compartment_hits[compartment]).fillna(0).astype(int)
                )
                marker_long[f"marker_{compartment}_burden"] = np.where(
                    marker_long["subspace_points"] > 0,
                    marker_long[f"marker_{compartment}_hits"] / marker_long["subspace_points"],
                    args.fill_missing_burden,
                )
            marker_long["marker_tumor_in_burden"] = np.where(
                marker_long["subspace_points"] > 0,
                marker_long["marker_tumor_in_hits"] / marker_long["subspace_points"],
                args.fill_missing_burden,
            )
            marker_long["marker_tumor_out_burden"] = np.where(
                marker_long["subspace_points"] > 0,
                marker_long["marker_tumor_out_hits"] / marker_long["subspace_points"],
                args.fill_missing_burden,
            )
            marker_long["marker_hit_mean_tumor_prob"] = (
                marker_long[args.slide_col].map(mean_tumor_prob).fillna(0.0).astype(float)
            )
            marker_long["marker_hit_tumor_in_fraction"] = np.where(
                marker_long["marker_hits_with_tumor_map"] > 0,
                marker_long["marker_tumor_in_hits"] / marker_long["marker_hits_with_tumor_map"],
                0.0,
            )
            long_rows.append(marker_long)

            add_feature(
                wide,
                f"{feature_prefix}__tumor_in_burden",
                marker_long.set_index(args.slide_col)["marker_tumor_in_burden"],
                args.slide_col,
                args.fill_missing_burden,
            )
            feature_rows.append(
                {
                    "feature_name": f"{feature_prefix}__tumor_in_burden",
                    "feature_kind": "marker_tumor_in_burden",
                    "panel_rank": panel_rank,
                    "scale_id": scale_id,
                    "marker_id": marker_id,
                    "subspace_id": subspace_id,
                    "marker_interval_text": row.get("marker_interval_text", ""),
                }
            )

            for compartment in ("core", "margin", "non"):
                feature_name = f"{feature_prefix}__{compartment}_burden"
                add_feature(
                    wide,
                    feature_name,
                    marker_long.set_index(args.slide_col)[f"marker_{compartment}_burden"],
                    args.slide_col,
                    args.fill_missing_burden,
                )
                feature_rows.append(
                    {
                        "feature_name": feature_name,
                        "feature_kind": f"marker_{compartment}_burden",
                        "panel_rank": panel_rank,
                        "scale_id": scale_id,
                        "marker_id": marker_id,
                        "subspace_id": subspace_id,
                        "marker_interval_text": row.get("marker_interval_text", ""),
                    }
                )

            add_feature(
                wide,
                f"{feature_prefix}__tumor_out_burden",
                marker_long.set_index(args.slide_col)["marker_tumor_out_burden"],
                args.slide_col,
                args.fill_missing_burden,
            )
            feature_rows.append(
                {
                    "feature_name": f"{feature_prefix}__tumor_out_burden",
                    "feature_kind": "marker_tumor_out_burden",
                    "panel_rank": panel_rank,
                    "scale_id": scale_id,
                    "marker_id": marker_id,
                    "subspace_id": subspace_id,
                    "marker_interval_text": row.get("marker_interval_text", ""),
                }
            )

            if args.include_hit_mean_tumor_prob:
                add_feature(
                    wide,
                    f"{feature_prefix}__hit_mean_tumor_prob",
                    marker_long.set_index(args.slide_col)["marker_hit_mean_tumor_prob"],
                    args.slide_col,
                    0.0,
                )
                feature_rows.append(
                    {
                        "feature_name": f"{feature_prefix}__hit_mean_tumor_prob",
                        "feature_kind": "marker_hit_mean_tumor_prob",
                        "panel_rank": panel_rank,
                        "scale_id": scale_id,
                        "marker_id": marker_id,
                        "subspace_id": subspace_id,
                        "marker_interval_text": row.get("marker_interval_text", ""),
                    }
                )

            if args.include_hit_tumor_in_fraction:
                add_feature(
                    wide,
                    f"{feature_prefix}__hit_tumor_in_fraction",
                    marker_long.set_index(args.slide_col)["marker_hit_tumor_in_fraction"],
                    args.slide_col,
                    0.0,
                )
                feature_rows.append(
                    {
                        "feature_name": f"{feature_prefix}__hit_tumor_in_fraction",
                        "feature_kind": "marker_hit_tumor_in_fraction",
                        "panel_rank": panel_rank,
                        "scale_id": scale_id,
                        "marker_id": marker_id,
                        "subspace_id": subspace_id,
                        "marker_interval_text": row.get("marker_interval_text", ""),
                    }
                )

    long = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    features = pd.DataFrame(feature_rows)
    qc = pd.concat(qc_rows, ignore_index=True) if qc_rows else pd.DataFrame()

    panel.to_csv(args.out_dir / "marker_panel_used.tsv", sep=args.sep, index=False)
    long.to_csv(args.out_dir / "marker_tumor_slide_features_long.tsv", sep=args.sep, index=False)
    wide.to_csv(args.out_dir / "marker_tumor_slide_features_wide.tsv", sep=args.sep, index=False)
    features.to_csv(args.out_dir / "marker_tumor_feature_manifest.tsv", sep=args.sep, index=False)
    qc.to_csv(args.out_dir / "cluster_tumor_mapping_qc.tsv", sep=args.sep, index=False)

    manifest = {
        "panel_tsv": str(args.panel_tsv),
        "multiscale_root": str(args.multiscale_root),
        "label_tsv": str(args.label_tsv),
        "out_dir": str(args.out_dir),
        "tumor_grid_dir": str(args.tumor_grid_dir) if args.tumor_grid_dir else None,
        "tumor_grid_table": str(args.tumor_grid_table) if args.tumor_grid_table else None,
        "tumor_threshold": float(args.tumor_threshold),
        "boundary_width_grid_steps": float(args.boundary_width_grid_steps),
        "exclusive_compartments": {
            "core": "tumor probability >= threshold and outside margin",
            "margin": "absolute signed boundary distance <= boundary_width_grid_steps",
            "non": "tumor probability < threshold and outside margin",
        },
        "min_tissue_fraction": float(args.min_tissue_fraction),
        "n_panel_markers": int(len(panel)),
        "n_slides": int(len(slide_meta)),
        "n_features": int(len(features)),
        "include_hit_mean_tumor_prob": bool(args.include_hit_mean_tumor_prob),
        "include_hit_tumor_in_fraction": bool(args.include_hit_tumor_in_fraction),
        "allow_missing_grids": bool(args.allow_missing_grids),
        "n_missing_grid_slides": int(len(missing_grid_slide_keys_total)),
        "missing_grid_slide_keys": sorted(missing_grid_slide_keys_total),
        "feature_table": str(args.out_dir / "marker_tumor_slide_features_wide.tsv"),
        "long_table": str(args.out_dir / "marker_tumor_slide_features_long.tsv"),
        "mapping_qc_table": str(args.out_dir / "cluster_tumor_mapping_qc.tsv"),
    }
    (args.out_dir / "marker_tumor_slide_features_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
