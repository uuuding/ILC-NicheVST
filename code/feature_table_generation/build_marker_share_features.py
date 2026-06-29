#!/usr/bin/env python3
"""Convert marker long features to slide-level marker share vectors.

The existing burden features measure every marker independently, using the
marker's own subspace as denominator. This script builds a stricter N-dimensional
composition vector: for every slide, each marker value is its share among all
kept marker hits or burdens in that slide.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-feature-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument(
        "--mode",
        choices=["hit_share", "burden_share", "cluster_fraction"],
        default="hit_share",
        help=(
            "hit_share uses marker_hits / sum(marker_hits) per slide; "
            "burden_share uses marker_burden / sum(marker_burden) per slide; "
            "cluster_fraction uses marker_hits / total clusters in the same slide and scale."
        ),
    )
    parser.add_argument(
        "--multiscale-root",
        type=Path,
        help="Required for cluster_fraction; contains scales/*/adaptive_microenvironment_graph/microenvironment_clusters.tsv.",
    )
    parser.add_argument("--feature-prefix", default=None)
    return parser.parse_args()


def safe_name(value: object) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return name or "NA"


def load_scale_cluster_counts(
    multiscale_root: Path,
    scales: list[str],
    slide_col: str,
    sep: str,
) -> pd.DataFrame:
    parts = []
    for scale_id in scales:
        path = multiscale_root / "scales" / str(scale_id) / "adaptive_microenvironment_graph" / "microenvironment_clusters.tsv"
        if not path.exists():
            raise FileNotFoundError(f"missing cluster table for scale {scale_id}: {path}")
        clusters = pd.read_csv(path, sep=sep, usecols=lambda c: c in {slide_col, "cluster_uid"})
        missing = sorted({slide_col, "cluster_uid"} - set(clusters.columns))
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        counts = clusters.drop_duplicates("cluster_uid").groupby(slide_col).size().reset_index(name="scale_clusters")
        counts["scale_id"] = str(scale_id)
        parts.append(counts)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[slide_col, "scale_id", "scale_clusters"])


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.long_feature_table, sep=args.sep)
    required = {
        args.slide_col,
        args.response_col,
        args.patient_col,
        "panel_rank",
        "scale_id",
        "marker_id",
        "subspace_id",
        "marker_hits",
        "marker_burden",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"long feature table missing columns: {missing}")

    data = data.copy()
    data["panel_rank"] = pd.to_numeric(data["panel_rank"], errors="coerce").astype(int)
    data["marker_hits"] = pd.to_numeric(data["marker_hits"], errors="coerce").fillna(0.0)
    data["marker_burden"] = pd.to_numeric(data["marker_burden"], errors="coerce").fillna(0.0)
    data["marker_key"] = data.apply(
        lambda r: (
            f"m{int(r['panel_rank']):02d}_{safe_name(r['scale_id'])}_"
            f"{safe_name(r['marker_id'])}_{safe_name(r['subspace_id'])}"
        ),
        axis=1,
    )

    if args.mode == "cluster_fraction":
        if args.multiscale_root is None:
            raise ValueError("--multiscale-root is required when --mode cluster_fraction")
        scales = sorted(data["scale_id"].astype(str).unique())
        cluster_counts = load_scale_cluster_counts(args.multiscale_root, scales, args.slide_col, args.sep)
        data["scale_id"] = data["scale_id"].astype(str)
        data = data.merge(cluster_counts, on=[args.slide_col, "scale_id"], how="left")
        data["scale_clusters"] = pd.to_numeric(data["scale_clusters"], errors="coerce").fillna(0.0)
        data["cluster_fraction"] = np.where(
            data["scale_clusters"] > 0,
            data["marker_hits"].astype(float) / data["scale_clusters"],
            0.0,
        )
    value_col = {
        "hit_share": "marker_hits",
        "burden_share": "marker_burden",
        "cluster_fraction": "cluster_fraction",
    }[args.mode]
    prefix = args.feature_prefix or args.mode
    meta_cols = [args.slide_col, args.response_col, args.patient_col]
    meta = data[meta_cols].drop_duplicates(args.slide_col).sort_values(args.slide_col)

    work = data[[args.slide_col, "marker_key", value_col]].copy()
    work["raw_value"] = work[value_col].astype(float)
    if args.mode == "cluster_fraction":
        work["share"] = work["raw_value"]
    else:
        totals = work.groupby(args.slide_col)["raw_value"].transform("sum")
        work["share"] = np.where(totals > 0, work["raw_value"] / totals, 0.0)

    wide = work.pivot_table(
        index=args.slide_col,
        columns="marker_key",
        values="share",
        aggfunc="first",
        fill_value=0.0,
    ).reset_index()
    feature_cols = [c for c in wide.columns if c != args.slide_col]
    wide = wide.rename(columns={c: f"{prefix}__{c}" for c in feature_cols})
    feature_cols = [f"{prefix}__{c}" for c in feature_cols]
    wide = meta.merge(wide, on=args.slide_col, how="left")
    wide[feature_cols] = wide[feature_cols].fillna(0.0)

    feature_manifest = (
        data[
            [
                "panel_rank",
                "scale_id",
                "marker_id",
                "subspace_id",
                "marker_key",
                "marker_interval_text",
            ]
        ]
        .drop_duplicates("marker_key")
        .sort_values("panel_rank")
        .copy()
    )
    feature_manifest["feature_name"] = feature_manifest["marker_key"].map(lambda x: f"{prefix}__{x}")
    feature_manifest["feature_kind"] = args.mode

    wide_path = args.out_dir / "marker_share_slide_features_wide.tsv"
    long_path = args.out_dir / "marker_share_slide_features_long.tsv"
    manifest_path = args.out_dir / "marker_share_feature_manifest.tsv"
    run_manifest_path = args.out_dir / "marker_share_feature_run_manifest.json"

    long = data.merge(work[[args.slide_col, "marker_key", "share"]], on=[args.slide_col, "marker_key"], how="left")
    long = long.rename(columns={"share": args.mode})
    wide.to_csv(wide_path, sep=args.sep, index=False)
    long.to_csv(long_path, sep=args.sep, index=False)
    feature_manifest.to_csv(manifest_path, sep=args.sep, index=False)

    summary = {
        "long_feature_table": str(args.long_feature_table),
        "out_dir": str(args.out_dir),
        "mode": args.mode,
        "n_slides": int(wide[args.slide_col].nunique()),
        "n_features": int(len(feature_cols)),
        "feature_table": str(wide_path),
        "feature_manifest": str(manifest_path),
    }
    run_manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
