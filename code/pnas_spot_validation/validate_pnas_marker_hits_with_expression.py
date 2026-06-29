#!/usr/bin/env python3
"""Validate fixed ILC115 spatial marker hits with PNAS Visium gene expression."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree


GENE_SETS = {
    "Blood_vessel": ["PECAM1", "VWF", "EMCN", "KDR", "ENG", "RAMP2", "PLVAP", "CLDN5"],
    "Fibroblast_Myofibroblast": [
        "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "COL6A2",
        "COL5A1", "FAP", "ACTA2", "TAGLN", "PDGFRB",
    ],
    "Epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT14", "MUC1", "ESR1",
        "ERBB2", "CDH1",
    ],
    "T_NK": ["CD3D", "CD3E", "TRBC1", "TRBC2", "NKG7", "GNLY", "PRF1", "GZMB", "CCL5"],
    "B_Plasma": [
        "CD79A", "MS4A1", "CD74", "CD37", "CD79B", "JCHAIN", "MZB1", "SDC1",
        "IGHG1", "CD38",
    ],
    "Myeloid": [
        "LST1", "TYROBP", "FCER1G", "CTSS", "C1QA", "C1QB", "C1QC", "S100A8",
        "S100A9", "LYZ",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-panel", type=Path, required=True)
    parser.add_argument("--multiscale-root", type=Path, required=True)
    parser.add_argument("--spot-table", type=Path, required=True)
    parser.add_argument("--expression-table", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--keep-column", default="keep_for_doctor_review")
    parser.add_argument("--keep-value", default="yes")
    parser.add_argument("--min-hit-spots-per-slide", type=int, default=5)
    parser.add_argument("--min-control-spots-per-slide", type=int, default=5)
    parser.add_argument("--control-radius-factor", type=float, default=2.5)
    parser.add_argument("--spot-radius-factor", type=float, default=0.55)
    return parser.parse_args()


def parse_interval(text: str) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    pattern = re.compile(r"\s*([^=;]+)\s*=\s*\[\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]")
    for part in str(text).split(";"):
        match = pattern.fullmatch(part.strip())
        if not match:
            raise ValueError(f"Cannot parse marker interval component: {part!r}")
        bounds[match.group(1).strip()] = (float(match.group(2)), float(match.group(3)))
    return bounds


def bh_adjust(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.dropna().astype(float)
    if valid.empty:
        return result
    order = valid.sort_values().index
    ranked = valid.loc[order].to_numpy()
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result.loc[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def safe_wilcoxon(differences: np.ndarray, alternative: str) -> float:
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    if len(differences) < 3 or np.allclose(differences, 0.0):
        return np.nan
    try:
        return float(stats.wilcoxon(differences, alternative=alternative).pvalue)
    except ValueError:
        return np.nan


def robust_zscore(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = frame[columns].to_numpy(dtype=float)
    median = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - median), axis=0)
    scale = np.where(mad > 1e-8, 1.4826 * mad, np.nanstd(values, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    return pd.DataFrame((values - median) / scale, index=frame.index, columns=columns)


def slide_id_from_sample(value: object) -> str:
    text = str(value).strip()
    if text.upper().startswith("ST"):
        return text.upper()
    try:
        return f"ST{int(float(text))}"
    except ValueError:
        match = re.search(r"(\d+)", text)
        if not match:
            raise ValueError(f"Cannot derive slide ID from sample_id={value!r}")
        return f"ST{int(match.group(1))}"


def marker_hit_masks(
    spots: pd.DataFrame,
    all_clusters: pd.DataFrame,
    hit_cluster_uids: set[str],
    control_radius_factor: float,
    spot_radius_factor: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    coordinates = spots[["x_fullres", "y_fullres"]].to_numpy(dtype=float)
    if len(coordinates) < 2:
        spacing = 0.0
    else:
        distances, _ = cKDTree(coordinates).query(coordinates, k=2)
        spacing = float(np.nanmedian(distances[:, 1]))
    padding = spot_radius_factor * spacing
    roots = all_clusters[["root_x", "root_y"]].to_numpy(dtype=float)
    nearest_distance, nearest_index = cKDTree(roots).query(coordinates, k=1)
    nearest = all_clusters.iloc[nearest_index].reset_index(drop=True)
    nearest_radius = np.maximum(
        pd.to_numeric(nearest["radius"], errors="coerce").fillna(spacing).to_numpy(dtype=float),
        spacing,
    )
    within_bbox = (
        (coordinates[:, 0] >= pd.to_numeric(nearest["bbox_x0"], errors="coerce").to_numpy(dtype=float) - padding)
        & (coordinates[:, 0] <= pd.to_numeric(nearest["bbox_x1"], errors="coerce").to_numpy(dtype=float) + padding)
        & (coordinates[:, 1] >= pd.to_numeric(nearest["bbox_y0"], errors="coerce").to_numpy(dtype=float) - padding)
        & (coordinates[:, 1] <= pd.to_numeric(nearest["bbox_y1"], errors="coerce").to_numpy(dtype=float) + padding)
    )
    assigned = within_bbox & (nearest_distance <= nearest_radius + padding)
    nearest_is_hit = nearest["cluster_uid"].astype(str).isin(hit_cluster_uids).to_numpy()
    hit = assigned & nearest_is_hit
    local = np.zeros(len(spots), dtype=bool)
    hit_clusters = all_clusters[all_clusters["cluster_uid"].astype(str).isin(hit_cluster_uids)]
    for cluster in hit_clusters.itertuples(index=False):
        dx = coordinates[:, 0] - float(cluster.root_x)
        dy = coordinates[:, 1] - float(cluster.root_y)
        distance = np.sqrt(dx * dx + dy * dy)
        radius = max(float(cluster.radius), spacing)
        local |= distance <= control_radius_factor * radius + padding
    control = assigned & local & ~nearest_is_hit
    return hit, control, spacing


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(args.marker_panel, sep="\t")
    if args.keep_column in panel.columns:
        panel = panel[panel[args.keep_column].astype(str).str.lower().eq(args.keep_value.lower())].copy()
    if panel.empty:
        raise ValueError("No markers selected from marker panel")
    panel["interval_bounds"] = panel["marker_interval_text"].map(parse_interval)

    spot_columns = ["spot", "sample_id", "in_tissue", "x_fullres", "y_fullres"]
    spots = pd.read_csv(args.spot_table, sep="\t", usecols=spot_columns)
    spots = spots[pd.to_numeric(spots["in_tissue"], errors="coerce").fillna(0).eq(1)].copy()
    spots["slide_id"] = spots["sample_id"].map(slide_id_from_sample)
    spots["x_fullres"] = pd.to_numeric(spots["x_fullres"], errors="coerce")
    spots["y_fullres"] = pd.to_numeric(spots["y_fullres"], errors="coerce")
    spots = spots.dropna(subset=["x_fullres", "y_fullres"]).drop_duplicates("spot")

    expression = pd.read_csv(args.expression_table, sep="\t")
    available_genes = sorted(set(expression.columns) & {gene for genes in GENE_SETS.values() for gene in genes})
    if not available_genes:
        raise ValueError("Expression table contains none of the requested lineage genes")
    expression = expression[["spot", *available_genes]].drop_duplicates("spot")
    spots = spots.merge(expression, on="spot", how="inner", validate="one_to_one")
    if spots.empty:
        raise ValueError("Spot coordinate and expression tables did not align")

    score_frames: list[pd.DataFrame] = []
    for _, slide_frame in spots.groupby("slide_id", sort=False):
        current = slide_frame.copy()
        zscores = robust_zscore(current, available_genes)
        for gene_set, genes in GENE_SETS.items():
            present = [gene for gene in genes if gene in zscores.columns]
            current[f"score_{gene_set}"] = zscores[present].mean(axis=1)
        score_frames.append(current)
    spots = pd.concat(score_frames, ignore_index=True)

    cluster_tables: dict[str, pd.DataFrame] = {}
    for scale_id in sorted(panel["scale_id"].astype(str).unique()):
        path = args.multiscale_root / "scales" / scale_id / "adaptive_microenvironment_graph" / "microenvironment_clusters.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Missing graph cluster table for {scale_id}: {path}")
        cluster_tables[scale_id] = pd.read_csv(path, sep="\t")

    assignment_rows: list[pd.DataFrame] = []
    cluster_summary_rows: list[dict[str, object]] = []
    slide_rows: list[dict[str, object]] = []
    gene_slide_rows: list[dict[str, object]] = []

    for marker in panel.itertuples(index=False):
        marker_key = f"P{int(marker.panel_rank):02d}_{marker.scale_id}_{marker.marker_id}"
        bounds: dict[str, tuple[float, float]] = marker.interval_bounds
        all_clusters = cluster_tables[str(marker.scale_id)]
        mask = np.ones(len(all_clusters), dtype=bool)
        for cell_type, (low, high) in bounds.items():
            column = f"composition_{cell_type}"
            if column not in all_clusters.columns:
                raise ValueError(f"Cluster table missing {column} for {marker_key}")
            values = pd.to_numeric(all_clusters[column], errors="coerce")
            mask &= values.ge(low - 1e-12) & values.le(high + 1e-12)
        hit_clusters = all_clusters.loc[mask].copy()
        cluster_summary_rows.append(
            {
                "marker_key": marker_key,
                "panel_rank": int(marker.panel_rank),
                "scale_id": marker.scale_id,
                "marker_id": marker.marker_id,
                "feature_family": marker.feature_family,
                "marker_interval_text": marker.marker_interval_text,
                "n_hit_clusters": int(len(hit_clusters)),
                "n_slides_with_hit_clusters": int(hit_clusters["slide_id"].nunique()),
            }
        )
        expected_types = list(bounds)
        expected_genes = sorted({gene for cell_type in expected_types for gene in GENE_SETS[cell_type] if gene in available_genes})

        for slide_id, slide_clusters in hit_clusters.groupby("slide_id", sort=True):
            slide_spots = spots[spots["slide_id"].eq(str(slide_id))].copy()
            if slide_spots.empty:
                continue
            slide_all_clusters = all_clusters[all_clusters["slide_id"].astype(str).eq(str(slide_id))].copy()
            hit, control, spacing = marker_hit_masks(
                slide_spots,
                slide_all_clusters,
                set(slide_clusters["cluster_uid"].astype(str)),
                args.control_radius_factor,
                args.spot_radius_factor,
            )
            if control.sum() < args.min_control_spots_per_slide:
                control = ~hit
            assignment = slide_spots[["spot", "slide_id", "x_fullres", "y_fullres"]].copy()
            assignment["marker_key"] = marker_key
            assignment["is_hit"] = hit
            assignment["is_local_control"] = control
            assignment["nearest_neighbor_spacing"] = spacing
            assignment_rows.append(assignment[hit | control])
            if hit.sum() < args.min_hit_spots_per_slide or control.sum() < args.min_control_spots_per_slide:
                continue

            aggregate_hit = slide_spots.loc[hit, [f"score_{cell_type}" for cell_type in expected_types]].mean(axis=1)
            aggregate_control = slide_spots.loc[control, [f"score_{cell_type}" for cell_type in expected_types]].mean(axis=1)
            slide_rows.append(
                {
                    "marker_key": marker_key,
                    "panel_rank": int(marker.panel_rank),
                    "scale_id": marker.scale_id,
                    "marker_id": marker.marker_id,
                    "feature_family": marker.feature_family,
                    "marker_interval_text": marker.marker_interval_text,
                    "slide_id": str(slide_id),
                    "score_type": "combined_expected_lineages",
                    "n_hit_spots": int(hit.sum()),
                    "n_control_spots": int(control.sum()),
                    "hit_mean_score": float(aggregate_hit.mean()),
                    "control_mean_score": float(aggregate_control.mean()),
                    "hit_minus_control": float(aggregate_hit.mean() - aggregate_control.mean()),
                }
            )
            for cell_type in expected_types:
                column = f"score_{cell_type}"
                hit_mean = float(slide_spots.loc[hit, column].mean())
                control_mean = float(slide_spots.loc[control, column].mean())
                slide_rows.append(
                    {
                        "marker_key": marker_key,
                        "panel_rank": int(marker.panel_rank),
                        "scale_id": marker.scale_id,
                        "marker_id": marker.marker_id,
                        "feature_family": marker.feature_family,
                        "marker_interval_text": marker.marker_interval_text,
                        "slide_id": str(slide_id),
                        "score_type": cell_type,
                        "n_hit_spots": int(hit.sum()),
                        "n_control_spots": int(control.sum()),
                        "hit_mean_score": hit_mean,
                        "control_mean_score": control_mean,
                        "hit_minus_control": hit_mean - control_mean,
                    }
                )
            for gene in expected_genes:
                gene_lineage = next(
                    cell_type
                    for cell_type in expected_types
                    if gene in GENE_SETS[cell_type]
                )
                hit_mean = float(slide_spots.loc[hit, gene].mean())
                control_mean = float(slide_spots.loc[control, gene].mean())
                gene_slide_rows.append(
                    {
                        "marker_key": marker_key,
                        "panel_rank": int(marker.panel_rank),
                        "scale_id": marker.scale_id,
                        "marker_id": marker.marker_id,
                        "feature_family": marker.feature_family,
                        "slide_id": str(slide_id),
                        "gene_lineage": gene_lineage,
                        "gene": gene,
                        "n_hit_spots": int(hit.sum()),
                        "n_control_spots": int(control.sum()),
                        "hit_mean_expression": hit_mean,
                        "control_mean_expression": control_mean,
                        "hit_minus_control": hit_mean - control_mean,
                    }
                )

    slide_detail = pd.DataFrame(slide_rows)
    gene_slide_detail = pd.DataFrame(gene_slide_rows)
    if slide_detail.empty:
        raise RuntimeError("No marker had enough hit and control spots for slide-level validation")

    summary_rows: list[dict[str, object]] = []
    for keys, group in slide_detail.groupby(
        ["marker_key", "panel_rank", "scale_id", "marker_id", "feature_family", "marker_interval_text", "score_type"],
        sort=False,
    ):
        differences = group["hit_minus_control"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "marker_key": keys[0],
                "panel_rank": keys[1],
                "scale_id": keys[2],
                "marker_id": keys[3],
                "feature_family": keys[4],
                "marker_interval_text": keys[5],
                "score_type": keys[6],
                "n_slides": int(len(group)),
                "total_hit_spots": int(group["n_hit_spots"].sum()),
                "total_control_spots": int(group["n_control_spots"].sum()),
                "median_slide_difference": float(np.median(differences)),
                "mean_slide_difference": float(np.mean(differences)),
                "positive_slide_fraction": float(np.mean(differences > 0)),
                "wilcoxon_p_greater": safe_wilcoxon(differences, "greater"),
                "wilcoxon_p_two_sided": safe_wilcoxon(differences, "two-sided"),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["wilcoxon_fdr_greater"] = bh_adjust(summary["wilcoxon_p_greater"])
    summary = summary.sort_values(
        ["score_type", "wilcoxon_p_greater", "median_slide_difference"],
        ascending=[True, True, False],
        na_position="last",
    )

    gene_summary_rows: list[dict[str, object]] = []
    if not gene_slide_detail.empty:
        for keys, group in gene_slide_detail.groupby(
            ["marker_key", "panel_rank", "scale_id", "marker_id", "feature_family", "gene_lineage", "gene"],
            sort=False,
        ):
            differences = group["hit_minus_control"].to_numpy(dtype=float)
            gene_summary_rows.append(
                {
                    "marker_key": keys[0],
                    "panel_rank": keys[1],
                    "scale_id": keys[2],
                    "marker_id": keys[3],
                    "feature_family": keys[4],
                    "gene_lineage": keys[5],
                    "gene": keys[6],
                    "n_slides": int(len(group)),
                    "median_slide_difference": float(np.median(differences)),
                    "mean_slide_difference": float(np.mean(differences)),
                    "positive_slide_fraction": float(np.mean(differences > 0)),
                    "wilcoxon_p_greater": safe_wilcoxon(differences, "greater"),
                }
            )
    gene_summary = pd.DataFrame(gene_summary_rows)
    if not gene_summary.empty:
        gene_summary["wilcoxon_fdr_greater"] = bh_adjust(gene_summary["wilcoxon_p_greater"])
        gene_summary["wilcoxon_fdr_within_marker_lineage"] = (
            gene_summary.groupby(["marker_key", "gene_lineage"], group_keys=False)[
                "wilcoxon_p_greater"
            ].apply(bh_adjust)
        )
        gene_summary = gene_summary.sort_values(
            ["marker_key", "wilcoxon_p_greater", "median_slide_difference"],
            ascending=[True, True, False],
            na_position="last",
        )

    pd.DataFrame(cluster_summary_rows).to_csv(
        args.out_dir / "marker_hit_cluster_summary.tsv", sep="\t", index=False
    )
    slide_detail.to_csv(
        args.out_dir / "marker_lineage_score_by_slide.tsv", sep="\t", index=False
    )
    summary.to_csv(
        args.out_dir / "marker_lineage_score_validation_summary.tsv", sep="\t", index=False
    )
    gene_slide_detail.to_csv(
        args.out_dir / "marker_gene_expression_by_slide.tsv", sep="\t", index=False
    )
    gene_summary.to_csv(
        args.out_dir / "marker_gene_expression_validation_summary.tsv", sep="\t", index=False
    )
    if assignment_rows:
        pd.concat(assignment_rows, ignore_index=True).to_csv(
            args.out_dir / "marker_spot_assignments.tsv", sep="\t", index=False
        )

    manifest = {
        "stage": "validate_pnas_marker_hits_with_expression",
        "marker_panel": str(args.marker_panel),
        "multiscale_root": str(args.multiscale_root),
        "spot_table": str(args.spot_table),
        "expression_table": str(args.expression_table),
        "n_markers": int(len(panel)),
        "n_spots_aligned": int(len(spots)),
        "n_slides_aligned": int(spots["slide_id"].nunique()),
        "control_definition": "same-slide spots within the expanded hit-cluster neighborhood but outside hit clusters",
        "statistical_unit": "slide-level hit-minus-local-control mean difference",
        "gene_sets": GENE_SETS,
    }
    (args.out_dir / "marker_transcriptomic_validation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary.head(40).to_string(index=False))


if __name__ == "__main__":
    main()
