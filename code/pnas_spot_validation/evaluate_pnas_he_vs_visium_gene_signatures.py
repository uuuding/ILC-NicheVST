#!/usr/bin/env python3
"""Compare aligned H&E Cell9 soft abundance with direct Visium gene signatures.

This avoids treating CARD deconvolution as cell-level ground truth.  Each
signature is a predefined, multi-gene marker set scored directly from the
SpaceRanger filtered count matrix at the matched barcode.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


SIGNATURES = {
    "Blood_vessel": ["PECAM1", "VWF", "KDR", "RAMP2", "EMCN", "CLDN5"],
    "Fibroblast_Myofibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1"],
    "T_NK": ["CD3D", "CD3E", "TRAC", "CD247", "NKG7", "GNLY"],
    "B_Plasma": ["CD79A", "MS4A1", "CD74", "CD37", "JCHAIN", "MZB1", "SDC1"],
    "Myeloid": ["LST1", "TYROBP", "FCER1G", "C1QA", "C1QB", "C1QC", "AIF1", "LYZ"],
}

DISPLAY = {
    "Blood_vessel": "Blood vessel",
    "Fibroblast_Myofibroblast": "Fibroblast / myofibroblast",
    "Epithelial": "Epithelial",
    "T_NK": "T / NK",
    "B_Plasma": "B / plasma",
    "Myeloid": "Myeloid",
}

COLORS = {
    "Blood_vessel": "#3182bd",
    "Fibroblast_Myofibroblast": "#e7298a",
    "Epithelial": "#fdbf11",
    "T_NK": "#2ca25f",
    "B_Plasma": "#756bb1",
    "Myeloid": "#d95f0e",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spot-table", type=Path, required=True)
    parser.add_argument("--card-xy-table", type=Path, required=True)
    parser.add_argument("--spaceranger-zip", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def decode(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def correlation(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float, int]:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), int(len(x))
    if method == "pearson":
        value, pvalue = stats.pearsonr(x, y)
    else:
        value, pvalue = stats.spearmanr(x, y)
    return float(value), float(pvalue), int(len(x))


def read_h5_signature_scores(
    archive: ZipFile,
    slide_id: str,
    barcodes: list[str],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    member = f"spaceRanger_output/{slide_id}/outs/filtered_feature_bc_matrix.h5"
    with tempfile.NamedTemporaryFile(suffix=".h5") as temporary:
        with archive.open(member) as source:
            shutil.copyfileobj(source, temporary)
        temporary.flush()
        with h5py.File(temporary.name, "r") as handle:
            matrix_group = handle["matrix"]
            matrix = sparse.csc_matrix(
                (
                    matrix_group["data"][:],
                    matrix_group["indices"][:],
                    matrix_group["indptr"][:],
                ),
                shape=tuple(matrix_group["shape"][:]),
            )
            h5_barcodes = decode(matrix_group["barcodes"][:])
            genes = np.asarray(decode(matrix_group["features"]["name"][:]), dtype=str)

    barcode_to_index = {barcode: index for index, barcode in enumerate(h5_barcodes)}
    selected = np.asarray([barcode_to_index.get(barcode, -1) for barcode in barcodes], dtype=int)
    total_umi = np.asarray(matrix.sum(axis=0)).ravel().astype(float)
    result = pd.DataFrame({"barcode": barcodes, "visium_total_umi": np.nan})
    found = selected >= 0
    result.loc[found, "visium_total_umi"] = total_umi[selected[found]]
    gene_to_rows: dict[str, np.ndarray] = {
        gene: np.flatnonzero(genes == gene) for gene in set(sum(SIGNATURES.values(), []))
    }
    signature_rows: list[dict[str, object]] = []
    for cell_type, markers in SIGNATURES.items():
        found_markers = [gene for gene in markers if len(gene_to_rows[gene])]
        row_indexes = np.concatenate([gene_to_rows[gene] for gene in found_markers]) if found_markers else np.asarray([], dtype=int)
        scores = np.full(len(barcodes), np.nan, dtype=float)
        if found.any() and len(row_indexes):
            counts = np.asarray(matrix[row_indexes][:, selected[found]].sum(axis=0)).ravel().astype(float)
            denom = total_umi[selected[found]] * len(row_indexes)
            scores[found] = np.divide(counts * 10000.0, denom, out=np.zeros_like(counts), where=denom > 0)
        result[f"visium_signature_{cell_type}"] = scores
        signature_rows.append(
            {
                "slide_id": slide_id,
                "cell_type": cell_type,
                "markers_requested": ";".join(markers),
                "markers_found": ";".join(found_markers),
                "n_markers_found": len(found_markers),
                "n_spots_matched_to_h5": int(found.sum()),
            }
        )
    return result, signature_rows


def plot_sample_scatter(metrics: pd.DataFrame, sample: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 7.0), dpi=220)
    for axis, cell_type in zip(axes.ravel(), SIGNATURES):
        x = sample[f"visium_signature_{cell_type}"].to_numpy(dtype=float)
        y = sample[f"he_local_common_{cell_type}"].to_numpy(dtype=float)
        axis.scatter(x, y, s=28, color=COLORS[cell_type], alpha=0.78, edgecolor="white", linewidth=0.4)
        metric = metrics.loc[metrics["cell_type"].eq(cell_type)].iloc[0]
        axis.set_title(f"{DISPLAY[cell_type]}\nPCC={metric['pearson_r']:.2f}; Spearman={metric['spearman_r']:.2f}", fontsize=9)
        axis.set_xlabel("Mean normalized Visium marker signature")
        axis.set_ylabel("Mean aligned H&E soft abundance")
        axis.grid(color="#e5e7eb", linewidth=0.6)
    figure.suptitle("PNAS aligned external check: H&E Cell9 soft abundance versus direct Visium signatures", fontsize=12, y=0.995)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def plot_spatial_summary(summary: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.0, 4.8), dpi=220)
    for index, cell_type in enumerate(SIGNATURES):
        values = summary.loc[summary["cell_type"].eq(cell_type), "spearman_r"].dropna().to_numpy()
        random = np.random.default_rng(100 + index)
        axis.scatter(random.normal(index, 0.04, len(values)), values, s=14, color=COLORS[cell_type], alpha=0.42, linewidths=0)
        median = np.nanmedian(values)
        axis.scatter([index], [median], s=35, color="#111827", zorder=3)
    axis.axhline(0, color="#6b7280", linewidth=0.8)
    axis.set_xticks(np.arange(len(SIGNATURES)))
    axis.set_xticklabels([DISPLAY[cell_type] for cell_type in SIGNATURES], rotation=25, ha="right")
    axis.set_ylabel("Within-slide spot-level Spearman rho")
    axis.set_title("H&E soft abundance versus direct Visium marker signature")
    axis.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spots = pd.read_csv(args.spot_table, sep="\t")
    card = pd.read_csv(args.card_xy_table, sep="\t", dtype={"sample_id": str, "barcode": str})
    card["slide_id"] = "ST" + card["sample_id"].str.replace(r"^ST", "", regex=True)
    barcode_lookup = card[["spot", "slide_id", "barcode"]].drop_duplicates(["spot", "slide_id"])
    spots = spots.merge(barcode_lookup, on=["spot", "slide_id"], how="left", validate="one_to_one")
    if spots["barcode"].isna().any():
        raise ValueError(f"Missing CARD barcode for {int(spots['barcode'].isna().sum())} spots")

    signature_tables: list[pd.DataFrame] = []
    signature_qc: list[dict[str, object]] = []
    with ZipFile(args.spaceranger_zip) as archive:
        for slide_id, slide_spots in spots.groupby("slide_id", sort=True):
            score_table, qc = read_h5_signature_scores(archive, slide_id, slide_spots["barcode"].tolist())
            keys = slide_spots[["spot", "slide_id", "barcode"]].reset_index(drop=True)
            if not keys["barcode"].equals(score_table["barcode"]):
                raise RuntimeError(f"Unexpected barcode order while reading {slide_id}")
            keyed_scores = pd.concat([keys, score_table.drop(columns="barcode")], axis=1)
            signature_tables.append(keyed_scores)
            signature_qc.extend(qc)
    signature = pd.concat(signature_tables, ignore_index=True)
    spots = spots.merge(
        signature.drop(columns="barcode"),
        on=["spot", "slide_id"],
        how="left",
        validate="one_to_one",
    )

    spatial_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []
    for slide_id, slide_spots in spots.groupby("slide_id", sort=True):
        sample_row: dict[str, object] = {"slide_id": slide_id, "n_spots": len(slide_spots)}
        for cell_type in SIGNATURES:
            h_col = f"he_local_common_{cell_type}"
            v_col = f"visium_signature_{cell_type}"
            x = slide_spots[v_col].to_numpy(dtype=float)
            y = slide_spots[h_col].to_numpy(dtype=float)
            pearson_r, pearson_p, n_valid = correlation(x, y, "pearson")
            spearman_r, spearman_p, _ = correlation(x, y, "spearman")
            spatial_rows.append(
                {
                    "slide_id": slide_id,
                    "cell_type": cell_type,
                    "n_spots_valid": n_valid,
                    "pearson_r": pearson_r,
                    "pearson_p": pearson_p,
                    "spearman_r": spearman_r,
                    "spearman_p": spearman_p,
                }
            )
            sample_row[v_col] = float(np.nanmean(x))
            sample_row[h_col] = float(np.nanmean(y))
        sample_rows.append(sample_row)

    spatial = pd.DataFrame(spatial_rows)
    sample = pd.DataFrame(sample_rows)
    sample_metrics: list[dict[str, object]] = []
    for cell_type in SIGNATURES:
        x = sample[f"visium_signature_{cell_type}"].to_numpy(dtype=float)
        y = sample[f"he_local_common_{cell_type}"].to_numpy(dtype=float)
        pearson_r, pearson_p, n_valid = correlation(x, y, "pearson")
        spearman_r, spearman_p, _ = correlation(x, y, "spearman")
        sample_metrics.append(
            {
                "cell_type": cell_type,
                "display_name": DISPLAY[cell_type],
                "n_samples": n_valid,
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_r": spearman_r,
                "spearman_p": spearman_p,
            }
        )
    metrics = pd.DataFrame(sample_metrics)
    spots.to_csv(args.out_dir / "pnas_he_visium_signature_spot_table.tsv", sep="\t", index=False)
    pd.DataFrame(signature_qc).to_csv(args.out_dir / "pnas_visium_signature_gene_qc.tsv", sep="\t", index=False)
    spatial.to_csv(args.out_dir / "pnas_he_visium_signature_spatial_by_slide.tsv", sep="\t", index=False)
    sample.to_csv(args.out_dir / "pnas_he_visium_signature_sample_means.tsv", sep="\t", index=False)
    metrics.to_csv(args.out_dir / "pnas_he_visium_signature_sample_metrics.tsv", sep="\t", index=False)
    plot_sample_scatter(metrics, sample, args.out_dir / "pnas_he_visium_signature_sample_scatter.png")
    plot_spatial_summary(spatial, args.out_dir / "pnas_he_visium_signature_spatial_summary.png")
    summary = {
        "n_slides": int(sample["slide_id"].nunique()),
        "n_spots": int(len(spots)),
        "sample_metrics": metrics.to_dict(orient="records"),
        "spatial_median_spearman": spatial.groupby("cell_type")["spearman_r"].median().to_dict(),
    }
    (args.out_dir / "pnas_he_visium_signature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(spatial.groupby("cell_type")["spearman_r"].median().to_string())


if __name__ == "__main__":
    main()
