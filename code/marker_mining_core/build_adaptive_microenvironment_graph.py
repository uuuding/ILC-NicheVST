#!/usr/bin/env python3
"""Build adaptive single-cell microenvironment graphs from H&E cell tables.

The expected input is a cell-level table with slide coordinates and cell-type
probabilities, for example PTRC `ptrc_scheme_a_candidate_units.tsv` with
`hires_x`, `hires_y`, and `cell9_*` columns, or the newer segmentation/classifier
output with `center_x`, `center_y`, and `prob_*` columns.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm

try:
    from scipy.stats import mannwhitneyu
except Exception:  # pragma: no cover
    mannwhitneyu = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sthelar_he_cell_encoder.sthelar_fine_labels import (  # noqa: E402
    STHELAR_COARSE5_CELL_TYPES,
    STHELAR_FINE_CELL_TYPES,
    STHELAR_FINE_TO_COARSE5,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-table", required=True, nargs="+", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--probability-scheme", choices=["coarse5", "cell9"], default="coarse5")
    parser.add_argument(
        "--exclude-cell-types",
        default="",
        help="Comma/space separated probability names to remove before graph construction, e.g. Dead.",
    )
    parser.add_argument("--slide-col", default=None, help="Default: slide_id, file_name, image, or sample.")
    parser.add_argument("--x-col", default=None, help="Default: hires_x, center_x, or x.")
    parser.add_argument("--y-col", default=None, help="Default: hires_y, center_y, or y.")
    parser.add_argument("--level-filter", default="cell_candidate", help="Filter `level` column; empty disables.")
    parser.add_argument("--cell-id-col", default=None, help="Default: cell_id, unit_id, or candidate_id.")
    parser.add_argument("--metadata-tsv", type=Path, default=None)
    parser.add_argument("--metadata-join-col", default="slide_id")
    parser.add_argument("--response-col", default="response_binary")
    parser.add_argument("--positive-label", default="refractory")
    parser.add_argument("--negative-label", default="sensitive")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--local-radius", type=float, default=50.0)
    parser.add_argument(
        "--local-query-chunk-size",
        type=int,
        default=2048,
        help="Chunk size for KDTree local-neighborhood queries; prevents materializing all neighbor lists.",
    )
    parser.add_argument("--nms-radius", type=float, default=300.0)
    parser.add_argument("--contact-radius", type=float, default=0.0, help="0 means auto from nearest-neighbor distance.")
    parser.add_argument("--contact-radius-factor", type=float, default=1.2)
    parser.add_argument("--threshold-sim-base", type=float, default=0.90)
    parser.add_argument("--threshold-sigma", type=float, default=0.01)
    parser.add_argument("--hard-limit-radius", type=float, default=800.0)
    parser.add_argument(
        "--collision-policy",
        choices=["blocking", "takeover"],
        default="blocking",
        help="How to handle growth collisions. `blocking` stops at assigned cells; `takeover` arbitrates by Score(v,C).",
    )
    parser.add_argument(
        "--takeover-score-omega",
        type=float,
        default=0.5,
        help="Weight for Mahalanobis composition distance in takeover Score(v,C).",
    )
    parser.add_argument(
        "--takeover-cov-lambda",
        type=float,
        default=1e-3,
        help="Diagonal regularizer for cluster covariance in takeover Mahalanobis distance.",
    )
    parser.add_argument(
        "--takeover-score-margin",
        type=float,
        default=1e-6,
        help="Require candidate_score + margin < incumbent_score before takeover.",
    )
    parser.add_argument("--min-neighbors", type=int, default=3)
    parser.add_argument("--min-cluster-cells", type=int, default=3)
    parser.add_argument(
        "--cluster-compactness-grid-size",
        type=float,
        default=256.0,
        help="Pixel grid used to estimate cluster occupancy/visual inflation for compactness filtering.",
    )
    parser.add_argument(
        "--min-cluster-occupancy",
        type=float,
        default=0.0,
        help="Require occupied grid bins / cluster bbox grid bins >= this value; 0 disables.",
    )
    parser.add_argument(
        "--max-cluster-visual-inflation",
        type=float,
        default=0.0,
        help="Require bbox grid bins / occupied grid bins <= this value; 0 disables.",
    )
    parser.add_argument(
        "--max-cluster-bbox-side",
        type=float,
        default=0.0,
        help="Require max cluster bbox side length in pixels <= this value; 0 disables.",
    )
    parser.add_argument("--max-roots-per-slide", type=int, default=0)
    parser.add_argument("--max-growth-rounds", type=int, default=256)
    parser.add_argument("--entry-threshold", type=float, default=1e-6)
    parser.add_argument("--min-subspace-nonzero", type=int, default=2)
    parser.add_argument(
        "--subspace-entry-mode",
        choices=["at_least", "all"],
        default="at_least",
        help=(
            "`at_least` keeps rows with at least --min-subspace-nonzero selected coordinates "
            "above --entry-threshold. `all` requires every selected coordinate to exceed "
            "--subspace-entry-threshold."
        ),
    )
    parser.add_argument(
        "--subspace-entry-threshold",
        type=float,
        default=None,
        help="Threshold used by --subspace-entry-mode all. Defaults to --entry-threshold.",
    )
    parser.add_argument("--subspace-size", type=int, default=4, help="Legacy single subspace size.")
    parser.add_argument(
        "--subspace-sizes",
        default=None,
        help="Comma/space separated subspace sizes, e.g. '2,3,4'. Overrides --subspace-size.",
    )
    parser.add_argument(
        "--balance-subspace-groups",
        action="store_true",
        help="Within each subspace, downsample positive/negative groups to the smaller count.",
    )
    parser.add_argument(
        "--balance-subspace-input-groups",
        action="store_true",
        help="Downsample positive/negative clusters once before subspace projection.",
    )
    parser.add_argument(
        "--max-subspace-input-per-group",
        type=int,
        default=0,
        help="Optional cap per response group before subspace projection; 0 keeps the smaller group count.",
    )
    parser.add_argument(
        "--balance-differential-groups",
        action="store_true",
        help="Downsample positive/negative clusters to the smaller count before cluster-level differential tests.",
    )
    parser.add_argument("--max-cells-per-slide", type=int, default=0, help="Optional deterministic smoke-test cap.")
    parser.add_argument("--random-seed", type=int, default=13)
    parser.add_argument("--no-write-members", action="store_true")
    parser.add_argument("--write-unassigned", action="store_true")
    return parser.parse_args()


def clean_str(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def first_existing(columns: Iterable[str], candidates: Iterable[str], label: str) -> str:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    raise ValueError(f"Could not infer {label}; tried {list(candidates)}")


def read_cell_tables(paths: list[Path], sep: str) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"cell table not found: {path}")
        frame = pd.read_csv(path, sep=sep, dtype=str)
        frame["_source_table"] = str(path)
        frames.append(frame)
    if not frames:
        raise ValueError("no cell tables provided")
    return pd.concat(frames, ignore_index=True)


def add_metadata(df: pd.DataFrame, args: argparse.Namespace, slide_col: str) -> pd.DataFrame:
    if args.metadata_tsv is None:
        return df
    meta = pd.read_csv(args.metadata_tsv, sep="\t", dtype=str)
    join_col = args.metadata_join_col
    if join_col not in meta.columns:
        raise ValueError(f"metadata missing join column: {join_col}")
    if slide_col not in df.columns:
        raise ValueError(f"cell table missing slide column: {slide_col}")
    meta = meta.drop_duplicates(subset=[join_col])
    suffix_cols = [col for col in meta.columns if col != join_col and col in df.columns]
    meta = meta.rename(columns={col: f"metadata_{col}" for col in suffix_cols})
    return df.merge(meta, left_on=slide_col, right_on=join_col, how="left")


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float64, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    values[values < 0] = 0.0
    totals = values.sum(axis=1, keepdims=True)
    np.divide(values, totals, out=values, where=totals > 0)
    return values


def fine_probability_prefix(df: pd.DataFrame) -> str:
    for prefix in ["cell9_", "prob_"]:
        if all(f"{prefix}{cell_type}" in df.columns for cell_type in STHELAR_FINE_CELL_TYPES):
            return prefix
    raise ValueError("cell table needs either cell9_* or prob_* fine probability columns")


def ensure_probability_columns(df: pd.DataFrame, scheme: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    if scheme == "cell9":
        prefix = fine_probability_prefix(df)
        cols = [f"{prefix}{cell_type}" for cell_type in STHELAR_FINE_CELL_TYPES]
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return df, cols, STHELAR_FINE_CELL_TYPES

    coarse_cols = [f"coarse5_{cell_type}" for cell_type in STHELAR_COARSE5_CELL_TYPES]
    if not all(col in df.columns for col in coarse_cols):
        prefix = fine_probability_prefix(df)
        for coarse_type in STHELAR_COARSE5_CELL_TYPES:
            fine_types = [fine for fine, coarse in STHELAR_FINE_TO_COARSE5.items() if coarse == coarse_type]
            df[f"coarse5_{coarse_type}"] = 0.0
            for fine_type in fine_types:
                df[f"coarse5_{coarse_type}"] += pd.to_numeric(
                    df[f"{prefix}{fine_type}"], errors="coerce"
                ).fillna(0.0)
    for col in coarse_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    values = normalize_rows(df[coarse_cols].to_numpy(dtype=float))
    df.loc[:, coarse_cols] = values
    return df, coarse_cols, STHELAR_COARSE5_CELL_TYPES


def parse_name_list(text: str) -> list[str]:
    return [item.strip() for item in text.replace(",", " ").split() if item.strip()]


def exclude_probability_columns(
    df: pd.DataFrame,
    prob_cols: list[str],
    prob_names: list[str],
    exclude_names: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    if not exclude_names:
        return df, prob_cols, prob_names
    exclude_set = set(exclude_names)
    missing = sorted(exclude_set - set(prob_names))
    if missing:
        raise ValueError(f"Cannot exclude unknown cell types {missing}; available: {prob_names}")
    kept = [(col, name) for col, name in zip(prob_cols, prob_names, strict=False) if name not in exclude_set]
    if not kept:
        raise ValueError("No probability columns remain after --exclude-cell-types")
    kept_cols = [col for col, _ in kept]
    kept_names = [name for _, name in kept]
    values = normalize_rows(df[kept_cols].to_numpy(dtype=float))
    df.loc[:, kept_cols] = values
    return df, kept_cols, kept_names


def shannon_entropy(values: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    return -np.sum(values * np.log(values + epsilon), axis=1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def infer_contact_radius(coords: np.ndarray, tree: cKDTree, factor: float) -> float:
    if len(coords) < 2:
        return 1.0
    distances, _ = tree.query(coords, k=2)
    nearest = distances[:, 1]
    nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
    if nearest.size == 0:
        return 1.0
    return float(np.median(nearest) * factor)


def local_ecology_vectors(
    probs: np.ndarray,
    coords: np.ndarray,
    tree: cKDTree,
    *,
    radius: float,
    min_neighbors: int,
    query_chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local = np.zeros_like(probs, dtype=np.float64)
    counts = np.zeros(len(coords), dtype=np.int32)
    chunk_size = max(1, int(query_chunk_size))
    for start in tqdm(range(0, len(coords), chunk_size), desc="local ecology", leave=False):
        end = min(start + chunk_size, len(coords))
        neighborhoods = tree.query_ball_point(coords[start:end], r=float(radius))
        for offset, neighbors in enumerate(neighborhoods):
            idx = start + offset
            counts[idx] = len(neighbors)
            if len(neighbors) >= min_neighbors:
                local[idx] = probs[neighbors].mean(axis=0)
            else:
                local[idx] = probs[idx]
    local = normalize_rows(local)
    entropy = shannon_entropy(local)
    seed_score = np.where(counts >= min_neighbors, 1.0 / (entropy + 1e-8), 0.0)
    return local, counts, seed_score


def select_roots(
    coords: np.ndarray,
    tree: cKDTree,
    seed_score: np.ndarray,
    *,
    nms_radius: float,
    max_roots: int,
) -> list[int]:
    suppressed = np.zeros(len(coords), dtype=bool)
    roots: list[int] = []
    for idx in np.argsort(-seed_score):
        if seed_score[idx] <= 0:
            break
        if suppressed[idx]:
            continue
        roots.append(int(idx))
        suppressed[tree.query_ball_point(coords[idx], r=float(nms_radius))] = True
        if max_roots > 0 and len(roots) >= max_roots:
            break
    return roots


def refresh_cluster_centroid(cluster: dict[str, object], n_features: int) -> None:
    n = int(cluster["n"])
    if n <= 0:
        cluster["centroid"] = np.zeros(n_features, dtype=np.float64)
        return
    cluster["centroid"] = np.asarray(cluster["sum_vector"], dtype=np.float64) / float(n)


def add_member_to_cluster(
    cluster: dict[str, object],
    *,
    member_idx: int,
    coords: np.ndarray,
    local_vectors: np.ndarray,
) -> None:
    vector = local_vectors[member_idx].astype(np.float64, copy=False)
    cluster["sum_vector"] = np.asarray(cluster["sum_vector"], dtype=np.float64) + vector
    cluster["sum_outer"] = np.asarray(cluster["sum_outer"], dtype=np.float64) + np.outer(vector, vector)
    cluster["n"] = int(cluster["n"]) + 1
    refresh_cluster_centroid(cluster, local_vectors.shape[1])
    root_idx = int(cluster["root_idx"])
    distance = float(np.linalg.norm(coords[member_idx] - coords[root_idx]))
    cluster["radius"] = max(float(cluster.get("radius", 0.0)), distance)


def remove_member_from_cluster(
    cluster: dict[str, object],
    *,
    member_idx: int,
    local_vectors: np.ndarray,
) -> None:
    vector = local_vectors[member_idx].astype(np.float64, copy=False)
    cluster["sum_vector"] = np.asarray(cluster["sum_vector"], dtype=np.float64) - vector
    cluster["sum_outer"] = np.asarray(cluster["sum_outer"], dtype=np.float64) - np.outer(vector, vector)
    cluster["n"] = max(0, int(cluster["n"]) - 1)
    refresh_cluster_centroid(cluster, local_vectors.shape[1])


def regularized_cluster_covariance(cluster: dict[str, object], *, cov_lambda: float) -> np.ndarray:
    n = int(cluster["n"])
    n_features = len(np.asarray(cluster["centroid"], dtype=np.float64))
    if n <= 1:
        return np.eye(n_features, dtype=np.float64) * float(cov_lambda)
    mean = np.asarray(cluster["centroid"], dtype=np.float64)
    second_moment = np.asarray(cluster["sum_outer"], dtype=np.float64) / float(n)
    cov = second_moment - np.outer(mean, mean)
    cov = (cov + cov.T) * 0.5
    cov += np.eye(n_features, dtype=np.float64) * float(cov_lambda)
    return cov


def cluster_assignment_score(
    member_idx: int,
    cluster: dict[str, object],
    *,
    coords: np.ndarray,
    local_vectors: np.ndarray,
    omega: float,
    cov_lambda: float,
    min_radius: float,
) -> float:
    """Lower score means the cell better fits this cluster."""

    vector = local_vectors[member_idx].astype(np.float64, copy=False)
    centroid = np.asarray(cluster["centroid"], dtype=np.float64)
    diff = vector - centroid
    cov = regularized_cluster_covariance(cluster, cov_lambda=cov_lambda)
    try:
        mahal_sq = float(diff @ np.linalg.solve(cov, diff))
    except np.linalg.LinAlgError:
        mahal_sq = float(diff @ np.linalg.pinv(cov) @ diff)
    mahalanobis = math.sqrt(max(mahal_sq, 0.0))

    root_idx = int(cluster["root_idx"])
    radius = max(float(cluster.get("radius", 0.0)), float(min_radius), 1e-6)
    spatial = float(np.linalg.norm(coords[member_idx] - coords[root_idx]) / radius)
    weight = min(max(float(omega), 0.0), 1.0)
    return weight * mahalanobis + (1.0 - weight) * spatial


def grow_clusters(
    coords: np.ndarray,
    local_vectors: np.ndarray,
    roots: list[int],
    tree: cKDTree,
    *,
    contact_radius: float,
    threshold_sim_base: float,
    threshold_sigma: float,
    hard_limit_radius: float,
    max_growth_rounds: int,
    collision_policy: str,
    takeover_score_omega: float,
    takeover_cov_lambda: float,
    takeover_score_margin: float,
) -> tuple[np.ndarray, list[dict[str, object]], dict[str, int]]:
    assigned = np.full(len(coords), -1, dtype=np.int32)
    clusters: list[dict[str, object]] = []
    for cluster_id, root_idx in enumerate(roots):
        if assigned[root_idx] >= 0:
            continue
        assigned[root_idx] = cluster_id
        root_vector = local_vectors[root_idx].astype(np.float64, copy=True)
        clusters.append(
            {
                "cluster_local_id": cluster_id,
                "root_idx": root_idx,
                "centroid": root_vector.copy(),
                "sum_vector": root_vector.copy(),
                "sum_outer": np.outer(root_vector, root_vector),
                "n": 1,
                "radius": 0.0,
                "frontier": [root_idx],
                "growth_rounds": 0,
                "collision_count": 0,
                "takeover_count": 0,
                "lost_takeover_count": 0,
            }
        )

    cluster_by_id = {int(cluster["cluster_local_id"]): cluster for cluster in clusters}
    stats = {
        "attempted_edges": 0,
        "accepted_edges": 0,
        "collisions": 0,
        "blocked_collisions": 0,
        "takeover_attempts": 0,
        "takeovers": 0,
        "growth_rounds": 0,
    }
    for round_idx in range(max_growth_rounds):
        any_growth = False
        for cluster in clusters:
            cluster_id = int(cluster["cluster_local_id"])
            root_idx = int(cluster["root_idx"])
            frontier = list(cluster["frontier"])
            if not frontier:
                continue
            next_frontier: list[int] = []
            for idx in frontier:
                if assigned[idx] != cluster_id:
                    continue
                neighbors = tree.query_ball_point(coords[idx], r=float(contact_radius))
                for neighbor_idx in neighbors:
                    neighbor_idx = int(neighbor_idx)
                    if neighbor_idx == idx or assigned[neighbor_idx] == cluster_id:
                        continue
                    if np.linalg.norm(coords[neighbor_idx] - coords[root_idx]) > hard_limit_radius:
                        continue
                    stats["attempted_edges"] += 1
                    threshold = threshold_sim_base + threshold_sigma * math.log(float(cluster["n"]) + 1.0)
                    similarity = cosine_similarity(local_vectors[neighbor_idx], cluster["centroid"])
                    if similarity <= threshold:
                        continue
                    if assigned[neighbor_idx] >= 0:
                        stats["collisions"] += 1
                        cluster["collision_count"] = int(cluster["collision_count"]) + 1
                        incumbent_id = int(assigned[neighbor_idx])
                        incumbent = cluster_by_id.get(incumbent_id)
                        if collision_policy != "takeover" or incumbent is None:
                            stats["blocked_collisions"] += 1
                            continue
                        if neighbor_idx == int(incumbent["root_idx"]) or int(incumbent["n"]) <= 1:
                            stats["blocked_collisions"] += 1
                            continue
                        stats["takeover_attempts"] += 1
                        candidate_score = cluster_assignment_score(
                            neighbor_idx,
                            cluster,
                            coords=coords,
                            local_vectors=local_vectors,
                            omega=takeover_score_omega,
                            cov_lambda=takeover_cov_lambda,
                            min_radius=contact_radius,
                        )
                        incumbent_score = cluster_assignment_score(
                            neighbor_idx,
                            incumbent,
                            coords=coords,
                            local_vectors=local_vectors,
                            omega=takeover_score_omega,
                            cov_lambda=takeover_cov_lambda,
                            min_radius=contact_radius,
                        )
                        if candidate_score + takeover_score_margin >= incumbent_score:
                            stats["blocked_collisions"] += 1
                            continue
                        remove_member_from_cluster(incumbent, member_idx=neighbor_idx, local_vectors=local_vectors)
                        assigned[neighbor_idx] = cluster_id
                        add_member_to_cluster(cluster, member_idx=neighbor_idx, coords=coords, local_vectors=local_vectors)
                        next_frontier.append(neighbor_idx)
                        stats["accepted_edges"] += 1
                        stats["takeovers"] += 1
                        cluster["takeover_count"] = int(cluster["takeover_count"]) + 1
                        incumbent["lost_takeover_count"] = int(incumbent["lost_takeover_count"]) + 1
                        any_growth = True
                        continue
                    assigned[neighbor_idx] = cluster_id
                    add_member_to_cluster(cluster, member_idx=neighbor_idx, coords=coords, local_vectors=local_vectors)
                    next_frontier.append(neighbor_idx)
                    stats["accepted_edges"] += 1
                    any_growth = True
            cluster["frontier"] = next_frontier
            if next_frontier:
                cluster["growth_rounds"] = round_idx + 1
        stats["growth_rounds"] = round_idx + 1
        if not any_growth:
            break
    return assigned, clusters, stats


def majority_value(series: pd.Series) -> str:
    values = [clean_str(value) for value in series.tolist()]
    values = [value for value in values if value]
    if not values:
        return ""
    return Counter(values).most_common(1)[0][0]


def cluster_spatial_metrics(coords: np.ndarray, member_idx: np.ndarray, grid_size: float) -> dict[str, float | int]:
    """Estimate how tightly a cell cluster occupies its visualization bbox."""
    member_coords = coords[member_idx]
    x0 = float(np.min(member_coords[:, 0]))
    y0 = float(np.min(member_coords[:, 1]))
    x1 = float(np.max(member_coords[:, 0]))
    y1 = float(np.max(member_coords[:, 1]))
    bbox_w = max(0.0, x1 - x0)
    bbox_h = max(0.0, y1 - y0)
    grid = max(float(grid_size), 1.0)
    grid_xy = np.floor(member_coords / grid).astype(np.int64)
    occupied_bins = int(len({(int(x), int(y)) for x, y in grid_xy}))
    gx0 = int(np.min(grid_xy[:, 0]))
    gy0 = int(np.min(grid_xy[:, 1]))
    gx1 = int(np.max(grid_xy[:, 0]))
    gy1 = int(np.max(grid_xy[:, 1]))
    bbox_grid_bins = max(1, int((gx1 - gx0 + 1) * (gy1 - gy0 + 1)))
    occupancy = float(occupied_bins / bbox_grid_bins)
    visual_inflation = float(bbox_grid_bins / max(1, occupied_bins))
    return {
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "bbox_area": float(bbox_w * bbox_h),
        "bbox_grid_bins": bbox_grid_bins,
        "occupied_grid_bins": occupied_bins,
        "occupancy": occupancy,
        "visual_inflation": visual_inflation,
    }


def summarize_clusters(
    sub: pd.DataFrame,
    coords: np.ndarray,
    probs: np.ndarray,
    local_vectors: np.ndarray,
    neighbor_counts: np.ndarray,
    seed_score: np.ndarray,
    assigned: np.ndarray,
    clusters: list[dict[str, object]],
    *,
    slide_id: str,
    prob_names: list[str],
    slide_col: str,
    cell_id_col: str,
    x_col: str,
    y_col: str,
    min_cluster_cells: int,
    cluster_compactness_grid_size: float,
    min_cluster_occupancy: float,
    max_cluster_visual_inflation: float,
    max_cluster_bbox_side: float,
    response_col: str,
    patient_col: str,
    write_members: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    cluster_rows = []
    member_rows = []
    valid_old_ids: list[int] = []
    cluster_uid_by_old: dict[int, str] = {}
    for cluster in clusters:
        old_id = int(cluster["cluster_local_id"])
        member_idx = np.where(assigned == old_id)[0]
        if member_idx.size < min_cluster_cells:
            continue
        spatial = cluster_spatial_metrics(coords, member_idx, cluster_compactness_grid_size)
        if min_cluster_occupancy > 0 and float(spatial["occupancy"]) < min_cluster_occupancy:
            continue
        if max_cluster_visual_inflation > 0 and float(spatial["visual_inflation"]) > max_cluster_visual_inflation:
            continue
        if max_cluster_bbox_side > 0 and max(float(spatial["bbox_w"]), float(spatial["bbox_h"])) > max_cluster_bbox_side:
            continue
        valid_old_ids.append(old_id)
        root_idx = int(cluster["root_idx"])
        root_coord = coords[root_idx]
        distances = np.linalg.norm(coords[member_idx] - root_coord, axis=1)
        composition = normalize_rows(probs[member_idx].mean(axis=0, keepdims=True))[0]
        local_composition = normalize_rows(local_vectors[member_idx].mean(axis=0, keepdims=True))[0]
        dominant_idx = int(composition.argmax())
        cluster_uid = f"{slide_id}__C{len(valid_old_ids):05d}"
        cluster_uid_by_old[old_id] = cluster_uid
        row: dict[str, object] = {
            "slide_id": slide_id,
            "cluster_uid": cluster_uid,
            "cluster_local_id": len(valid_old_ids) - 1,
            "root_cell_id": clean_str(sub.iloc[root_idx][cell_id_col]),
            "root_x": float(root_coord[0]),
            "root_y": float(root_coord[1]),
            "n_cells": int(member_idx.size),
            "radius": float(distances.max()) if distances.size else 0.0,
            "mean_distance_to_root": float(distances.mean()) if distances.size else 0.0,
            "dominant_type": prob_names[dominant_idx],
            "purity": float(composition[dominant_idx]),
            "entropy": float(shannon_entropy(composition.reshape(1, -1))[0]),
            "mean_neighbor_count": float(neighbor_counts[member_idx].mean()),
            "root_seed_score": float(seed_score[root_idx]),
            "growth_rounds": int(cluster.get("growth_rounds", 0)),
            "collision_count": int(cluster.get("collision_count", 0)),
            "takeover_count": int(cluster.get("takeover_count", 0)),
            "lost_takeover_count": int(cluster.get("lost_takeover_count", 0)),
            **spatial,
        }
        for optional_col in [response_col, patient_col, "file_name", "svs_filename", "tumor_location_group", "tumor_type"]:
            if optional_col in sub.columns:
                row[optional_col] = majority_value(sub.iloc[member_idx][optional_col])
        for idx, name in enumerate(prob_names):
            row[f"composition_{name}"] = float(composition[idx])
            row[f"local_ecology_{name}"] = float(local_composition[idx])
        cluster_rows.append(row)

        if write_members:
            for idx in member_idx:
                member_row: dict[str, object] = {
                    "slide_id": slide_id,
                    "cluster_uid": cluster_uid,
                    "cluster_local_id": len(valid_old_ids) - 1,
                    "cell_id": clean_str(sub.iloc[idx][cell_id_col]),
                    "x": float(sub.iloc[idx][x_col]),
                    "y": float(sub.iloc[idx][y_col]),
                    "distance_to_root": float(np.linalg.norm(coords[idx] - root_coord)),
                    "neighbor_count": int(neighbor_counts[idx]),
                    "seed_score": float(seed_score[idx]),
                }
                for idx_prob, name in enumerate(prob_names):
                    member_row[f"cell_{name}"] = float(probs[idx, idx_prob])
                    member_row[f"local_{name}"] = float(local_vectors[idx, idx_prob])
                member_rows.append(member_row)

    remapped = np.full_like(assigned, -1)
    for new_id, old_id in enumerate(valid_old_ids):
        remapped[assigned == old_id] = new_id
    return pd.DataFrame(cluster_rows), pd.DataFrame(member_rows), remapped


def resolve_subspace_sizes(args: argparse.Namespace, n_cell_types: int) -> list[int]:
    if args.subspace_sizes:
        raw_values = args.subspace_sizes.replace(",", " ").split()
        sizes = [int(value) for value in raw_values]
    else:
        sizes = [int(args.subspace_size)]
    out: list[int] = []
    for size in sizes:
        if size < 1 or size > n_cell_types:
            raise ValueError(f"subspace size must be between 1 and {n_cell_types}, got {size}")
        if size not in out:
            out.append(size)
    return out


def balanced_two_group_sample(
    frame: pd.DataFrame,
    group_col: str,
    positive_label: str,
    negative_label: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, int, int, int]:
    pos = frame[frame[group_col].astype(str) == positive_label]
    neg = frame[frame[group_col].astype(str) == negative_label]
    n_pos = int(len(pos))
    n_neg = int(len(neg))
    n_keep = min(n_pos, n_neg)
    if n_keep == 0:
        return frame.iloc[0:0].copy(), n_pos, n_neg, 0
    pos_keep = pos.iloc[np.sort(rng.choice(n_pos, size=n_keep, replace=False))]
    neg_keep = neg.iloc[np.sort(rng.choice(n_neg, size=n_keep, replace=False))]
    return pd.concat([pos_keep, neg_keep], ignore_index=True), n_pos, n_neg, n_keep


def balance_subspace_rows(rows: pd.DataFrame, args: argparse.Namespace, rng: np.random.Generator) -> pd.DataFrame:
    if rows.empty or not args.balance_subspace_groups or args.response_col not in rows.columns:
        return rows
    balanced = []
    for _, sub in rows.groupby("subspace_id", dropna=False, sort=False):
        sampled, n_pos, n_neg, n_keep = balanced_two_group_sample(
            sub,
            group_col=args.response_col,
            positive_label=args.positive_label,
            negative_label=args.negative_label,
            rng=rng,
        )
        if sampled.empty:
            continue
        sampled["balanced_group_n_positive_original"] = n_pos
        sampled["balanced_group_n_negative_original"] = n_neg
        sampled["balanced_group_n_per_group"] = n_keep
        balanced.append(sampled)
    return pd.concat(balanced, ignore_index=True) if balanced else rows.iloc[0:0].copy()


def subspace_table(
    clusters: pd.DataFrame,
    prob_names: list[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if clusters.empty:
        return pd.DataFrame()
    rows = []
    comp_cols = [f"composition_{name}" for name in prob_names]
    combos_by_size = {
        size: list(itertools.combinations(range(len(prob_names)), size))
        for size in resolve_subspace_sizes(args, len(prob_names))
    }
    all_entry_threshold = args.entry_threshold if args.subspace_entry_threshold is None else args.subspace_entry_threshold
    for cluster in clusters.itertuples(index=False):
        values = np.array([float(getattr(cluster, col)) for col in comp_cols], dtype=float)
        for size, combos in combos_by_size.items():
            min_nonzero = min(args.min_subspace_nonzero, size)
            for combo in combos:
                selected = values[list(combo)]
                if args.subspace_entry_mode == "all":
                    nonzero = int((selected > all_entry_threshold).sum())
                    if nonzero < size:
                        continue
                else:
                    nonzero = int((selected > args.entry_threshold).sum())
                    if nonzero < min_nonzero:
                        continue
                names = [prob_names[idx] for idx in combo]
                row = {
                    "subspace_id": "+".join(names),
                    "subspace_size": int(size),
                    "cluster_uid": getattr(cluster, "cluster_uid"),
                    "slide_id": getattr(cluster, "slide_id"),
                    "n_nonzero": nonzero,
                    "subspace_mass": float(selected.sum()),
                }
                for name, value in zip(names, selected, strict=False):
                    row[f"coord_{name}"] = float(value)
                for optional in [args.response_col, args.patient_col, "dominant_type", "n_cells", "purity", "entropy"]:
                    if hasattr(cluster, optional):
                        row[optional] = getattr(cluster, optional)
                rows.append(row)
    return balance_subspace_rows(pd.DataFrame(rows), args, rng)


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


def differential_table(
    clusters: pd.DataFrame,
    prob_names: list[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if clusters.empty or args.response_col not in clusters.columns:
        return pd.DataFrame()
    if args.balance_differential_groups:
        clusters, _, _, _ = balanced_two_group_sample(
            clusters,
            group_col=args.response_col,
            positive_label=args.positive_label,
            negative_label=args.negative_label,
            rng=rng,
        )
    labels = clusters[args.response_col].astype(str)
    pos_mask = labels == args.positive_label
    neg_mask = labels == args.negative_label
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return pd.DataFrame()
    feature_cols = [
        *[f"composition_{name}" for name in prob_names],
        *[f"local_ecology_{name}" for name in prob_names],
        "purity",
        "entropy",
        "n_cells",
        "radius",
    ]
    rows = []
    for feature in feature_cols:
        if feature not in clusters.columns:
            continue
        values = pd.to_numeric(clusters[feature], errors="coerce")
        pos = values[pos_mask].dropna().to_numpy(dtype=float)
        neg = values[neg_mask].dropna().to_numpy(dtype=float)
        if len(pos) == 0 or len(neg) == 0:
            continue
        p_value = float("nan")
        if mannwhitneyu is not None:
            p_value = float(mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
        rows.append(
            {
                "feature": feature,
                "positive_label": args.positive_label,
                "negative_label": args.negative_label,
                "n_positive_clusters": int(len(pos)),
                "n_negative_clusters": int(len(neg)),
                "positive_mean": float(pos.mean()),
                "negative_mean": float(neg.mean()),
                "delta_positive_minus_negative": float(pos.mean() - neg.mean()),
                "auc_positive_higher": auc_higher(pos, neg),
                "mannwhitney_p": p_value,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("auc_positive_higher", ascending=False).reset_index(drop=True)
    return out


def slide_summary(clusters: pd.DataFrame, prob_names: list[str], args: argparse.Namespace) -> pd.DataFrame:
    if clusters.empty:
        return pd.DataFrame()
    group_cols = ["slide_id"]
    for col in [args.response_col, args.patient_col, "file_name", "svs_filename"]:
        if col in clusters.columns and col not in group_cols:
            group_cols.append(col)
    rows = []
    for keys, sub in clusters.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys, strict=False))
        row["n_clusters"] = int(len(sub))
        row["n_clustered_cells"] = int(pd.to_numeric(sub["n_cells"], errors="coerce").fillna(0).sum())
        row["mean_cluster_size"] = float(pd.to_numeric(sub["n_cells"], errors="coerce").mean())
        for name in prob_names:
            row[f"mean_composition_{name}"] = float(pd.to_numeric(sub[f"composition_{name}"], errors="coerce").mean())
            row[f"dominant_fraction_{name}"] = float((sub["dominant_type"].astype(str) == name).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def process_slide(
    slide_id: str,
    sub: pd.DataFrame,
    *,
    prob_cols: list[str],
    prob_names: list[str],
    slide_col: str,
    cell_id_col: str,
    x_col: str,
    y_col: str,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if args.max_cells_per_slide > 0 and len(sub) > args.max_cells_per_slide:
        take = rng.choice(len(sub), size=args.max_cells_per_slide, replace=False)
        sub = sub.iloc[np.sort(take)].copy()
    sub = sub.reset_index(drop=True)
    coords = sub[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(coords).all(axis=1)
    sub = sub.loc[finite].reset_index(drop=True)
    coords = coords[finite]
    probs = normalize_rows(sub[prob_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float))
    if len(sub) == 0:
        return pd.DataFrame(), pd.DataFrame(), {"slide_id": slide_id, "n_cells": 0}

    tree = cKDTree(coords)
    contact_radius = float(args.contact_radius) if args.contact_radius > 0 else infer_contact_radius(
        coords, tree, args.contact_radius_factor
    )
    local_vectors, neighbor_counts, seed_score = local_ecology_vectors(
        probs,
        coords,
        tree,
        radius=args.local_radius,
        min_neighbors=args.min_neighbors,
        query_chunk_size=args.local_query_chunk_size,
    )
    roots = select_roots(
        coords,
        tree,
        seed_score,
        nms_radius=args.nms_radius,
        max_roots=args.max_roots_per_slide,
    )
    assigned, clusters, growth_stats = grow_clusters(
        coords,
        local_vectors,
        roots,
        tree,
        contact_radius=contact_radius,
        threshold_sim_base=args.threshold_sim_base,
        threshold_sigma=args.threshold_sigma,
        hard_limit_radius=args.hard_limit_radius,
        max_growth_rounds=args.max_growth_rounds,
        collision_policy=args.collision_policy,
        takeover_score_omega=args.takeover_score_omega,
        takeover_cov_lambda=args.takeover_cov_lambda,
        takeover_score_margin=args.takeover_score_margin,
    )
    cluster_df, member_df, remapped = summarize_clusters(
        sub,
        coords,
        probs,
        local_vectors,
        neighbor_counts,
        seed_score,
        assigned,
        clusters,
        slide_id=slide_id,
        prob_names=prob_names,
        slide_col=slide_col,
        cell_id_col=cell_id_col,
        x_col=x_col,
        y_col=y_col,
        min_cluster_cells=args.min_cluster_cells,
        cluster_compactness_grid_size=args.cluster_compactness_grid_size,
        min_cluster_occupancy=args.min_cluster_occupancy,
        max_cluster_visual_inflation=args.max_cluster_visual_inflation,
        max_cluster_bbox_side=args.max_cluster_bbox_side,
        response_col=args.response_col,
        patient_col=args.patient_col,
        write_members=not args.no_write_members,
    )

    if args.write_unassigned and not args.no_write_members:
        assigned_mask = remapped >= 0
        unassigned_rows = []
        for idx in np.where(~assigned_mask)[0]:
            row: dict[str, object] = {
                "slide_id": slide_id,
                "cluster_uid": "",
                "cluster_local_id": -1,
                "cell_id": clean_str(sub.iloc[idx][cell_id_col]),
                "x": float(sub.iloc[idx][x_col]),
                "y": float(sub.iloc[idx][y_col]),
                "distance_to_root": "",
                "neighbor_count": int(neighbor_counts[idx]),
                "seed_score": float(seed_score[idx]),
            }
            for idx_prob, name in enumerate(prob_names):
                row[f"cell_{name}"] = float(probs[idx, idx_prob])
                row[f"local_{name}"] = float(local_vectors[idx, idx_prob])
            unassigned_rows.append(row)
        if unassigned_rows:
            member_df = pd.concat([member_df, pd.DataFrame(unassigned_rows)], ignore_index=True)

    summary = {
        "slide_id": slide_id,
        "n_cells": int(len(sub)),
        "n_roots": int(len(roots)),
        "n_clusters": int(len(cluster_df)),
        "n_clustered_cells": int(pd.to_numeric(cluster_df.get("n_cells", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()),
        "contact_radius": float(contact_radius),
        "mean_neighbor_count": float(neighbor_counts.mean()) if len(neighbor_counts) else 0.0,
        **growth_stats,
    }
    return cluster_df, member_df, summary


def write_report(out_dir: Path, manifest: dict[str, object]) -> None:
    lines = [
        "# Adaptive Microenvironment Graph Report",
        "",
        f"- generated_at: `{manifest['generated_at']}`",
        f"- probability_scheme: `{manifest['probability_scheme']}`",
        f"- excluded_cell_types: `{', '.join(manifest.get('excluded_cell_types', []))}`",
        f"- slides_processed: {manifest['slides_processed']}",
        f"- n_clusters: {manifest['n_clusters']}",
        f"- n_clustered_cells: {manifest['n_clustered_cells']}",
        f"- local_radius: {manifest['local_radius']}",
        f"- nms_radius: {manifest['nms_radius']}",
        f"- hard_limit_radius: {manifest['hard_limit_radius']}",
        f"- min_cluster_cells: {manifest['min_cluster_cells']}",
        f"- min_cluster_occupancy: {manifest['min_cluster_occupancy']}",
        f"- max_cluster_visual_inflation: {manifest['max_cluster_visual_inflation']}",
        f"- max_cluster_bbox_side: {manifest['max_cluster_bbox_side']}",
        "",
        "## Outputs",
        "",
        "- `microenvironment_clusters.tsv`",
        "- `microenvironment_subspaces.tsv`",
        "- `microenvironment_slide_summary.tsv`",
        "- `microenvironment_differential.tsv`",
        "- `adaptive_microenvironment_manifest.json`",
    ]
    if manifest.get("write_members"):
        lines.append("- `microenvironment_members.tsv`")
    (out_dir / "adaptive_microenvironment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.random_seed)

    cells = read_cell_tables(args.cell_table, args.sep)
    if args.level_filter and "level" in cells.columns:
        cells = cells[cells["level"].astype(str) == args.level_filter].copy()
    slide_col = args.slide_col or first_existing(cells.columns, ["slide_id", "file_name", "image", "sample"], "slide column")
    x_col = args.x_col or first_existing(cells.columns, ["hires_x", "center_x", "x"], "x coordinate column")
    y_col = args.y_col or first_existing(cells.columns, ["hires_y", "center_y", "y"], "y coordinate column")
    if args.cell_id_col:
        cell_id_col = args.cell_id_col
    else:
        try:
            cell_id_col = first_existing(cells.columns, ["cell_id", "unit_id", "candidate_id"], "cell id column")
        except ValueError:
            cell_id_col = "_synthetic_cell_id"
            cells[cell_id_col] = (
                cells[slide_col].astype(str).str.strip()
                + "__row"
                + pd.Series(np.arange(len(cells)), index=cells.index).astype(str)
            )
    cells = add_metadata(cells, args, slide_col)
    cells, prob_cols, prob_names = ensure_probability_columns(cells, args.probability_scheme)
    excluded_cell_types = parse_name_list(args.exclude_cell_types)
    cells, prob_cols, prob_names = exclude_probability_columns(cells, prob_cols, prob_names, excluded_cell_types)

    cluster_frames: list[pd.DataFrame] = []
    member_frames: list[pd.DataFrame] = []
    slide_rows = []
    grouped = cells.groupby(slide_col, dropna=False, sort=False)
    for slide_id_raw, sub in tqdm(grouped, total=grouped.ngroups, desc="microenv:slides"):
        slide_id = clean_str(slide_id_raw) or "unknown_slide"
        cluster_df, member_df, slide_summary_row = process_slide(
            slide_id,
            sub.copy(),
            prob_cols=prob_cols,
            prob_names=prob_names,
            slide_col=slide_col,
            cell_id_col=cell_id_col,
            x_col=x_col,
            y_col=y_col,
            args=args,
            rng=rng,
        )
        if not cluster_df.empty:
            cluster_frames.append(cluster_df)
        if not args.no_write_members and not member_df.empty:
            member_frames.append(member_df)
        slide_rows.append(slide_summary_row)

    clusters = pd.concat(cluster_frames, ignore_index=True) if cluster_frames else pd.DataFrame()
    members = pd.concat(member_frames, ignore_index=True) if member_frames else pd.DataFrame()
    subspaces = subspace_table(clusters, prob_names, args, rng)
    differential = differential_table(clusters, prob_names, args, rng)
    slides = slide_summary(clusters, prob_names, args)
    processing = pd.DataFrame(slide_rows)

    clusters.to_csv(args.out_dir / "microenvironment_clusters.tsv", sep="\t", index=False)
    subspaces.to_csv(args.out_dir / "microenvironment_subspaces.tsv", sep="\t", index=False)
    differential.to_csv(args.out_dir / "microenvironment_differential.tsv", sep="\t", index=False)
    slides.to_csv(args.out_dir / "microenvironment_slide_summary.tsv", sep="\t", index=False)
    processing.to_csv(args.out_dir / "microenvironment_processing_summary.tsv", sep="\t", index=False)
    if not args.no_write_members:
        members.to_csv(args.out_dir / "microenvironment_members.tsv", sep="\t", index=False)

    clustered_cell_count = int(pd.to_numeric(clusters.get("n_cells", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    manifest = {
        "stage": "adaptive_microenvironment_graph",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cell_tables": [str(path) for path in args.cell_table],
        "out_dir": str(args.out_dir),
        "probability_scheme": args.probability_scheme,
        "probability_columns": prob_cols,
        "probability_names": prob_names,
        "excluded_cell_types": excluded_cell_types,
        "slide_col": slide_col,
        "x_col": x_col,
        "y_col": y_col,
        "cell_id_col": cell_id_col,
        "level_filter": args.level_filter,
        "slides_processed": int(len(slide_rows)),
        "n_clusters": int(len(clusters)),
        "n_clustered_cells": clustered_cell_count,
        "local_radius": float(args.local_radius),
        "local_query_chunk_size": int(args.local_query_chunk_size),
        "nms_radius": float(args.nms_radius),
        "contact_radius": float(args.contact_radius),
        "contact_radius_factor": float(args.contact_radius_factor),
        "threshold_sim_base": float(args.threshold_sim_base),
        "threshold_sigma": float(args.threshold_sigma),
        "hard_limit_radius": float(args.hard_limit_radius),
        "collision_policy": args.collision_policy,
        "takeover_score_omega": float(args.takeover_score_omega),
        "takeover_cov_lambda": float(args.takeover_cov_lambda),
        "takeover_score_margin": float(args.takeover_score_margin),
        "min_neighbors": int(args.min_neighbors),
        "min_cluster_cells": int(args.min_cluster_cells),
        "cluster_compactness_grid_size": float(args.cluster_compactness_grid_size),
        "min_cluster_occupancy": float(args.min_cluster_occupancy),
        "max_cluster_visual_inflation": float(args.max_cluster_visual_inflation),
        "max_cluster_bbox_side": float(args.max_cluster_bbox_side),
        "subspace_size": int(args.subspace_size),
        "subspace_sizes": resolve_subspace_sizes(args, len(prob_names)),
        "min_subspace_nonzero": int(args.min_subspace_nonzero),
        "subspace_entry_mode": args.subspace_entry_mode,
        "subspace_entry_threshold": (
            float(args.entry_threshold) if args.subspace_entry_threshold is None else float(args.subspace_entry_threshold)
        ),
        "balance_subspace_groups": bool(args.balance_subspace_groups),
        "balance_differential_groups": bool(args.balance_differential_groups),
        "write_members": not args.no_write_members,
        "seconds": round(time.time() - started, 3),
    }
    (args.out_dir / "adaptive_microenvironment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_report(args.out_dir, manifest)
    print(json.dumps({key: manifest[key] for key in ["slides_processed", "n_clusters", "n_clustered_cells", "seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
