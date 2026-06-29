#!/usr/bin/env python3
"""Mine colocalization marker regions with KDTree local-neighborhood search.

This script consumes `microenvironment_subspaces.tsv` produced by
`build_adaptive_microenvironment_graph.py`. For each colocalization subspace, it
uses projected microenvironment points as queries, estimates local group
enrichment within Euclidean radii, then merges adjacent same-direction
significant query neighborhoods into marker regions.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

try:
    from scipy.stats import fisher_exact
except Exception:  # pragma: no cover
    fisher_exact = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subspace-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--response-col", default="prognosis_group")
    parser.add_argument("--positive-label", default="poor")
    parser.add_argument("--negative-label", default="good")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--subspace-sizes", default="2,3,4")
    parser.add_argument("--radii", default="0.05,0.10,0.20")
    parser.add_argument(
        "--knn-distance-neighbors",
        type=int,
        default=0,
        help=(
            "If >0 with --adaptive-radius-steps, estimate a subspace-specific "
            "base radius from the median distance to this kth nearest neighbor."
        ),
    )
    parser.add_argument(
        "--adaptive-radius-steps",
        type=int,
        default=0,
        help=(
            "If >0 with --knn-distance-neighbors, replace --radii by "
            "base_radius * 1..N for each subspace."
        ),
    )
    parser.add_argument(
        "--adaptive-radius-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to the kNN-derived base radius.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=0,
        help=(
            "If >1, smooth query LogFC by averaging over this many nearest "
            "query candidates before thresholding."
        ),
    )
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--min-neighborhood-count", type=int, default=20)
    parser.add_argument("--min-group-count", type=int, default=3)
    parser.add_argument(
        "--min-size-threshold",
        type=int,
        default=0,
        help="Minimum merged marker region size; 0 disables the extra region-size filter.",
    )
    parser.add_argument(
        "--max-marker-fraction",
        type=float,
        default=0.0,
        help="Maximum fraction of subspace points covered by one merged marker; 0 disables.",
    )
    parser.add_argument(
        "--interval-quantile-low",
        type=float,
        default=0.0,
        help="Lower quantile used to export compact marker intervals; 0 keeps the min.",
    )
    parser.add_argument(
        "--interval-quantile-high",
        type=float,
        default=1.0,
        help="Upper quantile used to export compact marker intervals; 1 keeps the max.",
    )
    parser.add_argument(
        "--interval-grid-step",
        type=float,
        default=0.0,
        help=(
            "If >0, snap exported marker interval bounds to this grid in fraction units "
            "(for example 0.05 for 5 percentage-point bins)."
        ),
    )
    parser.add_argument(
        "--interval-grid-mode",
        choices=["outward", "nearest", "floor"],
        default="outward",
        help=(
            "How to snap interval bounds when --interval-grid-step is enabled. "
            "`outward` floors lows and ceils highs so mined hits remain covered."
        ),
    )
    parser.add_argument("--min-abs-logfc", type=float, default=0.50)
    parser.add_argument("--p-value-threshold", type=float, default=0.05)
    parser.add_argument("--query-chunk-size", type=int, default=4096)
    parser.add_argument("--max-query-points-per-subspace", type=int, default=0)
    parser.add_argument("--max-hits-per-subspace-radius", type=int, default=0)
    parser.add_argument("--merge-radius-factor", type=float, default=1.0)
    parser.add_argument("--balance-groups", action="store_true")
    parser.add_argument(
        "--max-points-per-group",
        type=int,
        default=0,
        help="Optional within-subspace group cap after balancing; 0 keeps all available points.",
    )
    parser.add_argument("--random-seed", type=int, default=13)
    parser.add_argument("--no-merge-neighborhoods", action="store_true")
    parser.add_argument(
        "--no-write-query-scores",
        action="store_true",
        help="Skip kdtree_query_scores.tsv to save disk during parameter sweeps.",
    )
    return parser.parse_args()


def parse_int_list(text: str) -> list[int]:
    values = [int(item) for item in text.replace(",", " ").split() if item.strip()]
    if not values:
        raise ValueError("empty integer list")
    return sorted(set(values))


def parse_float_list(text: str) -> list[float]:
    values = [float(item) for item in text.replace(",", " ").split() if item.strip()]
    if not values:
        raise ValueError("empty float list")
    if any(value <= 0 for value in values):
        raise ValueError(f"radii must be positive: {values}")
    return sorted(set(values))


def safe_name(value: str) -> str:
    out = []
    for ch in value:
        out.append(ch if ch.isalnum() or ch in {"_", "-", "+"} else "_")
    return "".join(out)


def format_interval(value: float) -> str:
    return f"{float(value):.4f}".rstrip("0").rstrip(".")


def interval_columns(lows: np.ndarray, highs: np.ndarray, coord_names: list[str]) -> tuple[str, str]:
    payload = []
    text_parts = []
    for idx, coord in enumerate(coord_names):
        low = float(lows[idx])
        high = float(highs[idx])
        payload.append({"cell_type": coord, "low": low, "high": high})
        text_parts.append(f"{coord}=[{format_interval(low)}, {format_interval(high)}]")
    return json.dumps(payload, ensure_ascii=False), "; ".join(text_parts)


def interval_bounds(points: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """Return min/max or compact quantile bounds for marker interval export."""
    if points.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    q_low = float(np.clip(args.interval_quantile_low, 0.0, 1.0))
    q_high = float(np.clip(args.interval_quantile_high, 0.0, 1.0))
    if q_low > q_high:
        q_low, q_high = q_high, q_low
    if q_low <= 0.0 and q_high >= 1.0:
        lows, highs = points.min(axis=0), points.max(axis=0)
    else:
        lows, highs = np.quantile(points, q_low, axis=0), np.quantile(points, q_high, axis=0)
    return quantize_interval_bounds(lows, highs, args)


def quantize_interval_bounds(
    lows: np.ndarray,
    highs: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap interval bounds to coarse composition bins while preserving valid ranges."""
    step = float(args.interval_grid_step)
    if step <= 0:
        return lows, highs
    step = min(max(step, 1e-9), 1.0)
    mode = str(args.interval_grid_mode)
    if mode == "nearest":
        q_lows = np.round(lows / step) * step
        q_highs = np.round(highs / step) * step
    elif mode == "floor":
        q_lows = np.floor(lows / step) * step
        q_highs = np.floor(highs / step) * step
    else:
        q_lows = np.floor(lows / step) * step
        q_highs = np.ceil(highs / step) * step
    q_lows = np.clip(q_lows, 0.0, 1.0)
    q_highs = np.clip(q_highs, 0.0, 1.0)
    q_highs = np.maximum(q_highs, q_lows)
    return q_lows, q_highs


def composition_entropy_stats(points: np.ndarray) -> dict[str, float]:
    """Summarize Shannon entropy of marker-region composition vectors.

    The selected subspace coordinates are first normalized per point so the
    entropy measures how mixed the marker region is within that subspace, not
    how large the subspace mass is. Entropies are reported in bits plus a
    normalized 0-1 version for cross-subspace-size comparison.
    """
    if points.size == 0:
        return {
            "region_entropy_mean": float("nan"),
            "region_entropy_median": float("nan"),
            "region_entropy_std": float("nan"),
            "region_entropy_min": float("nan"),
            "region_entropy_max": float("nan"),
            "region_entropy_aggregate": float("nan"),
            "region_entropy_normalized_mean": float("nan"),
            "region_entropy_normalized_aggregate": float("nan"),
        }

    values = np.asarray(points, dtype=float)
    values = np.clip(values, 0.0, None)
    n_dims = int(values.shape[1]) if values.ndim == 2 else 0
    norm = math.log2(n_dims) if n_dims > 1 else float("nan")

    row_sums = values.sum(axis=1, keepdims=True)
    probs = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_entropy = -np.sum(np.where(probs > 0, probs * np.log2(probs), 0.0), axis=1)

    aggregate = values.sum(axis=0)
    aggregate_sum = float(aggregate.sum())
    if aggregate_sum > 0:
        aggregate_prob = aggregate / aggregate_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            aggregate_entropy = float(-np.sum(np.where(aggregate_prob > 0, aggregate_prob * np.log2(aggregate_prob), 0.0)))
    else:
        aggregate_entropy = float("nan")

    normalized_mean = float(np.nanmean(row_entropy) / norm) if np.isfinite(norm) and norm > 0 else float("nan")
    normalized_aggregate = aggregate_entropy / norm if np.isfinite(norm) and norm > 0 and np.isfinite(aggregate_entropy) else float("nan")
    return {
        "region_entropy_mean": float(np.nanmean(row_entropy)),
        "region_entropy_median": float(np.nanmedian(row_entropy)),
        "region_entropy_std": float(np.nanstd(row_entropy)),
        "region_entropy_min": float(np.nanmin(row_entropy)),
        "region_entropy_max": float(np.nanmax(row_entropy)),
        "region_entropy_aggregate": aggregate_entropy,
        "region_entropy_normalized_mean": normalized_mean,
        "region_entropy_normalized_aggregate": normalized_aggregate,
    }


def pvalue_fisher(pos_in: int, neg_in: int, pos_total: int, neg_total: int) -> float:
    if fisher_exact is None:
        return float("nan")
    pos_out = max(0, pos_total - pos_in)
    neg_out = max(0, neg_total - neg_in)
    try:
        return float(fisher_exact([[pos_in, neg_in], [pos_out, neg_out]], alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def adaptive_radii_for_subspace(X: np.ndarray, fallback_radii: list[float], args: argparse.Namespace) -> list[float]:
    """Return fixed radii or kNN-derived multiscale radii for the current subspace."""
    if args.knn_distance_neighbors <= 0 or args.adaptive_radius_steps <= 0 or len(X) < 3:
        return fallback_radii

    k = min(int(args.knn_distance_neighbors) + 1, len(X))
    if k <= 1:
        return fallback_radii
    distances, _ = cKDTree(X).query(X, k=k)
    kth_distances = np.asarray(distances[:, -1], dtype=float)
    kth_distances = kth_distances[np.isfinite(kth_distances) & (kth_distances > 0)]
    if kth_distances.size == 0:
        return fallback_radii

    base_radius = float(np.median(kth_distances) * max(float(args.adaptive_radius_scale), 1e-9))
    if not np.isfinite(base_radius) or base_radius <= 0:
        return fallback_radii
    radii = [base_radius * step for step in range(1, int(args.adaptive_radius_steps) + 1)]
    return sorted(set(round(float(radius), 6) for radius in radii if radius > 0))


def balanced_group_frame(sub: pd.DataFrame, args: argparse.Namespace, rng: np.random.Generator) -> pd.DataFrame:
    if args.response_col not in sub.columns:
        raise ValueError(f"subspace table missing response column: {args.response_col}")
    pos = sub[sub[args.response_col].astype(str) == args.positive_label]
    neg = sub[sub[args.response_col].astype(str) == args.negative_label]
    if pos.empty or neg.empty:
        return sub.iloc[0:0].copy()
    if not args.balance_groups and args.max_points_per_group <= 0:
        return pd.concat([pos, neg], ignore_index=True)

    n_keep = min(len(pos), len(neg))
    if args.max_points_per_group > 0:
        n_keep = min(n_keep, args.max_points_per_group)
    pos_idx = np.sort(rng.choice(len(pos), size=n_keep, replace=False))
    neg_idx = np.sort(rng.choice(len(neg), size=n_keep, replace=False))
    return pd.concat([pos.iloc[pos_idx], neg.iloc[neg_idx]], ignore_index=True)


def choose_queries(n_points: int, args: argparse.Namespace, rng: np.random.Generator) -> np.ndarray:
    if args.max_query_points_per_subspace <= 0 or n_points <= args.max_query_points_per_subspace:
        return np.arange(n_points, dtype=int)
    return np.sort(rng.choice(n_points, size=args.max_query_points_per_subspace, replace=False))


def score_query_neighborhoods(
    X: np.ndarray,
    labels: np.ndarray,
    query_idx: np.ndarray,
    radius: float,
    args: argparse.Namespace,
    pos_total: int,
    neg_total: int,
) -> pd.DataFrame:
    tree = cKDTree(X)
    is_pos = labels == args.positive_label
    rows = []
    local_id = 0
    chunk_size = max(1, int(args.query_chunk_size))
    for start in range(0, len(query_idx), chunk_size):
        idx_chunk = query_idx[start : start + chunk_size]
        neighborhoods = tree.query_ball_point(X[idx_chunk], r=radius)
        for q_idx, nb in zip(idx_chunk, neighborhoods, strict=False):
            if len(nb) < args.min_neighborhood_count:
                continue
            nb_arr = np.asarray(nb, dtype=int)
            pos_count = int(is_pos[nb_arr].sum())
            neg_count = int(len(nb_arr) - pos_count)
            if pos_count < args.min_group_count or neg_count < args.min_group_count:
                continue
            logfc = float(math.log2((pos_count + args.epsilon) / (neg_count + args.epsilon)))
            p_value = pvalue_fisher(pos_count, neg_count, pos_total, neg_total)
            nb_x = X[nb_arr]
            lows = nb_x.min(axis=0)
            highs = nb_x.max(axis=0)
            rows.append(
                {
                    "query_local_id": local_id,
                    "query_index": int(q_idx),
                    "direction": "positive_enriched" if logfc > 0 else "negative_enriched",
                    "neighborhood_count": int(len(nb_arr)),
                    "positive_count": pos_count,
                    "negative_count": neg_count,
                    "raw_logfc": logfc,
                    "logfc": logfc,
                    "fisher_p": p_value,
                    "query_score": float(abs(logfc) * math.log1p(len(nb_arr))),
                    "neighbor_indices": nb_arr,
                    "query_coords": X[q_idx],
                    "interval_low": lows,
                    "interval_high": highs,
                }
            )
            local_id += 1
    if not rows:
        return pd.DataFrame()

    smooth_window = int(args.smooth_window)
    if smooth_window > 1 and len(rows) > 1:
        query_coords = np.vstack([row["query_coords"] for row in rows])
        raw_logfc = np.asarray([row["raw_logfc"] for row in rows], dtype=float)
        k = min(smooth_window, len(rows))
        _, smooth_idx = cKDTree(query_coords).query(query_coords, k=k)
        smooth_idx = np.asarray(smooth_idx)
        if smooth_idx.ndim == 1:
            smooth_idx = smooth_idx[:, None]
        for row_idx, row in enumerate(rows):
            smoothed = float(np.mean(raw_logfc[smooth_idx[row_idx]]))
            row["logfc"] = smoothed
            row["direction"] = "positive_enriched" if smoothed > 0 else "negative_enriched"
            row["query_score"] = float(abs(smoothed) * math.log1p(row["neighborhood_count"]))

    filtered_rows = []
    for row in rows:
        if abs(float(row["logfc"])) < args.min_abs_logfc:
            continue
        if np.isfinite(args.p_value_threshold) and args.p_value_threshold > 0:
            p_value = float(row["fisher_p"])
            if not np.isfinite(p_value) or p_value > args.p_value_threshold:
                continue
        filtered_rows.append(row)
    if not filtered_rows:
        return pd.DataFrame()
    hits = pd.DataFrame(filtered_rows).sort_values(["fisher_p", "query_score"], ascending=[True, False]).reset_index(drop=True)
    if args.max_hits_per_subspace_radius > 0:
        hits = hits.head(args.max_hits_per_subspace_radius).copy()
    hits["query_local_id"] = np.arange(len(hits), dtype=int)
    return hits


def merge_hits(
    hits: pd.DataFrame,
    X: np.ndarray,
    labels: np.ndarray,
    coord_names: list[str],
    radius: float,
    pos_total: int,
    neg_total: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    if hits.empty:
        return pd.DataFrame()
    if args.no_merge_neighborhoods:
        rows = []
        for idx, hit in hits.reset_index(drop=True).iterrows():
            if args.min_size_threshold > 0 and int(hit["neighborhood_count"]) < args.min_size_threshold:
                continue
            if args.max_marker_fraction > 0 and float(hit["neighborhood_count"]) / max(1, len(X)) > args.max_marker_fraction:
                continue
            nb = hit["neighbor_indices"]
            lows, highs = interval_bounds(X[nb], args)
            interval_json, interval_text = interval_columns(lows, highs, coord_names)
            entropy = composition_entropy_stats(X[nb])
            rows.append(
                {
                    "region_local_id": int(idx),
                    "direction": hit["direction"],
                    "n_queries": 1,
                    "neighborhood_count": int(hit["neighborhood_count"]),
                    "positive_count": int(hit["positive_count"]),
                    "negative_count": int(hit["negative_count"]),
                    "logfc": float(hit["logfc"]),
                    "fisher_p": float(hit["fisher_p"]),
                    "region_score": float(hit["query_score"]),
                    "representative_query_id": int(hit["query_local_id"]),
                    "marker_interval_json": interval_json,
                    "marker_interval_text": interval_text,
                    **entropy,
                }
            )
        return pd.DataFrame(rows)

    regions = []
    merge_radius = radius * max(0.0, float(args.merge_radius_factor))
    if merge_radius == 0:
        merge_radius = radius

    for direction, part in hits.groupby("direction", sort=False):
        coords = np.vstack(part["query_coords"].to_numpy())
        tree = cKDTree(coords)
        visited: set[int] = set()
        part = part.reset_index(drop=True)
        for start_idx in range(len(part)):
            if start_idx in visited:
                continue
            queue: deque[int] = deque([start_idx])
            visited.add(start_idx)
            component = []
            while queue:
                idx = queue.popleft()
                component.append(idx)
                for nb_idx in tree.query_ball_point(coords[idx], r=merge_radius):
                    if nb_idx not in visited:
                        visited.add(int(nb_idx))
                        queue.append(int(nb_idx))

            comp = part.iloc[component]
            union_idx = np.unique(np.concatenate(comp["neighbor_indices"].to_list()).astype(int))
            pos_count = int((labels[union_idx] == args.positive_label).sum())
            neg_count = int(len(union_idx) - pos_count)
            if args.min_size_threshold > 0 and int(len(union_idx)) < args.min_size_threshold:
                continue
            if args.max_marker_fraction > 0 and float(len(union_idx)) / max(1, len(X)) > args.max_marker_fraction:
                continue
            logfc = float(math.log2((pos_count + args.epsilon) / (neg_count + args.epsilon)))
            p_value = pvalue_fisher(pos_count, neg_count, pos_total, neg_total)
            region_score = float(abs(logfc) * math.log1p(len(union_idx)) * math.sqrt(len(comp)))
            best = comp.iloc[int(np.argmax(comp["query_score"].to_numpy(dtype=float)))]
            lows, highs = interval_bounds(X[union_idx], args)
            interval_json, interval_text = interval_columns(lows, highs, coord_names)
            entropy = composition_entropy_stats(X[union_idx])
            row = {
                "region_local_id": len(regions),
                "direction": "positive_enriched" if logfc > 0 else "negative_enriched",
                "n_queries": int(len(comp)),
                "neighborhood_count": int(len(union_idx)),
                "positive_count": pos_count,
                "negative_count": neg_count,
                "logfc": logfc,
                "fisher_p": p_value,
                "region_score": region_score,
                "representative_query_id": int(best["query_local_id"]),
                "marker_interval_json": interval_json,
                "marker_interval_text": interval_text,
                **entropy,
            }
            for idx, coord in enumerate(coord_names):
                row[f"region_{coord}_low"] = float(lows[idx])
                row[f"region_{coord}_high"] = float(highs[idx])
            regions.append(row)
    return pd.DataFrame(regions)


def score_subspace(
    sub: pd.DataFrame,
    subspace_id: str,
    subspace_size: int,
    radius: float,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = balanced_group_frame(sub, args, rng)
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    coord_names = subspace_id.split("+")
    coord_cols = [f"coord_{name}" for name in coord_names]
    missing = [col for col in coord_cols if col not in sub.columns]
    if missing:
        raise ValueError(f"subspace {subspace_id} missing coordinate columns: {missing}")

    coords = sub[coord_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
    X = coords.to_numpy(dtype=float)
    labels = sub[args.response_col].astype(str).to_numpy()
    pos_total = int(np.sum(labels == args.positive_label))
    neg_total = int(np.sum(labels == args.negative_label))
    if pos_total == 0 or neg_total == 0:
        return pd.DataFrame(), pd.DataFrame()

    query_idx = choose_queries(len(sub), args, rng)
    hits = score_query_neighborhoods(X, labels, query_idx, radius, args, pos_total, neg_total)
    if hits.empty:
        return pd.DataFrame(), pd.DataFrame()

    query_rows = []
    for _, hit in hits.iterrows():
        lows = hit["interval_low"]
        highs = hit["interval_high"]
        interval_json, interval_text = interval_columns(lows, highs, coord_names)
        row = {
            "subspace_id": subspace_id,
            "subspace_size": int(subspace_size),
            "radius": float(radius),
            "query_local_id": int(hit["query_local_id"]),
            "query_index": int(hit["query_index"]),
            "direction": hit["direction"],
            "neighborhood_count": int(hit["neighborhood_count"]),
            "positive_count": int(hit["positive_count"]),
            "negative_count": int(hit["negative_count"]),
            "raw_logfc": float(hit.get("raw_logfc", hit["logfc"])),
            "logfc": float(hit["logfc"]),
            "fisher_p": float(hit["fisher_p"]),
            "query_score": float(hit["query_score"]),
            "query_interval_json": interval_json,
            "query_interval_text": interval_text,
            "positive_total": pos_total,
            "negative_total": neg_total,
        }
        for idx, coord in enumerate(coord_names):
            row[f"query_{coord}"] = float(hit["query_coords"][idx])
        query_rows.append(row)
    queries = pd.DataFrame(query_rows)

    regions = merge_hits(hits, X, labels, coord_names, radius, pos_total, neg_total, args)
    if not regions.empty:
        regions.insert(0, "radius", float(radius))
        regions.insert(0, "subspace_size", int(subspace_size))
        regions.insert(0, "subspace_id", subspace_id)
        regions["positive_total"] = pos_total
        regions["negative_total"] = neg_total
    return queries, regions


def main() -> int:
    args = parse_args()
    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.random_seed)

    if not args.subspace_table.exists():
        raise FileNotFoundError(f"subspace table not found: {args.subspace_table}")
    subspaces = pd.read_csv(args.subspace_table, sep=args.sep)
    if "subspace_id" not in subspaces.columns:
        raise ValueError("subspace table missing subspace_id")
    if "subspace_size" not in subspaces.columns:
        subspaces["subspace_size"] = subspaces["subspace_id"].astype(str).str.count(r"\+") + 1
    subspaces["subspace_size"] = pd.to_numeric(subspaces["subspace_size"], errors="coerce").astype("Int64")

    wanted_sizes = set(parse_int_list(args.subspace_sizes))
    radii = parse_float_list(args.radii)
    subspaces = subspaces[subspaces["subspace_size"].isin(wanted_sizes)].copy()

    query_frames = []
    region_frames = []
    grouped = subspaces.groupby(["subspace_size", "subspace_id"], sort=False, dropna=False)
    for (subspace_size, subspace_id), sub in grouped:
        subspace_id = str(subspace_id)
        subspace_size = int(subspace_size)
        coord_names = subspace_id.split("+")
        coord_cols = [f"coord_{name}" for name in coord_names]
        if all(col in sub.columns for col in coord_cols):
            radius_coords = sub[coord_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
            subspace_radii = adaptive_radii_for_subspace(radius_coords.to_numpy(dtype=float), radii, args)
        else:
            subspace_radii = radii
        for radius in subspace_radii:
            queries, regions = score_subspace(sub, subspace_id, subspace_size, radius, args, rng)
            if not queries.empty:
                query_frames.append(queries)
            if not regions.empty:
                region_frames.append(regions)

    queries = pd.concat(query_frames, ignore_index=True) if query_frames else pd.DataFrame()
    regions = pd.concat(region_frames, ignore_index=True) if region_frames else pd.DataFrame()
    if not regions.empty:
        regions = regions.sort_values(["fisher_p", "region_score"], ascending=[True, False]).reset_index(drop=True)
        regions.insert(0, "marker_id", [f"KDM{i:05d}" for i in range(1, len(regions) + 1)])
        regions["subspace_marker_rank"] = (
            regions.groupby(["subspace_id", "radius"], sort=False).cumcount() + 1
        )
        regions["subspace_marker_id"] = [
            f"{safe_name(row.subspace_id)}_r{row.radius:g}_M{int(row.subspace_marker_rank):03d}"
            for row in regions.itertuples(index=False)
        ]
        regions["marker_definition"] = [
            f"{row.subspace_id}: {row.subspace_marker_id} {row.marker_interval_text}"
            for row in regions.itertuples(index=False)
        ]
    if not queries.empty:
        queries = queries.sort_values(["fisher_p", "query_score"], ascending=[True, False]).reset_index(drop=True)

    if not args.no_write_query_scores:
        queries.to_csv(args.out_dir / "kdtree_query_scores.tsv", sep="\t", index=False)
    regions.to_csv(args.out_dir / "kdtree_marker_regions.tsv", sep="\t", index=False)
    if not regions.empty:
        interval_cols = [
            "subspace_id",
            "subspace_size",
            "radius",
            "subspace_marker_id",
            "marker_id",
            "direction",
            "marker_interval_json",
            "marker_interval_text",
            "n_queries",
            "neighborhood_count",
            "positive_count",
            "negative_count",
            "logfc",
            "fisher_p",
            "region_score",
            "region_entropy_mean",
            "region_entropy_median",
            "region_entropy_std",
            "region_entropy_min",
            "region_entropy_max",
            "region_entropy_aggregate",
            "region_entropy_normalized_mean",
            "region_entropy_normalized_aggregate",
        ]
        regions[interval_cols].to_csv(args.out_dir / "kdtree_marker_intervals_by_subspace.tsv", sep="\t", index=False)

        entropy_cols = [
            "marker_id",
            "subspace_marker_id",
            "subspace_id",
            "subspace_size",
            "radius",
            "direction",
            "neighborhood_count",
            "positive_count",
            "negative_count",
            "logfc",
            "fisher_p",
            "region_score",
            "region_entropy_mean",
            "region_entropy_median",
            "region_entropy_std",
            "region_entropy_min",
            "region_entropy_max",
            "region_entropy_aggregate",
            "region_entropy_normalized_mean",
            "region_entropy_normalized_aggregate",
            "marker_interval_text",
        ]
        regions[entropy_cols].to_csv(args.out_dir / "kdtree_marker_region_entropy.tsv", sep="\t", index=False)

    manifest = {
        "stage": "subspace_kdtree_marker_mining",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subspace_table": str(args.subspace_table),
        "out_dir": str(args.out_dir),
        "response_col": args.response_col,
        "positive_label": args.positive_label,
        "negative_label": args.negative_label,
        "subspace_sizes": sorted(wanted_sizes),
        "radii": radii,
        "knn_distance_neighbors": int(args.knn_distance_neighbors),
        "adaptive_radius_steps": int(args.adaptive_radius_steps),
        "adaptive_radius_scale": float(args.adaptive_radius_scale),
        "smooth_window": int(args.smooth_window),
        "min_neighborhood_count": int(args.min_neighborhood_count),
        "min_group_count": int(args.min_group_count),
        "min_size_threshold": int(args.min_size_threshold),
        "max_marker_fraction": float(args.max_marker_fraction),
        "interval_quantile_low": float(args.interval_quantile_low),
        "interval_quantile_high": float(args.interval_quantile_high),
        "interval_grid_step": float(args.interval_grid_step),
        "interval_grid_mode": args.interval_grid_mode,
        "min_abs_logfc": float(args.min_abs_logfc),
        "p_value_threshold": float(args.p_value_threshold),
        "balance_groups": bool(args.balance_groups),
        "max_points_per_group": int(args.max_points_per_group),
        "max_query_points_per_subspace": int(args.max_query_points_per_subspace),
        "merge_radius_factor": float(args.merge_radius_factor),
        "write_query_scores": not bool(args.no_write_query_scores),
        "random_seed": int(args.random_seed),
        "n_input_rows": int(len(subspaces)),
        "n_query_hits": int(len(queries)),
        "n_marker_regions": int(len(regions)),
        "entropy_outputs": [
            "kdtree_marker_regions.tsv",
            "kdtree_marker_intervals_by_subspace.tsv",
            "kdtree_marker_region_entropy.tsv",
        ],
        "seconds": round(time.time() - started, 3),
    }
    (args.out_dir / "kdtree_mining_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report = [
        "# Subspace KDTree Marker Mining",
        "",
        f"- Input rows: {manifest['n_input_rows']}",
        f"- Significant query neighborhoods: {manifest['n_query_hits']}",
        f"- Marker regions: {manifest['n_marker_regions']}",
        f"- Radii: {', '.join(map(str, radii))}",
        f"- Adaptive kNN radii: k={manifest['knn_distance_neighbors']}, steps={manifest['adaptive_radius_steps']}, scale={manifest['adaptive_radius_scale']}",
        f"- Smooth window: {manifest['smooth_window']}",
        f"- Compact interval quantiles: {manifest['interval_quantile_low']} to {manifest['interval_quantile_high']}",
        f"- Interval grid: step={manifest['interval_grid_step']}, mode={manifest['interval_grid_mode']}",
        f"- Max marker fraction: {manifest['max_marker_fraction']}",
        f"- Runtime seconds: {manifest['seconds']}",
    ]
    (args.out_dir / "kdtree_mining_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ["n_input_rows", "n_query_hits", "n_marker_regions", "seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
