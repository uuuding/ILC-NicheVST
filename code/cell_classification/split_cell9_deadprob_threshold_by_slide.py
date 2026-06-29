#!/usr/bin/env python3
"""Split an ILC Cell9 table by slide after applying a Dead-probability gate.

The intended ILC breast workflow still uses the Dead class during cell
classification, so red blood cells / hemorrhage-like objects are not forced
into other cell types. For downstream biological marker mining, rows whose
single-cell Dead probability exceeds the chosen threshold are removed, and the
remaining eight Cell9 probabilities are renormalized.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CELL9_TYPES = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--slide-col", default=None)
    parser.add_argument("--dead-prob-threshold", type=float, default=0.85)
    parser.add_argument("--chunksize", type=int, default=600000)
    parser.add_argument("--pred-col", default="pred_type")
    parser.add_argument(
        "--done-name",
        default=".deadprob85_exclude_dead.done",
        help="Sentinel filename written under --out-dir.",
    )
    return parser.parse_args()


def first_existing(columns: list[str], candidates: list[str], label: str) -> str:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    raise ValueError(f"Could not infer {label}; tried {candidates}")


def fine_probability_prefix(columns: list[str]) -> str:
    column_set = set(columns)
    for prefix in ["cell9_", "prob_"]:
        if all(f"{prefix}{cell_type}" in column_set for cell_type in CELL9_TYPES):
            return prefix
    raise ValueError("cell table needs complete cell9_* or prob_* fine probability columns")


def safe_slide_name(value: object) -> str:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return "unknown_slide"
    return "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in text)


def classify_non_dead(chunk: pd.DataFrame, prob_cols: list[str], include_types: list[str]) -> pd.Series:
    values = chunk[prob_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float, copy=True)
    if values.shape[1] == 0:
        return pd.Series([""] * len(chunk), index=chunk.index)
    labels = np.asarray(include_types, dtype=object)
    return pd.Series(labels[np.argmax(values, axis=1)], index=chunk.index)


def write_split(chunk: pd.DataFrame, out_dir: Path, slide_col: str, sep: str, seen: set[str]) -> None:
    for slide_raw, sub in chunk.groupby(slide_col, dropna=False, sort=False):
        slide = safe_slide_name(slide_raw)
        path = out_dir / f"{slide}.tsv"
        write_header = slide not in seen
        sub.to_csv(path, sep=sep, index=False, mode="w" if write_header else "a", header=write_header)
        seen.add(slide)


def main() -> int:
    args = parse_args()
    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_path = args.out_dir / args.done_name
    if done_path.exists():
        done_path.unlink()
    for old in args.out_dir.glob("*.tsv"):
        old.unlink()

    if not args.cell_table.exists():
        raise FileNotFoundError(args.cell_table)

    header = pd.read_csv(args.cell_table, sep=args.sep, nrows=0).columns.tolist()
    slide_col = args.slide_col or first_existing(header, ["slide_id", "file_name", "image", "sample"], "slide column")
    prefix = fine_probability_prefix(header)
    include_types = [cell_type for cell_type in CELL9_TYPES if cell_type != "Dead"]
    include_cols = [f"{prefix}{cell_type}" for cell_type in include_types]
    dead_col = f"{prefix}Dead"

    seen_slides: set[str] = set()
    slide_counts = defaultdict(lambda: Counter())
    type_counts = Counter()
    rows_in = 0
    rows_dead = 0
    rows_out = 0

    for chunk in pd.read_csv(args.cell_table, sep=args.sep, dtype=str, chunksize=args.chunksize):
        rows_in += len(chunk)
        dead_prob = pd.to_numeric(chunk[dead_col], errors="coerce").fillna(0.0)
        is_dead = dead_prob > float(args.dead_prob_threshold)
        rows_dead += int(is_dead.sum())
        kept = chunk.loc[~is_dead].copy()
        if kept.empty:
            continue

        values = kept[include_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float, copy=True)
        values[values < 0] = 0.0
        totals = values.sum(axis=1, keepdims=True)
        np.divide(values, totals, out=values, where=totals > 0)
        for idx_col, col in enumerate(include_cols):
            kept[col] = values[:, idx_col]
        kept[dead_col] = "0"

        pred_dead85_col = f"{args.pred_col}_deadprob85"
        if args.pred_col in kept.columns and f"original_{args.pred_col}" not in kept.columns:
            kept[f"original_{args.pred_col}"] = kept[args.pred_col]
        kept[pred_dead85_col] = classify_non_dead(kept, include_cols, include_types)
        kept[args.pred_col] = kept[pred_dead85_col]
        kept["dead_probability_gate"] = float(args.dead_prob_threshold)
        kept["excluded_by_dead_probability_gate"] = False

        type_counts.update(kept[pred_dead85_col].astype(str).tolist())
        rows_out += len(kept)
        for slide_raw, sub in kept.groupby(slide_col, dropna=False, sort=False):
            slide = safe_slide_name(slide_raw)
            slide_counts[slide]["kept_cells"] += len(sub)
        write_split(kept, args.out_dir, slide_col, args.sep, seen_slides)

    slide_summary = pd.DataFrame(
        [
            {"slide_id": slide, **counts}
            for slide, counts in sorted(slide_counts.items())
        ]
    )
    slide_summary.to_csv(args.out_dir / "split_deadprob85_slide_summary.tsv", sep=args.sep, index=False)
    pd.DataFrame(
        [
            {"pred_type_deadprob85": label, "kept_cells": count}
            for label, count in sorted(type_counts.items(), key=lambda item: (-item[1], item[0]))
        ]
    ).to_csv(args.out_dir / "split_deadprob85_type_counts.tsv", sep=args.sep, index=False)

    manifest = {
        "stage": "split_cell9_deadprob_threshold_by_slide",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cell_table": str(args.cell_table),
        "out_dir": str(args.out_dir),
        "slide_col": slide_col,
        "probability_prefix": prefix,
        "dead_probability_column": dead_col,
        "dead_prob_threshold": float(args.dead_prob_threshold),
        "dead_gate_rule": "dead_probability > threshold",
        "included_cell_types": include_types,
        "rows_input": int(rows_in),
        "rows_excluded_dead": int(rows_dead),
        "rows_output": int(rows_out),
        "slides_output": int(len(seen_slides)),
        "seconds": round(time.time() - started, 3),
    }
    done_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out_dir / "split_deadprob85_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
