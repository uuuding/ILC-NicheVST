#!/usr/bin/env python3
"""Combine multiple slide-level feature tables by slide metadata columns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-table", action="append", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    parser.add_argument("--patient-col", default="patient_id")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta_cols = [args.slide_col, args.response_col, args.patient_col]
    combined = None
    feature_records = []

    for path in args.feature_table:
        table = pd.read_csv(path, sep=args.sep)
        missing = sorted(set(meta_cols) - set(table.columns))
        if missing:
            raise ValueError(f"{path} missing metadata columns: {missing}")

        feature_cols = [c for c in table.columns if c not in meta_cols]
        part = table[meta_cols + feature_cols].copy()
        part = part.drop_duplicates(args.slide_col)

        if combined is None:
            combined = part
        else:
            combined = combined.merge(part, on=meta_cols, how="outer", validate="one_to_one")

        for col in feature_cols:
            feature_records.append({"source_table": str(path), "feature_name": col})

    assert combined is not None
    feature_cols = [c for c in combined.columns if c not in meta_cols]
    combined[feature_cols] = combined[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    wide_path = args.out_dir / "combined_slide_features_wide.tsv"
    manifest_path = args.out_dir / "combined_slide_features_manifest.tsv"
    run_manifest_path = args.out_dir / "combined_slide_features_run_manifest.json"

    combined.to_csv(wide_path, sep=args.sep, index=False)
    pd.DataFrame(feature_records).to_csv(manifest_path, sep=args.sep, index=False)
    run_manifest = {
        "feature_tables": [str(p) for p in args.feature_table],
        "out_dir": str(args.out_dir),
        "n_slides": int(combined[args.slide_col].nunique()),
        "n_features": int(len(feature_cols)),
        "feature_table": str(wide_path),
        "feature_manifest": str(manifest_path),
    }
    run_manifest_path.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(run_manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
