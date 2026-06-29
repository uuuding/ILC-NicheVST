#!/usr/bin/env python3
"""Feature-set ablation for a binary slide-level classifier.

This script is intentionally small and data-agnostic. It expects a user-supplied
feature table, a binary label column, and one or more feature-set definitions.
It writes cross-validated metrics only; no private data or model weights are
bundled with this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path, help="Input CSV/TSV feature table.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--positive-label", default="1")
    parser.add_argument("--id-col", default="slide_id")
    parser.add_argument(
        "--feature-set",
        action="append",
        default=[],
        metavar="NAME=PREFIX1,PREFIX2",
        help="Feature columns are selected by prefix. May be repeated.",
    )
    parser.add_argument("--model", choices=["logistic_l2", "svm_rbf"], default="logistic_l2")
    parser.add_argument("--C", type=float, default=0.25)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_csv(path, sep="\t")


def parse_feature_sets(raw_sets: list[str], data: pd.DataFrame, excluded: set[str]) -> dict[str, list[str]]:
    numeric_cols = [
        col for col in data.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(data[col])
    ]
    if not raw_sets:
        return {"all_numeric": numeric_cols}

    parsed: dict[str, list[str]] = {}
    for item in raw_sets:
        if "=" not in item:
            raise ValueError(f"feature-set must look like NAME=PREFIX1,PREFIX2, got: {item}")
        name, prefixes_raw = item.split("=", 1)
        prefixes = [part.strip() for part in prefixes_raw.split(",") if part.strip()]
        cols = [col for col in numeric_cols if any(col.startswith(prefix) for prefix in prefixes)]
        if not cols:
            raise ValueError(f"feature-set {name!r} matched no numeric columns")
        parsed[name.strip()] = cols
    return parsed


def make_labels(data: pd.DataFrame, label_col: str, positive_label: str) -> np.ndarray:
    label = data[label_col]
    if pd.api.types.is_numeric_dtype(label):
        return (label.astype(float).to_numpy() > 0).astype(int)
    return (label.astype(str).to_numpy() == str(positive_label)).astype(int)


def make_model(args: argparse.Namespace) -> Pipeline:
    if args.model == "logistic_l2":
        estimator = LogisticRegression(
            C=args.C,
            penalty="l2",
            solver="liblinear",
            class_weight="balanced",
            max_iter=2000,
        )
    else:
        estimator = SVC(
            C=args.C,
            gamma=args.gamma,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
        )
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )


def score_feature_set(data: pd.DataFrame, y: np.ndarray, cols: list[str], args: argparse.Namespace) -> dict[str, object]:
    x = data[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    scores = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(x, y), start=1):
        model = make_model(args)
        model.fit(x[train_idx], y[train_idx])
        fold_score = model.predict_proba(x[test_idx])[:, 1]
        scores[test_idx] = fold_score
        fold_rows.append(
            {
                "fold": fold,
                "n_test": int(len(test_idx)),
                "auc": float(roc_auc_score(y[test_idx], fold_score)),
                "average_precision": float(average_precision_score(y[test_idx], fold_score)),
            }
        )
    pred = (scores >= 0.5).astype(int)
    return {
        "n_samples": int(len(y)),
        "n_features": int(len(cols)),
        "auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "accuracy": float(accuracy_score(y, pred)),
        "folds": fold_rows,
    }


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = read_table(args.table)
    excluded = {args.label_col, args.id_col}
    feature_sets = parse_feature_sets(args.feature_set, data, excluded)
    y = make_labels(data, args.label_col, args.positive_label)

    rows = []
    fold_rows = []
    for name, cols in feature_sets.items():
        result = score_feature_set(data, y, cols, args)
        rows.append({k: v for k, v in result.items() if k != "folds"} | {"feature_set": name})
        for row in result["folds"]:
            fold_rows.append({"feature_set": name, **row})

    metrics = pd.DataFrame(rows)[["feature_set", "n_samples", "n_features", "auc", "average_precision", "accuracy"]]
    folds = pd.DataFrame(fold_rows)
    metrics.to_csv(args.out_dir / "feature_ablation_metrics.csv", index=False)
    folds.to_csv(args.out_dir / "feature_ablation_folds.csv", index=False)
    (args.out_dir / "feature_ablation_manifest.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
