#!/usr/bin/env python3
"""Evaluate Cell9 proportions with and without an explicit spatial marker feature."""

from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


CELL_TYPES = [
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
    parser.add_argument("--train-cell-proportions", required=True, type=Path)
    parser.add_argument("--test-cell-proportions", required=True, type=Path)
    parser.add_argument("--train-spatial-features", required=True, type=Path)
    parser.add_argument("--test-spatial-features", required=True, type=Path)
    parser.add_argument("--spatial-feature", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--response-col", default="ln_group")
    parser.add_argument("--positive-label", default="LNpos")
    parser.add_argument("--negative-label", default="LN0")
    parser.add_argument("--C", type=float, default=0.25)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def canonical_slide_id(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_").lower()


def load_cell_proportions(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    data = pd.read_csv(path, sep="\t")
    if "region" in data.columns:
        data = data[data["region"] == "overall"].copy()
    required = {args.slide_col, args.response_col, "cell_type", "cell_proportion"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    wide = data.pivot_table(
        index=[args.slide_col, args.response_col],
        columns="cell_type",
        values="cell_proportion",
        aggfunc="first",
    ).reset_index()
    for cell_type in CELL_TYPES:
        if cell_type not in wide:
            wide[cell_type] = 0.0
    wide = wide[[args.slide_col, args.response_col, *CELL_TYPES]].copy()
    wide = wide.rename(columns={cell_type: f"cellprop_{cell_type}" for cell_type in CELL_TYPES})
    wide["slide_key"] = wide[args.slide_col].map(canonical_slide_id)
    return wide


def load_spatial(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    data = pd.read_csv(path, sep="\t")
    required = {args.slide_col, args.spatial_feature}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out = data[[args.slide_col, args.spatial_feature]].drop_duplicates(args.slide_col).copy()
    out["slide_key"] = out[args.slide_col].map(canonical_slide_id)
    return out[["slide_key", args.spatial_feature]]


def load_cohort(cell_path: Path, spatial_path: Path, args: argparse.Namespace) -> pd.DataFrame:
    cell = load_cell_proportions(cell_path, args)
    spatial = load_spatial(spatial_path, args)
    cohort = cell.merge(spatial, on="slide_key", how="left", validate="one_to_one")
    if cohort[args.spatial_feature].isna().any():
        missing = cohort.loc[cohort[args.spatial_feature].isna(), args.slide_col].tolist()
        raise ValueError(f"missing spatial feature for slides: {missing}")
    cohort = cohort[cohort[args.response_col].astype(str).isin([args.negative_label, args.positive_label])].copy()
    return cohort.sort_values(args.slide_col).reset_index(drop=True)


def make_model(args: argparse.Namespace) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=args.C,
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=5000,
                    random_state=args.seed,
                ),
            ),
        ]
    )


def metric_row(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "n_LNpos": int(y.sum()),
        "n_LN0": int((1 - y).sum()),
        "auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def stratified_auc_ci(y: np.ndarray, scores: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    values = np.empty(reps, dtype=float)
    for idx in range(reps):
        sample = np.concatenate(
            [
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            ]
        )
        values[idx] = roc_auc_score(y[sample], scores[sample])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def evaluate_feature_set(
    name: str,
    feature_cols: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x_train = train[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    x_test = test[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_train = (train[args.response_col].astype(str) == args.positive_label).astype(int).to_numpy()
    y_test = (test[args.response_col].astype(str) == args.positive_label).astype(int).to_numpy()

    splitter = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.seed)
    oof_sum = np.zeros(len(train), dtype=float)
    oof_count = np.zeros(len(train), dtype=int)
    fold_rows: list[dict[str, object]] = []
    for fold, (fit_idx, val_idx) in enumerate(splitter.split(x_train, y_train), 1):
        model = make_model(args)
        model.fit(x_train[fit_idx], y_train[fit_idx])
        score = model.predict_proba(x_train[val_idx])[:, 1]
        oof_sum[val_idx] += score
        oof_count[val_idx] += 1
        fold_rows.append({"feature_set": name, "fold": fold, **metric_row(y_train[val_idx], score)})
    oof_scores = oof_sum / np.maximum(oof_count, 1)

    model = make_model(args)
    model.fit(x_train, y_train)
    external_scores = model.predict_proba(x_test)[:, 1]
    name_seed = int(zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF)
    internal_ci = stratified_auc_ci(y_train, oof_scores, args.bootstrap_reps, args.seed + name_seed)
    external_ci = stratified_auc_ci(y_test, external_scores, args.bootstrap_reps, args.seed + name_seed + 1)
    internal = {
        "feature_set": name,
        "evaluation": "internal_repeated_oof",
        **metric_row(y_train, oof_scores),
        "auc_ci95_low": internal_ci[0],
        "auc_ci95_high": internal_ci[1],
    }
    external = {
        "feature_set": name,
        "evaluation": "external_new18",
        **metric_row(y_test, external_scores),
        "auc_ci95_low": external_ci[0],
        "auc_ci95_high": external_ci[1],
    }
    folds = pd.DataFrame(fold_rows)
    internal["fold_auc_mean"] = float(folds["auc"].mean())
    internal["fold_auc_sd"] = float(folds["auc"].std(ddof=1))
    external["fold_auc_mean"] = float("nan")
    external["fold_auc_sd"] = float("nan")

    predictions = pd.concat(
        [
            pd.DataFrame(
                {
                    "feature_set": name,
                    "evaluation": "internal_repeated_oof",
                    args.slide_col: train[args.slide_col],
                    args.response_col: train[args.response_col],
                    "score_LNpos": oof_scores,
                    "predicted_label": np.where(oof_scores >= 0.5, args.positive_label, args.negative_label),
                }
            ),
            pd.DataFrame(
                {
                    "feature_set": name,
                    "evaluation": "external_new18",
                    args.slide_col: test[args.slide_col],
                    args.response_col: test[args.response_col],
                    "score_LNpos": external_scores,
                    "predicted_label": np.where(external_scores >= 0.5, args.positive_label, args.negative_label),
                }
            ),
        ],
        ignore_index=True,
    )

    roc_rows: list[dict[str, object]] = []
    for evaluation, y, scores in [
        ("internal_repeated_oof", y_train, oof_scores),
        ("external_new18", y_test, external_scores),
    ]:
        fpr, tpr, thresholds = roc_curve(y, scores)
        auc = roc_auc_score(y, scores)
        for x_value, y_value, threshold in zip(fpr, tpr, thresholds):
            roc_rows.append({"feature_set": name, "evaluation": evaluation, "fpr": x_value, "tpr": y_value, "threshold": threshold, "auc": auc})

    scaler = model.named_steps["scale"]
    coefficients = model.named_steps["model"].coef_[0]
    coef = pd.DataFrame(
        {
            "feature_set": name,
            "feature_name": feature_cols,
            "standardized_coefficient": coefficients,
            "abs_standardized_coefficient": np.abs(coefficients),
            "training_mean": scaler.mean_,
            "training_scale": scaler.scale_,
        }
    )
    return [internal, external], predictions, pd.DataFrame(roc_rows), coef


def plot_roc(roc: pd.DataFrame, metrics: pd.DataFrame, out_path: Path) -> None:
    colors = {
        "cell_proportions": "#2A7F9E",
        "cell_proportions_plus_m07": "#D84A87",
        "m07_core": "#7A5AA6",
    }
    labels = {
        "cell_proportions": "Cell proportions",
        "cell_proportions_plus_m07": "Cell proportions + m07",
        "m07_core": "m07 spatial feature",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, evaluation, title in zip(axes, ["internal_repeated_oof", "external_new18"], ["Training cohort: repeated OOF", "Current external new18"]):
        for feature_set in labels:
            part = roc[(roc["evaluation"] == evaluation) & (roc["feature_set"] == feature_set)]
            auc = metrics[(metrics["evaluation"] == evaluation) & (metrics["feature_set"] == feature_set)]["auc"].iloc[0]
            ax.plot(part["fpr"], part["tpr"], color=colors[feature_set], linewidth=2, label=f"{labels[feature_set]} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#8A929C", linewidth=1)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", title=title)
        ax.grid(color="#D9DEE5", linewidth=0.7, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("LN metastasis classifier ablation", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_attribution(coefficients: pd.DataFrame, out_path: Path) -> None:
    part = coefficients[coefficients["feature_set"] == "cell_proportions_plus_m07"].copy()
    part = part.sort_values("standardized_coefficient")
    names = part["feature_name"].str.replace("cellprop_", "", regex=False).str.replace("_", " ", regex=False)
    names = names.where(~part["feature_name"].str.startswith("m07_"), "m07 spatial score")
    colors = np.where(part["standardized_coefficient"] >= 0, "#D84A87", "#2A7F9E")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(names, part["standardized_coefficient"], color=colors, alpha=0.85)
    ax.axvline(0, color="#727B86", linewidth=0.9)
    ax.set_xlabel("Standardized logistic coefficient")
    ax.set_title("Cell proportions + m07: model attribution\nPositive coefficients favor LNpos", fontweight="bold")
    ax.grid(axis="x", color="#D9DEE5", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train = load_cohort(args.train_cell_proportions, args.train_spatial_features, args)
    test = load_cohort(args.test_cell_proportions, args.test_spatial_features, args)
    cell_features = [f"cellprop_{cell_type}" for cell_type in CELL_TYPES]
    feature_sets = {
        "cell_proportions": cell_features,
        "cell_proportions_plus_m07": [*cell_features, args.spatial_feature],
        "m07_core": [args.spatial_feature],
    }

    metric_rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    rocs: list[pd.DataFrame] = []
    coefficients: list[pd.DataFrame] = []
    for name, columns in feature_sets.items():
        metrics, pred, roc, coef = evaluate_feature_set(name, columns, train, test, args)
        metric_rows.extend(metrics)
        predictions.append(pred)
        rocs.append(roc)
        coefficients.append(coef)

    metrics = pd.DataFrame(metric_rows)
    pred = pd.concat(predictions, ignore_index=True)
    roc = pd.concat(rocs, ignore_index=True)
    coef = pd.concat(coefficients, ignore_index=True)
    metrics.to_csv(args.out_dir / "classifier_ablation_metrics.tsv", sep="\t", index=False)
    pred.to_csv(args.out_dir / "classifier_ablation_predictions.tsv", sep="\t", index=False)
    roc.to_csv(args.out_dir / "classifier_ablation_roc_curve.tsv", sep="\t", index=False)
    coef.to_csv(args.out_dir / "classifier_ablation_coefficients.tsv", sep="\t", index=False)
    plot_roc(roc, metrics, args.out_dir / "classifier_ablation_roc.png")
    plot_attribution(coef, args.out_dir / "classifier_ablation_attribution.png")

    manifest = {
        "model": "logistic_l2",
        "C": args.C,
        "class_weight": "balanced",
        "internal_evaluation": f"RepeatedStratifiedKFold({args.n_splits} folds x {args.n_repeats} repeats), per-slide averaged OOF score",
        "external_evaluation": "current new18 independent cohort",
        "feature_sets": feature_sets,
        "clinical_baseline": "not run: a leakage-safe clinical-variable table has not been supplied",
        "n_train": len(train),
        "n_test": len(test),
        "auc_ci": f"stratified bootstrap, {args.bootstrap_reps} replicates",
    }
    (args.out_dir / "classifier_ablation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
