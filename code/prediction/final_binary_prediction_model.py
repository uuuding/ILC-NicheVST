#!/usr/bin/env python3
"""Final binary prediction model for lymph-node metastasis tendency."""

import numpy as np

import feature_ablation_utils as ra
import biomarker_prediction_utils as rbs
import binary_prediction_runner as base

base.rbs.MODEL_DESCRIPTIONS["final_binary"] = "final binary prediction model"
ORIGINAL_BASE_FIT_BRANCH_PREDICT = base.fit_branch_predict


def safe_row_fraction(values, eps):
    values = np.clip(np.asarray(values, dtype=float), 0.0, None)
    denom = np.clip(np.sum(values, axis=1, keepdims=True), float(eps), None)
    return values / denom


def clr_transform(values, eps):
    values = np.clip(np.asarray(values, dtype=float), float(eps), None)
    logged = np.log(values)
    return logged - np.mean(logged, axis=1, keepdims=True)


def pairwise_products(values):
    values = np.asarray(values, dtype=float)
    cols = []
    for i in range(values.shape[1]):
        for j in range(i + 1, values.shape[1]):
            cols.append((values[:, i] * values[:, j])[:, None])
    return np.hstack(cols) if cols else np.zeros((len(values), 0), dtype=float)


def row_entropy(values, eps):
    frac = safe_row_fraction(values, eps)
    frac = np.clip(frac, float(eps), None)
    return -np.sum(frac * np.log(frac), axis=1, keepdims=True)


def build_final_feature_matrices(bundle, train_df, test_df, config):
    eps = float(config["data"].get("clr_epsilon", 1.0e-6))
    blocks = bundle["blocks"]
    raw_train = np.asarray(bundle["raw_sm_train"], dtype=float)
    raw_test = np.asarray(bundle["raw_sm_test"], dtype=float)

    cell_train = np.asarray(blocks["cell_train"], dtype=float)
    cell_test = np.asarray(blocks["cell_test"], dtype=float)
    global_train = np.asarray(blocks["global_train"], dtype=float)
    global_test = np.asarray(blocks["global_test"], dtype=float)
    struct_train = np.asarray(blocks["struct_train"], dtype=float)
    struct_test = np.asarray(blocks["struct_test"], dtype=float)
    rel_train = np.asarray(blocks["rel_train"], dtype=float)
    rel_test = np.asarray(blocks["rel_test"], dtype=float)

    area_cols = [col for col in ra.AREA_COLS if col in train_df.columns and col in test_df.columns]
    area_train_df, area_test_df = ra.median_impute_train_test(train_df, test_df, area_cols)
    area_train = area_train_df.values.astype(float)
    area_test = area_test_df.values.astype(float)
    area_train_frac = safe_row_fraction(area_train, eps)
    area_test_frac = safe_row_fraction(area_test, eps)

    count_train_df, count_test_df = ra.median_impute_train_test(train_df, test_df, list(ra.N_COUNT_COLS))
    count_train = np.clip(count_train_df.values.astype(float), 0.0, None)
    count_test = np.clip(count_test_df.values.astype(float), 0.0, None)
    count_train_frac = safe_row_fraction(count_train, eps)
    count_test_frac = safe_row_fraction(count_test, eps)
    count_train_log = np.log1p(count_train)
    count_test_log = np.log1p(count_test)

    tumor_cols = ["bm_mean_tumor_prob_%d" % idx for idx in range(4)]
    tumor_train_df, tumor_test_df = ra.median_impute_train_test(train_df, test_df, tumor_cols)
    tumor_train_raw = tumor_train_df.values.astype(float)
    tumor_test_raw = tumor_test_df.values.astype(float)
    tumor_train_scaled, tumor_test_scaled = ra.scale_train_test(tumor_train_raw, tumor_test_raw)

    global_raw_cols = ["bm_global_%d" % idx for idx in range(4)]
    global_raw_train_df, global_raw_test_df = ra.median_impute_train_test(train_df, test_df, global_raw_cols)
    global_raw_train = global_raw_train_df.values.astype(float)
    global_raw_test = global_raw_test_df.values.astype(float)

    core_train = raw_train[:, 0:4]
    margin_train = raw_train[:, 4:8]
    non_train = raw_train[:, 8:12]
    core_test = raw_test[:, 0:4]
    margin_test = raw_test[:, 4:8]
    non_test = raw_test[:, 8:12]

    marker_mean_train = (core_train + margin_train + non_train) / 3.0
    marker_mean_test = (core_test + margin_test + non_test) / 3.0
    marker_spread_train = np.max(np.stack([core_train, margin_train, non_train], axis=2), axis=2) - np.min(
        np.stack([core_train, margin_train, non_train], axis=2),
        axis=2,
    )
    marker_spread_test = np.max(np.stack([core_test, margin_test, non_test], axis=2), axis=2) - np.min(
        np.stack([core_test, margin_test, non_test], axis=2),
        axis=2,
    )

    region_comp_train = np.stack([core_train, margin_train, non_train], axis=2)
    region_comp_test = np.stack([core_test, margin_test, non_test], axis=2)
    marker_region_frac_train = region_comp_train / np.clip(region_comp_train.sum(axis=2, keepdims=True), eps, None)
    marker_region_frac_test = region_comp_test / np.clip(region_comp_test.sum(axis=2, keepdims=True), eps, None)
    marker_region_clr_train = clr_transform(marker_region_frac_train.reshape(len(core_train) * 4, 3), eps).reshape(len(core_train), 12)
    marker_region_clr_test = clr_transform(marker_region_frac_test.reshape(len(core_test) * 4, 3), eps).reshape(len(core_test), 12)
    marker_region_entropy_train = -np.sum(
        np.clip(marker_region_frac_train, eps, None) * np.log(np.clip(marker_region_frac_train, eps, None)),
        axis=2,
    )
    marker_region_entropy_test = -np.sum(
        np.clip(marker_region_frac_test, eps, None) * np.log(np.clip(marker_region_frac_test, eps, None)),
        axis=2,
    )

    pair_train = np.hstack([
        pairwise_products(core_train),
        pairwise_products(margin_train),
        pairwise_products(non_train),
        pairwise_products(marker_mean_train),
    ])
    pair_test = np.hstack([
        pairwise_products(core_test),
        pairwise_products(margin_test),
        pairwise_products(non_test),
        pairwise_products(marker_mean_test),
    ])

    gated_train = np.hstack([
        core_train * count_train_log[:, [0]],
        margin_train * count_train_log[:, [1]],
        non_train * count_train_log[:, [2]],
        core_train * area_train_frac[:, [0]],
        margin_train * area_train_frac[:, [1]],
        non_train * area_train_frac[:, [2]],
        global_raw_train * np.mean(count_train_log, axis=1, keepdims=True),
        tumor_train_raw * np.mean(area_train_frac, axis=1, keepdims=True),
    ])
    gated_test = np.hstack([
        core_test * count_test_log[:, [0]],
        margin_test * count_test_log[:, [1]],
        non_test * count_test_log[:, [2]],
        core_test * area_test_frac[:, [0]],
        margin_test * area_test_frac[:, [1]],
        non_test * area_test_frac[:, [2]],
        global_raw_test * np.mean(count_test_log, axis=1, keepdims=True),
        tumor_test_raw * np.mean(area_test_frac, axis=1, keepdims=True),
    ])

    weighted_area_train = (
        area_train_frac[:, [0]] * core_train
        + area_train_frac[:, [1]] * margin_train
        + area_train_frac[:, [2]] * non_train
    )
    weighted_area_test = (
        area_test_frac[:, [0]] * core_test
        + area_test_frac[:, [1]] * margin_test
        + area_test_frac[:, [2]] * non_test
    )
    weighted_count_train = (
        count_train_frac[:, [0]] * core_train
        + count_train_frac[:, [1]] * margin_train
        + count_train_frac[:, [2]] * non_train
    )
    weighted_count_test = (
        count_test_frac[:, [0]] * core_test
        + count_test_frac[:, [1]] * margin_test
        + count_test_frac[:, [2]] * non_test
    )

    tumor_repeat_train = np.hstack([tumor_train_raw, tumor_train_raw, tumor_train_raw])
    tumor_repeat_test = np.hstack([tumor_test_raw, tumor_test_raw, tumor_test_raw])
    tumor_weighted_regional_train = raw_train * tumor_repeat_train
    tumor_weighted_regional_test = raw_test * tumor_repeat_test

    reliability_summary_train = np.hstack([
        count_train_log,
        count_train_frac,
        area_train_frac,
        row_entropy(count_train_frac, eps),
        row_entropy(area_train_frac, eps),
        marker_region_entropy_train,
    ])
    reliability_summary_test = np.hstack([
        count_test_log,
        count_test_frac,
        area_test_frac,
        row_entropy(count_test_frac, eps),
        row_entropy(area_test_frac, eps),
        marker_region_entropy_test,
    ])

    cell_marker_train = (cell_train[:, :, None] * marker_mean_train[:, None, :]).reshape(len(cell_train), -1)
    cell_marker_test = (cell_test[:, :, None] * marker_mean_test[:, None, :]).reshape(len(cell_test), -1)
    cell_global_train = (cell_train[:, :, None] * global_train[:, None, :]).reshape(len(cell_train), -1)
    cell_global_test = (cell_test[:, :, None] * global_test[:, None, :]).reshape(len(cell_test), -1)
    cell_tumor_train = (cell_train[:, :, None] * tumor_train_scaled[:, None, :]).reshape(len(cell_train), -1)
    cell_tumor_test = (cell_test[:, :, None] * tumor_test_scaled[:, None, :]).reshape(len(cell_test), -1)

    x_train = np.hstack([
        cell_train,
        global_train,
        struct_train,
        rel_train,
        np.asarray(bundle["aug_train"], dtype=float),
        marker_mean_train,
        marker_spread_train,
        weighted_area_train,
        weighted_count_train,
        tumor_train_scaled,
        marker_region_frac_train.reshape(len(core_train), 12),
        marker_region_clr_train,
        pair_train,
        gated_train,
        reliability_summary_train,
        tumor_weighted_regional_train,
        cell_marker_train,
        cell_global_train,
        cell_tumor_train,
    ])
    x_test = np.hstack([
        cell_test,
        global_test,
        struct_test,
        rel_test,
        np.asarray(bundle["aug_test"], dtype=float),
        marker_mean_test,
        marker_spread_test,
        weighted_area_test,
        weighted_count_test,
        tumor_test_scaled,
        marker_region_frac_test.reshape(len(core_test), 12),
        marker_region_clr_test,
        pair_test,
        gated_test,
        reliability_summary_test,
        tumor_weighted_regional_test,
        cell_marker_test,
        cell_global_test,
        cell_tumor_test,
    ])
    return x_train, x_test


def fit_branch_predict(model_name, train_df, test_df, config, params, seed):
    if model_name != "final_binary":
        return ORIGINAL_BASE_FIT_BRANCH_PREDICT(model_name, train_df, test_df, config, params, seed)
    y_train = train_df[config["data"]["label_col"]].values.astype(int)
    groups = train_df[config["data"]["patient_col"]].astype(str).values
    bundle = rbs.prepare_feature_bundle(train_df, test_df, config, params.get("kappa"))
    x_train, x_test = build_final_feature_matrices(bundle, train_df, test_df, config)
    return rbs.fit_bagged_svm(
        x_train,
        y_train,
        x_test,
        groups,
        params["C"],
        params["gamma"],
        seed,
        config["bagging"]["svm_models"],
        config["svm"]["class_weight"],
    )


def main():
    base.fit_branch_predict = fit_branch_predict
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
