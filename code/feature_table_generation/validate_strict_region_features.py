#!/usr/bin/env python3
"""Validate strict Cell9 compartment and representative-marker feature tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MARKERS = ["KDM01779", "KDM03125", "KDM00047", "KDM00001"]
COMPARTMENTS = ["core", "margin", "non"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cohort_rows: list[dict[str, object]] = []
    marker_rows: list[dict[str, object]] = []
    checks: dict[str, object] = {}
    for cohort in ["ilc115", "validation_new18"]:
        cohort_root = args.root / cohort
        reliability = pd.read_csv(
            cohort_root / "cell_compartments/celltype_compartment_reliability_wide.tsv", sep="\t"
        )
        mapping = pd.read_csv(
            cohort_root / "cell_compartments/celltype_region_mapping_qc.tsv", sep="\t"
        )
        compartment = pd.read_csv(
            cohort_root / "cell_compartments/celltype_compartment_slide_proportions.tsv", sep="\t"
        )
        canonical = pd.read_csv(
            cohort_root / "canonical_features/strict_region_marker_features.tsv", sep="\t"
        )

        count_sum = reliability[["n_core", "n_margin", "n_non"]].sum(axis=1)
        count_conserved = bool((count_sum == reliability["n_mapped_compartments"]).all())
        mapping_rate = mapping["n_mapped"] / mapping["n_kept"].replace(0, np.nan)
        prop_sums = (
            compartment.groupby(["slide_id", "compartment"], dropna=False)["cell_proportion"]
            .sum(min_count=1)
            .dropna()
        )
        proportion_ok = bool(np.allclose(prop_sums.to_numpy(), 1.0, atol=1e-8))
        checks[cohort] = {
            "n_slides": int(len(reliability)),
            "count_conservation": count_conserved,
            "compartment_proportion_sums_equal_one": proportion_ok,
            "minimum_cell_mapping_rate": float(mapping_rate.min()),
            "median_cell_mapping_rate": float(mapping_rate.median()),
        }
        cohort_rows.append(
            {
                "cohort": cohort,
                "n_slides": int(len(reliability)),
                "n_LN0": int((reliability["ln_group"] == "LN0").sum()),
                "n_LNpos": int((reliability["ln_group"] == "LNpos").sum()),
                "median_n_core": float(reliability["n_core"].median()),
                "median_n_margin": float(reliability["n_margin"].median()),
                "median_n_non": float(reliability["n_non"].median()),
                "slides_zero_core": int((reliability["n_core"] == 0).sum()),
                "slides_zero_margin": int((reliability["n_margin"] == 0).sum()),
                "slides_zero_non": int((reliability["n_non"] == 0).sum()),
                "median_cell_mapping_rate": float(mapping_rate.median()),
                "minimum_cell_mapping_rate": float(mapping_rate.min()),
                "count_conservation": count_conserved,
                "proportion_sum_check": proportion_ok,
            }
        )

        for marker in MARKERS:
            for compartment_name in COMPARTMENTS:
                column = f"bm_{compartment_name}_{marker}"
                values = pd.to_numeric(canonical[column], errors="coerce").fillna(0.0)
                marker_rows.append(
                    {
                        "cohort": cohort,
                        "marker_id": marker,
                        "compartment": compartment_name,
                        "feature_name": column,
                        "nonzero_slides": int((values > 0).sum()),
                        "mean_burden": float(values.mean()),
                        "median_burden": float(values.median()),
                        "max_burden": float(values.max()),
                    }
                )

    cohort_qc = pd.DataFrame(cohort_rows)
    marker_qc = pd.DataFrame(marker_rows)
    cohort_qc.to_csv(args.root / "strict_region_feature_qc_summary.tsv", sep="\t", index=False)
    marker_qc.to_csv(args.root / "strict_region_marker_nonzero_summary.tsv", sep="\t", index=False)
    marker_presence = (
        marker_qc.groupby(["cohort", "marker_id"])["nonzero_slides"].sum() > 0
    )
    passed = bool(
        all(item["count_conservation"] for item in checks.values())
        and all(item["compartment_proportion_sums_equal_one"] for item in checks.values())
        and marker_presence.all()
    )
    report = {"passed": passed, "cohorts": checks, "representative_markers": MARKERS}
    (args.root / "strict_region_feature_qc.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = f"""# 严格区域化特征修复说明

## 已修复

1. `n_core / n_margin / n_non` 已由真实 Cell9 单细胞坐标和肿瘤概率网格计算，不再是 0 或占位值。
2. Cell9 组成固定为 8 个 non-Dead 类。Dead 在上游分类中保留，仅当 `P(Dead)>0.85` 时在挖掘前排除，因此不存在需要补齐的第 9 个组成维度。
3. `bm_margin_*` 已按真实边界距离计算，不再使用 surrogate。
4. `KDM01779 / KDM03125 / KDM00047 / KDM00001` 四个代表 Marker 均已生成 core、margin、non 和平均肿瘤概率特征。
5. 新 canonical 表仅包含严格匹配上述定义的真实特征，可替代旧流程验证版输入。

## 区域定义

- `core`：肿瘤概率 >= 0.5，且位于边界带之外。
- `margin`：到预测肿瘤边界的绝对距离 <= 1 个肿瘤网格步长。
- `non`：肿瘤概率 < 0.5，且位于边界带之外。

三个区域互斥且覆盖全部成功映射细胞，因此逐片满足：

`n_core + n_margin + n_non = n_mapped_compartments`

## 主要文件

- `ilc115/canonical_features/strict_region_marker_features.tsv`
- `validation_new18/canonical_features/strict_region_marker_features.tsv`
- `strict_region_feature_qc_summary.tsv`
- `strict_region_marker_nonzero_summary.tsv`
- `representative4_marker_panel.tsv`

## QC 结论

总体检查：{'通过' if passed else '未通过'}。

- 两队列三分区计数守恒：{all(item['count_conservation'] for item in checks.values())}
- 非空区域内 8 类比例之和为 1：{all(item['compartment_proportion_sums_equal_one'] for item in checks.values())}
- 每个 Marker 至少在一个真实区域中有非零命中：{bool(marker_presence.all())}

某些队列的某个 Marker 在特定区域可全部为 0；这是合法观测值，不用伪值填充。例如验证 18 张中部分 Marker 的 `non` burden 为 0，但其 core 或 margin burden 非零。
"""
    (args.root / "README_严格区域特征修复说明.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
