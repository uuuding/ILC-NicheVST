#!/usr/bin/env python3
"""Compare Cellpose threshold settings on selected patch images."""

from __future__ import annotations

import argparse
import math
import random
import re
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--n-patches", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model-type", default="cyto")
    parser.add_argument(
        "--model-types",
        default="",
        help="Optional comma-separated Cellpose model types. Overrides --model-type when set.",
    )
    parser.add_argument("--api", choices=["cellpose_model", "cellpose", "auto"], default="cellpose_model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--diameter", type=float, default=0.0)
    parser.add_argument("--channels", default="0,0")
    parser.add_argument("--min-cell-area", type=int, default=8)
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep rendering other models/settings if a model load or eval call fails.",
    )
    parser.add_argument(
        "--params",
        default=(
            "f0.4_cp0.0:0.4:0.0,"
            "f0.4_cp-0.5:0.4:-0.5,"
            "f0.4_cp-1.0:0.4:-1.0,"
            "f0.6_cp-1.0:0.6:-1.0,"
            "f0.6_cp-2.0:0.6:-2.0"
        ),
        help="Comma-separated label:flow_threshold:cellprob_threshold triples.",
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--sep", default="\t")
    return parser.parse_args()


def parse_channels(text: str) -> list[int] | None:
    text = text.strip()
    if not text or text.lower() == "none":
        return None
    return [int(x) for x in re.split(r"[\s,]+", text) if x]


def parse_params(text: str) -> list[tuple[str, float, float]]:
    params = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        label, flow, cellprob = item.split(":", 2)
        params.append((label, float(flow), float(cellprob)))
    if not params:
        raise ValueError("No parameter settings were provided.")
    return params


def parse_model_types(model_type: str, model_types: str) -> list[str]:
    text = model_types.strip() or model_type.strip()
    models = [item.strip() for item in text.split(",") if item.strip()]
    if not models:
        raise ValueError("No Cellpose model types were provided.")
    return models


def resolve_gpu(device: str) -> bool:
    if device == "cpu":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_cellpose_model(model_type: str, device: str, api: str) -> Any:
    from cellpose import models

    gpu = resolve_gpu(device)
    class_names = ["CellposeModel"] if api == "cellpose_model" else ["Cellpose"] if api == "cellpose" else ["CellposeModel", "Cellpose"]
    errors = []
    for cls_name in class_names:
        cls = getattr(models, cls_name, None)
        if cls is None:
            continue
        for kwargs in [{"gpu": gpu, "model_type": model_type}, {"gpu": gpu, "pretrained_model": model_type}]:
            try:
                print(f"[model] {cls_name} {kwargs}", flush=True)
                return cls(**kwargs)
            except Exception as exc:  # noqa: BLE001 - Cellpose version compatibility.
                errors.append(f"{cls_name}({kwargs}): {exc}")
    raise RuntimeError("Could not create Cellpose model: " + " | ".join(errors))


def load_image_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, 512 * 1024 * 1024)
    PngImagePlugin.MAX_TEXT_MEMORY = max(PngImagePlugin.MAX_TEXT_MEMORY, 1024 * 1024 * 1024)
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def load_mask(path: str) -> np.ndarray:
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(np.int64, copy=False)


def filter_and_relabel(mask: np.ndarray, min_cell_area: int) -> np.ndarray:
    out = np.zeros(mask.shape, dtype=np.uint16)
    ids, counts = np.unique(mask, return_counts=True)
    next_id = 1
    for instance_id, count in zip(ids.tolist(), counts.tolist()):
        if int(instance_id) == 0 or int(count) < int(min_cell_area):
            continue
        out[mask == instance_id] = next_id
        next_id += 1
    return out


def count_instances(mask: np.ndarray) -> int:
    return int(np.sum(np.unique(mask) > 0))


def mask_stats(mask: np.ndarray) -> dict[str, float]:
    ids, counts = np.unique(mask, return_counts=True)
    areas = np.array([count for instance_id, count in zip(ids.tolist(), counts.tolist()) if int(instance_id) > 0], dtype=float)
    if len(areas) == 0:
        return {"n_instances": 0, "total_area": 0.0, "median_area": 0.0}
    return {
        "n_instances": int(len(areas)),
        "total_area": float(areas.sum()),
        "median_area": float(np.median(areas)),
    }


def run_cellpose(
    model: Any,
    image: np.ndarray,
    diameter: float,
    channels: list[int] | None,
    flow_threshold: float,
    cellprob_threshold: float,
    min_cell_area: int,
) -> np.ndarray:
    diameter_value = None if diameter <= 0 else float(diameter)
    kwargs_base = {
        "diameter": diameter_value,
        "channels": channels,
        "flow_threshold": float(flow_threshold),
        "cellprob_threshold": float(cellprob_threshold),
        "min_size": int(min_cell_area),
    }
    attempts = [
        kwargs_base,
        {k: v for k, v in kwargs_base.items() if k != "min_size"},
        {k: v for k, v in kwargs_base.items() if k not in {"min_size", "channels"}},
    ]
    errors = []
    for kwargs in attempts:
        try:
            result = model.eval(image, **kwargs)
            masks = result[0] if isinstance(result, tuple) else result
            return filter_and_relabel(np.asarray(masks).squeeze(), min_cell_area)
        except TypeError as exc:
            errors.append(str(exc))
    raise TypeError("Cellpose eval failed: " + " | ".join(errors))


def select_records(manifest: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    manifest = manifest.copy()
    manifest["n_cells"] = pd.to_numeric(manifest.get("n_cells", np.nan), errors="coerce")
    manifest["dead85_fraction"] = pd.to_numeric(manifest.get("dead85_fraction", np.nan), errors="coerce")
    manifest = manifest.dropna(subset=["patch_path", "mask_path"])
    manifest = manifest[manifest["patch_path"].astype(str).map(lambda p: Path(p).exists())]
    manifest = manifest[manifest["mask_path"].astype(str).map(lambda p: Path(p).exists())]
    if len(manifest) <= n:
        return manifest.reset_index(drop=True)
    rng = random.Random(seed)
    low_n = manifest.sort_values("n_cells", ascending=True).head(max(2, n // 3))
    high_dead = manifest.sort_values("dead85_fraction", ascending=False).head(max(2, n // 3))
    chosen = pd.concat([low_n, high_dead], ignore_index=False)
    remaining = manifest.drop(index=chosen.index.unique(), errors="ignore")
    fill_n = max(0, n - chosen.index.nunique())
    if fill_n > 0 and not remaining.empty:
        fill_idx = rng.sample(list(remaining.index), min(fill_n, len(remaining)))
        chosen = pd.concat([manifest.loc[chosen.index.unique()], manifest.loc[fill_idx]], ignore_index=False)
    return chosen.drop_duplicates(subset=["patch_path"]).head(n).reset_index(drop=True)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    base = image.astype(np.float32) / 255.0
    out = base.copy()
    region = mask > 0
    if region.any():
        out[region] = 0.70 * out[region] + 0.30 * np.array(color, dtype=np.float32)
    edge = region & (
        (mask != np.roll(mask, 1, axis=0))
        | (mask != np.roll(mask, -1, axis=0))
        | (mask != np.roll(mask, 1, axis=1))
        | (mask != np.roll(mask, -1, axis=1))
    )
    out[edge] = 0.02
    return np.clip(out, 0, 1)


def short_patch_id(record: pd.Series) -> str:
    patch_id = str(record.get("patch_id", Path(str(record["patch_path"])).stem))
    parts = patch_id.split("_x", 1)
    if len(parts) == 2:
        return parts[0][-16:] + "_x" + parts[1]
    return patch_id[-28:]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    params = parse_params(args.params)
    model_types = parse_model_types(args.model_type, args.model_types)
    channels = parse_channels(args.channels)
    manifest = pd.read_csv(args.manifest, sep=args.sep)
    records = select_records(manifest, args.n_patches, args.seed)

    rows = []
    rendered = []
    for _, record in records.iterrows():
        image = load_image_rgb(str(record["patch_path"]))
        current_mask = filter_and_relabel(load_mask(str(record["mask_path"])), args.min_cell_area)
        patch_outputs = [("current_f0.4_cp0.0", current_mask, "")]
        rendered.append((record, image, patch_outputs))
        current_n = count_instances(current_mask)
        stats = mask_stats(current_mask)
        rows.append(
            {
                "patch_id": record.get("patch_id", Path(str(record["patch_path"])).stem),
                "slide_id": record.get("slide_id", ""),
                "setting": "current_f0.4_cp0.0",
                "model_type": "current",
                "param_label": "current_f0.4_cp0.0",
                "flow_threshold": np.nan,
                "cellprob_threshold": np.nan,
                "n_instances": stats["n_instances"],
                "delta_vs_current": 0,
                "ratio_vs_current": 1.0 if current_n else np.nan,
                "total_area": stats["total_area"],
                "median_area": stats["median_area"],
                "error": "",
                "patch_path": record["patch_path"],
                "mask_path": record["mask_path"],
            }
        )

    for model_type in model_types:
        try:
            model = load_cellpose_model(model_type, args.device, args.api)
        except Exception as exc:  # noqa: BLE001 - Cellpose versions expose models differently.
            if not args.continue_on_error:
                raise
            model = None
            model_error = str(exc)
            print(f"[model:error] {model_type}: {model_error}", flush=True)
        else:
            model_error = ""

        for idx, (record, image, patch_outputs) in enumerate(rendered):
            current_mask = patch_outputs[0][1]
            current_n = count_instances(current_mask)
            for label, flow, cellprob in params:
                setting = f"{model_type}_{label}"
                error = model_error
                if model is None:
                    mask = np.zeros_like(current_mask)
                else:
                    try:
                        print(f"[eval] {idx + 1}/{len(rendered)} {short_patch_id(record)} {setting}", flush=True)
                        mask = run_cellpose(model, image, args.diameter, channels, flow, cellprob, args.min_cell_area)
                    except Exception as exc:  # noqa: BLE001 - optional robust sweep mode.
                        if not args.continue_on_error:
                            raise
                        error = str(exc)
                        print(f"[eval:error] {short_patch_id(record)} {setting}: {error}", flush=True)
                        mask = np.zeros_like(current_mask)

                patch_outputs.append((setting, mask, error))
                stats = mask_stats(mask) if not error else {"n_instances": np.nan, "total_area": np.nan, "median_area": np.nan}
                rows.append(
                    {
                        "patch_id": record.get("patch_id", Path(str(record["patch_path"])).stem),
                        "slide_id": record.get("slide_id", ""),
                        "setting": setting,
                        "model_type": model_type,
                        "param_label": label,
                        "flow_threshold": flow,
                        "cellprob_threshold": cellprob,
                        "n_instances": stats["n_instances"],
                        "delta_vs_current": stats["n_instances"] - current_n if not error else np.nan,
                        "ratio_vs_current": stats["n_instances"] / current_n if current_n and not error else np.nan,
                        "total_area": stats["total_area"],
                        "median_area": stats["median_area"],
                        "error": error,
                        "patch_path": record["patch_path"],
                        "mask_path": record["mask_path"],
                    }
                )

    summary = pd.DataFrame(rows)
    summary_path = args.out_dir / "cellpose_threshold_sweep_summary.tsv"
    summary.to_csv(summary_path, sep=args.sep, index=False)

    n_cols = 1 + len(model_types) * len(params)
    n_rows = len(rendered)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.15, n_rows * 2.15), dpi=args.dpi)
    axes = np.asarray(axes).reshape(n_rows, n_cols)
    colors = [(0.20, 0.75, 0.95), (0.20, 0.85, 0.40), (0.95, 0.72, 0.20), (0.95, 0.35, 0.35), (0.65, 0.45, 0.95), (0.95, 0.45, 0.75)]
    for r, (record, image, patch_outputs) in enumerate(rendered):
        current_n = count_instances(patch_outputs[0][1])
        for c, (label, mask, error) in enumerate(patch_outputs):
            ax = axes[r, c]
            ax.imshow(overlay_mask(image, mask, colors[c % len(colors)]))
            n_instances = count_instances(mask)
            delta = n_instances - current_n
            title = f"{label}\nERR" if error else f"{label}\nn={n_instances}"
            if c > 0:
                title += f" ({delta:+d})"
            if c == 0:
                title = f"{short_patch_id(record)}\n{title}"
            ax.set_title(title, fontsize=7, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Cellpose model/threshold sweep on ILC QC patches", fontsize=12, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.988), pad=0.22)
    fig_path = args.out_dir / f"cellpose_threshold_sweep_n{len(rendered)}.png"
    fig.savefig(fig_path)
    plt.close(fig)

    aggregate = summary.groupby("setting", sort=False).agg(
        n_patches=("patch_id", "nunique"),
        mean_instances=("n_instances", "mean"),
        median_instances=("n_instances", "median"),
        mean_delta_vs_current=("delta_vs_current", "mean"),
        median_delta_vs_current=("delta_vs_current", "median"),
        mean_ratio_vs_current=("ratio_vs_current", "mean"),
    )
    aggregate_path = args.out_dir / "cellpose_threshold_sweep_aggregate.tsv"
    aggregate.to_csv(aggregate_path, sep=args.sep)
    print(f"figure={fig_path}")
    print(f"summary={summary_path}")
    print(f"aggregate={aggregate_path}")
    print(aggregate.to_string())


if __name__ == "__main__":
    main()
