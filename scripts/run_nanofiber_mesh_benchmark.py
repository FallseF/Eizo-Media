#!/usr/bin/env python3
"""Controlled nanofiber mesh morphology benchmark.

This script treats nanofiber meshes as a hard, realistic use case for
promptable segmentation. The main target is not "count every fiber", because
individual fibers are ambiguous in a dense 2-D projection. Instead, it measures
which masks preserve morphology well enough to estimate radius and line density.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from run_sam_experiments import (
    COLORS,
    IMAGE_SIZE,
    MODEL_ID,
    SamRunner,
    choose_device,
    configure_matplotlib,
    dilate,
    erode,
    mask_metrics,
    save_figure,
    style_axis,
)


PRACTICAL_RADIUS_FAILURE = 1.5
PRACTICAL_CENTERLINE_FAILURE = 0.75


@dataclass(frozen=True)
class MeshScene:
    image: Image.Image
    gt_mask: np.ndarray
    centerline: np.ndarray
    radius_map: np.ndarray
    junction_mask: np.ndarray
    true_fiber_count: int
    true_centerline_length: int


@dataclass(frozen=True)
class NanofiberRow:
    density: int
    radius_px: float
    seed: int
    method: str
    iou: float
    boundary_f1: float
    precision: float
    recall: float
    area_ratio: float
    centerline_recall: float
    centerline_precision: float
    centerline_f1: float
    radius_mae_px: float
    nonjunction_radius_mae_px: float
    junction_radius_bias_px: float
    line_density_error: float
    true_fiber_count: int
    component_count: int
    component_count_error: int
    practical_failure: int


@dataclass(frozen=True)
class NanofiberSummaryRow:
    density: int
    radius_px: float
    method: str
    n: int
    mean_iou: float
    mean_centerline_recall: float
    mean_centerline_f1: float
    mean_radius_mae_px: float
    mean_line_density_error: float
    mean_component_count_error: float
    practical_failure_rate: float


def write_csv(rows: Iterable[object], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def otsu_threshold(values: np.ndarray) -> int:
    hist = np.bincount(np.clip(values.astype(np.uint8).ravel(), 0, 255), minlength=256).astype(float)
    total = hist.sum()
    if total == 0:
        return 0
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    sigma = np.zeros_like(denom)
    valid = denom > 0
    sigma[valid] = (mu_t * omega[valid] - mu[valid]) ** 2 / denom[valid]
    return int(np.argmax(sigma))


def line_points(
    rng: np.random.Generator,
    length: float,
) -> tuple[tuple[int, int], tuple[int, int]]:
    theta = float(rng.uniform(0, math.pi))
    cx = float(rng.uniform(0, IMAGE_SIZE))
    cy = float(rng.uniform(0, IMAGE_SIZE))
    dx = math.cos(theta)
    dy = math.sin(theta)
    p0 = (int(round(cx - dx * length / 2)), int(round(cy - dy * length / 2)))
    p1 = (int(round(cx + dx * length / 2)), int(round(cy + dy * length / 2)))
    return p0, p1


def make_mesh_scene(
    density: int,
    radius_px: float,
    contrast: int,
    blur: float,
    seed: int,
) -> MeshScene:
    rng = np.random.default_rng(seed)
    background = 218
    foreground = max(0, background - contrast)
    width = max(1, int(round(radius_px * 2)))
    image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), background)
    gt_img = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    center_img = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(image)
    gt_draw = ImageDraw.Draw(gt_img)
    center_draw = ImageDraw.Draw(center_img)
    radius_map = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    centerline_count = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint16)

    for _ in range(density):
        p0, p1 = line_points(rng, length=IMAGE_SIZE * 1.35)
        draw.line([p0, p1], fill=foreground, width=width)
        gt_draw.line([p0, p1], fill=255, width=width)
        fiber_center = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
        fiber_draw = ImageDraw.Draw(fiber_center)
        fiber_draw.line([p0, p1], fill=255, width=1)
        fiber_centerline = np.asarray(fiber_center) > 0
        center_draw.line([p0, p1], fill=255, width=1)
        centerline_count[fiber_centerline] += 1
        radius_map[fiber_centerline] = radius_px

    arr = np.asarray(image).astype(np.float32)
    arr += rng.normal(0, 4.0, arr.shape)
    noisy = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if blur > 0:
        noisy = noisy.filter(ImageFilter.GaussianBlur(radius=blur))

    gt_mask = np.asarray(gt_img) > 0
    centerline = np.asarray(center_img) > 0
    true_centerline_length = int(centerline.sum())
    return MeshScene(
        image=noisy.convert("RGB"),
        gt_mask=gt_mask,
        centerline=centerline,
        radius_map=radius_map,
        junction_mask=centerline_count > 1,
        true_fiber_count=density,
        true_centerline_length=true_centerline_length,
    )


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Remove tiny speckles without erasing narrow fibers aggressively."""
    closed = erode(dilate(mask))
    opened = dilate(erode(closed))
    return np.logical_or(opened, np.logical_and(mask, dilate(erode(mask))))


def segment_otsu(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"))
    threshold = otsu_threshold(gray)
    return clean_mask(gray <= threshold)


def segment_autocontrast_otsu(image: Image.Image) -> np.ndarray:
    enhanced = ImageOps.autocontrast(image.convert("L"))
    gray = np.asarray(enhanced)
    threshold = otsu_threshold(gray)
    return clean_mask(gray <= threshold)


def segment_ridge_threshold(image: Image.Image) -> np.ndarray:
    gray_img = image.convert("L")
    gray = np.asarray(gray_img).astype(np.float32)
    background = np.asarray(gray_img.filter(ImageFilter.GaussianBlur(radius=10))).astype(np.float32)
    response = np.clip(background - gray, 0, 255)
    threshold = max(otsu_threshold(response), 4)
    return clean_mask(response >= threshold)


def segment_sam_box(runner: SamRunner, image: Image.Image) -> np.ndarray:
    meta = {"rect": (4, 4, IMAGE_SIZE - 5, IMAGE_SIZE - 5), "point": (IMAGE_SIZE // 2, IMAGE_SIZE // 2)}
    return runner.predict(image, "box", meta).mask.astype(bool)


def erosion_distance(mask: np.ndarray) -> np.ndarray:
    dist = np.zeros(mask.shape, dtype=np.float32)
    current = mask.astype(bool)
    radius = 0
    while current.any() and radius < IMAGE_SIZE:
        radius += 1
        eroded = erode(current)
        dist[np.logical_and(current, ~eroded)] = radius
        current = eroded
    return dist


def local_maxima_centerline(distance: np.ndarray) -> np.ndarray:
    mask = distance > 0
    if not mask.any():
        return np.zeros(distance.shape, dtype=bool)
    padded = np.pad(distance, 1, mode="constant", constant_values=0)
    maxima = mask.copy()
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            maxima &= distance >= padded[dy : dy + distance.shape[0], dx : dx + distance.shape[1]]
    return maxima


def centerline_scores(pred_centerline: np.ndarray, gt_centerline: np.ndarray) -> tuple[float, float, float]:
    pred_count = int(pred_centerline.sum())
    gt_count = int(gt_centerline.sum())
    if pred_count == 0 and gt_count == 0:
        return 1.0, 1.0, 1.0
    if pred_count == 0 or gt_count == 0:
        return 0.0, 0.0, 0.0
    gt_tolerance = dilate(gt_centerline)
    pred_tolerance = dilate(pred_centerline)
    precision = float(np.logical_and(pred_centerline, gt_tolerance).sum() / pred_count)
    recall = float(np.logical_and(gt_centerline, pred_tolerance).sum() / gt_count)
    f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return precision, recall, f1


def connected_components(mask: np.ndarray) -> int:
    visited = np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    count = 0
    for y, x in zip(*np.where(mask)):
        if visited[y, x]:
            continue
        count += 1
        stack = [(int(y), int(x))]
        visited[y, x] = True
        while stack:
            cy, cx = stack.pop()
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
    return count


def evaluate_mask(
    scene: MeshScene,
    pred: np.ndarray,
    method: str,
    density: int,
    radius_px: float,
    seed: int,
) -> NanofiberRow:
    iou, boundary_f1, precision, recall, _fp, _fn, pred_area, _gt_area, area_ratio = mask_metrics(pred, scene.gt_mask)
    centerline_pixels = scene.centerline
    centerline_recall = float(np.logical_and(pred, centerline_pixels).sum() / centerline_pixels.sum()) if centerline_pixels.sum() else 0.0
    dist = erosion_distance(pred)
    pred_centerline = local_maxima_centerline(dist)
    centerline_precision, _centerline_recall_for_f1, centerline_f1 = centerline_scores(pred_centerline, centerline_pixels)
    valid_center = np.logical_and(centerline_pixels, scene.radius_map > 0)
    radius_error = dist[valid_center] - scene.radius_map[valid_center]
    radius_mae = float(np.mean(np.abs(radius_error))) if radius_error.size else float("nan")
    nonjunction = np.logical_and(valid_center, ~scene.junction_mask)
    nonjunction_error = dist[nonjunction] - scene.radius_map[nonjunction]
    nonjunction_mae = float(np.mean(np.abs(nonjunction_error))) if nonjunction_error.size else float("nan")
    junction = np.logical_and(valid_center, scene.junction_mask)
    junction_bias = float(np.mean(dist[junction] - scene.radius_map[junction])) if junction.sum() else float("nan")
    estimated_line_length = pred_area / max(1.0, 2.0 * radius_px)
    line_density_error = float(abs(estimated_line_length - scene.true_centerline_length) / max(1, scene.true_centerline_length))
    component_count = connected_components(pred)
    component_error = component_count - scene.true_fiber_count
    practical_failure = int(radius_mae > PRACTICAL_RADIUS_FAILURE or centerline_f1 < PRACTICAL_CENTERLINE_FAILURE)
    return NanofiberRow(
        density=density,
        radius_px=radius_px,
        seed=seed,
        method=method,
        iou=iou,
        boundary_f1=boundary_f1,
        precision=precision,
        recall=recall,
        area_ratio=area_ratio,
        centerline_recall=centerline_recall,
        centerline_precision=centerline_precision,
        centerline_f1=centerline_f1,
        radius_mae_px=radius_mae,
        nonjunction_radius_mae_px=nonjunction_mae,
        junction_radius_bias_px=junction_bias,
        line_density_error=line_density_error,
        true_fiber_count=scene.true_fiber_count,
        component_count=component_count,
        component_count_error=component_error,
        practical_failure=practical_failure,
    )


def make_summary(rows: list[NanofiberRow]) -> list[NanofiberSummaryRow]:
    grouped: dict[tuple[int, float, str], list[NanofiberRow]] = {}
    for row in rows:
        grouped.setdefault((row.density, row.radius_px, row.method), []).append(row)
    summaries = []
    for (density, radius_px, method), values in sorted(grouped.items()):
        summaries.append(
            NanofiberSummaryRow(
                density=density,
                radius_px=radius_px,
                method=method,
                n=len(values),
                mean_iou=float(np.mean([v.iou for v in values])),
                mean_centerline_recall=float(np.mean([v.centerline_recall for v in values])),
                mean_centerline_f1=float(np.mean([v.centerline_f1 for v in values])),
                mean_radius_mae_px=float(np.nanmean([v.radius_mae_px for v in values])),
                mean_line_density_error=float(np.mean([v.line_density_error for v in values])),
                mean_component_count_error=float(np.mean([v.component_count_error for v in values])),
                practical_failure_rate=float(np.mean([v.practical_failure for v in values])),
            )
        )
    return summaries


def method_label(method: str) -> str:
    labels = {
        "otsu": "Otsu",
        "autocontrast_otsu": "Autocontrast + Otsu",
        "ridge_threshold": "Ridge threshold",
        "sam_box": "SAM full-box",
    }
    return labels.get(method, method)


def overlay_mask(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    out = base.copy()
    out[mask] = 0.45 * out[mask] + 0.55 * np.asarray(color, dtype=np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def plot_representative(
    scene: MeshScene,
    predictions: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    panels: list[tuple[str, Image.Image]] = [
        ("Input", scene.image),
        ("Ground truth", overlay_mask(scene.image, scene.gt_mask, (35, 150, 70))),
    ]
    for method, pred in predictions.items():
        panels.append((method_label(method), overlay_mask(scene.image, pred, (210, 100, 35))))

    cols = len(panels)
    fig, axes = plt.subplots(1, cols, figsize=(1.35 * cols, 1.55))
    if cols == 1:
        axes = [axes]
    for index, (axis, (title, panel)) in enumerate(zip(axes, panels)):
        axis.imshow(panel)
        axis.set_title(title, pad=2)
        axis.set_axis_off()
        axis.text(0.02, 0.96, chr(97 + index), transform=axis.transAxes, va="top", ha="left", fontsize=7, weight="bold")
    fig.tight_layout(pad=0.2)
    save_figure(fig, out_dir / "nanofiber_representative_panel.png")
    plt.close(fig)


def plot_summary(summary: list[NanofiberSummaryRow], out_dir: Path) -> None:
    methods = sorted({row.method for row in summary})
    densities = sorted({row.density for row in summary})
    color_cycle = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"]]

    for metric, ylabel, filename, ylim in [
        ("mean_radius_mae_px", "Radius MAE (px)", "nanofiber_radius_mae.png", None),
        ("mean_centerline_f1", "Centerline F1", "nanofiber_centerline_f1.png", (0, 1.05)),
        ("practical_failure_rate", "Measurement failure rate", "nanofiber_failure_rate.png", (0, 1.05)),
    ]:
        fig, axis = plt.subplots(figsize=(3.35, 2.25))
        for color, method in zip(color_cycle, methods):
            y_values = []
            for density in densities:
                rows = [row for row in summary if row.method == method and row.density == density]
                y_values.append(float(np.mean([getattr(row, metric) for row in rows])) if rows else float("nan"))
            axis.plot(densities, y_values, marker="o", color=color, markeredgecolor="white", markeredgewidth=0.35, label=method_label(method))
        axis.set_xlabel("True fibers per crop")
        axis.set_ylabel(ylabel)
        if ylim is not None:
            axis.set_ylim(*ylim)
        style_axis(axis)
        axis.legend(frameon=False, loc="best", handlelength=1.4)
        fig.tight_layout()
        save_figure(fig, out_dir / filename)
        plt.close(fig)


def run_benchmark(args: argparse.Namespace) -> tuple[list[NanofiberRow], list[NanofiberSummaryRow]]:
    methods = ["otsu", "autocontrast_otsu", "ridge_threshold"]
    runner = None
    if args.include_sam:
        device = choose_device()
        print(f"Loading {args.sam_model_id} on {device} for optional SAM full-box baseline...", flush=True)
        runner = SamRunner(args.sam_model_id, device)
        methods.append("sam_box")

    rows: list[NanofiberRow] = []
    representative_done = False
    fig_dir = Path(args.output_dir) / "figures"

    for density in args.densities:
        for radius_px in args.radii:
            for seed_index in range(args.n):
                seed = args.seed + density * 1000 + int(radius_px * 100) + seed_index
                scene = make_mesh_scene(density, radius_px, args.contrast, args.blur, seed)
                predictions: dict[str, np.ndarray] = {
                    "otsu": segment_otsu(scene.image),
                    "autocontrast_otsu": segment_autocontrast_otsu(scene.image),
                    "ridge_threshold": segment_ridge_threshold(scene.image),
                }
                if runner is not None:
                    predictions["sam_box"] = segment_sam_box(runner, scene.image)
                for method in methods:
                    rows.append(evaluate_mask(scene, predictions[method], method, density, radius_px, seed))
                if not representative_done and density == max(args.densities) and radius_px == min(args.radii):
                    plot_representative(scene, predictions, fig_dir)
                    representative_done = True

    summary = make_summary(rows)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic nanofiber mesh morphology benchmark.")
    parser.add_argument("--n", type=int, default=5, help="Independent synthetic crops per density/radius condition.")
    parser.add_argument("--densities", type=int, nargs="+", default=[8, 18, 32], help="True synthetic fibers per crop.")
    parser.add_argument("--radii", type=float, nargs="+", default=[2, 4, 7], help="Fiber radius values in pixels.")
    parser.add_argument("--contrast", type=int, default=55, help="Foreground-background grayscale difference.")
    parser.add_argument("--blur", type=float, default=0.8, help="Gaussian blur radius applied to the rendered image.")
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--output-dir", default="outputs/nanofiber_mesh")
    parser.add_argument("--include-sam", action="store_true", help="Also run an optional SAM full-box baseline.")
    parser.add_argument("--sam-model-id", default=MODEL_ID)
    args = parser.parse_args()

    configure_matplotlib()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    rows, summary = run_benchmark(args)
    write_csv(rows, out_dir / "nanofiber_metrics.csv")
    write_csv(summary, out_dir / "nanofiber_summary.csv")
    plot_summary(summary, fig_dir)

    run_info = {
        "n_per_condition": args.n,
        "densities": args.densities,
        "radii": args.radii,
        "contrast": args.contrast,
        "blur": args.blur,
        "include_sam": args.include_sam,
        "sam_model_id": args.sam_model_id if args.include_sam else None,
        "radius_failure_threshold_px": PRACTICAL_RADIUS_FAILURE,
        "centerline_failure_threshold": PRACTICAL_CENTERLINE_FAILURE,
        "elapsed_seconds": round(time.time() - start, 3),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    (out_dir / "command.txt").write_text(
        "python scripts/run_nanofiber_mesh_benchmark.py "
        f"--n {args.n} --densities {' '.join(map(str, args.densities))} "
        f"--radii {' '.join(map(str, args.radii))} --contrast {args.contrast} "
        f"--blur {args.blur} --seed {args.seed} --output-dir {args.output_dir}"
        f"{' --include-sam' if args.include_sam else ''}\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} raw rows to {out_dir / 'nanofiber_metrics.csv'}", flush=True)
    print(f"Wrote nanofiber summary and figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
