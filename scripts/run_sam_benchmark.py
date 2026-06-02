#!/usr/bin/env python3
"""Run repeated, paired SAM stress tests with confidence intervals.

This script upgrades the single-example demonstrations into a small controlled
benchmark. Each synthetic scene seed is treated as the independent sample, and
all prompt/method variants are evaluated on the same scene for paired analysis.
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
from typing import Iterable, get_type_hints

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from run_sam_experiments import (
    COLORS,
    IMAGE_SIZE,
    MODEL_ID,
    SamRunner,
    choose_device,
    configure_matplotlib,
    display_label,
    mask_metrics,
    save_figure,
    style_axis,
)


FAILURE_THRESHOLD = 0.75
CATASTROPHIC_THRESHOLD = 0.50


@dataclass(frozen=True)
class BenchmarkRow:
    experiment: str
    severity: float
    severity_label: str
    seed: int
    variant: int
    method: str
    iou: float
    boundary_f1: float
    precision: float
    recall: float
    fp_area: int
    fn_area: int
    pred_area: int
    gt_area: int
    area_ratio: float
    centerline_recall: float
    model_score: float
    practical_failure: int
    catastrophic_failure: int


@dataclass(frozen=True)
class SummaryRow:
    experiment: str
    severity: float
    severity_label: str
    method: str
    n: int
    mean_iou: float
    ci95_low: float
    ci95_high: float
    median_iou: float
    iqr_low: float
    iqr_high: float
    mean_boundary_f1: float
    mean_centerline_recall: float
    mean_area_ratio: float
    failure_rate: float
    failure_ci95_low: float
    failure_ci95_high: float
    catastrophic_rate: float


@dataclass(frozen=True)
class PairedRow:
    comparison: str
    experiment: str
    severity_subset: str
    method_a: str
    method_b: str
    n_pairs: int
    mean_delta_iou: float
    ci95_low: float
    ci95_high: float
    median_delta_iou: float
    dz: float
    failure_risk_difference: float
    failure_risk_ratio: float


@dataclass(frozen=True)
class SensitivityRow:
    experiment: str
    severity: float
    severity_label: str
    seed: int
    method: str
    n_variants: int
    mean_iou: float
    sd_iou: float
    best_iou: float
    worst_iou: float
    best_worst_gap: float
    prompt_failure_rate: float


@dataclass(frozen=True)
class RescueRow:
    comparison: str
    experiment: str
    severity_subset: str
    method_a: str
    method_b: str
    n_pairs: int
    baseline_failures: int
    rescued: int
    harmed: int
    rescue_rate: float
    harm_rate: float
    baseline_failure_rate: float
    intervention_failure_rate: float
    mean_delta_iou: float


def rng_for(base_seed: int, *values: int) -> np.random.Generator:
    seed = base_seed
    for value in values:
        seed = (seed * 1664525 + value * 1013904223 + 17) % (2**32)
    return np.random.default_rng(seed)


def rectangle_mask(rect: tuple[int, int, int, int]) -> np.ndarray:
    gt = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    x0, y0, x1, y1 = rect
    gt[y0 : y1 + 1, x0 : x1 + 1] = True
    return gt


def clamp_rect(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    x0 = int(np.clip(x0, 0, IMAGE_SIZE - 2))
    y0 = int(np.clip(y0, 0, IMAGE_SIZE - 2))
    x1 = int(np.clip(x1, x0 + 1, IMAGE_SIZE - 1))
    y1 = int(np.clip(y1, y0 + 1, IMAGE_SIZE - 1))
    return x0, y0, x1, y1


def jitter_rect(rect: tuple[int, int, int, int], rng: np.random.Generator, amount: int) -> tuple[int, int, int, int]:
    offsets = rng.integers(-amount, amount + 1, size=4)
    return clamp_rect((rect[0] + offsets[0], rect[1] + offsets[1], rect[2] + offsets[2], rect[3] + offsets[3]))


def random_rect(rng: np.random.Generator, min_size: int = 42, max_size: int = 132) -> tuple[int, int, int, int]:
    width = int(rng.integers(min_size, max_size + 1))
    height = int(rng.integers(min_size, max_size + 1))
    x0 = int(rng.integers(18, IMAGE_SIZE - width - 18))
    y0 = int(rng.integers(18, IMAGE_SIZE - height - 18))
    return x0, y0, x0 + width, y0 + height


def random_point_in_mask(mask: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    ys, xs = np.where(mask)
    idx = int(rng.integers(0, len(xs)))
    return int(xs[idx]), int(ys[idx])


def low_contrast_scene(delta: int, seed: int, base_seed: int) -> tuple[Image.Image, np.ndarray, dict]:
    rng = rng_for(base_seed, 1, int(delta), int(seed))
    rect = random_rect(rng)
    gt = rectangle_mask(rect)
    background = int(rng.integers(95, 166))
    sign = -1 if rng.random() < 0.5 else 1
    foreground = int(np.clip(background + sign * delta, 0, 255))
    sigma = float(rng.uniform(2.0, 8.0))
    arr = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), background, dtype=np.float32)
    arr[gt] = foreground
    arr += rng.normal(0.0, sigma, size=arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return image, gt, {"rect": rect, "point": random_point_in_mask(gt, rng)}


def motion_blur(arr: np.ndarray, kernel: int, axis: int) -> np.ndarray:
    if kernel <= 1:
        return arr
    pad = kernel // 2
    if axis == 0:
        padded = np.pad(arr, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        out = np.zeros_like(arr, dtype=np.float32)
        for offset in range(kernel):
            out += padded[offset : offset + arr.shape[0], :, :]
    else:
        padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
        out = np.zeros_like(arr, dtype=np.float32)
        for offset in range(kernel):
            out += padded[:, offset : offset + arr.shape[1], :]
    return out / kernel


def motion_scene(kernel: int, seed: int, base_seed: int) -> tuple[Image.Image, np.ndarray, dict]:
    rng = rng_for(base_seed, 2, int(kernel), int(seed))
    rect = random_rect(rng, min_size=42, max_size=118)
    gt = rectangle_mask(rect)
    bg = int(rng.integers(205, 240))
    fg = int(rng.integers(25, 70))
    arr = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), bg, dtype=np.float32)
    arr[gt] = fg
    axis = int(rng.integers(0, 2))
    arr = motion_blur(arr, kernel, axis=axis)
    arr += rng.normal(0, 1.5, size=arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    jittered = jitter_rect(rect, rng, amount=max(2, kernel // 4))
    return image, gt, {
        "rect": rect,
        "jittered_rect": jittered,
        "point": random_point_in_mask(gt, rng),
    }


def line_mask(points: list[tuple[int, int]], width: int) -> np.ndarray:
    mask_image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(mask_image)
    draw.line(points, fill=255, width=width)
    return np.asarray(mask_image) > 0


def thin_scene(width: int, seed: int, base_seed: int) -> tuple[Image.Image, np.ndarray, np.ndarray, dict]:
    rng = rng_for(base_seed, 3, int(width), int(seed))
    cx = float(rng.uniform(75, 181))
    cy = float(rng.uniform(75, 181))
    length = float(rng.uniform(95, 170))
    angle = float(rng.uniform(0, np.pi))
    curvature = float(rng.uniform(-18, 18))
    dx = math.cos(angle)
    dy = math.sin(angle)
    px = -dy
    py = dx
    p0 = (int(cx - dx * length / 2), int(cy - dy * length / 2))
    p1 = (int(cx + px * curvature), int(cy + py * curvature))
    p2 = (int(cx + dx * length / 2), int(cy + dy * length / 2))
    points = [p0, p1, p2]
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.line(points, fill=(30, 30, 30), width=width, joint="curve")
    gt = line_mask(points, width)
    centerline = line_mask(points, 1)
    ys, xs = np.where(gt)
    rect = clamp_rect((int(xs.min()) - 12, int(ys.min()) - 12, int(xs.max()) + 12, int(ys.max()) + 12))
    return image, gt, centerline, {
        "rect": rect,
        "centerline": centerline,
        "point": random_point_in_mask(gt, rng),
        "positive_points": [],
        "negative_points": [],
    }


def thin_prompt_meta(base_meta: dict, gt: np.ndarray, rng: np.random.Generator, method: str) -> dict:
    meta = dict(base_meta)
    if method == "point":
        meta["point"] = random_point_in_mask(gt, rng)
    elif method == "box":
        amount = int(rng.choice([0, 3, 6]))
        meta["rect"] = jitter_rect(base_meta["rect"], rng, amount)
    elif method == "multi_point":
        positives = [random_point_in_mask(gt, rng) for _ in range(3)]
        rect = base_meta["rect"]
        negatives: list[tuple[int, int]] = []
        for _ in range(4):
            side = int(rng.integers(0, 4))
            if side == 0:
                p = (int(rng.integers(rect[0], rect[2] + 1)), max(0, rect[1] - int(rng.integers(4, 15))))
            elif side == 1:
                p = (int(rng.integers(rect[0], rect[2] + 1)), min(IMAGE_SIZE - 1, rect[3] + int(rng.integers(4, 15))))
            elif side == 2:
                p = (max(0, rect[0] - int(rng.integers(4, 15))), int(rng.integers(rect[1], rect[3] + 1)))
            else:
                p = (min(IMAGE_SIZE - 1, rect[2] + int(rng.integers(4, 15))), int(rng.integers(rect[1], rect[3] + 1)))
            negatives.append(p)
        meta["positive_points"] = positives
        meta["negative_points"] = negatives
    return meta


def centerline_recall(pred: np.ndarray, centerline: np.ndarray | None) -> float:
    if centerline is None or centerline.sum() == 0:
        return float("nan")
    return float(np.logical_and(pred.astype(bool), centerline.astype(bool)).sum() / centerline.sum())


def safe_nanmean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan")
    return float(np.mean(arr))


def metric_row(
    experiment: str,
    severity: float,
    severity_label: str,
    seed: int,
    variant: int,
    method: str,
    pred: np.ndarray,
    score: float,
    gt: np.ndarray,
    centerline: np.ndarray | None = None,
) -> BenchmarkRow:
    iou, boundary_f1, precision, recall, fp_area, fn_area, pred_area, gt_area, area_ratio = mask_metrics(pred, gt)
    return BenchmarkRow(
        experiment=experiment,
        severity=severity,
        severity_label=severity_label,
        seed=seed,
        variant=variant,
        method=method,
        iou=iou,
        boundary_f1=boundary_f1,
        precision=precision,
        recall=recall,
        fp_area=fp_area,
        fn_area=fn_area,
        pred_area=pred_area,
        gt_area=gt_area,
        area_ratio=area_ratio,
        centerline_recall=centerline_recall(pred, centerline),
        model_score=score,
        practical_failure=int(iou < FAILURE_THRESHOLD),
        catastrophic_failure=int(iou < CATASTROPHIC_THRESHOLD),
    )


def run_prediction(runner: SamRunner, image: Image.Image, method: str, meta: dict):
    if method in {"point", "box", "multi_point"}:
        return runner.predict(image, method, meta)
    if method == "box_contrast_x3":
        return runner.predict(ImageEnhance.Contrast(image).enhance(3.0), "box", meta)
    if method == "box_contrast_x6":
        return runner.predict(ImageEnhance.Contrast(image).enhance(6.0), "box", meta)
    if method == "box_exact":
        exact_meta = dict(meta)
        exact_meta["rect"] = meta["rect"]
        return runner.predict(image, "box", exact_meta)
    if method == "box_jittered":
        jitter_meta = dict(meta)
        jitter_meta["rect"] = meta["jittered_rect"]
        return runner.predict(image, "box", jitter_meta)
    raise ValueError(f"Unknown method: {method}")


def write_csv(rows: Iterable[object], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def append_csv_row(row: object, path: Path) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(row).keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(asdict(row))


def parse_value(value: str, target_type):
    if target_type is int:
        return int(value)
    if target_type is float:
        return float(value)
    return value


def read_benchmark_rows(path: Path) -> list[BenchmarkRow]:
    if not path.exists():
        return []
    field_types = get_type_hints(BenchmarkRow)
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(BenchmarkRow(**{key: parse_value(value, field_types[key]) for key, value in raw.items()}))
    return rows


def row_key(row: BenchmarkRow) -> tuple[str, float, int, int, str]:
    return row.experiment, row.severity, row.seed, row.variant, row.method


def bootstrap_ci(values: list[float], rng: np.random.Generator, resamples: int = 2000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    samples = rng.choice(arr, size=(resamples, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def aggregate_scene_means(rows: list[BenchmarkRow]) -> list[BenchmarkRow]:
    """Average prompt variants so each seed contributes once per method."""
    grouped: dict[tuple[str, float, str, int, str], list[BenchmarkRow]] = {}
    for row in rows:
        key = (row.experiment, row.severity, row.severity_label, row.seed, row.method)
        grouped.setdefault(key, []).append(row)
    output = []
    for (experiment, severity, severity_label, seed, method), values in grouped.items():
        n = len(values)
        output.append(
            BenchmarkRow(
                experiment=experiment,
                severity=severity,
                severity_label=severity_label,
                seed=seed,
                variant=-1,
                method=method,
                iou=float(np.mean([v.iou for v in values])),
                boundary_f1=float(np.mean([v.boundary_f1 for v in values])),
                precision=float(np.mean([v.precision for v in values])),
                recall=float(np.mean([v.recall for v in values])),
                fp_area=int(round(np.mean([v.fp_area for v in values]))),
                fn_area=int(round(np.mean([v.fn_area for v in values]))),
                pred_area=int(round(np.mean([v.pred_area for v in values]))),
                gt_area=int(round(np.mean([v.gt_area for v in values]))),
                area_ratio=float(np.mean([v.area_ratio for v in values])),
                centerline_recall=safe_nanmean(v.centerline_recall for v in values),
                model_score=float(np.mean([v.model_score for v in values])),
                practical_failure=int(np.mean([v.practical_failure for v in values]) >= 0.5),
                catastrophic_failure=int(np.mean([v.catastrophic_failure for v in values]) >= 0.5),
            )
        )
    return output


def make_summary(rows: list[BenchmarkRow], base_seed: int) -> list[SummaryRow]:
    scene_rows = aggregate_scene_means(rows)
    grouped: dict[tuple[str, float, str, str], list[BenchmarkRow]] = {}
    for row in scene_rows:
        grouped.setdefault((row.experiment, row.severity, row.severity_label, row.method), []).append(row)
    rng = np.random.default_rng(base_seed + 999)
    summaries = []
    for (experiment, severity, severity_label, method), values in sorted(grouped.items()):
        ious = [v.iou for v in values]
        fail = sum(v.practical_failure for v in values)
        cat = sum(v.catastrophic_failure for v in values)
        ci_low, ci_high = bootstrap_ci(ious, rng)
        fail_low, fail_high = wilson_ci(fail, len(values))
        summaries.append(
            SummaryRow(
                experiment=experiment,
                severity=severity,
                severity_label=severity_label,
                method=method,
                n=len(values),
                mean_iou=float(np.mean(ious)),
                ci95_low=ci_low,
                ci95_high=ci_high,
                median_iou=float(np.median(ious)),
                iqr_low=float(np.percentile(ious, 25)),
                iqr_high=float(np.percentile(ious, 75)),
                mean_boundary_f1=float(np.mean([v.boundary_f1 for v in values])),
                mean_centerline_recall=safe_nanmean(v.centerline_recall for v in values),
                mean_area_ratio=float(np.mean([v.area_ratio for v in values])),
                failure_rate=float(fail / len(values)),
                failure_ci95_low=fail_low,
                failure_ci95_high=fail_high,
                catastrophic_rate=float(cat / len(values)),
            )
        )
    return summaries


def paired_delta(
    rows: list[BenchmarkRow],
    experiment: str,
    severity_filter,
    method_a: str,
    method_b: str,
    label: str,
    base_seed: int,
) -> PairedRow:
    scene_rows = aggregate_scene_means(rows)
    by_key = {
        (row.severity, row.seed, row.method): row
        for row in scene_rows
        if row.experiment == experiment and severity_filter(row.severity)
    }
    deltas = []
    fail_a = []
    fail_b = []
    keys = sorted({(severity, seed) for (severity, seed, method) in by_key if method == method_a})
    for severity, seed in keys:
        a = by_key.get((severity, seed, method_a))
        b = by_key.get((severity, seed, method_b))
        if a is None or b is None:
            continue
        deltas.append(b.iou - a.iou)
        fail_a.append(a.practical_failure)
        fail_b.append(b.practical_failure)
    rng = np.random.default_rng(base_seed + abs(hash(label)) % 100000)
    ci_low, ci_high = bootstrap_ci(deltas, rng)
    sd = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan")
    dz = float(np.mean(deltas) / sd) if sd and not math.isnan(sd) else float("nan")
    risk_a = float(np.mean(fail_a)) if fail_a else float("nan")
    risk_b = float(np.mean(fail_b)) if fail_b else float("nan")
    return PairedRow(
        comparison=label,
        experiment=experiment,
        severity_subset="predefined hard subset",
        method_a=method_a,
        method_b=method_b,
        n_pairs=len(deltas),
        mean_delta_iou=float(np.mean(deltas)) if deltas else float("nan"),
        ci95_low=ci_low,
        ci95_high=ci_high,
        median_delta_iou=float(np.median(deltas)) if deltas else float("nan"),
        dz=dz,
        failure_risk_difference=risk_b - risk_a,
        failure_risk_ratio=(risk_b / risk_a) if risk_a else float("inf") if risk_b else 0.0,
    )


def make_paired(rows: list[BenchmarkRow], base_seed: int) -> list[PairedRow]:
    return [
        paired_delta(
            rows,
            "low_contrast",
            lambda s: s <= 3,
            "box",
            "box_contrast_x6",
            "Low contrast: contrast+box vs box",
            base_seed,
        ),
        paired_delta(
            rows,
            "motion_blur",
            lambda s: s >= 31,
            "point",
            "box_exact",
            "Motion blur: exact box vs point",
            base_seed,
        ),
        paired_delta(
            rows,
            "motion_blur",
            lambda s: s >= 31,
            "point",
            "box_jittered",
            "Motion blur: jittered box vs point",
            base_seed,
        ),
        paired_delta(
            rows,
            "thin_structure",
            lambda s: s <= 5,
            "box",
            "point",
            "Thin structure: point vs box",
            base_seed,
        ),
        paired_delta(
            rows,
            "thin_structure",
            lambda s: s <= 5,
            "point",
            "multi_point",
            "Thin structure: multi-point vs point",
            base_seed,
        ),
    ]


def make_sensitivity(rows: list[BenchmarkRow]) -> list[SensitivityRow]:
    grouped: dict[tuple[str, float, str, int, str], list[BenchmarkRow]] = {}
    for row in rows:
        grouped.setdefault((row.experiment, row.severity, row.severity_label, row.seed, row.method), []).append(row)
    output = []
    for (experiment, severity, severity_label, seed, method), values in sorted(grouped.items()):
        if len(values) < 2:
            continue
        ious = np.asarray([v.iou for v in values])
        output.append(
            SensitivityRow(
                experiment=experiment,
                severity=severity,
                severity_label=severity_label,
                seed=seed,
                method=method,
                n_variants=len(values),
                mean_iou=float(np.mean(ious)),
                sd_iou=float(np.std(ious, ddof=1)) if len(ious) > 1 else 0.0,
                best_iou=float(np.max(ious)),
                worst_iou=float(np.min(ious)),
                best_worst_gap=float(np.max(ious) - np.min(ious)),
                prompt_failure_rate=float(np.mean(ious < FAILURE_THRESHOLD)),
            )
        )
    return output


def rescue_pair(
    rows: list[BenchmarkRow],
    experiment: str,
    severity_filter,
    method_a: str,
    method_b: str,
    label: str,
) -> RescueRow:
    scene_rows = aggregate_scene_means(rows)
    by_key = {
        (row.severity, row.seed, row.method): row
        for row in scene_rows
        if row.experiment == experiment and severity_filter(row.severity)
    }
    keys = sorted({(severity, seed) for (severity, seed, method) in by_key if method == method_a})
    paired = []
    for severity, seed in keys:
        a = by_key.get((severity, seed, method_a))
        b = by_key.get((severity, seed, method_b))
        if a is not None and b is not None:
            paired.append((a, b))

    baseline_failures = sum(a.practical_failure for a, _ in paired)
    nonfailures = len(paired) - baseline_failures
    rescued = sum(a.practical_failure and not b.practical_failure for a, b in paired)
    harmed = sum((not a.practical_failure) and b.practical_failure for a, b in paired)
    deltas = [b.iou - a.iou for a, b in paired]
    return RescueRow(
        comparison=label,
        experiment=experiment,
        severity_subset="predefined hard subset",
        method_a=method_a,
        method_b=method_b,
        n_pairs=len(paired),
        baseline_failures=baseline_failures,
        rescued=rescued,
        harmed=harmed,
        rescue_rate=float(rescued / baseline_failures) if baseline_failures else float("nan"),
        harm_rate=float(harmed / nonfailures) if nonfailures else float("nan"),
        baseline_failure_rate=float(np.mean([a.practical_failure for a, _ in paired])) if paired else float("nan"),
        intervention_failure_rate=float(np.mean([b.practical_failure for _, b in paired])) if paired else float("nan"),
        mean_delta_iou=float(np.mean(deltas)) if deltas else float("nan"),
    )


def make_rescue_analysis(rows: list[BenchmarkRow]) -> list[RescueRow]:
    return [
        rescue_pair(
            rows,
            "low_contrast",
            lambda s: s <= 3,
            "point",
            "box",
            "Low contrast: point to box",
        ),
        rescue_pair(
            rows,
            "low_contrast",
            lambda s: s <= 3,
            "box",
            "box_contrast_x6",
            "Low contrast: box to contrast",
        ),
        rescue_pair(
            rows,
            "motion_blur",
            lambda s: s >= 31,
            "point",
            "box_exact",
            "Motion blur: point to temporal box",
        ),
        rescue_pair(
            rows,
            "motion_blur",
            lambda s: s >= 31,
            "point",
            "box_jittered",
            "Motion blur: point to jittered box",
        ),
        rescue_pair(
            rows,
            "thin_structure",
            lambda s: s <= 5,
            "box",
            "point",
            "Thin structure: box to point",
        ),
        rescue_pair(
            rows,
            "thin_structure",
            lambda s: s <= 5,
            "point",
            "multi_point",
            "Thin structure: point to multi-point",
        ),
    ]


METHOD_ORDER = {
    "point": 0,
    "box": 1,
    "box_exact": 1,
    "box_jittered": 2,
    "multi_point": 2,
    "box_contrast_x3": 2,
    "box_contrast_x6": 3,
}


def ordered_methods(methods: Iterable[str]) -> list[str]:
    return sorted(methods, key=lambda method: (METHOD_ORDER.get(method, 99), method))


def method_label(method: str) -> str:
    labels = {
        "box_contrast_x3": "Box + contrast x3",
        "box_contrast_x6": "Box + contrast x6",
        "box_exact": "Box",
        "box_jittered": "Jittered box",
    }
    return labels.get(method, display_label(method))


def plot_summary(summary: list[SummaryRow], out_dir: Path) -> None:
    for experiment, xlabel, filename, invert in [
        ("low_contrast", "RGB difference", "benchmark_low_contrast_iou.png", True),
        ("motion_blur", "Motion blur kernel", "benchmark_motion_blur_iou.png", False),
        ("thin_structure", "Line width (px)", "benchmark_thin_structure_iou.png", True),
    ]:
        rows = [row for row in summary if row.experiment == experiment]
        methods = ordered_methods({row.method for row in rows})
        fig, axis = plt.subplots(figsize=(3.35, 2.25))
        for color, method in zip([COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"]], methods):
            values = sorted([row for row in rows if row.method == method], key=lambda r: r.severity)
            x = np.asarray([row.severity for row in values])
            y = np.asarray([row.mean_iou for row in values])
            yerr = np.vstack([y - np.asarray([row.ci95_low for row in values]), np.asarray([row.ci95_high for row in values]) - y])
            axis.errorbar(
                x,
                y,
                yerr=yerr,
                marker="o",
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.35,
                capsize=2.0,
                label=method_label(method),
            )
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Mean IoU (95% CI)")
        axis.set_ylim(0, 1.05)
        if invert:
            axis.invert_xaxis()
        style_axis(axis)
        axis.legend(frameon=False, loc="lower left", handlelength=1.5, borderaxespad=0.2)
        fig.tight_layout()
        save_figure(fig, out_dir / filename)
        plt.close(fig)


def plot_paired(paired: list[PairedRow], out_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(3.7, 2.45))
    y = np.arange(len(paired))
    means = np.asarray([row.mean_delta_iou for row in paired])
    xerr = np.vstack([means - np.asarray([row.ci95_low for row in paired]), np.asarray([row.ci95_high for row in paired]) - means])
    axis.errorbar(means, y, xerr=xerr, fmt="o", color=COLORS["blue"], capsize=2.0)
    axis.axvline(0, color="#777777", linewidth=0.8)
    axis.set_yticks(y)
    axis.set_yticklabels([row.comparison.replace(": ", "\n") for row in paired])
    axis.set_xlabel("Paired ΔIoU (method B - A)")
    style_axis(axis)
    fig.tight_layout()
    save_figure(fig, out_dir / "benchmark_paired_delta_forest.png")
    plt.close(fig)


def plot_sensitivity(sensitivity: list[SensitivityRow], out_dir: Path) -> None:
    rows = [row for row in sensitivity if row.experiment == "thin_structure"]
    methods = ["point", "box", "multi_point"]
    data = [[row.best_worst_gap for row in rows if row.method == method] for method in methods]
    if not any(data):
        return
    fig, axis = plt.subplots(figsize=(3.2, 2.2))
    parts = axis.violinplot(data, showmeans=True, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor(COLORS["blue"])
        body.set_edgecolor("none")
        body.set_alpha(0.35)
    parts["cmeans"].set_color(COLORS["red"])
    axis.set_xticks(range(1, len(methods) + 1))
    axis.set_xticklabels([method_label(method) for method in methods])
    axis.set_ylabel("Best-worst IoU gap")
    axis.set_ylim(0, 1.05)
    style_axis(axis)
    fig.tight_layout()
    save_figure(fig, out_dir / "benchmark_prompt_sensitivity.png")
    plt.close(fig)


def plot_rescue(rescue: list[RescueRow], out_dir: Path) -> None:
    if not rescue:
        return
    fig, axis = plt.subplots(figsize=(3.85, 2.75))
    y = np.arange(len(rescue))
    rescue_rate = np.asarray([0.0 if math.isnan(row.rescue_rate) else row.rescue_rate for row in rescue])
    harm_rate = np.asarray([0.0 if math.isnan(row.harm_rate) else row.harm_rate for row in rescue])
    axis.barh(y, rescue_rate, color=COLORS["green"], height=0.58, label="Rescued failures")
    axis.barh(y, -harm_rate, color=COLORS["red"], height=0.58, label="New failures")
    axis.axvline(0, color="#222222", linewidth=0.7)
    axis.set_yticks(y)
    axis.set_yticklabels([row.comparison.replace(": ", "\n") for row in rescue])
    axis.set_xlabel("Rate among paired scenes")
    axis.set_xlim(-1.0, 1.0)
    style_axis(axis)
    axis.legend(frameon=False, loc="lower right", handlelength=1.2)
    fig.tight_layout()
    save_figure(fig, out_dir / "benchmark_rescue_rate.png")
    plt.close(fig)


def plot_failure_phase(summary: list[SummaryRow], out_dir: Path) -> None:
    specs = [
        (
            "low_contrast",
            "RGB difference",
            [80, 40, 15, 5, 3, 2],
            ["point", "box", "box_contrast_x3", "box_contrast_x6"],
            "benchmark_low_contrast_failure_phase.png",
        ),
        (
            "motion_blur",
            "Motion blur kernel",
            [1, 7, 15, 31, 51],
            ["point", "box_jittered", "box_exact"],
            "benchmark_motion_blur_failure_phase.png",
        ),
        (
            "thin_structure",
            "Line width (px)",
            [20, 10, 5, 2],
            ["box", "point", "multi_point"],
            "benchmark_thin_structure_failure_phase.png",
        ),
    ]
    lookup = {(row.experiment, row.severity, row.method): row.failure_rate for row in summary}
    for experiment, xlabel, severities, methods, filename in specs:
        data = np.asarray(
            [[lookup.get((experiment, float(severity), method), float("nan")) for severity in severities] for method in methods],
            dtype=float,
        )
        if np.isnan(data).all():
            continue
        fig, axis = plt.subplots(figsize=(3.55, 1.0 + 0.32 * len(methods)))
        image = axis.imshow(data, vmin=0, vmax=1, aspect="auto", cmap="viridis")
        axis.set_xticks(range(len(severities)))
        axis.set_xticklabels([str(severity) for severity in severities])
        axis.set_yticks(range(len(methods)))
        axis.set_yticklabels([method_label(method) for method in methods])
        axis.set_xlabel(xlabel)
        for i, method in enumerate(methods):
            for j, _ in enumerate(severities):
                value = data[i, j]
                if not math.isnan(value):
                    axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=5.5, color="white" if value < 0.45 else "black")
        style_axis(axis)
        cbar = fig.colorbar(image, ax=axis, fraction=0.045, pad=0.025)
        cbar.set_label("Practical failure rate")
        cbar.ax.tick_params(direction="in", length=2.5, width=0.6)
        fig.tight_layout()
        save_figure(fig, out_dir / filename)
        plt.close(fig)


def run_benchmark(
    args: argparse.Namespace,
    metrics_path: Path,
) -> tuple[list[BenchmarkRow], list[SummaryRow], list[PairedRow], list[SensitivityRow], list[RescueRow]]:
    device = choose_device()
    print(f"Loading {args.model_id} on {device}...", flush=True)
    runner = SamRunner(args.model_id, device)
    rows: list[BenchmarkRow] = read_benchmark_rows(metrics_path) if args.resume else []
    completed = {row_key(row) for row in rows}
    if rows:
        print(f"Resuming from {len(rows)} existing raw rows.", flush=True)
    new_rows = 0
    last_report = time.time()

    def record(row: BenchmarkRow) -> None:
        nonlocal new_rows, last_report
        key = row_key(row)
        if key in completed:
            return
        rows.append(row)
        completed.add(key)
        append_csv_row(row, metrics_path)
        new_rows += 1
        now = time.time()
        if new_rows % 50 == 0 or now - last_report > 60:
            print(f"  wrote {new_rows} new rows ({len(rows)} total)", flush=True)
            last_report = now

    low_deltas = [80, 40, 15, 5, 3, 2]
    motion_kernels = [1, 7, 15, 31, 51]
    thin_widths = [20, 10, 5, 2]

    print(f"Low contrast: n={args.n} per severity", flush=True)
    for delta in low_deltas:
        for seed in range(args.n):
            image, gt, meta = low_contrast_scene(delta, seed, args.seed)
            methods = ["point", "box", "box_contrast_x3", "box_contrast_x6"]
            for method in methods:
                key = ("low_contrast", float(delta), seed, 0, method)
                if key in completed:
                    continue
                pred = run_prediction(runner, image, method, meta)
                record(metric_row("low_contrast", float(delta), f"delta={delta}", seed, 0, method, pred.mask, pred.score, gt))

    print(f"Motion blur: n={args.n} per severity", flush=True)
    for kernel in motion_kernels:
        for seed in range(args.n):
            image, gt, meta = motion_scene(kernel, seed, args.seed)
            methods = ["point", "box_exact", "box_jittered"]
            for method in methods:
                key = ("motion_blur", float(kernel), seed, 0, method)
                if key in completed:
                    continue
                pred = run_prediction(runner, image, method, meta)
                record(metric_row("motion_blur", float(kernel), f"kernel={kernel}", seed, 0, method, pred.mask, pred.score, gt))

    print(f"Thin structures: n={args.n} per severity, variants={args.prompt_variants}", flush=True)
    for width in thin_widths:
        for seed in range(args.n):
            image, gt, centerline, base_meta = thin_scene(width, seed, args.seed)
            for method in ["point", "box", "multi_point"]:
                for variant in range(args.prompt_variants):
                    key = ("thin_structure", float(width), seed, variant, method)
                    if key in completed:
                        continue
                    rng = rng_for(args.seed, 30, int(width), seed, variant)
                    meta = thin_prompt_meta(base_meta, gt, rng, method)
                    pred = run_prediction(runner, image, method, meta)
                    record(
                        metric_row(
                            "thin_structure",
                            float(width),
                            f"width={width}",
                            seed,
                            variant,
                            method,
                            pred.mask,
                            pred.score,
                            gt,
                            centerline,
                        )
                    )

    summary = make_summary(rows, args.seed)
    paired = make_paired(rows, args.seed)
    sensitivity = make_sensitivity(rows)
    rescue = make_rescue_analysis(rows)
    return rows, summary, paired, sensitivity, rescue


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repeated SAM benchmark experiments.")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--n", type=int, default=30, help="Independent synthetic scenes per severity level.")
    parser.add_argument("--prompt-variants", type=int, default=5, help="Prompt variants per thin-structure scene.")
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--output-dir", default="outputs/benchmark")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing benchmark_metrics.csv in output-dir.")
    args = parser.parse_args()

    configure_matplotlib()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "benchmark_metrics.csv"
    if metrics_path.exists() and not args.resume:
        metrics_path.unlink()

    start = time.time()
    rows, summary, paired, sensitivity, rescue = run_benchmark(args, metrics_path)
    write_csv(summary, out_dir / "benchmark_summary.csv")
    write_csv(paired, out_dir / "paired_comparisons.csv")
    write_csv(sensitivity, out_dir / "prompt_sensitivity.csv")
    write_csv(rescue, out_dir / "rescue_analysis.csv")
    plot_summary(summary, fig_dir)
    plot_paired(paired, fig_dir)
    plot_sensitivity(sensitivity, fig_dir)
    plot_rescue(rescue, fig_dir)
    plot_failure_phase(summary, fig_dir)

    run_info = {
        "model_id": args.model_id,
        "n_per_severity": args.n,
        "prompt_variants": args.prompt_variants,
        "seed": args.seed,
        "failure_threshold": FAILURE_THRESHOLD,
        "catastrophic_threshold": CATASTROPHIC_THRESHOLD,
        "elapsed_seconds": round(time.time() - start, 3),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    (out_dir / "command.txt").write_text(
        f"python3 scripts/run_sam_benchmark.py --n {args.n} --prompt-variants {args.prompt_variants} --seed {args.seed} --output-dir {args.output_dir}{' --resume' if args.resume else ''}\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} raw rows to {out_dir / 'benchmark_metrics.csv'}", flush=True)
    print(f"Wrote summary and figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
