#!/usr/bin/env python3
"""Run controlled SAM failure-analysis experiments.

The experiments use synthetic images so that the ground-truth masks are known.
This makes the assignment evidence stronger than purely qualitative examples.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageEnhance
from transformers import SamModel, SamProcessor


MODEL_ID = "facebook/sam-vit-base"
IMAGE_SIZE = 256
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#4D4D4D",
}


def configure_matplotlib() -> None:
    """Use a compact, publication-oriented Matplotlib style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "axes.grid": False,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "legend.handletextpad": 0.4,
            "legend.borderpad": 0.2,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "lines.linewidth": 1.05,
            "lines.markersize": 3.2,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "figure.dpi": 180,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def style_axis(axis: plt.Axes, *, hide_top_right: bool = True) -> None:
    """Apply the shared no-grid, inward-tick figure treatment."""
    axis.grid(False)
    axis.tick_params(axis="both", which="major", direction="in", length=3.0, width=0.6, pad=2, top=False, right=False)
    axis.tick_params(axis="both", which="minor", direction="in", length=1.8, width=0.5, top=False, right=False)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#222222")
    if hide_top_right:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save a high-resolution PNG and vector PDF version."""
    fig.savefig(output_path, dpi=600)
    if output_path.suffix.lower() == ".png":
        fig.savefig(output_path.with_suffix(".pdf"))


def display_label(prompt: str, improvement: str = "none") -> str:
    prompt_labels = {
        "point": "Point",
        "box": "Box",
        "multi_point": "Multi-point",
    }
    improvement_labels = {
        "none": "",
        "contrast_x6": " + contrast",
        "temporal_prior_box": " + temporal box",
    }
    return f"{prompt_labels.get(prompt, prompt)}{improvement_labels.get(improvement, ' + ' + improvement)}"


@dataclass(frozen=True)
class Prediction:
    mask: np.ndarray
    score: float
    prompt: str


@dataclass(frozen=True)
class MetricRow:
    experiment: str
    condition: str
    prompt: str
    improvement: str
    iou: float
    boundary_f1: float
    precision: float
    recall: float
    fp_area: int
    fn_area: int
    pred_area: int
    gt_area: int
    area_ratio: float
    model_score: float


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tensor_to_device(value: torch.Tensor, device: str) -> torch.Tensor:
    if torch.is_floating_point(value):
        value = value.float()
    return value.to(device)


def ensure_dirs(root: Path) -> dict[str, Path]:
    paths = {
        "outputs": root / "outputs",
        "figures": root / "outputs" / "figures",
        "samples": root / "outputs" / "samples",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def erode(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    result = np.ones_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            result &= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return result


def dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    result = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return result


def boundary(mask: np.ndarray) -> np.ndarray:
    mask_bool = mask.astype(bool)
    return mask_bool & ~erode(mask_bool)


def boundary_f1_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_boundary = boundary(pred)
    gt_boundary = boundary(gt)
    pred_count = pred_boundary.sum()
    gt_count = gt_boundary.sum()
    if pred_count == 0 and gt_count == 0:
        return 1.0
    if pred_count == 0 or gt_count == 0:
        return 0.0
    gt_tolerance = dilate(gt_boundary)
    pred_tolerance = dilate(pred_boundary)
    precision = np.logical_and(pred_boundary, gt_tolerance).sum() / pred_count
    recall = np.logical_and(gt_boundary, pred_tolerance).sum() / gt_count
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def mask_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, int, int, int, int, float]:
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)
    intersection = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()
    pred_area = int(pred_bool.sum())
    gt_area = int(gt_bool.sum())
    fp_area = int(np.logical_and(pred_bool, ~gt_bool).sum())
    fn_area = int(np.logical_and(~pred_bool, gt_bool).sum())
    iou = float(intersection / union) if union else 0.0
    precision = float(intersection / pred_area) if pred_area else 0.0
    recall = float(intersection / gt_area) if gt_area else 0.0
    area_ratio = float(pred_area / gt_area) if gt_area else 0.0
    return iou, boundary_f1_score(pred_bool, gt_bool), precision, recall, fp_area, fn_area, pred_area, gt_area, area_ratio


def apply_horizontal_motion_blur(image: Image.Image, kernel: int) -> Image.Image:
    if kernel <= 1:
        return image
    width, height = image.size
    arr = np.asarray(image).astype(np.float32)
    pad = kernel // 2
    padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    for offset in range(kernel):
        out += padded[:, offset : offset + width, :]
    out /= kernel
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def make_rectangle_mask(rect: tuple[int, int, int, int]) -> np.ndarray:
    gt = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    x0, y0, x1, y1 = rect
    gt[y0 : y1 + 1, x0 : x1 + 1] = True
    return gt


def make_low_contrast_case(delta: int, contrast: float = 1.0) -> tuple[Image.Image, np.ndarray, dict]:
    rect = (68, 68, 188, 188)
    background = 128
    foreground = 128 - delta
    arr = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), background, dtype=np.int16)
    arr[rect[1] : rect[3] + 1, rect[0] : rect[2] + 1, :] = foreground
    rng = np.random.default_rng(123)
    arr += rng.normal(0, 3, arr.shape).astype(np.int16)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if contrast != 1.0:
        image = ImageEnhance.Contrast(image).enhance(contrast)
    return image, make_rectangle_mask(rect), {"rect": rect, "point": (128, 128)}


def make_motion_blur_case(kernel: int) -> tuple[Image.Image, np.ndarray, dict]:
    rect = (78, 86, 176, 174)
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (230, 230, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle(rect, fill=(40, 40, 40))
    image = apply_horizontal_motion_blur(image, kernel)
    return image, make_rectangle_mask(rect), {"rect": rect, "point": (128, 128)}


def make_thin_structure_case(width: int) -> tuple[Image.Image, np.ndarray, dict]:
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.line((42, 128, 214, 128), fill=(30, 30, 30), width=width)

    mask_image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    mask_draw = ImageDraw.Draw(mask_image)
    mask_draw.line((42, 128, 214, 128), fill=255, width=width)
    gt = np.asarray(mask_image) > 0
    return image, gt, {
        "rect": (35, 105, 221, 151),
        "point": (128, 128),
        "positive_points": [(48, 128), (88, 128), (128, 128), (168, 128), (208, 128)],
        "negative_points": [(48, 105), (128, 105), (208, 105), (48, 151), (128, 151), (208, 151)],
    }


class SamRunner:
    def __init__(self, model_id: str, device: str) -> None:
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id)
        self.device = device
        self.model.to(device).eval()

    def predict(self, image: Image.Image, prompt_kind: str, meta: dict) -> Prediction:
        if prompt_kind == "point":
            inputs = self.processor(image, input_points=[[[*meta["point"]]]], return_tensors="pt")
        elif prompt_kind == "box":
            inputs = self.processor(image, input_boxes=[[[*meta["rect"]]]], return_tensors="pt")
        elif prompt_kind == "multi_point":
            points = meta["positive_points"] + meta["negative_points"]
            labels = [1] * len(meta["positive_points"]) + [0] * len(meta["negative_points"])
            inputs = self.processor(image, input_points=[points], input_labels=[labels], return_tensors="pt")
        else:
            raise ValueError(f"unknown prompt kind: {prompt_kind}")

        model_inputs = {}
        for key, value in inputs.items():
            if key in ("original_sizes", "reshaped_input_sizes"):
                continue
            if hasattr(value, "to"):
                model_inputs[key] = tensor_to_device(value, self.device)
            else:
                model_inputs[key] = value

        with torch.no_grad():
            outputs = self.model(**model_inputs)

        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
        )[0][0]
        scores = outputs.iou_scores.detach().cpu()[0, 0]
        best_index = int(torch.argmax(scores).item())
        return Prediction(mask=masks[best_index].numpy().astype(bool), score=float(scores[best_index]), prompt=prompt_kind)


def overlay_mask(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    arr = np.asarray(image).astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    arr[mask.astype(bool)] = arr[mask.astype(bool)] * 0.45 + tint * 0.55
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def error_map(gt: np.ndarray, pred: np.ndarray) -> Image.Image:
    out = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8) + 245
    gt_bool = gt.astype(bool)
    pred_bool = pred.astype(bool)
    out[np.logical_and(gt_bool, pred_bool)] = (60, 170, 85)
    out[np.logical_and(~gt_bool, pred_bool)] = (220, 70, 60)
    out[np.logical_and(gt_bool, ~pred_bool)] = (55, 100, 215)
    return Image.fromarray(out)


def save_panel(
    title: str,
    columns: list[tuple[str, Image.Image]],
    output_path: Path,
) -> None:
    _ = title
    fig, axes = plt.subplots(1, len(columns), figsize=(7.1, 1.65))
    if len(columns) == 1:
        axes = [axes]
    panel_labels = "abcdefghijklmnopqrstuvwxyz"
    for index, (axis, (label, image)) in enumerate(zip(axes, columns)):
        axis.imshow(image)
        axis.set_title(label, pad=2)
        axis.text(
            0.015,
            0.98,
            panel_labels[index],
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 0.8},
        )
        axis.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.02, top=0.86, wspace=0.08)
    save_figure(fig, output_path)
    plt.close(fig)


def run_low_contrast(runner: SamRunner, paths: dict[str, Path]) -> list[MetricRow]:
    rows: list[MetricRow] = []
    deltas = [80, 40, 15, 5, 3, 2]
    for delta in deltas:
        image, gt, meta = make_low_contrast_case(delta)
        for prompt in ["point", "box"]:
            prediction = runner.predict(image, prompt, meta)
            rows.append(metric_row("low_contrast", f"delta={delta}", prompt, "none", prediction, gt))

        enhanced, enhanced_gt, enhanced_meta = make_low_contrast_case(delta, contrast=6.0)
        prediction = runner.predict(enhanced, "box", enhanced_meta)
        rows.append(metric_row("low_contrast", f"delta={delta}", "box", "contrast_x6", prediction, enhanced_gt))

    hard_image, hard_gt, hard_meta = make_low_contrast_case(2)
    hard_point = runner.predict(hard_image, "point", hard_meta)
    hard_box = runner.predict(hard_image, "box", hard_meta)
    enhanced_image, _, enhanced_meta = make_low_contrast_case(2, contrast=6.0)
    hard_enhanced = runner.predict(enhanced_image, "box", enhanced_meta)
    save_panel(
        "Low contrast failure and improvement",
        [
            ("input delta=2", hard_image),
            ("Ground truth", overlay_mask(hard_image, hard_gt, (45, 160, 85))),
            ("Point", overlay_mask(hard_image, hard_point.mask, (220, 70, 60))),
            ("Box", overlay_mask(hard_image, hard_box.mask, (220, 140, 50))),
            ("Contrast + box", overlay_mask(enhanced_image, hard_enhanced.mask, (45, 95, 220))),
            ("Error map", error_map(hard_gt, hard_enhanced.mask)),
        ],
        paths["figures"] / "low_contrast_panel.png",
    )
    return rows


def run_motion_blur(runner: SamRunner, paths: dict[str, Path]) -> list[MetricRow]:
    rows: list[MetricRow] = []
    kernels = [1, 7, 15, 31, 51]
    for kernel in kernels:
        image, gt, meta = make_motion_blur_case(kernel)
        point_prediction = runner.predict(image, "point", meta)
        box_prediction = runner.predict(image, "box", meta)
        rows.append(metric_row("motion_blur", f"kernel={kernel}", "point", "none", point_prediction, gt))
        rows.append(metric_row("motion_blur", f"kernel={kernel}", "box", "temporal_prior_box", box_prediction, gt))

    hard_image, hard_gt, hard_meta = make_motion_blur_case(51)
    point_prediction = runner.predict(hard_image, "point", hard_meta)
    box_prediction = runner.predict(hard_image, "box", hard_meta)
    previous_frame, _, _ = make_motion_blur_case(1)
    save_panel(
        "Motion blur failure and temporal-prior prompt",
        [
            ("Previous frame", previous_frame),
            ("Blurred input", hard_image),
            ("Ground truth", overlay_mask(hard_image, hard_gt, (45, 160, 85))),
            ("Point", overlay_mask(hard_image, point_prediction.mask, (220, 70, 60))),
            ("Temporal box", overlay_mask(hard_image, box_prediction.mask, (45, 95, 220))),
            ("Error map", error_map(hard_gt, box_prediction.mask)),
        ],
        paths["figures"] / "motion_blur_panel.png",
    )
    return rows


def run_thin_structure(runner: SamRunner, paths: dict[str, Path]) -> list[MetricRow]:
    rows: list[MetricRow] = []
    widths = [20, 10, 5, 2]
    for width in widths:
        image, gt, meta = make_thin_structure_case(width)
        for prompt in ["box", "point", "multi_point"]:
            prediction = runner.predict(image, prompt, meta)
            rows.append(metric_row("thin_structure", f"width={width}", prompt, "none", prediction, gt))

    image, gt, meta = make_thin_structure_case(2)
    box_prediction = runner.predict(image, "box", meta)
    point_prediction = runner.predict(image, "point", meta)
    multi_prediction = runner.predict(image, "multi_point", meta)
    save_panel(
        "Thin-structure prompt sensitivity",
        [
            ("Input", image),
            ("Ground truth", overlay_mask(image, gt, (45, 160, 85))),
            ("Box", overlay_mask(image, box_prediction.mask, (220, 140, 50))),
            ("Point", overlay_mask(image, point_prediction.mask, (45, 95, 220))),
            ("Multi-point", overlay_mask(image, multi_prediction.mask, (220, 70, 60))),
        ],
        paths["figures"] / "thin_structure_panel.png",
    )
    return rows


def metric_row(
    experiment: str,
    condition: str,
    prompt: str,
    improvement: str,
    prediction: Prediction,
    gt: np.ndarray,
) -> MetricRow:
    iou, boundary_f1, precision, recall, fp_area, fn_area, pred_area, gt_area, area_ratio = mask_metrics(prediction.mask, gt)
    return MetricRow(
        experiment=experiment,
        condition=condition,
        prompt=prompt,
        improvement=improvement,
        iou=iou,
        boundary_f1=boundary_f1,
        precision=precision,
        recall=recall,
        fp_area=fp_area,
        fn_area=fn_area,
        pred_area=pred_area,
        gt_area=gt_area,
        area_ratio=area_ratio,
        model_score=prediction.score,
    )


def write_metrics(rows: Iterable[MetricRow], output_path: Path) -> None:
    rows = list(rows)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MetricRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def condition_value(condition: str) -> int:
    return int(condition.split("=")[1])


def plot_metrics(rows: list[MetricRow], paths: dict[str, Path]) -> None:
    plot_experiment(
        rows,
        "low_contrast",
        "RGB difference",
        "low_contrast_iou.png",
        lambda row: condition_value(row.condition),
        invert_x=True,
        output_dir=paths["figures"],
    )
    plot_experiment(
        rows,
        "motion_blur",
        "Motion blur kernel",
        "motion_blur_iou.png",
        lambda row: condition_value(row.condition),
        invert_x=False,
        output_dir=paths["figures"],
    )
    plot_experiment(
        rows,
        "thin_structure",
        "Line width (px)",
        "thin_structure_iou.png",
        lambda row: condition_value(row.condition),
        invert_x=True,
        output_dir=paths["figures"],
    )


def plot_experiment(
    all_rows: list[MetricRow],
    experiment: str,
    xlabel: str,
    filename: str,
    x_getter: Callable[[MetricRow], int],
    invert_x: bool,
    output_dir: Path,
) -> None:
    rows = [row for row in all_rows if row.experiment == experiment]
    series: dict[tuple[str, str], list[MetricRow]] = {}
    for row in rows:
        key = (row.prompt, row.improvement)
        series.setdefault(key, []).append(row)

    fig, axis = plt.subplots(figsize=(3.35, 2.25))
    color_cycle = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"], COLORS["gray"]]
    for color, (key, values) in zip(color_cycle, sorted(series.items())):
        values = sorted(values, key=x_getter)
        label = display_label(key[0], key[1])
        axis.plot(
            [x_getter(row) for row in values],
            [row.iou for row in values],
            marker="o",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.35,
            label=label,
        )
    axis.set_xlabel(xlabel)
    axis.set_ylabel("IoU")
    axis.set_ylim(0, 1.05)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if invert_x:
        axis.invert_xaxis()
    style_axis(axis)
    axis.legend(frameon=False, loc="lower left", handlelength=1.8, borderaxespad=0.2)
    fig.tight_layout()
    save_figure(fig, output_dir / filename)
    plt.close(fig)


def write_run_info(root: Path, model_id: str, device: str, elapsed: float) -> None:
    info = {
        "model_id": model_id,
        "device": device,
        "elapsed_seconds": round(elapsed, 3),
        "random_seed": 123,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = "unknown"
    (root / "outputs" / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAM synthetic failure-analysis experiments.")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--output-root", default=".")
    args = parser.parse_args()

    configure_matplotlib()
    root = Path(args.output_root)
    paths = ensure_dirs(root)
    device = choose_device()
    start = time.time()
    print(f"Loading {args.model_id} on {device}...")
    runner = SamRunner(args.model_id, device)

    rows: list[MetricRow] = []
    print("Running low-contrast experiments...")
    rows.extend(run_low_contrast(runner, paths))
    print("Running motion-blur experiments...")
    rows.extend(run_motion_blur(runner, paths))
    print("Running thin-structure experiments...")
    rows.extend(run_thin_structure(runner, paths))

    write_metrics(rows, paths["outputs"] / "metrics.csv")
    plot_metrics(rows, paths)
    write_run_info(root, args.model_id, device, time.time() - start)
    (paths["outputs"] / "command.txt").write_text(
        "python3 scripts/run_sam_experiments.py\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} metric rows to {paths['outputs'] / 'metrics.csv'}")
    print(f"Wrote figures to {paths['figures']}")


if __name__ == "__main__":
    main()
