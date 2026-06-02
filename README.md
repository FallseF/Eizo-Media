# Visual Media Assignment: SAM Nanofiber Mesh Failure Analysis

This repository contains a reproducible experiment scaffold for the Visual Media report assignment.

## Topic

- Paper: Segment Anything
- Venue: IEEE/CVF International Conference on Computer Vision (ICCV), 2023, main proceedings
- Model used in experiments: `facebook/sam-vit-base`
- Task focus: promptable segmentation failure analysis, with nanofiber mesh morphology measurement as the realistic hard case

Official references:

- Paper page: https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html
- Official implementation: https://github.com/facebookresearch/segment-anything
- Hugging Face SAM docs: https://huggingface.co/docs/transformers/model_doc/sam

## Windows RTX Handoff

Use `WINDOWS_HANDOFF.md` to continue the full benchmark on the Windows machine with the RTX 5070 Ti. The final CUDA benchmark should be written to `outputs/benchmark_cuda/` and kept separate from the partial Mac/MPS output.

For more ambitious RTX-only experiments, see `RTX_EXPERIMENT_PLAN.md`.

## Strict Framing

The assignment is not satisfied by only running SAM. The report must show:

- at least two experimentally demonstrated failure conditions,
- why the model breaks under those conditions,
- at least one implemented improvement,
- before/after comparison with visual and quantitative evidence,
- reproducible source code and an AI usage log.

This repository therefore uses synthetic inputs with known ground-truth masks. That makes IoU, precision, recall, failure rate, centerline quality, and morphology-measurement error measurable without copyrighted data or subjective annotation.

The strongest framing is:

> Can promptable segmentation recover reliable morphology measurements in dense nanofiber meshes?

Do not claim that this project solves nanofiber counting. In dense 2-D mesh images, an individual fiber can be ambiguous because of crossings, overlap, occlusion, and crop boundaries. The safer measurable targets are fiber radius distribution, skeleton length per area, line-density error, junction-related radius bias, and prompt/method failure conditions.

## Experiment Layers

There are three experiment layers.

### 1. Representative Figure Script

`scripts/run_sam_experiments.py` generates representative cases and publication-style figure panels. Use this for report figures that explain the failure modes visually.

It evaluates three controlled conditions:

1. Low contrast / background assimilation
   - Failure: object boundary becomes visually ambiguous.
   - Improvement: contrast enhancement before box-prompt segmentation.
2. Thin structures / prompt sensitivity
   - Failure: some prompt forms over-expand or under-cover narrow structures.
   - Important caveat: this is not evidence that SAM always fails on thin structures; it is evidence that prompt choice matters.
3. Motion blur / video-like degradation
   - Supplemental evidence: a single point prompt becomes unstable as blur increases.
   - Improvement: a temporal-prior style box prompt derived from a clear previous frame.

### 2. Repeated Benchmark Script

`scripts/run_sam_benchmark.py` is the stricter, review-oriented benchmark. It treats each synthetic scene seed as an independent sample and evaluates all methods on the same scene for paired comparisons.

It reports:

- raw seed-level metrics,
- mean IoU with bootstrap 95% confidence intervals,
- median and IQR,
- practical failure rate with Wilson 95% confidence intervals,
- predefined paired Delta IoU comparisons,
- prompt sensitivity statistics for thin structures,
- rescue analysis showing which baseline failures are recovered by input-side interventions,
- failure phase diagrams with degradation severity and intervention type.

### 3. Nanofiber Mesh Morphology Benchmark

`scripts/run_nanofiber_mesh_benchmark.py` adds the more distinctive application case. It generates synthetic nanofiber-like mesh crops with known foreground masks, centerlines, radii, and generated fiber counts. It then compares classical image-processing baselines and, optionally, a SAM full-box mask.

The point is not to declare that SAM counts fibers. It asks whether a segmentation mask is reliable enough for morphology measurements.

It reports:

- mask IoU and boundary F1,
- centerline recall and a simple centerline F1,
- radius mean absolute error in pixels,
- non-junction radius error and junction radius bias,
- line-density error,
- connected-component count error as a warning against treating components as true fiber counts,
- measurement failure rate.

## Setup

```bash
python3 -m pip install --user -r requirements.txt
```

## Run

Representative figures:

```bash
python3 scripts/run_sam_experiments.py
```

Repeated benchmark smoke test:

```bash
python3 scripts/run_sam_benchmark.py --n 2 --prompt-variants 2 --output-dir outputs/benchmark_smoke
```

Nanofiber mesh morphology smoke test:

```bash
python3 scripts/run_nanofiber_mesh_benchmark.py --n 1 --densities 8 18 --radii 2 4 --output-dir outputs/nanofiber_smoke
```

Optional nanofiber run with a SAM baseline:

```bash
python3 scripts/run_nanofiber_mesh_benchmark.py --n 5 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_mesh --include-sam
```

Recommended full synthetic benchmark for the final report:

```bash
python3 scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark
python3 scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_mesh
```

Representative outputs are written to:

- `outputs/metrics.csv`
- `outputs/run_info.json`
- `outputs/command.txt`
- `outputs/figures/*.png`
- `outputs/figures/*.pdf`

The first run downloads the model from Hugging Face. Subsequent runs should use the local cache.

Use the PDF figures for the final report when possible. PNG files are exported at high resolution for preview and Markdown use.

Benchmark outputs are written under the selected output directory:

- `benchmark_metrics.csv`: raw seed-level measurements.
- `benchmark_summary.csv`: mean, CI, median, IQR, failure rates.
- `paired_comparisons.csv`: predefined paired effect-size comparisons.
- `prompt_sensitivity.csv`: best-worst prompt gaps and within-scene variation.
- `rescue_analysis.csv`: rescue and harm rates for paired input-side interventions.
- `figures/*.pdf`: aggregate figures with confidence intervals.

Nanofiber benchmark outputs are written under the selected output directory:

- `nanofiber_metrics.csv`: raw crop-level measurement rows.
- `nanofiber_summary.csv`: condition-level averages.
- `run_info.json`: configuration and execution environment.
- `figures/*.pdf`: radius-error, centerline, failure-rate, and representative-panel figures.

## Current Review Status

This is a working experimental scaffold, not yet a final submission. Strict review status:

- Strong: the script is reproducible and produces quantitative evidence.
- Strong: low-contrast failure has a clear before/after improvement.
- Strong: motion blur has a video-media connection and a temporal-prior prompt comparison.
- Stronger after pivot: nanofiber meshes connect SAM failure analysis to a concrete morphology-measurement task.
- Risky: thin-structure results must be framed as prompt sensitivity, not as a universal SAM limitation.
- Risky: do not treat connected-component counts as true nanofiber counts.
- Risky: synthetic evaluation is controlled but weak for broad real-world claims.
- Improved: `data/real_nanofiber_sem/` now adds a SEM-only qualitative stress subset for external-validity checks.
- Improved: the repeated benchmark now supports n=30 seed-level paired analysis with confidence intervals.
- Improved: figure styling now uses a cleaner publication-oriented style with no grid and inward ticks.

Before submitting, add:

- report PDF, 4 to 8 pages,
- GitHub URL in the report,
- selected final figures only,
- clear limitations explaining synthetic data and prompt assumptions,
- qualitative use of the SEM subset clearly labeled as non-supervised external-validity evidence,
- UTOL deadline confirmation.
