# Visual Media Assignment: SAM Failure Analysis

This repository contains a reproducible experiment scaffold for the Visual Media report assignment.

## Topic

- Paper: Segment Anything
- Venue: IEEE/CVF International Conference on Computer Vision (ICCV), 2023, main proceedings
- Model used in experiments: `facebook/sam-vit-base`
- Task focus: promptable image segmentation failure analysis and lightweight improvements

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

This repository therefore uses synthetic inputs with known ground-truth masks. That makes IoU, precision, recall, and failure rate measurable without copyrighted data or subjective annotation.

## Experiment Layers

There are two experiment layers.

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
- prompt sensitivity statistics for thin structures.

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

Recommended full synthetic benchmark for the final report:

```bash
python3 scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark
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
- `figures/*.pdf`: aggregate figures with confidence intervals.

## Current Review Status

This is a working experimental scaffold, not yet a final submission. Strict review status:

- Strong: the script is reproducible and produces quantitative evidence.
- Strong: low-contrast failure has a clear before/after improvement.
- Strong: motion blur has a video-media connection and a temporal-prior prompt comparison.
- Risky: thin-structure results must be framed as prompt sensitivity, not as a universal SAM limitation.
- Risky: synthetic-only evaluation is controlled but weak for broad real-world claims.
- Improved: the repeated benchmark now supports n=30 seed-level paired analysis with confidence intervals.

Before submitting, add:

- report PDF, 4 to 8 pages,
- GitHub URL in the report,
- selected final figures only,
- clear limitations explaining synthetic data and prompt assumptions,
- preferably a few self-shot real images or video frames,
- UTOL deadline confirmation.
