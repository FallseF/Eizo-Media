# Windows / RTX Handoff

This document is the handoff plan for continuing the SAM failure-analysis and nanofiber mesh morphology project on the Windows machine with an NVIDIA RTX 5070 Ti.

## Current Status

- The Mac/MPS full benchmark was stopped intentionally.
- Partial Mac benchmark rows exist under `outputs/benchmark/`, but they should not be mixed with CUDA results.
- The Windows machine should run a clean full benchmark under `outputs/benchmark_cuda/`.
- The nanofiber mesh morphology benchmark should run under `outputs/nanofiber_cuda/`.
- The current repository contains:
  - representative figure script,
  - repeated benchmark script,
  - nanofiber mesh morphology benchmark,
  - report draft,
  - strict review notes,
  - reproducibility notes,
  - AI usage log.

## Why Move to the RTX Machine

The full benchmark is computationally heavy:

- low contrast: 720 SAM evaluations,
- motion blur: 450 SAM evaluations,
- thin structure: 1800 SAM evaluations,
- total: 2970 raw SAM evaluations for `n=30`, `prompt_variants=5`.

The RTX 5070 Ti should run this much faster than Apple MPS and is the better machine for final results.

The nanofiber benchmark is also useful on Windows because the optional SAM full-box baseline can be run without slowing down the rest of the project.

## GitHub Transfer

On the Mac:

```bash
git add .gitignore README.md REPRODUCIBILITY.md WINDOWS_HANDOFF.md ai_usage_log.md benchmark_report_addendum.md completion_audit.md data experiment_log.md report_draft.md report_outline.md requirements.txt requirements-win.txt scripts strict_review.md outputs/README.md
git commit -m "Add SAM failure analysis benchmark handoff"
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin master
```

On the Windows machine:

```powershell
git clone <YOUR_GITHUB_REPO_URL>
cd Eizo-Media
```

If this repository already exists on GitHub, skip `git remote add origin` and use the existing remote.

## Windows Environment

Use Python 3.10 or 3.11 if available.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CUDA-enabled PyTorch from the official PyTorch selector:

https://pytorch.org/get-started/locally/

Then install the remaining dependencies:

```powershell
pip install -r requirements-win.txt
```

Check CUDA:

```powershell
python scripts/check_cuda.py
```

The check should report `cuda_available: True` and show the RTX GPU name.

## Full Benchmark

Run the final synthetic benchmark on Windows:

```powershell
python scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark_cuda
```

If it stops midway, resume:

```powershell
python scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark_cuda --resume
```

If the RTX machine is stable and time allows, see `RTX_EXPERIMENT_PLAN.md` for harder experiments such as `n=100`, model-scale ablations, and prompt-robustness stress tests.

Expected key outputs:

- `outputs/benchmark_cuda/benchmark_metrics.csv`
- `outputs/benchmark_cuda/benchmark_summary.csv`
- `outputs/benchmark_cuda/paired_comparisons.csv`
- `outputs/benchmark_cuda/prompt_sensitivity.csv`
- `outputs/benchmark_cuda/rescue_analysis.csv`
- `outputs/benchmark_cuda/figures/*.pdf`
- `outputs/benchmark_cuda/run_info.json`

## Nanofiber Mesh Morphology Benchmark

Run the nanofiber benchmark without SAM first. This is fast and verifies the synthetic morphology protocol:

```powershell
python scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_cuda
```

Then run the optional SAM full-box baseline if CUDA is working:

```powershell
python scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_cuda_sam --include-sam
```

Expected key outputs:

- `outputs/nanofiber_cuda/nanofiber_metrics.csv`
- `outputs/nanofiber_cuda/nanofiber_summary.csv`
- `outputs/nanofiber_cuda/figures/*.pdf`
- `outputs/nanofiber_cuda/run_info.json`

Interpretation guardrail: do not describe connected-component counts as true fiber counts. Use radius error, centerline F1, line-density error, and junction radius bias as the main morphology measures.

## Representative Figures

After the benchmark, regenerate representative figures:

```powershell
python scripts/run_sam_experiments.py
```

Those outputs go under `outputs/figures/`.

## Returning Results

Because generated outputs are ignored by default, either:

1. zip `outputs/benchmark_cuda/` and send it back, or
2. force-add only the final summary artifacts:

```powershell
git add -f outputs/benchmark_cuda/benchmark_summary.csv outputs/benchmark_cuda/paired_comparisons.csv outputs/benchmark_cuda/prompt_sensitivity.csv outputs/benchmark_cuda/rescue_analysis.csv outputs/benchmark_cuda/run_info.json outputs/benchmark_cuda/figures
git add -f outputs/nanofiber_cuda/nanofiber_summary.csv outputs/nanofiber_cuda/run_info.json outputs/nanofiber_cuda/figures
git commit -m "Add CUDA benchmark results"
git push
```

Avoid committing model checkpoints or Hugging Face cache files.

## After Windows Benchmark

Back on the Mac or in the same Windows repo:

1. Replace pilot values in `report_draft.md` with `outputs/benchmark_cuda` results.
2. Use PDF figures from `outputs/benchmark_cuda/figures`.
3. Add nanofiber morphology results from `outputs/nanofiber_cuda`.
4. Add 3 to 5 self-shot real images, real SEM-like crops, or a short real video validation if possible.
5. Export the final report PDF.
