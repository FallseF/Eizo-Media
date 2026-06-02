# RTX Experiment Plan

This plan assumes the Windows machine has an NVIDIA RTX 5070 Ti and a CUDA-enabled PyTorch environment.

## Goal

Move the project from "course-report strong" to "strict-review defensible" by using the RTX machine for larger repeated experiments, stronger ablations, nanofiber morphology checks, and external-validity examples.

## Minimum Final Experiment

Run the already defined full benchmark:

```powershell
python scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark_cuda
python scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_cuda
```

This produces 2,970 raw SAM evaluations:

- low contrast: 6 severity levels x 30 seeds x 4 methods = 720
- motion blur: 5 severity levels x 30 seeds x 3 methods = 450
- thin structure: 4 severity levels x 30 seeds x 5 prompt variants x 3 methods = 1,800

Use this as the minimum final dataset.

The nanofiber benchmark should be interpreted as the realistic hard case. It does not claim to recover true fiber counts from real 2-D mesh images. It measures whether masks preserve radius, centerline, and line-density information well enough for morphology analysis.

## Recommended Hard Experiment

If the RTX machine is stable, run:

```powershell
python scripts/run_sam_benchmark.py --n 100 --prompt-variants 10 --output-dir outputs/benchmark_cuda_n100
python scripts/run_nanofiber_mesh_benchmark.py --n 100 --densities 8 18 32 48 --radii 2 4 7 --output-dir outputs/nanofiber_cuda_n100
```

This produces 13,200 raw SAM evaluations and gives much tighter confidence intervals:

- low contrast: 2,400
- motion blur: 1,500
- thin structure: 9,000
- nanofiber mesh: 1,200 morphology rows without SAM for 4 densities x 3 radii x 100 seeds

This is the best version if time allows.

## Nanofiber SAM Baseline

Run the optional SAM full-box baseline separately so it does not block the classical morphology benchmark:

```powershell
python scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_cuda_sam --include-sam
```

Interpretation target:

- If SAM masks preserve foreground IoU but give poor radius or centerline F1, report that segmentation quality is not automatically measurement quality.
- If classical ridge/threshold baselines outperform SAM for radius estimation, that is a valid and interesting result.
- Do not present connected-component count as true fiber count; use it only as an illustration of why counting is ill-posed in dense 2-D projections.

## Model Scale Ablation

Run the same benchmark for multiple SAM checkpoints. Keep output directories separate.

```powershell
python scripts/run_sam_benchmark.py --model-id facebook/sam-vit-base --n 30 --prompt-variants 5 --output-dir outputs/benchmark_sam_base
python scripts/run_sam_benchmark.py --model-id facebook/sam-vit-large --n 30 --prompt-variants 5 --output-dir outputs/benchmark_sam_large
python scripts/run_sam_benchmark.py --model-id facebook/sam-vit-huge --n 30 --prompt-variants 5 --output-dir outputs/benchmark_sam_huge
```

Interpretation target:

- If larger models fail under the same stressors, the failure mode is not merely capacity.
- If larger models recover some conditions, report which failure families benefit from scale.

Do not mix the model-scale runs into the main result unless all three complete.

## Prompt Robustness Stress Test

Increase prompt variants for thin structures:

```powershell
python scripts/run_sam_benchmark.py --n 50 --prompt-variants 20 --output-dir outputs/benchmark_prompt_stress
```

Interpretation target:

- quantify within-image prompt sensitivity,
- report best-worst IoU gap,
- report probability that at least one prompt variant fails,
- avoid claiming "SAM fails on thin structures" too broadly.

## Real-Image / Real-Video External Validity

The synthetic benchmark is controlled but artificial. Add a small real-data check:

1. Capture 3 to 5 self-shot images:
   - low contrast object/background,
   - thin object such as cable, wire, pen, strap, or edge,
   - motion-blurred object if possible.
2. Capture one short self-shot video:
   - moving object with blur,
   - 10 to 30 frames is enough.
3. Run qualitative SAM masks with point and box prompts.
4. Do not overclaim from these examples. Label them as external-validity checks.

Report wording:

> The real-image examples were not used for statistical benchmarking; they were used to check whether the synthetic failure trends appear in plausible camera data.

## Suggested Final Evidence Hierarchy

1. Main claim: `outputs/benchmark_cuda` or `outputs/benchmark_cuda_n100`.
2. Application claim: `outputs/nanofiber_cuda` or `outputs/nanofiber_cuda_n100`.
3. SAM application baseline: `outputs/nanofiber_cuda_sam`, only if it completes.
4. Ablation claim: model-scale outputs, only if all compared models complete.
5. Prompt-sensitivity claim: prompt-stress output.
6. External validity: self-shot real images/video or real SEM-like crops, qualitative only unless ground truth is annotated.

## What Not To Do

- Do not merge partial Mac/MPS output with Windows/CUDA output.
- Do not mix different model IDs in the same CSV.
- Do not call pilot `n=5` results final.
- Do not claim broad real-world robustness from synthetic data alone.
- Do not claim true nanofiber counts from connected components or 2-D crops.
- Do not use SAM2 as the main method unless the report is reframed; the selected paper is SAM ICCV 2023.

## Best Final Command Set

Recommended if time is limited:

```powershell
python scripts/check_cuda.py
python scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark_cuda
python scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_cuda
python scripts/run_sam_experiments.py
```

Recommended if time is available:

```powershell
python scripts/check_cuda.py
python scripts/run_sam_benchmark.py --n 100 --prompt-variants 10 --output-dir outputs/benchmark_cuda_n100
python scripts/run_nanofiber_mesh_benchmark.py --n 100 --densities 8 18 32 48 --radii 2 4 7 --output-dir outputs/nanofiber_cuda_n100
python scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_cuda_sam --include-sam
python scripts/run_sam_benchmark.py --model-id facebook/sam-vit-large --n 30 --prompt-variants 5 --output-dir outputs/benchmark_sam_large
python scripts/run_sam_benchmark.py --model-id facebook/sam-vit-huge --n 30 --prompt-variants 5 --output-dir outputs/benchmark_sam_huge
python scripts/run_sam_experiments.py
```
