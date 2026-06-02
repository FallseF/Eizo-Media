# Nanofiber Mesh Morphology Plan

## Research Positioning

The nanofiber mesh experiment is the concrete application case for the SAM failure-analysis project.

Weak framing:

> Count nanofibers and estimate radius with SAM.

Stronger framing:

> Test whether segmentation masks are reliable enough for morphology measurement in dense nanofiber meshes.

This distinction matters because true individual fiber count is often ill-defined in a 2-D mesh image. Crossings, overlap, crop boundaries, and partially visible fibers can make "one fiber" ambiguous. The project therefore treats fiber count as a synthetic-generator truth only, and uses measurement targets that are safer for real images.

## Main Measurement Targets

- Radius error in pixels.
- Centerline F1 and centerline recall.
- Line-density error.
- Junction radius bias.
- Connected-component count error as a warning signal, not as a fiber-count result.

## Controlled Synthetic Factors

- Generated fibers per crop: default `8 18 32`.
- Fiber radius in pixels: default `2 4 7`.
- Foreground-background contrast.
- Gaussian blur.
- Random seed / crop variation.

Synthetic data provides exact foreground masks, centerlines, radius maps, and generated fiber counts. This makes it suitable for controlled failure analysis.

## Baselines

Classical baselines:

- Otsu threshold.
- Autocontrast + Otsu threshold.
- Ridge threshold based on local background subtraction.

Optional promptable-segmentation baseline:

- SAM full-box prompt over the crop.

SAM is not expected to always win. If a classical method estimates radius more reliably, that is a valid result: it shows that general segmentation quality and measurement quality are not the same thing.

## Commands

Smoke test:

```bash
python3 scripts/run_nanofiber_mesh_benchmark.py --n 1 --densities 8 18 --radii 2 4 --output-dir outputs/nanofiber_smoke
```

Final classical morphology benchmark:

```bash
python3 scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_mesh
```

Optional SAM baseline:

```bash
python3 scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_mesh_sam --include-sam
```

## Interpretation Guardrails

- Do not claim true nanofiber counting from connected components.
- Do not report physical radius without nm/pixel calibration.
- Do not generalize synthetic results directly to real SEM images.
- Do not treat a high IoU mask as sufficient for radius measurement.
- Do report where a method fails: missing thin fibers, thickening at crossings, background leakage, unstable centerlines, or density-dependent radius bias.

## Real SEM Stress Subset

`data/real_nanofiber_sem/` is a SEM-only qualitative stress subset selected from mounted Google Drive microscopy images. It is not a labeled real-image benchmark.

Use it to show that the synthetic failure axes are visually plausible in real SEM images:

- blurred crossing-rich fields,
- sparse but overlapping fibers,
- curved fibers,
- denser crossing fields,
- high-magnification junctions.

Do not mix this subset with optical/light-microscopy examples unless the report explicitly introduces a cross-modality comparison.
