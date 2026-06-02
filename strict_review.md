# Strict Review Notes

## Current Verdict

The project is now beyond a pure strategy memo: it has reproducible SAM failure scripts, a repeated paired benchmark, and a nanofiber mesh morphology benchmark that turns the thin-structure failure case into a realistic measurement problem. It is still not final-submission safe until the full Windows/CUDA benchmarks and external-validity check are completed.

## What Is Strong Enough

- The selected paper satisfies the venue/year requirement: Segment Anything, ICCV 2023.
- The experiment runs locally and records environment metadata.
- `outputs/metrics.csv` provides quantitative evidence rather than only visual impressions.
- Low contrast is a strong main failure case:
  - delta=2, point prompt: IoU 0.225, area ratio 4.446.
  - delta=2, box prompt: IoU 0.455, area ratio 2.196.
  - delta=2, contrast+box: IoU 0.981, area ratio 1.015.
- Motion blur is useful as video-media evidence:
  - kernel=51, point prompt: IoU 0.488.
  - kernel=51, temporal-prior box: IoU 0.900.
- `scripts/run_sam_benchmark.py` addresses the prior N=1 weakness by supporting repeated synthetic scenes, bootstrap confidence intervals, Wilson failure-rate intervals, paired Delta IoU comparisons, and prompt-sensitivity statistics.
- `scripts/run_nanofiber_mesh_benchmark.py` gives the project a stronger application case:
  - controlled synthetic nanofiber meshes,
  - known foreground masks, centerlines, and radius maps,
  - classical baselines plus optional SAM full-box baseline,
  - radius MAE, centerline F1, line-density error, and junction radius bias.

## What Is Risky

- Synthetic-only data can look too artificial if the report claims broad real-world validity.
- Full `n=30` benchmark results are still required; small smoke/pilot runs only verify the pipeline.
- Thin-structure results are not a simple "SAM fails on thin objects" story:
  - width=2, point prompt: IoU 1.000.
  - width=2, box prompt: IoU 0.588 due to over-thickening.
  - width=2, multi-point prompt: IoU 0.000 due to severe over-segmentation.
- The multi-point condition is intentionally bad as currently designed; it should be framed as a prompt-sensitivity failure, not an improvement.
- The temporal-prior box is an oracle-like synthetic setup. In a real video, deriving the box from the previous frame would require tracking and failure handling.
- Nanofiber "fiber count" is dangerous:
  - connected components are not true fiber counts,
  - real 2-D mesh images make individual fiber identity ambiguous at crossings and crop boundaries,
  - report generated fiber count only for synthetic scenes where the generator defines it.
- Radius in real images is not physical unless nm/pixel calibration is available.

## If This Were Submitted Now

Likely outcome: stronger than the original SAM-only plan because nanofiber measurement gives the work a concrete purpose. Still vulnerable to the criticism "controlled toy examples only" unless a small real-image check is added and the wording stays cautious.

The report could still pass if it is honest and precise. It would be weak if it overclaims.

## Required Next Evidence

Before final PDF submission, do both:

- run `python3 scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark`,
- run `python3 scripts/run_nanofiber_mesh_benchmark.py --n 30 --densities 8 18 32 --radii 2 4 7 --output-dir outputs/nanofiber_mesh`,
- add at least one external-validity check using `data/real_nanofiber_sem/`:

- 3 to 5 SEM images with qualitative SAM or baseline outputs,
- a small real-SEM crop figure clearly labeled as non-supervised external-validity evidence,
- optional video frames only if the final report introduces a separate motion/temporal argument.

## Writing Rules

- Lead with the experimental question, not the fame of SAM.
- Put failure analysis before generic discussion.
- Use "controlled stress test" for synthetic data.
- Do not claim statistical generality.
- Do not call a prompt change an algorithmic improvement; call it a lightweight prompt-engineering improvement.
- Do not claim nanofiber counting. Say morphology measurement: radius, centerline, line density, and junction-related bias.
