# Strict Review Notes

## Current Verdict

The project is now beyond a pure strategy memo: it has a reproducible SAM experiment script, generated metrics, report-ready figures, and a repeated benchmark script for paired seed-level analysis. It is still not final-submission safe until the full benchmark and external-validity check are completed.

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

## What Is Risky

- Synthetic-only data can look too artificial if the report claims broad real-world validity.
- Full `n=30` benchmark results are still required; small smoke/pilot runs only verify the pipeline.
- Thin-structure results are not a simple "SAM fails on thin objects" story:
  - width=2, point prompt: IoU 1.000.
  - width=2, box prompt: IoU 0.588 due to over-thickening.
  - width=2, multi-point prompt: IoU 0.000 due to severe over-segmentation.
- The multi-point condition is intentionally bad as currently designed; it should be framed as a prompt-sensitivity failure, not an improvement.
- The temporal-prior box is an oracle-like synthetic setup. In a real video, deriving the box from the previous frame would require tracking and failure handling.

## If This Were Submitted Now

Likely outcome: passable evidence base, but vulnerable to the criticism "controlled toy examples only."

The report could still pass if it is honest and precise. It would be weak if it overclaims.

## Required Next Evidence

Before final PDF submission, do both:

- run `python3 scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark`,
- add at least one external-validity check:

- 3 to 5 self-shot real images with qualitative SAM outputs,
- a short self-shot video split into frames, showing point prompt instability and temporal-prior stabilization,
- a small real-image appendix figure clearly labeled as external-validity check.

## Writing Rules

- Lead with the experimental question, not the fame of SAM.
- Put failure analysis before generic discussion.
- Use "controlled stress test" for synthetic data.
- Do not claim statistical generality.
- Do not call a prompt change an algorithmic improvement; call it a lightweight prompt-engineering improvement.
