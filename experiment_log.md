# Experiment Log

## 2026-06-02 Initial SAM Scaffold

- Purpose: create controlled failure-analysis experiments for the Visual Media report.
- Model: `facebook/sam-vit-base`
- Command: `python3 scripts/run_sam_experiments.py`
- Data: synthetic images generated in code.
- Seed: `123` for low-contrast noise.
- Main conditions:
  - low contrast with fixed rectangle, controlled RGB delta,
  - thin horizontal structure with controlled line width,
  - supplemental horizontal motion blur.
- Metrics:
  - IoU,
  - boundary F1 with one-pixel tolerance,
  - precision / recall,
  - false-positive area / false-negative area,
  - predicted-to-ground-truth area ratio.
- Review status:
  - Low contrast and thin structure are the strongest main experiments.
  - Motion blur is useful as a supplemental video-like degradation, but should not carry the whole report.
  - Synthetic data should be framed as controlled stress testing.
- Add real self-shot images or a short video if time allows.

## 2026-06-02 Repeated Benchmark Upgrade

- Purpose: move from representative examples to paired repeated-measures synthetic benchmarking.
- New script: `scripts/run_sam_benchmark.py`.
- Design:
  - one synthetic scene seed is one independent sample,
  - all methods are evaluated on the same seed,
  - low contrast, motion blur, and thin-structure families are evaluated across severity levels.
- Added outputs:
  - raw benchmark metrics,
  - bootstrap 95% confidence intervals for mean IoU,
  - Wilson 95% confidence intervals for failure rates,
  - paired Delta IoU comparisons,
  - prompt sensitivity metrics for thin structures.
- Smoke tests:
  - `--n 2 --prompt-variants 2` completed successfully.
  - `--n 1 --prompt-variants 2` completed successfully after warning cleanup.
- Remaining:
  - run the full `--n 30 --prompt-variants 5` benchmark,
  - add self-shot real image or video validation.
