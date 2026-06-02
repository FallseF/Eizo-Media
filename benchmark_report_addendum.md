# Repeated Benchmark Addendum

This addendum records the review-oriented benchmark protocol and the current pilot run.

## Protocol

The benchmark treats one synthetic scene seed as one independent sample. For each severity level, all prompt/method variants are evaluated on the same generated scene, enabling paired comparisons.

Recommended final command:

```bash
python3 scripts/run_sam_benchmark.py --n 30 --prompt-variants 5 --output-dir outputs/benchmark
```

Current pilot command:

```bash
python3 scripts/run_sam_benchmark.py --n 5 --prompt-variants 3 --output-dir outputs/benchmark_pilot
```

The pilot completed in 480.261 seconds on Apple MPS and generated 375 raw rows.

## Pilot Results

These numbers are pilot evidence only. They verify the protocol and reveal expected trends, but they are not sufficient for final journal-level claims.

### Paired Comparisons

| Comparison | n pairs | Mean Delta IoU | 95% CI | dz | Failure risk difference |
|---|---:|---:|---:|---:|---:|
| Low contrast: contrast+box vs box | 10 | 0.123 | [0.074, 0.178] | 1.394 | -0.200 |
| Motion blur: exact box vs point | 10 | 0.179 | [0.047, 0.330] | 0.730 | -0.200 |
| Motion blur: jittered box vs point | 10 | 0.239 | [0.093, 0.392] | 0.914 | -0.300 |
| Thin structure: point vs box | 10 | 0.115 | [0.039, 0.195] | 0.852 | -0.200 |
| Thin structure: multi-point vs point | 10 | -0.448 | [-0.624, -0.263] | -1.459 | 0.500 |

### Interpretation

- Low contrast: contrast enhancement improves box-prompt IoU in the predefined hard subset, but n=5 is still too small for final claims.
- Motion blur: box prompts outperform point prompts under high blur; the comparison now separates prompt type from a vague temporal-prior claim.
- Thin structure: point prompts outperform box prompts in the hard subset, while randomized multi-point prompts can strongly degrade IoU. This supports a prompt-sensitivity interpretation rather than a universal "SAM fails on thin structures" claim.

## Remaining Before Final Report

- Run the full benchmark with `n=30` and `prompt_variants=5`.
- Replace pilot values with full benchmark values.
- Add a small external-validity check using self-shot real images or video frames.
- Update all report claims to use "controlled synthetic stress test" language unless real-image evidence is added.
