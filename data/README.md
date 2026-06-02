# Data Notes

The controlled experiments generate synthetic images procedurally in:

- `scripts/run_sam_experiments.py`
- `scripts/run_sam_benchmark.py`
- `scripts/run_nanofiber_mesh_benchmark.py`

Synthetic data is still the main quantitative evidence because it provides exact ground-truth masks, centerlines, and radius maps.

## Real Nanofiber SEM Subset

`data/real_nanofiber_sem/` contains a small, user-provided SEM-only subset copied from the mounted Google Drive for qualitative external-validity checks.

These images should not be used to claim fully supervised accuracy unless manual annotations are added. Use them for qualitative checks such as:

- whether real SEM nanomesh images contain the same crossing and radius-estimation failure modes as the synthetic benchmark,
- whether a mask that looks visually acceptable would still make radius, centerline, or line-density measurement ambiguous,
- whether blur, density, curvature, and junction structure make SEM morphology measurement unstable.

Guardrails:

- Do not claim true nanofiber counts from connected components.
- Do not report physical radius from these images unless the scale bar or nm/pixel calibration is explicitly parsed and documented.
- Keep the synthetic benchmark as the source of quantitative claims.
- Keep optical/light-microscopy images separate from this subset unless the report explicitly introduces a cross-modality experiment.

For any additional real images or video frames, record:

- where and when the image/video was captured,
- who owns it,
- whether any identifiable people appear,
- how ground truth or qualitative labels were created.
