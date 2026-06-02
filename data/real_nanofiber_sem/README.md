# Real Nanofiber SEM Stress Subset

This folder contains a small SEM-only subset selected from user-provided microscope images on the mounted Google Drive. It is included as a qualitative external-validity check for the nanofiber morphology benchmark.

The quantitative benchmark still uses synthetic images with known masks, centerlines, radius maps, and generated fiber counts. These SEM images should be used only to ask whether the synthetic failure modes are visually plausible in real nanomesh SEM data.

The subset deliberately avoids mixing SEM with optical/light-microscopy images. Keeping one imaging modality makes the qualitative story cleaner: failures can be discussed as morphology-measurement issues rather than modality-transfer effects.

## Provenance

- Source collection: mounted Google Drive research image folder.
- Source folder: `Research/02_MicroscopeImages/03_2025_S1S2/20250903_SEM_NM_Density`.
- Owner/permission status: user-provided project images; inclusion in this coursework repository was requested by the repository owner.
- Copy operation: images were copied with ImageMagick `-strip` to remove visible embedded metadata.
- Image dimensions after copy: 640 x 480 pixels.
- Ground truth: no manual segmentation annotations are included.

## Images

| File | Original file | Selection criterion | Mapped failure mode | Allowed claim |
|---|---|---|---|---|
| `images/sem_blurred_crossing_5k_C_5_q064.tif` | `C_5_5k_q064.tif` | Soft/blurred crossing-rich SEM view | broken centerlines, foreground thickening, crossing ambiguity | qualitative example of blur-sensitive morphology measurement |
| `images/sem_sparse_crossing_5k_D_2_q068.tif` | `D_2_5k_q068.tif` | Sparse but readable crossing case | radius ambiguity at overlaps, component-count failure | qualitative example of why visually clean masks can still fail measurement |
| `images/sem_curved_crossing_5k_D_5_q071.tif` | `D_5_5k_q071.tif` | Curved fiber with multiple crossings | curvature-sensitive centerlines and junction bias | qualitative example of non-straight fiber measurement risk |
| `images/sem_dense_crossing_5k_D_7_q073.tif` | `D_7_5k_q073.tif` | More crowded 5k SEM field | density-dependent missed thin fibers and false merges | qualitative example of dense-mesh ambiguity |
| `images/sem_highmag_junction_50k_E_14_q039.tif` | `E_14_50k_q039.tif` | Higher-magnification junction detail | local radius bias at contact/crossing points | qualitative example of why junction radius should be separated from non-junction radius |

## Interpretation Rules

- Treat this as a predeclared qualitative stress subset, not a random sample or supervised benchmark.
- Do not report accuracy, IoU, radius error, or centerline metrics on these images unless manual annotations are added.
- Do not treat connected components as true fiber counts.
- Report physical radius only after documenting scale-bar calibration.
- Use the images to support cautious claims such as: "the synthetic crossing and radius-bias failures are plausible in real SEM images."
- Avoid claims such as: "SAM works/fails on real nanofiber SEM images with accuracy X" unless a labeled real-image benchmark is built.
