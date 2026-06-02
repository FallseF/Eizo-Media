# Report Outline

Target length: 4 to 6 pages.

## 1. Basic Information and Paper Choice

- Name
- Student ID
- Department / major
- Lab
- Research topic
- Paper: Segment Anything, ICCV 2023
- Reason for selection: public implementation, promptable visual segmentation, direct relevance to visual media.

Working title:

> Can Promptable Segmentation Support Nanofiber Mesh Measurement? A Controlled Failure Analysis of Segment Anything

Core framing:

- Do not frame the report as "SAM robustness is unexplored."
- Frame it as a small, controlled study of prompt-conditioned failure and recoverability.
- The attractive question is not only where SAM fails, but which failures can be rescued by extra human/video-side information.
- Add nanofiber mesh morphology as the realistic hard case: segmentation failure matters because it corrupts downstream radius, centerline, and line-density measurements.
- Never claim that the project solves true fiber counting in real 2-D mesh images.

## 2. Method Understanding

Explain only what is necessary for the failure analysis:

- SAM is a promptable segmentation model.
- Inputs include image plus point or box prompts.
- The image encoder computes image features, and the mask decoder predicts masks conditioned on prompts.
- The model is strong zero-shot, but segmentation depends on visual boundaries and prompt specification.
- This makes SAM an interactive media tool: the output depends on the image and the user's way of specifying the target.

## 3. Execution Environment

Include:

- OS
- CPU/GPU/MPS/CUDA
- Python version
- PyTorch version
- Transformers version
- Model ID: `facebook/sam-vit-base`
- Execution command

## 4. Failure Case 1: Low Contrast

Hypothesis:

When object and background colors are too close, SAM loses reliable boundary cues. This is a recoverable visibility failure if box prompts and contrast enhancement restore enough boundary evidence.

Evidence:

- Show input, ground truth, point prompt output, box prompt output, contrast-enhanced output.
- Report IoU by contrast level.
- Report rescue rate: point-to-box and box-to-contrast.

Improvement:

- Contrast enhancement before SAM inference.
- Explain it as a lightweight preprocessing improvement, not a new algorithm.

## 5. Failure Case 2: Thin Structures and Prompt Sensitivity

Hypothesis:

SAM can segment narrow structures, but the result is highly sensitive to prompt type. A box prompt may thicken the structure, while badly placed positive/negative points can trigger severe over-segmentation.

Evidence:

- Show input, ground truth, box output, point output, multi-point output.
- Report IoU, boundary F1, area ratio, false-positive area, and false-negative area.
- Report prompt sensitivity: best-worst gap across prompt variants.

Critical wording:

- Do not claim "SAM cannot segment thin lines."
- Claim "for thin structures, some prompt forms produce structurally wrong masks even when the object is visually simple."
- If multi-point makes a result worse, frame it as evidence that more prompting is not automatically more stable.

## 6. Supplemental Case: Motion Blur

Hypothesis:

In video-like degraded frames, a single point prompt becomes unstable because the object boundary is smeared.

Evidence:

- Show increasing blur kernel and IoU change.
- Compare point prompt baseline with temporal-prior box prompt.
- Report whether temporal-prior box rescues point-prompt failures.

Improvement:

- Use a box prompt derived from a clear previous frame.
- Frame it as a simple temporal prompt engineering strategy.
- Do not claim this is a complete video segmentation method.

## 7. Application Case: Nanofiber Mesh Morphology

Hypothesis:

Dense nanofiber meshes turn segmentation errors into measurement errors. A visually plausible mask can still give wrong radius or line-density estimates, especially near crossings and in dense crops.

Evidence:

- Generate synthetic nanofiber mesh crops with known mask, centerline, radius map, and generated fiber count.
- Compare Otsu, autocontrast + Otsu, ridge threshold, and optional SAM full-box masks.
- Report radius MAE, centerline F1, line-density error, and connected-component count error.

Critical wording:

- Do not use connected components as true fiber counts.
- Say that true generated fiber count is available only in synthetic images because the generator defines it.
- For real images, use line density, visible segments, centerline quality, and radius distribution.

## 8. Main Integrating Figure

Use one figure to make the research feel sharper:

- Failure phase diagram: severity on the x-axis, prompt/intervention on the y-axis, practical failure rate as color.
- Companion rescue-rate plot: green bars for rescued failures, red bars for new failures.
- These figures show the boundary between recoverable and non-recoverable failures better than isolated examples.
- Nanofiber companion figure: representative crop plus masks, radius MAE vs density, and centerline F1 vs density.

## 9. Limitations

- Synthetic images are controlled but simpler than real scenes.
- Ground truth is exact for synthetic masks but not representative of all visual media.
- Improvement is lightweight and does not retrain SAM.
- Temporal-prior experiment is simulated; real videos require tracking and camera motion handling.
- Nanofiber radius is in pixels unless nm/pixel calibration is available.
- Individual fiber counts are ill-defined in dense real 2-D mesh projections.
- Include the SEM-only qualitative stress subset from `data/real_nanofiber_sem/`; do not mix optical images into the same evidence bucket.

## 10. AI Usage and Discussion

- Summarize AI assistance.
- State which choices were manually reviewed.
- Discuss why failure analysis matters more than simply running a model.
- Emphasize that the report does not introduce a new model; it clarifies input-side reliability conditions for promptable segmentation.

## Must Not Be Cut

- Failure Case Analysis with visual evidence.
- Improvement before/after comparison.
- Execution environment.
- AI usage log.
