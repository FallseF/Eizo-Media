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

## 2. Method Understanding

Explain only what is necessary for the failure analysis:

- SAM is a promptable segmentation model.
- Inputs include image plus point or box prompts.
- The image encoder computes image features, and the mask decoder predicts masks conditioned on prompts.
- The model is strong zero-shot, but segmentation depends on visual boundaries and prompt specification.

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

When object and background colors are too close, SAM loses reliable boundary cues.

Evidence:

- Show input, ground truth, point prompt output, box prompt output, contrast-enhanced output.
- Report IoU by contrast level.

Improvement:

- Contrast enhancement before SAM inference.
- Explain it as a lightweight preprocessing improvement, not a new algorithm.

## 5. Failure Case 2: Thin Structures and Prompt Sensitivity

Hypothesis:

SAM can segment narrow structures, but the result is highly sensitive to prompt type. A box prompt may thicken the structure, while badly placed positive/negative points can trigger severe over-segmentation.

Evidence:

- Show input, ground truth, box output, point output, multi-point output.
- Report IoU, boundary F1, area ratio, false-positive area, and false-negative area.

Critical wording:

- Do not claim "SAM cannot segment thin lines."
- Claim "for thin structures, some prompt forms produce structurally wrong masks even when the object is visually simple."

## 6. Supplemental Case: Motion Blur

Hypothesis:

In video-like degraded frames, a single point prompt becomes unstable because the object boundary is smeared.

Evidence:

- Show increasing blur kernel and IoU change.
- Compare point prompt baseline with temporal-prior box prompt.

Improvement:

- Use a box prompt derived from a clear previous frame.
- Frame it as a simple temporal prompt engineering strategy.

## 7. Limitations

- Synthetic images are controlled but simpler than real scenes.
- Ground truth is exact for synthetic masks but not representative of all visual media.
- Improvement is lightweight and does not retrain SAM.
- Temporal-prior experiment is simulated; real videos require tracking and camera motion handling.
- Add real self-shot images or a short video before final submission if possible.

## 8. AI Usage and Discussion

- Summarize AI assistance.
- State which choices were manually reviewed.
- Discuss why failure analysis matters more than simply running a model.

## Must Not Be Cut

- Failure Case Analysis with visual evidence.
- Improvement before/after comparison.
- Execution environment.
- AI usage log.
