# Experiments

All runs are logged in W&B (entity `24f2001283-indian-institute-of-technology-madras`, project `24f2001283-t32026`).
Validation always uses the same stratified 80/20 holdout (stratified on each image's defect-combination string,
seed 42): 9,114 training images, 2,279 validation images (63 of them contain defect_b).

Two validation scores appear below:
- **local** – the 70/20/10 score exactly as defined in Milestone 1 Q8 (false positives counted as a pixel fraction);
- **strict** – the same score, but an empty image–class pair counts as wrong if *any* pixel is predicted
  (0.7 × foreground Dice + 0.3 × empty accuracy). After my first submission I found this version tracks the
  leaderboard much better, so I use it to choose between models and settings.

---

## EXP-001 — Baseline U-Net with a pretrained ResNet-34 encoder (2026-10-20)
- **Milestone:** 1 (Q12) · Kaggle notebook `milestone-1-eda & training` v4 · W&B `M1-baseline-unet-r34-1020-2119`
- **Why:** I needed a first working model to understand training and the threshold behaviour asked in Q12.
- **Setup:** `segmentation_models_pytorch` U-Net, ResNet-34 encoder (ImageNet weights), 1 input channel,
  4 sigmoid outputs, native 128×800, no augmentation. Loss 0.5·BCE + 0.5·soft Dice (Dice only on pairs that
  contain a defect). AdamW lr 1e-3, batch 16, 8 epochs, Tesla T4, 28.5 min. Checkpoint = lowest validation loss.
- **Result:** best epoch 7, validation loss 0.2665. Validation loss went up at epochs 5–6 and came down again at 7.

| threshold | naive Dice | foreground Dice | empty accuracy | local score |
|---|---|---|---|---|
| 0.3 | 0.308 | 0.519 | 0.268 | 0.588 |
| 0.5 | 0.343 | 0.518 | 0.310 | 0.592 |
| 0.7 | 0.387 | 0.516 | 0.363 | **0.596** |
| 0.9 | **0.508** | 0.490 | 0.511 | 0.593 |

- **What I learned:** naive mean Dice prefers the strictest threshold because 84% of image–class pairs are empty,
  while the competition score peaks at 0.7. Even at 0.7, about 64% of empty pairs still get a few stray pixels.
- **Kaggle (SUB-001, τ = 0.7, no filtering):** 0.43421 — much lower than the 0.596 I expected locally.

## EXP-002 — Per-class threshold and minimum-area filter (2026-10-24)
- **Milestone:** 2 · official notebook v8 · W&B `M2-postprocess-tuning-1024-1848`
- **Why:** the gap between 0.596 locally and 0.434 on Kaggle. My predictions had the expected share of empty
  masks, so the model behaved the same on test; my guess was that the leaderboard punishes every stray pixel on an
  empty pair, and my local score (pixel fraction) hid that. Re-scoring EXP-001 the strict way gave 0.470, which is
  much closer to 0.434.
- **What I changed:** no retraining. On the holdout I tried thresholds 0.3–0.9 and deleting predicted blobs
  smaller than 0–1200 pixels (8-connected), separately for each class, and picked the best per class on the
  strict score.
- **Chosen:** defect_a τ 0.9 / 200 px · defect_b τ 0.9 / 300 px · defect_c τ 0.7 / 300 px · defect_d τ 0.7 / 800 px.
- **Result (holdout):** strict 0.470 → **0.570**, local 0.596 → 0.619. defect_c is still weak: only 32% of its
  empty pairs stay empty.
- **Kaggle (SUB-002):** **0.52730**. I predicted 0.52–0.53 before submitting, which supported the strict-metric idea.
- **Trade-off I accepted:** for defect_b the 300 px filter is bigger than its smallest real blob (93 px), so some
  small real defects are deleted (foreground Dice 0.20), but 97% of the 2,216 empty defect_b pairs stay empty.

## EXP-003 — Model 1: U-Net built from scratch (2026-10-25)
- **Milestone:** 2 · Kaggle notebook `m2-unet-scratch` · W&B `M2-unet-scratch-1025-1416` (+ model artifact)
- **Why:** the project needs a model built from scratch, and I wanted to see how it compares with the pretrained one.
- **Setup:** my own U-Net (4 down / 4 up stages, base 32 channels, 7.76 M parameters, random init), my own Dataset
  with random horizontal and vertical flips, mixed precision, AdamW lr 1e-3, batch 16, 15 epochs, same loss and split.
  Then the same per-class threshold / minimum-area tuning as EXP-002.
- **Result:** best epoch 15 (validation loss 0.2641, still falling). Holdout strict: 0.503 at τ 0.7 without
  filtering → **0.580** after tuning (local 0.621).
  Chosen: a τ 0.9 / 200 · b τ 0.8 / 300 · c τ 0.4 / 300 · d τ 0.9 / 800.
- **Kaggle (SUB-003):** **0.56329** — my best so far, and above my prediction of 0.53–0.54.
- **Honest comparison:** the scratch model scored slightly higher than the pretrained one (0.580 vs 0.570 strict),
  but this is not a clean comparison: it also had flip augmentation, 15 instead of 8 epochs and mixed precision.
  To isolate the effect of pretraining I still need to retrain the pretrained model with the same recipe.

## EXP-004 — 3-stage U-Net, 5 epochs, RGB input (2026-10-26)
- **Milestone:** 2 (Q8) · Kaggle notebook `milestone-2-questions` · W&B `M2-q8-unet3-5ep-1026-2004`
- **Setup (as specified by the milestone):** Dataset with 3-channel RGB input scaled to [0, 1] and 4-channel float
  masks; my own 3-stage U-Net (1.93 M parameters); AdamW lr 3e-4; `BCEWithLogitsLoss`; batch 16; 5 epochs; same split.

| epoch | train loss | val loss |
|---|---|---|
| 1 | 0.2522 | 0.0943 |
| 2 | 0.0634 | 0.0455 |
| 3 | 0.0391 | 0.0329 |
| 4 | 0.0306 | 0.0305 |
| 5 | 0.0268 | 0.0254 |

- **Reading:** both losses fall every epoch and validation stays at or below training loss, so there is no sign of
  overfitting; validation was still improving at epoch 5, so this short run is, if anything, under-trained.
  (Epoch 1's train loss is high because it averages over the whole first epoch while the model was still learning.)
  These BCE-only losses are not comparable with the BCE + Dice losses of EXP-001/003.

---

## Submissions

| ID | Date | Model | Post-processing | Holdout strict | Public LB |
|---|---|---|---|---|---|
| — | 2026-10-08 | none (all empty) | — | — | 0.27337 |
| SUB-001 | 2026-10-22 | EXP-001 pretrained U-Net | τ 0.7 | 0.470 | 0.43421 |
| SUB-002 | 2026-10-24 | EXP-001 pretrained U-Net | per-class τ + min area | 0.570 | 0.52730 |
| SUB-003 | 2026-10-25 | EXP-003 U-Net from scratch | per-class τ + min area | 0.580 | **0.56329** |
