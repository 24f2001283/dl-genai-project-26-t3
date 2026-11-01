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

## EXP-005 — Model 2: pretrained U-Net ResNet-34 with a classification head, 30 epochs (2026-10-26)
- **Milestone:** 3 · Kaggle notebook `milestone-3-training` v362539080 · W&B group `milestone-3`, run
  `M3-unet-r34-cls-30ep` (+ model artifact `unet-r34-cls`) · submission from the official notebook v10
- **Why:** after EXP-002/003 two problems were left. (1) Stray pixels on empty pairs: even after the area filter only
  32% of defect_c's empty pairs stayed empty. (2) Under-training: the scratch model was still improving at epoch 15,
  and EXP-001's validation loss bounced at epochs 5–6 with a constant lr of 1e-3.
- **What I changed (compared with EXP-001):**
  - an image-level classification head on the encoder (4 outputs, "is this defect type present?", dropout 0.2),
    trained together with the masks; at inference its probability can switch a whole mask off (the "gate");
  - 30 epochs, AdamW lr 5e-4, 1 epoch of linear warm-up then cosine decay;
  - augmentation: horizontal flip, vertical flip, brightness/contrast jitter (each p = 0.5);
  - loss = segmentation (0.5·BCE + 0.5·soft Dice) + 0.5 · BCE on the presence labels;
  - checkpoint = best epoch by the strict score at τ 0.5 with gate 0.5 (instead of lowest validation loss);
  - images and masks cached in RAM (~120 s per epoch on a T4, 3,736 s in total); mixed precision.
- **Result:** best epoch 27 (gated strict@0.5 = 0.683); the score was flat after that, so more epochs alone would not
  help. Horizontal-flip TTA at the same setting: 0.683 → 0.689.

| holdout strict | score |
|---|---|
| τ 0.7, no filter, no gate | 0.6748 |
| per-class τ + minimum area (no gate) | 0.7001 |
| per-class τ + minimum area + gate | **0.7077** |

  Chosen per class (τ / min area / gate): a 0.5 / 100 / 0.2 · b 0.4 / 100 / 0.2 · c 0.4 / 150 / 0.2 · d 0.3 / 500 / 0.0.
  Foreground Dice / empty accuracy: a 0.396 / 0.955 · b 0.376 / 0.983 · c 0.630 / 0.892 · d 0.715 / 0.947.
  defect_c's empty accuracy went from 0.32 (EXP-002) to 0.89.
- **Kaggle (SUB-004):** **0.65208**, above the 0.65 cutoff but only by 0.002. My range before submitting was
  0.65–0.69. Leaderboard / strict = 0.921, the lowest ratio so far.
- **Honest reading:** most of the jump from 0.570 to 0.70 comes from the training recipe as a whole (more epochs with
  a schedule, brightness jitter, the classification head trained alongside), and I changed these together, so I
  cannot say which one helped most. Only two parts were measured on their own: the gate adds +0.008 and flip TTA
  +0.006. My idea that the gate would remove most specks is therefore only weakly supported; most of the
  improvement in empty accuracy was already there without it. To separate pretraining from the rest I still need the
  same recipe with random encoder weights.

## EXP-006 — Model 3: same recipe, EfficientNet-B3 encoder (2026-10-29)
- **Milestone:** 3 · Kaggle notebook `milestone-3-training` (version run on 29 Oct, 5,550 s, T4) ·
  W&B `M3-unet-effb3-cls-30ep-1029-2330` (+ model artifact `unet-effb3-cls`)
- **Why:** see DEC-014. EXP-005 had stopped improving and the rare classes were weakest, so I changed only the
  encoder and kept everything else identical, so that the difference can be credited to the encoder.
- **Setup:** exactly EXP-005 except `encoder_name="efficientnet-b3"` (13.16 M parameters). Same split, seed,
  augmentation, loss, schedule, checkpoint rule and post-processing grid. ~178 s per epoch (ResNet-34: ~120 s).
- **Training:** gated strict@0.5 rose from 0.517 (epoch 1) to 0.700 (epoch 14) and 0.719 at the best epoch, 25;
  epochs 22–30 stayed between 0.716 and 0.719 while training loss kept falling (0.139 → 0.123), so it had converged
  and the checkpoint rule kept the best epoch. Flip TTA: 0.7194 → 0.7230.

| holdout strict | ResNet-34 (EXP-005) | EfficientNet-B3 | change |
|---|---|---|---|
| τ 0.7, no filter, no gate | 0.6748 | 0.7146 | +0.040 |
| tuned τ + min area | 0.7001 | 0.7337 | +0.034 |
| tuned τ + min area + gate | 0.7077 | **0.7393** | +0.032 |

  Foreground Dice / empty accuracy: a 0.424 / 0.965 · b 0.373 / 0.992 · c 0.688 / 0.792 · d 0.768 / 0.965.
  Chosen (τ / min area / gate): a 0.4 / 50 / 0.2 · b 0.3 / 25 / 0.3 · c 0.3 / 150 / 0.0 · d 0.3 / 800 / 0.0.
- **Reading:** this is a clean comparison (one change), and the encoder is worth about +0.03 to +0.04 on the strict
  score at every post-processing stage, with fewer parameters. The gain is in foreground Dice for a, c and d
  (c 0.630 → 0.688, d 0.715 → 0.768); defect_b did not improve (0.376 → 0.373), so my hypothesis that a stronger
  encoder helps the smallest class is **not supported**. For defect_c the tuning chose no gate and a low threshold:
  more of the real defect is found, but empty accuracy drops to 0.79 (ResNet-34: 0.89).
- **Limit:** one seed; the tuned numbers are measured on the same holdout they were tuned on (see DEC-011).

## EXP-007 — Ensemble: average of ResNet-34 and EfficientNet-B3 probabilities (2026-10-29)
- **Milestone:** 3 (ensembling is also part of Milestone 5) · same notebook run · W&B `M3-ensemble-r34-effb3-1030-0101`
  (+ artifact `ensemble-r34-effb3-params`)
- **Setup:** both models with flip TTA; mask probabilities and presence probabilities averaged 50/50 (weights fixed,
  not tuned); then the same per-class τ / min area / gate tuning.

| holdout strict | ResNet-34 | EfficientNet-B3 | ensemble |
|---|---|---|---|
| τ 0.7, no filter, no gate | 0.6748 | **0.7146** | 0.7079 |
| tuned τ + min area | 0.7001 | 0.7337 | **0.7341** |
| tuned τ + min area + gate | 0.7077 | 0.7393 | **0.7409** |

  Ensemble foreground Dice / empty accuracy: a 0.423 / 0.969 · b 0.391 / 0.987 · c 0.676 / 0.901 · d 0.769 / 0.956.
  Chosen (τ / min area / gate): a 0.4 / 50 / 0.3 · b 0.4 / 200 / 0.2 · c 0.4 / 50 / 0.2 · d 0.4 / 300 / 0.0.
- **Reading:** after tuning, the ensemble is only +0.0016 above EfficientNet-B3 alone, which is probably within
  noise; before tuning it is even below it. Averaging with the weaker model mostly changed *where* the errors are:
  defect_c keeps more empty pairs empty (0.79 → 0.90) but finds slightly less of the real defect (0.688 → 0.676).
  The ensemble also doubles inference time. So the ensemble helped far less than I expected from "independent
  mistakes"; the two models' errors are probably quite correlated (same data, same recipe, same decoder).
- **Kaggle:** EfficientNet-B3 alone 0.68352 (SUB-005), ensemble **0.69073** (SUB-006). Before submitting I decided to
  keep whichever the holdout preferred (the ensemble) unless the leaderboard clearly disagreed; it agreed, and the gap
  on the leaderboard (+0.0072) is larger than on the holdout (+0.0016). On test the ensemble predicts fewer non-empty
  defect_c masks (1,345 vs 1,774), matching its higher defect_c empty accuracy on the holdout. My reading: B3's very
  loose defect_c setting (τ 0.3, no gate) was tuned closely to the holdout and transferred less well; averaging two
  models gave settings that generalise a little better (leaderboard / strict: 0.932 vs 0.925).

---

## Submissions

| ID | Date | Model | Post-processing | Holdout strict | Public LB |
|---|---|---|---|---|---|
| — | 2026-10-08 | none (all empty) | — | — | 0.27337 |
| SUB-001 | 2026-10-22 | EXP-001 pretrained U-Net | τ 0.7 | 0.470 | 0.43421 |
| SUB-002 | 2026-10-24 | EXP-001 pretrained U-Net | per-class τ + min area | 0.570 | 0.52730 |
| SUB-003 | 2026-10-25 | EXP-003 U-Net from scratch | per-class τ + min area | 0.580 | 0.56329 |
| SUB-004 | 2026-10-26 | EXP-005 pretrained U-Net + classification head | per-class τ + min area + gate, flip TTA | 0.708 | 0.65208 |
| SUB-005 | 2026-11-01 | EXP-006 EfficientNet-B3 U-Net + classification head | per-class τ + min area + gate, flip TTA | 0.739 | 0.68352 |
| SUB-006 | 2026-11-01 | EXP-007 ensemble ResNet-34 + EfficientNet-B3 | per-class τ + min area + gate, flip TTA | 0.741 | **0.69073** |
