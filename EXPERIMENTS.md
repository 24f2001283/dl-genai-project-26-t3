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

## EXP-008 — Ablation: the same ResNet-34 U-Net with random encoder weights (2026-11-02)
- **Milestone:** 3 · Kaggle notebook `unet-r34-random-init-training & loss-study` version 1 (3,710 s, T4) ·
  W&B `M3-unet-r34-cls-random-init-30ep-1102-2211` (+ artifact `unet-r34-cls-random-init`)
- **Why:** EXP-003 vs EXP-005 could not tell me how much ImageNet pretraining helps, because the architecture,
  epochs and augmentation all differed. Here the only change from EXP-005 is `encoder_weights=None`.
- **Training:** best epoch 27 (gated strict@0.5 0.631; pretrained: 0.683). The curve was noisy early (0.35–0.49 for
  epochs 2–7) and only flattened when the cosine schedule brought the learning rate near zero.

| holdout strict | random weights | ImageNet weights (EXP-005) | gain from pretraining |
|---|---|---|---|
| τ 0.7, no filter, no gate | 0.6162 | 0.6748 | +0.059 |
| tuned τ + min area | 0.6562 | 0.7001 | +0.044 |
| tuned τ + min area + gate | 0.6687 | 0.7077 | +0.039 |

  Foreground Dice / empty accuracy: a 0.333 / 0.945 · b 0.335 / 0.979 · c 0.594 / 0.829 · d 0.671 / 0.886
  (pretrained: a 0.396 / 0.955 · b 0.376 / 0.983 · c 0.630 / 0.892 · d 0.715 / 0.947).
- **Reading:** pretraining helps every class, by about +0.04 overall after tuning. Pretrained edge and texture
  filters transfer to grey steel images even though ImageNet is colour photos. It also helps empty pairs (defect_d
  0.886 → 0.947), so the pretrained model produces fewer false specks, not only better outlines.
  Putting this next to earlier runs: the randomly initialised ResNet-34 with the full EXP-005 recipe (0.669) beats
  the *pretrained* ResNet-34 with the short EXP-001 recipe (0.570). In this project the training recipe was worth more
  than the pretrained weights. That second comparison is bundled, not clean.
- **Limit:** one seed; the random-weight model might gain more from extra epochs than the pretrained one did.

## EXP-009 — Loss study: BCE vs Dice vs BCE + Dice (2026-11-02)
- **Milestone:** 3 · same Kaggle notebook, version 2 (3,632 s) · W&B `M3-loss-bce-10ep-1102-2212`,
  `M3-loss-dice-10ep-1102-2232`, `M3-loss-bce-dice-10ep-1102-2252`
- **Why:** DEC-004 (0.5·BCE + 0.5·Dice) had no evidence behind it. Everything is fixed (pretrained ResNet-34 +
  classification head, augmentation, 1-epoch warm-up + cosine, same starting weights and data order); only the
  segmentation loss changes. To fit three runs in my GPU budget each run has 10 epochs instead of 30.

| holdout strict (10 epochs) | BCE | Dice | BCE + Dice |
|---|---|---|---|
| τ 0.7, no filter, no gate | 0.5529 | 0.5217 | **0.6410** |
| tuned τ + min area | 0.6237 | 0.5840 | **0.6750** |
| tuned τ + min area + gate | 0.6248 | 0.6704 | **0.6922** |

| foreground Dice / empty acc. | defect_a | defect_b | defect_c | defect_d |
|---|---|---|---|---|
| BCE | 0.082 / 0.996 | **0.000** / 1.000 | 0.545 / 0.918 | 0.641 / 0.968 |
| Dice | 0.301 / 0.966 | 0.261 / 0.985 | 0.602 / 0.810 | 0.658 / 0.955 |
| BCE + Dice | 0.372 / 0.953 | 0.307 / 0.990 | 0.613 / 0.860 | 0.689 / 0.970 |

- **Reading:**
  - **BCE alone** almost never predicts the rare classes: defect_b foreground Dice is 0 and defect_a 0.08. Defect
    pixels are a tiny share of all pixels, so BCE gets a low loss by predicting background everywhere. That gives
    near-perfect empty accuracy but no real overlap.
  - **Dice alone** finds the rare classes but leaves specks on empty pairs, because my Dice term is computed only on
    pairs that contain a defect and gives no signal on empty ones. Without the gate it is the worst (0.584); the
    presence gate adds +0.086 here, against +0.017 for BCE + Dice. So how useful the gate is depends on the loss.
  - **BCE + Dice** is best on every class: BCE keeps empty pairs empty and Dice keeps the rare classes alive.
    This supports DEC-004 with evidence.
  - At 10 epochs BCE + Dice reaches 0.692; the 30-epoch run (EXP-005) reached 0.708, so the extra 20 epochs were
    worth about +0.016.
- **Limit:** 10 epochs and one seed. BCE was still improving at epoch 10 (gated 0.594), so a longer run could narrow
  the gap, but its defect_b score of 0 is a structural problem, not slow training.

## EXP-010 — Milestone 3 Q8/Q9: scratch vs ResNet-34 vs EfficientNet-B0, 5 epochs, and a loss collapse (2026-11-03)
- **Milestone:** 3 (form Q8/Q9) · Kaggle notebook `milestone-3-questions` v1 (2,347 s) and v2 (2,430 s) ·
  W&B runs `M3-q8-<model>-5ep…` (v2 names end in `-dice-batch`) and `M3-questions-answers…`
- **Setup (as the form specifies):** AdamW lr 3e-4, weight decay 1e-2, batch 16, 5 epochs, no augmentation,
  CompoundLoss(α 0.5, β 0.5, smooth 1.0), 1-channel input, same split; scored at τ 0.5 with no post-processing.
  Models: my scratch U-Net (Model 1 architecture, 7.76 M), smp U-Net ResNet-34 ImageNet (24.43 M), smp U-Net
  EfficientNet-B0 ImageNet (6.25 M). Same metrics for all three, including image-level presence F1/accuracy.
- **Run 1 — Dice computed per image–class pair:** both pretrained models **collapsed** at epoch 3. Training loss
  fell from 0.48 to 0.14, foreground Dice went to ~0 and the official score to 0.300, which is exactly the score of
  an all-empty submission. Epoch 5 official: scratch 0.565 · ResNet-34 0.300 · EfficientNet-B0 0.374.
  The collapsed ResNet-34 had the *lowest* validation loss (0.156 vs 0.479), so the loss hid the failure.
- **Hypothesis:** with smoothing, an empty prediction on an empty pair gets a perfect Dice of 1, and 84% of pairs
  are empty, so "predict nothing" is a cheap minimum of this loss. The pretrained models learn fast enough to reach
  it within 3 epochs.
- **Run 2 — one change, Dice computed once over the whole batch:** no collapse.

| epoch 5 (τ 0.5) | scratch U-Net | ResNet-34 | EfficientNet-B0 |
|---|---|---|---|
| train / val loss | 0.326 / 0.316 | 0.251 / 0.272 | 0.172 / 0.163 |
| gap (val − train) | −0.011 | +0.021 | −0.009 |
| foreground Dice | 0.275 | 0.343 | **0.439** |
| official score | 0.480 | 0.534 | **0.604** |
| presence macro F1 / accuracy | 0.285 / 0.832 | 0.351 / 0.892 | **0.401 / 0.918** |
| epoch-1 foreground Dice | 0.070 | 0.221 | 0.384 |
| peak GPU memory | 2.62 GB | **1.88 GB** | 2.66 GB |

- **Reading:**
  - Pretraining wins at epoch 5 (+0.054 official for ResNet-34 over scratch) and learns much faster: epoch-1
    foreground Dice 0.221 vs 0.070.
  - ResNet-34's generalisation gap is not tighter: its validation loss is slightly above its training loss, while
    the scratch model's is below. At 5 epochs neither model overfits much.
  - EfficientNet-B0 has 3.9× fewer parameters but the best score. It used *more* peak GPU memory than ResNet-34
    (2.66 vs 1.88 GB): depthwise-separable blocks save weights, but their expanded intermediate activations at
    128×800 cost memory. Fewer parameters does not mean less VRAM.
  - Run 1 supports DEC-004's design: in my own training loss the Dice term only counts pairs that contain a defect,
    so this all-empty shortcut cannot happen.
- **Form answers** come from run 2, because batch-wide Dice is the usual formulation of this loss.

## EXP-011 — Evaluation of all models on the holdout with common metrics, honesty checks and error analysis (2026-11-04)
- **Milestone:** 4 · Kaggle notebook `m4-evaluation` (scriptVersionId 365679721, 636 s, T4) · W&B runs
  `M4-eval-model1-scratch-unet-…`, `M4-eval-model2-unet-r34-cls-…`, `M4-eval-model3-unet-effb3-cls-…`,
  `M4-eval-ensemble-r34-effb3-…`, `M4-evaluation-analysis-1104-2142` (+ artifact `evaluation-tables`)
- **Why:** my models had been scored with different metrics in different notebooks; I had never checked how much
  tuning on the holdout inflates my numbers or whether small gains are real; and I had not looked at *what kind* of
  errors the final model makes. All models are loaded from their W&B artifacts and scored on the same 2,279 images
  with their own tuned post-processing (exactly as submitted).

| holdout (2,279 images) | Model 1 scratch | Model 2 ResNet-34 | Model 3 EfficientNet-B3 | ensemble |
|---|---|---|---|---|
| foreground Dice | 0.489 | 0.604 | **0.653** | 0.648 |
| empty accuracy | 0.792 | 0.949 | 0.940 | **0.958** |
| official score (0.7/0.2/0.1) | 0.621 | 0.718 | **0.751** | 0.749 |
| strict score | 0.580 | 0.708 | 0.739 | **0.741** |
| presence macro F1 | 0.449 | 0.719 | 0.746 | **0.753** |
| presence accuracy | 0.797 | 0.934 | 0.933 | **0.946** |
| presence F1 a / b / c / d | 0.37 / 0.22 / 0.61 / 0.60 | 0.63 / 0.56 / 0.86 / 0.82 | 0.68 / 0.60 / 0.83 / 0.88 | 0.69 / 0.59 / 0.88 / 0.86 |

  The strict numbers match the earlier notebooks exactly (0.5800 / 0.7077 / 0.7393 / 0.7408), so the pipeline is
  reproduced from the saved artifacts.

- **Is tuning on the holdout inflating my scores?** I tuned on one random half and scored the other half, then swapped:

| | tuned and scored on the full holdout | split-half (honest) | optimism |
|---|---|---|---|
| Model 1 | 0.5800 | 0.5762 | 0.004 |
| Model 2 | 0.7077 | 0.7049 | 0.003 |
| Model 3 | 0.7393 | 0.7347 | 0.005 |
| ensemble | 0.7408 | 0.7365 | 0.004 |

  The inflation is under 0.005 for every model, and the ranking does not change. So the gap between my holdout and
  the leaderboard (ratio 0.92–0.97) is **not** caused by over-tuned thresholds; it must come from differences
  between my holdout and the test images.

- **Which differences are real?** Paired bootstrap over holdout images (2,000 resamples, 95% interval):

| comparison | Δ strict | 95% interval | P(Δ ≤ 0) |
|---|---|---|---|
| pretrained recipe (Model 2) vs scratch (Model 1) | +0.128 | +0.118 to +0.138 | 0.000 |
| EfficientNet-B3 vs ResNet-34 encoder | +0.032 | +0.024 to +0.039 | 0.000 |
| ensemble vs EfficientNet-B3 alone | +0.002 | −0.003 to +0.007 | 0.27 |
| presence gate on vs off (Model 2) | +0.008 | +0.003 to +0.012 | 0.002 |
| horizontal-flip TTA vs none (Model 3) | +0.004 | +0.001 to +0.008 | 0.014 |

  The encoder, the gate and TTA are real (small but reliably positive) gains; the ensemble's holdout gain is **not**
  distinguishable from zero, even though it scored +0.007 higher on the leaderboard (SUB-006).

- **More flip views (Model 3, split-half strict):** none 0.7325 · horizontal 0.7347 · horizontal + vertical 0.7371 ·
  all four views (identity, h, v, h+v) **0.7433**. Using all four views is worth about +0.009 over what I submitted.

- **Error analysis (final ensemble):**

| class | positive pairs | missed completely | Dice when found | share of Dice loss from misses | false alarms on empty pairs | median false-alarm size |
|---|---|---|---|---|---|---|
| defect_a | 216 | 70 (32%) | 0.625 | 56% | 64 / 2,063 (3.1%) | 481 px |
| defect_b | 63 | 25 (40%) | 0.648 | 65% | 29 / 2,216 (1.3%) | 735 px |
| defect_c | 820 | 59 (7%) | 0.728 | 22% | 144 / 1,459 (9.9%) | 1,043 px |
| defect_d | 342 | 21 (6%) | 0.820 | 27% | 85 / 1,937 (4.4%) | 1,335 px |

  Detection rate by true defect size (<500 / 500–2k / 2k–8k / >8k px): a 0.58 / 0.82 / 0.75 / – ·
  b 0.57 / 0.62 / 1.00 / – · c 0.80 / 0.91 / 0.95 / 0.99 · d 0.43 / 0.84 / 0.98 / 0.97.
- **Reading:**
  - The two rare classes fail by **missing defects**: a third of defect_a and 40% of defect_b are not found at all,
    and those misses cause most of their Dice loss. Small defects (< 500 px) are found only about half the time.
  - The two common classes fail mostly at the **boundaries**: they are found 93–94% of the time and most of their
    Dice loss comes from imperfect overlap. When found, pixel recall is a little higher than pixel precision
    (c 0.78 vs 0.74), so masks are slightly too large.
  - False alarms are **not small specks**: the median false-alarm region is 480–1,335 px, bigger than any minimum
    area I can set without deleting real defects. defect_c has the most (10% of its empty pairs), matching its
    lowest empty accuracy. Removing them needs a better model, not more post-processing.
  - Next ideas this points to: four-view TTA (measured, +0.009); handling rare classes (more weight or sampling of
    defect_a/b images) for the misses.

## EXP-012 — Milestone 4 Q8/Q10: controlled 6-epoch runs on a 1,200-image subset (2026-11-07)
- **Milestone:** 4 · Kaggle notebook `m4-questions` (scriptVersionId 366665726, 449 s, T4) · W&B `M4-q10-R0…`,
  `M4-q10-R0b…`, `M4-q10-R1…`, `M4-q10-R2…`, `M4-questions-answers…`
- **Setup (fixed by the milestone):** first 1,200 image IDs in sorted order; 960 / 240 stratified split (the form's
  merge rule left `rare_other` with 1 image, which cannot be stratified, so I also merged the next-smallest group,
  `defect_a+defect_b`, 2 images); smp U-Net ResNet-34 ImageNet, 1 channel; AdamW 3e-4; batch 16; AMP; 6 epochs; my
  usual loss (0.5 BCE + 0.5 Dice on pairs with a defect); no augmentation; τ 0.5 (strict >), no area filter.
- **Runs (one change each from R0):** R0 constant LR, seed 42 · R0b = R0 with seed 7 (seed noise only) ·
  R1 = 1-epoch warm-up + cosine decay (this is also Q8) · R2 = bounded square-root sampler (weights from Q3).

| run | best official (epoch) | false-alarm rate on empty pairs at best epoch |
|---|---|---|
| R0 constant LR | 0.508 (6) | 47.7% |
| R0b seed 7 | 0.532 (5) | 35.6% |
| R1 warm-up + cosine | **0.558** (6) | **23.9%** |
| R2 √ sampler | 0.532 (6) | 26.7% |

  R1 per epoch (train loss / val loss / official): 0.802 / 0.721 / 0.276 · 0.634 / 0.571 / 0.415 · 0.512 / 0.482 / 0.471 ·
  0.444 / 0.453 / 0.517 · 0.402 / **0.415** / 0.547 · 0.376 / 0.417 / **0.558**.
- **Reading:**
  - Seed noise alone is 0.024 (R0 vs R0b), which is large for a 240-image validation set and 6 epochs.
  - Warm-up + cosine gains +0.050, just above 2 × noise (0.048); the square-root sampler gains +0.023, inside the
    noise. With one seed per setting even the noise estimate is noisy, so I treat R1's gain as likely but not proven.
  - The constant-LR runs are unstable: R0's empty accuracy jumps 0.79 → 0.52 between epochs 5 and 6. The cosine
    schedule lowers the LR at the end, and R1's curves settle smoothly.
  - In R1 the validation loss is lowest at epoch 5 but the official score is highest at epoch 6: loss and metric
    disagree, which is why I select checkpoints on the score (DEC-011).
  - I expected the sampler to *raise* false alarms (it shows the model fewer clean images, 29% instead of 48% of
    draws). It did not: R2 26.7% vs R0 47.7%. But R0 and R0b already differ by 12 points, so this comparison is
    dominated by run-to-run instability, not by the sampler.

## EXP-013 — Four-view flip TTA with re-tuned post-processing (2026-11-09)
- **Milestone:** 5 · Kaggle notebook `milestone-5` (scriptVersionId 367106278, 386 s, T4) · W&B `M5-tta4-tuning-1109-0543`
  (+ artifacts `unet-effb3-tta4-params`, `ensemble-r34-effb3-tta4-params`)
- **Why:** EXP-011 showed that averaging four flip views (identity, horizontal, vertical, both) scored higher than the
  two views I submitted, but that test reused the two-view thresholds. Here every pipeline gets its own tuned
  thresholds, minimum areas and gates, and is also checked with split-half tuning.
- **Rule set before running:** submit the four-view ensemble only if its split-half score beats the two-view
  ensemble's split-half score.

| pipeline | strict (tuned on full holdout) | strict (split-half) | official | presence macro F1 |
|---|---|---|---|---|
| EfficientNet-B3, 2 views | 0.7393 | 0.7347 | 0.7512 | 0.746 |
| EfficientNet-B3, 4 views | **0.7453** | **0.7433** | **0.7549** | 0.758 |
| ensemble, 2 views (submitted, SUB-006) | 0.7408 | 0.7365 | 0.7491 | 0.753 |
| ensemble, 4 views | 0.7448 | 0.7429 | 0.7529 | **0.759** |

  Four-view ensemble settings (τ / min area / gate): a 0.3 / 100 / 0.2 · b 0.4 / 0 / 0.3 · c 0.4 / 25 / 0.2 · d 0.4 / 300 / 0.0.
- **Reading:** four views add about +0.006 to +0.009 on the honest split-half score for both pipelines, and the
  ensemble passes my rule (0.7429 > 0.7365). With four views, EfficientNet-B3 alone and the ensemble are tied
  (0.7433 vs 0.7429) — the ensemble's extra value has shrunk to nothing on the holdout, as in EXP-011. Cost: twice the
  forward passes per model.
- **Leaderboard:** submitted as SUB-007 (2026-11-09): public score **0.69708**, up from 0.69073 (SUB-006). The
  holdout predicted a gain of +0.004 on the full-holdout strict score (0.7408 to 0.7448) and the leaderboard gained
  +0.006. On 2026-11-11 this put me at rank 139 of 1,280.

---

## EXP-014 — Control run and seed noise on the full holdout (2026-11-14)
- **Milestone:** 5 · Kaggle notebook `milestone-5-experiments` v6 (control, scriptVersionId 369508295, 1,505 s, T4) and
  v7 (seed 7, scriptVersionId 369508636) · W&B `M5-control-r34-10ep-1114-1742`, `M5-seed7-r34-10ep-1114-1743`
  (+ artifact `exp-control-r34-10ep`)
- **Why:** after SUB-007 I wanted to test changes aimed at the small-defect misses found in EXP-011. EXP-012
  measured seed noise of 0.024, but on a 240-image subset; I needed the noise on the full 2,279-image holdout
  before I could judge any change.
- **Setup:** the EXP-009 recipe (ResNet-34 + presence head, BCE + Dice, warm-up + cosine, 10 epochs), run twice
  with training seeds 42 and 7. The split always uses seed 42.
- **Rule set before the lever runs:** adopt a change only if its gain is more than twice the seed noise and its
  95% paired bootstrap interval against the control (2,000 resamples of holdout images) excludes zero.

| run | best gated strict@0.5 (epoch) | tuned τ + min area | tuned + gate |
|---|---|---|---|
| control, seed 42 | 0.6515 (10) | 0.6752 | **0.6897** |
| seed 7 | 0.6571 (10) | 0.6753 | **0.6933** |

- **Reading:** the seed noise is 0.0036, much smaller than the subset estimate, so the bar for a change is about
  +0.007. The control reproduces EXP-009 (0.6922) within that noise. Detection of defects under 500 pixels in the
  control: defect_a 0.444 (126 defects), defect_b 0.500 (28), defect_c 0.631 (65), defect_d 0.286 (7).

## EXP-015 — Square-root sampler on the full data (2026-11-14)
- **Milestone:** 5 · `milestone-5-experiments` v10 · W&B `M5-sqrt-r34-10ep-1114-2111`
- **Why:** defect_a and defect_b were missed completely in 32% and 40% of their images (EXP-011). The sampler from
  M4 Q3 (weight min(√(n_clean / n_group), 5) per defect combination) shows rare combinations more often. In EXP-012
  its +0.023 was inside the subset noise.
- **Result:** tuned + gate 0.6936 vs control 0.6897 (+0.0039). defect_b foreground Dice 0.349 → 0.422; detection of
  defect_b under 500 px 0.500 → 0.643. (The run stopped at a bug in the new comparison cell after training and
  tuning had finished, so it has no bootstrap interval; the bug was fixed for the later runs.)
- **Decision:** not adopted, the gain is the size of the seed noise. It does help the rarest class.

## EXP-016 — Input enlarged to 256 x 800 inside the model (2026-11-15)
- **Milestone:** 5 · `milestone-5-experiments` v16 (2,550 s) · W&B `M5-scale2x1-r34-10ep-1115-1714`
- **Why:** the encoder reduces the size 32 times, so the 128-pixel-high strip is only 4 cells high at the bottom of
  the U-Net and a small defect covers less than one cell. Doubling the height gives small defects more cells.
  The mask logits are shrunk back to 128 x 800, so loss, metric and RLE are unchanged.
- **Result:** tuned + gate 0.6942 vs control 0.6897: **+0.0046, 95% interval [−0.0019, +0.0110]**. Per class
  (foreground Dice / found): a 0.365 / 0.593 → 0.378 / 0.625, b 0.349 / 0.571 → 0.309 / 0.556,
  c 0.604 / 0.872 → 0.610 / 0.870, d 0.718 / 0.927 → 0.698 / 0.883.
- **Decision:** not adopted, the interval includes zero. The hypothesis that resolution causes the small-defect
  misses is not supported by this run.

## EXP-017 — EfficientNet-B4 encoder, full 30-epoch recipe (2026-11-18)
- **Milestone:** 5 · `milestone-5-experiments` v19 · W&B `M5-b4-30ep-1118-0955` (+ artifact `exp-b4-30ep`)
- **Why:** the encoder swap ResNet-34 → EfficientNet-B3 was my largest single gain (+0.032, EXP-006). B4 has
  20.23 M parameters against 13.16 M. Compared with Model 3 re-scored in the same run on the same images.
- **Result:** best gated strict@0.5 0.7154 (epoch 22; Model 3 had 0.7194 at epoch 25); tuned + gate **0.7400 vs
  0.7393** for Model 3 (which reproduced its M3 value exactly): **+0.0007, 95% interval [−0.0059, +0.0072]**.
  Foreground Dice B4 vs B3: a 0.418 / 0.424, b 0.396 / 0.373, c 0.687 / 0.688, d 0.780 / 0.767.
- **Decision:** not adopted, a tie. B4 reaches a lower training loss (0.114 vs 0.123) without a better holdout
  score, so the extra capacity does not generalise better here.

---

## EXP-018 — Which formula does the leaderboard use, and is the test set different? (2026-11-30)
- **Milestone:** 5 · `milestone-5-experiments` v21 (scriptVersionId 375909223) · W&B `M5-metric-shift-1130-0220`
- **Why:** my all-empty file scored 0.27337 on the leaderboard, but my strict and local scores both give 0.300 for it,
  and my final ensemble predicts a defect on 25.6% of test pairs against 15.8% of training pairs.
- **Method:** rebuilt SUB-003 to SUB-007 on the holdout; estimated the test share of defect pairs per class from my
  own test predictions corrected with the holdout true- and false-positive rates (no test labels); scored four
  candidate formulas with the holdout re-weighted to that mix and compared them with the six known leaderboard scores.
- **Result:** test share of defect pairs 26.0% (holdout 15.8%): a 18.8%, b 7.4%, c 42.9%, d 34.9% (holdout d 15.0%).
  Best formula: empty accuracy counted over all pairs, with the test mix (mean abs error 0.0313; strict 0.0372), but
  every formula still overestimates every submission. Re-tuning the post-processing for it: +0.0047 in-sample,
  −0.0004 on the unseen half.
- **Decision:** not adopted. The gap is a harder test set (about 0.03 lower), not a tuning problem.

## EXP-019 — ConvNeXt-small encoder, full 30-epoch recipe (2026-11-30)
- **Milestone:** 5 · `milestone-5-experiments` v24 · W&B `M5-convnext-30ep-1130-0223` (+ artifact `exp-convnext-30ep`)
- **Why:** both members of my ensemble share the U-Net decoder and similar CNN encoders, so they make similar errors;
  a different, newer encoder family should make different ones.
- **Result:** 53.56 M parameters, 277 s per epoch, best epoch 26; tuned + gate **0.7137** vs Model 3 0.7393:
  −0.0256 [−0.0333, −0.0178]. It finds more defect_a (0.694 vs 0.662).
- **Decision:** worse alone; tested as an ensemble member in EXP-020.

## EXP-020 — Choosing the final ensemble (2026-11-30)
- **Milestone:** 5 · `milestone-5-experiments` ensemble-selection version · W&B `M5-ensemble-select-...`
  (+ artifact `ensemble-final-params`)
- **Rule set before running:** each candidate is tuned on one half of the holdout and scored on the other (and
  swapped) with the EXP-018 formula and test mix; replace SUB-007's ensemble only for a gain of at least 0.003.

| ensemble (four views) | split-half score |
|---|---|
| **B3 + B4 + ConvNeXt** | **0.7533** |
| R34 + B3 + B4 + ConvNeXt | 0.7509 |
| B3 + B4 | 0.7487 |
| R34 + B3 + B4 | 0.7459 |
| B3 + ConvNeXt | 0.7428 |
| R34 + B3 (SUB-007) | 0.7377 |
| B3 alone | 0.7370 |
| B4 alone | 0.7348 |
| ConvNeXt alone | 0.7093 |

- **Reading:** +0.0156 over SUB-007's ensemble. ConvNeXt is the weakest model alone but adds the most to the
  average, because its mistakes differ. Settings (τ / min area / gate): a 0.4/100/0.0 · b 0.3/200/0.1 ·
  c 0.3/75/0.1 · d 0.3/300/0.0. Holdout strict 0.7593 (SUB-007: 0.7448).
- **Leaderboard:** SUB-008 (official notebook V31) **0.71107**, +0.014 over 0.69708, close to the +0.016 predicted.

## EXP-021 — More ensemble members: FPN decoder and ResNeXt-50 (2026-11-30)
- **Milestone:** 5 · `milestone-5-experiments` (FPN-B3 and ResNeXt-50 training versions, then ensemble selection
  version 34) · W&B `M5-resnext50-30ep-1130-1002`, `M5-fpn-b3-30ep-...`, `M5-ensemble-select-...`
- **Why:** EXP-020 showed that models making different mistakes help the average; an FPN decoder with EfficientNet-B3
  and a ResNeXt-50 U-Net are two more kinds of difference.
- **Result:** ResNeXt-50 alone 0.7188 (−0.0204 vs Model 3 [−0.0283, −0.0127]). Adding one member to SUB-008's
  ensemble (split-half score 0.7533): FPN-B3 0.7559 (+0.0026), ResNeXt-50 0.7529, ResNet-34 0.7509.
- **Decision:** none passes the +0.003 rule set before the run, so SUB-008 stays final.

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
| SUB-006 | 2026-11-01 | EXP-007 ensemble ResNet-34 + EfficientNet-B3 | per-class τ + min area + gate, flip TTA | 0.741 | 0.69073 |
| SUB-007 | 2026-11-09 | EXP-013 ensemble ResNet-34 + EfficientNet-B3, four views | re-tuned per-class τ + min area + gate, four-view flip TTA | 0.745 | 0.69708 |
| SUB-008 | 2026-11-30 | EXP-020 ensemble EfficientNet-B3 + B4 + ConvNeXt-small, four views | per-class τ + min area + gate tuned for the leaderboard formula and test mix | 0.759 | **0.71107** |
