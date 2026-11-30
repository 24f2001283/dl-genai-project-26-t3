# Decisions

Each decision records what I chose, why, the evidence, and whether I would choose it again.

## DEC-001 — Train at native 128×800, no resizing (2026-10-20)
- **Why:** resizing to a square 256×256 stretches the height 2× and squeezes the width to 0.32×, a 6.25× distortion
  (Milestone 1 Q5). Many defects are thin, so squeezing the width could erase them.
- **Alternatives:** square resize (standard for natural images); random crops of the strip.
- **Evidence:** Q5 numbers; smallest defect_b blob is only 93 pixels (Q10).
- **Again?** Yes. Crops may still be worth testing later for speed.

## DEC-002 — Four independent sigmoid outputs (2026-10-20)
- **Why:** an image can contain several defect types (1,198 images have 2–3 types), so a single label per image
  is impossible. Each class is treated as its own yes/no question per pixel.
- **Alternatives:** softmax over 5 classes (background + 4). It would also be valid here because no pixel ever has
  two labels (Q3 / Milestone 2 Q6: 0 overlapping pixels).
- **Why not softmax:** sigmoids match how the labels are stored (one mask per class) and allow a separate threshold
  per class, which became important in DEC-006.
- **Again?** Yes.

## DEC-003 — Stratified 80/20 holdout on the defect-combination string (2026-10-20)
- **Why:** defect_b is in only 313 images (2.75%). A random split could leave very few in validation and make its
  score noisy. Stratifying on all 15 combinations keeps each one at 80/20.
- **Evidence:** the split has exactly 63 defect_b images in validation (the ideal 62.6).
- **Detail:** the split is by image, so no image appears in both sets.
- **Again?** Yes. 5-fold cross-validation would be more reliable but costs 5× GPU time.

## DEC-004 — Loss = 0.5·BCE + 0.5·soft Dice (2026-10-20)
- **Why:** defect pixels are a tiny fraction of each image and 84% of image–class pairs are empty. BCE alone is
  dominated by background; Dice measures overlap with the defect itself. BCE keeps empty images empty, Dice
  pushes for good overlap — similar to how the competition score is built (70% Dice, 30% empty pairs).
- **Alternatives:** BCE only, Dice only, focal loss, class-weighted BCE.
- **Evidence:** not yet tested against alternatives — planned for Milestone 3.
  **Update 2026-11-02 (EXP-009):** tested at 10 epochs — BCE 0.625, Dice 0.670, BCE + Dice **0.692** holdout strict.
  BCE alone gives defect_b foreground Dice 0; Dice alone leaves specks on empty pairs.
- **Again?** Yes, now backed by EXP-009.

## DEC-005 — Choose models and settings with the strict holdout score (2026-10-24)
- **Why:** my local score said 0.596 but the leaderboard gave 0.434. Re-scoring the same predictions so that any
  stray pixel on an empty pair counts as a miss gave 0.470, which is much closer.
- **Evidence:** SUB-002 predicted 0.52–0.53, scored 0.527. SUB-003 predicted 0.53–0.54, scored 0.563.
  The strict score ranked every model correctly, though the leaderboard/strict ratio varies (0.925–0.971).
- **Again?** Yes — use it to compare options, not to forecast the exact leaderboard number.

## DEC-006 — Per-class threshold + minimum-area filter, tuned on the holdout (2026-10-24)
- **Why:** even the best single threshold left stray specks on most empty pairs. Rare classes need stricter
  thresholds, and real defects are usually larger than noise specks.
- **How:** grid of thresholds 0.3–0.9 × minimum areas 0–1200 px per class, picked on the strict holdout score,
  never on the leaderboard.
- **Evidence:** holdout strict 0.470 → 0.570; leaderboard 0.434 → 0.527 with the same model.
- **Cost:** some small real defects are removed (defect_b foreground Dice 0.20), a deliberate trade-off because
  empty pairs vastly outnumber positive ones.
- **Again?** Yes. The tuned values should be re-checked for every new model (they differed for the scratch model).

## DEC-007 — Flip augmentation only (2026-10-25)
- **Why:** a flipped steel strip is still a realistic strip, so horizontal and vertical flips add variety without
  changing what a defect looks like. 90° rotations would turn a 128×800 strip into 800×128.
- **Evidence:** the scratch model (with flips) scored best so far, but flips were not tested in isolation.
- **Again?** Yes; brightness/contrast changes are a candidate to test next.

## DEC-008 — Image-level classification head + presence gate (2026-10-26)
- **Why:** after per-class filtering, stray specks on empty pairs were still my biggest loss: only 32% of defect_c's
  empty pairs stayed empty (EXP-002). Whether a defect type is present is an image-level question, so I added a small
  head on the encoder that answers it, and at inference a mask is kept only if that probability passes a per-class
  threshold.
- **Alternatives:** a larger minimum area (also deletes real small defects); a separate classifier model (more
  training time and another model to maintain).
- **Evidence:** gate on vs off with the same model: holdout strict 0.7001 → 0.7077 (+0.008). The tuned gate
  thresholds are low (0.2, and 0.0 = off for defect_d), so the gate removes only the clearest false alarms.
- **Again?** Yes, it is cheap. But most of the gain in empty accuracy came from the new training recipe, not from the
  gate itself (EXP-005).

## DEC-009 — 30 epochs, AdamW lr 5e-4, 1-epoch warm-up + cosine decay (2026-10-26)
- **Why:** the scratch model was still improving at its last epoch (15) and EXP-001's validation loss jumped at
  epochs 5–6 with a constant lr of 1e-3. A lower peak lr that decays to zero should let training settle instead of
  bouncing; the short warm-up protects the pretrained weights from large first updates.
- **Evidence:** EXP-005's best epoch was 27 and the score was flat afterwards, so 30 epochs is about right for this
  recipe. Not tested in isolation (bundled with DEC-008/010).
- **Again?** Yes.

## DEC-010 — Add brightness/contrast jitter to the flips (2026-10-26)
- **Why:** DEC-007 left this as the next candidate. Milestone 1 Q6 showed that defect_d barely differs in brightness
  from its background (Cohen's d ≈ 0.05), so defects are recognised by shape and texture, not absolute brightness.
  Changing brightness/contrast slightly (×0.85–1.15, ±0.05) therefore keeps every label correct while making the
  model less sensitive to lighting differences between strips.
- **Evidence:** not tested in isolation (bundled in EXP-005).
- **Again?** Yes; a clean test would need one run without it.

## DEC-011 — Pick the checkpoint by the strict score, not by validation loss (2026-10-26)
- **Why:** validation loss is an average over pixels, so a few stray pixels on an empty pair barely change it, while
  the leaderboard counts that whole pair as wrong (DEC-005). I now score the holdout after every epoch with the
  strict score (τ 0.5, gate 0.5) and keep the best epoch.
- **Cost:** the holdout is now used three times (choosing the epoch, tuning post-processing, comparing models), so my
  tuned holdout scores are somewhat optimistic. The leaderboard is my independent check.
- **Again?** Yes, but I want a split-half check (tune on one half of the holdout, score the other half).

## DEC-012 — Cache the training images and masks in RAM (2026-10-26)
- **Why:** 30 epochs would have been slow while reading and RLE-decoding every image from disk each epoch. Decoding
  once (~1.2 GB images + ~4.7 GB masks) brought an epoch to about 120 s on a T4.
- **Effect on results:** none intended — the same images and masks reach the model; it only changes speed.
- **Again?** Yes, the data fits in Kaggle's RAM.

## DEC-013 — Horizontal-flip test-time augmentation (2026-10-26)
- **Why:** the model was trained with flips, so a flipped strip is an equally valid view. Averaging the prediction on
  the image and on its mirror (flipped back) should smooth out errors that depend on position.
- **Evidence:** holdout strict@0.5 with gate 0.5: 0.683 → 0.689 (+0.006), same model.
- **Cost:** inference takes twice as long (still well within Kaggle limits).
- **Again?** Yes. A vertical-flip view is untested.

## DEC-014 — Model 3: same recipe, only the encoder changes to EfficientNet-B3 (2026-10-29)
- **Why:** EXP-005 stopped improving at epoch 27, so more epochs will not help, and the two rarest classes are still
  weakest (foreground Dice a 0.40, b 0.38). A stronger pretrained encoder may extract better features for small
  defects. Keeping everything else identical means any difference can be credited to the encoder. A different
  encoder family should also make different mistakes, which is what averaging two models needs.
- **Plan:** compare ResNet-34, EfficientNet-B3 and their 50/50 probability average on the holdout with the strict
  score; submit only if the average beats 0.7077. Weights are fixed at 0.5 so that I do not tune yet another value on
  the holdout.
- **Evidence:** EXP-006/007 — EfficientNet-B3 alone 0.7393 vs ResNet-34 0.7077 (+0.032); the average 0.7409
  (+0.0016 over B3 alone).


## DEC-015 — Rule for adopting a change after the final submission, and keeping SUB-007 (2026-11-14)
- **Why:** with a single holdout, small differences between runs can be noise. EXP-012's noise estimate came from a
  240-image subset, so I measured it again on the full holdout before testing anything (EXP-014: 0.0036).
- **Rule (set before the runs):** adopt a change only if its gain is more than twice the seed noise and the 95%
  paired bootstrap interval against its control excludes zero.
- **Evidence:** square-root sampler +0.0039 (EXP-015), input 256 x 800 +0.0046 [−0.0019, +0.0110] (EXP-016),
  EfficientNet-B4 +0.0007 [−0.0059, +0.0072] vs Model 3 (EXP-017). None passes.
- **Decision:** the final system stays the four-view ensemble of SUB-007 (leaderboard 0.69708).

## DEC-016 — One main notebook (2026-11-20)
- **Why:** after the first viva the feedback was that my work was spread over many Kaggle notebooks.
- **Decision:** `notebooks/final_notebook.ipynb`, the latest version of the official notebook, holds every milestone
  notebook in order with its real outputs (29 parts, each naming its Kaggle notebook and version). Part 29 is the
  final pipeline in one runnable piece (official notebook version 31, SUB-008), with training behind `RUN_TRAINING`
  because it does not fit in one session; it re-scored the final system at 0.7593 and wrote the SUB-008 submission.

## DEC-017 — Final ensemble: EfficientNet-B3 + B4 + ConvNeXt-small (2026-11-30)
- **Why:** EXP-018 showed the leaderboard gap comes from a harder test set, so post-processing could not close it;
  the only remaining lever was a better model average. My two members shared a decoder and made similar mistakes.
- **Evidence:** EXP-020 split-half score 0.7533 vs 0.7377 for SUB-007's ensemble (+0.0156, rule: at least +0.003);
  leaderboard 0.69708 → 0.71107 (SUB-008).
- **Cost:** three models and four views = twelve forward passes per image; inference still under 5 minutes on a T4.
