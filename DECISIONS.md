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
- **Again?** Probably, but it is not yet backed by an experiment.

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
