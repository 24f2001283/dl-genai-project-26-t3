# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Hiruthik Sudhakar · 24f2001283** · IITM BS — Introduction to DL and GenAI Project (BSDA2001P), T3-2026

Kaggle competition: [industrial-surface-defect-detection](https://www.kaggle.com/competitions/industrial-surface-defect-detection) ·
Experiment tracking: W&B entity `24f2001283-indian-institute-of-technology-madras`, project `24f2001283-t32026`

## Problem
Each image is a 128 × 800 grey strip of a steel surface. For every image the task is to segment four defect types
(`defect_a` … `defect_d`); an image can have none, one or several types, and masks are stored as run-length encodings.
The score is `0.7 × foreground Dice + 0.2 × false-positive score + 0.1 × empty accuracy`, so stray pixels on the 84% of
image–class pairs that are empty are expensive.

## Results
Holdout = stratified 20% of the training images (2,279 images), scored with each model's tuned post-processing.

| model | what it is | holdout official | holdout strict | presence macro F1 | public LB |
|---|---|---|---|---|---|
| Model 1 | own U-Net from scratch (7.76 M params) | 0.621 | 0.580 | 0.449 | 0.56329 |
| Model 2 | U-Net, ImageNet ResNet-34 encoder + presence head | 0.718 | 0.708 | 0.719 | 0.65208 |
| Model 3 | U-Net, ImageNet EfficientNet-B3 encoder + presence head | **0.751** | 0.739 | 0.746 | 0.68352 |
| Ensemble | mean of Model 2 and Model 3 probabilities | 0.749 | 0.741 | 0.753 | 0.69073 |
| SUB-007 | ensemble + four-view flip TTA, post-processing re-tuned (EXP-013) | 0.753 | 0.745 | 0.759 | 0.69708 |
| Final system | ensemble EfficientNet-B3 + B4 + ConvNeXt-small, four views (EXP-020) | - | **0.759** | - | **0.71107** |

`strict` counts an empty pair as wrong if any pixel is predicted; it tracks the leaderboard better than the
pixel-fraction version and is what I tuned on. Full experiment log: [EXPERIMENTS.md](EXPERIMENTS.md) (EXP-001 to EXP-020);
design decisions with evidence: [DECISIONS.md](DECISIONS.md).

Main findings (all measured on the holdout, see EXP-008 to EXP-011):
- ImageNet pretraining: +0.039 over the same network with random weights; the training recipe mattered even more.
- Loss: BCE + Dice beats BCE alone (defect_b Dice 0) and Dice alone (stray pixels on clean images).
- Encoder: EfficientNet-B3 beats ResNet-34 by +0.032 (95% bootstrap interval +0.024 to +0.039).
- Four flip views instead of two add about +0.006 to +0.009 on the split-half score; the rule for submitting it was fixed before running (EXP-013).
- Rare classes fail by missing defects (defect_b 40% missed); common classes fail at the boundaries.

Final submission (SUB-007): public leaderboard **0.69708**, rank 139 of 1,280 on 2026-11-11.

## Pipeline
1. **Data** — decode RLE masks (1-based, column-major), per-image z-score, stratified 80/20 split on the defect combination.
2. **Model** — U-Net (128 × 800 native resolution, 1 input channel, 4 sigmoid outputs) plus an image-level presence head.
3. **Training** — AdamW, 1-epoch warm-up + cosine decay, mixed precision, flips + brightness/contrast jitter,
   loss `0.5·BCE + 0.5·Dice (defect pairs only) + 0.5·presence BCE`, best epoch chosen on the strict score.
4. **Post-processing** — per class: probability threshold, minimum connected-component area, presence gate,
   tuned on the holdout.
5. **Inference** — four-view flip test-time augmentation (as is, left-right, top-bottom, both), average the two models, post-process, RLE-encode.

## Repository
The main notebook is `notebooks/final_notebook.ipynb`, the latest version of my official Kaggle notebook
`DL-24f2001283-notebook-t32026`. It holds the whole project in 29 parts, in the order I did it, each with its
real outputs and the Kaggle notebook and version they come from: data analysis, the baseline, post-processing,
my three models, the ablations, every milestone's questions, the evaluation, four-view TTA, the experiments after
the viva and the choice of the final ensemble. Part 29 is the final pipeline in one runnable piece (official
notebook version 31: EfficientNet-B3 + B4 + ConvNeXt-small, holdout strict 0.7593, leaderboard 0.71107, SUB-008). The `notebooks/milestone-N/`
folders keep each part as a separate notebook.

```
src/                  scripts (run from inside src/)
  config.py           paths, classes, image size, split and tuning settings
  rle.py              RLE decode / encode
  data.py             annotations, stratified split, Dataset classes
  models.py           Model 1 (own U-Net) and smp U-Net with presence head
  losses.py           BCE + Dice (+ presence) loss
  metrics.py          official / strict score, Dice, empty accuracy, presence F1
  postprocess.py      threshold, minimum area, gate; per-class tuning grid
  train.py            train one model, keep the best epoch, tune post-processing
  inference.py        flip TTA, ensembling, submission.csv
notebooks/final_notebook.ipynb   the main notebook: the whole project in one place, with outputs
notebooks/milestone-N/   the experiment history: the Kaggle notebooks for each milestone, with outputs and notes
deployment/           Streamlit app (streamlit_app.py) and an equivalent Gradio app (app.py)
reports/              final project report (PDF)
EXPERIMENTS.md        every experiment with its numbers and W&B run
DECISIONS.md          every design decision and its evidence
requirements.txt
```

## Setup
The notebooks were run on Kaggle (T4 GPU) with the competition data attached at
`/kaggle/input/competitions/industrial-surface-defect-detection/public`. Locally:
```bash
pip install -r requirements.txt
# put train/, test/, train.csv and sample_submission.csv in one folder and set DATA in src/config.py
```

## Reproducing
```bash
cd src
python train.py --model efficientnet-b3 --out ../runs/effb3        # Model 3
python train.py --model resnet34 --out ../runs/r34                 # Model 2
python train.py --model resnet34 --no-pretrained --out ../runs/r34-random   # pretraining ablation
python inference.py --model efficientnet-b3=../runs/effb3/best.pt --model resnet34=../runs/r34/best.pt \
                    --params ensemble_params.csv --tta hvb --out submission.csv
```
Model 1 was trained in `notebooks/milestone-2/unet-scratch-training.ipynb` (15 epochs, constant LR 1e-3, flips only);
`train.py --model scratch` trains the same network with the newer recipe. Every model checkpoint and its tuned
post-processing are also stored as W&B artifacts (`unet-scratch`, `unet-r34-cls`, `unet-effb3-cls`,
`ensemble-r34-effb3-params`, and for the final system `unet-effb3-tta4-params`, `ensemble-r34-effb3-tta4-params`), which is what the
Kaggle submission notebooks load.

## Deployment
The final system runs as a Streamlit app: https://dl-genai-project-26-t3-hiru.streamlit.app/ (upload a steel image, get
the overlay, a table and the RLE string). `deployment/streamlit_app.py` downloads the models from the W&B artifacts above
using a `WANDB_API_KEY` secret; `deployment/app.py` is the same pipeline as a Gradio app.
