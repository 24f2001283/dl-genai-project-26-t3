---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
---

# SurfaceGuard AI: steel surface defect segmentation

Gradio demo of my final model for the Kaggle competition "SurfaceGuard AI: Industrial Surface Anomaly
Segmentation" (IITM BS Data Science, Deep Learning & GenAI Project, T3-2026).

- **Input:** a 128×800 grayscale steel-surface image (other sizes are resized).
- **Output:** the image with predicted defect regions coloured per type, a per-type table (presence
  probability, mask pixels), and the masks in the competition's run-length encoding.
- **Model:** ensemble of U-Net ResNet-34 and U-Net EfficientNet-B3, each with an image-level presence
  classifier; four-view flip test-time augmentation; per-class threshold, minimum area and presence gate
  tuned on a 2,279-image holdout. Public leaderboard score 0.69708.

## Running

The weights and tuned settings are loaded from my W&B artifacts (`unet-effb3-cls`, `unet-r34-cls`,
`ensemble-r34-effb3-tta4-params`), so the Space needs a `WANDB_API_KEY` secret.

Locally:

```bash
pip install -r requirements.txt gradio
export WANDB_API_KEY=...
python app.py
```

Code and experiments: https://github.com/24f2001283/dl-genai-project-26-t3
