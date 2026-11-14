"""Paths and constants shared by every script."""
from pathlib import Path

DATA = Path("/kaggle/input/competitions/industrial-surface-defect-detection/public")
OUT = Path("/kaggle/working")

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800                       # every image is a 128 x 800 grey strip
SEED = 42
VAL_FRACTION = 0.20                   # stratified 80/20 holdout -> 9,114 / 2,279 images

# post-processing search grid (tuned per class on the holdout)
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_AREAS = [0, 25, 50, 100, 150, 200, 300, 500, 800, 1200]
CLS_TS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
