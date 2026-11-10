"""Holdout metrics from per-pair pixel counts (pair = one image x one class)."""
import numpy as np

from config import CLASSES, H, W


def scores(pred_px: np.ndarray, inter: np.ndarray, gt_px: np.ndarray) -> dict:
    """pred_px, inter, gt_px: [N, 4] predicted, overlapping and true pixels per pair.

    official = 0.7 * foreground Dice + 0.2 * false-positive score + 0.1 * empty accuracy
    strict   = 0.7 * foreground Dice + 0.3 * empty accuracy   (any stray pixel on an empty pair = miss)
    """
    pos = gt_px > 0
    dice = np.where(pos, 2 * inter / np.maximum(pred_px + gt_px, 1), 0.0)
    fg, ea = dice[pos].mean(), (pred_px[~pos] == 0).mean()
    fp = 1 - (pred_px[~pos] / (H * W)).mean()
    hit = pred_px > 0
    tp, fpc, fn = (hit & pos).sum(0), (hit & ~pos).sum(0), (~hit & pos).sum(0)
    prec, rec = tp / np.maximum(tp + fpc, 1), tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    out = {"fg_dice": fg, "empty_acc": ea, "fp_score": fp, "official": 0.7 * fg + 0.2 * fp + 0.1 * ea,
           "strict": 0.7 * fg + 0.3 * ea, "presence_macro_f1": f1.mean(),
           "presence_accuracy": ((hit == pos).sum()) / hit.size}
    out.update({f"f1_{c}": f1[k] for k, c in enumerate(CLASSES)})
    return {k: float(v) for k, v in out.items()}
