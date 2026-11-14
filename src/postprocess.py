"""Probability map -> final mask: per-class threshold, minimum component area, presence gate; and the tuning grid."""
import cv2
import numpy as np
import pandas as pd

from config import CLASSES, CLS_TS, MIN_AREAS, TAUS


def q(tau: float) -> int:
    """Probabilities are stored as uint8 (p * 255); threshold in the same units."""
    return int(np.ceil(tau * 255))


def final_mask(prob_q: np.ndarray, cls_p, tau: float, min_area: int, cls_t: float) -> np.ndarray:
    """prob_q [H, W] uint8, cls_p presence probability (or None) -> bool mask [H, W]."""
    if cls_p is not None and cls_p < cls_t:                               # presence gate: whole mask off
        return np.zeros(prob_q.shape, dtype=bool)
    b = (prob_q >= q(tau)).astype(np.uint8)
    if min_area > 0 and b.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        small = np.where(st[:, cv2.CC_STAT_AREA] < min_area)[0]
        b[np.isin(lab, small[small > 0])] = 0                             # drop components smaller than min_area
    return b.astype(bool)


def tune(seg: np.ndarray, cls, gt: np.ndarray) -> pd.DataFrame:
    """Grid search per class on the strict score.

    seg [N, 4, H, W] uint8 probabilities, cls [N, 4] presence probabilities or None, gt [N, 4, H, W] bool.
    Returns one row per class with tau, min_area, cls_t.
    """
    gt_px = gt.reshape(len(gt), len(CLASSES), -1).sum(-1)
    total_pos, total_empty = int((gt_px > 0).sum()), int((gt_px == 0).sum())
    NA, NT = np.array(MIN_AREAS), np.array(CLS_TS if cls is not None else [0.0])
    best = {}
    for k, c in enumerate(CLASSES):
        pos, top = gt_px[:, k] > 0, (-1.0, None)
        for tau in TAUS:
            fg = np.zeros((len(NA), len(NT))); ok = np.zeros((len(NA), len(NT)))
            for i in range(len(seg)):
                b = (seg[i, k] >= q(tau)).astype(np.uint8)
                if b.any():
                    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
                    areas = st[1:, cv2.CC_STAT_AREA]
                    ov = np.bincount(lab[gt[i, k]], minlength=n)[1:] if pos[i] else np.zeros_like(areas)
                    keep = areas[None, :] >= NA[:, None]                  # [n_min_areas, n_components]
                    pred_px, inter = (keep * areas).sum(1), (keep * ov).sum(1)
                else:
                    pred_px = inter = np.zeros(len(NA))
                gate = ((cls[i, k] if cls is not None else 1.0) >= NT).astype(float)
                pp, ii = pred_px[:, None] * gate[None, :], inter[:, None] * gate[None, :]
                if pos[i]:
                    fg += 2 * ii / (pp + gt_px[i, k])
                else:
                    ok += pp == 0
            score = 0.7 * fg / max(total_pos, 1) + 0.3 * ok / max(total_empty, 1)
            a, t = np.unravel_index(np.argmax(score), score.shape)
            if score[a, t] > top[0]:
                top = (score[a, t], {"tau": tau, "min_area": int(NA[a]), "cls_t": float(NT[t])})
        best[c] = top[1]
    return pd.DataFrame(best).T.loc[CLASSES].rename_axis("class")
