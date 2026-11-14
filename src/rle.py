"""Run-length encoding used by the competition: 1-based starts, column-major (Fortran) pixel order."""
import numpy as np

from config import H, W


def rle_decode(rle: str, h: int = H, w: int = W) -> np.ndarray:
    """'start length start length ...' -> uint8 mask [h, w]. Runs past the canvas are clipped."""
    flat = np.zeros(h * w, dtype=np.uint8)
    if rle and rle.strip():
        t = np.asarray(rle.split(), dtype=np.int64)
        for start, length in zip(t[0::2] - 1, t[1::2]):
            flat[start:min(start + length, h * w)] = 1
    return flat.reshape(h, w, order="F")


def rle_encode(mask: np.ndarray) -> str:
    """mask [h, w] (0/1) -> RLE string; an empty mask gives ''."""
    padded = np.concatenate([[0], mask.flatten(order="F"), [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1        # 1-based positions where the value changes
    runs[1::2] -= runs[0::2]                                  # end positions -> run lengths
    return " ".join(map(str, runs))
