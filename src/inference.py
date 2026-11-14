"""Predict with flip TTA (one model or an ensemble), post-process and write submission.csv.

Example (final submission, two models, four flip views):
    python inference.py --model efficientnet-b3=/path/b3.pt --model resnet34=/path/r34.pt \
                        --params ensemble_params.csv --tta hvb --out /kaggle/working/submission.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import CLASSES, DATA, H, W
from data import TestDataset
from models import build_model, split_output
from postprocess import final_mask
from rle import rle_encode

VIEWS = {"none": [None], "h": [None, [-1]], "hvb": [None, [-1], [-2], [-2, -1]]}   # flip dims on [B, 1, H, W]


@torch.no_grad()
def predict_batch(models, x, tta="h"):
    """x [B, 1, H, W] -> mask probabilities as uint8 [B, 4, H, W] and presence probabilities [B, 4] (or None).

    Each model averages its TTA views (flipping each prediction back first); models are then averaged.
    """
    amp = x.is_cuda
    seg_sum, cls_sum, has_cls = 0, 0, False
    for model in models:
        p_sum, c_sum = 0, 0
        for dims in VIEWS[tta]:
            xv = torch.flip(x, dims=dims) if dims else x
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                s, c = split_output(model(xv))
            s = s.float().sigmoid()
            p_sum = p_sum + (torch.flip(s, dims=dims) if dims else s)
            if c is not None:
                has_cls, c_sum = True, c_sum + c.float().sigmoid()
        seg_sum = seg_sum + (p_sum / len(VIEWS[tta]) * 255).round().to(torch.int32)
        cls_sum = cls_sum + (c_sum / len(VIEWS[tta]) if has_cls else 0)
    n = len(models)
    seg = ((seg_sum + n // 2) // n).to(torch.uint8).cpu().numpy()
    cls = (cls_sum / n).cpu().numpy() if has_cls else None
    return seg, cls


def predict(models, loader, device, tta="h"):
    """Run predict_batch over a whole loader (images first in each batch)."""
    segs, clss = [], []
    for batch in tqdm(loader, desc=f"predict tta={tta}", leave=False):
        seg, cls = predict_batch(models, batch[0].to(device), tta)
        segs.append(seg); clss.append(cls)
    return np.concatenate(segs), (np.concatenate(clss) if clss[0] is not None else None)


def load_models(specs, device):
    """specs like ['efficientnet-b3=/path/best.pt', 'resnet34=/path/best.pt']."""
    models = []
    for spec in specs:
        name, path = spec.split("=", 1)
        model = build_model(name, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.to(device).eval())
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="encoder=checkpoint, repeat for an ensemble")
    ap.add_argument("--params", required=True, help="CSV with class, tau, min_area, cls_t")
    ap.add_argument("--tta", default="h", choices=list(VIEWS))
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(args.model, device)
    params = pd.read_csv(args.params).set_index("class").loc[CLASSES]
    if "cls_t" not in params:
        params["cls_t"] = 0.0
    sample = pd.read_csv(DATA / "sample_submission.csv")
    test_ids = sample["image_id"].unique()
    loader = DataLoader(TestDataset(test_ids), batch_size=32, shuffle=False, num_workers=2)

    pred_rle = {}
    for x, idx in tqdm(loader, desc="test"):
        seg, cls = predict_batch(models, x.to(device), args.tta)
        for j, i in enumerate(idx.numpy()):
            for k, c in enumerate(CLASSES):
                p = params.loc[c]
                mask = final_mask(seg[j, k], None if cls is None else cls[j, k], p["tau"], int(p["min_area"]), p["cls_t"])
                pred_rle[(test_ids[i], c)] = rle_encode(mask.astype(np.uint8))

    sub = sample.copy()
    sub["mask_rle"] = [pred_rle[(i, c)] or " " for i, c in zip(sub.image_id, sub.defect_type)]
    assert len(sub) == len(sample) and list(sub.columns) == list(sample.columns)
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out} | pairs predicted empty: {(sub.mask_rle.str.strip() == '').mean():.4f}")


if __name__ == "__main__":
    main()
