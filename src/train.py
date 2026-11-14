"""Train one model on the stratified holdout split, keep the best epoch, tune post-processing on the holdout.

Recipe (Models 2 and 3): AdamW, 1 epoch linear warm-up then cosine decay, mixed precision, flips + brightness jitter,
loss = 0.5 BCE + 0.5 Dice (defect pairs) + 0.5 presence BCE, checkpoint = best strict score at tau 0.5 with gate 0.5.

Examples:
    python train.py --model efficientnet-b3                 # Model 3
    python train.py --model resnet34                        # Model 2
    python train.py --model resnet34 --no-pretrained        # pretraining ablation (EXP-008)
    python train.py --model resnet34 --epochs 2 --limit 64  # quick check that everything runs
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import CLASSES, H, OUT, SEED, W
from data import SurfaceDataset, holdout_split, load_rle_table
from inference import predict
from losses import total_loss
from metrics import scores
from models import build_model, split_output
from postprocess import final_mask, q, tune
from rle import rle_decode


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def holdout_masks(val_ids, rle_table):
    """[N, 4, H, W] bool ground truth for the holdout."""
    return np.stack([np.stack([rle_decode(rle_table.loc[i, c]) for c in CLASSES]) for i in val_ids]).astype(bool)


def pair_counts(seg, cls, gt, params):
    """Predicted / overlapping / true pixels per pair after post-processing (params: tau, min_area, cls_t per class)."""
    pred_px = np.zeros(gt.shape[:2], dtype=np.int64); inter = np.zeros_like(pred_px)
    for i in range(len(gt)):
        for k, c in enumerate(CLASSES):
            p = params.loc[c]
            m = final_mask(seg[i, k], None if cls is None else cls[i, k], p["tau"], int(p["min_area"]), p["cls_t"])
            pred_px[i, k], inter[i, k] = m.sum(), (m & gt[i, k]).sum()
    return pred_px, inter, gt.reshape(len(gt), len(CLASSES), -1).sum(-1)


def quick_strict(seg, cls, gt, tau=0.5, gate=0.5):
    """Strict score at a fixed threshold and gate, no area filter (used to pick the best epoch)."""
    fixed = pd.DataFrame({"tau": tau, "min_area": 0, "cls_t": gate if cls is not None else 0.0}, index=CLASSES)
    return scores(*pair_counts(seg, cls, gt, fixed))["strict"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet-b3", help="scratch | resnet34 | efficientnet-b3")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--out", default=str(OUT / "model"))
    ap.add_argument("--limit", type=int, default=0, help="use only this many train/val images (quick check)")
    args = ap.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rle_table = load_rle_table()
    train_ids, val_ids = holdout_split(rle_table)
    if args.limit:
        train_ids, val_ids = train_ids[:args.limit], val_ids[:max(args.limit // 4, 8)]
    train_loader = DataLoader(SurfaceDataset(train_ids, rle_table, augment=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True, drop_last=True,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(SurfaceDataset(val_ids, rle_table), batch_size=32, shuffle=False, num_workers=4)
    gt = holdout_masks(val_ids, rle_table)
    print(f"train {len(train_ids)} | val {len(val_ids)}")

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup, total = len(train_loader), args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); t0, running, seen = time.time(), 0.0, 0
        for images, masks, labels in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            images, masks, labels = (t.to(device, non_blocking=True) for t in (images, masks, labels))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                seg_logits, cls_logits = split_output(model(images))
            loss = total_loss(seg_logits, cls_logits, masks, labels)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
            running += loss.item() * len(images); seen += len(images)
        model.eval()
        seg, cls = predict([model], val_loader, device, tta="none")
        strict = quick_strict(seg, cls, gt)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_strict@0.5": strict, "time_s": time.time() - t0})
        print(history[-1])
        if strict > best:
            best = strict
            torch.save(model.state_dict(), out / "best.pt")
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    model.eval()
    seg, cls = predict([model], val_loader, device, tta="h")
    params = tune(seg, cls, gt)
    params.reset_index().to_csv(out / "postprocess_params.csv", index=False)
    print(params)
    print("holdout (tuned):", scores(*pair_counts(seg, cls, gt, params)))


if __name__ == "__main__":
    main()
