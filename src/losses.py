"""Training loss: 0.5 BCE + 0.5 soft Dice (Dice only on pairs that contain a defect) + 0.5 presence BCE."""
import torch
from torch import nn

bce = nn.BCEWithLogitsLoss()


def seg_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits, targets: [B, 4, H, W]. Dice is skipped on empty pairs so 'predict nothing' is not rewarded."""
    logits = logits.float()
    probs = logits.sigmoid()
    inter = (probs * targets).sum((-2, -1))
    denom = probs.sum((-2, -1)) + targets.sum((-2, -1))
    soft_dice = (2 * inter + 1e-6) / (denom + 1e-6)                       # [B, 4]
    positive = (targets.sum((-2, -1)) > 0).float()
    dice_loss = ((1 - soft_dice) * positive).sum() / positive.sum().clamp_min(1)
    return 0.5 * bce(logits, targets) + 0.5 * dice_loss


def total_loss(seg_logits, cls_logits, masks, labels, cls_weight=0.5):
    """Adds the image-level presence loss when the model has a presence head."""
    loss = seg_loss(seg_logits, masks)
    if cls_logits is not None:
        loss = loss + cls_weight * bce(cls_logits.float(), labels)
    return loss
