"""Loss and evaluation metrics for soft developed maps and hard masks."""
import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """BCE-with-logits + soft Dice loss; works with soft (0-1) targets.

    BCE fits every pixel's developed fraction; the Dice term keeps small or
    sparse features (thin lines, dots) from being swamped by the background.
    """

    def __init__(self, dice_weight=1.0, eps=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits, target):
        logits = logits.float()
        prob = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (prob * target).sum(dims)
        dice = (2 * inter + self.eps) / (prob.sum(dims) + target.sum(dims) + self.eps)
        return self.bce(logits, target) + self.dice_weight * (1 - dice).mean()


def soft_iou(a, b):
    """Per-sample soft (Ruzicka) IoU of maps in [0, 1]: sum(min) / sum(max).

    Equals the ordinary IoU for binary maps. Both empty -> 1.
    """
    dims = tuple(range(1, a.ndim))
    num = torch.minimum(a, b).sum(dims).float()
    den = torch.maximum(a, b).sum(dims).float()
    return torch.where(den > 0, num / den.clamp(min=1e-12), torch.ones_like(den))


def iou_dice(pred, target):
    """Per-sample IoU and Dice of boolean masks shaped (B, ..., H, W).

    When both masks are empty the prediction is perfect, so IoU = Dice = 1
    (same convention as twinlitho.sim.metrics).
    """
    pred, target = pred.bool(), target.bool()
    dims = tuple(range(1, pred.ndim))
    inter = (pred & target).sum(dims).float()
    union = (pred | target).sum(dims).float()
    total = pred.sum(dims).float() + target.sum(dims).float()
    iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    dice = torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total))
    return iou, dice


def soft_iou_against_target(maps, target):
    """Soft IoU of every developed map in (N, H, W) against one binary (H, W) target."""
    return soft_iou(maps.float(), target.float().expand_as(maps))
