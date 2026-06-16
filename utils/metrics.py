"""
Loss functions and evaluation metrics for segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Dice Loss
# ---------------------------------------------------------------------------

class DiceLoss(nn.Module):
    """
    Patch-wise Dice loss as used in MedNCA.

    If patch_size > 0, the prediction and target are divided into
    non-overlapping patches and Dice is computed per-patch then averaged.
    This provides more granular supervision for small lesion regions.

    Args:
        smooth:     epsilon to avoid zero division
        patch_size: if > 0, compute patch-wise Dice; else global Dice
    """

    def __init__(self, smooth: float = 1e-6, patch_size: int = 0):
        super().__init__()
        self.smooth = smooth
        self.patch_size = patch_size

    def _dice(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Elementwise Dice over last two dims (H, W)."""
        intersection = (pred * target).sum(dim=(-2, -1))
        union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
        return 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, 1, H, W) — raw model outputs (before sigmoid)
            targets: (B, 1, H, W) — binary masks in [0, 1]
        Returns:
            scalar loss
        """
        pred = torch.sigmoid(logits)

        if self.patch_size <= 0:
            return self._dice(pred, targets).mean()

        # Patch-wise Dice
        B, C, H, W = pred.shape
        ps = self.patch_size
        # Pad to divisible
        pad_h = (ps - H % ps) % ps
        pad_w = (ps - W % ps) % ps
        if pad_h > 0 or pad_w > 0:
            pred    = F.pad(pred,    (0, pad_w, 0, pad_h))
            targets = F.pad(targets, (0, pad_w, 0, pad_h))

        _, _, Hp, Wp = pred.shape
        nph, npw = Hp // ps, Wp // ps

        # Unfold into patches: (B, C, nph, npw, ps, ps)
        pred_p = pred.unfold(2, ps, ps).unfold(3, ps, ps)
        tgt_p  = targets.unfold(2, ps, ps).unfold(3, ps, ps)

        # Flatten patches: (B * C * nph * npw, ps, ps)
        pred_p = pred_p.contiguous().reshape(-1, ps, ps)
        tgt_p  = tgt_p.contiguous().reshape(-1, ps, ps)

        intersection = (pred_p * tgt_p).sum(dim=(-2, -1))
        union = pred_p.sum(dim=(-2, -1)) + tgt_p.sum(dim=(-2, -1))
        dice_per_patch = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)
        return dice_per_patch.mean()


class MultiLevelDiceLoss(nn.Module):
    """
    Combined Dice loss for multilevel outputs.
    Weights coarse and fine predictions separately.

    Args:
        coarse_weight:  loss weight for coarse (Level 1) output
        fine_weight:    loss weight for fine   (Level 2) output
        patch_size:     patch size for patch-wise Dice
    """

    def __init__(
        self,
        coarse_weight: float = 0.4,
        fine_weight: float = 1.0,
        patch_size: int = 64,
    ):
        super().__init__()
        self.coarse_weight = coarse_weight
        self.fine_weight   = fine_weight
        self.dice = DiceLoss(patch_size=patch_size)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            outputs: dict with "coarse" and "fine" logits
            targets: (B, 1, H, W) full-resolution masks
        """
        fine_loss = self.dice(outputs["fine"], targets)

        # Downsample target for coarse supervision
        coarse_logits = outputs["coarse"]
        _, _, h, w = coarse_logits.shape
        tgt_coarse = F.interpolate(targets, size=(h, w), mode="nearest")
        coarse_loss = self.dice(coarse_logits, tgt_coarse)

        return self.fine_weight * fine_loss + self.coarse_weight * coarse_loss


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def dice_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute mean Dice score over a batch.

    Args:
        pred:      (B, 1, H, W) logits or probabilities
        target:    (B, 1, H, W) binary masks
        threshold: binarisation threshold
    Returns:
        mean Dice in [0, 1]
    """
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred_bin * target).sum(dim=(-3, -2, -1))
    union = pred_bin.sum(dim=(-3, -2, -1)) + target.sum(dim=(-3, -2, -1))
    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
    return dice.mean().item()


@torch.no_grad()
def iou_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute mean Intersection over Union over a batch.

    Args:
        pred:      (B, 1, H, W) logits or probabilities
        target:    (B, 1, H, W) binary masks
        threshold: binarisation threshold
    Returns:
        mean IoU in [0, 1]
    """
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred_bin * target).sum(dim=(-3, -2, -1))
    union = (pred_bin + target).clamp(0, 1).sum(dim=(-3, -2, -1))
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()