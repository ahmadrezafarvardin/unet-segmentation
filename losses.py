"""
Loss functions for segmentation.

Provides:
    - DiceLoss:     Overlap-based loss for handling class imbalance
    - CombinedLoss: Weighted sum of BCE + Dice (default for training)

Mathematical background:

    BCE (per pixel):
        L_bce = -[y·log(p) + (1-y)·log(1-p)]

    Dice coefficient:
        Dice = 2|P ∩ G| / (|P| + |G|)
        L_dice = 1 - Dice

    Combined:
        L = α · L_bce + β · L_dice

    BCE provides strong per-pixel gradients.
    Dice provides a global overlap signal and handles class imbalance.
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.

    Uses soft (sigmoid) predictions rather than hard thresholds,
    making it differentiable for backpropagation.

    Args:
        smooth: Laplace smoothing constant to avoid division by zero
                and stabilize gradients for small objects.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        Args:
            logits:  (B, 1, H, W) — raw model output before sigmoid
            targets: (B, H, W) — binary ground truth mask

        Returns:
            Scalar loss in [0, 1].
        """
        probs = torch.sigmoid(logits).squeeze(1)  # (B, H, W)

        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        cardinality = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice loss.

    L = bce_weight · BCEWithLogits + dice_weight · DiceLoss

    Args:
        bce_weight:  Weight for binary cross-entropy component.
        dice_weight: Weight for Dice loss component.
        smooth:      Smoothing constant for Dice loss.
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        """
        Args:
            logits:  (B, 1, H, W) — raw model output
            targets: (B, H, W) — binary ground truth mask

        Returns:
            Weighted combined scalar loss.
        """
        bce_loss = self.bce(logits.squeeze(1), targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def build_criterion(cfg):
    """Build loss function from Config."""
    return CombinedLoss(
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        smooth=cfg.dice_smooth,
    )
