"""
Segmentation evaluation metrics.

All metrics are computed from the confusion matrix components:
    TP (True Positive):  predicted 1, actual 1
    FP (False Positive): predicted 1, actual 0
    FN (False Negative): predicted 0, actual 1
    TN (True Negative):  predicted 0, actual 0

Metrics:
    IoU  = TP / (TP + FP + FN)           — penalizes both FP and FN equally
    Dice = 2·TP / (2·TP + FP + FN)       — equivalent to F1-score
    Pixel Accuracy = (TP + TN) / Total    — can be misleading with class imbalance
    Precision = TP / (TP + FP)            — how many predictions are correct
    Recall = TP / (TP + FN)               — how many actual positives are found

Relationship: Dice = 2·IoU / (1 + IoU)
"""

import torch


class SegmentationMetrics:
    """
    Accumulates predictions over batches and computes metrics.

    Usage:
        metrics = SegmentationMetrics(threshold=0.5)
        for batch in loader:
            logits = model(images)
            metrics.update(logits, masks)
        print(metrics.summary())

    Args:
        threshold: Binarization threshold for sigmoid outputs.
    """

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        """Reset all accumulators to zero."""
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits, targets):
        """
        Update confusion matrix counts with a new batch.

        Args:
            logits:  (B, 1, H, W) — raw model output
            targets: (B, H, W) — binary ground truth mask
        """
        preds = (torch.sigmoid(logits.squeeze(1)) > self.threshold).float()
        targets = targets.float()

        self.tp += ((preds == 1) & (targets == 1)).sum().item()
        self.fp += ((preds == 1) & (targets == 0)).sum().item()
        self.fn += ((preds == 0) & (targets == 1)).sum().item()
        self.tn += ((preds == 0) & (targets == 0)).sum().item()

    @property
    def iou(self):
        """Intersection over Union (Jaccard Index)."""
        return self.tp / (self.tp + self.fp + self.fn + 1e-8)

    @property
    def dice(self):
        """Dice coefficient (F1-score for segmentation)."""
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn + 1e-8)

    @property
    def pixel_accuracy(self):
        """Overall pixel-level accuracy."""
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / (total + 1e-8)

    @property
    def precision(self):
        """Precision: TP / (TP + FP)."""
        return self.tp / (self.tp + self.fp + 1e-8)

    @property
    def recall(self):
        """Recall (sensitivity): TP / (TP + FN)."""
        return self.tp / (self.tp + self.fn + 1e-8)

    def summary(self):
        """Return all metrics as a dictionary."""
        return {
            "IoU": self.iou,
            "Dice": self.dice,
            "Pixel Acc": self.pixel_accuracy,
            "Precision": self.precision,
            "Recall": self.recall,
        }

    def __str__(self):
        s = self.summary()
        return " | ".join(f"{k}: {v:.4f}" for k, v in s.items())
