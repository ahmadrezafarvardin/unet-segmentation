"""
Utility functions for reproducibility, checkpointing, and visualization.

Provides:
    - set_seed():              Fix all random seeds
    - save_checkpoint():       Save full training state
    - load_checkpoint():       Restore training state
    - AverageMeter:            Running average tracker
    - plot_training_history(): Loss, IoU, Dice curves
    - visualize_predictions(): Side-by-side input/GT/prediction
    - overlay_predictions():   Color-coded TP/FP/FN overlays
"""

import os
import json
import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from config import Config


# ============================================================
# Reproducibility
# ============================================================


def set_seed(seed=None):
    """Set all random seeds for reproducibility."""
    seed = seed or Config.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Checkpointing
# ============================================================


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_iou, history):
    """Save complete training state for resumption."""
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_iou": best_iou,
            "history": history,
        },
        path,
    )


def load_checkpoint(path, device=None):
    """Load checkpoint from disk."""
    device = device or Config.device
    return torch.load(path, map_location=device)


# ============================================================
# Training Utilities
# ============================================================


class AverageMeter:
    """Computes and stores a running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ============================================================
# Visualization
# ============================================================


def _denormalize(tensor):
    """Denormalize image tensor for display."""
    mean = torch.tensor(Config.image_mean).view(3, 1, 1)
    std = torch.tensor(Config.image_std).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_training_history(history, save_path=None):
    """Plot loss, IoU, and Dice curves."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(history["train_loss"], label="Train", linewidth=1.5)
    axes[0].plot(history["test_loss"], label="Test", linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Combined Loss (BCE + Dice)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # IoU
    axes[1].plot(history["train_iou"], label="Train", linewidth=1.5)
    axes[1].plot(history["test_iou"], label="Test", linewidth=1.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("IoU")
    axes[1].set_title("Intersection over Union")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Dice
    axes[2].plot(history["train_dice"], label="Train", linewidth=1.5)
    axes[2].plot(history["test_dice"], label="Test", linewidth=1.5)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dice")
    axes[2].set_title("Dice Coefficient")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or Config.plot_path
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to: {save_path}")
    plt.show()


def visualize_predictions(
    model, dataset, device=None, n=5, threshold=None, save_path=None
):
    """Show input → ground truth → prediction side by side."""
    device = device or Config.device
    threshold = threshold or Config.threshold
    model.eval()

    fig, axes = plt.subplots(3, n, figsize=(4 * n, 12))
    row_titles = ["Input", "Ground Truth", "Prediction"]
    indices = random.sample(range(len(dataset)), n)

    with torch.no_grad():
        for col, idx in enumerate(indices):
            image, mask = dataset[idx]
            logits = model(image.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits) > threshold).float().cpu().squeeze()

            axes[0, col].imshow(_denormalize(image))
            axes[1, col].imshow(mask.numpy(), cmap="gray", vmin=0, vmax=1)
            axes[2, col].imshow(pred.numpy(), cmap="gray", vmin=0, vmax=1)

            for row in range(3):
                axes[row, col].axis("off")
                if col == 0:
                    axes[row, 0].set_ylabel(
                        row_titles[row], fontsize=14, fontweight="bold"
                    )

    plt.suptitle("Segmentation Results", fontsize=16, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def overlay_predictions(model, dataset, device=None, n=4, threshold=None, alpha=0.4):
    """
    Color-coded overlay visualization.

    Green = True Positive, Red = False Positive, Blue = False Negative.
    """
    device = device or Config.device
    threshold = threshold or Config.threshold
    model.eval()

    fig, axes = plt.subplots(2, n, figsize=(5 * n, 10))
    indices = random.sample(range(len(dataset)), n)

    with torch.no_grad():
        for col, idx in enumerate(indices):
            image, mask = dataset[idx]
            logits = model(image.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits) > threshold).float().cpu().squeeze().numpy()

            img_np = _denormalize(image)
            mask_np = mask.numpy()

            # Ground truth overlay (green)
            overlay_gt = img_np.copy()
            overlay_gt[mask_np == 1] = (
                overlay_gt[mask_np == 1] * (1 - alpha) + np.array([0, 1, 0]) * alpha
            )

            # Prediction overlay (TP=green, FP=red, FN=blue)
            overlay_pred = img_np.copy()
            tp = (pred == 1) & (mask_np == 1)
            fp = (pred == 1) & (mask_np == 0)
            fn = (pred == 0) & (mask_np == 1)

            overlay_pred[tp] = (
                overlay_pred[tp] * (1 - alpha) + np.array([0, 1, 0]) * alpha
            )
            overlay_pred[fp] = (
                overlay_pred[fp] * (1 - alpha) + np.array([1, 0, 0]) * alpha
            )
            overlay_pred[fn] = (
                overlay_pred[fn] * (1 - alpha) + np.array([0, 0, 1]) * alpha
            )

            sample_iou = tp.sum() / (tp.sum() + fp.sum() + fn.sum() + 1e-8)

            axes[0, col].imshow(overlay_gt)
            axes[0, col].set_title("Ground Truth")
            axes[0, col].axis("off")

            axes[1, col].imshow(overlay_pred)
            axes[1, col].set_title(f"Pred (IoU: {sample_iou:.3f})")
            axes[1, col].axis("off")

    plt.suptitle("Green=TP | Red=FP | Blue=FN", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def load_and_plot(history_path=None):
    """Load saved history and plot curves."""
    path = history_path or Config.history_path
    with open(path, "r") as f:
        history = json.load(f)
    plot_training_history(history)
    return history
