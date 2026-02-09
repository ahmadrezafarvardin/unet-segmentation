"""
Training and evaluation logic for U-Net.

Provides:
    - train_one_epoch(): Single epoch training loop
    - evaluate():        Model evaluation on a dataset
    - Trainer:           Full pipeline with logging, checkpointing, scheduling
"""

import os
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim

from config import Config
from model import build_unet, count_parameters
from data import get_dataloaders
from losses import build_criterion
from metrics import SegmentationMetrics
from utils import set_seed, save_checkpoint, load_checkpoint, AverageMeter


def train_one_epoch(model, loader, criterion, optimizer, device, metrics):
    """
    Train for one epoch.

    Args:
        model:     nn.Module
        loader:    Training DataLoader
        criterion: Loss function
        optimizer: Optimizer
        device:    torch.device
        metrics:   SegmentationMetrics instance (reset externally)

    Returns:
        Average loss over the epoch.
    """
    model.train()
    metrics.reset()
    loss_meter = AverageMeter()

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item(), images.size(0))
        metrics.update(logits, masks)

    return loss_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device, metrics):
    """
    Evaluate on validation/test set.

    Returns:
        Average loss over the dataset.
    """
    model.eval()
    metrics.reset()
    loss_meter = AverageMeter()

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        loss_meter.update(loss.item(), images.size(0))
        metrics.update(logits, masks)

    return loss_meter.avg


class Trainer:
    """
    Full training pipeline for U-Net segmentation.

    Handles model construction, optimizer/scheduler creation,
    training loop with metrics logging, checkpointing, and history saving.
    """

    def __init__(self, config=Config):
        self.cfg = config
        self.cfg.make_dirs()
        set_seed(self.cfg.seed)

        # Model
        self.device = self.cfg.device
        self.model = build_unet(self.cfg).to(self.device)

        # Loss
        self.criterion = build_criterion(self.cfg)

        # Optimizer
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        # Data
        self.trainloader, self.testloader = get_dataloaders(
            batch_size=self.cfg.batch_size,
            img_size=self.cfg.img_size,
        )

        # Metrics
        self.train_metrics = SegmentationMetrics(threshold=self.cfg.threshold)
        self.test_metrics = SegmentationMetrics(threshold=self.cfg.threshold)

        # State
        self.start_epoch = 0
        self.best_iou = 0.0
        self.history = {
            "train_loss": [],
            "test_loss": [],
            "train_iou": [],
            "test_iou": [],
            "train_dice": [],
            "test_dice": [],
            "lr": [],
        }

    def _build_optimizer(self):
        if self.cfg.optimizer == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
        elif self.cfg.optimizer == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.cfg.lr,
                momentum=0.9,
                weight_decay=self.cfg.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.cfg.optimizer}")

    def _build_scheduler(self):
        if self.cfg.scheduler == "cosine_warm":
            return optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.cfg.T_0,
                T_mult=self.cfg.T_mult,
                eta_min=self.cfg.eta_min,
            )
        elif self.cfg.scheduler == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.cfg.epochs,
                eta_min=self.cfg.eta_min,
            )
        elif self.cfg.scheduler == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.1,
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.cfg.scheduler}")

    def resume(self):
        """Resume training from checkpoint if available."""
        if os.path.exists(self.cfg.checkpoint_path):
            ckpt = load_checkpoint(self.cfg.checkpoint_path, self.device)
            self.model.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            self.start_epoch = ckpt["epoch"] + 1
            self.best_iou = ckpt["best_iou"]
            self.history = ckpt["history"]
            print(
                f"Resumed from epoch {self.start_epoch}, best IoU: {self.best_iou:.4f}"
            )
        else:
            print("No checkpoint found. Training from scratch.")
        return self

    def train(self):
        """Run the full training loop."""
        total, trainable = count_parameters(self.model)
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Parameters: {total:,} total, {trainable:,} trainable")
        print(f"Attention: {self.cfg.use_attention} | Bilinear: {self.cfg.bilinear}")
        print(
            f"Epochs: {self.cfg.epochs} | Batch: {self.cfg.batch_size} | "
            f"Image: {self.cfg.img_size}×{self.cfg.img_size}"
        )
        print(f"Loss: {self.cfg.bce_weight}×BCE + {self.cfg.dice_weight}×Dice")
        print("-" * 70)

        start_time = time.time()

        for epoch in range(self.start_epoch, self.cfg.epochs):
            train_loss = train_one_epoch(
                self.model,
                self.trainloader,
                self.criterion,
                self.optimizer,
                self.device,
                self.train_metrics,
            )

            test_loss = evaluate(
                self.model,
                self.testloader,
                self.criterion,
                self.device,
                self.test_metrics,
            )

            self.scheduler.step()
            lr = self.optimizer.param_groups[0]["lr"]

            # History
            self.history["train_loss"].append(train_loss)
            self.history["test_loss"].append(test_loss)
            self.history["train_iou"].append(self.train_metrics.iou)
            self.history["test_iou"].append(self.test_metrics.iou)
            self.history["train_dice"].append(self.train_metrics.dice)
            self.history["test_dice"].append(self.test_metrics.dice)
            self.history["lr"].append(lr)

            # Save best
            if self.test_metrics.iou > self.best_iou:
                self.best_iou = self.test_metrics.iou
                torch.save(self.model.state_dict(), self.cfg.best_model_path)

            # Log
            elapsed = time.time() - start_time
            print(
                f"Epoch [{epoch + 1:2d}/{self.cfg.epochs}] "
                f"LR: {lr:.6f} | "
                f"Train — Loss: {train_loss:.4f}, IoU: {self.train_metrics.iou:.4f}, "
                f"Dice: {self.train_metrics.dice:.4f} | "
                f"Test — Loss: {test_loss:.4f}, IoU: {self.test_metrics.iou:.4f}, "
                f"Dice: {self.test_metrics.dice:.4f} | "
                f"{elapsed:.0f}s"
            )

            # Periodic checkpoint
            if (epoch + 1) % self.cfg.save_every == 0:
                save_checkpoint(
                    path=self.cfg.checkpoint_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    best_iou=self.best_iou,
                    history=self.history,
                )

        # Final save
        self._save_history()
        total_time = time.time() - start_time
        print("=" * 70)
        print(f"Training complete in {total_time:.0f}s ({total_time / 60:.1f} min)")
        print(f"Best Test IoU: {self.best_iou:.4f}")
        print(f"Model saved to: {self.cfg.best_model_path}")

        # Final metrics
        evaluate(
            self.model, self.testloader, self.criterion, self.device, self.test_metrics
        )
        print("\nFinal Test Metrics:")
        for name, value in self.test_metrics.summary().items():
            print(f"  {name:15s}: {value:.4f}")

        return self.history

    def _save_history(self):
        with open(self.cfg.history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"History saved to: {self.cfg.history_path}")
