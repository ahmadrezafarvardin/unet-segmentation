"""
Configuration for U-Net segmentation on Oxford-IIIT Pets.

All hyperparameters, paths, and dataset constants in one place.
Modify this file to run experiments — no need to touch other modules.

Experiment ideas to try:
    - Change img_size to 256 for better resolution
    - Toggle use_attention on/off to measure its impact
    - Switch bilinear=False for transposed convolution upsampling
    - Adjust bce_weight vs dice_weight
"""

import torch
import os


class Config:
    # ---- Model Architecture ----
    in_channels: int = 3
    num_classes: int = 1  # binary segmentation (pet vs background)
    base_features: int = 64  # first encoder level channels (doubles each level)
    use_attention: bool = True  # attention gates on skip connections
    bilinear: bool = True  # True=bilinear upsample, False=transposed conv
    dropout_rate: float = 0.1  # dropout in bottleneck and deep decoder layers

    # ---- Training Hyperparameters ----
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adamw" or "sgd"

    # ---- Scheduler ----
    scheduler: str = "cosine_warm"  # "cosine_warm", "cosine", "step"
    T_0: int = 10  # CosineAnnealingWarmRestarts period
    T_mult: int = 2  # period multiplier after each restart
    eta_min: float = 1e-6  # minimum learning rate

    # ---- Loss ----
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    dice_smooth: float = 1.0  # smoothing constant in Dice loss

    # ---- Data ----
    data_root: str = "./data"
    img_size: int = 128  # images resized to img_size × img_size
    num_workers: int = 2
    pin_memory: bool = True
    threshold: float = 0.5  # binarization threshold for predictions

    # ImageNet normalization (works well even training from scratch)
    image_mean: tuple = (0.485, 0.456, 0.406)
    image_std: tuple = (0.229, 0.224, 0.225)

    # ---- Paths ----
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results"
    best_model_path: str = os.path.join(checkpoint_dir, "unet_best.pth")
    checkpoint_path: str = os.path.join(checkpoint_dir, "checkpoint.pth")
    history_path: str = os.path.join(results_dir, "history.json")
    plot_path: str = os.path.join(results_dir, "training_curves.png")
    predictions_path: str = os.path.join(results_dir, "predictions.png")

    # ---- Device ----
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Reproducibility ----
    seed: int = 42
    save_every: int = 10  # checkpoint every N epochs

    @classmethod
    def make_dirs(cls):
        """Create output directories if they don't exist."""
        os.makedirs(cls.checkpoint_dir, exist_ok=True)
        os.makedirs(cls.results_dir, exist_ok=True)

    @classmethod
    def summary(cls):
        """Print all configuration values."""
        print("=" * 60)
        print("Configuration")
        print("=" * 60)
        for key, value in sorted(vars(cls).items()):
            if not key.startswith("_") and not callable(value):
                print(f"  {key:20s}: {value}")
        print("=" * 60)
