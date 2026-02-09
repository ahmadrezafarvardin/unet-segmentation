"""
Standalone evaluation script for trained U-Net models.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/unet_best.pth
    python evaluate.py --visualize
    python evaluate.py --overlay
"""

import argparse

import torch

from config import Config
from model import build_unet
from data import PetSegmentationDataset, get_dataloaders
from losses import build_criterion
from metrics import SegmentationMetrics
from train import evaluate as eval_fn
from utils import visualize_predictions, overlay_predictions


def load_model(checkpoint_path=None):
    """Load trained model weights."""
    path = checkpoint_path or Config.best_model_path
    model = build_unet(Config).to(Config.device)
    state_dict = torch.load(path, map_location=Config.device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded from: {path}")
    return model


def run_evaluation(model):
    """Run full evaluation and print metrics."""
    _, testloader = get_dataloaders()
    criterion = build_criterion(Config)
    metrics = SegmentationMetrics(threshold=Config.threshold)

    test_loss = eval_fn(model, testloader, criterion, Config.device, metrics)

    print("=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"  Loss:          {test_loss:.4f}")
    for name, value in metrics.summary().items():
        print(f"  {name:15s}: {value:.4f}")
    print("=" * 50)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate U-Net on Oxford-IIIT Pets")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--visualize", action="store_true", help="Show prediction visualizations"
    )
    parser.add_argument(
        "--overlay", action="store_true", help="Show color-coded overlay visualizations"
    )
    parser.add_argument(
        "-n", type=int, default=5, help="Number of samples to visualize"
    )
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    run_evaluation(model)

    test_dataset = PetSegmentationDataset(
        split="test",
        img_size=Config.img_size,
        augment=False,
    )

    if args.visualize:
        visualize_predictions(
            model,
            test_dataset,
            Config.device,
            n=args.n,
            save_path=Config.predictions_path,
        )

    if args.overlay:
        overlay_predictions(model, test_dataset, Config.device, n=args.n)


if __name__ == "__main__":
    main()
