"""
Main entry point for U-Net segmentation training.

Usage:
    python main.py                        # train from scratch
    python main.py --resume               # resume from checkpoint
    python main.py --epochs 50            # override epochs
    python main.py --img-size 256         # higher resolution
    python main.py --no-attention         # disable attention gates
    python main.py --plot-only            # plot saved history
    python main.py --evaluate             # evaluate best model

Examples:
    # Quick test run
    python main.py --epochs 5 --img-size 64

    # Full training with larger images
    python main.py --epochs 50 --img-size 256 --batch-size 8

    # Compare with/without attention
    python main.py --epochs 30 --no-attention
"""

import argparse

from config import Config
from train import Trainer
from evaluate import load_model, run_evaluation
from data import PetSegmentationDataset
from utils import (
    plot_training_history,
    load_and_plot,
    visualize_predictions,
    overlay_predictions,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train U-Net for pet segmentation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Training
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--img-size", type=int, default=None)

    # Architecture
    parser.add_argument(
        "--no-attention", action="store_true", help="Disable attention gates"
    )
    parser.add_argument(
        "--transposed-conv",
        action="store_true",
        help="Use transposed conv instead of bilinear upsampling",
    )

    # Actions
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument(
        "--plot-only", action="store_true", help="Only plot saved history"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Only evaluate best model"
    )

    # Misc
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def apply_overrides(args):
    """Apply CLI arguments to Config."""
    if args.epochs is not None:
        Config.epochs = args.epochs
    if args.batch_size is not None:
        Config.batch_size = args.batch_size
    if args.lr is not None:
        Config.lr = args.lr
    if args.img_size is not None:
        Config.img_size = args.img_size
    if args.seed is not None:
        Config.seed = args.seed
    if args.no_attention:
        Config.use_attention = False
    if args.transposed_conv:
        Config.bilinear = False


def main():
    args = parse_args()

    # Plot-only mode
    if args.plot_only:
        load_and_plot()
        return

    # Evaluate-only mode
    if args.evaluate:
        model = load_model()
        run_evaluation(model)

        test_dataset = PetSegmentationDataset(
            split="test",
            img_size=Config.img_size,
            augment=False,
        )
        visualize_predictions(
            model,
            test_dataset,
            Config.device,
            n=6,
            save_path=Config.predictions_path,
        )
        overlay_predictions(model, test_dataset, Config.device, n=5)
        return

    # Training mode
    apply_overrides(args)
    Config.summary()

    trainer = Trainer()
    if args.resume:
        trainer.resume()

    history = trainer.train()

    # Plot
    plot_training_history(history, save_path=Config.plot_path)

    # Visualize
    model = trainer.model
    model.load_state_dict(
        torch.load(Config.best_model_path, map_location=Config.device)
    )

    test_dataset = PetSegmentationDataset(
        split="test",
        img_size=Config.img_size,
        augment=False,
    )
    visualize_predictions(
        model,
        test_dataset,
        Config.device,
        n=6,
        save_path=Config.predictions_path,
    )


# Need torch for loading state dict in main
import torch

if __name__ == "__main__":
    main()
