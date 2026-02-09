# U-Net Segmentation — PyTorch Implementation from Scratch

A PyTorch implementation of a **modern U-Net** with
**Attention Gates** for binary semantic segmentation, trained on the
Oxford-IIIT Pets dataset.

Achieves **0.8375 IoU** and **0.9116 Dice** on the test set.

![Training Curves](results/training_curves.png)

![Predictions](results/predictions.png)

## Results

| Metric | Value |
|--------|-------|
| **IoU (Jaccard)** | **0.8375** |
| **Dice (F1)** | **0.9116** |
| **Pixel Accuracy** | **0.9460** |
| **Precision** | **0.8961** |
| **Recall** | **0.9276** |
| Parameters | 29.3M |
| Training Time | ~39 min (T4 GPU) |

## Architecture

Modern U-Net with modifications from the
[original paper](https://arxiv.org/abs/1505.04597):

```
Encoder                    Decoder
────────                   ───────
(3)  → [Conv²] → (64)  ──attention──→ [Conv²] → (64)  → 1×1 Conv → (1)
         ↓ pool                              ↑ upsample
(64) → [Conv²] → (128) ──attention──→ [Conv²] → (128)
         ↓ pool                              ↑ upsample
(128)→ [Conv²] → (256) ──attention──→ [Conv²] → (256)
         ↓ pool                              ↑ upsample
(256)→ [Conv²] → (512) ──attention──→ [Conv²] → (512)
         ↓ pool                              ↑ upsample
              [Conv²] → (1024)
               Bottleneck
```

| Feature | Original (2015) | This Implementation |
|---------|-----------------|---------------------|
| Normalization | None | BatchNorm |
| Padding | Valid (output shrinks) | Same (output = input) |
| Upsampling | Transposed conv | Bilinear + 1×1 conv |
| Skip connections | Crop + concat | Direct concat |
| Attention | None | Attention gates |
| Dropout | None | 0.1 in deep layers |
| Loss | Cross-entropy | BCE + Dice |

## Project Structure

```
├── config.py      # Hyperparameters and paths
├── model.py       # U-Net architecture (ConvBlock, AttentionGate, UNet)
├── data.py        # Oxford-IIIT Pets dataset with synchronized augmentation
├── losses.py      # DiceLoss, CombinedLoss (BCE + Dice)
├── metrics.py     # IoU, Dice, Precision, Recall, Pixel Accuracy
├── train.py       # Training loop and Trainer class
├── evaluate.py    # Evaluation and visualization
├── utils.py       # Seeds, checkpoints, plotting, overlays
├── main.py        # CLI entry point
└── notebooks/
    └── demo.ipynb # Interactive Colab notebook
```

## Quick Start

### Install

```bash
git clone https://github.com/ahmadrezafarvardin/unet-segmentation.git
cd unet-segmentation
pip install -r requirements.txt
```

### Train

```bash
# Default: 30 epochs, 128×128, attention gates
python main.py

# Higher resolution
python main.py --epochs 50 --img-size 256 --batch-size 8

# Without attention gates (compare)
python main.py --no-attention

# Resume from checkpoint
python main.py --resume
```

### Evaluate

```bash
python evaluate.py --visualize --overlay
```

## Training Details

| Setting | Value |
|---------|-------|
| Optimizer | AdamW (weight_decay=1e-4) |
| Learning Rate | 1e-3 → CosineAnnealingWarmRestarts |
| Loss | 0.5 × BCE + 0.5 × Dice |
| Augmentation | HFlip, VFlip, Rotation(±15°), ColorJitter |
| Image Size | 128×128 |
| Batch Size | 16 |
| Epochs | 30 |

## Loss Functions

**Binary Cross-Entropy** (per-pixel):

$$\mathcal{L}_{BCE} = -\frac{1}{N}\sum_{i}[y_i \log(p_i) + (1-y_i)\log(1-p_i)]$$

**Dice Loss** (global overlap):

$$\mathcal{L}_{Dice} = 1 - \frac{2\sum_i p_i g_i + \epsilon}{\sum_i p_i + \sum_i g_i + \epsilon}$$

**Combined**:

$$\mathcal{L} = 0.5 \cdot \mathcal{L}_{BCE} + 0.5 \cdot \mathcal{L}_{Dice}$$

## References

- Ronneberger et al., ["U-Net: Convolutional Networks for Biomedical Image
  Segmentation"](https://arxiv.org/abs/1505.04597), MICCAI 2015.
- Oktay et al., ["Attention U-Net"](https://arxiv.org/abs/1804.03999),
  MIDL 2018.
- Parkhi et al., ["Cats and Dogs"](https://www.robots.ox.ac.uk/~vgg/data/pets/),
  CVPR 2012.

## `.gitignore`
```
# Data
data/

# Checkpoints (too large for git)
checkpoints/*.pth

# Python
__pycache__/
*.pyc
.ipynb_checkpoints/

# OS
.DS_Store
Thumbs.db