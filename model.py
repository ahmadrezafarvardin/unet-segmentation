"""
Modern U-Net architecture for semantic segmentation.

Modifications from the original U-Net (Ronneberger et al., 2015):
    1. BatchNorm after every convolution (original had none)
    2. Same padding (output size = input size; original output was smaller)
    3. Bilinear upsampling + 1×1 conv (original used transposed convolutions)
    4. Dropout in bottleneck and deep decoder layers
    5. Optional Attention Gates (Oktay et al., 2018) on skip connections

Architecture:
    Encoder:  4 levels × ConvBlock → MaxPool, channels: 64 → 128 → 256 → 512
    Bottleneck: ConvBlock at 1024 channels
    Decoder:  4 levels × Upsample → Concat(skip) → ConvBlock, channels: 512 → 256 → 128 → 64
    Output:   1×1 conv → num_classes channels

References:
    - Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image
      Segmentation", MICCAI 2015. https://arxiv.org/abs/1505.04597
    - Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas",
      MIDL 2018. https://arxiv.org/abs/1804.03999
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Building Blocks
# ============================================================


class ConvBlock(nn.Module):
    """
    Double convolution block: (Conv3×3 → BN → ReLU) × 2

    The fundamental building block at every level of the U-Net.
    Two consecutive 3×3 convolutions, each followed by batch
    normalization and ReLU activation.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        dropout_rate: Dropout probability (0.0 = no dropout).
    """

    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    """
    Attention Gate for skip connections (Oktay et al., 2018).

    Learns spatial attention maps to highlight relevant encoder features
    before concatenation with decoder features.

    Mechanism:
        α = σ(ψ(ReLU(W_g · g + W_x · x)))
        output = x ⊙ α

    where g = gating signal (decoder), x = skip connection (encoder),
    and α is a soft attention map in [0, 1].

    Args:
        gate_channels: Channel count of gating signal (from decoder).
        skip_channels: Channel count of skip connection (from encoder).
        inter_channels: Intermediate channel count (default: skip // 2).
    """

    def __init__(self, gate_channels, skip_channels, inter_channels=None):
        super().__init__()
        if inter_channels is None:
            inter_channels = skip_channels // 2

        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        """
        Args:
            gate: Decoder features (gating signal). Shape: (B, C_gate, H, W)
            skip: Encoder features (skip connection). Shape: (B, C_skip, H', W')

        Returns:
            Attention-weighted skip features. Shape: (B, C_skip, H', W')
        """
        g = self.W_gate(gate)
        x = self.W_skip(skip)

        # Align spatial dimensions if needed
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)

        attention = self.psi(self.relu(g + x))
        return skip * attention


# ============================================================
# U-Net
# ============================================================


class UNet(nn.Module):
    """
    Modern U-Net for semantic segmentation.

    Encoder-decoder architecture with skip connections that concatenate
    encoder features with decoder features at each spatial resolution.

    Args:
        in_channels:    Input image channels (3 for RGB).
        num_classes:    Number of output segmentation classes.
        base_features:  Channel count at first level (doubled each level).
        use_attention:  Whether to use attention gates on skip connections.
        dropout_rate:   Dropout rate for bottleneck and deep decoder layers.
        bilinear:       If True, use bilinear upsampling + 1×1 conv.
                        If False, use learnable transposed convolution.
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=1,
        base_features=64,
        use_attention=True,
        dropout_rate=0.1,
        bilinear=True,
    ):
        super().__init__()
        self.use_attention = use_attention
        f = base_features

        # ---- Encoder ----
        self.enc1 = ConvBlock(in_channels, f)
        self.enc2 = ConvBlock(f, f * 2)
        self.enc3 = ConvBlock(f * 2, f * 4)
        self.enc4 = ConvBlock(f * 4, f * 8, dropout_rate)
        self.pool = nn.MaxPool2d(2)

        # ---- Bottleneck ----
        self.bottleneck = ConvBlock(f * 8, f * 16, dropout_rate)

        # ---- Upsampling ----
        self.up4 = self._upsample_block(f * 16, f * 8, bilinear)
        self.up3 = self._upsample_block(f * 8, f * 4, bilinear)
        self.up2 = self._upsample_block(f * 4, f * 2, bilinear)
        self.up1 = self._upsample_block(f * 2, f, bilinear)

        # ---- Decoder ----
        self.dec4 = ConvBlock(f * 16, f * 8, dropout_rate)
        self.dec3 = ConvBlock(f * 8, f * 4)
        self.dec2 = ConvBlock(f * 4, f * 2)
        self.dec1 = ConvBlock(f * 2, f)

        # ---- Attention Gates ----
        if use_attention:
            self.attn4 = AttentionGate(f * 8, f * 8)
            self.attn3 = AttentionGate(f * 4, f * 4)
            self.attn2 = AttentionGate(f * 2, f * 2)
            self.attn1 = AttentionGate(f, f)

        # ---- Output ----
        self.output_conv = nn.Conv2d(f, num_classes, kernel_size=1)

        # ---- Initialization ----
        self._initialize_weights()

    @staticmethod
    def _upsample_block(in_channels, out_channels, bilinear):
        """Create an upsampling block (bilinear or transposed conv)."""
        if bilinear:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            )
        else:
            return nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=2, stride=2
            )

    def _initialize_weights(self):
        """He (Kaiming) initialization for all layers."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _decoder_step(self, upsampled, skip, attention_gate, conv_block):
        """Single decoder level: attend → concat → convolve."""
        if self.use_attention and attention_gate is not None:
            skip = attention_gate(gate=upsampled, skip=skip)
        return conv_block(torch.cat([upsampled, skip], dim=1))

    def forward(self, x):
        """
        Forward pass.

        Dimensions for 128×128 input, base_features=64:
            Encoder:    (3,128,128) → (64,128) → (128,64) → (256,32) → (512,16)
            Bottleneck: (1024, 8)
            Decoder:    (512,16) → (256,32) → (128,64) → (64,128)
            Output:     (num_classes, 128, 128)
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder
        d4 = self._decoder_step(
            self.up4(b),
            e4,
            self.attn4 if self.use_attention else None,
            self.dec4,
        )
        d3 = self._decoder_step(
            self.up3(d4),
            e3,
            self.attn3 if self.use_attention else None,
            self.dec3,
        )
        d2 = self._decoder_step(
            self.up2(d3),
            e2,
            self.attn2 if self.use_attention else None,
            self.dec2,
        )
        d1 = self._decoder_step(
            self.up1(d2),
            e1,
            self.attn1 if self.use_attention else None,
            self.dec1,
        )

        return self.output_conv(d1)


# ============================================================
# Factory & Utilities
# ============================================================


def build_unet(cfg):
    """Build U-Net from a Config object."""
    return UNet(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_features=cfg.base_features,
        use_attention=cfg.use_attention,
        dropout_rate=cfg.dropout_rate,
        bilinear=cfg.bilinear,
    )


def count_parameters(model):
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# Sanity Check
# ============================================================

if __name__ == "__main__":
    model = UNet(in_channels=3, num_classes=1, use_attention=True)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)

    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")

    total, trainable = count_parameters(model)
    print(f"Total params:     {total:,}")
    print(f"Trainable params: {trainable:,}")

    # Gradient flow check
    out.sum().backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None]
    print(
        f"Dead layers: {len(dead)} {'⚠️' if dead else '✓ all layers receive gradients'}"
    )

    # Test without attention
    model_no_attn = UNet(in_channels=3, num_classes=1, use_attention=False)
    out2 = model_no_attn(x)
    total2, _ = count_parameters(model_no_attn)
    print(f"\nWithout attention: {total2:,} params (saved {total - total2:,})")
