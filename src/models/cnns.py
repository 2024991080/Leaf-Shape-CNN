"""Part B: the two CNN architectures, trained from scratch.

Both networks share the same convolutional backbone and differ in ONE thing, the
classifier head, so a difference in their results can be attributed to the head:

    backbone (both):  4 blocks of  conv 3x3 (padding 1) -> BatchNorm -> ReLU -> max-pool 2x2
                      channels 16, 32, 64, 128;  128 px input -> 128 x 8 x 8 feature maps

    FlattenCNN head:  flatten (8192) -> dropout -> dense 8192 -> 3
                      keeps WHERE each feature was found (spatial layout)
    GapCNN head:      global average pool (128) -> dropout -> dense 128 -> 3
                      averages each channel over all positions: keeps WHAT, not where

Question tested: does keeping the spatial layout help to recognise leaf shape on unseen
species, or does the much smaller GAP head generalise better with ~230 training images?

No pretrained weights are used anywhere. `init_weights` sets every parameter explicitly
from a seeded random generator, so "from scratch" can be checked in the code.
"""
from __future__ import annotations

import torch
from torch import nn

CHANNELS = (16, 32, 64, 128)
ARCHS = ("flatten", "gap")


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """conv 3x3 (keeps H, W) -> BatchNorm -> ReLU -> max-pool 2x2 (halves H, W).

    The conv has no bias because BatchNorm adds its own shift (beta) right after.
    BatchNorm normalises each channel over the batch, which makes training from
    scratch faster and less sensitive to the learning rate.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Backbone(nn.Module):
    def __init__(self, in_channels: int = 3, channels: tuple[int, ...] = CHANNELS):
        super().__init__()
        blocks, c = [], in_channels
        for c_out in channels:
            blocks.append(conv_block(c, c_out))
            c = c_out
        self.blocks = nn.Sequential(*blocks)
        self.out_channels = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class FlattenCNN(nn.Module):
    """Backbone -> flatten -> dropout -> dense. The head sees every position separately."""

    def __init__(self, in_channels: int = 3, n_classes: int = 3, image_size: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone = Backbone(in_channels)
        side = image_size // 2 ** len(CHANNELS)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.backbone.out_channels * side * side, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class GapCNN(nn.Module):
    """Backbone -> global average pool -> dropout -> dense. Position-free head."""

    def __init__(self, in_channels: int = 3, n_classes: int = 3, image_size: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone = Backbone(in_channels)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (N, 128, 8, 8) -> (N, 128, 1, 1): mean over H, W
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.backbone.out_channels, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def init_weights(model: nn.Module, seed: int) -> nn.Module:
    """Set every parameter from scratch, reproducibly.

    conv and dense weights: He (Kaiming) normal, std = sqrt(2 / fan_in), suited to ReLU
    dense bias: 0;  BatchNorm: scale gamma = 1, shift beta = 0 (start as identity)
    """
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                fan_in = m.weight[0].numel()
                m.weight.normal_(0.0, (2.0 / fan_in) ** 0.5, generator=g)
                if m.bias is not None:
                    m.bias.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.fill_(1.0)
                m.bias.zero_()
                m.reset_running_stats()
    return model


def build(arch: str, in_channels: int = 3, seed: int = 0, image_size: int = 128) -> nn.Module:
    if arch == "flatten":
        model = FlattenCNN(in_channels, image_size=image_size)
    elif arch == "gap":
        model = GapCNN(in_channels, image_size=image_size)
    else:
        raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")
    return init_weights(model, seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
