"""Small fully-convolutional CNN for THICK / MONO / THIN field classification.

Input : float32 (N, 2, 288, 512) in [0, 1]  (rlnav.geometry.model_input)
       channel 0 = illumination-normalised image, channel 1 = cell mask
Output: float32 (N, 3) logits, class order = CLASSES.

Design notes
  * texture/density task, no pretrained backbone needed (and none fits a
    1-channel illumination-normalised input out of the box);
  * receptive field of ~250 px at the deepest layer -> the network sees
    dozens of cells and their spacing, which is what separates the classes;
  * BatchNorm + Dropout2d + global average pooling: the same weights run on
    any frame size.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

CLASSES = ("THIN", "MONO", "THICK")   # ordinal: 0 = thin side, 1 = band, 2 = thick side


def _block(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmearCNN(nn.Module):
    def __init__(self, width_mult: float = 1.0, dropout: float = 0.3,
                 in_channels: int = 2) -> None:
        super().__init__()
        w = [max(8, int(c * width_mult)) for c in (16, 32, 64, 96, 128, 192)]
        self.features = nn.Sequential(
            _block(in_channels, w[0]),
            _block(w[0], w[0]),
            nn.MaxPool2d(2),                    # 144 x 256
            _block(w[0], w[1]),
            _block(w[1], w[1]),
            nn.MaxPool2d(2),                    # 72 x 128
            _block(w[1], w[2]),
            _block(w[2], w[2]),
            nn.MaxPool2d(2),                    # 36 x 64
            _block(w[2], w[3]),
            _block(w[3], w[3]),
            nn.MaxPool2d(2),                    # 18 x 32
            _block(w[3], w[4]),
            _block(w[4], w[4]),
            nn.MaxPool2d(2),                    # 9 x 16
            _block(w[4], w[5], dilation=2),
            _block(w[5], w[5], dilation=2),
        )
        self.head = nn.Sequential(
            nn.Dropout2d(dropout),
            nn.Conv2d(w[5], 3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = self.head(z)
        return z.mean(dim=(2, 3))               # global average pooling -> (N, 3)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensemble_probs(models: List[nn.Module], x: torch.Tensor) -> torch.Tensor:
    """Mean softmax probability over an ensemble (eval mode, no grad)."""
    with torch.no_grad():
        probs = [torch.softmax(m(x), dim=1) for m in models]
    return torch.stack(probs, 0).mean(0)
