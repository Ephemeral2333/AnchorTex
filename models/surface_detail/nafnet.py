"""NAFNet adaptation for 80-channel surface conditions and RGB residuals.

Adapted from the official NAFNet architecture, retrieved 2026-09-06:
https://github.com/megvii-research/NAFNet/blob/main/basicsr/models/archs/NAFNet_arch.py
Chen et al., "Simple Baselines for Image Restoration", ECCV 2022.

Changes: independently implemented channel LayerNorm using PyTorch; independent
input/output channel counts; zero-initialized RGB ending; no input-image skip
(the caller adds a bounded RGB residual to its base). No pretrained weights,
BasicSR dependencies, or NAFNetLocal pooling conversion are included. This is an
architecture control, not a reproduction of an official RGB checkpoint.

Upstream NAFNet architecture license:
MIT License
Copyright (c) 2022 megvii-model

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    """Normalize channels independently at every spatial position."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(
            x.permute(0, 2, 3, 1), (x.shape[1],), self.weight, self.bias, self.eps
        ).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        left, right = x.chunk(2, dim=1)
        return left * right


class NAFBlock(nn.Module):
    """Official NAF block with expansion factors two and no dropout."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, 2 * channels, 1)
        self.conv2 = nn.Conv2d(2 * channels, 2 * channels, 3, padding=1, groups=2 * channels)
        self.gate = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.conv3 = nn.Conv2d(channels, channels, 1)
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, 2 * channels, 1)
        self.conv5 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        features = self.gate(self.conv2(self.conv1(self.norm1(x))))
        features = self.conv3(features * self.sca(features))
        intermediate = x + features * self.beta
        return intermediate + self.conv5(self.gate(self.conv4(self.norm2(intermediate)))) * self.gamma


class SurfaceNAFNet(nn.Module):
    """Four-scale NAFNet with additive skips and a zero RGB residual head."""

    def __init__(
        self,
        in_channels: int,
        width: int = 32,
        encoder_blocks: Sequence[int] = (1, 1, 1),
        middle_blocks: int = 12,
        decoder_blocks: Sequence[int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        if width < 2 or len(encoder_blocks) != 3 or len(decoder_blocks) != 3:
            raise ValueError("NAFNet requires width >= 2 and three encoder/decoder stages")
        if any(n < 1 for n in (*encoder_blocks, middle_blocks, *decoder_blocks)):
            raise ValueError("NAFNet block counts must be positive")
        self.intro = nn.Conv2d(in_channels, width, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        channels = width
        for blocks in encoder_blocks:
            self.encoders.append(nn.Sequential(*(NAFBlock(channels) for _ in range(blocks))))
            self.downs.append(nn.Conv2d(channels, channels * 2, 2, stride=2))
            channels *= 2
        self.middle = nn.Sequential(*(NAFBlock(channels) for _ in range(middle_blocks)))
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for blocks in decoder_blocks:
            self.ups.append(nn.Sequential(nn.Conv2d(channels, channels * 2, 1, bias=False), nn.PixelShuffle(2)))
            channels //= 2
            self.decoders.append(nn.Sequential(*(NAFBlock(channels) for _ in range(blocks))))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)
        self.padder_size = 2 ** len(encoder_blocks)

    def forward(self, conditions: Tensor) -> Tensor:
        height, width = conditions.shape[-2:]
        pad_height, pad_width = (-height) % self.padder_size, (-width) % self.padder_size
        encoded = self.intro(F.pad(conditions, (0, pad_width, 0, pad_height)))
        skips = []
        for block, down in zip(self.encoders, self.downs):
            encoded = block(encoded)
            skips.append(encoded)
            encoded = down(encoded)
        encoded = self.middle(encoded)
        for up, block, skip in zip(self.ups, self.decoders, reversed(skips)):
            encoded = block(up(encoded) + skip)
        return self.ending(encoded)[..., :height, :width]
