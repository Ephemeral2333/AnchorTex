"""
Lightweight Surface-Conditioned Texture Adapter.

First-pass design:
  frozen DDNM predicts epsilon_base = model(x_t, t)
  adapter predicts a small residual epsilon_delta from x_t + surface conditions
  epsilon = epsilon_base + epsilon_delta

This keeps the original DDNM U-Net untouched for the overfit sanity check.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.float()[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class ResBlock(nn.Module):
    def __init__(self, channels: int, time_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_channels, channels))
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]
        h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
        return x + h


class SurfaceTextureAdapter(nn.Module):
    def __init__(
        self,
        cond_channels: int = 13,
        base_channels: int = 64,
        time_channels: int = 256,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        in_channels = cond_channels + 3 + 1  # cond + current noisy RGB + normalized t map
        self.time_mlp = nn.Sequential(
            nn.Linear(time_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                ResBlock(base_channels, time_channels),
                ResBlock(base_channels, time_channels),
                ResBlock(base_channels, time_channels),
            ]
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1),
        )
        if zero_init:
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    def forward(self, x_t: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_norm = timesteps.float() / 999.0
        t_map = t_norm[:, None, None, None].expand(-1, 1, x_t.shape[-2], x_t.shape[-1])
        temb = self.time_mlp(timestep_embedding(timesteps, 256))

        h = torch.cat([x_t, cond, t_map.to(x_t.dtype)], dim=1)
        h = self.stem(h)
        for block in self.blocks:
            h = block(h, temb)
        return self.out(h)
