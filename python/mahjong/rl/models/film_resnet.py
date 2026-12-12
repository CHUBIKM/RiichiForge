"""Tile-preserving FiLM backbone. Input layout is explicitly [B,64,34]."""

import torch
from torch import nn
from torch.nn import functional as F


class FiLMBlock1D(nn.Module):
    def __init__(self, channels: int, style_dim: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.style_fc = nn.Linear(style_dim, 2 * channels)
        # Start close to an ordinary residual network, while retaining z gradients.
        nn.init.normal_(self.style_fc.weight, std=0.01)
        nn.init.zeros_(self.style_fc.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.style_fc(z).chunk(2, dim=-1)
        out = self.conv2(F.relu(self.conv1(x)))
        return F.relu(x + (1 + gamma.unsqueeze(-1)) * out + beta.unsqueeze(-1))


class FiLMResNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 50, style_dim: int = 3):
        super().__init__()
        if channels < 1 or blocks < 1 or style_dim < 1:
            raise ValueError("channels, blocks and style_dim must be positive")
        self.style_dim = style_dim
        self.input = nn.Conv1d(64, channels, 1)
        self.blocks = nn.ModuleList(FiLMBlock1D(channels, style_dim) for _ in range(blocks))

    def forward(self, obs: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 3 or obs.shape[1:] != (64, 34):
            raise ValueError("obs must have shape [B,64,34]; transpose engine [34,64] explicitly")
        if style.shape != (obs.shape[0], self.style_dim):
            raise ValueError("style must have shape [B,style_dim]")
        x = F.relu(self.input(obs))
        for block in self.blocks:
            x = block(x, style)
        return x
