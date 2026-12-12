"""Training-only 4-seat relative global critic (CTDE / RVR style).

Consumes public seat observation [B,64,34], privileged hidden table state
[B,16,34] (opponents' concealed tiles + live wall from mahjong_training), and
public match context [B,16], outputting zero-sum relative seat values [B,P].

Never exported into deployable public_policy.pt artifacts.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _ResBlock1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.conv2(F.relu(self.conv1(x))))


class GlobalCritic(nn.Module):
    """Zero-sum relative multi-seat value network for centralized training."""

    def __init__(self, channels: int = 64, blocks: int = 4, player_count: int = 4, hidden: int = 128):
        super().__init__()
        if channels < 1 or blocks < 1 or player_count not in (3, 4):
            raise ValueError('channels and blocks must be positive; player_count must be 3 or 4')
        self.player_count = player_count
        self.input = nn.Conv1d(64 + 16, channels, 1)
        self.blocks = nn.ModuleList(_ResBlock1D(channels) for _ in range(blocks))
        self.fc_obs = nn.Linear(channels * 34, hidden)
        self.fc_ctx = nn.Linear(16, hidden, bias=False)
        self.head = nn.Linear(hidden, player_count)

    def forward(self, obs: torch.Tensor, oracle: torch.Tensor,
                match_context: torch.Tensor | None = None) -> torch.Tensor:
        if obs.ndim != 3 or obs.shape[1:] != (64, 34):
            raise ValueError('obs must have shape [B,64,34]')
        if oracle.ndim != 3 or oracle.shape != (obs.shape[0], 16, 34):
            raise ValueError('oracle must have shape [B,16,34]')
        x = F.relu(self.input(torch.cat([obs, oracle], dim=1)))
        for block in self.blocks:
            x = block(x)
        h = self.fc_obs(x.flatten(1))
        if match_context is not None:
            if match_context.shape != (obs.shape[0], 16):
                raise ValueError('match_context must have shape [B,16]')
            h = h + self.fc_ctx(match_context)
        with torch.amp.autocast(device_type=obs.device.type, enabled=False):
            raw = self.head(torch.tanh(h).float())
            # Placement rewards are strictly zero-sum across seats.
            return raw - raw.mean(dim=-1, keepdim=True)
