"""Configurable 50-block FiLM policy; use smaller settings for smoke tests."""

import torch
from torch import nn

from .film_resnet import FiLMBlock1D, FiLMResNet
from .heads import CANDIDATE_DIM, PolicyHeads, masked_logits


class PolicyNetwork(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 50, style_dim: int = 3, tile_head: bool = False):
        super().__init__()
        self.backbone = FiLMResNet(channels, blocks, style_dim)
        self.heads = PolicyHeads(channels)
        self.tile_weight = nn.Parameter(torch.zeros(24)) if tile_head else None

    def forward(self, obs, style, candidates, legal_mask, match_context=None,
                compute_aux: bool = True, compute_value: bool = True):
        return self.forward_heads(self.backbone(obs, style), obs, candidates, legal_mask, match_context,
                                  compute_aux=compute_aux, compute_value=compute_value)

    def forward_heads(self, features, obs, candidates, legal_mask, match_context,
                      compute_aux=False, compute_value=True):
        out = self.heads(features, candidates, legal_mask, match_context,
                         compute_aux=compute_aux, compute_value=compute_value)
        if self.tile_weight is not None:
            from .tile_features import action_features
            with torch.amp.autocast(device_type=obs.device.type, enabled=False):
                # Ranking an action depends on the best legal alternative. Never
                # let a nonzero masked candidate influence a legal score.
                legal = candidates.float().masked_fill(~legal_mask.unsqueeze(-1), 0.)
                phi = action_features(obs.float(), legal)
                out["candidate_logits"] = out["candidate_logits"] + (phi * self.tile_weight).sum(-1)
        return out


__all__ = ["FiLMBlock1D", "FiLMResNet", "PolicyNetwork", "CANDIDATE_DIM", "masked_logits"]
