"""Training-only oracle adapter; its public actor has no hidden-input interface."""

import torch
from torch import nn

from . import PolicyNetwork


def oracle_keep_probability(update, anneal_updates):
    if update < 0 or anneal_updates < 0:
        raise ValueError('update counts must be nonnegative')
    return max(0.0, 1.0 - update / anneal_updates) if anneal_updates else 0.0


class OracleGuidedPolicy(nn.Module):
    def __init__(self, channels=64, blocks=50):
        super().__init__()
        self.actor = PolicyNetwork(channels=channels, blocks=blocks)
        # No bias: all-zero oracle gives exactly the ordinary public actor.
        self.adapter = nn.Conv1d(16, channels, 1, bias=False)

    def forward(self, obs, style, candidates, legal_mask, match_context=None,
                oracle=None, oracle_mask=None, compute_aux: bool = True,
                compute_value: bool = True):
        features = self.actor.backbone(obs, style)
        if oracle is not None:
            if oracle.shape != (obs.shape[0], 16, 34) or oracle_mask is None or \
                    oracle_mask.shape != oracle.shape or oracle_mask.dtype != torch.bool:
                raise ValueError('oracle and saved bool mask must have shape [B,16,34]')
            # masked_fill also removes masked NaN/inf. Never resample in forward.
            features = features + self.adapter(oracle.masked_fill(~oracle_mask, 0.0))
        elif oracle_mask is not None:
            raise ValueError('mask supplied without oracle')
        return self.actor.heads(features, candidates, legal_mask, match_context,
                                compute_aux=compute_aux, compute_value=compute_value)
