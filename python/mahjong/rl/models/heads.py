"""Candidate-conditioned decision heads and strict legal-action masking."""

from contextlib import nullcontext

import torch
from torch import nn

# 7 turn kinds + 5 reaction kinds, tile one-hot, red flag.
CANDIDATE_DIM = 12 + 34 + 1


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.shape != logits.shape or mask.dtype != torch.bool:
        raise ValueError("mask must be bool with the same shape as logits")
    if logits.is_cuda and torch.cuda.is_current_stream_capturing():
        # A host scalar read during capture is illegal. The rollout path
        # also validates candidate counts on the host before every replay.
        torch._assert_async(mask.any(dim=-1).all(), "empty legal action mask")
    elif not mask.any(dim=-1).all():
        raise ValueError("each decision must have at least one legal action")
    return logits.masked_fill(~mask, -torch.inf)


class PolicyHeads(nn.Module):
    """Keep tile positions, condition binary heads on the specific candidate.

    Candidate logits form ONE distribution over exact engine actions. Binary
    heads are auxiliary outputs, not independently sampled competing decisions.
    """

    def __init__(self, channels: int, hidden: int = 128):
        super().__init__()
        self.fp32_projection = False
        self.discard = nn.Conv1d(channels, 1, 1)
        self.context = nn.Linear(channels * 34, hidden)
        self.match_context = nn.Linear(16, hidden, bias=False)
        self.candidate = nn.Linear(CANDIDATE_DIM, hidden, bias=False)
        self.score = nn.Linear(hidden, 1)
        self.binary = nn.ModuleDict({name: nn.Linear(hidden, 2)
                                     for name in ("riichi", "chow", "pong", "kong")})
        self.value = nn.Linear(hidden, 1)

    def forward(self, features: torch.Tensor, candidates: torch.Tensor,
                legal_mask: torch.Tensor, match_context: torch.Tensor | None = None,
                compute_aux: bool = True, compute_value: bool = True) -> dict[str, torch.Tensor]:
        if candidates.ndim != 3 or candidates.shape[0] != features.shape[0] or candidates.shape[-1] != CANDIDATE_DIM:
            raise ValueError(f"candidates must have shape [B,A,{CANDIDATE_DIM}]")
        if match_context is not None and match_context.shape != (features.shape[0], 16):
            raise ValueError('match_context must have shape [B,16]')
        # Small sampling batches and large learner minibatches can choose
        # different GEMMs. Keep the complete projection FP32 when requested.
        precision = (torch.amp.autocast(device_type=features.device.type, enabled=False)
                     if self.fp32_projection else nullcontext())
        with precision:
            if self.fp32_projection:
                features, candidates = features.float(), candidates.float()
                if match_context is not None:
                    match_context = match_context.float()
            context = self.context(features.flatten(1))
            if match_context is not None:
                context = context + self.match_context(match_context)
            context = torch.tanh(context)
            joint = torch.tanh(context.unsqueeze(1) + self.candidate(candidates))
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            joint_f32 = joint.float()
            out: dict[str, torch.Tensor] = {
                "candidate_logits": masked_logits(self.score(joint_f32).squeeze(-1), legal_mask),
            }
            if compute_value:
                out["value"] = self.value(context.float()).squeeze(-1)
        if compute_aux:
            for name, head in self.binary.items():
                out[name] = head(joint)
            out["discard"] = self.discard(features).squeeze(1)
        return out
