"""Frozen greedy head for one-hot engine candidates. No training approximation."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.nn import functional as F

from .tile_features import _encoder


@triton.jit
def _score(
    CONTEXT,
    MATCH,
    TABLE,
    A,
    COUNT,
    SCORE,
    BIAS,
    PHI,
    THETA,
    OUT,
    N,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
):
    a = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row = a // WIDTH
    alive = (a < N) & ((a % WIDTH) < tl.load(COUNT + row, mask=a < N, other=0.0))
    i = tl.arange(0, 64)
    f = tl.load(A + a[:, None] * 47 + i[None, :], mask=alive[:, None] & (i[None, :] < 47), other=0.0)
    # Legal rows from candidate_features have one kind, zero/one tile and
    # a red flag. Sentinel 34 covers tile-less abortive-draw actions.
    key = tl.max(tl.where((i[None, :] < 12) & (f > 0.0), i[None, :], 0), axis=1)
    t = tl.max(tl.where((i[None, :] >= 12) & (i[None, :] < 46) & (f > 0.0), i[None, :] - 11, 0), axis=1)
    red = tl.load(A + a * 47 + 46, mask=alive, other=0.0) != 0
    idx = key * 70 + tl.where(t == 0, 34, t - 1) * 2 + red.to(tl.int32)
    c = tl.arange(0, 128)
    context = tl.load(CONTEXT + row[:, None] * 128 + c[None, :], mask=alive[:, None], other=0.0)
    match = tl.load(MATCH + row[:, None] * 128 + c[None, :], mask=alive[:, None], other=0.0)
    context = libdevice.tanh(context + match)
    candidate = tl.load(TABLE + idx[:, None] * 128 + c[None, :])
    weight = tl.load(SCORE + c)
    v = libdevice.tanh(context + candidate)
    s = tl.sum(v * weight[None, :], axis=1) + tl.load(BIAS)
    if TILE:
        k = tl.arange(0, 32)
        phi = tl.load(
            PHI + a[:, None] * 24 + k[None, :], mask=alive[:, None] & (k[None, :] < 24), other=0.0
        )
        scale = tl.load(THETA + k, mask=k < 24, other=0.0)
        s += tl.sum(phi * scale[None, :], axis=1)
    tl.store(OUT + a, tl.where(alive, s, -float("inf")), mask=a < N)


class FrozenHead:
    def __init__(self, plan):
        self.plan = plan
        h = plan.actor.heads
        # Permute context weights once rather than each activation.
        self.weight = h.context.weight.view(128, 64, 34).transpose(1, 2).reshape(128, -1).contiguous()
        w = h.candidate.weight.T.contiguous()
        tile = torch.cat((w[12:46], torch.zeros_like(w[:1])))
        base = w[:12, None, :] + tile[None, :, :]
        self.table = torch.stack((base, base + w[46]), dim=2).reshape(-1, 128)

    def __call__(self, obs, actions, context, counts):
        actor = self.plan.actor
        h = actor.heads
        x = self.plan.frozen_features(obs, channels_last=True)
        c = F.linear(x.flatten(1), self.weight, h.context.bias)
        result = obs.new_empty(actions.shape[:2])
        phi, theta = obs, obs
        if actor.tile_weight is not None:
            phi = _encoder(obs.device).tile_features(obs, actions, counts)
            theta = actor.tile_weight
        size = result.numel()
        rows = 1 if len(obs) < 16 else 4 if len(obs) < 256 else 8
        _score[(triton.cdiv(size, rows),)](
            c,
            h.match_context(context),
            self.table,
            actions,
            counts,
            h.score.weight,
            h.score.bias,
            phi,
            theta,
            result,
            size,
            result.shape[1],
            actor.tile_weight is not None,
            rows,
            num_warps=1 if rows == 1 else 4,
        )
        return result
