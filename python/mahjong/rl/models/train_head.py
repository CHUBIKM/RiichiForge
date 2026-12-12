"""Candidate scoring and its FP32 gradient, with the joint activation kept only for learning."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .heads import masked_logits
from .tile_features import _encoder


@triton.jit
def _score(C, V, BIAS, Y, OUT, N, WIDTH: tl.constexpr, SAVE: tl.constexpr, M: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    h = tl.arange(0, 128)
    z = tl.load(Y + i[:, None] * 128 + h[None, :], mask=i[:, None] < N, other=0.0)
    context = tl.load(C + (i[:, None] // WIDTH) * 128 + h[None, :], mask=i[:, None] < N, other=0.0)
    y = libdevice.tanh(context + z)
    if SAVE:
        tl.store(Y + i[:, None] * 128 + h[None, :], y, mask=i[:, None] < N)
    v = tl.load(V + h)
    score = tl.sum(y * v[None, :], axis=1) + tl.load(BIAS)
    tl.store(OUT + i, score, mask=i < N)


@triton.jit
def _backward(Y, V, G, DC, DZ, DV, WIDTH: tl.constexpr, M: tl.constexpr):
    # Reuse each joint activation in both terms and reduce all legal candidates.
    b = tl.program_id(0)
    i = tl.arange(0, M)
    c = tl.arange(0, 128)
    o = (b * WIDTH + i[:, None]) * 128 + c[None, :]
    y = tl.load(Y + o, mask=i[:, None] < WIDTH, other=0.0)
    g = tl.load(G + b * WIDTH + i, mask=i < WIDTH, other=0.0)
    v = tl.load(V + c)
    dz = (g[:, None] * v[None, :]) * (1.0 - y * y)
    tl.store(DZ + o, dz, mask=i[:, None] < WIDTH)
    tl.store(DC + b * 128 + c, tl.sum(dz, axis=0))
    tl.store(DV + b * 128 + c, tl.sum(g[:, None] * y, axis=0))


class Score(torch.autograd.Function):
    @staticmethod
    def forward(ctx, context, candidates, weight, vector, bias, save):
        n, width, _ = candidates.shape
        scores = context.new_empty(n, width)
        joint = torch.nn.functional.linear(candidates, weight)
        _score[(triton.cdiv(n * width, 16),)](
            context,
            vector,
            bias,
            joint,
            scores,
            n * width,
            width,
            save,
            16,
            num_warps=4,
        )
        ctx.save_for_backward(joint, candidates, vector)
        return scores

    @staticmethod
    def backward(ctx, dy):
        joint, candidates, vector = ctx.saved_tensors
        n, width, _ = joint.shape
        dc = joint.new_empty((n, 128))
        dv = torch.empty_like(dc)
        dz = torch.empty_like(joint)
        _backward[(n,)](
            joint, vector, dy.contiguous(), dc, dz, dv, width, triton.next_power_of_2(width), num_warps=4
        )
        dw = dz.view(-1, 128).T @ candidates.view(-1, 47)
        return dc, None, dw, dv.sum(0, keepdim=True), dy.sum().reshape(1), None


def forward(actor, features, obs, candidates, mask, context, compute_value):
    h = actor.heads
    if candidates.requires_grad:
        raise ValueError("candidate encodings are fixed training inputs")
    if features.shape[1:] != (64, 34) or candidates.shape[2] != 47 or not 1 <= candidates.shape[1] <= 48:
        raise ValueError("invalid feature shape")
    w = h.context.weight.view(128, 64, 34).transpose(1, 2).reshape(128, -1)
    x = features.transpose(1, 2).flatten(1)
    c = torch.tanh(torch.nn.functional.linear(x, w, h.context.bias) + h.match_context(context))
    choices = candidates.contiguous()
    logits = Score.apply(
        c, choices, h.candidate.weight, h.score.weight, h.score.bias, torch.is_grad_enabled()
    )
    scores = masked_logits(logits, mask)
    if actor.tile_weight is not None:
        phi = _encoder(obs.device).tile_features(obs, choices, mask=mask.contiguous())
        scores = scores + torch.mv(phi.view(-1, 24), actor.tile_weight).view_as(scores)
    result = dict(candidate_logits=scores)
    if compute_value:
        result["value"] = h.value(c).squeeze(-1)
    return result
