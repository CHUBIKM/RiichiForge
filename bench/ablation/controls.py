"""Benchmark-only split kernels for the shipped FP16/FP32 fixed-style learner."""

from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mahjong.rl import device_ppo
from mahjong.rl.models import fast_conv, conv_backward, train_head


@triton.jit
def _raw_conv(
    X,
    W,
    T,
    B,
    SKIP,
    N,
    K: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    KEEP_BIAS: tl.constexpr,
    ADD: tl.constexpr,
):
    # Same halo, tile sizes, dot order and accumulator type as fast_conv._conv.
    i = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.arange(0, 64)
    o = tl.program_id(1) * D + tl.arange(0, D)
    t = i % 34
    acc = tl.full((M, D), 0.0, tl.float32)
    for j in tl.static_range(K):
        shift = j - K // 2
        left = (t + shift >= 0) & (t + shift < 34) & (i < N)
        x = tl.load(X + (i[:, None] + shift) * 64 + c[None, :], mask=left[:, None], other=0.0)
        w = tl.load(W + o[:, None] * K * 64 + j * 64 + c[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    if KEEP_BIAS:
        acc += tl.load(B + o)[None, :]
        if ADD:
            acc += tl.load(SKIP + i[:, None] * 64 + o[None, :], mask=i[:, None] < N, other=0.0).to(
                tl.float32
            )
    tl.store(T + i[:, None] * 64 + o[None, :], acc, mask=i[:, None] < N)


@triton.jit
def _epilogue(T, B, SKIP, Y, SIZE, ADD: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    v = tl.load(T + i, i < SIZE, 0.0) + tl.load(B + i % 64)
    if ADD:
        v += tl.load(SKIP + i, i < SIZE, 0.0).to(tl.float32)
    tl.store(Y + i, tl.maximum(v, 0.0), i < SIZE)


def split_forward(x, w, b, skip=None, *, relu_only=False):
    assert x.dtype == w.dtype == torch.float16 and x.is_contiguous() and w.is_contiguous()
    m, d, warps = (32, 32, 2) if len(x) <= 128 else (32, 64, 2) if len(x) <= 2048 else (128, 64, 4)
    n = len(x) * 34
    if relu_only:
        y = torch.empty_like(x)
        _raw_conv[(triton.cdiv(n, m), 64 // d)](
            x,
            w,
            y,
            b,
            x if skip is None else skip,
            n,
            w.shape[1],
            m,
            d,
            True,
            skip is not None,
            num_warps=warps,
        )
        return torch.relu_(y)
    # Materialize the pre-bias FP32 result, never round to FP16 before the residual.
    tmp = torch.empty_like(x, dtype=torch.float32)
    y = torch.empty_like(x)
    _raw_conv[(triton.cdiv(n, m), 64 // d)](
        x, w, tmp, b, x, n, w.shape[1], m, d, False, False, num_warps=warps
    )
    _epilogue[(triton.cdiv(x.numel(), 1024),)](
        tmp, b, skip if skip is not None else x, y, x.numel(), skip is not None
    )
    return y


_stock_conv = fast_conv.conv


def split_residual(x, w, b, skip=None):
    # Do not move the K=1 projection's bias across the dot-product boundary.
    if w.shape[1] == 1:
        return _stock_conv(x, w, b, skip)
    return split_forward(x, w, b, skip)


def split_backward(g, w, y, m, warps, skip=None):
    dx = conv_backward.input_grad(g, w, m, warps, skip=skip)
    return conv_backward.relu_grad(dx, y)


@triton.jit
def _joint(C, Y, N, WIDTH: tl.constexpr):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    h = tl.arange(0, 128)
    o = i[:, None] * 128 + h[None, :]
    z = tl.load(Y + o, mask=i[:, None] < N, other=0.0)
    c = tl.load(C + (i[:, None] // WIDTH) * 128 + h[None, :], mask=i[:, None] < N, other=0.0)
    tl.store(Y + o, libdevice.tanh(c + z), mask=i[:, None] < N)


@triton.jit
def _dot(Y, V, B, OUT, N):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    h = tl.arange(0, 128)
    y = tl.load(Y + i[:, None] * 128 + h[None, :], mask=i[:, None] < N, other=0.0)
    v = tl.load(V + h)
    tl.store(OUT + i, tl.sum(y * v[None, :], axis=1) + tl.load(B), mask=i < N)


class SplitScore(train_head.Score):
    # Keep the original autograd backward, only separate tanh and the final dot.
    @staticmethod
    def forward(ctx, context, candidates, weight, vector, bias, save):
        n, width, _ = candidates.shape
        scores = context.new_empty(n, width)
        joint = torch.nn.functional.linear(candidates, weight)
        grid = (triton.cdiv(n * width, 16),)
        _joint[grid](context, joint, n * width, width, num_warps=4)
        _dot[grid](joint, vector, bias, scores, n * width, num_warps=4)
        ctx.save_for_backward(joint, candidates, vector)
        return scores


class Recompute(device_ppo.DeviceUpdate):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        del self.batch["cache"]

    def _policy(self, compute_value):
        x, choices, _, mask, _, _ = self.encoder.expand(self.batch["frames"], self.width)
        return self.plan(x, choices, mask, self.batch["context"], compute_value=compute_value), mask


class EagerUpdate(device_ppo.DeviceUpdate):
    def _capture(self, fn):
        # Match the graph API without capturing. The one scalar/vector copy
        # keeps the destination address stable for the unmodified gate code.
        out = fn()
        return SimpleNamespace(replay=lambda: out.copy_(fn())), out

    def commit(self):
        self.optimizer.step()


def eager_scan(model):
    model.records = torch.empty(
        (model.scan, model.arena.n, 96), dtype=torch.int32, device=model.device
    )
    model.pred = torch.empty((model.scan, model.arena.n, 3), device=model.device)

    @torch.no_grad()
    def replay():
        for i in range(model.scan):
            model.records[i].copy_(model.arena.frames)
            model.pred[i].copy_(model._tick())

    model.graph = SimpleNamespace(replay=replay)


def configure(model, arm):
    if arm == "no_rollout_graph":
        eager_scan(model)
    elif arm == "no_persistent":
        assert model.arena.n <= model.plan.max_persistent
        model.plan.max_persistent = 0
    elif arm == "no_cache":
        model.arena.encoder.cache_lookahead = lambda frames: None


@contextmanager
def change(arm):
    # Applied to one experiment at a time, including capture and eager replay.
    with ExitStack() as stack:
        if arm == "split_forward":
            stack.enter_context(patch.object(fast_conv, "conv", split_forward))
        elif arm == "split_residual":
            stack.enter_context(patch.object(fast_conv, "conv", split_residual))
        elif arm == "split_relu":
            from functools import partial

            stack.enter_context(
                patch.object(fast_conv, "conv", partial(split_forward, relu_only=True))
            )
        elif arm == "split_backward":
            stack.enter_context(patch.object(fast_conv, "input_relu_grad", split_backward))
        elif arm == "split_score":
            stack.enter_context(patch.object(train_head, "Score", SplitScore))
        elif arm == "no_cache":
            stack.enter_context(patch.object(device_ppo, "DeviceUpdate", Recompute))
        elif arm == "no_update_graph":
            stack.enter_context(patch.object(device_ppo, "DeviceUpdate", EagerUpdate))
        elif arm not in (
            "full",
            "repeat_full",
            "general_agari",
            "enumerate_waits",
            "no_persistent",
            "no_rollout_graph",
        ):
            raise ValueError(arm)
        yield
