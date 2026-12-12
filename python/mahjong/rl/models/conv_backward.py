"""Tensor-core input gradients and deterministic split-K weight gradients."""

import torch
import triton
import triton.language as tl


@triton.jit
def _input_grad(
    G, W, DX, SKIP, Y, P, N, M: tl.constexpr, ADD: tl.constexpr, GATE: tl.constexpr
):
    r = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.arange(0, 64)
    t = r % 34
    v = tl.full((M, 64), 0.0, tl.float32)
    for k in tl.static_range(3):
        a = 1 - k
        live = (r < N) & (t + a >= 0) & (t + a < 34)
        g = tl.load(
            G + (r[:, None] + a) * 64 + c[None, :], mask=live[:, None], other=0.0
        )
        w = tl.load(W + c[:, None] * 192 + k * 64 + c[None, :])
        v = tl.dot(g, w, v)
    if ADD:
        residual = tl.load(
            SKIP + r[:, None] * 64 + c[None, :], mask=r[:, None] < N, other=0.0
        )
        # Preserve rounding at the un-fused activation/skip boundary.
        v = v.to(residual.dtype) + residual
    offset = r[:, None] * 64 + c[None, :]
    if GATE:
        x = tl.load(Y + offset, mask=r[:, None] < N, other=0.0)
        v = tl.where(x > 0, v.to(x.dtype), 0.0)
        tl.store(P + tl.program_id(0) * 64 + c, tl.sum(v.to(tl.float32), axis=0))
    tl.store(DX + offset, v, mask=r[:, None] < N)


@triton.jit
def _weight_grad(X, G, P, N, K: tl.constexpr, SPLIT: tl.constexpr, R: tl.constexpr):
    group = tl.program_id(0)
    k = group % K
    base = (group // K) * SPLIT
    c = tl.arange(0, 64)
    v = tl.full((64, 64), 0.0, tl.float32)
    for j in range(0, SPLIT, R):
        r = base + j + tl.arange(0, R)
        g = tl.load(G + r[:, None] * 64 + c[None, :], mask=r[:, None] < N, other=0.0)
        q = r + k - K // 2
        t = r % 34 + k - K // 2
        live = (t >= 0) & (t < 34) & (r < N)
        x = tl.load(X + q[:, None] * 64 + c[None, :], mask=live[:, None], other=0.0)
        v = tl.dot(tl.trans(g), x, v)
    tl.store(P + group * (64 * 64) + c[:, None] * 64 + c[None, :], v)


@triton.jit
def _reduce_grad(P, DW, S, K: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    col = (tl.program_id(0) % (4096 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    k = tl.program_id(0) // (4096 // BLOCK)
    acc = tl.full((ROWS, BLOCK), 0.0, tl.float32)
    for base in range(0, S, ROWS):
        i = base + tl.arange(0, ROWS)
        acc += tl.load(
            P + (i[:, None] * K + k) * 4096 + col[None, :],
            mask=i[:, None] < S,
            other=0.0,
        )
    dst = col // 64 * K * 64 + k * 64 + col % 64
    tl.store(DW + dst, tl.sum(acc, axis=0))


def input_grad(g, w, m=64, warps=4, skip=None):
    n = len(g) * 34
    dx = torch.empty_like(g)
    _input_grad[(triton.cdiv(n, m),)](
        g,
        w,
        dx,
        skip if skip is not None else g,
        g,
        g,
        n,
        m,
        skip is not None,
        False,
        num_warps=warps,
    )
    return dx


def input_relu_grad(g, w, y, m, warps, skip=None):
    """Compute dX and apply the preceding ReLU and bias derivative while in registers."""
    n = len(g) * 34
    groups = triton.cdiv(n, m)
    dx = torch.empty_like(g)
    tmp = torch.empty((groups, 64), dtype=torch.float32, device=g.device)
    _input_grad[(groups,)](
        g,
        w,
        dx,
        skip if skip is not None else g,
        y,
        tmp,
        n,
        m,
        skip is not None,
        True,
        num_warps=warps,
    )
    return dx, tmp.sum(0)


def weight_grad(x, g, k, split=256, r=32, warps=4):
    n = len(g) * 34
    s = triton.cdiv(n, split)
    p = torch.empty((s, k, 64, 64), dtype=torch.float32, device=g.device)
    dw = torch.empty((64, k, 64), dtype=g.dtype, device=g.device)
    _weight_grad[(s * k,)](x, g, p, n, k, split, r, num_warps=warps)
    _reduce_grad[(k * 64,)](p, dw, s, k, 64, 16, num_warps=4)
    return dw


@triton.jit
def _relu_bias(DY, Y, DZ, P, N, R: tl.constexpr):
    group = tl.program_id(0)
    i = group * R + tl.arange(0, R)
    c = tl.arange(0, 64)
    offset = i[:, None] * 64 + c[None, :]
    valid = i[:, None] < N
    g = tl.load(DY + offset, mask=valid, other=0.0)
    y = tl.load(Y + offset, mask=valid, other=0.0)
    grad = tl.where(y > 0.0, g, 0.0)
    tl.store(DZ + offset, grad, mask=valid)
    tl.store(P + group * 64 + c, tl.sum(grad.to(tl.float32), axis=0))


def relu_grad(dy, y):
    n = y.numel() // 64
    groups = triton.cdiv(n, 64)
    dz = torch.empty_like(y)
    tmp = torch.empty((groups, 64), device=y.device, dtype=torch.float32)
    _relu_bias[(groups,)](dy.contiguous(), y, dz, tmp, n, 64, num_warps=4)
    return dz, tmp.sum(0)
