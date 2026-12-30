"""Optional FP32 CUDA paths for the eight-token policy. No CUDA work on import."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import weakref

import torch
from torch.autograd.function import once_differentiable


class ShortOps:
    def __init__(self, device):
        from ..cuda_discard import _checked, _compile, PTR

        self.driver = ct.CDLL("libcuda.so.1")
        self.module = PTR()
        major, minor = torch.cuda.get_device_capability(device)
        path = Path(__file__).with_suffix(".cu")
        _checked(
            self.driver.cuModuleLoadData,
            ct.byref(self.module),
            _compile(10 * major + minor, path),
        )
        self.release = weakref.finalize(self, self.driver.cuModuleUnload, self.module)
        self.context = PTR()
        _checked(self.driver.cuCtxGetCurrent, ct.byref(self.context))
        self.handles = {}
        for name in (
            "attend8_fwd",
            "attend8_bwd",
            "window8",
            "residual_window8",
            "fold8",
            "norm64_params",
            "bias_tile",
            "residual_norm",
        ):
            handle = PTR()
            _checked(
                self.driver.cuModuleGetFunction,
                ct.byref(handle),
                self.module,
                name.encode(),
            )
            self.handles[name] = handle

    def call(self, name, n, *tensors):
        from ..cuda_discard import CudaDiscard, PTR, _checked

        if not 0 < n <= 2**20 or any(
            t is not None
            and (
                t.device.index != torch.cuda.current_device()
                or t.dtype != torch.float32
                or not t.is_contiguous()
                or t.data_ptr() % 16
            )
            for t in tensors
        ):
            raise ValueError("expected contiguous aligned FP32 CUDA buffers")
        if name == "residual_window8":
            skip, delta, window = tensors
            if (
                skip is None
                or delta is None
                or skip.numel() != n * 512
                or delta.numel() != n * 512
                or (window is not None and window.numel() != n * 1536)
            ):
                raise ValueError(
                    "expected 8 x 64 features and optional 8 x 192 windows"
                )
        args = [PTR() if t is None else PTR(t.data_ptr()) for t in tensors] + [
            ct.c_int(n)
        ]
        blocks = (n + 1) // 2
        if name == "bias_tile":
            width = tensors[0].shape[-1]
            if width not in (64, 128, 192, 512):
                raise ValueError("unsupported bias width")
            args.insert(-1, ct.c_int(width))
            blocks = (n + 127) // 128 * (width // 64)
        elif name == "norm64_params":
            blocks = (n + 127) // 128
        elif name == "residual_norm":
            blocks = (n + 15) // 16
        # A fresh autograd worker may enter this op before its first cuBLAS
        # call. Driver launches require a context on that thread as well.
        current = PTR()
        _checked(self.driver.cuCtxGetCurrent, ct.byref(current))
        push = current.value != self.context.value
        if push:
            _checked(self.driver.cuCtxPushCurrent_v2, self.context)
        try:
            CudaDiscard._launch(
                self,
                self.handles[name],
                blocks,
                256,
                torch.cuda.current_stream(),
                args,
            )
        finally:
            if push:
                _checked(self.driver.cuCtxPopCurrent_v2, ct.byref(current))


@lru_cache(maxsize=8)
def ops(device):
    # A device query alone need not make the primary CUDA context current.
    # Establish it before the first raw driver call, including on a cold worker.
    with torch.cuda.device(device):
        torch.empty(1, device=device)
        return ShortOps(device)


class Attention8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, save, fast=False):
        if qkv.shape[1:] != (8, 192):
            raise ValueError("expected [N,8,192] packed QKV")
        n = len(qkv)
        if fast:
            y = qkv.new_empty((n, 8, 64))
            ops(qkv.device).call("attend8_fwd", n, qkv, y)
        else:
            q, k, v = qkv.reshape(n, 8, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
            h = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            y = h.transpose(1, 2).reshape(n, 8, 64).contiguous()
        if save:
            ops(qkv.device)
            ctx.save_for_backward(qkv, y)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        qkv, y = ctx.saved_tensors
        dx = torch.empty_like(qkv)
        ops(qkv.device).call("attend8_bwd", len(qkv), qkv, y, dy.contiguous(), dx)
        return (dx, None, None)[: len(ctx.needs_input_grad)]


class Conv8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, transpose=False, relu=False):
        if (
            x.shape[1:] != (8, 64)
            or weight.shape != (64, 64, 1, 3)
            or bias.shape != (64,)
        ):
            raise ValueError("expected [N,8,64] with a 1x3 width-64 convolution")
        packed = x.new_empty((len(x) * 8, 192))
        ops(x.device).call("window8", len(x), x, packed)
        w = weight.permute(0, 2, 3, 1).reshape(64, 192)
        wt = w.t().contiguous() if transpose else w.t()
        y = (
            torch._addmm_activation(bias, packed, wt)
            if relu
            else torch.addmm(bias, packed, wt)
        )
        ctx.save_for_backward(packed, w, y if relu else None)
        return y.view(-1, 8, 64)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, w, act = ctx.saved_tensors
        n = len(dy)
        g = dy.reshape(-1, 64)
        if act is not None:
            g = torch.ops.aten.threshold_backward.default(g, act, 0.0)
        if n % 256 == 0:
            dw = torch.bmm(
                g.view(-1, 512, 64).transpose(1, 2), x.view(-1, 512, 192)
            ).sum(0)
        else:
            dw = g.t() @ x
        dx = dy.new_empty((n, 8, 64))
        ops(dy.device).call("fold8", n, g @ w, dx)
        return (dx, dw.reshape(64, 1, 3, 64).permute(0, 3, 1, 2), g.sum(0), None, None)[
            : len(ctx.needs_input_grad)
        ]


class Norm64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, eps):
        if x.shape[1:] != (8, 64) or not x.is_cuda or x.dtype != torch.float32:
            raise ValueError("expected [N,8,64] FP32 CUDA activation")
        x = x.contiguous()
        y, m, r = torch.native_layer_norm(x, (64,), w, b, eps)
        ctx.save_for_backward(x, m, r, w, b)
        ops(x.device)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, m, r, w, b = ctx.saved_tensors
        g = g.contiguous()
        dx, _, _ = torch.ops.aten.native_layer_norm_backward.default(
            g, x, [64], m, r, w, b, [True, False, False]
        )
        n = len(x) * 8
        partial = x.new_empty(((n + 127) // 128, 128))
        ops(x.device).call("norm64_params", n, x, g, m, r, partial)
        dw, db = partial.sum(0).chunk(2)
        return dx, dw, db, None


class ResidualNorm(torch.autograd.Function):
    """Return both the skip tensor and its normalized view to the next block."""

    @staticmethod
    def forward(ctx, x, skip, w, b):
        if (
            x.shape[1:] != (8, 64)
            or w.shape != (64,)
            or b.shape != (64,)
            or (skip is not None and skip.shape != x.shape)
        ):
            raise ValueError("expected 8 tokens, 64 channels")
        s = torch.empty_like(x)
        y = torch.empty_like(x)
        m = x.new_empty((len(x), 8, 1))
        r = torch.empty_like(m)
        ops(x.device).call("residual_norm", len(x) * 8, x, skip, w, b, s, y, m, r)
        ctx.has_skip = skip is not None
        ctx.save_for_backward(s, m, r, w, b)
        ctx.set_materialize_grads(False)
        return s, y

    @staticmethod
    @once_differentiable
    def backward(ctx, ds, dy):
        x, m, r, w, b = ctx.saved_tensors
        if dy is None:
            return ds, ds if ctx.has_skip else None, None, None
        dy = dy.contiguous()
        dx, _, _ = torch.ops.aten.native_layer_norm_backward.default(
            dy, x, [64], m, r, w, b, [True, False, False]
        )
        if ds is not None:
            dx.add_(ds)
        n = len(x) * 8
        partial = x.new_empty(((n + 127) // 128, 128))
        ops(x.device).call("norm64_params", n, x, dy, m, r, partial)
        dw, db = partial.sum(0).chunk(2)
        return dx, dx if ctx.has_skip else None, dw, db


class LinearTile(torch.autograd.Function):
    """FP32 linear or linear+ReLU, tiled bias reduction, optional split-K dW."""

    @staticmethod
    def forward(ctx, x, w, b, relu, split, pack=False):
        h = x.reshape(-1, x.size(-1))
        if (
            w.shape[0] not in (64, 128, 192, 512)
            or x.dtype != torch.float32
            or not x.is_cuda
        ):
            raise ValueError("unsupported linear shape or dtype")
        wt = w.t().contiguous() if pack and len(h) == 8192 * 8 else w.t()
        result = torch._addmm_activation(b, h, wt) if relu else torch.addmm(b, h, wt)
        ctx.save_for_backward(h, w, result if relu else None)
        ctx.shape = x.shape
        ctx.split = split
        return result.view(*x.shape[:-1], len(w))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        h, w, act = ctx.saved_tensors
        n = len(h)
        g = grad.reshape(n, len(w)).contiguous()
        gate = None if act is None else torch.empty_like(g)
        partial = g.new_empty(((n + 127) // 128, len(w)))
        ops(g.device).call("bias_tile", n, g, act, gate, partial)
        db = partial.sum(0)
        if gate is not None:
            g = gate
        dx = (g @ w).view(ctx.shape) if ctx.needs_input_grad[0] else None
        if ctx.split > 1 and n % ctx.split == 0:
            d = g.view(ctx.split, -1, len(w)).transpose(1, 2)
            dw = torch.bmm(d, h.reshape(ctx.split, -1, h.shape[1])).sum(0)
        else:
            dw = g.t() @ h
        return (dx, dw, db, None, None, None)[: len(ctx.needs_input_grad)]


def transformer8(net, obs):
    """Fuse residual addition with the following pre-norm across block boundaries."""

    def linear(layer, x, relu=False):
        if not net.fast_ffn:
            return torch.relu(layer(x)) if relu else layer(x)
        split = (
            net.split_k if layer.out_features == 128 or layer.in_features == 128 else 1
        )
        return LinearTile.apply(
            x, layer.weight, layer.bias, relu, split, net.pack_training
        )

    def norm(layer, x, skip=None):
        if not net.fuse_norm:
            residual = x if skip is None else x + skip
            return residual, layer(residual)
        return ResidualNorm.apply(x, skip, layer.weight, layer.bias)

    s = net.stem(obs).reshape(-1, 8, 64)
    s, h = norm(net.blocks[0].norm1, s)
    for i, block in enumerate(net.blocks):
        qkv = linear(block.qkv, h)
        h = Attention8.apply(
            qkv, torch.is_grad_enabled() and qkv.requires_grad, block.fast_attention
        )
        s, h = norm(block.norm2, s, linear(block.proj, h))
        ff = linear(block.down, linear(block.up, h, True))
        next_norm = net.blocks[i + 1].norm1 if i + 1 < len(net.blocks) else net.norm
        s, h = norm(next_norm, s, ff)
    return net.head(h.flatten(1))
