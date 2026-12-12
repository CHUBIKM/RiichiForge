"""Fixed-width, constant-style Riichi convolutions for CUDA. Imported on demand."""

import torch
import triton
import triton.language as tl
from .conv_backward import input_relu_grad, weight_grad, relu_grad


@triton.jit
def _conv(
    X,
    W,
    B,
    SKIP,
    Y,
    N,
    K: tl.constexpr,
    ADD: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    IEEE: tl.constexpr,
):
    # Each consecutive 34 positions form one independent hand. Always mask
    # both the left and right halos, even when one tile spans multiple hands.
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
        if IEEE:
            acc = tl.dot(x, tl.trans(w), acc, input_precision="ieee")
        else:
            acc = tl.dot(x, tl.trans(w), acc)
    acc += tl.load(B + o)[None, :]
    ptr = i[:, None] * 64 + o[None, :]
    if ADD:
        acc += tl.load(SKIP + ptr, mask=i[:, None] < N, other=0.0).to(tl.float32)
    tl.store(Y + ptr, tl.maximum(acc, 0.0), mask=i[:, None] < N)


def conv(x, w, b, skip=None, *, m=None, d=None, warps=None):
    if m is None:
        if x.dtype == torch.float32:
            # The IEEE recheck runs on the regular FP32 units. Keep tiles
            # small to limit live accumulators, especially for 32-row graphs.
            m, d, warps = (16, 16, 4) if len(x) <= 16 else (16, 32, 2)
        elif len(x) <= 128:
            m, d, warps = 32, 32, 2
        elif len(x) <= 2048:
            m, d, warps = 32, 64, 2
        else:
            m, d, warps = 128, 64, 4
    if (
        x.ndim != 3
        or x.shape[1:] != (34, 64)
        or not x.is_contiguous()
        or w.shape not in ((64, 1, 64), (64, 3, 64))
        or not w.is_contiguous()
    ):
        raise ValueError("invalid packed convolution layout")
    y = torch.empty_like(x)
    n = x.numel() // 64
    _conv[(triton.cdiv(n, m), 64 // d)](
        x,
        w,
        b,
        skip if skip is not None else x,
        y,
        n,
        w.shape[1],
        skip is not None,
        m,
        d,
        x.dtype == torch.float32,
        num_warps=warps,
    )
    return y


def nchw(x):
    return x.view(-1, 1, 34, 64).permute(0, 3, 1, 2)


class Backbone(torch.autograd.Function):
    """Fuse each input gradient with the preceding ReLU and bias reduction.

    Inputs and parameters are separate tensors so autograd still traverses
    the FiLM folding, bias projection, format conversion and weight casts.
    """

    @staticmethod
    def forward(ctx, x, *params):
        weights = params[0::2]
        layers = [x]
        for i, (w, bias) in enumerate(zip(weights, params[1::2])):
            skip = layers[-2] if i and i % 2 == 0 else None
            layers.append(conv(layers[-1], w, bias, skip))
        ctx.save_for_backward(*weights, *layers)
        return layers[-1]

    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        depth = len(saved) // 2
        weights, layers = saved[:depth], saved[depth:]
        batch = len(dy)
        split = 256 if batch <= 1024 else 512 if batch <= 4096 else 1024
        # 64 rows preserves the independent bias-reduction group boundaries.
        m, warps = 64, 4
        grad, db = relu_grad(dy, layers[-1])
        results = [None] * (2 * depth)
        for i in reversed(range(depth)):
            k = 3 if i else 1
            results[2 * i] = weight_grad(layers[i], grad, k, split)
            results[2 * i + 1] = db
            if i:
                if i % 2 == 0:
                    residual = grad
                grad, db = input_relu_grad(
                    grad,
                    weights[i],
                    layers[i],
                    m,
                    warps,
                    skip=residual if i % 2 else None,
                )
        dx = grad @ weights[0][:, 0] if ctx.needs_input_grad[0] else None
        return dx, *results


def pack(net, style, dtype):
    """Fold a shared FiLM code into each second convolution; preserve autograd."""

    def project(w):
        return w.transpose(-1, -2).to(dtype, memory_format=torch.contiguous_format).contiguous()

    params = [(project(net.input.weight), net.input.bias)]
    # Keep the individual style projections in FP32 and batch the much
    # larger permutations, multiplications and casts across residual layers.
    affine = torch.cat([b.style_fc(style[:1]) for b in net.blocks], dim=0)
    scale, offset = affine.chunk(2, dim=1)
    scale = scale + 1
    first = project(torch.stack([b.conv1.weight for b in net.blocks]))
    second = project(torch.stack([b.conv2.weight for b in net.blocks]) * scale[:, :, None, None])
    bias = torch.stack([b.conv2.bias for b in net.blocks]) * scale + offset
    for block, w1, w2, b2 in zip(net.blocks, first.unbind(), second.unbind(), bias.unbind()):
        params.extend(((w1, block.conv1.bias), (w2, b2)))
    return params


def forward(params, obs, *, training=False, shape=None, channels_last=False):
    dtype = params[0][0].dtype
    x = obs.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format).contiguous()
    if training:
        if dtype == torch.float32:
            raise ValueError("folded IEEE FP32 is an inference-only option")
        if shape is not None:
            raise ValueError("training uses a fixed convolution layout")
        x = Backbone.apply(x, *(p for pair in params for p in pair))
    else:
        kwargs = {} if shape is None else shape
        x = conv(x, *params[0], None, **kwargs)
        for i in range(1, len(params), 2):
            u = conv(x, *params[i], None, **kwargs)
            x = conv(u, *params[i + 1], x, **kwargs)
    return x.float() if channels_last else x.transpose(1, 2).float()


class FixedStylePolicy:
    """Internal execution plan for one trained style; never serialized.

    Rollouts reuse the addresses of the packed weights across optimizer steps.
    Call refresh() at the start of collection. Autograd rebuilds the folded
    weights from the FP32 parameters each minibatch, including gradients for
    both FiLM branches. This plan never accepts a per-row style override.
    """

    def __init__(self, actor, style, dtype=torch.float16):
        if actor.backbone.input.out_channels != 64 or dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("expected 64 channels and FP16, BF16 or inference FP32")
        self.actor = actor
        self.device = actor.backbone.input.weight.device
        if self.device.type != "cuda" or torch.cuda.get_device_capability(self.device)[0] < 8:
            raise ValueError("tensor-core path needs a CUDA SM80+ device")
        self.style = torch.as_tensor(style, dtype=torch.float32, device=self.device).view(1, 3)
        self.dtype = dtype
        self.params = None
        self.persistent = None
        self.max_persistent = min(
            1024, 6 * torch.cuda.get_device_properties(self.device).multi_processor_count
        )
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        weights = pack(self.actor.backbone, self.style, self.dtype)
        if self.params is None:
            self.params = [(w.detach(), b.detach()) for w, b in weights]
        else:
            for (old_w, old_b), (w, b) in zip(self.params, weights):
                old_w.copy_(w)
                old_b.copy_(b)
        if self.persistent is not None:
            self.persistent.refresh(self)

    def close(self):
        if self.persistent is not None:
            self.persistent.close()
            self.persistent = None

    def frozen_features(self, obs, *, channels_last=False):
        if self.dtype == torch.float16 and len(obs) <= self.max_persistent and obs.is_contiguous():
            if self.persistent is None:
                from .small_batch import Persistent

                with torch.cuda.device(self.device):
                    self.persistent = Persistent(self)
            x = self.persistent(obs)
            return x if channels_last else x.transpose(1, 2)
        return forward(self.params, obs, channels_last=channels_last)

    def __call__(self, obs, candidates, mask, context, *, compute_value=True):
        training = torch.is_grad_enabled()
        if training:
            params = pack(self.actor.backbone, self.style, self.dtype)
            features = forward(params, obs, training=True)
        else:
            features = self.frozen_features(obs)
        from .train_head import forward as score

        return score(self.actor, features, obs, candidates, mask, context, compute_value)
