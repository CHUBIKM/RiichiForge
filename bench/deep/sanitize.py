"""Isolate short convolution/attention kernels for NVIDIA Compute Sanitizer."""

import torch
from mahjong.rl.models.short_ops import Attention8, Conv8, Norm64
from torch.nn import functional as F


def check(call, reference, inputs):
    a = call(*inputs)
    b = reference(*inputs)
    grad = torch.randn_like(b)
    da = torch.autograd.grad(a, inputs, grad)
    db = torch.autograd.grad(b, inputs, grad)
    torch.testing.assert_close(a, b, atol=5e-5, rtol=1e-5)
    for got, want in zip(da, db):
        assert (got - want).norm() < 1.0e-5 * want.norm().clamp_min(1.0e-6)


def attention(x):
    q, k, v = x.reshape(len(x), 8, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, 8, 64)


if __name__ == "__main__":
    torch.manual_seed(3411)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def rand(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    for n in (1, 17, 256):
        check(lambda x: Attention8.apply(x, True), attention, [rand(n, 8, 192)])
        check(
            Conv8.apply,
            lambda x, w, b: F.conv1d(
                x.transpose(1, 2), w.squeeze(2), b, padding=1
            ).transpose(1, 2),
            [rand(n, 8, 64), rand(64, 64, 1, 3), rand(64)],
        )
        check(
            lambda x, w, b: Norm64.apply(x, w, b, 1.0e-5),
            lambda x, w, b: F.layer_norm(x, (64,), w, b),
            [rand(n, 8, 64), rand(64), rand(64)],
        )
        print(n, "attention, convolution and LayerNorm verified", flush=True)
