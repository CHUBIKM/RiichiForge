"""Run under Compute Sanitizer. Only synthetic data is used here."""

import torch
from torch.nn import functional as F
from mahjong.rl.models.short_ops import Attention8, LinearTile, ResidualNorm


def compare(func, ref, args):
    a = func(*args)
    b = ref(*args)
    g = tuple(torch.randn_like(y) for y in b)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
    da = torch.autograd.grad(a, args, g)
    db = torch.autograd.grad(b, args, g)
    for x, y in zip(da, db):
        assert torch.isfinite(x).all()
        assert (x - y).norm() <= 1.0e-5 * y.norm().clamp_min(1.0e-6)


def attention(x):
    q, k, v = x.reshape(len(x), 8, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
    return (F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, 8, 64),)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.manual_seed(41627)
    torch.backends.cuda.matmul.allow_tf32 = False

    def rand(*dims):
        return torch.randn(*dims, device="cuda", requires_grad=True)

    for n in (1, 17, 256):
        compare(
            lambda x: (Attention8.apply(x, True, True),), attention, [rand(n, 8, 192)]
        )
        compare(
            lambda x, s, w, b: ResidualNorm.apply(x, s, w, b),
            lambda x, s, w, b: (x + s, F.layer_norm(x + s, (64,), w, b)),
            [rand(n, 8, 64), rand(n, 8, 64), rand(64), rand(64)],
        )
        compare(
            lambda x, w, b: (ResidualNorm.apply(x, None, w, b)[1],),
            lambda x, w, b: (F.layer_norm(x, (64,), w, b),),
            [rand(n, 8, 64), rand(64), rand(64)],
        )
        for cols in (64, 128, 192):
            compare(
                lambda x, w, b: (LinearTile.apply(x, w, b, cols == 128, 1),),
                lambda x, w, b: (
                    F.relu(F.linear(x, w, b)) if cols == 128 else F.linear(x, w, b),
                ),
                [rand(n, 8, 64), rand(cols, 64), rand(cols)],
            )
        print(n, "attention, residual norm and FFN passed", flush=True)
