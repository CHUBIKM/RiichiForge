"""Residual convolutions and attention with the same public red_4p input and head."""

import torch
from torch import nn
from torch.nn import functional as F

TOKENS = 8
WIDTH = 64
HEADS = 4
LAYERS = {"resnet": 4, "transformer": 3}


class ResidualConv(nn.Module):
    pack_training = False
    specialized = False

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(WIDTH, WIDTH, (1, 3), padding=(0, 1))
        self.conv2 = nn.Conv2d(WIDTH, WIDTH, (1, 3), padding=(0, 1))

    def forward(self, x):
        if self.specialized:
            from .short_ops import Conv8

            if self.pack_training:
                hidden = Conv8.apply(x, self.conv1.weight, self.conv1.bias, True, True)
                y = Conv8.apply(hidden, self.conv2.weight, self.conv2.bias, True, False)
                return torch.add(x, y, alpha=0.5).relu_()
            hidden = Conv8.apply(x, self.conv1.weight, self.conv1.bias)
            return F.relu(
                x
                + 0.5 * Conv8.apply(F.relu(hidden), self.conv2.weight, self.conv2.bias)
            )
        return F.relu(x + 0.5 * self.conv2(F.relu(self.conv1(x))))


class TokenNorm(nn.LayerNorm):
    split_gradient = False

    def forward(self, x):
        if self.split_gradient and torch.is_grad_enabled():
            from .short_ops import Norm64

            return Norm64.apply(x, self.weight, self.bias, self.eps)
        return super().forward(x)


class Encoder(nn.Module):
    specialized = False
    fast_attention = False

    def __init__(self):
        super().__init__()
        self.norm1 = TokenNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.norm2 = TokenNorm(WIDTH)
        self.up = nn.Linear(WIDTH, 2 * WIDTH)
        self.down = nn.Linear(2 * WIDTH, WIDTH)

    def forward(self, x):
        qkv = self.qkv(self.norm1(x))
        if self.specialized:
            from .short_ops import Attention8

            h = Attention8.apply(
                qkv, torch.is_grad_enabled() and qkv.requires_grad, self.fast_attention
            )
        else:
            qkv = qkv.reshape(len(x), TOKENS, 3, HEADS, WIDTH // HEADS)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            h = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            h = h.transpose(1, 2).reshape_as(x)
        x = x + self.proj(h)
        return x + self.down(F.relu(self.up(self.norm2(x))))


class TilePolicy(nn.Module):
    """The learned stem projects a hand and its legal mask to eight ordered tokens."""

    def __init__(self, kind):
        super().__init__()
        if kind not in LAYERS:
            raise ValueError("expected resnet or transformer")
        self.fast_ffn = self.fuse_norm = False
        self.split_k = 1
        self.pack_training = False
        self.kind = kind
        self.stem = nn.Linear(124, TOKENS * WIDTH)
        block = {"resnet": ResidualConv, "transformer": Encoder}[kind]
        self.blocks = nn.Sequential(*(block() for _ in range(LAYERS[kind])))
        self.norm = TokenNorm(WIDTH) if kind == "transformer" else nn.Identity()
        self.head = nn.Linear(TOKENS * WIDTH, 88)
        if kind == "resnet":
            self.blocks.to(memory_format=torch.channels_last)

    def specialize(
        self,
        enabled=True,
        *,
        split_norm=False,
        fast_attention=False,
        fast_ffn=False,
        fuse_norm=False,
        split_k=1,
    ):
        """Opt in before capture. Short kernels support first derivatives in CUDA FP32."""
        if self.kind != "transformer" and (fast_attention or fast_ffn or fuse_norm):
            raise ValueError(
                "fast attention, FFN and residual norm require transformer"
            )
        if split_k not in (1, 64):
            raise ValueError("expected 1 or 64 weight-gradient partitions")
        self.fast_ffn = enabled and fast_ffn
        self.fuse_norm = enabled and fuse_norm
        self.split_k = split_k
        for block in self.blocks:
            block.specialized = enabled
            if self.kind == "transformer":
                block.fast_attention = enabled and fast_attention
        for m in self.modules():
            if isinstance(m, TokenNorm):
                m.split_gradient = enabled and split_norm
        return self

    def pack_for_training(self, enabled=True):
        """Opt into contiguous GEMMs before capture. Repack live weights on each step."""
        self.pack_training = enabled
        for block in self.blocks:
            block.pack_training = enabled
        return self

    def fuse_transformer(self):
        """Use the eight-token FP32 path before constructing GraphPPO or capturing inference."""
        return self.specialize(
            split_norm=True, fast_attention=True, fast_ffn=True, fuse_norm=True
        )

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 124:
            raise ValueError("expected [N,124] public policy input")
        if self.kind == "transformer" and (self.fast_ffn or self.fuse_norm):
            from .short_ops import transformer8

            return transformer8(self, x)
        x = self.stem(x).reshape(-1, TOKENS, WIDTH)
        if self.kind == "resnet":
            if self.blocks[0].specialized:
                return self.head(self.blocks(F.relu(x)).flatten(1))
            # Single spatial row, zero-padded width-three convolution along tokens.
            x = F.relu(x).transpose(1, 2).unsqueeze(2)
            x = self.blocks(x).squeeze(2).transpose(1, 2)
        else:
            x = self.norm(self.blocks(x))
        return self.head(x.flatten(1))
