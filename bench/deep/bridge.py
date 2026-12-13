"""Copy PyTorch parameters once. Both paths use FP32 and the same token ordering."""

import json
from pathlib import Path

import jax
import jax.numpy as j
from ppo import torch
from online import array
from train_pair import settings
from policy import weights
from clone import load
from mahjong.rl.models.paired import WIDTH, HEADS, TOKENS, LAYERS


def parameters(net):
    return {k: j.asarray(array(p)) for k, p in net.named_parameters()}


def implementation(kind):
    def forward(params, x):
        def linear(x, k):
            return x @ params[k + ".weight"].T + params[k + ".bias"]

        def norm(x, k):
            c = x - j.mean(x, axis=-1, keepdims=True)
            v = j.mean(c * c, axis=-1, keepdims=True)
            return (
                c * jax.lax.rsqrt(v + 1.0e-5) * params[k + ".weight"]
                + params[k + ".bias"]
            )

        def conv(x, k):
            w = params[k + ".weight"][:, :, 0, :].transpose(2, 1, 0)
            return (
                jax.lax.conv_general_dilated(
                    x, w, (1,), "SAME", dimension_numbers=("NWC", "WIO", "NWC")
                )
                + params[k + ".bias"]
            )

        x = linear(x, "stem").reshape(-1, TOKENS, WIDTH)
        if kind == "resnet":
            x = jax.nn.relu(x)
            for i in range(LAYERS[kind]):
                k = f"blocks.{i}."
                x = jax.nn.relu(
                    x + 0.5 * conv(jax.nn.relu(conv(x, k + "conv1")), k + "conv2")
                )
        else:
            for i in range(LAYERS[kind]):
                k = f"blocks.{i}."
                qkv = linear(norm(x, k + "norm1"), k + "qkv").reshape(
                    -1, TOKENS, 3, HEADS, WIDTH // HEADS
                )
                q, key, v = qkv.transpose(2, 0, 3, 1, 4)
                a = jax.nn.softmax(
                    (q @ key.swapaxes(-1, -2)) * (WIDTH // HEADS) ** -0.5, axis=-1
                )
                x = x + linear(
                    (a @ v).transpose(0, 2, 1, 3).reshape(x.shape), k + "proj"
                )
                x = x + linear(
                    jax.nn.relu(linear(norm(x, k + "norm2"), k + "up")), k + "down"
                )
            x = norm(x, "norm")
        return linear(x.reshape(len(x), -1), "head")

    return forward


def setup(folder, kind, n):
    info = settings(n, 2)
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads((Path(folder) / "bc.json").read_text())
    pilot = min(meta["pilot"], key=lambda x: abs(x["wins"] - 0.84))
    scale = pilot["scale"]
    net = load(Path(folder), kind, scale)
    assert weights(net) == pilot["initial"]
    info.update(kind=kind, scale=scale, initial=weights(net), params=meta["params"])
    return info, net, parameters(net), implementation(kind)


class Captured:
    """Capture a policy call on static input. Copy the result for independent outputs."""

    @torch.no_grad()
    def __init__(self, net, n):
        self.net = net
        self.x = torch.zeros((n, 124), device="cuda")
        self.graph = torch.cuda.CUDAGraph()
        parent = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(parent)
        with torch.cuda.stream(side):
            for _ in range(3):
                net(self.x)
            with torch.cuda.graph(self.graph, stream=side):
                self.y = net(self.x)
        parent.wait_stream(side)

    @torch.no_grad()
    def __call__(self, h):
        self.x.copy_(h)
        self.graph.replay()
        return self.y.clone()
