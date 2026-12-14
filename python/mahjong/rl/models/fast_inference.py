"""Frozen FP32 rollout policies for the 124-input paired benchmark.

Pack once per policy version, then capture the callable in a CUDA Graph if desired.
Call refresh_ after updating model weights. No gradients or optimizer state
are shared with the source. Only the model internals are optimized, never action selection.
"""

from __future__ import annotations

import torch
from torch import nn

from .paired import TilePolicy


class PackedPolicy:
    """An inference snapshot, specialized for a compact MLP or 8-token ResNet."""

    @torch.no_grad()
    def __init__(self, model):
        is_mlp = type(model) is nn.Sequential and list(map(type, model)) == [
            nn.Linear,
            nn.ReLU,
            nn.Linear,
            nn.ReLU,
            nn.Linear,
        ]
        if is_mlp:
            if [
                (layer.in_features, layer.out_features)
                for layer in (model[0], model[2], model[4])
            ] != [(124, 256), (256, 256), (256, 88)]:
                raise ValueError("expected the 124-256-256-88 policy")
        elif type(model) is not TilePolicy or model.kind != "resnet":
            raise ValueError("expected a compact MLP or TilePolicy('resnet')")
        elif (
            model.stem.weight.shape != (512, 124)
            or model.head.weight.shape != (88, 512)
            or len(model.blocks) != 4
            or any(
                layer.weight.shape != (64, 64, 1, 3)
                or layer.padding != (0, 1)
                or layer.stride != (1, 1)
                or layer.dilation != (1, 1)
                or layer.groups != 1
                or layer.padding_mode != "zeros"
                for block in model.blocks
                for layer in (block.conv1, block.conv2)
            )
        ):
            raise ValueError("expected four 8-token residual blocks with width 64")
        self.device = next(model.parameters()).device
        if self.device.type != "cuda" or any(
            p.device != self.device or p.dtype != torch.float32
            for p in model.parameters()
        ):
            raise ValueError("expected FP32 parameters on one CUDA device")
        self.kind = "mlp" if is_mlp else "resnet"

        def pack(layer, transpose_storage=True):
            if layer.bias is None:
                raise ValueError("all policy layers require a bias")
            weight = layer.weight
            if isinstance(layer, nn.Conv2d):
                weight = weight.permute(0, 2, 3, 1).reshape(64, 192)
            # Preserve the original GEMM orientation for the 88-column output.
            matrix = weight.T.contiguous() if transpose_storage else weight.T
            return layer.bias.detach().clone(), matrix.detach().clone()

        if is_mlp:
            self.hidden = [pack(model[0]), pack(model[2])]
            self.out = pack(model[4], False)
        else:
            self.hidden = [pack(model.stem, False)]
            self.blocks = [(pack(b.conv1), pack(b.conv2)) for b in model.blocks]
            self.out = pack(model.head, False)

    def _layers(self):
        yield from self.hidden
        if self.kind == "resnet":
            for first, second in self.blocks:
                yield first
                yield second
        yield self.out

    @torch.no_grad()
    def refresh_(self, model):
        """Refresh between rollouts on the replay stream, without changing graph pointers."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("refresh the policy outside capture")
        # Validate and pack every layer before modifying any live graph buffer.
        other = PackedPolicy(model)
        if other.kind != self.kind or other.device != self.device:
            raise ValueError("refresh requires the same architecture and CUDA device")
        for (bias, matrix), (b, w) in zip(self._layers(), other._layers(), strict=True):
            bias.copy_(b)
            matrix.copy_(w)
        return self

    def capture(self, n):
        """Capture once for n rows. Reuse between refreshes on the same stream."""
        if type(n) is not int or not 0 < n <= 65536:
            raise ValueError("invalid fixed batch size")
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("capture on the policy device")
        graph = PolicyGraph(self, n)

        def predict(h):
            # copy_ alone would accept broadcasting or silently convert dtypes.
            if (
                h.shape != graph.x.shape
                or h.device != self.device
                or h.dtype != torch.float32
                or not h.is_contiguous()
            ):
                raise ValueError(
                    "expected fixed-shape FP32 inputs on the policy device"
                )
            return graph(h)

        return predict

    @torch.no_grad()
    def __call__(self, h):
        if (
            h.ndim != 2
            or h.shape[1] != 124
            or not 0 < len(h) <= 65536
            or h.device != self.device
            or h.dtype != torch.float32
            or not h.is_contiguous()
        ):
            raise ValueError(
                "expected contiguous [1..65536,124] FP32 on the policy device"
            )
        if torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("disable autocast and TF32 for the paired policy")
        n = len(h)
        for b, w in self.hidden:
            h = torch._addmm_activation(b, h, w)
        if self.kind == "resnet":
            h = self._conv(h, n)
        return torch.addmm(self.out[0], h, self.out[1])

    def _conv(self, h, n):
        from .short_ops import ops

        launch = ops(h.device)
        window = h.new_empty(n * 8, 192)
        launch.call("window8", n, h, window)
        for i, ((b1, w1), (b2, w2)) in enumerate(self.blocks):
            z = torch._addmm_activation(b1, window, w1)
            launch.call("window8", n, z, window)
            r = torch.addmm(b2, window, w2)
            next_window = window if i + 1 < len(self.blocks) else None
            launch.call("residual_window8", n, h, r, next_window)
        return h


class PolicyGraph:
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
