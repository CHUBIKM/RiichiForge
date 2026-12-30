"""CUDA Graph PPO for the 124 -> 256 -> 256 -> 88 red_4p policy."""

from copy import deepcopy
import math
from types import SimpleNamespace

import torch
from .cuda_discard import CudaDiscard
from .device_ppo import seat_targets
from .models.paired import TilePolicy

MB = 8192


def _require_fp32():
    # NVRTC kernels dereference FP32 buffers. Autocast could otherwise change
    # the output of addmm to a 16-bit tensor without changing parameter types.
    if (
        torch.is_autocast_enabled()
        or torch.get_default_dtype() != torch.float32
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("use FP32 without autocast or TF32")


def predict(net, x):
    y = net(x)
    return y[:, :87].masked_fill(x[:, 37:124] == 0, -torch.inf).log_softmax(1), y[:, 87]


def minibatch(net, m, adv, target):
    lp, v = predict(net, m[:, :124])
    ratio = (lp.gather(1, m[:, 125:126].long()).flatten() - m[:, 126]).exp()
    gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    ent = -(lp.exp() * lp.masked_fill(m[:, 37:124] == 0, 0)).sum(1)
    clip = m[:, 127] + (v - m[:, 127]).clamp(-0.2, 0.2)
    return (
        -gain
        + 0.25 * torch.maximum((v - target).square(), (clip - target).square())
        - 0.01 * ent
    ).mean()


def prepare(arena, b, lanes, pay, dealer):
    seat = (torch.arange(4, device=pay.device) - dealer[:, None]) % 4
    ranks = (-(pay * 4 - seat)).argsort(1).argsort(1)
    stats = torch.zeros((arena.n, 14), dtype=torch.int32, device=pay.device)
    stats[:, 10:14] = ranks
    frames = torch.empty((len(b), 90), dtype=torch.int32, device=pay.device)
    frames[:, 88] = lanes
    frames[:, 89] = b[:, 124]
    adv, target, _, _ = seat_targets(
        arena, frames, b[:, 127].contiguous(), stats, 0, 1.0, 0.95
    )
    return (adv - adv.mean()) / adv.std(correction=0).clamp_min(1.0e-8), target


class GraphPPO:
    """Own a supported actor-critic and its Adam state. Keep the CUDA stream fixed.

    The rollout format matches bench/rules/online.py. Two optimization epochs
    use independent permutations over non-padding rows. Each 8192-row block
    replays a captured update. The actual short tail uses its own denominator.
    """

    def __init__(
        self,
        model,
        capacity,
        mode="fused",
        *,
        streaming=False,
        lr=3e-4,
        anchor_coef=0.0,
    ):
        _require_fp32()
        if mode not in ("graph", "fused") or not 0 < capacity < 2**30:
            raise ValueError("invalid learner configuration")
        shapes = [(256, 124), (256,), (256, 256), (256,), (88, 256), (88,)]
        deep = type(model) is TilePolicy
        if not deep and (
            type(model) is not torch.nn.Sequential
            or list(map(type, model))
            != [torch.nn.Linear, torch.nn.ReLU] * 2 + [torch.nn.Linear]
            or [tuple(p.shape) for p in model.parameters()] != shapes
        ):
            raise ValueError(
                "requires TilePolicy or a 124-256-256-88 ReLU actor-critic"
            )
        if deep and torch.backends.cudnn.allow_tf32:
            raise ValueError("disable cuDNN TF32 for the paired FP32 policies")
        if any(
            not p.is_cuda
            or p.dtype != torch.float32
            or p.device.index != torch.cuda.current_device()
            for p in model.parameters()
        ):
            raise ValueError(
                "requires FP32 parameters on the current CUDA device, TF32 disabled"
            )
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("expected a positive finite learning rate")
        if streaming and (not deep or mode != "fused"):
            raise ValueError("streaming requires a fused TilePolicy learner")
        if (
            not math.isfinite(anchor_coef)
            or anchor_coef < 0
            or (anchor_coef and (not deep or mode != "fused"))
        ):
            raise ValueError(
                "KL anchoring requires a fused TilePolicy and a nonnegative coefficient"
            )
        self.streaming = streaming
        self.mode = mode
        self.model = model
        self.device = next(model.parameters()).device
        self.stream = torch.cuda.current_stream(self.device)
        self.arena = SimpleNamespace(
            stream=self.stream, encoder=CudaDiscard(device=self.device)
        )
        self.fast = None
        if mode == "fused":
            from .mlp_kernels import DenseStep, EncoderStep

            self.fast = (EncoderStep if deep else DenseStep)(model, MB)
            self.fast.lr = float(lr)
            if anchor_coef:
                self.fast.anchor = deepcopy(model).eval().requires_grad_(False)
                self.fast.anchor_coef = float(anchor_coef)
        else:
            self.opt = torch.optim.Adam(
                model.parameters(), lr=lr, fused=True, capturable=True
            )
        self.capacity = max(capacity, MB)
        self.b = torch.empty((self.capacity, 128), device=self.device)
        self.adv = torch.empty(self.capacity, device=self.device)
        self.target = torch.empty_like(self.adv)
        self.ids = torch.arange(MB, device=self.device)
        self._capture()
        if streaming:
            self._capture_verification()

    def _step(self, ids):
        if self.fast is not None:
            return self.fast.step(self.b, self.adv, self.target, ids)
        m = self.b.index_select(0, ids)
        loss = minibatch(self.model, m, self.adv[ids], self.target[ids])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.opt.step()
        return loss.detach()

    def _capture(self):
        # Capture on a side stream. Preserve parameter and Adam storage addresses.
        original = deepcopy(self.model)
        self.b[:MB].zero_()
        self.b[:MB, 37] = 1
        self.adv[:MB].zero_()
        self.target[:MB].zero_()
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            for _ in range(3):
                self._step(self.ids)
            with torch.cuda.graph(self.graph, stream=side):
                self.loss = self._step(self.ids)
        self.stream.wait_stream(side)
        self.reset(original)

    @torch.no_grad()
    def reset(self, source):
        self.model.load_state_dict(source.state_dict())
        if self.fast is not None:
            self.fast.reset()
            return
        for state in self.opt.state.values():
            for value in state.values():
                value.zero_()

    @torch.no_grad()
    def _capture_verification(self):
        # Use the same parameters and fixed batch as training, without Adam writes.
        self._verify_block = self.b[:MB].clone()
        self._verify_graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            self.fast.verify(self._verify_block)
            with torch.cuda.graph(self._verify_graph, stream=side):
                self._error = self.fast.verify(self._verify_block)
        self.stream.wait_stream(side)

    @torch.no_grad()
    def _verify_all(self, b):
        if len(b) < MB:
            return self.fast.verify(b)
        # Overlap only the last verification window. Optimizer tails stay exact.
        errors = []
        for start in range(0, len(b), MB):
            start = min(start, len(b) - MB)
            self._verify_block.copy_(b[start : start + MB])
            self._verify_graph.replay()
            errors.append(self._error.clone())
        return torch.stack(errors).max()

    @torch.no_grad()
    def _table_targets(self, live, pay, dealer, count):
        t, n = live.shape
        if t * n >= 2**31 or n >= 2**29:
            raise ValueError("rollout too large for 32-bit indices")
        prefix = live.flatten().cumsum(0, dtype=torch.int32)
        seat = (torch.arange(4, device=self.device) - dealer[:, None]) % 4
        rank = (seat - pay * 4).argsort(1).argsort(1)
        rewards = ((3 - 2 * rank).double() / 3).float().contiguous()
        adv = self.adv[:count]
        self.fast.kernels.call(
            "table_gae", n, prefix, self.b, rewards, adv, self.target, t, n
        )
        adv.copy_((adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8))

    def update(self, buf, pay, dealer, perms, mark=lambda: None):
        _require_fp32()
        if isinstance(self.model, TilePolicy) and torch.backends.cudnn.allow_tf32:
            raise ValueError("disable cuDNN TF32 for the paired FP32 policies")
        if (
            buf.ndim != 3
            or buf.dtype != torch.float32
            or not buf.is_contiguous()
            or perms.ndim != 2
            or perms.dtype != torch.long
            or not perms.is_contiguous()
            or any(x.device != self.device for x in (buf, pay, dealer, perms))
        ):
            raise ValueError("invalid rollout or permutation buffer")
        t, n, d = buf.shape
        count = perms.shape[1]
        if (
            d != 128
            or not 0 < count <= self.capacity
            or pay.shape != (n, 4)
            or dealer.shape != (n,)
            or torch.cuda.current_device() != self.device.index
            or perms.shape[0] != 2
            or torch.cuda.current_stream(self.device) != self.stream
        ):
            raise ValueError("bad input shape or stream")
        self.arena.n = n
        live = buf[:, :, 37:124].sum(2) > 0
        ts, lanes = torch.where(live)
        if len(ts) != count:
            raise ValueError("permutation length does not match rollout")
        b = self.b[:count]
        torch.index_select(buf.view(-1, 128), 0, ts * n + lanes, out=b)
        # Check indices before they can reach a raw device pointer. Computing
        # random permutations is outside this method, as in the JAX learner.
        ok = (
            (perms.amin() >= 0)
            & (perms.amax() < count)
            & (b[:, 124].amin() >= 0)
            & (b[:, 124].amax() < 4)
            & (b[:, 125].amin() >= 0)
            & (b[:, 125].amax() < 87)
        )
        if not bool(ok):
            raise ValueError("invalid seat, action or permutation index")
        mark()
        if self.streaming:
            self._table_targets(live, pay, dealer, count)
        else:
            adv, target = prepare(self.arena, b, lanes, pay, dealer)
            self.adv[:count].copy_(adv)
            self.target[:count].copy_(target)
        mark()
        if self.streaming:
            drift = self._verify_all(b)
        elif self.fast is not None:
            drift = self.fast.verify(b)
        else:
            with torch.no_grad():
                errors = []
                for m in b.split(MB if isinstance(self.model, TilePolicy) else count):
                    lp, _ = predict(self.model, m[:, :124])
                    errors.append(
                        (lp.gather(1, m[:, 125:126].long()).flatten() - m[:, 126])
                        .abs()
                        .max()
                    )
                    del lp
                drift = torch.stack(errors).max()
        if not bool(drift < 1e-4):
            raise ValueError("invalid or stale behavior log-probability")
        mark()
        losses = self._optimize(perms)
        if self.fast is not None and bool(self.fast.coeff[4]):
            raise FloatingPointError(
                "non-finite minibatch: optimizer stopped, reset required"
            )
        return losses, drift, count

    def _optimize(self, perms):
        """Run two epochs after local trajectory checks and advantage estimation."""
        losses = []
        for order in perms:
            for ids in order.split(MB):
                if len(ids) == MB:
                    self.ids.copy_(ids)
                    self.graph.replay()
                    losses.append(self.loss.clone())
                else:
                    losses.append(self._step(ids))
        return torch.stack(losses)
