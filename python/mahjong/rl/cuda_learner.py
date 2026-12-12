"""Optional CUDA natural-gradient step. Environment and trace construction stay on CPU."""

import math
import time

import numpy as np
import torch


class CudaLearner:
    """One Gram GEMM combines Fisher and policy gradient. Solve in FP64.

    A single host readback synchronizes the stream. Clocking the individual
    operations uses CUDA events, including host-to-device transfer.
    """

    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA learner requested without a visible CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        self.metrics = {}
        self.buffer = None

    @torch.inference_mode()
    def step(self, traces, decisions, damping, radius, cap):
        if (
            traces.ndim != 2
            or traces.shape[1] < 2
            or traces.shape[0] == 0
            or decisions <= 0
            or not all(math.isfinite(x) and x > 0 for x in (damping, radius, cap))
        ):
            raise ValueError("invalid CUDA natural-gradient inputs")
        start = time.perf_counter()
        n, width = traces.shape
        if self.buffer is None or self.buffer.shape[0] < n or self.buffer.shape[1] != width:
            self.buffer = torch.empty((n + n // 8, width), dtype=torch.float64, device=self.device)
        x = self.buffer[:n]
        stream = torch.cuda.current_stream(self.device)
        self.events[0].record(stream)
        x.copy_(torch.as_tensor(traces), non_blocking=True)
        self.events[1].record(stream)
        gram = (x.T @ x).div_(decisions)
        self.events[2].record(stream)
        fisher = gram[:-1, :-1]
        gradient = gram[:-1, -1:]
        matrix = fisher.clone(memory_format=torch.contiguous_format)
        matrix.diagonal().add_(damping)
        chol, status = torch.linalg.cholesky_ex(matrix, check_errors=False)
        step = torch.cholesky_solve(gradient.contiguous(), chol).flatten()
        metric = torch.dot(step, fisher @ step).clamp_min(0)
        scale = torch.maximum(metric.sqrt() / radius, step.abs().amax() / cap).clamp_min(1e-15)
        result = torch.cat((step / scale, (metric / scale.square() / 2).view(1), status.view(1).double()))
        self.events[3].record(stream)
        out = result.cpu().numpy()
        if not np.isfinite(out).all() or out[-1] != 0:
            raise ArithmeticError("invalid CUDA update or non-positive Fisher matrix")
        times = [self.events[i].elapsed_time(self.events[i + 1]) for i in range(3)]
        self.metrics = dict(
            device=torch.cuda.get_device_name(self.device),
            dtype="float64",
            h2d_ms=times[0],
            gram_ms=times[1],
            solve_ms=times[2],
            step_wall_ms=(time.perf_counter() - start) * 1000,
            bytes=x.numel() * 8,
        )
        return out[:-2].copy(), float(out[-2])
