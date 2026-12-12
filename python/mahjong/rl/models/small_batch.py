"""Warp-fragment layout for low-latency frozen inference on SM80+."""

import ctypes as ct
import weakref
from pathlib import Path
import torch
from ..cuda_discard import _compile, _checked, PTR


class Persistent:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, plan):
        self.device = plan.device
        self.layers = len(plan.params)
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.driver = ct.CDLL("libcuda.so.1")
        self.module = PTR()
        self.kernels = [PTR() for _ in range(3)]
        major, minor = torch.cuda.get_device_capability(self.device)
        cubin = _compile(major * 10 + minor, Path(__file__).with_name("persistent.cu"))
        _checked(self.driver.cuModuleLoadData, ct.byref(self.module), cubin)
        self._release = weakref.finalize(self, self.driver.cuModuleUnload, self.module)
        for number, fn in enumerate(self.kernels, 1):
            _checked(
                self.driver.cuModuleGetFunction,
                ct.byref(fn),
                self.module,
                f"persistent{number}".encode(),
            )
        self.weight = torch.empty(
            (self.layers, 3, 4, 64, 4, 2, 2), device=self.device, dtype=torch.float16
        )
        self.bias = torch.empty((self.layers, 64), device=self.device, dtype=torch.float32)
        self.refresh(plan)

    @torch.no_grad()
    def refresh(self, plan):
        """Refresh the same two device allocations referenced by rollout graphs."""
        # [layer, kernel tap, input group, output channel, lane, pair, half].
        weights = []
        for w, _ in plan.params:
            if w.dtype != torch.float16:
                raise ValueError("persistent convolution requires FP16")
            if w.size(1) == 1:
                w = torch.nn.functional.pad(w, (0, 0, 1, 1))
            weights.append(w.view(64, 3, 4, 2, 4, 2).permute(1, 2, 0, 4, 3, 5))
        torch.stack(weights, out=self.weight)
        torch.stack([p[1] for p in plan.params], out=self.bias)

    def __call__(self, x):
        n = len(x)
        if (
            not self.module.value
            or x.shape != (n, 64, 34)
            or n == 0
            or x.dtype != torch.float32
            or not x.is_contiguous()
            or x.device != self.device
        ):
            raise ValueError("expected contiguous [B,64,34] CUDA inputs")
        # Stay in one wave where possible and reuse the weight registers.
        hands = min(3, (n + self.sms - 1) // self.sms)
        out = x.new_empty(n, 34, 64)
        stream = torch.cuda.current_stream(self.device)
        values = [PTR(z.data_ptr()) for z in (x, self.weight, self.bias, out)] + [
            ct.c_int(self.layers),
            ct.c_int(n),
        ]
        args = (PTR * len(values))(*(ct.addressof(v) for v in values))
        _checked(
            self.driver.cuLaunchKernel,
            self.kernels[hands - 1],
            (n + hands - 1) // hands,
            1,
            1,
            256,
            1,
            1,
            0,
            PTR(stream.cuda_stream),
            args,
            None,
        )
        for t in (x, self.weight, self.bias):
            t.record_stream(stream)
        return out

    def close(self):
        if self.module.value:
            with torch.cuda.device(self.device):
                self._release()
                self.module = PTR()
