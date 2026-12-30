"""Explicit FP32 training kernels used by the small red_4p actor-critic."""

import ctypes as ct
from pathlib import Path
import weakref
import torch
from .cuda_discard import _checked, _compile, CudaDiscard, PTR


class Kernels:
    def __init__(self, device):
        self.device = device
        major, minor = torch.cuda.get_device_capability(device)
        self.driver = ct.CDLL("libcuda.so.1")
        self.module = PTR()
        src = Path(__file__).with_name("mlp_ppo.cu")
        _checked(
            self.driver.cuModuleLoadData,
            ct.byref(self.module),
            _compile(major * 10 + minor, src),
        )
        self.close = weakref.finalize(self, self.driver.cuModuleUnload, self.module)
        self.handles = {}
        for name in (
            "ppo_grad",
            "ppo_grad_anchor",
            "bias88",
            "squared_norm",
            "coefficients",
            "clipped_adam",
            "table_gae",
        ):
            handle = PTR()
            _checked(
                self.driver.cuModuleGetFunction,
                ct.byref(handle),
                self.module,
                name.encode(),
            )
            self.handles[name] = handle

    def call(self, name, count, *args):
        vals = [
            ct.c_int(t)
            if isinstance(t, int)
            else ct.c_double(t)
            if isinstance(t, float)
            else PTR(t.data_ptr())
            for t in args
        ]
        threads = 32 if name == "table_gae" else (1 if count == 1 else 256)
        CudaDiscard._launch(
            self,
            self.handles[name],
            (count + threads - 1) // threads,
            threads,
            torch.cuda.current_stream(self.device),
            vals,
        )


class DenseStep:
    """Contiguous optimizer storage and explicit reverse-mode derivatives."""

    def __init__(self, model, mb):
        self.device = next(model.parameters()).device
        self.lr = 3e-4
        self.kernels = Kernels(self.device)
        # Preserve channel-last convolution layout in the contiguous optimizer
        # buffer. The gradients use identical strides, so Adam sees matching IDs.
        if any(
            not (
                p.is_contiguous()
                or (p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last))
            )
            for p in model.parameters()
        ):
            raise ValueError(
                "optimizer requires dense contiguous or channels-last parameters"
            )
        layout = [p.stride() for p in model.parameters()]
        storage = [
            p.detach().as_strided((p.numel(),), (1,)) for p in model.parameters()
        ]
        self.vec = torch.cat(storage)
        self.grad = torch.empty_like(self.vec)
        self.params = []
        self.derivs = []
        start = 0
        for p, strides in zip(model.parameters(), layout):
            stop = start + p.numel()
            w = self.vec[start:stop].as_strided(p.shape, strides)
            p.data = w
            self.params.append(w)
            self.derivs.append(self.grad[start:stop].as_strided(p.shape, strides))
            start = stop
        self.mean = torch.zeros_like(self.vec)
        self.square = torch.zeros_like(self.vec)
        self.coeff = torch.zeros(5, device=self.device)
        self.parts = torch.empty(256, device=self.device)
        self.ones = torch.ones(mb, device=self.device)

    def reset(self):
        self.mean.zero_()
        self.square.zero_()
        self.coeff.zero_()

    @torch.no_grad()
    def verify(self, b, chunk=131072):
        # Recompute every selected log-probability; bound activation memory.
        w1, b1, w2, b2, w3, b3 = self.params
        errors = []
        for m in b.split(chunk):
            h1 = torch._addmm_activation(b1, m[:, :124], w1.t())
            h2 = torch._addmm_activation(b2, h1, w2.t())
            y = torch.addmm(b3, h2, w3.t())
            lp = y[:, :87].masked_fill_(m[:, 37:124] == 0, -torch.inf).log_softmax(1)
            selected = lp.gather(1, m[:, 125:126].long()).flatten()
            errors.append((selected - m[:, 126]).abs().max())
        return torch.stack(errors).max()

    @torch.no_grad()
    def step(self, b, adv, target, ids):
        loss = self.backward(b, adv, target, ids)
        self.apply(loss)
        return loss

    @torch.no_grad()
    def backward(self, b, adv, target, ids):
        n = len(ids)
        m = b.index_select(0, ids)
        x = m[:, :124]
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = torch._addmm_activation(b1, x, w1.t())
        h2 = torch._addmm_activation(b2, h1, w2.t())
        y = torch.addmm(b3, h2, w3.t())
        rows = torch.empty(n, device=self.device)
        dy = torch.empty_like(y)
        self.kernels.call("ppo_grad", n * 32, m, y, ids, adv, target, rows, dy, n)
        dw1, db1, dw2, db2, dw3, db3 = self.derivs
        ones = self.ones[:n]
        torch.mm(dy.t(), h2, out=dw3)
        partial = torch.empty(((n + 255) // 256, 88), device=self.device)
        self.kernels.call("bias88", len(partial) * 11 * 256, dy, partial, n)
        torch.sum(partial, dim=0, out=db3)
        d2 = torch.mm(dy, w3)
        torch.ops.aten.threshold_backward.grad_input(d2, h2, 0.0, grad_input=d2)
        if n == len(self.ones):
            # Avoid a single underoccupied 256 x 256 product over the full batch.
            z = torch.bmm(d2.view(32, -1, 256).transpose(1, 2), h1.view(32, -1, 256))
            torch.sum(z, dim=0, out=dw2)
        else:
            torch.mm(d2.t(), h1, out=dw2)
        torch.mv(d2.t(), ones, out=db2)
        d1 = torch.mm(d2, w2)
        torch.ops.aten.threshold_backward.grad_input(d1, h1, 0.0, grad_input=d1)
        torch.mm(d1.t(), x, out=dw1)
        torch.mv(d1.t(), ones, out=db1)
        return rows.mean()

    def apply(self, loss):
        self.kernels.call(
            "squared_norm", 256 * 256, self.grad, self.parts, self.vec.numel()
        )
        self.kernels.call("coefficients", 256, self.parts, loss, self.coeff, self.lr)
        self.kernels.call(
            "clipped_adam",
            self.vec.numel(),
            self.vec,
            self.grad,
            self.mean,
            self.square,
            self.coeff,
            self.vec.numel(),
        )


class EncoderStep(DenseStep):
    """Fused policy/value derivative and flat Adam, with CUDA autodiff for the encoder."""

    def __init__(self, model, mb):
        super().__init__(model, mb)
        self.model = model
        self.layers = tuple(model.parameters())
        self.anchor = None

    @torch.no_grad()
    def verify(self, b, chunk=8192):
        errors = []
        for m in b.split(chunk):
            y = self.model(m[:, :124])
            lp = y[:, :87].masked_fill_(m[:, 37:124] == 0, -torch.inf).log_softmax(1)
            chosen = lp.gather(1, m[:, 125:126].long()).flatten()
            errors.append((chosen - m[:, 126]).abs().max())
        return torch.stack(errors).max()

    @torch.enable_grad()
    def backward(self, b, adv, target, ids):
        """Write the local mean gradient before global clipping or Adam."""
        n = len(ids)
        m = b.index_select(0, ids)
        y = self.model(m[:, :124]).contiguous()
        rows = torch.empty(n, device=self.device)
        dy = torch.empty_like(y)
        if self.anchor is None:
            self.kernels.call("ppo_grad", n * 32, m, y, ids, adv, target, rows, dy, n)
        else:
            with torch.no_grad():
                ref = self.anchor(m[:, :124])[:, :87]
                logq = (
                    ref.masked_fill(m[:, 37:124] == 0, -torch.inf)
                    .log_softmax(1)
                    .contiguous()
                )
            self.kernels.call(
                "ppo_grad_anchor",
                n * 32,
                m,
                y,
                ids,
                adv,
                target,
                rows,
                dy,
                n,
                logq,
                self.anchor_coef,
            )
        grads = torch.autograd.grad(y, self.layers, dy)
        torch._foreach_copy_(self.derivs, grads)
        return rows.mean()
