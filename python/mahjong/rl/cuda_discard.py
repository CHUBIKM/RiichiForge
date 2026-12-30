"""JIT compile the four-player lookahead kernel for the allocated GPU.

No compile, context creation, driver calls or hardware dependency on import.
Only public hand and visible counts are encoded in the two temporary channels.
"""

from functools import lru_cache
import ctypes as ct
import os
from pathlib import Path
import weakref

import numpy as np
import torch
import mahjong_core as core

PTR = ct.c_void_p


def _checked(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f"{fn.__name__} returned error {code}")


@lru_cache(maxsize=8)
def _compile(arch, path=None):
    runtime = ct.CDLL(os.environ.get("RIICHI_NVRTC", "libnvrtc.so.12"))
    prog = PTR()
    source = (path or Path(__file__).with_name("discard.cu")).read_bytes()
    _checked(runtime.nvrtcCreateProgram, ct.byref(prog), source, b"discard.cu", 0, None, None)
    try:
        options = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17")
        error = runtime.nvrtcCompileProgram(prog, len(options), options)
        size = ct.c_size_t()
        if error:
            _checked(runtime.nvrtcGetProgramLogSize, prog, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            _checked(runtime.nvrtcGetProgramLog, prog, log)
            raise RuntimeError(f"NVRTC {error}: {log.value.decode()}")
        _checked(runtime.nvrtcGetCUBINSize, prog, ct.byref(size))
        image = ct.create_string_buffer(size.value)
        _checked(runtime.nvrtcGetCUBIN, prog, image)
        return image
    finally:
        runtime.nvrtcDestroyProgram(ct.byref(prog))


class CudaDiscard:
    def __init__(self, device="cuda", threads=256):
        if threads not in (64, 128, 256, 448, 512):
            raise ValueError("invalid CUDA block size")
        self.threads = threads
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            major, minor = torch.cuda.get_device_capability(self.device)
            if major < 8:
                raise RuntimeError("warp reductions require compute capability >= 8.0")
            self.table = torch.as_tensor(core.discard_tables().view("int64"), device=self.device)
            if self.table.numel() != 1953125 + 78125 + 59:
                raise RuntimeError("discard lookup table version mismatch")
            self.driver = ct.CDLL("libcuda.so.1")
            self.module, self.kernel, self.opponent = PTR(), PTR(), PTR()
            _checked(
                self.driver.cuModuleLoadData,
                ct.byref(self.module),
                _compile(major * 10 + minor),
            )
            self._release = weakref.finalize(self, self.driver.cuModuleUnload, self.module)
            self.features, self.gae, self.unpack, self.cache = (
                PTR(),
                PTR(),
                PTR(),
                PTR(),
            )
            try:
                for handle, name in (
                    (self.kernel, b"discard"),
                    (self.opponent, b"fixed_opponent"),
                    (self.features, b"tile_features"),
                    (self.gae, b"seat_gae"),
                    (self.unpack, b"unpack_frames"),
                    (self.cache, b"cache_lookahead"),
                ):
                    _checked(
                        self.driver.cuModuleGetFunction,
                        ct.byref(handle),
                        self.module,
                        name,
                    )
            except Exception:
                self.close()
                raise

    def _launch(self, fn, blocks, threads, stream, values):
        # Keep both the values and their pointer array alive for cuLaunchKernel.
        args = (PTR * len(values))(*(ct.addressof(x) for x in values))
        _checked(
            self.driver.cuLaunchKernel,
            fn,
            blocks,
            1,
            1,
            threads,
            1,
            1,
            0,
            PTR(stream.cuda_stream),
            args,
            None,
        )

    def cache_lookahead(self, frames):
        """One byte per tile, independent of minibatch size and legal width."""
        n = len(frames)
        if (
            frames.shape != (n, 96)
            or not 0 < n < 2**31
            or frames.dtype != torch.int32
            or frames.device != self.device
            or not self.module.value
            or not frames.is_contiguous()
        ):
            raise ValueError("invalid compact CUDA rollout")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            cache = torch.empty((n, 34), dtype=torch.uint8, device=self.device)
            values = [PTR(x.data_ptr()) for x in (frames, self.table, cache)]
            self._launch(self.cache, n, self.threads, stream, values)
            frames.record_stream(stream)
            self.table.record_stream(stream)
            return cache

    def expand(self, frames, width, cache=None):
        """Decode internal 384-byte records into the standard dense public tensors."""
        n = len(frames)
        if (
            frames.shape != (n, 96)
            or not 0 < n < 2**19
            or not 0 < width <= 48
            or frames.dtype != torch.int32
            or frames.device != self.device
            or not self.module.value
            or not frames.is_contiguous()
            or (
                cache is not None
                and (
                    cache.shape != (n, 34)
                    or cache.dtype != torch.uint8
                    or cache.device != self.device
                    or not cache.is_contiguous()
                )
            )
        ):
            raise ValueError("invalid compact CUDA batch")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)

            def new(*dims, dtype=torch.float32):
                return torch.empty((n, *dims), device=self.device, dtype=dtype)

            tensors = (
                new(64, 34),
                new(width, 47),
                new(16),
                new(width, dtype=torch.bool),
                new(),
                new(dtype=torch.int32),
            )
            values = [PTR(x.data_ptr()) for x in (frames, *tensors)]
            values.extend([ct.c_int(width), PTR(cache.data_ptr() if cache is not None else 0)])
            self._launch(self.unpack, n, 256, stream, values)
            frames.record_stream(stream)
            if cache is None:
                self.encode_(tensors[0])
            else:
                cache.record_stream(stream)
            return tensors

    def seat_gae(self, rewards, values, order, lengths, gamma, gae_lambda):
        """Run GAE over complete nonempty seat chains, each with a single final terminal."""
        n = len(rewards)
        lengths = np.asarray(lengths, dtype=np.int64)
        if (
            not self.module.value
            or n < 1
            or n >= 2**31
            or rewards.shape != (n,)
            or values.shape != (n,)
            or order.shape != (n,)
            or order.dtype.kind not in "iu"
            or lengths.ndim != 1
            or len(lengths) == 0
            or lengths.min() < 1
            or lengths.max() > n
            or lengths.sum() != n
            or order.min() < 0
            or order.max() >= n
            or not np.bincount(order.astype(np.int64), minlength=n).all()
            or not 0 <= gamma <= 1
            or not 0 <= gae_lambda <= 1
            or not np.isfinite(rewards).all()
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid complete seat trajectories")
        offsets = np.empty(len(lengths) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            data = [
                torch.as_tensor(np.ascontiguousarray(x, dtype=dt), device=self.device)
                for x, dt in (
                    (rewards, np.float32),
                    (values, np.float32),
                    (order, np.int32),
                    (offsets, np.int32),
                )
            ]
            output = torch.empty((2, n), device=self.device, dtype=torch.float32)
            args = [PTR(x.data_ptr()) for x in (*data, output)]
            args.extend(
                (
                    ct.c_int(n),
                    ct.c_int(len(lengths)),
                    ct.c_double(gamma),
                    ct.c_double(gamma * gae_lambda),
                )
            )
            self._launch(self.gae, (len(lengths) + 31) // 32, 32, stream, args)
            return output.cpu().numpy()

    def tile_features(self, obs, candidates, counts=None, *, mask=None):
        n = len(obs)
        if (
            not self.module.value
            or obs.shape != (n, 64, 34)
            or candidates.ndim != 3
            or candidates.shape[0] != n
            or not 0 < candidates.shape[1] <= 48
            or candidates.shape[2] != 47
            or (
                mask is not None
                and (
                    mask.shape != candidates.shape[:2]
                    or mask.dtype != torch.bool
                    or mask.device != self.device
                    or not mask.is_contiguous()
                )
            )
            or (
                counts is not None
                and (
                    counts.shape != (n,)
                    or counts.device != self.device
                    or counts.dtype != torch.int32
                    or not counts.is_contiguous()
                )
            )
            or any(
                t.dtype != torch.float32 or not t.is_contiguous() or t.device != self.device
                for t in (obs, candidates)
            )
        ):
            raise ValueError("invalid public feature tensors")
        width = candidates.shape[1]
        out = torch.empty((n, width, 24), dtype=torch.float32, device=self.device)
        if n:
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                values = [
                    PTR(obs.data_ptr()),
                    PTR(candidates.data_ptr()),
                    PTR(out.data_ptr()),
                    ct.c_int(n),
                    ct.c_int(width),
                    PTR(counts.data_ptr() if counts is not None else 0),
                    PTR(mask.data_ptr() if mask is not None else 0),
                ]
                self._launch(self.features, (n + 7) // 8, 256, stream, values)
                obs.record_stream(stream)
                candidates.record_stream(stream)
                if counts is not None:
                    counts.record_stream(stream)
                if mask is not None:
                    mask.record_stream(stream)
        return out

    def fixed_actions(self, candidates, detail):
        """GPU equivalent of the frozen offensive rule for four-player evaluation."""
        n = len(candidates)
        if (
            candidates.ndim != 3
            or candidates.shape[2] != 47
            or not 0 < candidates.shape[1] <= 48
            or candidates.device != self.device
            or not candidates.is_contiguous()
            or candidates.dtype != torch.float32
            or detail.shape != (n, 34, 4)
            or detail.dtype != torch.int32
            or not detail.is_contiguous()
            or detail.device != self.device
            or not self.module.value
        ):
            raise ValueError("expected [B,A,47] actions and [B,34,4] lookahead detail")
        actions = torch.empty(n, dtype=torch.int32, device=self.device)
        if n:
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                values = [
                    PTR(candidates.data_ptr()),
                    PTR(detail.data_ptr()),
                    PTR(actions.data_ptr()),
                    ct.c_int(n),
                    ct.c_int(candidates.shape[1]),
                ]
                self._launch(self.opponent, (n + 7) // 8, 256, stream, values)
                candidates.record_stream(stream)
                detail.record_stream(stream)
        return actions

    def encode_(self, obs, *, detail=False):
        """Consume a fresh deferred [B,64,34] batch exactly once, on the current stream."""
        if (
            not self.module.value
            or obs.ndim != 3
            or obs.shape[1:] != (64, 34)
            or obs.dtype != torch.float32
            or not obs.is_contiguous()
            or obs.device != self.device
            or obs.requires_grad
        ):
            raise ValueError("expected contiguous float32 deferred observations on the selected GPU")
        n = len(obs)
        result = torch.empty((n, 34, 4), dtype=torch.int32, device=self.device) if detail else None
        if n:
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                values = [
                    PTR(obs.data_ptr()),
                    PTR(self.table.data_ptr()),
                    PTR(result.data_ptr() if detail else 0),
                ]
                self._launch(self.kernel, n, self.threads, stream, values)
                obs.record_stream(stream)
                self.table.record_stream(stream)
        return result

    def close(self):
        if self.module.value:
            with torch.cuda.device(self.device):
                status = self._release()
                self.module = PTR()
                if status:
                    raise RuntimeError(f"cuModuleUnload returned error {status}")
