"""Synchronous timing for the host OpenMP loop and NVRTC device loop."""

import ctypes as ct
import os
from pathlib import Path
from time import perf_counter

import numpy as np


def native_backend(decks, actions, args, capacity=16384):
    if args.backend == "cpu":
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        run = ct.CDLL(str(Path("xgpu/speed.so").resolve())).timed_tenhou
        run.restype = None
        run.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 4

        def measure(ix):
            out = np.empty((len(ix), 7), np.int32)
            inputs = (
                workers,
                len(ix),
                ix.ctypes.data,
                decks.ctypes.data,
                actions.ctypes.data,
                out.ctypes.data,
            )
            start = perf_counter()
            run(*inputs)
            elapsed = perf_counter() - start
            return elapsed, out

        return measure, {"workers": workers}

    import torch
    from mahjong.rl.cuda_arena import CudaArena

    class TimedArena(CudaArena):
        _extra_source = b"\n" + Path(__file__).with_name("speed.cuh").read_bytes()

    arena = TimedArena(capacity, rules="mahjax_red_4p", threads=args.threads)
    walls, moves = (torch.from_numpy(x).to(arena.device) for x in (decks, actions))

    def measure(ix, threads=None):
        n = len(ix)
        assert 0 < n <= arena.n
        assert threads in (None, 32, 64, 128)
        inputs = torch.from_numpy(ix).to(arena.device)
        out = torch.empty((n, 7), device=arena.device, dtype=torch.int32)
        arena.stream.synchronize()
        start = perf_counter()
        arena._launch(
            "timed_tenhou",
            arena.state,
            n,
            inputs,
            walls,
            moves,
            out,
            n=n,
            threads=threads,
        )
        arena.stream.synchronize()
        elapsed = perf_counter() - start
        return elapsed, out.cpu().numpy()

    return measure, dict(
        threads=args.threads,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        bytes_per_lane=arena.bytes_per_lane,
    )
