"""Device-resident four-player riichi. Requires the same CUDA 12.8 runtime as the fused policy."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import weakref
import os
import hashlib

import torch
from .cuda_discard import CudaDiscard, PTR, _checked

_DEVICE = Path(__file__).with_name("device")
_SOURCES = ("tile", "rules", "wall", "hand", "scoring", "game", "match", "observation")
_HEADERS = (*_SOURCES, "fixed_vector", "policy_frame", "discard_tables")


@lru_cache(maxsize=4)
def _rules_image(arch, rules="mahjong_soul", extra_source=b""):
    root = _DEVICE if (_DEVICE / "src").is_dir() else Path(__file__).resolve().parents[3]
    contents = {f"src/{s}.cpp": (root / "src" / (s + ".cpp")).read_bytes() for s in _SOURCES}
    contents.update(
        {f"riichi/{h}.hpp": (root / "include/riichi" / (h + ".hpp")).read_bytes() for h in _HEADERS}
    )
    contents.update({f"device/{p.name}": p.read_bytes() for p in _DEVICE.glob("*.cuh")})
    # No host headers in NVRTC. The shared sources resolve std:: against
    # the private fixed-storage vocabulary in device/types.cuh.
    for h in "array cstddef cstdint algorithm bit bitset limits optional span stdexcept string string_view utility".split():
        contents[h] = b""
    lib = ct.CDLL(os.environ.get("RIICHI_NVRTC", "libnvrtc.so.12"))
    program = PTR()
    args = [
        f"--gpu-architecture=sm_{arch}".encode(),
        b"--std=c++20",
        b"-default-device",
        b"--fmad=false",
        b"--split-compile=4",
    ]
    if rules == "mahjax_red_4p":
        args.append(b"-DRIICHI_MAHJAX=1")
    elif rules != "mahjong_soul":
        raise ValueError("unknown rules")
    src = (_DEVICE / "arena.cu").read_bytes() + extra_source
    cache = os.environ.get("RIICHI_CUDA_CACHE")
    if cache:
        major, minor = ct.c_int(), ct.c_int()
        _checked(lib.nvrtcVersion, ct.byref(major), ct.byref(minor))
        digest = hashlib.sha256(src)
        for arg in args:
            digest.update(arg)
        for name in sorted(contents):
            digest.update(name.encode())
            digest.update(contents[name])
        path = Path(cache) / f"{major.value}-{minor.value}-{digest.hexdigest()}.cubin"
        if path.exists():
            return ct.create_string_buffer(path.read_bytes())
    vec = ct.c_char_p * len(contents)
    _checked(
        lib.nvrtcCreateProgram,
        ct.byref(program),
        src,
        b"arena.cu",
        len(contents),
        vec(*contents.values()),
        vec(*(p.encode() for p in contents)),
    )
    try:
        rc = lib.nvrtcCompileProgram(program, len(args), (ct.c_char_p * len(args))(*args))
        n = ct.c_size_t()
        if rc:
            _checked(lib.nvrtcGetProgramLogSize, program, ct.byref(n))
            log = ct.create_string_buffer(n.value)
            _checked(lib.nvrtcGetProgramLog, program, log)
            raise RuntimeError(log.value.decode())
        _checked(lib.nvrtcGetCUBINSize, program, ct.byref(n))
        image = ct.create_string_buffer(n.value)
        _checked(lib.nvrtcGetCUBIN, program, image)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(image.raw)
            tmp.replace(path)
        return image
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


class CudaArena:
    """One stream and fixed batch. Only the public [N,96] frames feed the policy."""

    # Benchmarks can compile private diagnostics without adding kernels to production images.
    _extra_source = b""

    def __init__(self, n, device="cuda", threads=64, *, rules="mahjong_soul"):
        if rules not in ("mahjong_soul", "mahjax_red_4p"):
            raise ValueError("unknown rules")
        self.rules = rules
        if (
            type(n) is not int
            or not 1 <= n <= 65536
            or type(threads) is not int
            or threads not in (32, 64, 128)
        ):
            raise ValueError("invalid batch or block size")
        self.n, self.threads = n, threads
        self.encoder = CudaDiscard(device, threads=448)
        self.device = self.encoder.device
        with torch.cuda.device(self.device):
            self.stream = torch.cuda.current_stream()
            self.driver = self.encoder.driver
            self.module = PTR()
            self.functions = {}
            major, minor = torch.cuda.get_device_capability()
            _checked(
                self.driver.cuModuleLoadData, ct.byref(self.module),
                _rules_image(major * 10 + minor, rules, self._extra_source)
            )
            self.release = weakref.finalize(self, self.driver.cuModuleUnload, self.module)
            size = torch.zeros((), dtype=torch.int32, device=self.device)
            self._launch("setup", self.encoder.table, size, n=self.encoder.table.numel(), threads=256)
            self.bytes_per_lane = size.item()
            # A typed assignment initializes members but need not write padding.
            # The compiler can read a full word for a pair of small fields.
            self.state = torch.zeros((n, self.bytes_per_lane), dtype=torch.uint8, device=self.device)
            self.frames = torch.empty((n, 96), dtype=torch.int32, device=self.device)
            self.policy = True
            self.reset()

    def _launch(self, name, *args, n=None, threads=None):
        if not self.module.value or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("arena is closed or active stream changed")
        if name not in self.functions:
            fn = PTR()
            _checked(self.driver.cuModuleGetFunction, ct.byref(fn), self.module, name.encode())
            self.functions[name] = fn
        values = []
        for x in args:
            if isinstance(x, torch.Tensor):
                if x.device != self.device or not x.is_contiguous():
                    raise ValueError("bad CUDA tensor")
                values.append(PTR(x.data_ptr()))
            elif isinstance(x, int):
                values.append(ct.c_int(x))
            else:
                values.append(x)
        threads = threads or self.threads
        self.encoder._launch(
            self.functions[name], ((n or self.n) + threads - 1) // threads, threads, self.stream, values
        )

    def reset(self, seed=0, first=0, *, policy=True, deck=None, dealer=None):
        """Start fresh games. Optional deck uses MahJax layout with red codes 34..36."""
        if not 0 <= seed < 2**64 or not 0 <= first <= 2**31 - self.n:
            raise ValueError("seed or job ID out of range")
        if (deck is None) != (dealer is None):
            raise ValueError("need both deck and dealer")
        if deck is not None:
            if (
                deck.device != self.device
                or dealer.device != self.device
                or not (deck.is_contiguous() and dealer.is_contiguous())
                or deck.shape != (self.n, 136)
                or dealer.shape != (self.n,)
                or deck.dtype != torch.int8
                or dealer.dtype != torch.int32
            ):
                raise ValueError("invalid replay layout")
            freq = torch.zeros((self.n, 37), dtype=torch.int32, device=self.device)
            if not bool(((deck >= 0) & (deck < 37)).all() & ((dealer >= 0) & (dealer < 4)).all()):
                raise ValueError("invalid replay input")
            freq.scatter_add_(1, deck.long(), torch.ones_like(deck, dtype=torch.int32))
            target = torch.full_like(freq, 4)
            target[:, 34:] = 1
            target[:, [4, 13, 22]] = 3
            if not torch.equal(freq, target):
                raise ValueError("wrong physical deck")
        self.policy = bool(policy)
        self._launch(
            "reset",
            self.state,
            self.frames,
            self.n,
            ct.c_uint64(seed),
            ct.c_int64(first),
            int(self.policy),
            deck if deck is not None else PTR(),
            dealer if dealer is not None else PTR(),
        )
        return self.frames

    def step(self, actions):
        """Asynchronously apply a candidate index per lane. A rejected index
        sets stats[:,0] to 7 and freezes that lane until reset.
        """
        if actions.shape != (self.n,) or actions.dtype != torch.int64:
            raise ValueError("expected int64 indices")
        self._launch("step", self.state, self.frames, actions, self.n, int(self.policy))
        return self.frames

    def legal_action_mask(self):
        """MahJax IDs in ascending order correspond to the packed candidate slots."""
        if self.rules != "mahjax_red_4p":
            raise ValueError("MahJax IDs require mahjax_red_4p")
        ids = torch.arange(87, device=self.device, dtype=torch.int32)
        return ((self.frames[:, 91 + (ids >> 5)] >> (ids % 32)) & 1).bool()

    def step_ids(self, actions):
        """Apply 87-space IDs directly. Use reset(policy=False) for unfiltered prompts."""
        if self.rules != "mahjax_red_4p" or actions.shape != (self.n,) or actions.dtype != torch.int64:
            raise ValueError("expected one int64 MahJax action ID per lane")
        self._launch("step_ids", self.state, self.frames, actions, self.n, int(self.policy), PTR(), 0)
        return self.frames

    def stats(self):
        """Return a CUDA int32 matrix, one row per lane.

        Columns 0:6 are error, finished, decisions, hands, transitions and
        forced actions. 6:10 contains scores, 10:14 zero-based ranks, 14:18
        final score tenths, 18:28 end-reason counts. 28:32 contains settlement
        validity, live tiles, current player and riichi sticks.
        """
        out = torch.empty((self.n, 32), device=self.device, dtype=torch.int32)
        self._launch("summarize", self.state, out, self.n)
        return out

    def close(self):
        if self.module.value:
            self.stream.synchronize()
            self.release()
            self.module = PTR()
            self.encoder.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class CudaSelfPlay:
    """Greedy self-play for a frozen, packed CudaPolicy on a private arena.

    The live lane permutation and all choices stay on the device. Only one
    integer is polled per group of ticks. Reuse this object for multiple
    batches, closing it before either the arena or the policy.
    """

    @torch.no_grad()
    def __init__(self, arena, policy):
        from .cuda_policy import _strict_capture

        if (
            policy.closed
            or policy.rules != arena.rules
            or policy.frames is None
            or policy.width < 32
            or policy.n != arena.n
            or policy.device != arena.device
            or policy.stream != arena.stream
            or policy.recheck is not None
        ):
            raise ValueError("use a matching packed policy of width >=32 without host rechecks")
        self.arena = arena
        self.actor = policy
        self.graphs = {}
        n = arena.n
        self.ids = torch.arange(n, device=arena.device)
        self.choices = torch.zeros_like(self.ids)
        sizes = {n}
        sizes.update(1 << k for k in range(6, n.bit_length()) if 1 << k < n)
        with torch.cuda.device(arena.device), _strict_capture():
            side = torch.cuda.Stream()
            main = arena.stream
            side.wait_stream(main)
            try:
                arena.stream = side
                with torch.cuda.stream(side):
                    for size in sorted(sizes):
                        policy.device_inputs[0].copy_(arena.frames)
                        policy._forward(size)
                        side.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=side):
                            if size < n:
                                torch.index_select(
                                    arena.frames, 0, self.ids[:size], out=policy.device_inputs[0][:size]
                                )
                                action, _ = policy._forward(size)
                                self.choices.index_copy_(0, self.ids[:size], action)
                                arena.step(self.choices)
                            else:
                                policy.device_inputs[0].copy_(arena.frames)
                                action, _ = policy._forward(n)
                                arena.step(action)
                        self.graphs[size] = graph
            finally:
                arena.stream = main
                main.wait_stream(side)

    @torch.no_grad()
    def play(self, seed, first=0, limit=4096, chunk=16):
        arena = self.arena
        if self.actor.closed or not self.graphs or chunk < 1 or limit < 1:
            raise ValueError("invalid self-play session")
        arena.reset(seed, first)
        size = arena.n
        for start in range(0, limit, chunk):
            graph = self.graphs[size]
            for _ in range(min(chunk, limit - start)):
                graph.replay()
            live = arena.frames[:, 61] > 0
            count = int(live.sum())
            if count == 0:
                break
            target = min(arena.n, max(64, 1 << (count - 1).bit_length()))
            if target < size:
                self.ids.copy_(torch.argsort((~live).int(), stable=True))
                size = target
        stats = arena.stats()
        if count or not ((stats[:, 0] == 0) & (stats[:, 28] == 1)).all().item():
            raise RuntimeError("incomplete or invalid CUDA self-play")
        return stats

    def close(self):
        if self.graphs:
            self.arena.stream.synchronize()
            self.graphs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
