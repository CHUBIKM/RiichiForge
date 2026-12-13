"""Fixed-shape, fixed-style deployment of a frozen public CUDA policy."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .public_policy import load_public_policy


@contextmanager
def _strict_capture():
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with (
            torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=True, allow_tf32=False
            ),
            torch.autocast("cuda", enabled=False),
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


class CudaPolicy:
    """One client per stream. Inputs use the public encoded [B,64,34] layout.

    predict() includes host staging and returning a copy of the CPU decisions.
    For device-only clients fill the four device_inputs views and call replay().
    Device-only outputs are views valid until the next replay. Counts must be in
    [1,width]; padded candidates after each count are never considered.
    For host predictions recheck_margin routes near-ties to an unmodified
    FP32 graph of size 64. refine_margin inserts a folded IEEE FP32 pass
    before that final graph. Both margins refer to absolute logit gaps.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(
        self,
        path,
        batch_size=1,
        width=32,
        *,
        device="cuda",
        fused=True,
        fast_head=True,
        packed=False,
        recheck_margin=None,
        refine_margin=None,
        fused_dtype=torch.float16,
    ):
        if batch_size < 1 or not 1 <= width <= 48:
            raise ValueError("invalid batch shape")
        if fused_dtype not in (torch.float16, torch.float32):
            raise ValueError("expected FP16 or FP32 for the fused backbone")
        if refine_margin is not None and (
            recheck_margin is None
            or not 0 <= refine_margin < recheck_margin
            or fused_dtype != torch.float16
        ):
            raise ValueError("expected FP16 and 0 <= refine_margin < recheck_margin")
        if recheck_margin is not None and (
            not fused or width < 2 or not np.isfinite(recheck_margin) or recheck_margin < 0
        ):
            raise ValueError(
                "margin recheck needs fused=True, width>=2 and a finite nonnegative threshold"
            )
        self.rechecks = 0
        self.recheck = None
        self._play_shapes = None
        self._play_graphs = {}
        self.play_decisions = self.play_batches = self.play_rows = 0
        self.n, self.width = batch_size, width
        actor, data = load_public_policy(path)
        self.rules = data["environment"]["rules"]
        self.config = data["config"]
        self.encoder = None
        self.frames = None
        if packed:
            from .cuda_discard import CudaDiscard

            if self.config["three_player"] or not self.config["lookahead"]:
                raise ValueError("packed inference requires four-player lookahead")
            self.encoder = CudaDiscard(device, threads=256)
        if recheck_margin is not None:
            # Keep the final reference shape fixed even for a single row.
            # cuDNN algorithms may otherwise change the order of FP32 sums.
            # A tail recheck must not wait behind another group's full batch.
            # The two graphs exchange host data only after its event completes.
            with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
                self.recheck = CudaPolicy(
                    path,
                    32 if refine_margin is not None else 64,
                    self.width,
                    device=device,
                    packed=packed,
                    fused=refine_margin is not None,
                    fused_dtype=torch.float32,
                    recheck_margin=refine_margin,
                )
        with torch.cuda.device(device), _strict_capture():
            self.device = torch.device("cuda", torch.cuda.current_device())
            self.actor = actor.eval().requires_grad_(False).to(self.device)
            self.style = (
                torch.tensor(self.config["style"], dtype=torch.float32, device=self.device)
                .expand(self.n, 3)
                .contiguous()
            )
            self.plan = None
            self.fast_head = None
            if fused:
                from .models.fast_conv import FixedStylePolicy

                self.plan = FixedStylePolicy(self.actor, self.config["style"], fused_dtype)
                if fast_head:
                    from .models.fast_head import FrozenHead

                    self.fast_head = FrozenHead(self.plan)
            shapes = [(self.n, 64, 34), (self.n, width, 47), (self.n, 16), (self.n,)]
            if packed:
                shapes = [(self.n, 96)]
            sizes = list(map(int, map(np.prod, shapes)))
            self.host = torch.zeros(
                sum(sizes),
                dtype=torch.int32 if packed else torch.float32,
                pin_memory=True,
            )
            self.input = torch.empty_like(self.host, device=self.device)
            self._staging = [x.view(s).numpy() for x, s in zip(self.host.split(sizes), shapes)]
            self.device_inputs = tuple(x.view(s) for x, s in zip(self.input.split(sizes), shapes))
            if packed:
                self.frames = self._staging[0]
                self.frames[:, 61] = 1
            else:
                # Share a single pinned transfer with the three FP32 inputs.
                self._staging[-1] = self._staging[-1].view(np.int32)
                self.device_inputs = (*self.device_inputs[:-1], self.device_inputs[-1].view(torch.int32))
                self._staging[-1].fill(1)
            self._return = torch.empty(self.n, dtype=torch.int64, pin_memory=True)
            self.stream = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(self.stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                self.input.copy_(self.host)
                for _ in range(3):
                    self._forward()
                side.synchronize()
                with torch.cuda.graph(self.graph, stream=side):
                    self.actions, self.logits = self._forward()
                self.host_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.host_graph, stream=side):
                    self.input.copy_(self.host, non_blocking=True)
                    self.host_actions, self.host_logits = self._forward()
                    returned = self.host_actions
                    self.recheck_margin = recheck_margin
                    returned = self._flag_ambiguous(returned, self.host_logits)
                    self._return.copy_(returned, non_blocking=True)
            self.stream.wait_stream(side)
            self._return_view = self._return.numpy()
            self.closed = False

    def _flag_ambiguous(self, actions, scores):
        if self.recheck is None:
            return actions
        top = scores.topk(2, dim=1).values
        return actions.masked_fill(top[:, 0] - top[:, 1] <= self.recheck_margin, -1)

    def _forward(self, rows=None):
        if self.encoder is not None:
            obs, actions, ctx, mask, _, counts = self.encoder.expand(
                self.device_inputs[0][:rows], self.width
            )
        else:
            obs, actions, ctx, counts = self.device_inputs
            if self.fast_head is None:
                mask = torch.arange(self.width, device=self.device)[None, :] < counts[:, None]
        if self.fast_head is not None:
            scores = self.fast_head(obs, actions, ctx, counts)
            return scores.argmax(1), scores
        if self.plan:
            out = self.plan(obs, actions, mask, ctx, compute_value=False)
        else:
            out = self.actor(
                obs,
                self.style[: len(obs)],
                actions,
                mask,
                ctx,
                compute_value=False,
                compute_aux=False,
            )
        scores = out["candidate_logits"]
        return scores.argmax(1), scores

    def replay(self):
        if self.recheck is not None:
            raise ValueError("margin recheck requires host prediction")
        if self.closed or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("replay from a different CUDA stream")
        self.graph.replay()
        return self.actions

    def predict(self, obs, candidates, context, counts):
        """Return greedy indices for a batch of owned or borrowed NumPy rows."""
        if self.frames is not None:
            raise ValueError("use predict_packed for compact input")
        n = len(obs)
        if (
            not 0 < n <= self.n
            or obs.shape != (n, 64, 34)
            or candidates.ndim != 3
            or candidates.shape[0] != n
            or candidates.shape[2] != 47
            or candidates.shape[1] > self.width
            or context.shape != (n, 16)
            or counts.shape != (n,)
            or counts.dtype.kind not in "iu"
            or counts.min() < 1
            or counts.max() > candidates.shape[1]
        ):
            raise ValueError("invalid public observations or legal candidate counts")
        x, a, c, lens = self._staging
        x[:n] = obs
        a[:n, : candidates.shape[1]] = candidates
        c[:n] = context
        lens[:n] = counts
        return self._host_run(n)

    def predict_packed(self, frames):
        """Use public records from collect_packed_tables, including GPU lookahead."""
        n = len(frames)
        if (
            self.frames is None
            or frames.dtype != np.int32
            or frames.shape != (n, 96)
            or not 0 < n <= self.n
            or frames[:, 61].min() < 1
            or frames[:, 61].max() > self.width
        ):
            raise ValueError("invalid compact inputs")
        self.frames[:n] = frames
        return self._host_run(n)

    def predict_packed_many(self, frames, *, pipeline=None):
        """Predict an arbitrary number of public rows using bounded pinned buffers.

        The configured capacity is divided among the in-flight groups. For two
        groups of 8192 rows create the policy with batch_size=16384. Only a
        partial final group is padded. Results stay in the input order.
        """
        if self.frames is None or frames.ndim != 2 or frames.shape[1] != 96 or frames.dtype != np.int32:
            raise ValueError("expected packed int32 inputs of shape [N,96]")
        if pipeline is None:
            pipeline = min(2, self.n)
        self.prepare_play(pipeline)
        if np.may_share_memory(frames, self.frames):
            frames = frames.copy()
        result = np.empty(len(frames), dtype=np.int64)
        pending = [None] * pipeline

        def consume(part):
            if pending[part] is not None:
                start, offset, count = pending[part]
                self._events[part].synchronize()
                result[start : start + count] = self._choices(count, offset)

        start = part = 0
        try:
            while start < len(frames):
                consume(part)
                offset = self.n * part // pipeline
                capacity = self.n * (part + 1) // pipeline - offset
                count = min(capacity, len(frames) - start)
                dst = self.frames[offset : offset + count]
                dst[:] = frames[start : start + count]
                if dst[:, 61].min() < 1 or dst[:, 61].max() > self.width:
                    raise ValueError("invalid legal count")
                graph = self.host_graph if pipeline == 1 else self._play_graphs[part, capacity]
                graph.replay()
                self._events[part].record(self.stream)
                pending[part] = start, offset, count
                start += count
                part = (part + 1) % pipeline
            for part in range(pipeline):
                consume(part)
        finally:
            self.stream.synchronize()
        return result

    @torch.no_grad()
    def prepare_play(self, pipeline=1, buckets=False):
        """Optionally capture disjoint host ranges and smaller tail batches."""
        if self.closed or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("prepare_play from a different CUDA stream")
        if self.frames is None:
            raise ValueError("play requires packed=True")
        if type(pipeline) is not int or not 1 <= pipeline <= min(16, self.n):
            raise ValueError("pipeline must fit within the batch and be between 1 and 16")
        if self._play_shapes == (pipeline, buckets):
            return
        self.stream.synchronize()
        self._play_shapes = None
        self._play_graphs.clear()
        self._events = [torch.cuda.Event() for _ in range(pipeline)]
        if pipeline > 1 or buckets:
            with torch.cuda.device(self.device), _strict_capture():
                side = torch.cuda.Stream()
                side.wait_stream(self.stream)
                with torch.cuda.stream(side):
                    for part in range(pipeline):
                        offset = self.n * part // pipeline
                        limit = self.n * (part + 1) // pipeline - offset
                        sizes = {limit}
                        if buckets:
                            sizes.update(1 << k for k in range(6, limit.bit_length()) if 1 << k < limit)
                        for size in sorted(sizes):
                            graph = torch.cuda.CUDAGraph()
                            source = self.host.view(-1, 96)[offset : offset + size]
                            self.device_inputs[0][:size].copy_(source)
                            self._forward(size)
                            side.synchronize()
                            with torch.cuda.graph(graph, stream=side):
                                self.device_inputs[0][:size].copy_(source, non_blocking=True)
                                actions, scores = self._forward(size)
                                picked = self._flag_ambiguous(actions, scores)
                                self._return[offset : offset + size].copy_(picked, non_blocking=True)
                            self._play_graphs[part, size] = graph
                self.stream.wait_stream(side)
        self._play_shapes = (pipeline, buckets)

    def play(self, jobs, threads=1, max_hands=256, *, pipeline=1, buckets=False):
        """Run complete matches. Overlap GPU work with independent groups of CPU tables."""
        import mahjong_core as core

        if self.rules != "mahjong_soul":
            raise ValueError("CPU table collection requires mahjong_soul rules")
        self.prepare_play(pipeline, buckets)
        self.play_decisions = self.play_batches = self.play_rows = 0

        def infer(n, width, offset=0, part=0):
            if width > self.width:
                raise ValueError("legal set exceeds captured candidate width")
            limit = self.n * (part + 1) // pipeline - offset
            size = min(limit, max(64, 1 << (n - 1).bit_length())) if buckets else limit
            self.play_decisions += n
            self.play_rows += size
            self.play_batches += 1
            if pipeline == 1 and not buckets:
                return self._host_run(n)
            self._play_graphs[part, size].replay()
            self._events[part].record(self.stream)

            def finish():
                self._events[part].synchronize()
                return self._choices(n, offset)

            return finish if pipeline > 1 else finish()

        try:
            return core.collect_packed_tables(
                jobs, 1, self.n, max_hands, threads, 0, self.frames, infer, pipeline
            )
        finally:
            # A native exception can leave a previous group's DMA in flight.
            self.stream.synchronize()

    def _host_run(self, n):
        if self.closed or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("predict from a different CUDA stream")
        self.host_graph.replay()
        self.stream.synchronize()
        return self._choices(n, 0)

    def _choices(self, n, offset):
        choices = self._return_view[offset : offset + n].copy()
        if self.recheck is not None:
            rare = np.flatnonzero(choices < 0)
            self.rechecks += len(rare)
            # Copy only the ambiguous rows. Raw host_logits are the original
            # fast logits; the rechecked decisions are returned separately.
            for lo in range(0, len(rare), self.recheck.n):
                idx = rare[lo : lo + self.recheck.n]
                for src, dst in zip(self._staging, self.recheck._staging):
                    dst[: len(idx)] = src[idx + offset]
                with torch.cuda.stream(self.recheck.stream):
                    choices[idx] = self.recheck._host_run(len(idx))
        return choices

    def close(self):
        if not self.closed:
            self.stream.synchronize()
            self._play_graphs.clear()
            self.host_graph.reset()
            self.graph.reset()
            if self.plan is not None:
                self.plan.close()
            if self.encoder is not None:
                self.encoder.close()
            if self.recheck is not None:
                self.recheck.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
