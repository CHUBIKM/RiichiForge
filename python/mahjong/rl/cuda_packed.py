"""Pinned 384-byte observations, GPU decoding and real synchronous match collection."""

import numpy as np
import torch
import mahjong_core as core


class PackedGraph:
    @torch.no_grad()
    def __init__(self, plan, encoder, batch, width):
        self.encoder = encoder
        self.plan = plan
        self.width = width
        device = encoder.device
        with torch.cuda.device(device):
            self.raw = torch.zeros(batch, 96, device=device, dtype=torch.int32)
            self.raw[:, 61] = 1
            self.graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._forward()
                side.synchronize()
                self.graph.capture_begin()
                try:
                    self.results = self._forward()
                finally:
                    self.graph.capture_end()
            current.wait_stream(side)

    def _forward(self):
        obs, actions, ctx, mask, u, counts = self.encoder.expand(self.raw, self.width)
        out = self.plan(obs, actions, mask, ctx)
        logits = out["candidate_logits"]
        cdf = logits.softmax(-1).cumsum(-1)
        choice = (cdf < u[:, None]).sum(-1).clamp(max=counts.long() - 1)
        logs = logits.log_softmax(-1).gather(1, choice[:, None]).squeeze(1)
        return torch.stack((choice.float(), logs, out["value"]), dim=-1)

    @torch.no_grad()
    def enqueue(self, host, output, n, event):
        self.raw[:n].copy_(host, non_blocking=True)
        self.graph.replay()
        output.copy_(self.results[:n], non_blocking=True)
        event.record()


def collect(trainer, buf, jobs, workers, slots, per_job):
    cfg = trainer.config
    cap = workers * slots
    chunks = min(cfg.cuda_pipeline, cap)
    frames = torch.empty((cap, 96), pin_memory=True, dtype=torch.int32)
    staging = frames.numpy()
    outputs = torch.empty((cap, 3), pin_memory=True, dtype=torch.float32)
    returned = outputs.numpy()
    events = [torch.cuda.Event() for _ in range(chunks)]
    graphs = trainer._rollout_graphs
    group_size = (cap + chunks - 1) // chunks

    def infer(n, max_w, offset=0, part=0):
        rows = min(group_size, max(8, 1 << (n - 1).bit_length()))
        width = 16 if max_w <= 16 else 32 if max_w <= 32 else 48
        key = rows, width
        if key not in graphs:
            graphs[key] = PackedGraph(
                trainer._tensor_core, trainer._discard_encoder, rows, width
            )
        source = slice(offset, offset + n)
        event = events[part]
        graphs[key].enqueue(frames[source], outputs[source], n, event)
        start = buf.reserve(n)
        dest = slice(start, start + n)
        buf.frames[dest] = staging[source]
        trainer.graph_decisions += n

        def finish():
            event.synchronize()
            output = returned[source]
            buf.actions[dest] = output[:, 0]
            buf.old_log_prob[dest] = output[:, 1]
            buf.old_value[dest] = output[:, 2]
            return buf.actions[dest]

        return finish if chunks > 1 else finish()

    with torch.cuda.device(trainer.device):
        try:
            results = core.collect_packed_tables(
                jobs,
                workers,
                slots,
                cfg.max_hands,
                cfg.cuda_table_threads,
                cfg.seed,
                staging,
                infer,
                chunks,
            )
        except BaseException:
            # Do not release pinned staging storage during an outstanding DMA.
            torch.cuda.current_stream().synchronize()
            raise
    n = buf.size
    data = buf.frames[:n]
    buf.candidate_counts[:n] = data[:, 61]
    buf.hand_number[:n] = data[:, 90]
    buf.style[:n] = cfg.style
    buf.context[:n] = data[:, 45:61].view(np.float32)
    segments = data[:, 88] * 4 + data[:, 89]
    indices = np.argsort(segments, kind="stable")
    sizes = np.bincount(segments, minlength=4 * len(jobs))
    offset = 0
    for i, job in enumerate(jobs):
        dest = per_job[job["job_id"]]
        for s in range(4):
            end = offset + sizes[4 * i + s]
            dest[s] = indices[offset:end]
            offset = end
    return results


def compact_rollout(samples, encoder):
    """Stage a learner rollout without expanding millions of rows into planes."""
    n = samples.size
    if n == 0 or samples._order is None or len(samples) != n:
        raise ValueError("expected a complete rollout")
    counts = samples.candidate_counts[:n]
    if (
        counts.min() < 1
        or counts.max() > 48
        or not np.array_equal(counts, samples.frames[:n, 61])
    ):
        raise ValueError("invalid compact candidate counts")

    def upload(array):
        return torch.as_tensor(array[:n], device=encoder.device)

    frames = upload(samples.frames)
    return dict(
        frames=frames,
        cache=encoder.cache_lookahead(frames),
        context=upload(samples.context),
        actions=upload(samples.actions),
        old_log_prob=upload(samples.old_log_prob),
        old_value=upload(samples.old_value),
        targets=upload(samples.target),
        _order=torch.from_numpy(samples._order),
    )


def decode_device(frames, width, encoder):
    """Chunk very large arrays to keep all CUDA element offsets in signed int32 range."""
    if len(frames) < 2**19:
        return encoder.expand(torch.as_tensor(frames, device=encoder.device), width)[:4]
    n = len(frames)
    tensors = [
        torch.empty((n, *shape), dtype=dtype, device=encoder.device)
        for shape, dtype in (
            ((64, 34), torch.float32),
            ((width, 47), torch.float32),
            ((16,), torch.float32),
            ((width,), torch.bool),
        )
    ]
    for start in range(0, n, 32768):
        sl = slice(start, start + 32768)
        decoded = encoder.expand(
            torch.as_tensor(frames[sl], device=encoder.device), width
        )
        for dest, src in zip(tensors, decoded):
            dest[sl].copy_(src)
    return tensors
