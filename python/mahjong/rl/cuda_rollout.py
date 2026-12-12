"""Exact-shape graph replay for the steady-state public PPO collection path."""

import numpy as np
import torch


class RolloutGraph:
    """One H2D upload, one graph replay, one synchronous result transfer.

    The frozen model parameters retain their addresses across in-place Adam
    updates. Cache entries are private to one trainer; no weights are copied.
    Repeated tail shapes can be cached separately. No padding changes the
    GEMM dimensions, masking or random samples for the short tail.
    """

    @torch.no_grad()
    def __init__(self, actor, encoder, n, width, dtype, device, plan=None):
        self.plan = plan
        self.n = n
        self.width = width
        self.encoder = encoder
        self.actor = actor
        self.dtype = dtype
        shapes = [(n, 64, 34), (n, width, 47), (n, 16), (n, 3), (n,), (n,)]
        sizes = [int(np.prod(shape)) for shape in shapes]
        with torch.cuda.device(device):
            self.host = torch.zeros(sum(sizes), dtype=torch.float32, pin_memory=True)
            self.input = torch.empty_like(self.host, device=device)
            self.cpu = [a.view(s).numpy() for a, s in zip(self.host.split(sizes), shapes)]
            self.gpu = [a.view(s) for a, s in zip(self.input.split(sizes), shapes)]
            self.cpu[-1].fill(1)
            self.graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.input.copy_(self.host)
                for _ in range(3):
                    self._forward()
                stream.synchronize()
                self.graph.capture_begin()
                try:
                    self.result = self._forward()
                finally:
                    self.graph.capture_end()
            current.wait_stream(stream)

    def _forward(self):
        obs, candidates, context, style, u, counts = self.gpu
        if self.encoder is not None:
            self.encoder.encode_(obs)
        mask = torch.arange(self.width, device=obs.device)[None, :] < counts[:, None]
        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None):
            if self.plan is not None:
                output = self.plan(obs, candidates, mask, context)
            else:
                output = self.actor(obs, style, candidates, mask, context, compute_aux=False)
        logits = output["candidate_logits"].float()
        cdf = torch.softmax(logits, dim=-1).cumsum(-1)
        actions = (cdf < u[:, None]).sum(-1).clamp(max=counts.long() - 1)
        logs = torch.log_softmax(logits, dim=-1).gather(1, actions[:, None]).flatten()
        return torch.stack((actions.float(), logs, output["value"].float()), dim=1)

    @torch.no_grad()
    def run(self, buf, start, end, u, encoded):
        counts = buf.candidate_counts[start:end]
        n = end - start
        if n > self.n or n < 1 or counts.min() < 1 or counts.max() > self.width:
            raise ValueError("invalid candidate counts for captured graph")
        obs, candidates, context, style, uniform, lengths = self.cpu
        obs[:n] = buf.obs[start:end]
        candidates[:n] = buf.candidates[start:end, : self.width]
        context[:n] = buf.context[start:end]
        style[:n] = buf.style[start:end]
        uniform[:n] = u
        lengths[:n] = counts
        with torch.cuda.device(self.input.device):
            self.input.copy_(self.host, non_blocking=True)
            self.graph.replay()
            if self.encoder is not None:
                encoded.append(self.gpu[0][:n, 48:].to(torch.uint8))
            result = self.result[:n].cpu().numpy()
        buf.actions[start:end] = result[:, 0]
        buf.old_log_prob[start:end] = result[:, 1]
        buf.old_value[start:end] = result[:, 2]
        return buf.actions[start:end].tolist()
