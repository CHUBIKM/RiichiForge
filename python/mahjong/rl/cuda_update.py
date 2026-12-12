"""Fixed-shape CUDA PPO replay. Gradients and the optimizer are separate
transactions: no parameter or Adam state is modified before checking KL,
finite gradients and the objective on the host.
"""

import numpy as np
import torch


class UpdateGraph:
    keys = (
        "loss",
        "policy_loss",
        "value_loss",
        "critic_mse_self",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "grad_norm",
    )

    def __init__(self, plan, optimizer, config, width, encoder=None):
        self.plan = plan
        self.optimizer = optimizer
        self.config = config
        self.device = plan.device
        self.width = width
        self.encoder = encoder
        self.m = config.minibatch_size
        self.params = list(plan.actor.parameters())
        self.step_graph = None
        self.step_key = None
        self.initialized = False
        self.verify_graph = None
        self.train_graph = None

        def buf(*dims, dtype=torch.float32):
            return torch.zeros(self.m, *dims, device=self.device, dtype=dtype)

        self.batch = dict(
            context=buf(16),
            old_log_prob=buf(),
            old_value=buf(),
            actions=buf(dtype=torch.long),
            targets=buf(),
        )
        if encoder is None:
            self.batch.update(
                obs=buf(64, 34),
                candidates=buf(width, 47),
                mask=buf(width, dtype=torch.bool),
            )
            self.batch["mask"][:, 0] = True
        else:
            self.batch.update(
                frames=buf(96, dtype=torch.int32), cache=buf(34, dtype=torch.uint8)
            )
        self.adv = buf()
        self.valid = buf().fill_(1.0)
        self.stats = torch.empty(len(self.keys), device="cpu", pin_memory=True)

    def _load(self, buffer, physical, normalized=None):
        n = len(physical)
        if n < self.m:
            physical = torch.cat((physical, physical[:1].expand(self.m - n)))
        for key, dst in self.batch.items():
            if normalized is None and key in ("old_value", "targets"):
                continue
            src = buffer[key]
            if key in ("mask", "candidates") and src.shape[1] != self.width:
                dst = dst[:, : src.shape[1]]
            torch.index_select(src, 0, physical, out=dst)
        if normalized is not None:
            torch.index_select(normalized, 0, physical, out=self.adv)
        self.valid[:n].fill_(1.0)
        self.valid[n:].zero_()

    def _policy(self, compute_value):
        b = self.batch
        if self.encoder is None:
            x, choices, mask = b["obs"], b["candidates"], b["mask"]
        else:
            x, choices, _, mask, _, _ = self.encoder.expand(
                b["frames"], self.width, b["cache"]
            )
        model = self.plan(x, choices, mask, b["context"], compute_value=compute_value)
        return model, mask

    @torch.no_grad()
    def _drift(self):
        b = self.batch
        model, _ = self._policy(False)
        logits = model["candidate_logits"]
        logp = logits.log_softmax(-1).gather(1, b["actions"][:, None]).flatten()
        return ((logp - b["old_log_prob"]).abs() * self.valid).amax()

    def _gradient(self):
        cfg = self.config
        b = self.batch
        model, mask = self._policy(True)
        logps = model["candidate_logits"].log_softmax(-1)
        logp = logps.gather(1, b["actions"][:, None]).flatten()
        diff = logp - b["old_log_prob"]
        ratio = diff.exp()
        divisor = self.valid.sum()

        def mean(x):
            return (x * self.valid).sum() / divisor

        kl = mean((ratio - 1) - diff)
        fraction = mean(((ratio - 1).abs() > cfg.clip_ratio).float())
        policy = -mean(
            torch.minimum(
                ratio * self.adv,
                ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * self.adv,
            )
        )
        value = model["value"].float()
        bounded = b["old_value"] + (value - b["old_value"]).clamp(
            -cfg.clip_ratio, cfg.clip_ratio
        )
        error = (value - b["targets"]).square()
        mse = mean(error)
        critic = 0.5 * mean(torch.maximum(error, (bounded - b["targets"]).square()))
        entropy = mean(-(logps.exp() * logps.masked_fill(~mask, 0.0)).sum(-1))
        loss = policy + cfg.value_coef * critic - cfg.entropy_coef * entropy
        self.optimizer.zero_grad(set_to_none=True)
        (loss * 128.0).backward()
        grads = [p.grad for p in self.params if p.grad is not None]
        torch._foreach_mul_(grads, 1.0 / 128.0)
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, cfg.max_grad_norm, error_if_nonfinite=False
        )
        return torch.stack(
            [
                v.detach()
                for v in (loss, policy, critic, mse, entropy, kl, fraction, norm)
            ]
        )

    def _capture(self, fn):
        # No optimizer calls, RNG or running statistics in warmup.
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn()
            stream.synchronize()
            graph.capture_begin()
            try:
                result = fn()
            finally:
                graph.capture_end()
        current.wait_stream(stream)
        return graph, result

    def _reset_padding(self, buffer):
        if self.encoder is not None:
            return
        width = buffer["mask"].shape[1]
        if width < self.width:
            self.batch["candidates"][:, width:].zero_()
            self.batch["mask"][:, width:].zero_()

    def verify(self, buffer):
        self._reset_padding(buffer)
        n = len(buffer["actions"])
        maximum = torch.zeros((), device=self.device)
        # The max is invariant to order; use physical batches for contiguous reads.
        indices = torch.arange(n, device=self.device)
        for start in range(0, n, self.m):
            self._load(buffer, indices[start : start + self.m])
            if self.verify_graph is None:
                self.verify_graph, self.drift = self._capture(self._drift)
            self.verify_graph.replay()
            torch.maximum(maximum, self.drift, out=maximum)
        return float(maximum)

    def commit(self):
        # Initialize Adam moments once on an accepted step. Capture only
        # subsequent steps and keep optimizer state outside the backward graph.
        if not self.initialized:
            self.optimizer.step()
            self.initialized = True
            return
        key = tuple(
            (g["lr"], g["betas"], g["eps"], g["weight_decay"])
            for g in self.optimizer.param_groups
        )
        if self.step_graph is None or key != self.step_key:
            stream = torch.cuda.Stream(device=self.device)
            current = torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                graph.capture_begin()
                try:
                    self.optimizer.step()
                finally:
                    graph.capture_end()
            current.wait_stream(stream)
            self.step_graph = graph
            self.step_key = key
        self.step_graph.replay()

    def train(self, buffer, normalized):
        self._reset_padding(buffer)
        if self.train_graph is not None:
            # Restore graph-owned addresses even if a caller cleared .grad.
            for param, grad in zip(self.params, self.gradients):
                param.grad = grad
        n = len(normalized)
        order = buffer["_order"].to(self.device)
        norm_physical = torch.empty_like(normalized)
        norm_physical.index_copy_(0, order, normalized)
        metrics = []
        for _ in range(self.config.epochs):
            # Preserve CPU generator and permutation used by the reference PPO.
            indices = order[torch.randperm(n).to(self.device)]
            for start in range(0, n, self.m):
                idx = indices[start : start + self.m]
                self._load(buffer, idx, norm_physical)
                if self.train_graph is None:
                    self.train_graph, self.values = self._capture(self._gradient)
                    self.gradients = [p.grad for p in self.params]
                self.train_graph.replay()
                self.stats.copy_(self.values, non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                row = dict(zip(self.keys, self.stats.tolist()))
                if not np.isfinite(self.stats.numpy()).all():
                    raise RuntimeError("non-finite PPO graph objective or gradient")
                if row["approx_kl"] > 1.5 * self.config.target_kl:
                    return metrics, True
                self.commit()
                row.update(critic_mse_all=row["critic_mse_self"], size=len(idx))
                metrics.append(row)
        return metrics, False
