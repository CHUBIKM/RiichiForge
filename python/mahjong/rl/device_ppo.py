"""CUDA-resident complete matches, interleaved seat GAE and a guarded PPO learner.

The compact mode reads a completion flag per chunk and scalar batch sizes.
With chunk=0 all masks, lengths, permutations, stop tests and optimizer gates
remain on the device through the last minibatch. Both modes report final
aggregate metrics on the host. No per-decision data goes through host memory.
"""

import ctypes as ct
import math
import os
from pathlib import Path
import torch

from .cuda_arena import CudaArena, PTR
from .cuda_update import UpdateGraph
from .ppo import PPOConfig, PPOTrainer


def config(matches=1024, minibatch=4096, blocks=16, seed=14261, lr=0.0003, tile_lr=0.055):
    return PPOConfig(
        seed=seed,
        channels=64,
        blocks=blocks,
        device="cuda",
        matches_per_update=matches,
        epochs=2,
        minibatch_size=minibatch,
        learning_rate=lr,
        tile_head_lr=tile_lr,
        cuda_lookahead=True,
        cuda_graph=True,
        cuda_tables=True,
        cuda_tensor_core=True,
        cuda_update_graph=True,
        verify_behavior_prob=True,
    )


def seat_targets(arena, frames, values, stats, first, gamma, gae_lambda, valid=None):
    """Stable chronological sort by match/seat, one final rank reward per nonempty chain."""
    n = len(frames)
    if not 0 < n < 2**30:
        raise ValueError("invalid GAE batch")
    groups = arena.n * 4
    keys = (frames[:, 88].long() - first) * 4 + frames[:, 89].long()
    if valid is not None:
        # Group padding after the last seat. It has no GAE thread.
        keys = keys.masked_fill(~valid, groups)
    order = torch.argsort(keys, stable=True)
    lengths = torch.zeros(groups + 1, dtype=torch.int32, device=values.device)
    lengths.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
    offsets = torch.zeros(groups + 1, dtype=torch.int32, device=values.device)
    torch.cumsum(lengths[:groups], 0, out=offsets[1:])
    ranks = stats[:, 10:14].reshape(-1)
    # Compute ±1/3 by a single correctly rounded conversion.
    pay = ((3 - 2 * ranks).double() / 3).float()
    seats = keys[order].clamp_max(groups - 1)
    terminal = torch.arange(n, device=values.device) == offsets[1:][seats] - 1
    rewards = torch.empty_like(values)
    rewards.scatter_(0, order, torch.where(terminal, pay[seats], 0.0))
    idx = order.int()
    out = torch.zeros((2, n), device=values.device, dtype=torch.float32)
    args = [PTR(t.data_ptr()) for t in (rewards, values, idx, offsets, out)]
    args.extend([ct.c_int(n), ct.c_int(groups), ct.c_double(gamma), ct.c_double(gamma * gae_lambda)])
    arena.encoder._launch(arena.encoder.gae, (groups + 31) // 32, 32, arena.stream, args)
    return out[0], out[1], rewards, idx


class DeviceUpdate(UpdateGraph):
    """Use the CUDA found_inf gate of fused Adam, including its step-counter rollback."""

    def execute(self, data, advantages, rng):
        m = self.m
        n = len(advantages)
        idx = torch.arange(n, device=self.device)
        active = data["valid"]
        max_error = torch.zeros((), device=self.device)
        for start in range(0, n, m):
            self._load(data, idx[start : start + m])
            if active is not None:
                self.valid.mul_(self.batch["frames"][:, 61] > 0)
            if self.verify_graph is None:
                self.verify_graph, self.drift = self._capture(self._drift)
            self.verify_graph.replay()
            torch.maximum(max_error, self.drift, out=max_error)
        if not hasattr(self, "gate"):
            self.gate = torch.zeros((), device=self.device)
        self.gate.zero_()
        stopped = torch.zeros((), dtype=torch.bool, device=self.device)
        failure = (~torch.isfinite(max_error)) | (max_error > 1e-4) | (~data["ok"])
        count = torch.zeros((), device=self.device)
        totals = torch.zeros(len(self.keys), device=self.device)
        weight = torch.zeros_like(count)
        if self.train_graph is not None:
            for p, grad in zip(self.params, self.gradients):
                p.grad = grad
        if active is None:
            mu = advantages.mean()
            norm = (advantages - mu) / advantages.std(correction=0).clamp_min(1e-8)
        else:
            size = active.sum().clamp_min(1)
            mu = advantages.sum() / size
            centered = (advantages - mu) * active
            norm = centered / (centered.square().sum() / size).sqrt().clamp_min(1e-8)
        self.optimizer.found_inf = self.gate
        try:
            for _ in range(self.config.epochs):
                perm = torch.randperm(n, device=self.device, generator=rng)
                if active is not None:
                    # Stable partition a uniform permutation to retain full
                    # minibatches and exactly one possible partial batch.
                    perm = perm[torch.argsort((~active[perm]).int(), stable=True)]
                for start in range(0, n, m):
                    selection = perm[start : start + m]
                    self._load(data, selection, norm)
                    if active is not None:
                        self.valid.mul_(self.batch["frames"][:, 61] > 0)
                        live = self.valid.sum()
                        # Keep the captured loss denominator positive; empty
                        # minibatches are never committed to Adam or metrics.
                        self.valid[0].add_((live == 0).float())
                    else:
                        live = len(selection)
                    if self.train_graph is None:
                        self.train_graph, self.values = self._capture(self._gradient)
                        self.gradients = [p.grad for p in self.params]
                    self.train_graph.replay()
                    failure.logical_or_((~stopped) & (~torch.isfinite(self.values).all()))
                    stopped.logical_or_((self.values[5] > 1.5 * self.config.target_kl) & (live > 0))
                    self.gate.copy_(failure | stopped)
                    if active is not None:
                        torch.maximum(self.gate, (live == 0).float(), out=self.gate)
                    self.commit()
                    ok = 1.0 - self.gate
                    totals.add_(torch.where(self.gate.bool(), 0.0, self.values) * live)
                    count.add_(ok)
                    weight.add_(ok * live)
        finally:
            del self.optimizer.found_inf
        finite = torch.stack([p.isfinite().all() for p in self.params]).all()
        # Only this small report crosses the device boundary at update end.
        return torch.cat(
            (
                totals.double() / weight.clamp_min(1),
                torch.stack(
                    (
                        max_error,
                        stopped.float(),
                        failure.float(),
                        count,
                        finite.float(),
                        data["ok"].float(),
                    )
                ).double(),
                data["stats"][:, 2:6].sum(0).double(),
            )
        )

    def report(self, summary):
        result = summary.tolist()
        drift, early, error, steps, ok, valid, decisions, hands, transitions, forced = result[-10:]
        if not valid:
            raise RuntimeError(
                "invalid or incomplete CUDA matches; increase limit/max_rows or inspect arena stats"
            )
        if not math.isfinite(drift) or drift > 1e-4:
            raise RuntimeError(f"behavior log-prob mismatch {drift}")
        if error or not ok:
            raise RuntimeError("non-finite PPO update")
        if not steps:
            raise RuntimeError("PPO stopped without a valid step")
        return dict(
            zip(self.keys, result),
            behavior_log_prob_max_error=drift,
            early_stop_kl=bool(early),
            optimizer_steps=int(steps),
            decisions=int(decisions),
            hands=int(hands),
            transitions=int(transitions),
            forced=int(forced),
        )


class ArenaPPO:
    """Fixed-style, four-seat PPO from full hanchans. No truncated episode updates."""

    def __init__(self, cfg, *, limit=4096, chunk=64, max_rows=None, trainer=None, rules="mahjong_soul"):
        if not (
            cfg.cuda_update_graph
            and cfg.cuda_tensor_core
            and cfg.verify_behavior_prob
            and not cfg.grp_checkpoint
            and cfg.max_hands == 256
            and cfg.style_reward_scale == 0
            and cfg.style_sampling == "fixed"
        ):
            raise ValueError("device training requires fixed public PPO and rank rewards")
        if (
            type(limit) is not int
            or type(chunk) is not int
            or not 1 <= limit <= 65536
            or not 0 <= chunk <= limit
            or cfg.matches_per_update * limit >= 2**30
        ):
            raise ValueError("invalid rollout size")
        if max_rows is not None and (
            type(max_rows) is not int or chunk or not 0 < max_rows <= limit * cfg.matches_per_update
        ):
            raise ValueError("max_rows requires chunk=0 and a positive bound within the rollout size")
        self.max_rows = max_rows
        self.trainer = trainer or PPOTrainer(cfg)
        self.config = cfg
        self.arena = CudaArena(cfg.matches_per_update, self.trainer.device, rules=rules)
        self.trainer.rules = self.arena.rules
        self.plan = self.trainer._tensor_core
        self.device = self.arena.device
        self.limit, self.chunk = limit, chunk
        # Unroll independent-table scans into one graph. Capped to avoid
        # growing the captured network and allocator pool with the horizon.
        self.scan = math.gcd(8, limit, chunk)
        self.rng = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.learner = None
        self.graph = None
        self.pending = None
        self.inflight = None

    @torch.no_grad()
    def _tick(self):
        arena = self.arena
        obs, a, c, mask, u, counts = arena.encoder.expand(arena.frames, 32)
        output = self.plan(obs, a, mask, c)
        logits = output["candidate_logits"]
        cdf = logits.softmax(-1).cumsum(-1)
        choice = (cdf < u[:, None]).sum(-1).clamp(max=counts.long() - 1)
        logs = logits.log_softmax(-1).gather(1, choice[:, None]).flatten()
        predictions = torch.stack((choice.float(), logs, output["value"]), dim=-1)
        arena.step(choice)
        return predictions

    @torch.no_grad()
    def _capture(self):
        # Capture on a side stream; no live hand is consumed by warm-up.
        arena = self.arena
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(arena.stream)
        graph = torch.cuda.CUDAGraph()
        original = arena.stream
        try:
            arena.stream = stream
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._tick()
                stream.synchronize()
                self.pred = torch.empty((self.scan, arena.n, 3), device=self.device)
                self.records = torch.empty(
                    (self.scan, arena.n, 96), dtype=torch.int32, device=self.device
                )
                with torch.cuda.graph(graph, stream=stream):
                    for k in range(self.scan):
                        self.records[k].copy_(arena.frames)
                        self.pred[k].copy_(self._tick())
        finally:
            arena.stream = original
            original.wait_stream(stream)
        self.graph = graph

    @torch.no_grad()
    def collect(self):
        if self.pending is not None:
            raise RuntimeError("unconsumed rollout")
        t = self.trainer
        t.model.eval()
        self.plan.refresh()
        arena = self.arena
        if self.graph is None:
            self._capture()
        arena.reset(self.config.seed, t.matches)
        # Time-major rows, lane identity stays on GPU even after other seats finish.
        frames = torch.empty((self.limit, arena.n, 96), device=self.device, dtype=torch.int32)
        pred = torch.empty((self.limit, arena.n, 3), device=self.device)
        for ticks in range(self.scan, self.limit + 1, self.scan):
            self.graph.replay()
            frames[ticks - self.scan : ticks].copy_(self.records)
            pred[ticks - self.scan : ticks].copy_(self.pred)
            if self.chunk and ticks % self.chunk == 0 and not arena.frames[:, 61].any().item():
                break
        stats = arena.stats()
        ok = (
            (stats[:, 0] == 0)
            & (stats[:, 1] == 1)
            & (stats[:, 28] == 1)
            & (stats[:, 6:10].sum(1) == 100000)
        )
        frames = frames[:ticks].view(-1, 96)
        y = pred[:ticks].view(-1, 3)
        ok = ok.all() & ((frames[:, 61] > 0).sum() == stats[:, 2].sum()) & (frames[:, 61] <= 32).all()
        if self.chunk:
            if not ok.item():
                raise RuntimeError(f"incomplete or invalid CUDA matches at tick {ticks}")
            idx = torch.nonzero(frames[:, 61] > 0).flatten()
            raw = frames.index_select(0, idx)
            y = y.index_select(0, idx)
            width = max(24, int(raw[:, 61].max()))
            active = None
        else:
            raw = frames
            active = raw[:, 61] > 0
            # Compact to a fixed, declared budget, never to a CPU-read length.
            # An overflow blocks the whole update even if all matches ended.
            if self.max_rows is not None:
                ok = ok & (active.sum() <= self.max_rows)
                indices = torch.argsort((~active).int(), stable=True)[: self.max_rows]
                raw = frames.index_select(0, indices)
                y = y.index_select(0, indices)
                active = raw[:, 61] > 0
            width = 32
        del frames, pred
        if self.learner is None or self.learner.width < width:
            self.learner = DeviceUpdate(self.plan, t.optimizer, self.config, width, arena.encoder)
        values = y[:, 2].contiguous()
        adv, target, reward, order = seat_targets(
            arena, raw, values, stats, t.matches, self.config.gamma, self.config.gae_lambda, active
        )
        self.pending = dict(
            valid=active,
            ok=ok,
            frames=raw,
            cache=arena.encoder.cache_lookahead(raw),
            context=raw[:, 45:61].view(torch.float32).contiguous(),
            actions=y[:, 0].long(),
            old_log_prob=y[:, 1].contiguous(),
            old_value=values,
            targets=target,
            advantages=adv,
            rewards=reward,
            order=order,
            stats=stats,
            ticks=ticks,
        )
        t._rollout_pending = True
        return self.pending

    def enqueue_update(self):
        """Enqueue all verification, permutations, gradients and gated Adam updates."""
        if self.pending is None or self.inflight is not None:
            raise RuntimeError("need one unconsumed rollout")
        self.plan.refresh()
        self.trainer.model.train()
        self.inflight = self.learner.execute(self.pending, self.pending["advantages"], self.rng)
        return self.inflight

    def finish_update(self):
        if self.inflight is None:
            raise RuntimeError("no pending update")
        report = self.learner.report(self.inflight)
        t = self.trainer
        t.updates += 1
        t.decisions += report["decisions"]
        t.matches += self.arena.n
        t._rollout_pending = False
        report.update(update=t.updates, matches=self.arena.n, ticks=self.pending["ticks"])
        self.inflight = None
        self.pending = None
        return report

    def update(self):
        self.enqueue_update()
        return self.finish_update()

    def initialize_weights(self, path):
        """Start a fresh optimizer from a compatible public actor and value head."""
        if self.pending is not None or self.trainer.updates or self.trainer.optimizer.state:
            raise RuntimeError("public weights are only valid before the first rollout")
        from .public_policy import load_public_policy

        actor, data = load_public_policy(path, expected_rules=self.arena.rules)
        source = data["config"]
        if (
            source["three_player"]
            or not source["lookahead"]
            or tuple(source["style"]) != tuple(self.config.style)
        ):
            raise ValueError("incompatible public observation or style")
        self.trainer.public_model.load_state_dict(actor.state_dict(), strict=True)
        self.plan.refresh()

    def save(self, path):
        """Only update boundaries can be resumed. Tables are reset from the global job counter."""
        if self.pending is not None:
            raise RuntimeError("cannot save a partial device rollout")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            dict(
                format="riichi-device-1",
                rules=self.arena.rules,
                ppo=self.trainer.checkpoint_state(),
                cuda_shuffle=self.rng.get_state(),
                limit=self.limit,
                chunk=self.chunk,
                max_rows=self.max_rows,
            ),
            tmp,
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != "riichi-device-1":
            raise ValueError("incompatible device checkpoint")
        t = PPOTrainer.from_checkpoint_state(state["ppo"])
        obj = cls(
            t.config,
            limit=state["limit"],
            chunk=state["chunk"],
            max_rows=state.get("max_rows"),
            trainer=t,
            rules=state.get("rules", "mahjong_soul"),
        )
        obj.rng.set_state(state["cuda_shuffle"])
        return obj

    def close(self):
        self.graph = None
        self.learner = None
        self.arena.close()
        self.trainer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
