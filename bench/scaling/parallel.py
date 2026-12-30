"""Data-parallel updates of the fused GraphPPO learner on one CUDA GPU per rank."""

import torch
import torch.distributed as dist
from mahjong.rl.mlp_ppo import GraphPPO, MB


class ParallelPPO(GraphPPO):
    def __init__(self, model, capacity, *, lr, anchor_coef):
        self.world = dist.get_world_size()
        self.events = []
        super().__init__(
            model,
            capacity,
            streaming=not isinstance(model, torch.nn.Sequential),
            lr=lr,
            anchor_coef=anchor_coef,
        )

    def _step(self, ids):
        # Both CUDA graph capture and the short tail stop at the local gradient.
        return self.fast.backward(self.b, self.adv, self.target, ids)

    def _counts(self, local):
        if self.world == 1:
            return [local]
        counts = torch.empty(self.world, device=self.device, dtype=torch.long)
        dist.all_gather_into_tensor(counts, counts.new_tensor([local]))
        return counts.tolist()

    @torch.no_grad()
    def _optimize(self, perms):
        self.counts = self._counts(perms.size(1))
        self.calls = 0
        losses = []
        for order in perms:
            for start in range(0, max(self.counts), MB):
                ids = order[start : start + MB]
                if len(ids) == MB:
                    self.ids.copy_(ids)
                    self.graph.replay()
                    loss = self.loss.clone()
                elif len(ids):
                    loss = self._step(ids)
                else:
                    # An exhausted rank still applies every global optimizer step.
                    self.fast.grad.zero_()
                    loss = self.fast.vec.new_zeros(())
                if self.world > 1:
                    total = sum(max(0, min(MB, n - start)) for n in self.counts)
                    self.fast.grad.mul_(len(ids) / total)
                    if self.calls == len(self.events):
                        self.events.append(
                            (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                        )
                    begin, end = self.events[self.calls]
                    begin.record()
                    dist.all_reduce(self.fast.grad, op=dist.ReduceOp.SUM)
                    end.record()
                    self.calls += 1
                # Device operations execute after the collective's stream dependency.
                self.fast.apply(loss)
                losses.append(loss)
        return torch.stack(losses)

    def communication_seconds(self):
        """Read after CUDA synchronization. Includes waiting for slower ranks."""
        return sum(a.elapsed_time(b) for a, b in self.events[: self.calls]) / 1000
