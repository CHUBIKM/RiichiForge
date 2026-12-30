"""Untimed two-rank regression. Compare unequal batches to a single concatenated gradient."""

import os
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from mahjong.rl.mlp_ppo import MB, minibatch, predict
from run import ParallelPPO, capture_cuda, check_states, gather, save, setup, summarize


@torch.no_grad()
def inputs(model, size, rank):
    g = torch.Generator(device="cuda").manual_seed(6000 + rank)
    rows = torch.zeros(size, 128, device="cuda")
    rows[:, :37] = torch.randint(0, 3, (size, 37), device="cuda", generator=g)
    rows[:, 37:42] = 1
    rows[:, 125] = torch.randint(0, 5, (size,), device="cuda", generator=g)
    lp, rows[:, 127] = predict(model, rows[:, :124])
    rows[:, 126] = lp.gather(1, rows[:, 125:126].long()).flatten()
    # Contrasting even in sign, so equal rank weighting would give the wrong clip.
    adv = torch.randn(size, generator=g, device="cuda")
    target = rows[:, 127] + (10.0 if rank == 0 else -7.5)
    return rows, adv, target


@torch.enable_grad()
def reference_grad(net, anchor, batches, beta):
    b, adv, target = (torch.cat(tensors) for tensors in zip(*batches))
    loss = minibatch(net, b, adv, target)
    if beta:
        lp, _ = predict(net, b[:, :124])
        logq, _ = predict(anchor, b[:, :124])
        mask = b[:, 37:124] == 0
        loss = (
            loss
            + beta
            * (lp.exp() * (lp.masked_fill(mask, 0) - logq.masked_fill(mask, 0)))
            .sum(1)
            .mean()
        )
    grads = torch.autograd.grad(loss, tuple(net.parameters()))
    # Flat Adam uses actual parameter strides, including channels-last convolutions.
    flat = []
    for p, g in zip(net.parameters(), grads, strict=True):
        view = torch.empty_like(p).copy_(g)
        flat.append(view.as_strided((view.numel(),), (1,)))
    return torch.cat(flat)


def check(kind):
    model, _ = setup(kind)
    beta = 0.0 if kind == "mlp" else 0.2
    sizes = [MB + 19, MB // 2 + 7]
    learner = ParallelPPO(model, max(sizes), lr=3e-5, anchor_coef=beta)
    fast = learner.fast
    data = [inputs(model, n, i) for i, n in enumerate(sizes)]
    rank = dist.get_rank()
    n = sizes[rank]
    for dest, src in zip(
        (learner.b, learner.adv, learner.target), data[rank], strict=True
    ):
        dest[:n].copy_(src)
    order = torch.arange(n, device="cuda")
    orders = torch.stack([order, order.flip(0)])
    param = torch.nn.Parameter(fast.vec.clone())
    adam = torch.optim.Adam([param], lr=3e-5, fused=True)
    apply = fast.apply
    results = []
    anchor = deepcopy(model).requires_grad_(False)

    def inspect(loss):
        epoch, block = divmod(len(results), 2)
        slices = [
            tuple(
                (t.flip(0) if epoch else t)[block * MB : (block + 1) * MB]
                for t in batch
            )
            for batch in data
        ]
        grad = reference_grad(model, anchor, slices, beta)
        rel = float((fast.grad - grad).norm() / grad.norm())
        assert rel < 1e-4, (kind, epoch, block, rel)
        param.grad = fast.grad.clone()
        norm = torch.nn.utils.clip_grad_norm_([param], 0.5)
        adam.step()
        apply(loss)
        diffs = [
            float((a.detach() - b).abs().max())
            for a, b in (
                (param, fast.vec),
                (adam.state[param]["exp_avg"], fast.mean),
                (adam.state[param]["exp_avg_sq"], fast.square),
            )
        ]
        assert float(norm) > 0.5 and max(diffs) < 1e-6, (norm, diffs)
        states = gather(summarize(capture_cuda(learner)))
        check_states(states, len(results) + 1)
        results.append(
            dict(
                rows=[len(b[0]) for b in slices],
                relative_grad_error=rel,
                grad_norm=float(norm),
                max_abs_p_m_v=diffs,
                states=states,
            )
        )

    with patch.object(fast, "apply", inspect):
        losses = learner._optimize(orders)
    assert learner.calls == len(results) == 4 and torch.isfinite(losses).all()
    return results


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        if not __debug__ or dist.get_world_size() != 2:
            raise RuntimeError("launch two ranks with assertions enabled")
        report = {}
        for kind in ("transformer", "resnet", "mlp"):
            report[kind] = check(kind)
            if dist.get_rank() == 0:
                print(
                    kind, [r["relative_grad_error"] for r in report[kind]], flush=True
                )
                save(Path("logs/check_update.json"), report)
    finally:
        dist.destroy_process_group()
