"""Single-rank equivalence of split and original captured optimizer on native data."""

from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist

import native
from mahjong.rl.mlp_ppo import GraphPPO, MB
from mahjong.rl.models.fast_inference import PackedPolicy
from run import ParallelPPO, capture_cuda, check_states, save, setup, summarize


def check(kind):
    n = 128
    model, initial = setup(kind)
    deep = kind != "mlp"
    opts = dict(lr=3e-5, anchor_coef=0.2 if deep else 0.0)
    reference = GraphPPO(deepcopy(model), n * 1024, streaming=deep, **opts)
    parallel = ParallelPPO(model, n * 1024, **opts)
    states = [summarize(capture_cuda(x)) for x in (reference, parallel)]
    assert check_states(states, 0)["p"] == initial
    packed = None if kind == "transformer" else PackedPolicy(model)
    games = native.Rollout(n, packed or model)
    rows = []
    step = 0
    for seed in [1540001, 1540002]:
        if packed:
            packed.refresh_(model)
        buf, pay, count = games.collect(seed)
        ids = native.shuffle(count, seed + 800000)
        costs, drifts, counts = zip(
            *(x.update(buf, pay, games.dealer, ids) for x in (reference, parallel))
        )
        assert counts == (count, count) and torch.equal(*costs) and torch.equal(*drifts)
        step += 2 * ((count + MB - 1) // MB)
        states = [summarize(capture_cuda(x)) for x in (reference, parallel)]
        check_states(states, step)
        rows.append(
            dict(
                seed=seed,
                decisions=count,
                step=step,
                drift=float(drifts[0]),
                loss_equal=True,
                original=states[0],
                parallel=states[1],
            )
        )
    games.e.close()
    return rows


if __name__ == "__main__":
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    try:
        if not __debug__ or dist.get_world_size() != 1:
            raise RuntimeError("launch a single rank with assertions enabled")
        result = {}
        for kind in ["transformer", "resnet", "mlp"]:
            result[kind] = check(kind)
            print(kind, "matched", result[kind][-1]["step"], "Adam steps", flush=True)
            save(Path("logs/check_single.json"), result)
    finally:
        dist.destroy_process_group()
