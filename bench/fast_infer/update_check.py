"""Measure floating-point propagation from the 512-table ResNet policy into Adam."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from compare import make_pair, Captured, np, torch
from online import array, collect_torch, sha
from ppo import CudaGames, JaxGames
from train import reference_tape
from mahjong.rl.mlp_ppo import GraphPPO
from mahjong.rl.models.fast_inference import PackedPolicy


def run(root, dest):
    n, seed = 512, 79231
    info, net, _, _ = make_pair(root / "resnet", "resnet", n)
    cg, jg = CudaGames(n), JaxGames()
    start = jg.start(seed, n)
    x = cg.start(seed, jg)
    assert torch.equal(start, x)
    torch.manual_seed(seed)
    noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    base = Captured(net, n)
    packed = Captured(PackedPolicy(net), n)
    pilot, pay, ok = collect_torch(cg, x, base, noise, True)
    assert bool(ok)
    count = int((pilot[:, :, 37:124].sum(2) > 0).sum())
    ref_trace = sha(reference_tape(pilot))
    ref_pay = sha(array(pay))
    tape = noise[: len(pilot)].clone()
    del pilot, noise, pay
    g = torch.Generator(device="cuda").manual_seed(seed)
    perms = torch.stack(
        [torch.randperm(count, device="cuda", generator=g) for _ in range(2)]
    )
    learner = GraphPPO(deepcopy(net).specialize(), count)
    info.update(
        seed=seed,
        steps=count,
        trace=ref_trace,
        pay=ref_pay,
        permutation=sha(array(perms)),
    )
    values = {}
    for name, actor in (("original", base), ("packed", packed)):
        learner.reset(net)
        cg.e.reset(
            seed, policy=False, deck=cg.walls[:, 0].contiguous(), dealer=cg.dealer
        )
        cg.errors.zero_()
        buf, reward, ok = collect_torch(cg, cg.view(), actor, tape)
        assert (
            bool(ok)
            and sha(reference_tape(buf)) == ref_trace
            and sha(array(reward)) == ref_pay
        )
        losses, drift, size = learner.update(buf, reward, cg.dealer, perms)
        assert int(size) == count and float(drift) < 1e-4
        post = np.concatenate([array(p).ravel() for p in learner.model.parameters()])
        values[name] = (array(buf[:, :, 126:].contiguous()), array(losses), post)
        info[name] = dict(drift=float(drift), loss=sha(array(losses)), post=sha(post))
    cg.e.close()
    diff, loss, delta = [a - b for a, b in zip(values["original"], values["packed"])]
    assert all(np.isfinite(m).all() for m in (diff, loss, delta))
    info["difference"] = dict(
        logp_max=float(abs(diff[:, :, 0]).max()),
        value_max=float(abs(diff[:, :, 1]).max()),
        loss0=float(abs(loss[0])),
        loss_max=float(abs(loss).max()),
        parameter_rmse=float(np.sqrt(np.mean(delta**2))),
        parameter_max=float(abs(delta).max()),
        relative_l2=float(
            np.linalg.norm(delta) / np.linalg.norm(values["original"][2])
        ),
    )
    print(info, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "update_check.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("open"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    run(args.root, args.out)
