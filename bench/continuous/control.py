"""Measure one shared update from a nonzero Adam state. Never used as a live trajectory."""

from copy import deepcopy
import json
from pathlib import Path
import argparse
from time import perf_counter
from compare import Captured, torch, jax, make_pair, np
from bridge import parameters
from ppo import CudaGames, JaxGames
from online import collect_torch, jax_learner, array, sha
from train import check_grad, snapshot as vector
from live import snapshot
from measure import Clock
from mahjong.rl.models.fast_inference import PackedPolicy
from mahjong.rl.mlp_ppo import GraphPPO


def cuda_model(model, packed):
    m = deepcopy(model)
    if m.kind == "transformer":
        m.fuse_transformer()
    else:
        m.specialize()
    return m.pack_for_training(packed)


def perm(n, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.stack(
        [torch.randperm(n, generator=gen, device="cuda") for _ in range(2)]
    )


def run(kind, n, rep, rate, root, out):
    info, net, _, forward = make_pair(root / kind, kind, n)
    info["lr"] = rate
    out.mkdir(parents=True, exist_ok=True)
    cg, jg = CudaGames(n), JaxGames()

    def play(actor, seed):
        obs = jg.start(seed, n)
        first = cg.start(seed, jg)
        assert torch.equal(obs, first)
        policy = (
            PackedPolicy(actor)
            if kind == "resnet"
            else deepcopy(actor).fuse_transformer().pack_for_training(False)
        )
        torch.manual_seed(seed)
        noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
        buf, pay, ok = collect_torch(cg, first, Captured(policy, n), noise, True)
        assert ok
        size = int(cg.e.stats()[:, 2].sum())
        return buf, pay, perm(size, seed)

    modes = ["base", "layout", "stream"]
    ls = {
        k: GraphPPO(
            cuda_model(net, k != "base"), n * 1120, streaming=k == "stream", lr=rate
        )
        for k in modes
    }
    base = ls["base"]
    buf, pay, ids = play(net, 451010)
    info["grad"] = check_grad(ls["stream"], net, buf)
    losses, drift, _ = base.update(buf, pay, cg.dealer, ids)
    del buf, pay, ids
    saved = [
        v.clone()
        for v in (base.fast.vec, base.fast.mean, base.fast.square, base.fast.coeff)
    ]
    info.update(pre_step=int(saved[3][0]), pre=[sha(array(v)) for v in saved[:3]])
    assert info["pre_step"] == len(losses) > 0 and all(
        bool(v.any()) for v in saved[1:3]
    )
    buf, pay, ids = play(base.model, 451011)
    count = ids.shape[1]
    info.update(valid=count, ticks=len(buf), permutation=sha(array(ids)), trials=[])
    init, update = jax_learner(forward, chunk_verify=True, lr=rate)
    params, adam = snapshot(init, base, parameters)
    inputs = jax.block_until_ready(
        (
            params,
            adam,
            *[
                jax.dlpack.from_dlpack(v)
                for v in (buf, pay.contiguous(), cg.dealer, ids.int())
            ],
        )
    )
    modes.append("jax")
    for i in range(rep + 1):
        row = {}
        shift = i % len(modes)
        for key in modes[shift:] + modes[:shift]:
            if key != "jax":
                learner = ls[key]
                fast = learner.fast
                for d, s in zip((fast.vec, fast.mean, fast.square, fast.coeff), saved):
                    d.copy_(s)
                clock = Clock()
            torch.cuda.synchronize()
            t = perf_counter()
            if key == "jax":
                par, losses, drift, num = jax.block_until_ready(update(*inputs))
            else:
                clock.mark()
                losses, drift, num = learner.update(
                    buf, pay, cg.dealer, ids, clock.mark
                )
                clock.mark()
                torch.cuda.synchronize()
            dt = perf_counter() - t
            post = (
                vector(par, net)
                if key == "jax"
                else np.concatenate(
                    [array(p).ravel() for p in learner.model.parameters()]
                )
            )
            assert int(num) == count and len(losses) == 2 * ((count + 8191) // 8192)
            if key != "jax":
                assert int(fast.coeff[0]) == info["pre_step"] + len(losses)
            loss = array(losses)
            if i == 0 and key == "base":
                ref, lr = post, loss
                targets = learner.target[:count].clone()
                adv = learner.adv[:count].clone()
            if key != "jax":
                assert torch.equal(learner.target[:count], targets) and torch.equal(
                    learner.adv[:count], adv
                )
            assert (
                np.isfinite(post).all()
                and np.isfinite(loss).all()
                and abs(loss[0] - lr[0]) < 1e-4
            )
            row[key] = dict(
                seconds=dt,
                stages=clock.times() if key != "jax" else {},
                post=sha(post),
                loss=sha(loss),
                drift=float(drift),
                steps=len(loss),
                rmse=float(np.sqrt(np.mean((post - ref) ** 2))),
                loss0=abs(float(loss[0] - lr[0])),
            )
            assert float(drift) < 1e-4
            print(
                i, key, round(dt, 4), row[key]["rmse"], row[key]["stages"], flush=True
            )
        info["trials"].append(row)
        (out / f"{kind}.tmp").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
    (out / f"{kind}.tmp").replace(out / f"{kind}.json")
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["transformer", "resnet"])
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--root", type=Path, default=Path("open"))
    p.add_argument("--out", type=Path, default=Path("results/controls"))
    args = p.parse_args()
    run(args.kind, args.n, args.repeat, args.lr, args.root, args.out)
