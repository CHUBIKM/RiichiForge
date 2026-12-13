"""Control for framework overhead. One identical on-policy update, timed repeatedly."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
from ppo import CudaGames, JaxGames, learn, torch
from online import array, collect_torch, jax_learner, scan_rollout, sha
from policy import from_bc, weights
from train_pair import settings


def params_of(net):
    return tuple(
        (j.asarray(array(net[i].weight)), j.asarray(array(net[i].bias)))
        for i in (0, 2, 4)
    )


def run(folder, out, n, scale, *, fused=False):
    info = settings(n, scale)
    seed = 79231
    jg, cg = JaxGames(), CudaGames(n)
    a = jg.start(seed, n)
    b = cg.start(seed, jg)
    assert torch.equal(a, b)
    model = from_bc(folder, scale)
    params = params_of(model)
    state = jg.s
    first = j.asarray(array(a))
    dealer = j.asarray(array(cg.dealer))
    torch.manual_seed(seed)
    noise = torch.empty((2560, n, 87), device="cuda").exponential_().log_().neg_()
    pilot, pay, ok = collect_torch(cg, b, model, noise, True)
    assert bool(ok)
    count = int((pilot[:, :, 37:124].sum(2) > 0).sum())
    ticks = len(pilot)
    noise = noise[:ticks]
    hist = cg.e.stats()[:, 18:28].sum(0).tolist()
    del pilot, pay
    rng = torch.Generator(device="cuda").manual_seed(seed)
    perms = j.stack(
        [
            jax.dlpack.from_dlpack(
                torch.randperm(count, device="cuda", generator=rng).int()
            )
            for _ in range(2)
        ]
    )
    gumbel = jax.dlpack.from_dlpack(noise)
    if fused:
        from mahjong.rl.mlp_ppo import GraphPPO

        learner = GraphPPO(deepcopy(model), count)
        order = torch.from_dlpack(perms).long().contiguous()
        info.update(learner="fused", permutation=sha(array(order)))
    collect = scan_rollout(jg)
    optinit, update = jax_learner()
    optstate = optinit(params)
    info.update(
        initial=weights(model),
        steps=count,
        ticks=ticks,
        seed=seed,
        reasons=hist,
        measurements=[],
    )
    print("pilot", n, count, ticks, hist, flush=True)
    ref = None
    for trial in range(6):
        row = {}
        for name in ("cuda", "mahjax")[:: 1 if trial % 2 == 0 else -1]:
            if name == "cuda":
                if fused:
                    learner.reset(model)
                    net = learner.model
                else:
                    net = deepcopy(model)
                    opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)
                cg.e.reset(
                    seed,
                    policy=False,
                    deck=cg.walls[:, 0].contiguous(),
                    dealer=cg.dealer,
                )
                cg.errors.zero_()
                x = cg.view()
            jax.block_until_ready(
                (state, first, params, gumbel, perms, dealer, optstate, jg.keys)
            )
            torch.cuda.synchronize()
            start = time.perf_counter()
            if name == "cuda":
                buf, pay, ok = collect_torch(cg, x, net, noise)
                torch.cuda.synchronize()
            else:
                buf, pay, ok = jax.block_until_ready(
                    collect(state, jg.keys, first, params, gumbel)
                )
            mid = time.perf_counter()
            if name == "cuda":
                if fused:
                    losses, drift, size = learner.update(buf, pay, cg.dealer, order)
                else:
                    ts, lanes = torch.where(buf[:, :, 37:124].sum(2) > 0)
                    flat = buf[ts, lanes]
                    losses, drift = learn(net, opt, flat, lanes, pay, cg.e, cg.dealer, seed)
                    size = len(flat)
                torch.cuda.synchronize()
                new = [(net[i].weight, net[i].bias) for i in (0, 2, 4)]
            else:
                new, losses, drift, size = jax.block_until_ready(
                    update(params, optstate, buf, pay, dealer, perms)
                )
            end = time.perf_counter()
            assert bool(ok) and int(size) == count and float(drift) < 1e-4
            loss = array(losses)
            post = np.concatenate([array(v).ravel() for layer in new for v in layer])
            assert np.isfinite(loss).all() and np.isfinite(post).all()
            trace = hashlib.sha256()
            for t in range(0, ticks, 64):
                trace.update(array(buf[t : t + 64, :, :126]).astype(np.int8).tobytes())
            if ref is None:
                ref = (trace.hexdigest(), sha(array(pay)), post, float(loss[0]))
            record = dict(
                collect_s=mid - start,
                learn_s=end - mid,
                trace=trace.hexdigest(),
                pay=sha(array(pay)),
                post=sha(post),
                weight_max_error=float(np.max(np.abs(post - ref[2]))),
                first_loss_error=abs(float(loss[0]) - ref[3]),
                optimizer_steps=len(loss),
                logp_error=float(drift),
            )
            row[name] = record
            print(
                n,
                trial,
                name,
                round(mid - start, 4),
                round(end - mid, 4),
                record["trace"][:10],
                record["first_loss_error"],
                flush=True,
            )
            assert (
                ref[:2] == (record["trace"], record["pay"])
                and record["first_loss_error"] < 1e-4
            )
            if name == "cuda":
                assert hist == cg.e.stats()[:, 18:28].sum(0).tolist()
                if not fused:
                    del flat, net, opt
            del buf, new, losses, pay
        info["measurements"].append(row)
        out.with_suffix(".tmp").write_text(json.dumps(info, indent=2) + "\n")
    cg.e.close()
    out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("batch", type=int)
    p.add_argument("scale", type=int)
    p.add_argument("--fused", action="store_true", help="Use the CUDA Graph MLP learner")
    a = p.parse_args()
    run(a.folder, a.out, a.batch, a.scale, fused=a.fused)
