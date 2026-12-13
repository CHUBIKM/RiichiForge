"""Continue CUDA self-play and independently evaluate the JAX learner at each update."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np
from ppo import CudaGames, JaxGames, torch
from online import array, collect_torch, jax_learner, sha
from native_update import params_of
from policy import from_bc, weights
from train_pair import settings
from mahjong.rl.mlp_ppo import GraphPPO


def moments(learner, flat, names=None):
    views = flat.split([t.numel() for t in learner.params])
    parts = [
        j.asarray(array(v.as_strided(t.shape, t.stride())))
        for v, t in zip(views, learner.params)
    ]
    if names is not None:
        return dict(zip(names, parts, strict=True))
    return tuple(zip(parts[::2], parts[1::2]))


def snapshot(init, learner, params_fn=params_of):
    p = params_fn(learner.model)
    names = list(p) if isinstance(p, dict) else None
    clip, (adam, lr) = init(p)
    fast = learner.fast
    current = int(fast.coeff[0])
    adam = adam._replace(
        count=j.int32(current),
        mu=moments(fast, fast.mean, names),
        nu=moments(fast, fast.square, names),
    )
    return p, (clip, (adam, lr))


def run(model, dest, n, *, paired=None, split_norm=False, fused_transformer=False):
    if paired is None:
        report = settings(n, 2)
        actor = from_bc(model, 2)
        learner = GraphPPO(actor, capacity=n * 1280)
        init, jlearn = jax_learner()
        params_fn = params_of
        collect_policy = actor
    else:
        report, actor, params_fn, forward, capture = paired
        if fused_transformer:
            actor.fuse_transformer()
            report["fused_transformer"] = True
        else:
            actor.specialize(split_norm=split_norm)
        learner = GraphPPO(actor, capacity=n * 1280)
        report["split_norm"] = split_norm
        init, jlearn = jax_learner(forward, chunk_verify=True)
        collect_policy = capture(actor, n)
    jg, cg = JaxGames(), CudaGames(n)
    report.update(initial=weights(actor), runs=[])
    path = dest / f"live-{n}-{report['job']}.json"
    for iteration in range(6):
        seed = 92701 + iteration
        first = jg.start(seed, n)
        observed = cg.start(seed, jg)
        assert torch.equal(first, observed)
        torch.manual_seed(seed)
        noise = torch.empty((2560, n, 87), device="cuda").exponential_().log_().neg_()
        torch.cuda.synchronize()
        start = perf_counter()
        buf, pay, ok = collect_torch(cg, observed, collect_policy, noise, True)
        torch.cuda.synchronize()
        middle = perf_counter()
        count = int((buf[:, :, 37:124].sum(2) > 0).sum())
        rng = torch.Generator(device="cuda").manual_seed(seed)
        permutations = torch.stack(
            [torch.randperm(count, generator=rng, device="cuda") for _ in range(2)]
        )
        torch.cuda.synchronize()
        setup = perf_counter() - middle
        assert bool(ok) and count == int(cg.e.stats()[:, 2].sum())
        hist = cg.e.stats()[:, 18:28].sum(0).tolist()
        del noise
        # Same policy, optimizer step and both moments. Reference updates are
        # discarded. Only the live CUDA update determines the next rollout.
        params, state = snapshot(init, learner, params_fn)
        jargs = jax.block_until_ready(
            (
                params,
                state,
                *[
                    jax.dlpack.from_dlpack(a)
                    for a in (buf, pay.contiguous(), cg.dealer, permutations.int())
                ],
            )
        )
        jax.block_until_ready(jlearn(*jargs))
        times = {}
        for name in ("cuda", "jax") if iteration % 2 else ("jax", "cuda"):
            torch.cuda.synchronize()
            t = perf_counter()
            if name == "cuda":
                losses, drift, size = learner.update(buf, pay, cg.dealer, permutations)
                torch.cuda.synchronize()
            else:
                new, reference, err, total = jax.block_until_ready(jlearn(*jargs))
            times[name] = perf_counter() - t
        assert int(total) == size == count and max(float(drift), float(err)) < 1e-4
        assert len(losses) == len(reference) == 2 * ((count + 8191) // 8192)
        assert int(learner.fast.coeff[0]) == int(state[1][0].count) + len(losses)
        if paired is None:
            compare = np.concatenate([array(v).ravel() for layer in new for v in layer])
            delta = array(learner.fast.vec) - compare
        else:
            delta = np.concatenate(
                [
                    (array(v) - array(new[k])).ravel()
                    for k, v in actor.named_parameters()
                ]
            )
        diff = np.abs(array(losses) - array(reference))
        assert np.isfinite(diff).all() and np.isfinite(delta).all() and diff[0] < 1e-4
        row = dict(
            seed=seed,
            count=count,
            ticks=len(buf),
            hist=hist,
            steps=len(losses),
            adam_step=int(learner.fast.coeff[0]),
            post=weights(actor),
            collect_s=middle - start,
            setup_s=setup,
            cuda_s=times["cuda"],
            jax_s=times["jax"],
            drift=float(drift),
            jax_drift=float(err),
            first_loss_error=float(diff[0]),
            max_loss_error=float(diff.max()),
            weight_max_error=float(np.abs(delta).max()),
            weight_rmse=float(np.sqrt((delta * delta).mean())),
            perms=sha(array(permutations)),
        )
        print(
            n,
            iteration,
            count,
            round((hist[1] + hist[2]) / sum(hist), 4),
            times,
            row["drift"],
            row["weight_rmse"],
            flush=True,
        )
        report["runs"].append(row)
        path.with_suffix(".tmp").write_text(json.dumps(report, indent=2) + "\n")
        del buf, pay, losses, reference, new, jargs, params, state, permutations
    path.with_suffix(".tmp").replace(path)
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("batch", type=int)
    a = p.parse_args()
    run(a.model, a.dest, a.batch)
