"""Paired CUDA vs native JAX learner timing with identical dense inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from work import Work
from online import jax_learner, sha, array
from ppo import torch
from train import check_grad, snapshot
from measure import Clock


def run(a):
    w = Work(a.model, a.out, a.n)
    modes = a.modes
    assert (
        modes[0] == "baseline"
        and "full" in modes
        and "jax" in modes
        and len(set(modes)) == len(modes)
    )
    learners = {key: w.learner(key) for key in modes if key != "jax"}
    info = w.info
    info.update(
        modes=modes,
        repeat=a.repeat,
        autograd=check_grad(learners["full"], w.net, w.buf),
    )
    init, update = jax_learner(w.forward, chunk_verify=True)
    inputs = jax.block_until_ready(
        (
            w.params,
            init(w.params),
            *[
                jax.dlpack.from_dlpack(x)
                for x in (w.buf, w.pay.contiguous(), w.dealer, w.perms.int())
            ],
        )
    )
    report = dict(info=info, trials=[])
    path = a.out / f"learner-{a.n}-{info['job']}.json"
    reference = None
    for i in range(a.repeat + 1):
        shift = i % len(modes)
        row = {}
        for key in modes[shift:] + modes[:shift]:
            if key != "jax":
                learner = learners[key]
                learner.reset(w.net)
                clock = Clock()
            torch.cuda.synchronize()
            start = perf_counter()
            if key == "jax":
                new, loss, err, size = jax.block_until_ready(update(*inputs))
            else:
                clock.mark()
                loss, err, size = learner.update(
                    w.buf, w.pay, w.dealer, w.perms, clock.mark
                )
                clock.mark()
                torch.cuda.synchronize()
            sec = perf_counter() - start
            ls = array(loss)
            if key == "jax":
                post = snapshot(new, w.net)
            else:
                post = np.concatenate(
                    [array(p).ravel() for p in learner.model.parameters()]
                )
                assert int(learner.fast.coeff[0]) == len(ls)
            assert len(ls) == 2 * ((w.count + 8191) // 8192) and int(size) == w.count
            assert (
                np.isfinite(ls).all() and np.isfinite(post).all() and float(err) < 1e-4
            )
            if reference is None:
                reference = post.copy(), ls.copy()
            delta = post - reference[0]
            diff = np.abs(ls - reference[1])
            assert diff[0] < 1e-4
            r = dict(
                seconds=sec,
                loss=sha(ls),
                post=sha(post),
                count=int(size),
                adam_steps=len(ls),
                drift=float(err),
                loss0_error=float(diff[0]),
                max_loss_error=float(diff.max()),
                max_weight_error=float(np.abs(delta).max()),
                param_rmse=float(np.sqrt((delta * delta).mean())),
                phases={} if key == "jax" else clock.times(),
            )
            row[key] = r
            print(
                a.n,
                i,
                key,
                round(sec, 5),
                r["max_weight_error"],
                r["param_rmse"],
                r["post"][:12],
                [round(v, 4) for v in r["phases"].values()],
                flush=True,
            )
            if i > 0:
                assert r["post"] == report["trials"][0][key]["post"]
        report["trials"].append(row)
        path.with_suffix(".tmp").write_text(json.dumps(report, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("n", type=int)
    p.add_argument(
        "--modes", nargs="+", default=["baseline", "attention", "ffn", "full", "jax"]
    )
    p.add_argument("--repeat", type=int, default=5)
    run(p.parse_args())
