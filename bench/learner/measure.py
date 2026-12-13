"""Paired learner timing, from dense on-policy buffers to synchronized updated weights."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import jax
import numpy as np
from ppo import learn, torch
from online import array, sha, jax_learner
from native_update import params_of
from policy import from_bc, weights
from train_pair import settings
from mahjong.rl.cuda_discard import CudaDiscard


class Clock:
    def __init__(self):
        self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        self.n = 0

    def mark(self):
        self.ev[self.n].record()
        self.n += 1

    def times(self):
        assert self.n == 5
        return dict(
            zip(
                ("compact", "gae", "verify", "train"),
                [self.ev[i].elapsed_time(self.ev[i + 1]) * 1e-3 for i in range(4)],
            )
        )


class Work:
    def __init__(self, args):
        n = args.batch
        self.info = settings(n, 2)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            data = torch.load(
                args.dest / f"data-{n}-{args.seed}.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        self.data = data["info"]
        self.count = self.data["steps"]
        self.model = from_bc(args.model, 2)
        assert weights(self.model) == self.data["initial"]
        self.buf, self.pay, self.dealer = [
            data[k].cuda() for k in ("buf", "pay", "dealer")
        ]
        assert self.buf.shape == (self.data["ticks"], n, 128)
        rng = torch.Generator(device="cuda").manual_seed(args.seed)
        self.perms = torch.stack(
            [torch.randperm(self.count, device="cuda", generator=rng) for _ in range(2)]
        )
        self.info.update(work=self.data, perm=sha(array(self.perms)), seed=args.seed)
        self.arena = SimpleNamespace(
            n=n, encoder=CudaDiscard(), stream=torch.cuda.current_stream()
        )
        self.learners = {}

    def prepare(self, name):
        if name == "jax":
            init, self.jupdate = jax_learner()
            p = params_of(self.model)
            self.jinput = jax.block_until_ready(
                (
                    p,
                    init(p),
                    *[
                        jax.dlpack.from_dlpack(t)
                        for t in (
                            self.buf,
                            self.pay.contiguous(),
                            self.dealer,
                            self.perms.int(),
                        )
                    ],
                )
            )
        elif name != "eager":
            from mahjong.rl.mlp_ppo import GraphPPO

            self.learners[name] = GraphPPO(deepcopy(self.model), self.count, mode=name)

    def run(self, name):
        clock = Clock()
        if name == "eager":
            net = deepcopy(self.model)
            opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)
        elif name != "jax":
            fast = self.learners[name]
            fast.reset(self.model)
            net = fast.model
        torch.cuda.synchronize()
        start = time.perf_counter()
        if name == "jax":
            new, loss, drift, size = jax.block_until_ready(self.jupdate(*self.jinput))
        else:
            clock.mark()
            if name == "eager":
                ts, lane = torch.where(self.buf[:, :, 37:124].sum(2) > 0)
                b = self.buf[ts, lane]
                clock.mark()
                loss, drift = learn(
                    net,
                    opt,
                    b,
                    lane,
                    self.pay,
                    self.arena,
                    self.dealer,
                    0,
                    permutations=self.perms,
                    mark=clock.mark,
                )
                size = len(b)
            else:
                loss, drift, size = fast.update(
                    self.buf, self.pay, self.dealer, self.perms, clock.mark
                )
            clock.mark()
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if name != "jax":
            new = [(net[i].weight, net[i].bias) for i in (0, 2, 4)]
        post = np.concatenate([array(v).reshape(-1) for layer in new for v in layer])
        losses = array(loss)
        assert int(size) == self.count and len(losses) == 2 * (
            (self.count + 8191) // 8192
        )
        assert (
            np.isfinite(losses).all()
            and np.isfinite(post).all()
            and float(drift) < 1e-4
        )
        report = dict(
            seconds=elapsed,
            post=sha(post),
            loss=sha(losses),
            drift=float(drift),
            updates=len(losses),
            phases=clock.times() if name != "jax" else {},
        )
        return post, losses, report


def main():
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("batch", type=int)
    p.add_argument("--seed", type=int, default=79231)
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--modes", nargs="+", default=["eager", "graph", "fused", "jax"])
    args = p.parse_args()
    assert args.modes[0] == "eager" and args.repeat > 0
    label = args.dest / f"learn-{args.batch}-{os.environ['SLURM_JOB_ID']}"
    work = Work(args)
    summary = dict(info=work.info, runs=[])
    for name in args.modes:
        work.prepare(name)
    for trial in range(-1, args.repeat):
        rows = {}
        i = (trial + 1) % len(args.modes)
        for name in args.modes[i:] + args.modes[:i]:
            post, loss, r = work.run(name)
            if trial == -1 and name == "eager":
                ref = post, loss
            r.update(
                first_loss_error=abs(float(loss[0]) - float(ref[1][0])),
                loss_max_error=float(np.max(np.abs(loss - ref[1]))),
                weight_max_error=float(np.max(np.abs(post - ref[0]))),
                weight_rmse=float(np.sqrt(np.mean(np.square(post - ref[0])))),
            )
            assert r["first_loss_error"] < 1e-4
            rows[name] = r
            print(
                args.batch,
                trial,
                name,
                round(r["seconds"] * 1000, 2),
                [round(v * 1000, 2) for v in r["phases"].values()],
                r["weight_max_error"],
                r["loss_max_error"],
                r["post"][:10],
                flush=True,
            )
        summary["runs"].append(rows)
        label.with_suffix(".tmp").write_text(json.dumps(summary, indent=2) + "\n")
    label.with_suffix(".tmp").replace(label.with_suffix(".json"))


if __name__ == "__main__":
    main()
