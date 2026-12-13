"""Same-input CUDA ablation for eight-token kernels. No compilation in timing."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from bridge import setup, Captured
from online import collect_torch, array, sha
from ppo import CudaGames, JaxGames, torch
from train import check_grad, reference_tape
from mahjong.rl.mlp_ppo import GraphPPO, MB


def compare(model, x):
    base = deepcopy(model)
    alt = deepcopy(model).specialize()
    g = torch.randn((len(x), 88), device="cuda")

    def gates(m):
        out = []
        hooks = []

        def record(layer, inputs, value):
            out.append(value.detach())

        if m.kind == "transformer":
            hooks = [b.up.register_forward_hook(record) for b in m.blocks]
        return out, hooks

    left, hooks = gates(base)
    right, extra = gates(alt)
    y = base(x)
    z = alt(x)
    for h in hooks + extra:
        h.remove()
    y.backward(g)
    z.backward(g)

    def grad(m):
        return torch.cat([p.grad.flatten() for p in m.parameters()])

    ref = grad(base)
    row = dict(
        n=len(x),
        out=float((y.detach() - z.detach()).abs().max()),
        relative_grad=float((grad(alt) - ref).norm() / ref.norm()),
    )
    if left:
        changed = [(v > 0) != (w > 0) for v, w in zip(left, right)]
        row["relu_changes"] = sum(int(r.sum()) for r in changed)
        row["preact_max"] = max(float((a - b).abs().max()) for a, b in zip(left, right))
        # Recompute PyTorch derivatives at the same ReLU branch. Only for
        # diagnosis, never applied to the timed policies.
        if row["relu_changes"]:
            ctrl = deepcopy(model)

            def align(value):
                def align_layer(layer, inputs, out):
                    return (out - out.detach()) + value

                return align_layer

            for block, value in zip(ctrl.blocks, right):
                block.up.register_forward_hook(align(value))
            ctrl(x).backward(g)
            row["matched_gate_gradient"] = float(
                (grad(alt) - grad(ctrl)).norm() / ref.norm()
            )
    print("compare", row, flush=True)
    assert row["out"] < 1e-4
    assert row["relative_grad"] < 1.0e-4
    return row


@torch.no_grad()
def forward_time(net, x):
    call = Captured(net, len(x))
    # Warm the graph and alternate paired samples in the caller.
    call(x)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(128):
        call(x)
    torch.cuda.synchronize()
    return perf_counter() - start


def run(a):
    n = a.n
    info, model, params, forward = setup(a.dest, a.kind, n)
    seed = 79231
    cg, jg = CudaGames(n), JaxGames()
    start = jg.start(seed, n)
    first = cg.start(seed, jg)
    assert torch.equal(start, first)
    torch.manual_seed(seed)
    noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    buf, pay, ok = collect_torch(cg, first, Captured(model, n), noise, True)
    assert bool(ok)
    size = int((buf[:, :, 37:124].sum(2) > 0).sum())
    rng = torch.Generator(device="cuda").manual_seed(seed)
    perms = torch.stack(
        [torch.randperm(size, device="cuda", generator=rng) for _ in range(2)]
    )
    test = np.load(a.data / "obs.npy", mmap_mode="c")[-MB:]
    x = torch.from_numpy(test).cuda().float()
    info.update(
        steps=size,
        trace=sha(reference_tape(buf)),
        permutation=sha(array(perms)),
        forward_batch=MB,
        forward_calls=128,
        tests=[compare(model, x[:k]) for k in (1, 17, MB)],
        runs=[],
    )
    base = GraphPPO(deepcopy(model), size)
    alt = GraphPPO(deepcopy(model).specialize(), size)
    info["autograd"] = check_grad(alt, model, buf)
    for i in range(6):
        row = {}
        for key, runner in (("standard", base), ("special", alt))[
            :: 1 if i % 2 == 0 else -1
        ]:
            runner.reset(model)
            fwd = forward_time(runner.model, x)
            torch.cuda.synchronize()
            start = perf_counter()
            loss, err, k = runner.update(buf, pay, cg.dealer, perms)
            torch.cuda.synchronize()
            dt = perf_counter() - start
            assert k == size and torch.isfinite(loss).all() and float(err) < 1.0e-4
            assert int(runner.fast.coeff[0]) == len(loss) == 2 * ((size + MB - 1) // MB)
            row[key] = dict(
                forward_s=fwd,
                learn_s=dt,
                first_loss=float(loss[0]),
                max_drift=float(err),
                post=sha(array(runner.fast.vec)),
            )
        delta = base.fast.vec - alt.fast.vec
        row["param_rmse"] = float(delta.square().mean().sqrt())
        row["param_max"] = float(delta.abs().max())
        assert abs(row["special"]["first_loss"] - row["standard"]["first_loss"]) < 1e-4
        print(a.kind, i, row, flush=True)
        info["runs"].append(row)
    (a.dest / "tune.json").write_text(json.dumps(info, indent=2) + "\n")
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("kind")
    p.add_argument("n", type=int)
    run(p.parse_args())
