"""Check fused gradients, clipping, Adam carry and failure handling on CUDA."""

import json
import os
from copy import deepcopy
from pathlib import Path
import sys
from ppo import torch
from train_pair import settings
from policy import from_bc, weights
from mahjong.rl.mlp_ppo import GraphPPO, MB, minibatch, predict


def check(folder, dest):
    result = settings(512, 2)
    torch.manual_seed(27212)
    start = from_bc(folder, 2)
    model = deepcopy(start)
    learner = GraphPPO(model, MB)
    fast = learner.fast
    assert weights(model) == weights(start)
    results = []
    for n in (1, 17, 255, 256, 8191, 8192):
        learner.reset(start)
        ref = deepcopy(start)
        data = torch.randn((n, 128), device="cuda")
        a = torch.arange(n, device="cuda") % 87
        mask = torch.rand((n, 87), device="cuda") > 0.85
        mask[::11] = False
        mask[1::11] = True
        mask.scatter_(1, a[:, None], True)
        data[:, 37:124] = mask
        data[:, 124] = 0
        data[:, 125] = a
        x = data[:, :124]
        with torch.no_grad():
            lp, v = predict(ref, x)
            # Inside and outside both policy/value clipping intervals.
            data[:, 126] = lp.gather(1, a[:, None]).flatten() + torch.linspace(
                -0.7, 0.7, n, device="cuda"
            )
            data[:, 127] = v + torch.linspace(-0.6, 0.6, n, device="cuda")
        target = torch.randn(n, device="cuda") * 2
        adv = torch.randn(n, device="cuda") * 3
        ids = torch.randperm(n, device="cuda")
        opt = torch.optim.Adam(ref.parameters(), lr=0.0003, fused=True)
        expected = minibatch(ref, data[ids], adv[ids], target[ids])
        expected.backward()
        deriv = torch.cat([p.grad.flatten() for p in ref.parameters()])
        norm = float(torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.5))
        opt.step()
        actual = fast.step(data, adv, target, ids)
        delta = (deriv - fast.grad).abs()
        rel = delta.norm() / deriv.norm().clamp_min(1.0e-9)
        after = torch.cat([p.detach().flatten() for p in ref.parameters()])
        record = dict(
            n=n,
            loss_abs=float((actual - expected.detach()).abs()),
            gradient_max=float(delta.max()),
            gradient_relative=float(rel),
            before_clip=norm,
            weight_max=float((fast.vec - after).abs().max()),
            scale=float(fast.coeff[1]),
        )
        print(record, flush=True)
        assert record["loss_abs"] < 2e-5 and record["gradient_relative"] < 2e-5
        assert record["weight_max"] < 1e-4
        assert abs(record["scale"] - min(1.0, 0.5 / (norm + 1e-6))) < 2e-5
        results.append(record)
    # Identical gradients for 64 successive Adam steps isolate the optimizer from
    # small floating-point differences in the layer reductions.
    learner.reset(start)
    ref = deepcopy(start)
    opt = torch.optim.Adam(ref.parameters(), lr=0.0003, fused=True)
    loss = torch.zeros((), device="cuda")
    for i in range(64):
        fast.grad.normal_(std=0.05 if i % 2 == 0 else 0.0001)
        for p, g in zip(ref.parameters(), fast.derivs):
            p.grad = g.clone()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.5)
        opt.step()
        fast.apply(loss)
    after = torch.cat([p.detach().flatten() for p in ref.parameters()])
    result["adam_max"] = float((fast.vec - after).abs().max())
    print("adam", result["adam_max"], flush=True)
    assert result["adam_max"] < 5e-6 and int(fast.coeff[0]) == 64
    saved = [v.clone() for v in (fast.vec, fast.mean, fast.square)]
    fast.grad[1] = torch.inf
    fast.apply(loss)
    assert float(fast.coeff[4]) == 1.0
    fast.grad.zero_()
    fast.apply(loss)
    assert int(fast.coeff[0]) == 64
    for a, b in zip(saved, (fast.vec, fast.mean, fast.square)):
        assert torch.equal(a, b)
    learner.reset(start)
    assert not fast.coeff.any()
    tiny = data[:16].clone()
    tiny[:, 126] += 3.0
    failed = False
    try:
        learner.update(
            tiny[None],
            torch.full((16, 4), 25000, device="cuda", dtype=torch.int32),
            torch.zeros(16, device="cuda", dtype=torch.int32),
            torch.arange(16, device="cuda").repeat(2, 1),
        )
    except ValueError as e:
        failed = "stale" in str(e)
    assert failed and weights(start) == weights(model) and int(fast.coeff[0]) == 0
    result.update(nonfinite_skipped=True, stale_rejected=True, cases=results)
    (dest / ("checks-" + os.environ["SLURM_JOB_ID"] + ".json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    check(Path(sys.argv[1]), Path(sys.argv[2]))
