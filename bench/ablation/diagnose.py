"""Locate FP16 rounding changes on identical layer inputs without timing hooks."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from controls import change, split_forward
from mahjong.rl.device_ppo import ArenaPPO, config
from mahjong.rl.models import fast_conv
from ppo import state_tensors, digest, restore
from rules import sources


def compare(a, b):
    diff = a.float() - b.float()
    return dict(
        different=int((a != b).sum()),
        count=a.numel(),
        max_abs=float(diff.abs().max()),
        rel_l2=float(diff.norm() / a.float().norm().clamp_min(1e-15)),
    )


def probe(out):
    with sources("full"):
        m = ArenaPPO(
            config(512, 1024, blocks=16, seed=92013), limit=2048, chunk=64, rules="mahjax_red_4p"
        )
    with m:
        m.collect()
        m.update()
        snapshot = [x.clone() for x in state_tensors(m)]
        restore(m, snapshot, 95500)
        d = m.collect()
        m.plan.refresh()
        m.trainer.model.train()
        learner = m.learner
        adv = d["advantages"]
        norm = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8)
        order = torch.randperm(len(adv), device=m.device, generator=m.rng)
        record = dict(
            initial=digest(state_tensors(m)),
            trace=digest(d[key] for key in ("actions", "old_log_prob", "old_value", "stats")),
            batches=[],
        )
        for count in range(16):
            learner._load(d, order[count * 1024 : (count + 1) * 1024], norm)
            activations = []

            def checked(x, w, b, skip=None):
                y = original(x, w, b, skip)
                alt = split_forward(x, w, b, skip)
                control = split_forward(x, w, b, skip, relu_only=True)
                diag = compare(y, alt)
                if diag["different"]:
                    diag["gate_changed"] = int(((y > 0) != (alt > 0)).sum())
                activations.append(
                    dict(
                        layer=len(activations),
                        skip=skip is not None,
                        separate=diag,
                        relu_only=int((control != y).sum()),
                    )
                )
                return y

            def gradients():
                values = learner._gradient()
                grads = torch.cat([p.grad.flatten() for p in learner.params if p.grad is not None])
                return values.detach(), grads.detach()

            original = fast_conv.conv
            with patch.object(fast_conv, "conv", checked):
                vals, ref = gradients()
            with change("split_forward"):
                other, alt = gradients()
            vals2, ref2 = gradients()
            assert len(activations) == 33 and torch.equal(vals, vals2) and torch.equal(ref, ref2)
            assert all(x["relu_only"] == 0 for x in activations)
            different = [x for x in activations if x["separate"]["different"]]
            row = dict(
                index=count,
                loss_diff=abs(float(vals[0]) - float(other[0])),
                gradient=compare(ref, alt),
                different_layers=different,
                checked_layers=len(activations),
            )
            print(count, row["gradient"], len(different), different[:1], flush=True)
            record["batches"].append(row)
            # Only the reference gradients advance the diagnostic trajectory.
            m.trainer.optimizer.step()
        out.write_text(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    probe(args.out)
