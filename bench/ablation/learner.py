"""Diagnostic replay of a real fixed-width PPO gradient graph and gated Adam.

Use a separate process. Only the priming update is used for the next rollout.
Later minibatch updates exist solely for measuring phase times and are discarded.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from mahjong.rl.device_ppo import ArenaPPO, config


def breakdown(learner):
    # Profile a *single* captured backward workload. Keep instrumentation
    # out of all paired timers. Do not conflate GPU time with elapsed time.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        learner.train_graph.replay()
        torch.cuda.synchronize()
    duration = Counter()
    counts = Counter()
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name.split("(", 1)[0]
        key = next(
            (
                k
                for k in (
                    "_input_grad",
                    "_weight_grad",
                    "_reduce_grad",
                    "_relu_bias",
                    "_conv",
                    "_score",
                    "_backward",
                    "unpack_frames",
                    "tile_features",
                )
                if name.startswith(k)
            ),
            None,
        )
        if key is None:
            key = (
                "library_gemm"
                if any(k in name.lower() for k in ["gemm", "cutlass", "matmul"])
                else "other"
            )
        counts[key] += 1
        duration[key] += float(e.device_time_total)
    return dict(counts=dict(counts), kernel_us=dict(duration))


def probe(n, steps):
    with ArenaPPO(
        config(512, n, blocks=16, seed=92013), limit=2048, chunk=64, rules="mahjax_red_4p"
    ) as m:
        m.collect()
        warm = m.update()
        assert not warm["early_stop_kl"]
        d = m.collect()
        learner = m.learner
        assert learner.train_graph and learner.verify_graph and learner.step_graph
        a = d["advantages"]
        norm = (a - a.mean()) / a.std(correction=0).clamp_min(1.0e-8)
        # Use distinct first-epoch minibatches from an on-policy rollout.
        idx = torch.randperm(len(a), generator=m.rng, device=m.device)
        assert n * steps <= len(a)
        m.trainer.model.train()
        learner._load(d, idx[:n], norm)
        learner.verify_graph.replay()
        drift = float(learner.drift)
        assert drift < 1.0e-4
        prof = breakdown(learner)
        stamps = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(steps)]
        # Initialize event handles before measuring. No host waits inside the loop.
        for row in stamps:
            for e in row:
                e.record()
        learner.gate.zero_()
        torch.cuda.synchronize()
        for i, (a, b, c, e) in enumerate(stamps):
            a.record()
            learner._load(d, idx[i * n : (i + 1) * n], norm)
            b.record()
            learner.train_graph.replay()
            c.record()
            learner.step_graph.replay()
            e.record()
        torch.cuda.synchronize()
        assert torch.isfinite(learner.values).all()

        def us(i):
            return [1000 * r[i].elapsed_time(r[i + 1]) for r in stamps]

        return dict(
            n=n,
            seed=92013,
            rows=len(idx),
            drift=drift,
            profiler=prof,
            gather_us=us(0),
            gradient_us=us(1),
            adam_us=us(2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions required")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = dict(gpu=torch.cuda.get_device_name(), measurements=[])
    for n in (1024, 7168):
        row = probe(n, 48)
        out["measurements"].append(row)
        print(n, row["profiler"], flush=True)
        args.out.write_text(json.dumps(out, indent=2, allow_nan=False))
