"""Measure isolated operators on a real PPO minibatch. No parameter updates here."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch
from torch.nn import functional as F
import triton

from controls import SplitScore, split_backward, split_forward
from mahjong.rl.device_ppo import ArenaPPO, config
from mahjong.rl.models import conv_backward as cb, fast_conv as fc, train_head


def sample(m):
    # One complete on-policy rollout. Intercept only the first backward pass,
    # before timing. Use a residual layer from the middle of the 16-block net.
    d = m.collect()
    learner = m.learner
    gen = torch.Generator(device=m.device).manual_seed(m.config.seed)
    a = d["advantages"]
    ids = torch.randperm(len(a), generator=gen, device=m.device)[: learner.m]
    learner._load(d, ids, (a - a.mean()) / a.std(correction=0).clamp_min(1e-8))
    captures = {}

    def record(name, fn, index):
        def wrapped(*args, **kw):
            nonlocal index
            if index == 0:
                captures[name] = tuple(v.detach() if torch.is_tensor(v) else v for v in args)
                captures[name + "_kw"] = kw
            index -= 1
            return fn(*args, **kw)

        return wrapped

    with ExitStack() as stack:
        for owner, key, nth in [
            (fc, "conv", 16),
            (fc, "weight_grad", 16),
            (fc, "input_relu_grad", 17),
            (train_head.Score, "apply", 0),
        ]:
            stack.enter_context(patch.object(owner, key, record(key, getattr(owner, key), nth)))
        result = learner._gradient()
        assert torch.isfinite(result).all()
    assert captures["input_relu_grad_kw"]["skip"] is not None
    assert captures["conv"][-1] is not None
    return captures, learner


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn()
        graph.replay()
        stream.synchronize()
    return graph, result


def flatten(t):
    ts = (t,) if isinstance(t, torch.Tensor) else t
    return torch.cat([x.detach().flatten().float() for x in ts])


def profile(functions):
    # Triton and direct driver launches need not have a CPU parent. Collect
    # device events for one isolated call at a time, outside timed sections.
    counts = {}
    for key, fn in functions.items():
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fn()
            torch.cuda.synchronize()
        counts[key] = [
            e.name[:120] for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
        ]
    return counts


def bench(functions, loops, repeat):
    graphs = {}
    rows = {}
    for arm, fn in functions.items():
        graph, result = capture(fn)
        graphs[arm] = graph, result
        x = flatten(result)
        assert torch.isfinite(x).all()
        if not rows:
            ref = x
        delta = x - ref
        rows[arm] = dict(
            us=[],
            max_abs=float(delta.abs().max()),
            rel_l2=float(delta.norm() / ref.norm().clamp_min(1e-12)),
            unequal=int((x != ref).sum()),
            elements=x.numel(),
        )
    arms = list(functions)
    random.Random(427).shuffle(arms)
    for i in range(repeat):
        for arm in arms:
            graph = graphs[arm][0]
            for _ in range(3):
                graph.replay()
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(loops):
                graph.replay()
            stop.record()
            stop.synchronize()
            rows[arm]["us"].append(1000 * start.elapsed_time(stop) / loops)
        arms = arms[1:] + arms[:1]
    return rows


def groups(c, learner):
    x, w, b, skip = c["conv"]
    f = partial(fc.conv, x, w, b, skip)
    assert w.shape == (64, 3, 64)
    kernel = w.unsqueeze(1).permute(0, 3, 1, 2)
    bias = b.half()

    def cudnn():
        u = F.conv2d(fc.nchw(x), kernel, bias, padding=(0, 1))
        return (u + fc.nchw(skip)).relu().squeeze(2).transpose(1, 2)

    yield (
        "conv",
        dict(
            full=f,
            split_relu=partial(split_forward, x, w, b, skip, relu_only=True),
            split_epilogue=partial(split_forward, x, w, b, skip),
            cudnn=cudnn,
        ),
    )
    inp = c["input_relu_grad"]
    kw = c["input_relu_grad_kw"]
    yield (
        "dx",
        dict(
            full=partial(cb.input_relu_grad, *inp, **kw),
            split_backward=partial(split_backward, *inp, **kw),
        ),
    )
    a, g, k, split = c["weight_grad"]
    assert k == 3

    def cudnn_dw():
        dw = torch.ops.aten.convolution_backward.default(
            fc.nchw(g),
            fc.nchw(a),
            kernel,
            None,
            [1, 1],
            [0, 1],
            [1, 1],
            False,
            [0, 0],
            1,
            [False, True, False],
        )[1]
        return dw.permute(0, 2, 3, 1).reshape_as(w)

    splits = dict(full=partial(cb.weight_grad, a, g, k, split), cudnn=cudnn_dw)
    for s in (256, 512, 1024, 2048):
        if s != split:
            splits["split_" + str(s)] = partial(cb.weight_grad, a, g, k, s)
    yield "dw", splits
    context, choices, weight, vec, offset, save = c["apply"]
    assert save

    def eager():
        joint = torch.tanh(context[:, None, :] + F.linear(choices, weight))
        return F.linear(joint, vec, offset).squeeze(-1)

    yield (
        "score",
        dict(
            full=partial(train_head.Score.apply, *c["apply"]),
            split_score=partial(SplitScore.apply, *c["apply"]),
            torch=eager,
        ),
    )
    frames, cache = learner.batch["frames"], learner.batch["cache"]
    yield (
        "decode",
        dict(
            full=partial(learner.encoder.expand, frames, learner.width, cache),
            no_cache=partial(learner.encoder.expand, frames, learner.width),
        ),
    )
    yield "cache_build", dict(full=partial(learner.encoder.cache_lookahead, frames))


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=9)
    p.add_argument("--loops", type=int, default=80)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if not __debug__ or min(args.loops, args.repeat) < 1:
        p.error("invalid timing settings")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        loops=args.loops,
        repeat=args.repeat,
        seed=92013,
        measurements=[],
    )
    for n in (1024, 7168):
        with ArenaPPO(
            config(512, n, blocks=16, seed=report["seed"]),
            limit=2048,
            chunk=64,
            rules="mahjax_red_4p",
        ) as m:
            c, learner = sample(m)
            row = dict(n=n, split=c["weight_grad"][-1], width=learner.width, groups={})
            report["measurements"].append(row)
            with torch.no_grad():
                ops = dict(groups(c, learner))
                for name, fn in ops.items():
                    results = bench(fn, args.loops, args.repeat)
                    row["groups"][name] = results
                    print(
                        n,
                        name,
                        [
                            (a, round(sorted(v["us"])[len(v["us"]) // 2], 2), v["unequal"])
                            for a, v in results.items()
                        ],
                        flush=True,
                    )
                    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
                if args.profile:
                    row["kernels"] = profile(
                        {g + "/" + k: f for g, fs in ops.items() for k, f in fs.items()}
                    )
            del ops, c, learner
    report["complete"] = True
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
