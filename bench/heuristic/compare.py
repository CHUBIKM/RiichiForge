"""Measure inference, paired online PPO, and identical-buffer PPO without game logs."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import optax
from bridge import Captured, implementation, parameters
from fit import student, weights
from online import array, forward, sha, torch
from train import run
from train_pair import settings


def mlp_forward(params, x):
    return forward([(params[f"{i}.weight"], params[f"{i}.bias"]) for i in (0, 2, 4)], x)


def make_pair(folder, kind, n):
    meta = json.loads((folder / "bc.json").read_text())
    source = (folder.parent / "teacher.json").read_bytes()
    assert meta["kind"] == kind and meta["source"] == hashlib.sha256(source).hexdigest()
    choice = min(meta["pilot"], key=lambda r: abs(r["wins"] - 0.84))
    assert choice["scale"] == meta["selected"]
    info = settings(n, choice["scale"])
    torch.backends.cudnn.allow_tf32 = False
    net = student(folder, kind, info["scale"])
    assert weights(net) == choice["initial"]
    info.update(
        kind=kind,
        initial=weights(net),
        params=meta["params"],
        source=meta["source"],
        optax=optax.__version__,
        bc=meta["post"],
    )
    return (
        info,
        net,
        parameters(net),
        mlp_forward if kind == "mlp" else implementation(kind),
    )


@torch.no_grad()
def inference(folder, kind, n, dest, *, inference_factory=None):
    info, net, params, fn = make_pair(folder, kind, n)
    if kind == "transformer":
        net = deepcopy(net).fuse_transformer()
    if inference_factory is not None:
        net = inference_factory(net)
        info["inference_impl"] = type(net).__name__
    model = Captured(net, n)
    apply = jax.jit(fn)
    root = folder.parent
    meta = json.loads((root / "teacher.json").read_text())["shards"]
    obs = np.load(root / "x5.npy", mmap_mode="r")
    assert meta[5]["split"] == "eval" and sha(obs) == meta[5]["obs_sha"]
    take = np.random.default_rng(47291).choice(len(obs), 256 * n, replace=False)
    x = obs[take]
    info.update(input_sha256=sha(x), calls=256, trials=[])
    cuda = list(torch.as_tensor(x, device="cuda", dtype=torch.float32).split(n))
    jax_in = [jax.dlpack.from_dlpack(t) for t in cuda]
    calls = dict(
        cuda=lambda: [model(h) for h in cuda],
        jax=lambda: [apply(params, h) for h in jax_in],
    )
    for rep in range(6):
        row = {}
        out = {}
        for k in ("cuda", "jax") if rep % 2 == 0 else ("jax", "cuda"):
            torch.cuda.synchronize()
            start = perf_counter()
            ys = calls[k]()
            if k == "jax":
                jax.block_until_ready(ys)
            else:
                torch.cuda.synchronize()
            row[k] = perf_counter() - start
            if not rep:
                out[k] = np.concatenate([array(y) for y in ys])
            del ys
        if not rep:
            diff = np.abs(out["cuda"] - out["jax"])
            assert diff.shape == (256 * n, 88) and np.isfinite(diff).all()
            info.update(max_error=float(diff.max()), mean_error=float(diff.mean()))
            print("forward max, mean", info["max_error"], info["mean_error"])
            assert info["max_error"] < 1e-4
            del diff, out
        print("forward", n, rep, row)
        info["trials"].append(row)
    dest.write_text(json.dumps(info, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["mlp", "resnet", "transformer"])
    p.add_argument("n", type=int)
    p.add_argument("--mode", choices=["both", "inference", "train"], default="both")
    args = p.parse_args()
    args.dest = args.root / args.kind
    args.seed = 79231
    args.repeat = 5
    args.special = args.kind != "mlp"
    args.norm = args.kind == "transformer"
    if args.mode != "train":
        inference(args.dest, args.kind, args.n, args.dest / f"infer-{args.n}.json")
        torch.cuda.empty_cache()
    if args.mode != "inference":
        run(
            args,
            fused_transformer=args.norm,
            output=args.dest / f"train-{args.n}.json",
            policy_setup=make_pair,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
