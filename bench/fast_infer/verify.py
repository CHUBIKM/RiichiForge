"""Paired CUDA-only ablation on the same synthetic holdout as the JAX comparison."""

from pathlib import Path
import argparse
import json
from time import perf_counter

from compare import Captured, make_pair, np, sha, torch
from mahjong.rl.models.fast_inference import PackedPolicy
from mahjong.rl.models.short_ops import ops


def fused_linear(model):
    def forward(x):
        for i in (0, 2):
            layer = model[i]
            x = torch._addmm_activation(layer.bias, x, layer.weight.T)
        return model[4](x)

    return forward


class Separate(PackedPolicy):
    """Same window materialization and GEMMs, separate residual and ReLU."""

    def _conv(self, h, n):
        launch = ops(h.device)
        window = h.new_empty(n * 8, 192)
        for (b1, w1), (b2, w2) in self.blocks:
            launch.call("window8", n, h, window)
            z = torch._addmm_activation(b1, window, w1)
            launch.call("window8", n, z, window)
            delta = torch.addmm(b2, window, w2)
            h.add_(delta.view(n, 512), alpha=0.5).relu_()
        return h


@torch.no_grad()
def measure(root, kind, n, dest, obs):
    info, model, _, _ = make_pair(root / kind, kind, n)
    take = np.random.default_rng(47291).choice(len(obs), 256 * n, replace=False)
    x = obs[take]
    batches = list(torch.as_tensor(x, device="cuda", dtype=torch.float32).split(n))
    info.update(input_sha256=sha(x), calls=len(batches), trials=[])
    times = []
    for i in range(12):
        torch.cuda.synchronize()
        start = perf_counter()
        fast = PackedPolicy(model)
        torch.cuda.synchronize()
        if i > 1:
            times.append(perf_counter() - start)
    info["pack_s"] = times
    models = {
        "original": model,
        "fuse_linear" if kind == "mlp" else "packed": fused_linear(model)
        if kind == "mlp"
        else Separate(model),
        "optimized": fast,
    }
    graphs = {name: Captured(fn, n) for name, fn in models.items()}
    modes = list(graphs)
    info["modes"] = modes
    ref = None
    for trial in range(6):
        row = {}
        for mode in modes[trial % 3 :] + modes[: trial % 3]:
            runner = graphs[mode]
            torch.cuda.synchronize()
            t = perf_counter()
            ys = [runner(h) for h in batches]
            torch.cuda.synchronize()
            row[mode] = perf_counter() - t
            if trial == 0:
                if ref is None:
                    ref = ys
                assert all(z.shape == (n, 88) and z.dtype == torch.float32 for z in ys)
                assert len({z.data_ptr() for z in ys}) == len(ys)
                info[mode + "_error"] = float(
                    torch.stack([(a - b).abs().max() for a, b in zip(ys, ref)]).max()
                )
                assert info[mode + "_error"] < 1e-4
            del ys
        del runner
        ref = None
        info["trials"].append(row)
    print(
        kind,
        n,
        info["optimized_error"],
        {
            k: round(
                float(np.median([r[k] for r in info["trials"][1:]])) * 1e6 / 256, 3
            )
            for k in modes
        },
        flush=True,
    )
    target = dest / kind
    target.mkdir(parents=True, exist_ok=True)
    (target / f"ablation-{n}.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("open"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    obs = np.load(args.root / "x5.npy", mmap_mode="r")
    assert (
        sha(obs)
        == json.loads((args.root / "teacher.json").read_text())["shards"][5]["obs_sha"]
    )
    for kind in ("mlp", "resnet"):
        for n in (512, 4096, 8192):
            measure(args.root, kind, n, args.out, obs)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
