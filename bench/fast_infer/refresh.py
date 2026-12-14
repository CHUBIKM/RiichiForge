"""Check in-place snapshots across real gradient updates and CUDA Graph replays."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from compare import make_pair, torch, np, weights
from mahjong.rl.models.fast_inference import PackedPolicy


def check(root, kind):
    n = 512
    info, net, _, _ = make_pair(root / kind, kind, n)
    obs = torch.as_tensor(
        np.load(root / "x0.npy", mmap_mode="c")[:n], device="cuda", dtype=torch.float32
    )
    packed = PackedPolicy(net)
    captured = packed.capture(n)
    ptrs = [v.data_ptr() for layer in packed._layers() for v in layer]
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)
    try:
        captured(obs[:1])
        raise AssertionError("broadcasting unexpectedly accepted")
    except ValueError:
        pass
    previous = captured(obs)
    measurements = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        pred = net(obs)
        loss = pred.square().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            assert torch.equal(captured(obs), previous)
            torch.cuda.synchronize()
            start = perf_counter()
            packed.refresh_(net)
            torch.cuda.synchronize()
            sec = perf_counter() - start
            now = captured(obs)
            expected = net(obs)
            error = float((expected - now).abs().max())
            assert error < 1e-4 and not torch.equal(now, previous)
            assert ptrs == [v.data_ptr() for layer in packed._layers() for v in layer]
            measurements.append(
                dict(step=step + 1, post=weights(net), error=error, refresh_s=sec)
            )
            previous = now
    info["updates"] = measurements
    print(kind, measurements, flush=True)
    return info


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    # The refresh smoke test uses eager convolution backward, unlike timed PPO.
    # Avoid nondeterministic filter reductions when comparing independent runs.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("open"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    data = {k: check(args.root, k) for k in ("mlp", "resnet")}
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "refresh.json").write_text(json.dumps(data, indent=2) + "\n")
