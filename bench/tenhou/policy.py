"""Shared behavior-cloned actor-critic, initialized on a match-level Tenhou split."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from speed import digest, load

BC_SEED = 72613
TRAIN = 80000


def network():
    return nn.Sequential(
        nn.Linear(124, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 88),
    )


def weights(net):
    return digest(
        torch.cat([v.detach().flatten() for v in net.parameters()]).cpu().numpy()
    )


def from_bc(folder, scale, *, device="cuda"):
    # A common exact FP32 grid keeps the first policy identical across matmul implementations.
    model = network()
    model.load_state_dict(
        torch.load(folder / "bc.pt", map_location="cpu", weights_only=True)
    )
    with torch.no_grad():
        for p in model.parameters():
            p.copy_((p * 64).round() / 64)
        model[-1].weight[:87].mul_(scale)
        model[-1].bias[:87].mul_(scale)
    return model.to(device)


def encode(root, folder):
    folder.mkdir(parents=True, exist_ok=False)
    decks, actions, index, expected, stamp = load(root / "data", root / "exact")
    ntrain = int(index[TRAIN, 2])
    x = np.zeros((len(actions), 124), np.uint8)
    func = ct.CDLL(str(Path("xgpu/features.so").resolve())).encode
    func.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 5
    func.restype = ct.c_int
    assert all(a.flags.c_contiguous for a in (index, decks, actions, expected, x))
    rc = func(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        len(index),
        *(a.ctypes.data for a in (index, decks, actions, expected, x)),
    )
    assert not rc
    # Re-pack the masks and check against the independently validated prompt stream.
    start = 0
    parts = sorted((root / "data").glob("part-*.npz"))
    hands = wins = 0
    for path in parts:
        with np.load(root / "exact" / ("trace-" + path.name)) as saved:
            steps = saved["steps"]
        sub = x[start : start + len(steps), 37:]
        np.testing.assert_array_equal(
            np.packbits(sub, axis=1, bitorder="little"),
            steps.view(np.uint8).reshape(-1, 16)[:, :11],
        )
        start += len(steps)
    assert start == len(actions)
    meta = np.concatenate([np.load(p)["meta"] for p in parts])
    test = meta[index[TRAIN, 0] :]
    hands, wins = len(test), int((test[:, 12] < 3).sum())
    for key, arr in (
        ("obs", x),
        ("actions", actions),
        ("index", index),
        ("expected", expected),
    ):
        np.save(folder / (key + ".npy"), arr)
    info = dict(
        seed=BC_SEED,
        source=stamp,
        train_games=TRAIN,
        train_rows=ntrain,
        test_games=len(index) - TRAIN,
        test_rows=len(actions) - ntrain,
        test_hands=hands,
        test_wins=wins,
        heldout_obs=digest(x[ntrain:]),
        train_obs=digest(x[:ntrain]),
        test_actions=digest(actions[ntrain:]),
        test_start=int(index[TRAIN, 0]),
    )
    print(info, flush=True)
    (folder / "split.json").write_text(json.dumps(info, indent=2) + "\n")


def clone(folder, epochs):
    torch.manual_seed(BC_SEED)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    split = json.loads((folder / "split.json").read_text())
    n = split["train_rows"]
    x = torch.from_numpy(np.load(folder / "obs.npy", mmap_mode="c")[:n]).cuda()
    y = torch.from_numpy(np.load(folder / "actions.npy")[:n]).cuda()
    valid = (x[:, 37:].sum(1) > 1).nonzero().flatten()
    net = network().cuda()
    # The value head begins at zero. Only PPO receives returns.
    with torch.no_grad():
        net[-1].weight[-1].zero_()
        net[-1].bias[-1].zero_()
    opt = torch.optim.Adam(net.parameters(), lr=0.003, fused=True)
    report = dict(
        seed=BC_SEED,
        epochs=[],
        training_prompts=len(valid),
        weights=sum(p.numel() for p in net.parameters()),
    )
    for epoch in range(epochs):
        t = time.perf_counter()
        opt.param_groups[0]["lr"] = 0.003 if epoch < epochs - 2 else 0.0006
        perm = valid[torch.randperm(len(valid), device="cuda")]
        totals = torch.zeros(2, device="cuda", dtype=torch.float64)
        for ids in perm.split(8192):
            h = x.index_select(0, ids).float()
            label = y[ids].long()
            logits = net(h)[:, :87].masked_fill(h[:, 37:] == 0, -torch.inf)
            loss = nn.functional.cross_entropy(logits, label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            totals[0] += loss.detach() * len(ids)
            totals[1] += (logits.detach().argmax(1) == label).sum()
        loss, accuracy = (totals / len(valid)).tolist()
        assert np.isfinite(loss)
        row = dict(
            epoch=epoch + 1,
            mean_nll=loss,
            accuracy=accuracy,
            seconds=time.perf_counter() - t,
        )
        report["epochs"].append(row)
        print(row, flush=True)
        torch.save(net.state_dict(), folder / "temp.pt")
        (folder / "temp.pt").replace(folder / "bc.pt")
        report["post"] = weights(net)
        (folder / "bc.json").write_text(json.dumps(report, indent=2) + "\n")


def pilot(folder):
    from mahjong.rl.cuda_arena import CudaArena

    # Diagnostic only. Use fresh walls and new Gumbels, no expert actions.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    n = 512
    offsets = torch.tensor([4, 13, 22], device="cuda")
    ids = torch.arange(87, device="cuda")
    torch.manual_seed(BC_SEED + 1)
    noise = torch.empty((2304, n, 87), device="cuda").exponential_().log_().neg_()
    results = []
    with CudaArena(n, rules="mahjax_red_4p") as a, torch.no_grad():
        for scale in (1, 2, 4, 8, 16):
            net = from_bc(folder, scale)
            a.reset(61217, policy=False)
            for t in range(len(noise)):
                f = a.frames
                hand = f[:, :34] & 7
                red = (f[:, offsets] >> 24) & 7
                hand[:, offsets] -= red
                mask = (f[:, 91 + (ids >> 5)] >> (ids % 32)) & 1
                x = torch.cat((hand, red, mask), 1).float()
                z = net(x)[:, :87].masked_fill(mask == 0, -torch.inf)
                a.step_ids((z + noise[t]).argmax(-1))
                if t % 32 == 31 and a.stats()[:, 1].all().item():
                    break
            stats = a.stats()
            assert not stats[:, 0].any() and stats[:, 1].all()
            hist = stats[:, 18:28].sum(0).tolist()
            results.append(
                dict(
                    scale=scale,
                    rate=(hist[1] + hist[2]) / sum(hist),
                    hist=hist,
                    seed=61217,
                    batch=n,
                )
            )
            print(results[-1], flush=True)
    (folder / "pilot.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["encode", "clone", "pilot"])
    p.add_argument("folder", type=Path)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--epochs", type=int, default=8)
    args = p.parse_args()
    if args.mode == "encode":
        encode(args.root, args.folder)
    elif args.mode == "clone":
        clone(args.folder, args.epochs)
    else:
        pilot(args.folder)
