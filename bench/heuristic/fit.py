"""Fit a fresh student from synthetic training folds, reserving one whole fold."""

from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import torch
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.cuda_arena import CudaArena
from policy import from_bc, network, weights
from clone import load as load_deep
from speed import digest


def student(folder, kind, scale):
    if kind == "mlp":
        return from_bc(folder, scale).eval()
    return load_deep(folder, kind, scale)


def read(root, split):
    meta = json.loads((root / "teacher.json").read_text())
    assert meta["teacher"] in (
        "mahjax.rule_based_player",
        "shanten_ukeire",
        "open_ukeire",
    )
    ids = [i for i, r in enumerate(meta["shards"]) if r["split"] == split]
    assert ids == (list(range(5)) if split == "train" else [5])
    batch = []
    for i in ids:
        d = meta["shards"][i]
        x, y = [np.load(root / f"{key}{i}.npy", mmap_mode="c") for key in "xy"]
        assert digest(x) == d["obs_sha"] and digest(y) == d["labels_sha"]
        assert x.shape == (d["prompts"], 124) and y.shape == (len(x),)
        batch.append((torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()))
    return [torch.cat(v) for v in zip(*batch)]


@torch.no_grad()
def pilot(dest, kind, *, n=512, seed=691994, scales=(1.0, 1.5, 2.0, 3.0, 4.0)):
    # Reuse the same independent walls and Gumbels for all pilot candidates.
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    red = torch.tensor([4, 13, 22], device="cuda")
    idx = torch.arange(87, device="cuda")
    noise = torch.empty((2560, n, 87), device="cuda").exponential_().log_().neg_()
    rows = []
    with CudaArena(n, rules="mahjax_red_4p") as arena:
        for scale in scales:
            model = student(dest, kind, scale)
            arena.reset(seed + 1, policy=False)
            actions = []
            for t in range(len(noise)):
                f = arena.frames
                hand = f[:, :34] & 7
                aka = (f[:, red] >> 24) & 7
                hand[:, red] -= aka
                mask = (f[:, 91 + (idx >> 5)] >> (idx % 32)) & 1
                h = torch.cat((hand, aka, mask), 1).float()
                z = model(h)[:, :87].masked_fill(mask == 0, -torch.inf)
                sampled = (z + noise[t]).argmax(-1)
                actions.append(torch.where(mask.any(1), sampled, 87))
                arena.step_ids(sampled)
                if t % 32 == 31 and arena.stats()[:, 1].all().item():
                    break
            stats = arena.stats()
            assert not stats[:, 0].any() and stats[:, 1].all()
            hist = stats[:, 18:28].sum(0).tolist()
            row = dict(
                scale=scale,
                wins=sum(hist[1:3]) / sum(hist),
                hist=hist,
                initial=weights(model),
            )
            counts = torch.bincount(torch.cat(actions), minlength=88)[:87].tolist()
            assert sum(counts) == int(stats[:, 2].sum())
            row["calls"] = dict(
                chi=sum(counts[78:84]), pon=sum(counts[75:77]), kan=counts[77]
            )
            print("pilot", kind, row, flush=True)
            rows.append(row)
    return rows


def main(root, kind, *, fp32_mlp=False):
    if fp32_mlp and kind != "mlp":
        raise ValueError("fp32_mlp requires an MLP student")
    folder = root / kind
    folder.mkdir(exist_ok=False)
    seed = 72613 if kind == "mlp" else 93825
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = not fp32_mlp
    if fp32_mlp:
        torch.backends.cudnn.allow_tf32 = False
    deep = kind != "mlp"
    teacher = json.loads((root / "teacher.json").read_text())["teacher"]
    epochs = 5 if deep else 8
    if teacher in ("shanten_ukeire", "open_ukeire"):
        epochs = {"mlp": 16, "resnet": 10, "transformer": 6}[kind]
    lr = 0.001 if deep else 0.003
    x, y = read(root, "train")
    valid = (x[:, 37:].sum(1) > 1).nonzero().flatten()
    net = (TilePolicy(kind) if deep else network()).cuda()
    head = net.head if deep else net[-1]
    with torch.no_grad():
        head.weight[-1].zero_()
        head.bias[-1].zero_()
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    info = dict(
        kind=kind,
        teacher=teacher,
        seed=seed,
        job=os.getenv("SLURM_JOB_ID"),
        source=digest(
            np.frombuffer((root / "teacher.json").read_bytes(), dtype=np.uint8)
        ),
        random_init=weights(net),
        prompts=len(valid),
        params=sum(p.numel() for p in net.parameters()),
        lr=lr,
        precision="bf16" if deep else ("fp32" if fp32_mlp else "tf32"),
        epochs=[],
    )
    print(info)
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = lr if epoch < epochs - 2 else lr * 0.25
        totals = torch.zeros(2, dtype=torch.float64, device="cuda")
        start = time.perf_counter()
        for ids in valid[torch.randperm(len(valid), device="cuda")].split(8192):
            h = x.index_select(0, ids).float()
            target = y[ids].long()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=deep):
                z = net(h)[:, :87].float().masked_fill(h[:, 37:] == 0, -torch.inf)
                loss = torch.nn.functional.cross_entropy(z, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if deep:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            totals[0] += loss.detach() * len(ids)
            totals[1] += (z.detach().argmax(1) == target).sum()
        nll, acc = (totals / len(valid)).tolist()
        assert np.isfinite(nll)
        row = dict(nll=nll, accuracy=acc, seconds=time.perf_counter() - start)
        info["epochs"].append(row)
        print(epoch + 1, row, flush=True)
    torch.save(net.state_dict(), folder / "bc.pt")
    info["post"] = weights(net)
    del x, y, net, opt
    info["pilot"] = pilot(folder, kind)
    chosen = min(info["pilot"], key=lambda r: abs(r["wins"] - 0.84))
    info["selected"] = chosen["scale"]
    model = student(folder, kind, info["selected"])
    x, y = read(root, "eval")
    counters = torch.zeros(3, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        for h, label in zip(x.split(8192), y.split(8192)):
            keep = h[:, 37:].sum(1) > 1
            logit = model(h.float())[:, :87].masked_fill(h[:, 37:] == 0, -torch.inf)
            loss = torch.nn.functional.cross_entropy(
                logit, label.long(), reduction="none"
            )
            counters[0] += keep.sum()
            counters[1] += ((logit.argmax(1) == label) & keep).sum()
            counters[2] += (loss * keep).sum()
    n, a, loss = counters.tolist()
    info["eval"] = dict(choices=int(n), accuracy=a / n, nll=loss / n)
    print("selected", chosen, info["eval"])
    (folder / "bc.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
