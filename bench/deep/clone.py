"""Fit two independent policies on the frozen training split. No held-out actions."""

import argparse
import json
import os
from pathlib import Path
import time
import torch
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.cuda_arena import CudaArena
import numpy as np
from policy import weights
from speed import digest


def load(folder, kind, scale):
    model = TilePolicy(kind)
    model.load_state_dict(
        torch.load(folder / "bc.pt", map_location="cpu", weights_only=True)
    )
    with torch.no_grad():
        model.head.weight[:87].mul_(scale)
        model.head.bias[:87].mul_(scale)
    return model.cuda().eval()


@torch.no_grad()
def pilot(folder, kind):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n = 512
    redidx = torch.tensor([4, 13, 22], device="cuda")
    ids = torch.arange(87, device="cuda")
    torch.manual_seed(93826)
    noise = torch.empty((2304, n, 87), device="cuda").exponential_().log_().neg_()
    results = []
    with CudaArena(n, rules="mahjax_red_4p") as a:
        for scale in (1.0, 1.5, 2.0, 3.0, 4.0):
            net = load(folder, kind, scale)
            a.reset(93827, policy=False)
            for t in range(len(noise)):
                f = a.frames
                hand = f[:, :34] & 7
                red = (f[:, redidx] >> 24) & 7
                hand[:, redidx] -= red
                mask = (f[:, 91 + (ids >> 5)] >> (ids % 32)) & 1
                x = torch.cat((hand, red, mask), 1).float()
                z = net(x)[:, :87].masked_fill(mask == 0, -torch.inf)
                a.step_ids((z + noise[t]).argmax(-1))
                if t % 32 == 31 and a.stats()[:, 1].all().item():
                    break
            stats = a.stats()
            assert not stats[:, 0].any() and stats[:, 1].all()
            hist = stats[:, 18:28].sum(0).tolist()
            row = dict(
                scale=scale,
                wins=(hist[1] + hist[2]) / sum(hist),
                hist=hist,
                initial=weights(net),
            )
            print("pilot", kind, row, flush=True)
            results.append(row)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("kind")
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()
    seed = 93825
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    split = json.loads((args.data / "split.json").read_text())
    n = split["train_rows"]
    assert split["train_games"] == 80000
    h = np.load(args.data / "obs.npy", mmap_mode="c")[:n]
    assert digest(h) == split["train_obs"]
    x = torch.from_numpy(h).cuda()
    y = torch.from_numpy(np.load(args.data / "actions.npy")[:n]).cuda()
    valid = (x[:, 37:].sum(1) > 1).nonzero().flatten()
    net = TilePolicy(args.kind).cuda()
    with torch.no_grad():
        net.head.weight[-1].zero_()
        net.head.bias[-1].zero_()
    opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
    report = dict(
        job=os.environ["SLURM_JOB_ID"],
        kind=args.kind,
        seed=seed,
        train_obs=split["train_obs"],
        prompts=len(valid),
        params=sum(p.numel() for p in net.parameters()),
        epochs=[],
    )
    print(report)
    for epoch in range(args.epochs):
        perm = valid[torch.randperm(len(valid), device="cuda")]
        opt.param_groups[0]["lr"] = 0.0003 if epoch == args.epochs - 1 else 0.001
        totals = torch.zeros(2, device="cuda", dtype=torch.float64)
        start = time.perf_counter()
        for i, ids in enumerate(perm.split(8192)):
            m = x.index_select(0, ids).float()
            label = y[ids].long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(m)[:, :87].float().masked_fill(m[:, 37:] == 0, -torch.inf)
                loss = torch.nn.functional.cross_entropy(logits, label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            totals[0] += loss.detach() * len(ids)
            totals[1] += (logits.detach().argmax(1) == label).sum()
            if i % 1500 == 0:
                print(epoch, i, float(loss.detach()), flush=True)
        loss, accuracy = (totals / len(valid)).tolist()
        assert np.isfinite(loss)
        row = dict(
            epoch=epoch + 1,
            nll=loss,
            accuracy=accuracy,
            seconds=time.perf_counter() - start,
        )
        report["epochs"].append(row)
        print(row, flush=True)
        torch.save(net.state_dict(), args.folder / "next.pt")
        (args.folder / "next.pt").replace(args.folder / "bc.pt")
        report["post"] = weights(net)
        (args.folder / "bc.json").write_text(json.dumps(report, indent=2) + "\n")
    del x, y, valid
    report["pilot"] = pilot(args.folder, args.kind)
    (args.folder / "bc.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
