"""Frozen high-win data shared by microbenchmarks and complete updates."""

from pathlib import Path
import json
from copy import deepcopy
from bridge import setup
from ppo import torch
from online import sha, array
from mahjong.rl.mlp_ppo import GraphPPO

BASE = Path(__file__).resolve().parents[1] / "results/deep-2026-12-13/transformer"


def model_for(model, mode):
    return deepcopy(model).specialize(
        split_norm=True,
        fast_attention=mode != "baseline",
        fast_ffn=mode in ("ffn", "full", "split"),
        fuse_norm=mode in ("norm", "full", "split"),
        split_k=64 if mode == "split" else 1,
    )


class Work:
    def __init__(self, folder, out, n):
        self.info, self.net, self.params, self.forward = setup(folder, "transformer", n)
        self.meta = json.loads((out / f"data-{n}.json").read_text())
        ref = json.loads((BASE / f"norm-{n}.json").read_text())
        data = torch.load(
            out / f"buffer-{n}.pt", map_location="cpu", mmap=True, weights_only=True
        )
        self.buf, self.pay, self.dealer = [
            data[k].cuda() for k in ("buf", "pay", "dealer")
        ]
        self.count = self.meta["count"]
        rng = torch.Generator(device="cuda").manual_seed(self.meta["seed"])
        self.perms = torch.stack(
            [torch.randperm(self.count, device="cuda", generator=rng) for _ in range(2)]
        )
        self.info.update(work=self.meta, permutation=sha(array(self.perms)))
        assert (
            self.count == ref["cuda"]["steps"]
            and self.info["initial"] == ref["initial"]
        )
        assert (
            self.meta["trace"] == ref["cuda"]["trace"]
            and self.info["permutation"] == ref["permutation"]
        )

    def learner(self, mode, small=False):
        return GraphPPO(model_for(self.net, mode), 8192 if small else self.count)

    def fill(self, g):
        b = self.buf[:32].reshape(-1, 128)
        b = b[b[:, 37:124].sum(1) > 0][:8192].contiguous()
        assert len(b) == 8192
        g.b[:8192].copy_(b)
        g.adv[:8192].copy_(torch.linspace(-2, 2, 8192, device="cuda"))
        g.target[:8192].copy_(torch.cos(torch.arange(8192, device="cuda").float()))
        return b
