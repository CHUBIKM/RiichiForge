"""Bounded Compute Sanitizer driver for a partial block and full matches."""

import argparse
import torch
from mahjong.rl.cuda_arena import CudaArena

parser = argparse.ArgumentParser()
parser.add_argument("--rules", default="mahjong_soul")
with CudaArena(7, rules=parser.parse_args().rules) as arena:
    arena.reset(7721, policy=False)
    arena._launch("random_steps", arena.state, 7, 2048)
    data = arena.stats().cpu()
    assert (data[:, 0] == 0).all() and data[:, 28].all()
    assert (data[:, 6:10].sum(1) == 100000).all()
    print(int(data[:, 2].sum()), "decisions", int(data[:, 3].sum()), "hands")
    arena.reset(242)
    for _ in range(16):
        arena.step(torch.zeros(7, device="cuda", dtype=torch.int64))
    assert not arena.stats()[:, 0].any()
    arena.step(torch.full((7,), 1 << 35, device="cuda", dtype=torch.int64))
    assert (arena.stats()[:, 0] == 7).all()
    print("OK invalid actions rejected")
