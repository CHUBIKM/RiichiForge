"""Compare full FP32 behavior checks before the first optimizer step."""

import sys
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from measure import Work
from ppo import torch
from mahjong.rl.mlp_ppo import GraphPPO
from copy import deepcopy


@torch.no_grad()
def test():
    model, dest, n = sys.argv[1:4]
    work = Work(
        SimpleNamespace(batch=int(n), model=Path(model), dest=Path(dest), seed=79231)
    )
    with torch.enable_grad():
        g = GraphPPO(deepcopy(work.model), work.count, mode="fused")
    t, lane = torch.where(work.buf[:, :, 37:124].sum(2) > 0)
    b = work.buf[t, lane]
    for chunk in (8192, 16384, 32768, 65536, 131072, len(b)):
        ts = []
        for _ in range(4):
            torch.cuda.synchronize()
            tick = perf_counter()
            v = g.fast.verify(b, chunk)
            torch.cuda.synchronize()
            ts.append(round((perf_counter() - tick) * 1e3, 3))
        print(chunk, ts, v.item(), flush=True)


test()
