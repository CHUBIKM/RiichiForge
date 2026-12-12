"""Measure complete PPO, counting only non-forced decisions. Optional CLI checkpoints."""

import argparse
import json
import math
import hashlib
from dataclasses import asdict
from pathlib import Path
import time

import torch
from mahjong.rl.device_ppo import ArenaPPO, config
from mahjong.rl.public_policy import save_public_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=256)
    parser.add_argument("--rules", choices=("mahjong_soul", "mahjax_red_4p"), default="mahjong_soul")
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=62701)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--tile-lr", type=float, default=0.055)
    a = parser.parse_args()
    if a.updates < 2:
        parser.error("need at least two updates")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    cfg = config(a.matches, a.minibatch, a.blocks, a.seed, a.lr, a.tile_lr)
    rows = []
    start = time.perf_counter()
    with ArenaPPO(cfg, limit=a.limit, chunk=a.chunk, max_rows=a.max_rows, rules=a.rules) as model:
        if a.initial:
            model.initialize_weights(a.initial)
        torch.cuda.synchronize()
        meta = dict(
            initial=hashlib.sha256(a.initial.read_bytes()).hexdigest() if a.initial else None,
            config=asdict(cfg),
            rules=a.rules,
            capacity=model.limit,
            chunk=model.chunk,
            max_rows=model.max_rows,
            device=torch.cuda.get_device_name(),
            init_s=time.perf_counter() - start,
            rows=rows,
        )
        torch.cuda.reset_peak_memory_stats()
        for i in range(a.updates):
            t = time.perf_counter()
            model.collect()
            torch.cuda.synchronize()
            mid = time.perf_counter()
            r = model.update()
            torch.cuda.synchronize()
            end = time.perf_counter()
            assert not r["early_stop_kl"] and r["optimizer_steps"] == cfg.epochs * math.ceil(
                r["decisions"] / cfg.minibatch_size
            )
            r.update(collect_s=mid - t, update_s=end - mid, dps=r["decisions"] / (end - t))
            rows.append(r)
            print(r, flush=True)
            a.out.write_text(json.dumps(meta, indent=2, allow_nan=False))
            if a.save:
                a.save.mkdir(exist_ok=True, parents=True)
                save_public_policy(model.trainer, a.save / "public_policy.pt")
                model.save(a.save / "latest.pt")
        n = sum(r["decisions"] for r in rows[1:])
        c = sum(r["collect_s"] for r in rows[1:])
        u = sum(r["update_s"] for r in rows[1:])
        meta.update(
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            steady=dict(
                decisions=n,
                collect_s=c,
                update_s=u,
                collect_dps=n / c,
                update_dps=n / u,
                dps=n / (c + u),
            ),
        )
        print(meta["steady"], flush=True)
        a.out.write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
