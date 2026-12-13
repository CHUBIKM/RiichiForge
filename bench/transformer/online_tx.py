"""Fused continuous training, or a full paired CUDA/MahJax update from one policy."""

import argparse
from bridge import Captured, parameters, setup
from live import run as continuous
from train import run as paired
from pathlib import Path
import os

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("scope", choices=("live", "e2e"))
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    args.kind = "transformer"
    if args.scope == "live":
        info, actor, _, forward = setup(args.model, args.kind, args.n)
        continuous(
            args.model,
            args.out,
            args.n,
            paired=(info, actor, parameters, forward, Captured),
            split_norm=True,
            fused_transformer=True,
        )
    else:
        args.dest = args.model
        args.seed = 79231
        args.special = args.norm = True
        path = args.out / f"e2e-{args.n}-{os.environ['SLURM_JOB_ID']}.json"
        paired(args, fused_transformer=True, output=path)
