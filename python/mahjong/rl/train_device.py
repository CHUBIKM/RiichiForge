"""Full four-player CUDA self-play. Resume only from complete update boundaries."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from .device_ppo import ArenaPPO, config
from .public_policy import save_public_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initial", type=Path, help="fresh Adam state with a public policy")
    parser.add_argument("--updates", type=int, default=2, help="additional updates")
    parser.add_argument("--rules", choices=("mahjong_soul", "mahjax_red_4p"))
    parser.add_argument("--matches", type=int)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--minibatch", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--tile-lr", type=float)
    parser.add_argument(
        "--limit", type=int, help="maximum decisions per match, never silently truncated"
    )
    parser.add_argument(
        "--chunk", type=int, help="poll interval for the all-finished flag, 0 for fixed-length replay"
    )
    parser.add_argument("--max-rows", type=int, help="optional static learner budget, with --chunk 0")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    opts = {
        k: v for k, v in vars(args).items() if k not in ("output", "resume", "updates") and v is not None
    }
    checkpoint = output / "latest.pt"
    if checkpoint.exists() and (not args.resume or args.resume.resolve() != checkpoint.resolve()):
        parser.error("choose a new directory or explicitly resume the current latest.pt")
    if args.resume and opts:
        parser.error("resume uses the saved model and rollout configuration")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    initial = None
    if args.resume:
        model = ArenaPPO.load(args.resume)
    else:
        initial = opts.pop("initial", None)
        limit = opts.pop("limit", 4096)
        chunk = opts.pop("chunk", 64)
        max_rows = opts.pop("max_rows", None)
        rules = opts.pop("rules", "mahjong_soul")
        model = ArenaPPO(config(**opts), limit=limit, chunk=chunk, max_rows=max_rows, rules=rules)
    with model:
        if initial:
            model.initialize_weights(initial)
        (output / "config.json").write_text(
            json.dumps(
                dict(
                    config=asdict(model.config),
                    rules=model.arena.rules,
                    limit=model.limit,
                    chunk=model.chunk,
                    max_rows=model.max_rows,
                ),
                indent=2,
            )
        )
        for _ in range(args.updates):
            start = time.perf_counter()
            model.collect()
            row = model.update()
            elapsed = time.perf_counter() - start
            row.update(seconds=elapsed, decisions_per_second=row["decisions"] / elapsed)
            model.save(checkpoint)
            save_public_policy(model.trainer, output / "public_policy.pt")
            with (output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
