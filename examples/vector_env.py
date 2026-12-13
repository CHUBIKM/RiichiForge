"""Choose legal global IDs, branch a rollout, then continue across auto-resets."""

import argparse

import numpy as np
import riichiforge as rf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", default=8, type=int)
    p.add_argument("--steps", default=256, type=int)
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    with rf.make(
        "red_4p",
        device=args.device,
        num_envs=args.n,
        round_mode="single",
        auto_reset=True,
        reward="rank",
    ) as env:
        obs, info = env.reset(seed=42)
        if args.device == "cpu":
            rng = np.random.default_rng(47)

            def sample(mask):
                return np.where(mask, rng.random(mask.shape), -1.0).argmax(1).astype(np.int64)
        else:
            import torch

            rng = torch.Generator(device=env.device).manual_seed(47)

            def sample(mask):
                return (
                    torch.rand(mask.shape, device=mask.device, generator=rng)
                    .masked_fill_(~mask, -1)
                    .argmax(1)
                )

        point = env.snapshot()
        action = sample(info["legal_action_mask"])
        first = env.step(action)
        env.restore(point)
        repeated = env.step(action)
        assert (first[0]["frame"] == repeated[0]["frame"]).all()
        games = 0
        errors = 0
        env.restore(point)
        for _ in range(args.steps):
            obs, reward, terminal, truncated, info = env.step(action)
            games += terminal.sum()
            errors += truncated.sum()
            action = sample(info["legal_action_mask"])
        if int(errors):
            raise RuntimeError(f"{int(errors)} invalid transitions")
        print(
            f"device={env.device} tables={env.num_envs} decisions={args.n * args.steps} completed={int(games)}"
        )


if __name__ == "__main__":
    main()
