"""Paired full-game self-play with a Tenhou-initialized policy. No logged actions."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time

import jax
import mahjax
from ppo import CudaGames, JaxGames, digest, learn, play, torch
from policy import from_bc, weights


def settings(n, scale):
    assert jax.default_backend() == "gpu" and mahjax.__version__ == "0.3.4"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    return dict(
        batch=n,
        scale=scale,
        job=os.environ.get("SLURM_JOB_ID"),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        mahjax=mahjax.__version__,
        jax=jax.__version__,
    )


def run(folder, out, n, scale):
    info = settings(n, scale)
    jg, cg = JaxGames(), CudaGames(n)
    model = from_bc(folder, scale)
    info.update(initial=weights(model), updates=[], seed=78310)
    games = {"cuda": cg, "mahjax": jg}
    actors = {k: deepcopy(model) for k in games}
    opts = {
        k: torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)
        for k, net in actors.items()
    }
    for i in range(6):
        seed = info["seed"] + i
        x = {"mahjax": jg.start(seed, n), "cuda": cg.start(seed, jg)}
        assert torch.equal(*x.values())
        rng = torch.Generator(device="cuda").manual_seed(seed + 50133)
        noise = torch.rand(2560, n, device="cuda", generator=rng)
        row = dict(seed=seed, wall=digest(cg.walls), uniform=digest(noise))
        for k in list(games)[:: 1 if i % 2 == 0 else -1]:
            actor = actors[k]
            torch.cuda.synchronize()
            start = time.perf_counter()
            b, lane, pay, ok, ticks = play(games[k], x[k], actor, noise)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            losses, drift = learn(actor, opts[k], b, lane, pay, cg.e, cg.dealer, seed)
            torch.cuda.synchronize()
            end = time.perf_counter()
            assert bool(ok) and float(drift) < 1.0e-4 and torch.isfinite(losses).all()
            assert all(torch.isfinite(p).all() for p in actor.parameters())
            hands = (
                int((jg.counter + 1).sum())
                if k == "mahjax"
                else int(cg.e.stats()[:, 3].sum())
            )
            row[k] = dict(
                steps=len(b),
                ticks=ticks,
                collect_s=mid - start,
                learn_s=end - mid,
                hands=hands,
                trace=digest(b),
                lanes=digest(lane),
                pay=digest(pay),
                losses=digest(losses),
                logp_error=float(drift),
                post=weights(actor),
                optimizer_steps=len(losses),
                mean_loss=float(losses.mean()),
            )
            if k == "cuda":
                row["reasons"] = cg.e.stats()[:, 18:28].sum(0).tolist()
            print(
                "update",
                n,
                i,
                k,
                len(b),
                hands,
                round(mid - start, 4),
                round(end - mid, 4),
                row[k]["post"][:10],
                flush=True,
            )
            del b, lane, pay, losses
        for field in (
            "steps",
            "ticks",
            "hands",
            "trace",
            "lanes",
            "pay",
            "post",
            "losses",
            "optimizer_steps",
        ):
            assert row["cuda"][field] == row["mahjax"][field], (field, row)
        hist = row["reasons"]
        assert sum(hist) == row["cuda"]["hands"]
        print("endings", hist, round((hist[1] + hist[2]) / sum(hist), 5), flush=True)
        info["updates"].append(row)
        out.with_suffix(".tmp").write_text(json.dumps(info, indent=2) + "\n")
    cg.e.close()
    out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("batch", type=int)
    parser.add_argument("scale", type=int)
    args = parser.parse_args()
    run(args.folder, args.out, args.batch, args.scale)
