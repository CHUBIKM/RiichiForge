"""Recreate the untimed CUDA pilot and count actually chosen vs. offered actions."""

import json
from pathlib import Path
import os
import sys

import numpy as np
from compare import Captured, make_pair
from online import array, collect_torch, sha
from ppo import CudaGames, JaxGames, torch
from train import reference_tape


def replay(folder, n=8192):
    ref = json.loads((folder / f"train-{n}.json").read_text())
    meta, model, _, _ = make_pair(folder, folder.name, n)
    assert ref["initial"] == meta["initial"]
    seed = ref["seed"]
    jg, cg = JaxGames(), CudaGames(n)
    try:
        start = jg.start(seed, n)
        obs = cg.start(seed, jg)
        assert torch.equal(start, obs)
        torch.manual_seed(seed)
        noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
        buf, pay, ok = collect_torch(cg, obs, Captured(model, n), noise, True)
        assert bool(ok)
        tape = reference_tape(buf)
        record = ref["cuda"]
        assert sha(tape) == record["trace"] and sha(array(pay)) == record["pay"]
        hist = cg.e.stats()[:, 18:28].sum(0).tolist()
        assert sum(hist) == record["hands"] and sum(hist[1:3]) == record["wins"]
    finally:
        cg.e.close()
    counts = np.zeros(87, np.int64)
    wins_offered = react = forced = 0
    for start in range(0, len(tape), 32):
        x = tape[start : start + 32].reshape(-1, 126)
        mask = x[:, 37:124]
        size = mask.sum(1)
        ids = np.flatnonzero(size)
        a = x[ids, 125].astype(np.int64)
        assert (a >= 0).all() and (a < 87).all() and mask[ids, a].all()
        counts += np.bincount(a, minlength=87)
        wins_offered += int(mask[:, 73:75].any(1).sum())
        react += int(mask[:, 75:84].any(1).sum())
        forced += int((size == 1).sum())
    assert counts.sum() == record["steps"]
    data = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        kind=folder.name,
        batch=n,
        seed=seed,
        initial=meta["initial"],
        trace=record["trace"],
        pay=record["pay"],
        action_counts=counts.tolist(),
        forced=forced,
        wins_offered=wins_offered,
        calls_offered=react,
        open_calls=int(counts[75:84].sum()),
        hist=hist,
    )
    print(
        folder,
        "decisions",
        counts.sum(),
        "calls",
        data["open_calls"],
        "wins offered",
        wins_offered,
        "taken",
        counts[73:75].sum(),
        flush=True,
    )
    (folder / f"actions-{n}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for folder in sys.argv[1:]:
        replay(Path(folder))
        torch.cuda.empty_cache()
