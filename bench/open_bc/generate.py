"""Generate disjoint, full-game folds with a shanten and ukeire teacher."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from time import perf_counter
import numpy as np


def generate(dest):
    dest.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).with_name("teacher.cpp")
    info = dict(
        teacher="open_ukeire",
        rules="red_4p/half/auto",
        batch=4096,
        teacher_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        job=os.environ.get("SLURM_JOB_ID"),
        shards=[],
    )
    for block in range(6):
        start = perf_counter()
        seed = 620010 + block
        with open(dest / "batch.tmp", "wb") as out:
            proc = subprocess.run(
                ["build-cuda/open-teacher", "4096", str(seed)],
                stdout=out,
                stderr=subprocess.PIPE,
                check=True,
            )
        hands, wins, prompts = map(int, proc.stderr.split())
        rows = np.fromfile(dest / "batch.tmp", np.uint8).reshape(prompts, 125)
        x, y = np.ascontiguousarray(rows[:, :124]), rows[:, 124].copy()
        del rows
        assert y.max() < 87 and x[np.arange(prompts), 37 + y].all()
        np.save(dest / f"x{block}.npy", x)
        np.save(dest / f"y{block}.npy", y)
        row = dict(
            split="eval" if block == 5 else "train",
            seed=seed,
            hands=hands,
            wins=wins,
            prompts=prompts,
            games=4096,
            actions=np.bincount(y, minlength=87).tolist(),
            choices=int((x[:, 37:].sum(1) > 1).sum()),
            obs_sha=hashlib.sha256(x).hexdigest(),
            labels_sha=hashlib.sha256(y).hexdigest(),
            elapsed_s=perf_counter() - start,
        )
        print(block, row, wins / hands, flush=True)
        info["shards"].append(row)
        del x, y
    (dest / "batch.tmp").unlink()
    (dest / "teacher.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
