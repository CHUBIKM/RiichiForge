"""CUDA-only scaling and block-size controls on the same Tenhou cohorts."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from speed import SEED, digest, load
from speed_native import native_backend

SIZES = (512, 2048, 4096, 8192, 16384, 24576, 32768, 40960, 49152, 50000, 57344, 65536)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    decks, actions, index, expected, stamp = load(
        args.root / "data", args.root / "exact"
    )
    args.backend, args.threads = "cuda", 64
    measure, info = native_backend(decks, actions, args, capacity=max(SIZES))
    info.update(inputs=stamp, job=os.getenv("SLURM_JOB_ID"), seed=SEED)
    rng = np.random.default_rng(SEED)
    # Prewarm all launch variants. The kernel uses runtime lengths.
    for block in (32, 64, 128):
        _, result = measure(index[:16384], block)
        np.testing.assert_array_equal(result, expected[:16384])
    rows = []
    for trial in range(5):
        perm = rng.permutation(len(index)).astype(np.int32)
        cases = [(n, 64) for n in SIZES if n != 50000]
        cases.extend([(50000, block) for block in (32, 64, 128)])
        np.random.default_rng(SEED + 1 + trial).shuffle(cases)
        for n, block in cases:
            for offset in (0, 50000) if n == 50000 else (0,):
                ids = perm[offset : offset + n]
                ix = index[ids]
                sec, out = measure(ix, block)
                np.testing.assert_array_equal(out, expected[ids])
                steps = int(out[:, 1].sum())
                print(trial, n, block, offset, round(steps / sec / 1e6, 4), flush=True)
                rows.append(
                    dict(
                        trial=trial,
                        n=n,
                        threads=block,
                        offset=offset,
                        seconds=sec,
                        prompts=steps,
                        hands=int(out[:, 2].sum()),
                        batch=digest(ix),
                        result=digest(out),
                    )
                )
        args.out.with_suffix(".tmp").write_text(
            json.dumps(dict(info=info, batches=rows), indent=2) + "\n"
        )
    args.out.with_suffix(".tmp").replace(args.out)


if __name__ == "__main__":
    main()
