"""Compare fixed-cap and balanced CUDA batches for a known finite replay count."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from speed import SEED, digest, load
from speed_native import native_backend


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
    sizes = {
        "cap16384": [16384] * 6 + [1696],
        "cap65536": [65536, 34464],
        "even2": [50000] * 2,
        "even3": [33334, 33333, 33333],
        "even4": [25000] * 4,
        "even7": [14286] * 5 + [14285] * 2,
    }
    measure, info = native_backend(
        decks, actions, SimpleNamespace(threads=64, backend="cuda"), capacity=65536
    )
    info.update(inputs=stamp, seed=SEED, job=os.environ.get("SLURM_JOB_ID"))
    for n in (16384, 33334, 65536):
        _, result = measure(index[:n])
        np.testing.assert_array_equal(result, expected[:n])
    rng = np.random.default_rng(SEED)
    rows = []
    for trial in range(5):
        perm = rng.permutation(len(index)).astype(np.int32)
        # Within a trial, change only where the same permutation is split.
        for name in np.random.default_rng(SEED + 101 + trial).permutation(list(sizes)):
            start = 0
            result = []
            elapsed = []
            for n in sizes[name]:
                ix = perm[start : start + n]
                sec, out = measure(index[ix])
                np.testing.assert_array_equal(out, expected[ix])
                result.append(out)
                elapsed.append(sec)
                start += n
            assert start == len(index)
            final = np.concatenate(result)
            print(trial, name, round(sum(elapsed), 5), flush=True)
            rows.append(
                dict(
                    trial=trial,
                    split=name,
                    sizes=sizes[name],
                    seconds=elapsed,
                    batch=digest(index[perm]),
                    result=digest(final),
                    prompts=int(final[:, 1].sum()),
                    hands=int(final[:, 2].sum()),
                )
            )
        args.out.with_suffix(".tmp").write_text(
            json.dumps(dict(info=info, batches=rows), indent=2) + "\n"
        )
    args.out.with_suffix(".tmp").replace(args.out)


if __name__ == "__main__":
    main()
