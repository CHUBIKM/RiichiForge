"""Paired GPU inference on the common Tenhou holdout."""

from pathlib import Path
import sys

from bridge import setup, Captured
from inference import run

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    data, dest, kind, b = sys.argv[1:5]
    n = int(b)
    info, model, params, forward = setup(dest, kind, n)
    run(
        Path(data),
        Path(dest) / f"score-{n}.json",
        n,
        info["scale"],
        policy=(Captured(model, n), params, forward, info["initial"], kind),
    )
