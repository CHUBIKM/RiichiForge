"""Replay the two learners at each state of a continuously trained CUDA policy."""

from pathlib import Path
import sys
from bridge import setup, parameters, Captured

sys.path.append(str(Path(__file__).resolve().parents[1] / "learner"))
from live import run

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    data, dest, kind, b = sys.argv[1:5]
    n = int(b)
    info, actor, _, forward = setup(dest, kind, n)
    run(
        Path(data),
        Path(dest),
        n,
        paired=(info, actor, parameters, forward, Captured),
        split_norm=kind == "transformer",
    )
