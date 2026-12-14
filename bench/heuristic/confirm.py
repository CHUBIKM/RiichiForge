"""Test the locked sampling scales on fresh walls. No new selection or timing."""

from pathlib import Path
import json
import os
import sys

from fit import pilot, torch


def confirm(root):
    torch.set_num_threads(1)
    result = dict(job=os.environ.get("SLURM_JOB_ID"), batch=2048, trials=[])
    for kind in ("mlp", "resnet", "transformer"):
        folder = root / kind
        bc = json.loads((folder / "bc.json").read_text())
        selected = min(bc["pilot"], key=lambda row: abs(row["wins"] - 0.84))
        assert selected["scale"] == bc["selected"]
        for seed in range(810002, 810012, 2):
            (row,) = pilot(
                folder, kind, n=result["batch"], seed=seed, scales=[bc["selected"]]
            )
            assert row["initial"] == selected["initial"]
            result["trials"].append(dict(kind=kind, noise=seed, wall=seed + 1, **row))
    (root / "confirm.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    confirm(Path(sys.argv[1]))
