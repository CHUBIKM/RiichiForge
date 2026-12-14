"""Audit privately generated array inputs. Save only aggregate counts and hashes."""

import argparse
import json
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from audit import SIZES, TEACHERS, teacher


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def reproduce(block, root, binary="build-cuda/efficiency"):
    with tempfile.TemporaryFile(dir=root) as out:
        proc = subprocess.run(
            [binary, str(block["games"]), str(block["seed"])],
            check=True,
            stdout=out,
            stderr=subprocess.PIPE,
        )
        assert list(map(int, proc.stderr.split())) == [
            block[k] for k in ("hands", "wins", "prompts")
        ]
        out.seek(0)
        rows = np.fromfile(out, np.uint8).reshape(-1, 125)
        assert digest(rows[:, :124]) == block["obs_sha"]
        assert digest(rows[:, 124]) == block["labels_sha"]


def audit_inputs(root, replay):
    result = {}
    for name in TEACHERS:
        d = root / name
        data = teacher(d)
        folds = json.loads((d / "teacher.json").read_text())["shards"]
        report = dict(source=data["source"], inputs={}, actions=[0] * 87)
        for i, block in enumerate(folds):
            x, y = [np.load(d / f"{key}{i}.npy", mmap_mode="r") for key in ("x", "y")]
            n = block["prompts"]
            assert (
                x.shape == (n, 124)
                and y.shape == (n,)
                and x.dtype == y.dtype == np.uint8
            )
            assert digest(x) == block["obs_sha"] and digest(y) == block["labels_sha"]
            assert x[:, :37].max() <= 4 and x[:, 37:].max() == 1 and y.max() < 87
            assert x[np.arange(n), 37 + y].all()
            assert (x[:, 37:].sum(1) > 1).sum() == block["choices"]
            report["actions"] = (
                np.bincount(y, minlength=87) + report["actions"]
            ).tolist()
            if replay and name == "efficient":
                reproduce(block, root)
            if block["split"] == "eval":
                for batch in SIZES:
                    rows = np.random.default_rng(47291).choice(
                        n, 256 * batch, replace=False
                    )
                    report["inputs"][batch] = digest(x[rows])
        if name == "efficient":
            assert not any(report["actions"][75:84])
            report["regenerated"] = replay
        result[name] = report
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--regenerate", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    args.out.write_text(
        json.dumps(audit_inputs(args.folder, args.regenerate), indent=2) + "\n"
    )
    print(
        "Verified all labels, folds and inference sampling. Replayed primary:",
        args.regenerate,
    )
