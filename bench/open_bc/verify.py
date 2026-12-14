"""Verify synthetic demonstrations and regenerate them before reporting timings."""

from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "heuristic"))
from verify_inputs import SIZES, digest, reproduce  # noqa: E402


def verify(root):
    path = root / "teacher.json"
    meta = json.loads(path.read_text())
    assert (
        meta["teacher_sha256"]
        == hashlib.sha256(
            Path(__file__).with_name("teacher.cpp").read_bytes()
        ).hexdigest()
    )
    info = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        source=hashlib.sha256(path.read_bytes()).hexdigest(),
        inputs={},
        folds=[],
        regenerated=True,
    )
    assert len(meta["shards"]) == 6
    for i, block in enumerate(meta["shards"]):
        assert block["split"] == ("train" if i < 5 else "eval")
        assert block["seed"] == 620010 + i
        x, y = [np.load(root / f"{k}{i}.npy", mmap_mode="r") for k in "xy"]
        n = block["prompts"]
        assert (
            x.shape == (n, 124) and y.shape == (n,) and x.dtype == y.dtype == np.uint8
        )
        assert digest(x) == block["obs_sha"] and digest(y) == block["labels_sha"]
        assert np.bincount(y, minlength=87).tolist() == block["actions"]
        mask = x[:, 37:]
        assert mask.max() == 1 and y.max() < 87 and mask[np.arange(n), y].all()
        assert (mask.sum(1) > 1).sum() == block["choices"]
        assert not sum(block["actions"][37:71])
        calls = (y >= 75) & (y <= 83)
        # No concealed or added kans by the teacher. At a claim, each previous
        # open set (including an open kan) reduces concealed length by three.
        sizes = x[calls, :37].sum(1)
        assert np.isin(sizes, [13, 10, 7, 4]).all()
        info["folds"].append(
            dict(
                call_order=[int((sizes == m).sum()) for m in (13, 10, 7, 4)],
                opportunities=int(mask[:, 75:84].any(1).sum()),
            )
        )
        if i == 5:
            for batch in SIZES:
                ids = np.random.default_rng(47291).choice(n, 256 * batch, replace=False)
                info["inputs"][batch] = digest(x[ids])
        del x, y, mask
        reproduce(block, root, "build-cuda/open-teacher")
    (root / "inputs.json").write_text(json.dumps(info, indent=2) + "\n")
    print("All 6 folds regenerated. Verified every action and sampled inference batch.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    verify(Path(sys.argv[1]))
