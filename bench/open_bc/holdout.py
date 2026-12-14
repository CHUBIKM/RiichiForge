"""Does the student condition calls on the state? Test on the untouched teacher fold."""

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from mahjong.rl.models.paired import TilePolicy
from policy import network, weights


@torch.inference_mode()
def run(root):
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    fold = json.loads((root / "teacher.json").read_text())["shards"][5]
    assert fold["split"] == "eval"
    x, y = [np.load(root / f"{f}5.npy", mmap_mode="r") for f in "xy"]
    assert hashlib.sha256(x).hexdigest() == fold["obs_sha"]
    assert hashlib.sha256(y).hexdigest() == fold["labels_sha"]
    eligible = x[:, 37 + 75 : 37 + 84].any(axis=1)
    h = torch.from_numpy(x[eligible])
    labels = torch.from_numpy(y[eligible]).long()
    assert ((labels >= 75) & (labels <= 84)).all()
    claim = labels != 84
    report = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        total=len(h),
        teacher_calls=int(claim.sum()),
        obs=fold["obs_sha"],
        labels_sha=fold["labels_sha"],
        models={},
    )
    for kind in ("mlp", "resnet", "transformer"):
        folder = root / kind
        bc = json.loads((folder / "bc.json").read_text())
        net = network() if kind == "mlp" else TilePolicy(kind)
        net.load_state_dict(
            torch.load(folder / "bc.pt", map_location="cpu", weights_only=True)
        )
        assert weights(net) == bc["post"]
        if kind == "mlp":
            for p in net.parameters():
                p.copy_((p * 64).round() / 64)
        head = net[-1] if kind == "mlp" else net.head
        head.weight[:87].mul_(bc["selected"])
        head.bias[:87].mul_(bc["selected"])
        net.eval()
        initial = weights(net)
        assert initial == next(
            r["initial"] for r in bc["pilot"] if r["scale"] == bc["selected"]
        )
        out = []
        for part in h.split(4096):
            logits = net(part.float())[:, :87].masked_fill(
                part[:, 37:] == 0, -torch.inf
            )
            out.append(logits.softmax(1)[:, 75:85])
        probs = torch.cat(out)
        assert torch.allclose(probs.sum(1), torch.ones(len(h)), atol=1e-5)
        p = probs[:, :9].sum(1).double()
        freq = claim.double().mean()
        row = dict(
            initial=initial,
            mean_call=float(p.mean()),
            given_call=float(p[claim].mean()),
            given_pass=float(p[~claim].mean()),
            brier=float(((p - claim.double()) ** 2).mean()),
            constant_brier=float(freq * (1 - freq)),
            match_action=float((probs.argmax(1) + 75 == labels).double().mean()),
        )
        print(kind, report["total"], row, flush=True)
        report["models"][kind] = row
    (root / "holdout.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    run(Path(sys.argv[1]))
