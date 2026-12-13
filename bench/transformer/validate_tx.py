"""Use the original held-out inputs including the prior ReLU sensitivity case."""

import json
import sys
from pathlib import Path
from copy import deepcopy
import numpy as np
from bridge import setup
from ppo import torch
from online import sha
from mahjong.rl.models.short_ops import Attention8
from torch.nn import functional as F


def check(folder, out, data):
    info, net, _, _ = setup(folder, "transformer", 8192)
    torch.manual_seed(18614)
    obs = np.load(data / "obs.npy", mmap_mode="c")[-8192:]
    info.update(observations=sha(obs), trials=[])
    fused = deepcopy(net).fuse_transformer()
    for n in (1, 17, 512, 4096, 8192):
        x = torch.from_numpy(obs[:n]).cuda().float()
        net.zero_grad(set_to_none=True)
        fused.zero_grad(set_to_none=True)
        # Test the actual input of each attention layer, not just random QKV.
        checks = []

        def hook(module, inputs, packed):
            with torch.no_grad():
                q, k, v = packed.view(n, 8, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
                old = (
                    F.scaled_dot_product_attention(q, k, v)
                    .transpose(1, 2)
                    .reshape(n, 8, 64)
                )
                new = Attention8.apply(packed, False, True)
                checks.append(int((old != new).sum()))

        hooks = [b.qkv.register_forward_hook(hook) for b in net.blocks]
        base = net(x)
        for h in hooks:
            h.remove()
        actual = fused(x)
        grad = torch.randn_like(base)
        base.backward(grad)
        actual.backward(grad)

        def flat(m):
            return torch.cat([p.grad.flatten() for p in m.parameters()])

        expected = flat(net)
        err = float((flat(fused) - expected).norm() / expected.norm())
        record = dict(
            n=n,
            attention_differences=checks,
            output_differences=int((base != actual).sum()),
            max_abs=float((base - actual).abs().max().detach()),
            relative_grad=err,
        )
        print(record, flush=True)
        assert (
            len(checks) == 3
            and not any(checks)
            and record["output_differences"] == 0
            and err < 1e-4
        )
        info["trials"].append(record)
    (out / "validation.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[4]))
