"""Standalone CPU/CUDA full-step parity test, including seeded mask and snapshot operations."""

import numpy as np
import torch
import riichiforge as rf


def deck(n):
    return np.tile(
        np.repeat(
            np.arange(37, dtype=np.int8),
            [3 if i in (4, 13, 22) else 4 if i < 34 else 1 for i in range(37)],
        ),
        (n, 1),
    )


def check():
    for rules, mode in [("red_4p", "half"), ("mahjong_soul", "east"), ("red_4p", "single")]:
        n = 23
        with (
            rf.make(rules, num_envs=n, round_mode=mode, auto_reset=True) as c,
            rf.make(rules, device="cuda", num_envs=n, round_mode=mode, auto_reset=True) as g,
        ):
            rng = np.random.default_rng(556)
            d = deck(n)
            for row in d:
                rng.shuffle(row)
            pair = [c.reset(123, deck=d), g.reset(123, deck=torch.from_numpy(d).cuda())]
            for k in range(1350 if mode == "half" else 260):

                def same(a, b):
                    if isinstance(a, dict):
                        for key in a:
                            same(a[key], b[key])
                    else:
                        np.testing.assert_allclose(a, b.cpu().numpy(), rtol=2e-6, atol=2e-6)

                for x, y in zip(*pair):
                    same(x, y)
                if k in (0, 21, 145, 247):
                    same(c.observe_privileged(), g.observe_privileged())
                    same(c.policy_inputs(), g.policy_inputs())
                    a, b = c.snapshot(), g.snapshot()
                    same(c.restore(a)[0], g.restore(b)[0])
                mask = pair[0][-1]["legal_action_mask"]
                actions = (rng.random(mask.shape) * mask).argmax(1)
                if k == 11:
                    actions[1] = 86
                pair = [c.step(actions), g.step(torch.from_numpy(actions).cuda())]

        print("matched", rules, mode, n * (k + 1), "rows", flush=True)


if __name__ == "__main__":
    check()
