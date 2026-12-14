"""Generate complete, synthetic red_4p hanchans with the pinned MahJax teacher."""

from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import sys

import jax
import jax.numpy as j
import mahjax
import numpy as np


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def main(root):
    assert mahjax.__version__ == "0.3.4" and jax.default_backend() == "gpu"
    teacher = Path(mahjax.__file__).parent / "mahjong_4p/players.py"
    teacher_sha = hashlib.sha256(teacher.read_bytes()).hexdigest()
    assert (
        teacher_sha
        == "be7e59aa2ddba2253c3624988eede6ccc390c88fe46aed73ae6f2da6494308ea"
    )
    n = 4096
    env = mahjax.make(
        "red_4p", round_mode="half", round_end="auto", observe_type="dict"
    )
    init = jax.jit(jax.vmap(env.init))

    def step(c, _):
        state, key = c
        next_key, act_key, env_key = jax.random.split(key, 3)
        act = mahjax.rule_based_player(state, act_key)
        obs = j.concatenate(
            (state.players.hand_with_red[state.current_player], state.legal_action_mask)
        ).astype(j.uint8)
        new = env.step(state, act, env_key)
        ended = ~state.terminated & ((new.round_state.round_step == 0) | new.terminated)
        win = ended & (
            (act == 73) | (act == 74) | ((act == 84) & state.pending_winners.any())
        )
        return (new, next_key), (
            obs,
            act.astype(j.uint8),
            ~state.terminated,
            ended,
            win,
        )

    @jax.jit
    def chunk(c):
        return jax.lax.scan(jax.vmap(step, (0, None)), c, None, length=128)

    root.mkdir(parents=True, exist_ok=False)
    info = dict(
        version=mahjax.__version__,
        jax=jax.__version__,
        job=os.getenv("SLURM_JOB_ID"),
        backend=jax.devices()[0].device_kind,
        teacher="mahjax.rule_based_player",
        teacher_sha256=teacher_sha,
        batch=n,
        rules="red_4p/half/auto",
        shards=[],
    )
    print(info, flush=True)
    for block in range(6):
        start = perf_counter()
        seed = 458110 + block
        s, k = jax.random.split(jax.random.PRNGKey(seed))
        c = init(jax.random.split(s, n)), jax.random.split(k, n)
        xs, ys = [], []
        wins = hands = 0
        for _ in range(24):
            c, out = chunk(c)
            x, y, valid, ends, won = jax.device_get(out)
            xs.append(x[valid])
            ys.append(y[valid])
            hands += int(ends.sum())
            wins += int(won.sum())
            if bool(j.all(c[0].terminated)):
                break
        assert bool(j.all(c[0].terminated))
        x, y = np.concatenate(xs), np.concatenate(ys)
        assert x.shape == (len(y), 124) and y.max() < 87
        assert x[np.arange(len(y)), 37 + y].all()
        split = "eval" if block == 5 else "train"
        np.save(root / f"x{block}.npy", x)
        np.save(root / f"y{block}.npy", y)
        row = dict(
            split=split,
            seed=seed,
            hands=hands,
            wins=wins,
            games=n,
            prompts=len(y),
            choices=int((x[:, 37:].sum(1) > 1).sum()),
            obs_sha=sha(x),
            labels_sha=sha(y),
            elapsed_s=perf_counter() - start,
        )
        print(block, row, flush=True)
        info["shards"].append(row)
    (root / "teacher.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
