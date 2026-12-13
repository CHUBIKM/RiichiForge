"""Reproduce the same-noise online rollouts and localize discrete discrepancies."""

import json
import sys
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
from bridge import setup, Captured
from online import array, collect_torch, scan_rollout, sha
from ppo import CudaGames, JaxGames, torch
from train import reference_tape


def diagnose(folder, kind, n):
    info, model, params, forward = setup(folder, kind, n)
    ref = json.loads((folder / f"train-{n}.json").read_text())
    seed = ref["seed"]
    assert info["initial"] == ref["initial"]
    cg, jg = CudaGames(n), JaxGames()
    a = jg.start(seed, n)
    b = cg.start(seed, jg)
    assert torch.equal(a, b)
    torch.manual_seed(seed)
    noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    actor = Captured(model, n)
    cb, cp, ok = collect_torch(cg, b, actor, noise, True)
    assert bool(ok) and len(cb) == ref["ticks"]
    x = reference_tape(cb)
    del cb
    gumbel = jax.dlpack.from_dlpack(noise[: len(x)].contiguous())
    fn = scan_rollout(jg, forward, report_hands=True)
    jb, jp, ok, _, _ = jax.block_until_ready(
        fn(jg.s, jg.keys, jax.dlpack.from_dlpack(a), params, gumbel)
    )
    assert bool(ok)
    y = reference_tape(jb)
    assert sha(x) == ref["cuda"]["trace"] and sha(y) == ref["jax"]["trace"]
    differences = x[:, :, 125] != y[:, :, 125]
    state_errors = 0
    for t in range(0, len(x), 32):
        state_errors += int(
            np.any(x[t : t + 32, :, :125] != y[t : t + 32, :, :125], axis=2).sum()
        )
    info.update(
        seed=seed,
        cuda_trace=sha(x),
        jax_trace=sha(y),
        different_observations=state_errors,
        different_actions=int(differences.sum()),
        different_payoffs=int(np.any(array(cp) != array(jp), axis=1).sum()),
        first=[],
    )
    for lane in np.flatnonzero(differences.any(axis=0)):
        t = int(np.flatnonzero(differences[:, lane])[0])
        assert np.array_equal(x[t, lane, :125], y[t, lane, :125])
        h = np.ascontiguousarray(x[t, :, :124], dtype=np.float32)
        logits = array(actor(torch.from_numpy(h).cuda()))[lane, :87]
        other = array(jax.jit(forward)(params, j.asarray(h)))[lane, :87]
        g = array(noise[t, lane])
        ai, bi = int(x[t, lane, 125]), int(y[t, lane, 125])
        info["first"].append(
            dict(
                turn=t,
                cuda_id=ai,
                jax_id=bi,
                logit_diff=float(np.abs(logits - other).max()),
                cuda_margin=float((logits + g)[ai] - (logits + g)[bi]),
                jax_margin=float((other + g)[ai] - (other + g)[bi]),
            )
        )
    print(info, flush=True)
    (folder / "trace_check.json").write_text(json.dumps(info, indent=2) + "\n")
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    diagnose(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
