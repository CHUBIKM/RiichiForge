"""Count legal calls by seat and hand on hash-matched, untimed rollouts."""

import os
from pathlib import Path
import sys
import json

import numpy as np


def describe(tape, hand_index, hands):
    """Use the hand ordinal before each action. Multiple calls at one seat count once."""
    ticks, n, width = tape.shape
    assert width == 126 and hand_index.shape == (ticks, n)
    action_counts = np.zeros(87, np.int64)
    forced = offer = declined = wins_offered = 0
    # See the 64-wall bound in bench/rules/ppo.py.
    per_seat = np.zeros((n, 64, 4), np.int32)
    per_hand = np.zeros((n, 64), bool)
    first_offers = np.zeros(2, np.int64)
    for t in range(0, ticks, 32):
        x = tape[t : t + 32].reshape(-1, width)
        mask = x[:, 37:124]
        live = mask.sum(1)
        ids = np.flatnonzero(live)
        a = x[ids, 125].astype(np.int64)
        seat = x[ids, 124].astype(np.int64)
        h = hand_index[t : t + 32].reshape(-1)[ids].astype(np.int64)
        table = ids % n
        assert (
            (0 <= seat) & (seat < 4) & (0 <= h) & (h < 64) & (0 <= a) & (a < 87)
        ).all()
        assert mask[ids, a].all()
        per_hand[table, h] = True
        action_counts += np.bincount(a, minlength=87)
        wins_offered += int(mask[:, 73:75].any(1).sum())
        forced += int((live == 1).sum())
        available = mask[ids, 75:84].any(1)
        call = (a >= 75) & (a <= 83)
        assert np.all(~available | call | (a == 84))
        offer += int(available.sum())
        declined += int((available & (a == 84)).sum())
        np.add.at(per_seat, (table[call], h[call], seat[call]), 1)
        # 13 concealed tiles identify unopened opportunities in the absence of self-kans.
        closed = available & (x[ids, :37].sum(1) == 13)
        first_offers += (int(closed.sum()), int((closed & call).sum()))
    assert int(per_hand.sum()) == hands
    assert not np.any((~per_hand[:, :-1]) & per_hand[:, 1:])
    calls = per_seat[per_hand]
    assert calls.max() <= 4
    return dict(
        action_counts=action_counts.tolist(),
        forced=forced,
        calls_offered=offer,
        declined=declined,
        open_calls=int(calls.sum()),
        seat_hist=np.bincount(calls.ravel(), minlength=5).tolist(),
        hand_hist=np.bincount((calls > 0).sum(1), minlength=5).tolist(),
        wins_offered=wins_offered,
        full_hand_offers=first_offers.tolist(),
    )


def replay(folder, n):
    from compare import Captured, make_pair
    from ppo import CudaGames, JaxGames, torch
    from online import sha, array, collect_torch
    from train import reference_tape

    class TaggedGames(CudaGames):
        def poll(self, actions):
            self.ordinals.append(self.e.frames[:, 90].clone())
            return super().poll(actions)

    ref = json.loads((folder / f"train-{n}.json").read_text())
    info, net, _, _ = make_pair(folder, folder.name, n)
    assert ref["initial"] == info["initial"]
    seed = ref["seed"]
    jg, cg = JaxGames(), TaggedGames(n)
    try:
        state = jg.start(seed, n)
        first = cg.start(seed, jg)
        assert torch.equal(state, first)
        torch.manual_seed(seed)
        noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
        cg.ordinals = []
        buf, pay, ok = collect_torch(cg, first, Captured(net, n), noise, True)
        assert bool(ok)
        counters = array(cg.e.stats())
        assert not counters[:, 0].any() and counters[:, 1].all()
        hist = counters[:, 18:28].sum(0).tolist()
        tape = reference_tape(buf)
        ordinals = array(torch.stack(cg.ordinals))
        original = ref["cuda"]
        assert sha(tape) == original["trace"] and sha(array(pay)) == original["pay"]
        assert sum(hist) == original["hands"] and sum(hist[1:3]) == original["wins"]
        assert int(counters[:, 2].sum()) == original["steps"]
    finally:
        cg.e.close()
    metrics = describe(tape, ordinals, sum(hist))
    assert sum(metrics["action_counts"]) == original["steps"]
    data = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        kind=folder.name,
        batch=n,
        seed=seed,
        initial=ref["initial"],
        trace=original["trace"],
        pay=original["pay"],
        hist=hist,
        **metrics,
    )
    print(
        folder.name,
        n,
        "calls",
        data["open_calls"],
        "seat_hist",
        data["seat_hist"],
        flush=True,
    )
    (folder / f"actions-{n}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "heuristic"))
    from ppo import torch

    for n in map(int, sys.argv[2:]):
        for kind in ("mlp", "resnet", "transformer"):
            replay(Path(sys.argv[1]) / kind, n)
            torch.cuda.empty_cache()
