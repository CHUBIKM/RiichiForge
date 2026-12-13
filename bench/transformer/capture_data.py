"""Recreate each paired on-policy rollout with the original trained Transformer."""

from pathlib import Path
import sys
import json

from bridge import Captured, setup
from train import reference_tape
from ppo import torch, JaxGames, CudaGames
from online import array, sha, collect_torch


def capture(folder, out, n):
    info, net, _, _ = setup(folder, "transformer", n)
    prior = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / f"results/deep-2026-12-13/transformer/norm-{n}.json"
        ).read_text()
    )
    assert info["initial"] == prior["initial"]
    seed = prior["seed"]
    game = CudaGames(n)
    ref = JaxGames()
    a = ref.start(seed, n)
    b = game.start(seed, ref)
    assert torch.equal(a, b)
    torch.manual_seed(seed)
    noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    buf, pay, ok = collect_torch(game, b, Captured(net, n), noise, True)
    assert bool(ok)
    trace = sha(reference_tape(buf))
    assert trace == prior["cuda"]["trace"] and sha(array(pay)) == prior["cuda"]["pay"]
    steps = int((buf[:, :, 37:124].sum(2) > 0).sum())
    hist = game.e.stats()[:, 18:28].sum(0).tolist()
    assert steps == prior["cuda"]["steps"] and sum(hist) == prior["cuda"]["hands"]
    info.update(
        trace=trace,
        pay=sha(array(pay)),
        seed=seed,
        count=steps,
        hist=hist,
        ticks=len(buf),
    )
    torch.save(
        dict(buf=buf.cpu(), pay=pay.cpu(), dealer=game.dealer.cpu()),
        out / f"buffer-{n}.pt",
    )
    (out / f"data-{n}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(n, steps, hist, trace, flush=True)
    game.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    capture(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
