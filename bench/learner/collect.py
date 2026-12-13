"""Freeze one real on-policy update per shape, never the Tenhou action tapes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ppo import CudaGames, JaxGames, torch
from online import collect_torch
from policy import from_bc, weights
from train_pair import settings

REF = Path(__file__).resolve().parents[1] / "results/tenhou-policy-2026-12-13"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("batch", type=int)
    p.add_argument("--seed", type=int, default=79231)
    args = p.parse_args()
    n, seed = args.batch, args.seed
    info = settings(n, 2)
    info["torch"] = str(torch.__version__)
    jg, cg = JaxGames(), CudaGames(n)
    a = jg.start(seed, n)
    b = cg.start(seed, jg)
    assert torch.equal(a, b)
    model = from_bc(args.model, 2)
    torch.manual_seed(seed)
    noise = torch.empty((2560, n, 87), device="cuda").exponential_().log_().neg_()
    buf, pay, ok = collect_torch(cg, b, model, noise, True)
    assert bool(ok)
    steps = int((buf[:, :, 37:124].sum(2) > 0).sum())
    trace = hashlib.sha256()
    data = buf.cpu()
    for t in range(0, len(data), 64):
        trace.update(data[t : t + 64, :, :126].numpy().astype(np.int8).tobytes())
    hist = cg.e.stats()[:, 18:28].sum(0).tolist()
    info.update(
        steps=steps,
        seed=seed,
        ticks=len(buf),
        initial=weights(model),
        reasons=hist,
        trace=trace.hexdigest(),
        pay=hashlib.sha256(pay.cpu().contiguous().numpy()).hexdigest(),
    )
    if seed == 79231:
        prev = json.loads((REF / f"native_update-{n}.json").read_text())
        for key in ("steps", "ticks", "initial", "reasons"):
            assert info[key] == prev[key], key
        for key in ("trace", "pay"):
            assert info[key] == prev["measurements"][1]["cuda"][key], key
    path = args.dest / f"data-{n}-{seed}"
    print("verified", info, flush=True)
    torch.save(
        dict(buf=data, pay=pay.cpu(), dealer=cg.dealer.cpu(), info=info),
        path.with_suffix(".pt"),
    )
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    cg.e.close()


if __name__ == "__main__":
    main()
