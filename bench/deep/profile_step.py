"""CUDA-event kernel breakdown for a full minibatch from a high-win rollout."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

from bridge import Captured, setup
from online import collect_torch
from ppo import CudaGames, JaxGames, torch
from mahjong.rl.mlp_ppo import GraphPPO, MB


def run(folder, kind, n):
    info, model, _, _ = setup(folder, kind, n)
    game = CudaGames(n)
    ref = JaxGames()
    seed = 79231
    ref.start(seed, n)
    first = game.start(seed, ref)
    torch.manual_seed(seed)
    noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    buf, pay, ok = collect_torch(game, first, Captured(model, n), noise, True)
    assert bool(ok)
    count = int((buf[:, :, 37:124].sum(2) > 0).sum())
    rng = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.stack(
        [torch.randperm(count, device="cuda", generator=rng) for _ in range(2)]
    )
    g = GraphPPO(deepcopy(model).specialize(), count)
    g.update(buf, pay, game.dealer, perm)
    g.reset(model)
    g.ids.copy_(perm[0, :MB])
    torch.cuda.synchronize()
    repeats = 10
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        for _ in range(repeats):
            g.graph.replay()
        torch.cuda.synchronize()
    assert not g.fast.coeff[4].item()
    times = Counter()
    calls = Counter()
    for e in profile.events():
        if str(e.device_type).endswith("CUDA"):
            calls[e.name] += 1
            times[e.name] += e.device_time_total / repeats
    assert calls["ppo_grad"] == calls["clipped_adam"] == repeats
    info.update(
        minibatch=MB,
        prompts=count,
        microseconds=sum(times.values()),
        replays=repeats,
        events=[[k, v, calls[k] / repeats] for k, v in times.most_common()],
    )
    print(kind, info["microseconds"], sum(calls.values()) / repeats, flush=True)
    for k, v in times.most_common(10):
        print(round(v, 2), calls[k] / repeats, k[:85])
    (folder / "profile.json").write_text(json.dumps(info, indent=2) + "\n")
    game.e.close()


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
