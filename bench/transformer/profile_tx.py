from collections import Counter
from pathlib import Path
import sys
import json
from work import Work
from ppo import torch


def profile(w, mode):
    g = w.learner(mode, True)
    b = w.fill(g)
    with torch.no_grad():
        diff = g.model(b[:, :124]) - w.net(b[:, :124])
        print("out", mode, int((diff != 0).sum()), float(diff.abs().max()))
    for _ in range(5):
        g.graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(15):
            g.graph.replay()
        torch.cuda.synchronize()
    calls, times = Counter(), Counter()
    for e in p.events():
        if str(e.device_type).endswith("CUDA"):
            calls[e.name] += 1
            times[e.name] += e.device_time_total / 15
    assert calls["ppo_grad"] == 15 and not g.fast.coeff[4]
    print(mode, sum(times.values()), sum(calls.values()) / 15)
    for k, v in times.most_common(22):
        print(round(v, 3), calls[k] / 15, k[:105])
    return dict(
        mode=mode,
        microseconds=sum(times.values()),
        events=[[k, v, calls[k] / 15] for k, v in times.most_common()],
    )


if __name__ == "__main__":
    w = Work(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    for name in sys.argv[4:]:
        result = profile(w, name)
        (Path(sys.argv[2]) / f"profile-{name}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
