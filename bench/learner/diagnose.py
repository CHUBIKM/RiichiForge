import sys
import json
from pathlib import Path
from collections import Counter

from ppo import torch
from train_pair import settings
from policy import from_bc
from mahjong.rl.mlp_ppo import GraphPPO, MB

n = int(sys.argv[3])
settings(n, 2)
model = from_bc(Path(sys.argv[1]), 2)
g = GraphPPO(model, MB, mode=sys.argv[4])
g.b[:, :124].random_(0, 2)
g.b[:, 37] = 1
g.adv.normal_()
g.target.normal_()
for i in range(10):
    g.graph.replay()
torch.cuda.synchronize()
try:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for i in range(10):
            g.graph.replay()
        torch.cuda.synchronize()
    counts = Counter()
    micros = Counter()
    for e in p.events():
        if str(e.device_type).endswith("CUDA"):
            counts[e.name] += 1
            micros[e.name] += e.device_time_total / 10
    print("total", sum(micros.values()), sum(counts.values()) / 10)
    for k, v in micros.most_common(24):
        print(round(v, 2), counts[k] / 10, k[:115])
    (Path(sys.argv[2]) / (sys.argv[4] + "-profile.json")).write_text(
        json.dumps([(k, v, counts[k] / 10) for k, v in micros.most_common()], indent=1)
    )
except Exception as e:
    print(e)


def bench(label, f):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            f()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            for _ in range(5):
                f()
        for _ in range(8):
            graph.replay()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(64):
            graph.replay()
        b.record()
        b.synchronize()
        print(label, round(a.elapsed_time(b) * 1000 / (5 * 64), 3))


for i, o in [(124, 256), (128, 256), (256, 256), (256, 88), (256, 96), (256, 128)]:
    x = torch.randn((8192, i), device="cuda")
    w = torch.randn((o, i), device="cuda")
    y = torch.randn((8192, o), device="cuda")
    b = torch.zeros(o, device="cuda")
    print("size", i, o)
    bench("fwd", lambda: torch.nn.functional.linear(x, w, b))
    bench("bias + relu", lambda: torch._addmm_activation(b, x, w.t()))
    bench("dw", lambda: y.t() @ x)
    bench("dx", lambda: y @ w)
    bench("db", lambda: y.sum(0))
