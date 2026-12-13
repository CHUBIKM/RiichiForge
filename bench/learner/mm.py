"""Small GEMM and reduction choices on the allocated GPU."""

from ppo import torch
from train_pair import settings

settings(8192, 2)


def bench(label, f):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(5):
            f()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            for _ in range(8):
                f()
        for _ in range(8):
            graph.replay()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(60):
            graph.replay()
        b.record()
        b.synchronize()
        print(label, round(a.elapsed_time(b) * 1000 / (8 * 60), 3))


x = torch.randn((8192, 256), device="cuda")
y = torch.randn_like(x)
b = torch.randn((256,), device="cuda")
w = torch.randn((256, 256), device="cuda")
bench("dw", lambda: y.t() @ x)
bench("split2", lambda: torch.cat([y[:, :128].t() @ x, y[:, 128:].t() @ x]))
for d in [1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 384, 512]:
    yp = torch.randn((8192, 256 + d), device="cuda")
    bench("pad" + str(d), lambda: yp.t() @ x)
for s in (2, 4, 8, 16, 32, 64, 128):
    bench(
        "bmm" + str(s),
        lambda: torch.bmm(y.view(s, -1, 256).transpose(1, 2), x.view(s, -1, 256)).sum(
            0
        ),
    )
    bench("db" + str(s), lambda: y.view(s, -1, 256).sum(1).sum(0))
bench("mm", lambda: torch.addmm(b, x, w.t()))
bench("db", lambda: y.sum(0))
v = torch.ones((8192,), device="cuda")
bench("dbmv", lambda: y.t() @ v)
