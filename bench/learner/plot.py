"""Regenerate the bilingual learner comparison using the project's XeLaTeX style."""

from pathlib import Path
import sys
from audit import ROOT, SIZES, audit

sys.path.append(str(ROOT / "bench/tenhou"))
from plot_speed import render_series


def chart(report):
    lines = []

    def point(y, origin, scale, data, middle, color):
        assert 0 < data["low"] <= middle <= data["high"]
        coords = [
            origin + scale * value for value in (data["low"], data["high"], middle)
        ]
        args = (coords[0], y, coords[1], coords[2], f"{middle:.2f}", color)
        lines.append(r"\estimate" + "".join("{" + str(x) + "}" for x in args))

    for y, k in zip((50, 40, 30, 20), ("eager", "graph", "jax", "fused")):
        d = report["8192"]["fixed"][k]["dps"]
        m = {k: v / 1e6 for k, v in d.items()}
        point(y, 31, 3, m, m["median"], "forge" if k == "fused" else "ink")
    for y, n in zip((48, 35, 22), SIZES):
        a = report[str(n)]["live"]
        point(y, 114, 25, a["paired"], a["speedup"], "forge")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    render_series(
        chart(audit()),
        ROOT / "docs/figures",
        "learner",
        420,
        "Fixed and live PPO learner throughput",
        "固定轨迹和在线自博弈的 PPO 学习吞吐",
        template=Path(__file__).with_name("figure.tex"),
    )
