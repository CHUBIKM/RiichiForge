"""Bilingual data-driven figure using the project LaTeX style."""

import sys
from pathlib import Path

from audit_tx import ROOT, SIZES, ARMS, audit

sys.path.append(str(ROOT / "bench/tenhou"))
from plot_speed import render_series


def series(report):
    lines = []

    def add(y, origin, unit, d, center, color):
        low, mid, high = (origin + unit * v for v in (d["low"], center, d["high"]))
        assert origin < low <= mid <= high < origin + 51
        lines.append(
            r"\estimate"
            + "".join(
                "{" + str(a) + "}" for a in (low, y, high, mid, f"{center:.2f}", color)
            )
        )

    for y, key in zip((51, 43, 35, 27, 19), ARMS):
        d = report["8192"]["fixed"][key]["seconds"]
        add(y, 31, 4.8, d, d["median"], "forge" if key == "full" else "ink")
    for y, n in zip((48, 35, 22), SIZES):
        d = report[str(n)]["live"]
        add(y, 114, 25, d["per_update"], d["speedup"], "forge")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    render_series(
        series(audit()),
        ROOT / "docs/figures",
        "transformer",
        420,
        "Transformer PPO learner time and relative throughput",
        "Transformer PPO 学习耗时与相对吞吐量",
        template=Path(__file__).with_name("figure.tex"),
    )
