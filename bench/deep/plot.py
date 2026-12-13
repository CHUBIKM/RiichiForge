"""Regenerate paired throughput estimates and ranges with XeLaTeX."""

import sys
from pathlib import Path
from audit import ROOT, KINDS, SIZES, audit

sys.path.append(str(ROOT / "bench/tenhou"))
from plot_speed import render_series


def series(data):
    lines = []
    for i, kind in enumerate(KINDS):
        for idx, n in enumerate(SIZES):
            y = 67 - 30 * i - 8.5 * idx
            for x, name in zip((35, 83, 131), ("replay", "learn", "e2e")):
                arm = data[kind][str(n)][name]
                low, high = arm["interval"]["low"], arm["interval"]["high"]
                assert 0 < low <= arm["rate"] <= high < 2.18
                args = (
                    x + low * 17,
                    y,
                    x + high * 17,
                    x + arm["rate"] * 17,
                    f"{arm['rate']:.2f}",
                    ("forge", "ink")[i],
                )
                lines.append(r"\point" + "".join("{" + str(v) + "}" for v in args))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    render_series(
        series(audit()),
        ROOT / "docs/figures",
        "deep",
        535,
        "ResNet and Transformer throughput compared with MahJax",
        "ResNet 和 Transformer 吞吐量与 MahJax 的对比",
        template=Path(__file__).with_name("figure.tex"),
    )
