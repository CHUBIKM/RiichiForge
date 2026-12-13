"""Rebuild standalone bilingual XeLaTeX plots from verified batch measurements."""

from pathlib import Path
import sys

from audit_speed import DEFAULT, ROOT, SIZES, audit

sys.path.append(str(ROOT / "bench/figures"))
from render import render as draw


def series(report):
    lines = []
    for name, y in zip(("mahjax", "cpu", "cuda"), (49, 35, 21)):
        for i, order in enumerate(("random", "sorted")):
            s = report[order]["backends"][name]["seconds"]
            assert s["max"] < 55
            args = [
                y + 2.6 - 5.2 * i,
                s["min"],
                s["median"],
                s["max"],
                i,
                ("ink", "forge")[i],
            ]
            lines.append(r"\marktime" + "".join("{" + str(x) + "}" for x in args))
    coords = []
    peak = max(
        (report["capacity"][f"{n}/64"]["median"], n) for n in SIZES if n != 50000
    )
    for n in SIZES:
        if n == 50000:  # two batches per trial, kept in the separate block-size control
            continue
        s = report["capacity"][f"{n}/64"]
        x = 106 + n / 1024
        lo, mid, hi = (14 + 1.05 * s[k] / 1e6 for k in ("min", "median", "max"))
        assert hi < 56
        coords.append(f"({x},{mid})")
        lines.append(r"\sample" + "".join("{" + str(v) + "}" for v in [x, lo, mid, hi]))
        if n == peak[1]:
            lines.append(
                r"\node[anchor=south,font=\typesize{8.5}] at "
                + f"({x},{hi + 0.9}) {{{peak[0] / 1e6:.2f}}};"
            )
    lines.insert(0, r"\draw[forge,line width=.63pt] " + "--".join(coords) + ";")
    return "\n".join(lines) + "\n"


def render(report, dest):
    render_series(
        series(report),
        dest,
        "speed",
        465,
        "Tenhou replay time and CUDA batch throughput",
        "天凤十万场回放耗时与 CUDA 单批吞吐量",
    )


def render_series(values, dest, stem, height, en, zh, constants="", template=None):
    # Kept for existing scripts. SVG height is now calculated from the PDF.
    draw(
        values,
        dest,
        "tenhou-" + stem,
        (en, zh),
        template or Path(__file__).with_name(stem + ".tex"),
        constants,
    )


if __name__ == "__main__":
    render(audit(DEFAULT), ROOT / "docs/figures")
