"""Generate two vector figure languages from the audited synthetic measurements."""

import argparse
from pathlib import Path
import math
import sys

from audit import audit, HERE, DEFAULT

sys.path.insert(0, str(HERE.parent / "figures"))
from render import render  # noqa: E402


def plot(rows, dest, pdf_dir=None, *, open_hands=False, fast=False):
    metrics = ("inference", "learner", "end_to_end")
    low = min(
        -1, math.floor(math.log2(min(row[m]["low"] for m in metrics for row in rows)))
    )
    high = max(
        2, math.ceil(math.log2(max(row[m]["high"] for m in metrics for row in rows)))
    )

    def xpos(r):
        return f"{1 + 32 * (math.log2(r) - low) / (high - low):.4f}"

    ticks = ",".join(f"{xpos(2**k)}/{2**k:g}" for k in range(low, high + 1))
    constants = r"\def\ticks{" + ticks + r"}\def\equalx{" + xpos(1) + "}\n"
    shift = 16 if open_hands else 0
    if open_hands:
        constants += "\\def\\openbench{1}\n"
    if fast:
        assert open_hands
        constants += "\\def\\fastbench{1}\n"
    values = []
    for row, y in zip(rows, [83, 76.5, 70, 61, 54.5, 48, 39, 32.5, 26], strict=True):
        values.append(
            rf"\rowname{{{y}}}{{{row['tables']:,}}}{{{100 * row['cuda_win']:.2f}}}"
        )
        if open_hands:
            values.append(
                rf"\node[anchor=east] at (65,{y}) {{{100 * row['seat_rate']:.2f}\%}};"
            )
        if fast and row["model"] in ("mlp", "resnet"):
            previous = xpos(row["previous_inference_ratio"])
            current = xpos(row["inference"]["ratio"])
            values.append(rf"\prior{{{y}}}{{{previous}}}{{{current}}}")
        for start, metric in zip((54, 106, 158), metrics):
            z = row[metric]
            args = (
                start + shift,
                y,
                xpos(z["low"]),
                xpos(z["high"]),
                xpos(z["ratio"]),
                f"{z['ratio']:.2f}",
            )
            values.append(r"\datum" + "".join("{" + str(t) + "}" for t in args))
    dest.mkdir(exist_ok=True, parents=True)
    if pdf_dir:
        pdf_dir.mkdir(exist_ok=True, parents=True)
    render(
        "\n".join(values),
        dest,
        "fast-infer" if fast else "open-ppo" if open_hands else "heuristic-ppo",
        (
            "FP32 inference and online PPO with learned calls",
            "FP32 前向与自主副露 PPO 性能对比",
        )
        if fast
        else (
            "Open-hand self-play and paired throughput relative to native JAX",
            "自主副露负载下的和牌率、副露率及三阶段吞吐倍率",
        )
        if open_hands
        else (
            "Paired inference, learning and online throughput on synthetic self-play",
            "合成数据上纯推理、同轨迹学习及端到端自博弈训练的配对吞吐倍率",
        ),
        HERE / "figure.tex",
        constants=constants,
        pdf_dir=pdf_dir,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--dest", type=Path, default=HERE.parents[1] / "docs/figures")
    p.add_argument("--pdf-dir", type=Path)
    a = p.parse_args()
    plot(audit(a.data)["efficient"]["results"], a.dest, a.pdf_dir)
