"""Render the paired one-update comparison with XeLaTeX and Poppler."""

from pathlib import Path
import sys

from audit_study import online

sys.path.append(str(Path(__file__).resolve().parents[1] / "figures"))
from render import ROOT, render


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    data = ROOT / "bench/results/workloads-2026-12-12"
    names = ("mahjax_torch", "mahjax_jax", "cpu_torch", "cuda_torch")
    points = []
    for x, n in ((42, 512), (109, 4096)):
        rates = online(data, n)["rates"]
        for i, name in enumerate(names):
            v = rates[name]["ppo"]
            assert 0 < v["low"] <= v["median"] <= v["high"] < 2.21e6
            args = (
                x,
                43 - 8 * i,
                v["low"] / 1e6,
                v["median"] / 1e6,
                v["high"] / 1e6,
                "forge" if i == 3 else "ink",
            )
            points.append(r"\point" + "".join("{" + str(a) + "}" for a in args))
    render(
        "\n".join(points),
        ROOT / "docs/figures",
        "workloads",
        ("Throughput of one PPO update", "单次 PPO 更新吞吐量"),
        Path(__file__).with_name("workloads.tex"),
        data_file="rates.tex",
    )


if __name__ == "__main__":
    main()
