"""Plot paired high-win performance, with extrema over the timed trials."""

import math

from audit_neural import ROOT, DEFAULT, SIZES, audit
from plot_speed import render_series


def series(report):
    rows = []
    for n, y in zip(SIZES, (43, 32, 21)):
        g = report[str(n)]
        score = g["inference"]["mahjax_jax"]
        ppo = g["train_pair"]
        native = g["native_update"]["speedup"]
        for x, mid, s in (
            (17, score["speedup"], score["paired"]),
            (71, ppo["speedup"], ppo["by_update"]),
            (125, native["median"], native),
        ):
            assert 0 < s["low"] <= mid <= s["high"]
            rows.append((x, y, mid, s))
    limit = math.ceil(max(s["high"] for _, _, _, s in rows))
    result = []
    for x, y, mid, s in rows:
        positions = [x + 42 * v / limit for v in (s["low"], mid, s["high"])]
        result.append(
            r"\estimate"
            + "".join("{" + str(v) + "}" for v in (y, *positions, f"{mid:.2f}"))
        )
    return "\n".join(result) + "\n", limit


if __name__ == "__main__":
    data, limit = series(audit(DEFAULT))
    render_series(
        data,
        ROOT / "docs/figures",
        "neural",
        414,
        "High-win inference and PPO throughputs relative to MahJax",
        "高和牌率推理与 PPO 训练相对 MahJax 的吞吐倍率",
        r"\def\xmax{" + str(limit) + "}",
    )
