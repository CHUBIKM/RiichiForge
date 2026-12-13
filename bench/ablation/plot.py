"""Typeset paired PPO effects from the published trial records."""

from pathlib import Path
import sys

from audit import check_ppo, DEFAULT, ROOT, read

sys.path.append(str(ROOT / "bench/figures"))
from render import render

HERE = Path(__file__).resolve().parent
LABELS = [
    ("split_residual", "Split conv. epilogue*", "拆分残差块后处理*"),
    ("no_update_graph", "Uncaptured learner", "学习阶段关闭计算图"),
    ("split_relu", "Separate ReLU", "单独执行 ReLU"),
    ("split_backward", "Split input gradient", "拆分输入梯度计算"),
    ("no_rollout_graph", "Uncaptured rollout", "采集阶段关闭计算图"),
    ("no_cache", "Recompute lookahead", "重算向听与进张"),
    ("enumerate_waits", "Enumerate winning tiles", "逐张枚举听牌"),
    ("split_score", "Separate action scoring", "拆分动作评分"),
    ("general_agari", "General win test", "通用向听判和"),
    ("repeat_full", "Unmodified control", "原版复测"),
]


def main():
    result = check_ppo(read(DEFAULT / "ppo-4096.json"), 4096)
    follow = check_ppo(read(DEFAULT / "residual-4096.json"), 4096, residual=True)
    result["arms"]["split_residual"] = follow["arms"]["split_residual"]
    args = []
    for i, (key, en, zh) in enumerate(LABELS):
        row = result["arms"][key]["overhead_pct"]["total_s"]
        lo, mid, hi = [row[k] for k in ("low", "median", "high")]
        assert -2 < lo <= mid <= hi < 21
        args.append(
            r"\treatment"
            + "".join("{" + str(x) + "}" for x in [86 - 6.75 * i, en, zh, lo, mid, hi])
        )
    render(
        "\n".join(args),
        ROOT / "docs/figures",
        "ablation",
        ("CUDA ablations on 4,096 tables", "CUDA 内核消融实验"),
        HERE / "figure.tex",
        data_file="effects.tex",
    )


if __name__ == "__main__":
    main()
