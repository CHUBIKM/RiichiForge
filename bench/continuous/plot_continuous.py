"""Generate bilingual sustained-throughput and stability figures from audited records."""

import argparse
from pathlib import Path
import sys

from audit_continuous import audit, read, HERE, DATA, KINDS, BACKENDS

sys.path.insert(0, str(HERE.parent / "figures"))
from render import render  # noqa: E402


def speed(summary):
    out = []
    study = [r for r in summary["runs"] if r["condition"] == "low"]
    for r, y in zip(study, [57, 50.5, 44, 34, 27.5, 21], strict=True):
        for x, k in [(40, "learner"), (129, "full")]:
            ratio = r["speed"][k]
            assert 0 < ratio < 3
            items = [
                x,
                y,
                round(13 * ratio, 4),
                f"{ratio:.2f}",
                *(f"{r[m][k] / 1e6:.3f}" for m in BACKENDS),
            ]
            out.append(r"\rate" + "".join("{" + str(q) + "}" for q in items))
    return "\n".join(out)


def curves(root):
    out = []
    for x, k in zip((24, 122), KINDS):
        for col, style in zip(BACKENDS, ("solid", "dashed")):
            for n, y, label, color in (
                (8192, 71, "base", "rust"),
                (8192, 71, "low", "forge"),
                (512, 20, "low", "forge"),
                (512, 20, "anchor", "pine"),
            ):
                hist = read(root / label / f"{k}-{n}-93011.json")["history"]
                sco = []
                for i, z in enumerate(hist):
                    r = z[col]
                    pct = (
                        (r["wins"] / r["hands"] - 0.70) / 0.20
                        if n == 8192
                        else (r["open_seats"] / (4 * r["hands"]) - 0.10) / 0.40
                    )
                    assert 0 <= pct <= 1, (n, k, i, pct)
                    sco.append(f"({74 * i / (len(hist) - 1):.4f},{32 * pct:.4f})")
                out.append(
                    rf"\curve{{{x}}}{{{y}}}{{{color}}}{{{style}}}{{{' '.join(sco)}}}"
                )
    return "\n".join(out)


def make(root, stats, dest, pdf=None):
    dest.mkdir(exist_ok=True, parents=True)
    if pdf:
        pdf.mkdir(exist_ok=True, parents=True)
    render(
        speed(stats),
        dest,
        "continuous-ppo",
        (
            "Sustained decision throughput with persistent Adam state",
            "保留 Adam 状态的持续训练吞吐量",
        ),
        HERE / "speed.tex",
        pdf_dir=pdf,
    )
    render(
        curves(root),
        dest,
        "ppo-stability",
        (
            "Win rates and call behavior across independent updates",
            "独立训练时和牌率与副露率的变化",
        ),
        HERE / "trend.tex",
        pdf_dir=pdf,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--dest", type=Path, default=HERE.parents[1] / "docs/figures")
    p.add_argument("--pdf-dir", type=Path)
    args = p.parse_args()
    make(args.data, audit(args.data)[0], args.dest, args.pdf_dir)
