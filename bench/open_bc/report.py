"""Build the Chinese technical brief and the bilingual throughput plot."""

import argparse
from pathlib import Path
import shutil
import tempfile

from audit_open import DEFAULT, HERE, audit_open
from plot import plot
from render import STYLE, compile_tex


def macro(name, value):
    return "\\newcommand{\\" + name + "}{" + value + "}\n"


def rows(items):
    return "\n".join(" & ".join(str(c) for c in row) + r" \\" for row in items)


def pc(value):
    return f"{value * 100:.2f}" + r"\%"


def name(k):
    return dict(mlp="MLP", resnet="ResNet", transformer="Transformer")[k]


def rate_rows(full):
    return macro(
        "ratesRows",
        rows(
            [
                [name(r["model"]) if r["tables"] == 512 else "", f"{r['tables']:,}"]
                + [
                    f"{r[m][k] / 1e6:.3f}"
                    for m in ("inference", "learner", "end_to_end")
                    for k in ("cuda", "jax")
                ]
                for r in full
            ]
        ),
    )


def tables(data):
    full = data["results"]
    large = [r for r in full if r["tables"] == 8192]
    values = rate_rows(full)
    values += macro(
        "callsRows",
        rows(
            [
                [name(r["model"])]
                + [f"{r[k]:,}" for k in ("cuda_hands", "chi", "pon", "kan")]
                + [pc(r[k]) for k in ("seat_rate", "any_exposed", "uptake")]
                for r in large
            ]
        ),
    )
    hold = data["holdout"]
    values += macro("offerCount", f"{hold['total']:,}")
    values += macro("baseBrier", f"{hold['models']['mlp']['constant_brier']:.4f}")
    policies = []
    for k, row in data["fresh"].items():
        h = hold["models"][k]
        policies.append(
            [
                name(k),
                pc(h["given_call"]),
                pc(h["given_pass"]),
                f"{h['brier']:.4f}",
                pc(row["rate"]),
                pc(row["low"]) + "--" + pc(row["high"]),
            ]
        )
    values += macro("policyRows", rows(policies))
    values += macro(
        "pairRows",
        rows(
            [
                [name(r["model"])]
                + [
                    f"{r[k]:,}"
                    for k in (
                        "cuda_decisions",
                        "jax_decisions",
                        "matching_games",
                        "matching_pay",
                    )
                ]
                + [f"{r[k]:.2e}" for k in ("first_loss_error", "weight_rmse")]
                for r in large
            ]
        ),
    )
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = audit_open(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        plot(data["results"], work, work, open_hands=True)
        shutil.copy(STYLE, work / "style.tex")
        shutil.copy(HERE / "report.tex", work / "report.tex")
        (work / "numbers.tex").write_text(tables(data), encoding="utf-8")
        compile_tex(work, "report", 2)
        shutil.copyfile(work / "report.pdf", args.out / "open-ppo.zh-CN.pdf")
        shutil.copyfile(work / "open-ppo.pdf", args.out / "open-ppo.pdf")


if __name__ == "__main__":
    main()
