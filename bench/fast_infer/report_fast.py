"""Build the FP32 inference study and the standalone bilingual chart."""

import argparse
from pathlib import Path
import shutil
import tempfile

from audit_fast import audit, HERE, DEFAULT, BASE
from plot import plot
from report import macro, rows, name, pc, rate_rows
from render import STYLE, compile_tex


def numbers(data):
    cases = data["results"]
    focus = [r for r in cases if "ablation" in r]
    large = [r for r in cases if r["tables"] == 8192]
    out = rate_rows(cases)
    out += macro("logpDiff", f"{data['resnet_512']['logp_max']:.2e}")
    out += macro("updateDiff", f"{100 * data['resnet_512']['relative_l2']:.3f}" + r"\%")
    out += macro("aheadCount", str(sum(r["inference"]["ratio"] > 1 for r in focus)))
    for k, r in zip(("mlp", "res"), large[:2], strict=True):
        out += macro(k + "Before", rf"{r['previous_inference_ratio']:.2f}$\times$")
        out += macro(k + "After", rf"{r['inference']['ratio']:.2f}$\times$")
    cells = []
    for row in focus:
        a = row["ablation"]
        cells.append(
            [name(row["model"]), f"{row['tables']:,}"]
            + [f"{a[k]:.2f}" for k in ("original_us", "middle_us", "optimized_us")]
            + [
                rf"{a['speedup']:.2f}$\times$",
                f"{a['pack_us']:.1f}",
                f"{a['max_error']:.2e}",
            ]
        )
    out += macro("ablationRows", rows(cells))
    out += macro(
        "checkRows",
        rows(
            [
                [
                    name(r["model"]),
                    f"{r['cuda_seconds']:.3f}",
                    f"{r['jax_seconds']:.3f}",
                    pc(r["cuda_learning_share"]),
                    f"{r['matching_games']:,}",
                    f"{r['matching_pay']:,}",
                    f"{r['weight_rmse']:.2e}",
                ]
                for r in large
            ]
        ),
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    stats = audit(a.data, a.base)
    a.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        plot(stats["results"], work, work, open_hands=True, fast=True)
        shutil.copyfile(STYLE, work / "style.tex")
        shutil.copyfile(HERE / "report.tex", work / "report.tex")
        (work / "numbers.tex").write_text(numbers(stats), encoding="utf-8")
        compile_tex(work, "report", 2)
        shutil.copyfile(work / "report.pdf", a.out / "fast-infer.zh-CN.pdf")
        shutil.copyfile(work / "fast-infer.pdf", a.out / "fast-infer.pdf")


if __name__ == "__main__":
    main()
