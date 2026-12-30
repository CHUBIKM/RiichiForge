"""Build all RiichiForge figures, or verify the audited release without TeX."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from render import ROOT, STYLE, compile_tex, render

sys.path.insert(0, str(ROOT / "bench"))
from deep.audit import audit as deep_audit
from learner.audit import audit as mlp_audit
from transformer.audit_tx import audit as tx_audit
from tenhou.audit import audit as tenhou_audit
from tenhou.audit_speed import audit as replay_audit, DEFAULT as REPLAY


BENCH = ROOT / "bench"
HERE = Path(__file__).resolve().parent
OUT = ROOT / "docs/figures"
HASHES = OUT / "release-hashes.json"
REPORT = OUT / "riichiforge-v0.6.0.pdf"
SCRIPTS = (
    "rules/charts.py",
    "rules/study_plot.py",
    "ablation/plot.py",
    "tenhou/plot_speed.py",
    "tenhou/plot_neural.py",
    "learner/plot.py",
    "deep/plot.py",
    "transformer/plot_tx.py",
    "heuristic/plot.py",
    "open_bc/plot_open.py",
    "fast_infer/plot_fast.py",
    "continuous/plot_continuous.py",
)


def overview():
    """Use the best validated path for each architecture at one fixed concurrency."""
    mlp = mlp_audit()["8192"]
    res = deep_audit()["resnet"]["8192"]
    tx = tx_audit()
    hist = json.loads((BENCH / "results/learner-2026-12-13/e2e-8192.json").read_text())[
        "reasons"
    ]
    rows = []
    for name, run, e2e, win in (
        ("MLP", mlp["fixed"], mlp["e2e"], sum(hist[1:3]) / sum(hist)),
        ("ResNet", None, res["e2e"], res["e2e"]["cuda_win"]),
        ("Transformer", tx["8192"]["fixed"], tx["e2e"], tx["e2e"]["cuda_win"]),
    ):
        if run is None:
            stage = res["learn"]
            learner = (stage["cuda"], stage["jax"], stage["interval"])
        else:
            cuda = run["full" if name == "Transformer" else "fused"]
            learner = (
                cuda["dps"]["median"] if "dps" in cuda else cuda["rate"]["median"],
                run["jax"]["dps"]["median"]
                if "dps" in run["jax"]
                else run["jax"]["rate"]["median"],
                run["jax"]["speedup"],
            )
        whole = (e2e["cuda"], e2e["jax"], e2e.get("speedup", e2e.get("interval")))
        rows.append((name, win, learner, whole))
    return rows


def inputs():
    lines, table = [], []
    for y, (name, win, left, right) in zip((45, 33.5, 22), overview()):
        fields = [name, rf"{win * 100:.2f}\%"]
        for origin, (cuda, jax, ratio), color in (
            (31, left, "ink"),
            (109, right, "forge"),
        ):
            lo, mid, hi = [ratio[k] for k in ("low", "median", "high")]
            assert 0 < lo <= mid <= hi < 3.5 and cuda > 0 and jax > 0
            args = (
                origin + 15.5 * lo,
                y,
                origin + 15.5 * hi,
                origin + 15.5 * mid,
                f"{mid:.2f}",
                color,
            )
            lines.append(r"\effect" + "".join("{" + str(v) + "}" for v in args))
            fields.extend(
                (f"{jax / 1e6:.3f}", f"{cuda / 1e6:.3f}", rf"{mid:.2f}$\times$")
            )
        table.append(" & ".join(fields) + r" \\")
    games, hands, prompts = tenhou_audit(BENCH / "results/tenhou-2026-12-13")
    timings = replay_audit(REPLAY)
    numbers = {"Games": f"{games:,}", "Hands": f"{hands:,}", "Prompts": f"{prompts:,}"}
    for k, source in (("Random", "random"), ("Sorted", "sorted")):
        for m, label in (("mahjax", "Jax"), ("cuda", "Cuda")):
            numbers[k + label] = (
                f"{timings[source]['backends'][m]['seconds']['median']:.2f}"
            )
    commands = [
        "\\newcommand{\\" + key + "}{" + value + "}" for key, value in numbers.items()
    ]
    return "\n".join(lines) + "\n", "\n".join(table) + "\n", "\n".join(commands) + "\n"


def manifest(generated):
    def hashes(files):
        return {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)
        }

    # Restrict to the release tree even in a larger research checkout.
    paths = [
        ROOT / x for x in (ROOT / "release/public-files.txt").read_text().splitlines()
    ]
    sources = [
        p
        for p in paths
        if BENCH in p.parents
        and (
            p.suffix in (".tex", ".json", ".py")
            or (
                p.parent
                in (
                    BENCH / "heuristic",
                    BENCH / "open_bc",
                    BENCH / "fast_infer",
                    BENCH / "continuous",
                    BENCH / "scaling",
                )
                and p.suffix in (".cpp", ".sh")
            )
        )
    ]
    sources.extend(
        ROOT / "python/mahjong/rl/models" / name
        for name in ("fast_inference.py", "short_ops.cu", "short_ops.py")
    )
    sources.extend(
        ROOT / "python/mahjong/rl" / name
        for name in ("mlp_ppo.py", "mlp_ppo.cu", "mlp_kernels.py", "models/paired.py")
    )
    files = [p for p in paths if OUT in p.parents and p.suffix in (".svg", ".pdf")]
    assert REPORT in files and len(files) == 38
    return {
        "sources": hashes(sources),
        "outputs": hashes(files),
        "release_inputs": hashlib.sha256("".join(generated).encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    generated = inputs()
    if args.check:
        if manifest(generated) != json.loads(HASHES.read_text()):
            raise SystemExit(
                "Performance data, sources or figures changed. Run python3 bench/figures/build.py"
            )
        print("Verified benchmark inputs, 36 SVGs and both bilingual reports.")
        return
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        env = dict(os.environ, RF_FIGURE_PDFS=temp)
        for script in SCRIPTS:
            subprocess.run(
                [sys.executable, str(BENCH / script)], cwd=ROOT, env=env, check=True
            )
        render(
            generated[0],
            OUT,
            "ppo-comparison",
            ("PPO speedups at 8,192 tables", "8,192 桌 PPO 吞吐倍率"),
            HERE / "overview.tex",
            pdf_dir=work,
        )
        shutil.copy(STYLE, work / "style.tex")
        shutil.copy(HERE / "release.tex", work / "release.tex")
        (work / "rows.tex").write_text(
            r"\newcommand{\releaseRows}{" + generated[1] + "}"
        )
        (work / "numbers.tex").write_text(generated[2])
        compile_tex(work, "release", 6)
        shutil.copyfile(work / "release.pdf", REPORT)
    HASHES.write_text(json.dumps(manifest(generated), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
