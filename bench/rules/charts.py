"""Recompute verified data and build the LaTeX figures, PDF and README SVGs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree

from audit import audit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "bench/results/2026-12-12"
TEX = ROOT / "bench/rules/latex"
OUT = ROOT / "docs/figures"
PAGES = ("throughput", "environment", "ppo", "time")
PDF = "riichiforge-benchmarks.pdf"
MANIFEST = "figure-hashes.json"


def measure():
    pairs = sorted(int(path.stem.split("-")[1]) for path in DATA.glob("pair-*.json"))
    result = audit(DATA, 1025, pairs, 1026)
    env = sorted((r for r in result["datasets"] if not r["expert"]), key=lambda r: r["n"])
    ppo = sorted(result["paired_ppo"], key=lambda r: r["batch"])
    if [r["batch"] for r in ppo] != [1024, 2048, 4096, 8192]:
        raise ValueError("incomplete or duplicate PPO batches")
    if [r["n"] for r in env] != [512, 4096, 16384]:
        raise ValueError("incomplete or duplicate environment batches")
    for r in env:
        if [len(r["times_s"][k]) for k in ("jax", "cpu", "cuda")] != [5, 3, 5] or r[
            "workers"
        ] != 16:
            raise ValueError("unexpected environment repetitions or thread count")
    for r in ppo:
        if (
            r["seed"] != 8028
            or r["weights"] != 120408
            or len(r["updates"]) != 5
            or "RTX PRO 6000 Blackwell" not in r["device"]
        ):
            raise ValueError("unexpected paired PPO configuration")
        for name in ("jax", "cuda"):
            if r[name]["decisions"] != sum(u[name]["n"] for u in r["updates"][1:]):
                raise ValueError("mismatched decision count")
    return result, env, ppo


def write_data(work):
    """Only numeric inputs cross into TeX. All rates use millions of decisions per second."""
    result, env, ppo = measure()
    data = []

    def macro(name, value):
        data.append("\\def\\" + name + "{" + str(value) + "}")

    def table(name, header, rows):
        lines = [header] + [" ".join(f"{x:.11g}" for x in row) for row in rows]
        (work / (name + ".dat")).write_text("\n".join(lines) + "\n", encoding="ascii")

    def tablerow(fields):
        return " & ".join(fields) + r" \\"

    e = next(r for r in env if r["n"] == 4096)
    p = next(r for r in ppo if r["batch"] == 4096)
    a, b = p["jax"], p["cuda"]
    rates = [(e["jax"], e["cuda"]), (a["rollout_dps"], b["rollout_dps"]), (a["dps"], b["dps"])]
    macro(
        "OverviewPairs",
        "\n".join(
            rf"\ratepair{{{3 - i}}}{{{j / 1e6:.11g}}}{{{c / 1e6:.11g}}}{{{c / j:.2f}}}"
            for i, (j, c) in enumerate(rates)
        ),
    )
    for item, (j, c) in zip(("Env", "Roll", "PPO"), rates):
        macro(item + "Ratio", f"{c / j:.2f}")
    table(
        "environment",
        "batch jax cpu cuda",
        [(r["n"], r["jax"] / 1e6, r["cpu"] / 1e6, r["cuda"] / 1e6) for r in env],
    )
    env_rows = []
    for r in env:
        cells = [f"{r['n']:,}", f"{r['steps']:,}"]
        for key in ("jax", "cpu", "cuda"):
            trials = [r["steps"] / s / 1e6 for s in r["times_s"][key]]
            cells += [f"{r[key] / 1e6:.3f}", f"[{min(trials):.4f}, {max(trials):.4f}]"]
        cells.append(f"{r['cuda_over_jax']:.2f}" + r"$\times$")
        env_rows.append(tablerow(cells))
    macro("EnvironmentRows", "\n".join(env_rows))

    ppo_rows = []
    for name in ("jax", "cuda"):
        rows = []
        for r in ppo:
            timed = r["updates"][1:]
            per_update = [
                u[name]["n"] / (u[name]["collect_s"] + u[name]["learn_s"]) / 1e6 for u in timed
            ]
            rate = r[name]["dps"] / 1e6
            rows.append((r["batch"], rate, rate - min(per_update), max(per_update) - rate))
        table("ppo-" + name, "batch rate minus plus", rows)
    for r in ppo:
        cells = [f"{r['batch']:,}", f"{r['jax']['decisions']:,}"]
        for key in ("rollout_dps", "dps"):
            cells += [f"{r[name][key] / 1e6:.3f}" for name in ("jax", "cuda")]
            cells += [f"{r['cuda'][key] / r['jax'][key]:.2f}" + r"$\times$"]
        ppo_rows.append(tablerow(cells))
    macro("TrainingRows", "\n".join(ppo_rows))

    totals = []
    for name, x in (("Jax", a), ("Forge", b)):
        for part, key in (("Collect", "collect_s"), ("Learn", "learn_s")):
            macro(name + part, f"{x[key]:.10f}")
        totals.append(x["collect_s"] + x["learn_s"])
        macro(name + "Total", f"{totals[-1]:.2f}")
    macro("Saved", f"{totals[0] - totals[1]:.2f}")
    macro("Reduction", f"{100 * (1 - totals[1] / totals[0]):.1f}")
    macro("Decisions", f"{a['decisions']:,}")
    macro("Matches", f"{result['hanchans']:,}")
    macro("Prompts", f"{result['steps']:,}")
    (work / "numbers.tex").write_text("\n".join(data) + "\n", encoding="ascii")


def checked_run(work, *cmd):
    env = os.environ.copy()
    env.update(SOURCE_DATE_EPOCH="1797033600", FORCE_SOURCE_DATE="1", TZ="UTC")
    if not shutil.which(cmd[0]):
        raise SystemExit(f"{cmd[0]} is required to compile figures. See docs/benchmarks.md")
    run = subprocess.run(
        cmd,
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    if run.returncode:
        raise SystemExit(run.stdout[-2200:])
    return run.stdout


def build_tex(work, name, pages):
    text = checked_run(
        work,
        "xelatex",
        "-halt-on-error",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        name + ".tex",
    )
    if not re.search(rf"Output written on {name}\.pdf \({pages} pages", text):
        raise SystemExit(f"Unexpected page count for {name}.pdf")
    log = (work / (name + ".log")).read_text(encoding="utf-8", errors="replace")
    for line in log.splitlines():
        if line.startswith(
            ("Overfull", "Missing character", "LaTeX Font Warning", "Package xeCJK Warning")
        ):
            raise SystemExit(f"{name}.tex: {line}")


def svg_from_pdf(work, page, name):
    checked_run(work, "pdftocairo", "-svg", "-f", str(page), "-l", str(page), "figures.pdf", name)
    svg = (work / name).read_text(encoding="utf-8")
    element = ElementTree.fromstring(svg)
    _, _, w, h = map(float, element.attrib["viewBox"].split())
    # Poppler outlines all glyphs. Declare the intrinsic size in pixels so GitHub
    # scales the original viewBox to the README width even without local CJK fonts.
    svg = re.sub(
        r'width="[^"]+" height="[^"]+"',
        f'width="1120" height="{round(1120 * h / w)}"',
        svg,
        count=1,
    )
    title = (
        "Throughput at 4,096 tables",
        "Environment throughput (log scale)",
        "End-to-end PPO throughput",
        "Time for four PPO updates",
        "4,096 桌吞吐对比",
        "规则引擎吞吐（对数刻度）",
        "端到端 PPO 吞吐",
        "四轮 PPO 更新耗时",
    )[page - 1]
    start = svg.index(">", svg.index("<svg"))
    svg = (
        svg[:start]
        + ' role="img" aria-labelledby="title"><title>RiichiForge / MahJax — '
        + title
        + "</title>"
        + svg[start + 1 :]
    )
    ElementTree.fromstring(svg)
    return svg.encode("utf-8")


def bundle(work, target):
    """Save the exact standalone TeX sources, numeric inputs and vector figures."""
    from zipfile import ZipFile, ZIP_DEFLATED

    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as out:
        for file in sorted(work.iterdir()):
            if file.suffix in {".tex", ".dat", ".pdf"}:
                out.write(file, "RiichiForge/" + file.name)
        out.writestr(
            "RiichiForge/README.txt",
            "UTF-8 / XeLaTeX / TeX Live 2026 / PGFPlots 1.18\n"
            "Run in this directory, in order:\n\n"
            "  xelatex -no-shell-escape -halt-on-error figures.tex\n"
            "  xelatex -no-shell-escape -halt-on-error report.tex\n\n"
            "The 8 standalone pages in figures.pdf are English first and Chinese second.\n"
            "The A4 report starts with two Chinese pages followed by two English pages.\n"
            "The numeric inputs in numbers.tex and *.dat were generated by bench/rules/charts.py\n"
            "from the audited 2026-12-12 benchmark JSON files. Regenerate them together.\n",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify the inputs and output hashes without TeX"
    )
    parser.add_argument(
        "--bundle", type=Path, help="also save standalone XeLaTeX sources, plot data and PDFs"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("the benchmark audit requires assertions")
    if args.check and args.bundle:
        parser.error("choose either verification or compilation")
    names = [f"mahjax-{name}{suffix}.svg" for suffix in ("", ".zh-CN") for name in PAGES]
    with tempfile.TemporaryDirectory(prefix="rf-figures-") as d:
        work = Path(d)
        for src in TEX.glob("*.tex"):
            shutil.copyfile(src, work / src.name)
        write_data(work)

        def sha(data):
            return hashlib.sha256(data).hexdigest()

        sources = [TEX.parent / "charts.py", TEX.parent / "audit.py", *DATA.rglob("*.json")]
        inputs = {f.relative_to(ROOT).as_posix(): sha(f.read_bytes()) for f in sources}
        inputs.update({f.name: sha(f.read_bytes()) for f in work.iterdir()})
        if args.check:
            recorded = json.loads((OUT / MANIFEST).read_text(encoding="utf-8"))
            outputs = {n: sha((OUT / n).read_bytes()) for n in [PDF, *names]}
            if recorded != {"inputs": inputs, "outputs": outputs}:
                raise SystemExit(
                    "Figure inputs or outputs changed. Run python3 bench/rules/charts.py"
                )
            print("Verified benchmark data, LaTeX sources, 8 SVGs and the bilingual PDF.")
            return
        build_tex(work, "figures", 8)
        build_tex(work, "report", 4)
        assets = {n: svg_from_pdf(work, i, n) for i, n in enumerate(names, 1)}
        assets[PDF] = (work / "report.pdf").read_bytes()
        OUT.mkdir(parents=True, exist_ok=True)
        for name, blob in assets.items():
            (OUT / name).write_bytes(blob)
        outputs = {n: sha(blob) for n, blob in assets.items()}
        (OUT / MANIFEST).write_text(
            json.dumps({"inputs": inputs, "outputs": outputs}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if args.bundle:
            bundle(work, args.bundle)
    print("Compiled 8 LaTeX figures and a 4-page bilingual report.")


if __name__ == "__main__":
    main()
