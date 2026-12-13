"""Shared bilingual XeLaTeX renderer for RiichiForge measurement figures."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
STYLE = ROOT / "bench/rules/latex/style.tex"


def compile_tex(work, name, pages):
    env = dict(
        os.environ, SOURCE_DATE_EPOCH="1797206400", FORCE_SOURCE_DATE="1", TZ="UTC"
    )
    result = subprocess.run(
        [
            "xelatex",
            "-no-shell-escape",
            "-halt-on-error",
            "-interaction=nonstopmode",
            name + ".tex",
        ],
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode or f"({pages} pages" not in result.stdout:
        raise RuntimeError(result.stdout[-2000:])
    for line in (work / (name + ".log")).read_text(errors="replace").splitlines():
        if line.startswith(
            (
                "Overfull",
                "Missing character",
                "LaTeX Font Warning",
                "Package xeCJK Warning",
            )
        ):
            raise ValueError(f"{name}.tex: {line}")


def render(
    values,
    dest,
    stem,
    titles,
    template,
    constants="",
    data_file="series.tex",
    pdf_dir=None,
):
    if not __debug__:
        raise RuntimeError("Enable assertions for benchmark audits")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shutil.copy(STYLE, work / "style.tex")
        shutil.copy(template, work / "plot.tex")
        (work / "numbers.tex").write_text(constants, encoding="utf-8")
        (work / data_file).write_text(values, encoding="utf-8")
        compile_tex(work, "plot", 2)
        if target := pdf_dir or os.environ.get("RF_FIGURE_PDFS"):
            shutil.copyfile(work / "plot.pdf", Path(target) / (stem + ".pdf"))
        for page, suffix in enumerate(("", ".zh-CN"), 1):
            subprocess.run(
                [
                    "pdftocairo",
                    "-svg",
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    "plot.pdf",
                    "out.svg",
                ],
                cwd=work,
                check=True,
            )
            svg = (work / "out.svg").read_text(encoding="utf-8")
            _, _, w, h = map(
                float, ElementTree.fromstring(svg).attrib["viewBox"].split()
            )
            svg = re.sub(
                r'width="[^"]+" height="[^"]+"',
                f'width="1120" height="{round(1120 * h / w)}"',
                svg,
                count=1,
            )
            at = svg.index(">", svg.index("<svg"))
            title = escape(titles[page - 1])
            svg = (
                svg[:at]
                + ' role="img" aria-labelledby="title"><title>'
                + title
                + "</title>"
                + svg[at + 1 :]
            )
            ElementTree.fromstring(svg)
            (dest / (stem + suffix + ".svg")).write_text(svg, encoding="utf-8")
