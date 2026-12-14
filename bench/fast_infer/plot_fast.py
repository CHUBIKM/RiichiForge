"""Rebuild the comparison from verified FP32 measurements."""

import argparse
from pathlib import Path

from audit_fast import DEFAULT, BASE, HERE, audit
from plot import plot


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--dest", type=Path, default=HERE.parents[1] / "docs/figures")
    p.add_argument("--pdf-dir", type=Path)
    a = p.parse_args()
    plot(
        audit(a.data, a.base)["results"], a.dest, a.pdf_dir, open_hands=True, fast=True
    )
