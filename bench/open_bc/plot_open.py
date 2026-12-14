"""XeLaTeX plot with separate win and open-hand denominators."""

import argparse
from pathlib import Path
from audit_open import audit_open, DEFAULT, HERE
from plot import plot

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--dest", type=Path, default=HERE.parents[1] / "docs/figures")
    p.add_argument("--pdf-dir", type=Path)
    a = p.parse_args()
    plot(audit_open(a.data)["results"], a.dest, a.pdf_dir, open_hands=True)
