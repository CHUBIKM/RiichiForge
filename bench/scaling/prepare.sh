#!/usr/bin/env bash
# Use the same venv as the open-call teacher. No JAX installation is needed.
set -euo pipefail
umask 077
root=${1:?provide a new directory for synthetic inputs}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/bench/heuristic:$PWD/bench/deep:$PWD/bench/tenhou${PYTHONPATH:+:$PYTHONPATH}"
bash bench/open_bc/generate.sh "$root"
.venv/bin/python -B bench/open_bc/verify.py "$root"
for kind in transformer resnet mlp; do
    .venv/bin/python -B - "$root" "$kind" <<'PY'
from pathlib import Path
import sys
import fit

if not __debug__:
    raise RuntimeError("Enable Python assertions for training")
root, kind = sys.argv[1:]
fit.main(Path(root), kind, fp32_mlp=kind == "mlp")
PY
done
