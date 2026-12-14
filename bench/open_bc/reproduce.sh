#!/usr/bin/env bash
# Usage from project root, inside one GPU allocation: bash bench/open_bc/reproduce.sh NEW_DIR
set -euo pipefail
umask 077
root=${1:?use a fresh directory}
run=bench/heuristic/run.sh
bash bench/open_bc/generate.sh "$root"
OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} .venv/bin/python -B bench/open_bc/verify.py "$root"
for kind in mlp transformer resnet; do
    bash "$run" fit "$root" "$kind"
done
bash bench/open_bc/holdout.sh "$root"
for batch in 8192 4096 512; do
    for kind in mlp transformer resnet; do
        bash "$run" compare "$root" "$kind" "$batch"
    done
done
bash "$run" confirm "$root"
bash bench/open_bc/actions.sh "$root" 8192 4096 512
.venv/bin/python -B bench/open_bc/audit_open.py "$root" --out "$root/summary.json" --csv "$root/rates.csv"
