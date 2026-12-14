#!/usr/bin/env bash
# Run from the repository root, in a GPU allocation, with a completed synthetic study.
set -euo pipefail
umask 077
base=${1:?supply the path from bench/open_bc/reproduce.sh}
out=${2:?supply a fresh output path}
mkdir -p "$(dirname "$out")"
mkdir "$out"
run=bench/fast_infer/run.sh
.venv/bin/python -B bench/open_bc/audit_open.py "$base"
bash "$run" verify --root "$base" --out "$out"
for kind in mlp resnet transformer; do
    for n in 8192 4096 512; do
        bash "$run" compare_fast "$kind" "$n" --root "$base" --out "$out"
    done
done
bash "$run" update_check --root "$base" --out "$out"
bash "$run" refresh --root "$base" --out "$out"
bash "$run" refresh --root "$base" --out "$out/independent"
.venv/bin/python -B bench/fast_infer/audit_fast.py --base "$base" --data "$out" \
  --csv "$out/rates.csv" --out "$out/summary.json"
