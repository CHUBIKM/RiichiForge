#!/usr/bin/env bash
# Run from the checkout, inside a single GPU allocation. Use a fresh directory.
set -euo pipefail
umask 077
dest=${1:?supply an unused output directory}
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
run=bench/heuristic/run.sh
bash bench/heuristic/efficient.sh "$dest/efficient"
bash "$run" generate "$dest/synthetic"
.venv/bin/python -B bench/heuristic/verify_inputs.py "$dest" --regenerate --out "$dest/inputs.json"
for kind in mlp resnet transformer; do
    for cohort in synthetic efficient; do
        bash "$run" fit "$dest/$cohort" "$kind"
        sizes=(8192)
        if [[ $cohort == efficient ]]; then sizes+=(4096 512); fi
        for n in "${sizes[@]}"; do
            bash "$run" compare "$dest/$cohort" "$kind" "$n"
        done
        bash bench/heuristic/compose.sh "$dest/$cohort/$kind"
    done
done
bash "$run" confirm "$dest/efficient"
.venv/bin/python -B bench/heuristic/audit.py "$dest" --out "$dest/summary.json" --csv "$dest/rates.csv"
