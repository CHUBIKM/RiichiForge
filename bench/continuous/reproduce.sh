#!/usr/bin/env bash
# From the project root, in an allocation with one GPU. Supply a previously fitted synthetic root.
set -euo pipefail
umask 077
open=${1:?supply a synthetic open-call input directory}
out=${2:?supply an unused output path}
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir -p "$out/inputs/"{resnet,transformer}
cp "$open/teacher.json" "$out/inputs/"
for kind in resnet transformer; do
    cp "$open/$kind/bc.json" "$out/inputs/$kind/"
done
run=bench/continuous/run.sh
mkdir -p "$out/controls"
bash bench/continuous/check_padding.sh
cp results/padding.json "$out/controls/"
bash bench/continuous/check_cuda.sh
cp results/checked-cuda.json "$out/controls/"
for k in resnet transformer; do
    for rate in base low anchor; do
        lr=3e-5
        beta=0
        sizes=(512 4096 8192)
        if [[ $rate == base ]]; then lr=3e-4; fi
        if [[ $rate == anchor ]]; then
            sizes=(512)
            beta=0.2
        else
            target="$out/controls"
            if [[ $rate == low ]]; then target="$target/low"; fi
            bash "$run" control "$k" --root "$open" --lr "$lr" --out "$target"
        fi
        for n in "${sizes[@]}"; do
            it=10
            if [[ $n -eq 512 ]]; then it=20; fi
            bash "$run" train_loop "$k" "$n" --root "$open" --lr "$lr" --rounds "$it" \
                --anchor-coef "$beta" --out "$out/$rate" --checkpoints "$out/checkpoints/$rate"
        done
    done
    bash "$run" train_loop "$k" 512 --root "$open" --lr 3e-4 --rounds 2 --index 10 \
      --resume "$out/checkpoints/base/$k-512-93011" --record "$out/base/$k-512-93011.json" \
      --checkpoints "$out/checkpoints/restart" --out "$out/restart"
done
.venv/bin/python -B bench/continuous/audit_continuous.py "$out" --csv "$out/steps.csv" --out "$out/summary.json"
