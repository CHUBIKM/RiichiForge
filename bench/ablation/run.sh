#!/usr/bin/env bash
# One process per command, from the source checkout on a single SM120 GPU.
set -euo pipefail
source bench/gpu/setup.sh
suite=${1:?choose rules, ppo512, ppo4096, kernels, phases, rounding or residual}
dest=${2:-xgpu/ablation}
tapes=${3:-xgpu/inputs}
mkdir -p "$dest"
case "$suite" in
    rules)
        "$P" -u bench/ablation/rules.py --repeat 6 --out "$dest/rules.json" \
            "$tapes/rule-512.npz" "$tapes/rule-4096.npz" "$tapes/mixed-4096.npz" ;;
    ppo512|ppo4096)
        n=${suite#ppo}
        m=1024
        if [[ $n == 4096 ]]; then m=7168; fi
        "$P" -u bench/ablation/ppo.py --n "$n" --minibatch "$m" --rounds 5 --seed 97100 \
            --out "$dest/ppo-$n.json" ;;
    residual)
        for n in 4096 512; do
            m=7168
            if [[ $n == 512 ]]; then m=1024; fi
            "$P" -u bench/ablation/ppo.py --n "$n" --minibatch "$m" --seed 97100 --rounds 5 \
                --arms full split_residual --out "$dest/residual-$n.json"
        done ;;
    kernels)
        "$P" -u bench/ablation/kernels.py --out "$dest/kernels.json" --profile ;;
    phases)
        "$P" -u bench/ablation/learner.py --out "$dest/phases.json" ;;
    rounding)
        "$P" -u bench/ablation/ppo.py --n 512 --minibatch 1024 --rounds 1 --seed 95500 \
            --arms full split_forward --out "$dest/rounding.json"
        "$P" -u bench/ablation/diagnose.py --out "$dest/diagnose.json" ;;
    *) echo "Unknown suite $suite" >&2; exit 2 ;;
esac
