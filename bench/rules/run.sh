#!/usr/bin/env bash
# Run inside a Slurm allocation from the repository root.
set -euo pipefail
source bench/gpu/setup.sh
mode=${1:?reference, expert, verify, ppo or train}
shift
case "$mode" in
    reference) "$J" -u bench/rules/reference.py --out "$out/ref-$id.json" "$@" ;;
    expert) "$J" -u bench/rules/reference.py --expert --repeat 0 --out "$out/rule-$id.json" "$@" ;;
    verify)
        [[ $# -gt 0 ]] || { echo 'Specify reference .npz files' >&2; exit 2; }
        bash bench/rules/build.sh
        "$P" -u bench/rules/compare.py --workers "${SLURM_CPUS_PER_TASK:-1}" --lib xgpu/rules.so \
            --repeat 3 --out "$out/cpu-$id" "$@"
        "$P" -u bench/rules/compare.py --repeat 5 --out "$out/gpu-$id" "$@" ;;
    ppo) CUDA_PACKAGES="$deps" "$J" -u bench/rules/ppo.py --out "$out/pair-$id.json" "$@" ;;
    train) "$P" -u bench/gpu/train.py --rules mahjax_red_4p --out "$out/train-$id.json" "$@" ;;
    *) echo "Unsupported mode $mode" >&2; exit 2 ;;
esac
