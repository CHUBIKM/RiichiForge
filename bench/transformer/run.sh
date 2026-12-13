#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/deep:$PWD/bench/rules:$PWD/bench/tenhou:$PWD/bench/learner:$PYTHONPATH"
export CUDA_PACKAGES="$deps"
model=$1
out=$2
mode=$3
shift 3
mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
case "$mode" in
    capture_data|measure_tx|online_tx|profile_tx|validate_tx) ;;
    *) exit 2 ;;
esac
for n in ${BATCHES:-8192 4096 512}; do
    "$J" -u "bench/transformer/$mode.py" "$model" "$out" "$n" "$@"
done
