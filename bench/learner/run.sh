#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/rules:$PWD/bench/tenhou:$PYTHONPATH"
export CUDA_PACKAGES="$deps"
model=$1
dest=$2
mode=$3
shift 3
mkdir -p "$dest"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
for n in ${BATCHES:-8192 4096 512}; do
    case "$mode" in
        e2e) "$J" -u bench/tenhou/native_update.py "$model" "$dest/e2e-$n-$id.json" "$n" 2 --fused ;;
        memcheck) "${SANITIZER:-compute-sanitizer}" --tool memcheck --error-exitcode 8 \
            "$J" -u bench/learner/check.py "$model" "$dest" "$n" ;;
        collect|diagnose|mm|verify_cost|check|measure|live) "$J" -u "bench/learner/$mode.py" "$model" "$dest" "$n" "$@" ;;
        *) exit 2 ;;
    esac
done
