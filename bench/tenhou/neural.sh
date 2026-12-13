#!/usr/bin/env bash
# Run inside a single GPU allocation. Preprocessing lives in clone.sh.
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/rules:$PYTHONPATH"
export CUDA_PACKAGES="$deps"
folder=$1
dest=$2
scale=$3
shift 3
mkdir -p "$dest"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
for mode in "$@"; do
    case "$mode" in
        train_pair|inference|native_update)
            for n in ${BATCHES:-512 4096}; do
                "$J" -u "bench/tenhou/$mode.py" "$folder" "$dest/$mode-$n.json" "$n" "$scale"
            done ;;
        *) exit 2 ;;
    esac
done
