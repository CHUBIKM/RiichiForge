#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/rules:$PWD/bench/tenhou:$PYTHONPATH"
export CUDA_PACKAGES="$deps"
data=$1
dest=$2
kind=$3
mode=$4
shift 4
mkdir -p "$dest/$kind"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
case "$mode" in
    bc) "$P" -u bench/deep/clone.py "$data" "$dest/$kind" "$kind" "$@" ;;
    train|score|tune|continuous|profile_step|trace_check) for n in ${BATCHES:-512 4096 8192}; do
        "$J" -u "bench/deep/$mode.py" "$data" "$dest/$kind" "$kind" "$n" "$@"
       done ;;
    *) exit 2 ;;
esac
