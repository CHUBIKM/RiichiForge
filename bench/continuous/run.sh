#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/heuristic:$PWD/bench/deep:$PWD/bench/rules:$PWD/bench/tenhou:$PWD/bench/learner:$PYTHONPATH"
export CUDA_PACKAGES="$deps" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
mode=$1;shift
case "$mode" in
    train_loop|control) "$J" -u "bench/continuous/$mode.py" "$@" ;;
    *) exit 2 ;;
esac
