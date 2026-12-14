#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/deep:$PWD/bench/rules:$PWD/bench/tenhou:$PWD/bench/learner:$PYTHONPATH"
export CUDA_PACKAGES="$deps" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
case "$1" in
    generate) "$J" -u bench/heuristic/generate.py "$2";;
    fit) "$P" -u bench/heuristic/fit.py "$2" "$3";;
    confirm) "$P" -u bench/heuristic/confirm.py "$2";;
    compare) "$J" -u bench/heuristic/compare.py "${@:2}";;
    *) exit 2;;
esac
