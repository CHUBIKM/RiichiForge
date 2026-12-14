#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/deep:$PWD/bench/rules:$PWD/bench/tenhou:$PWD/bench/learner:$PYTHONPATH"
export CUDA_PACKAGES="$deps" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$J" -u bench/heuristic/composition.py "$@"
