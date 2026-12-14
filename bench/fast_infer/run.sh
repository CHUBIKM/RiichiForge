#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
export PYTHONPATH="$PWD/bench/heuristic:$PWD/bench/deep:$PWD/bench/rules:$PWD/bench/tenhou:$PWD/bench/learner:$PYTHONPATH"
export CUDA_PACKAGES="$deps" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
mode=$1
shift
case "$mode" in
   compare_fast|verify|refresh|update_check) "$J" -u "bench/fast_infer/$mode.py" "$@";;
   sanitize) "${SANITIZER:-compute-sanitizer}" --tool memcheck --error-exitcode 8 "$P" -u bench/fast_infer/check_kernel.py;;
   *) exit 2;;
esac
