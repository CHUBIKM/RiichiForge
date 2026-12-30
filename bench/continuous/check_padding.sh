#!/usr/bin/env bash
set -euo pipefail
source bench/gpu/setup.sh
export CUDA_PACKAGES="$deps" JAX_PLATFORMS=cpu PYTHONPATH="$PWD/bench/rules:$PYTHONPATH"
mkdir -p results
"$J" -B bench/continuous/check_padding.py > results/check.tmp
mv results/check.tmp results/padding.json
cat results/padding.json
