#!/usr/bin/env bash
set -euo pipefail
source bench/gpu/setup.sh
mkdir -p results
"${SANITIZER:-compute-sanitizer}" --tool memcheck --error-exitcode 8 "$P" -B bench/continuous/check_cuda.py | tee results/memcheck.log
grep '^{' results/memcheck.log > results/checked-cuda.json
