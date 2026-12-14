#!/usr/bin/env bash
set -euo pipefail
umask 077
mkdir -p build-cuda
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
g++ -std=c++20 -O3 -fopenmp -DNDEBUG -DRIICHI_BENCHMARK_REPLAY \
  -Iinclude -Ipython/mahjong/rl bench/open_bc/teacher.cpp \
  src/{game,hand,match,observation,rules,scoring,tile,wall}.cpp -o build-cuda/open-teacher
.venv/bin/python -u bench/open_bc/generate.py "$1"
