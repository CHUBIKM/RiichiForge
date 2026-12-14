#!/usr/bin/env bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export PYTHONPATH="$PWD/python:$PWD/build-cuda:$PWD/bench/tenhou"
.venv/bin/python -B bench/open_bc/holdout.py "$1"
