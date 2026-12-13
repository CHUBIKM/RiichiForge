#!/usr/bin/env bash
set -euo pipefail
umask 077
source bench/gpu/setup.sh
g++ -std=c++20 -O3 -fopenmp -fPIC -shared -DNDEBUG -DRIICHI_BENCHMARK_REPLAY \
 -Iinclude -Ipython/mahjong/rl bench/tenhou/features.cpp \
 src/{game,hand,match,observation,rules,scoring,tile,wall}.cpp -o xgpu/features.so
"$P" -u bench/tenhou/policy.py encode "$2" --root "$1"
"$P" -u bench/tenhou/policy.py clone "$2"
"$P" -u bench/tenhou/policy.py pilot "$2"
