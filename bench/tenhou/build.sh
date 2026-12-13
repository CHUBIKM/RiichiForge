#!/usr/bin/env bash
set -e
mkdir -p xgpu
omp=()
if [[ $(uname) == Linux ]]; then omp=(-fopenmp); fi
"${CXX:-g++}" -std=c++20 "${omp[@]}" -O3 -fPIC -shared -DNDEBUG -DRIICHI_BENCHMARK_REPLAY \
    -Iinclude -Ipython/mahjong/rl -x c++ bench/tenhou/replay.cuh \
    src/{game,hand,match,observation,rules,scoring,tile,wall}.cpp -o xgpu/tenhou.so
