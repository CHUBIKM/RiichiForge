#!/usr/bin/env bash
set -euo pipefail
mkdir -p xgpu
g++ -std=c++20 -fopenmp -fPIC -O3 -DNDEBUG -DRIICHI_BENCHMARK_REPLAY -Iinclude -Ipython/mahjong/rl \
  -shared bench/rules/native.cpp src/{game,hand,match,observation,rules,scoring,tile,wall}.cpp -o xgpu/rules.so
g++ -std=c++20 -fopenmp -fPIC -O3 -DNDEBUG -Iinclude -Ipython/mahjong/rl \
  -shared bench/rules/hybrid.cpp src/{game,hand,match,observation,rules,scoring,tile,wall}.cpp -o xgpu/hybrid.so
