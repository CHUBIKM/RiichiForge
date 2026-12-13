#!/usr/bin/env bash
# For hosts with a C++20 compiler and PyTorch's pybind11 headers but no CMake.
set -euo pipefail
PYTHON=${PYTHON:-.venv/bin/python}
dir=${BUILD_DIR:-build-cuda}
mkdir -p "$dir"
header=$("$PYTHON" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent/"include")')
pyinclude=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')
flags=(-std=c++20 -fopenmp -O3 -DNDEBUG -fPIC -fvisibility=hidden -pthread -Iinclude -Ipython/mahjong/rl -I"$pyinclude" -I"$header")
compile() {
    local file=$1
    "${CXX:-g++}" "${flags[@]}" -c "$file" -o "$dir/$(basename "$file" .cpp).o"
}
for file in src/*.cpp bindings/{python,training,linear}.cpp; do
    compile "$file" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
objects=()
for file in src/*.cpp; do objects+=("$dir/$(basename "$file" .cpp).o"); done
for part in python training linear; do
    name=mahjong_$part
    if [[ $part = python ]]; then name=mahjong_core; fi
    "${CXX:-g++}" -pthread -fopenmp -shared "${objects[@]}" "$dir/$part.o" -o "$dir/$name.so.new"
    mv "$dir/$name.so.new" "$dir/$name.so"
done
PYTHONPATH=python:"$dir" "$PYTHON" -c 'import mahjong_core,mahjong_linear,mahjong_training; print(mahjong_core.__file__,len(mahjong_linear.features))'
