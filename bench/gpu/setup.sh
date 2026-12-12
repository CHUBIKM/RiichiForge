# Source from repository root inside a Slurm allocation.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$PWD/python:$PWD/build-cuda:$PWD/xgpu/mahjax"
export TRITON_CACHE_DIR="$PWD/build-cuda/triton-cache"
export LIBRARY_PATH="$PWD/build-cuda/driver:${LIBRARY_PATH:-}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/xgpu/jax-cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export CUDA_HOME="$(echo "$PWD"/xgpu/jax/lib/python*/site-packages/nvidia/cuda_nvcc)"
export PATH="$CUDA_HOME/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
deps=${CUDA_PACKAGES:-}
if [[ -z "$deps" ]]; then
    deps="$(echo "$PWD"/.venv/lib/python*/site-packages)"
    if [[ -s "$deps/torch_deps.pth" ]]; then deps="$(cat "$deps/torch_deps.pth")"; fi
fi
for dir in "$deps"/nvidia/*/lib; do export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"; done
J=xgpu/jax/bin/python
P=.venv/bin/python
id=${SLURM_JOB_ID:-manual}
out=xgpu/output
export RIICHI_CUDA_CACHE="$PWD/xgpu/rtc"
mkdir -p "$out" xgpu/logs
