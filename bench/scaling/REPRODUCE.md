# Single-node PPO on 1, 2 or 4 GPUs

[Measurement protocol](../../docs/multi-gpu-scaling.md) · [Recorded results](../results/scaling-4090-2026-12-27) · [Learner](parallel.py)

## Environment and first run

Run from the repository root on Linux with C++20, OpenMP, CUDA-enabled PyTorch,
Triton, NVRTC and NCCL. The [GPU setup](../../docs/benchmarks.md) describes the
CUDA 12 environment. The recorded scaling run used Python 3.13, PyTorch
2.13.0+cu130, NVRTC 13 and four RTX 4090 GPUs. For CUDA 13 set
`RIICHI_NVRTC` to the full path of `libnvrtc.so.13` if the default
`libnvrtc.so.12` is unavailable. Keep Python assertions enabled.

Activate the project environment with its CUDA dependencies installed. Expose
only allocated GPUs, with at least one device per process. The launcher uses
`python -m torch.distributed.run --standalone` and the active Python by default.
No scheduler, game logs, downloaded policies or JAX installation are required.
Run `bash bench/scaling/launch.sh --help` to inspect the worker arguments.
If the local hostname cannot be resolved, set `RIICHI_MASTER_PORT` to a free
port to use a static rendezvous on 127.0.0.1.

```bash
source .venv/bin/activate
python -m pip install '.[rl]'
bash bench/scaling/launch.sh 2 resnet 128 --random-init --rounds 1 --out artifacts/smoke
```

This smoke test initializes both ranks with seed 72613, runs one warm-up and
one timed update, and checks the parameter and Adam hashes across ranks.
Its JSON is marked `random-72613` and excluded from the scaling study.

## Prepare the synthetic policies and check the optimizer

Use a new directory for the six demonstration folds and fitted policies.
The [preparation script](prepare.sh) builds the open-call teacher, verifies
the regenerated examples, and fits the two deep policies and an FP32 MLP.
The loader rounds the MLP to the 1/64 grid once. The benchmark requires
the scale 1.0 pilot. Keep the generated arrays and weights local.

```bash
export RIICHI_SCALING_ROOT="$PWD/artifacts/scaling-inputs"
bash bench/scaling/prepare.sh "$RIICHI_SCALING_ROOT"
bash bench/scaling/launch.sh check-single
bash bench/scaling/launch.sh check-update
```

[check-single](check_single.py) compares two updates against GraphPPO.
[check-update](check_update.py) uses two ranks with 8,211 and 4,103 rows.
It compares the reduced gradients with a concatenated PyTorch reference
and checks clipping, Adam moments and parameters after each step. The
second rank contributes zero gradient on each 19-row tail. Reports go to
`logs/check_single.json` and `logs/check_update.json`.

## Run all 21 configurations

Keep the same `RIICHI_SCALING_ROOT` for the full sweep. Each invocation takes
the number of ranks, model and number of tables **per rank**. Each JSON
contains one warm-up and five timed updates. Existing run files are refused.

```bash
set -e
out=artifacts/scaling-sweep
for model in transformer resnet mlp; do
    for tables in 512 4096 8192; do
        bash bench/scaling/launch.sh 1 "$model" "$tables" --out "$out"
    done
    for ranks in 2 4; do
        bash bench/scaling/launch.sh "$ranks" "$model" "$((4096/ranks))" --out "$out"
        bash bench/scaling/launch.sh "$ranks" "$model" 4096 --out "$out"
    done
done
python bench/scaling/audit_scaling.py --rerun "$out"
```

Fresh runs can differ in decision counts, hardware and timings. The rerun
audit checks all ranks, seeds, optimizer steps, collectives and common starting
weights per model. Use `python bench/scaling/audit_scaling.py` for the archived
4090 results with their fixed totals. Both audits work offline on CPU.
