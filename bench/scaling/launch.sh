#!/usr/bin/env bash
# Run from the repository root with one visible CUDA device per local rank.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH="$PWD/bench/phase_a:$PWD/bench/continuous:$PWD/bench/tenhou${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PYTHON:-python}
case ${1:-} in
    --help|-h) exec "$python_bin" bench/scaling/run.py --help ;;
    check-single) world=1; script=check_single.py; shift ;;
    check-update) world=2; script=check_update.py; shift ;;
    1|2|4) world=$1; script=run.py; shift ;;
    *) echo "Usage: bash bench/scaling/launch.sh {1|2|4} MODEL TABLES [options] | check-single | check-update" >&2; exit 2 ;;
esac
if [[ "$script" != run.py ]]; then
    [[ $# == 0 ]] || { echo 'Checks take no additional arguments' >&2; exit 2; }
    mkdir -p logs
fi
rdzv=(--standalone)
if [[ -n ${RIICHI_MASTER_PORT:-} ]]; then
    rdzv=(--rdzv-backend=static --master-addr=127.0.0.1 --master-port="$RIICHI_MASTER_PORT")
fi
exec "$python_bin" -m torch.distributed.run "${rdzv[@]}" --nproc-per-node="$world" \
    "bench/scaling/$script" "$@"
