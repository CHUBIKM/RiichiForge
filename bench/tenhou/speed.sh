#!/usr/bin/env bash
# Invoke from the repository root on a GPU node with the two benchmark venvs.
set -euo pipefail
umask 077
source bench/gpu/setup.sh
root=${1:?private validation directory}
dest=${2:?output directory}
shift 2
mkdir -p "$dest"
printf '%s\n' "Host CPU"
lscpu | grep -E 'Model name|Thread.s. per core' || true
nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
for backend in "$@"; do
    case "$backend" in
        mahjax) python_path="$J" ;;
        cpu|cuda) python_path="$P" ;;
        *) exit 2 ;;
    esac
    "$python_path" -u bench/tenhou/speed.py "$root/data" "$root/exact" "$dest/$backend.json" \
        --backend "$backend" --repeat "${REPEAT:-5}" --threads "${BLOCK:-64}"
done
