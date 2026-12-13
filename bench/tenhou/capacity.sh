#!/usr/bin/env bash
# Single allocation. Keep the GPU fixed when changing the implementation.
set -euo pipefail
umask 077
root=${1:?private validation directory}
dest=${2:?output directory}
mkdir -p "$dest"
(
    source bench/gpu/setup.sh
    "$P" -u bench/tenhou/capacity.py "$root" "$dest/capacity.json"
)
REPEAT=1 bash bench/tenhou/speed.sh "$root" "$dest/same" cuda mahjax
