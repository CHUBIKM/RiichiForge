#!/usr/bin/env bash
set -eu
source bench/gpu/setup.sh
for mode in full general_agari enumerate_waits; do
    "$P" -u bench/ablation/rules.py --compile "$mode" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
