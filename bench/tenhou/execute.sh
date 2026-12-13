#!/usr/bin/env bash
# Run from project root. Use a private directory for all replay material.
set -euo pipefail
umask 077
source bench/gpu/setup.sh
mode=$1
shift
case "$mode" in
    prepare)
        PYTHONPATH="$PWD/deps:$PYTHONPATH" "$P" -u bench/tenhou/prepare.py "$@" ;;
    native)
        bash bench/tenhou/build.sh
        "$P" -u bench/tenhou/validate.py --backend cpu "$@"
        "$P" -u bench/tenhou/validate.py --backend cuda "$@"
        cmp "$2/cpu.npy" "$2/cuda.npy" ;;
    mahjax)
        "$J" -u bench/tenhou/validate.py --backend mahjax "$@" ;;
    *) exit 2 ;;
esac
