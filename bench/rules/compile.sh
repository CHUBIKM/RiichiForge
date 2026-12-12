#!/usr/bin/env bash
set -eu
source bench/gpu/setup.sh
"$P" -u -c 'from mahjong.rl.cuda_arena import _rules_image; print("SM120 cubin bytes",len(_rules_image(120, "mahjax_red_4p")))'
