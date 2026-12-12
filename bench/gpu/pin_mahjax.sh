#!/usr/bin/env bash
# Prepare the benchmark checkout. Supports offline use with the upstream source tarball.
set -euo pipefail
pin=18fe6c787d5b29934683bdd7a48b627e1ed02e2f
sha=2d4e9ef6d803fd56710a30901e99b8cd39aa67a21a108571e756f4c8fa254ea2
file=${1:-xgpu/mahjax-$pin.tar.gz}
mkdir -p xgpu/output xgpu/logs
if [[ ! -e "$file" ]]; then
    curl --fail --location --retry 2 "https://codeload.github.com/nissymori/mahjax/tar.gz/$pin" -o "$file"
fi
echo "$sha  $file" | sha256sum -c -
if [[ ! -d "xgpu/mahjax-$pin" ]]; then tar -xzf "$file" -C xgpu; fi
if [[ ! -e xgpu/mahjax ]]; then ln -s "mahjax-$pin" xgpu/mahjax; fi
test "$(readlink -f xgpu/mahjax)" = "$(readlink -f "xgpu/mahjax-$pin")"
echo '2632cbfeda6e61f42d8dea313133d67212b101e530741399aebf1a0cd0d5dfb9  xgpu/mahjax/benchmarks/step_speed.py' | sha256sum -c -
