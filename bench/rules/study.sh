#!/usr/bin/env bash
# Run from the repository root on one allocated GPU. Use a fresh directory.
set -euo pipefail
source bench/gpu/setup.sh
mode=${1:?choose replay, online or service}
dest=${2:?specify an empty directory}
workers=${SLURM_CPUS_PER_TASK:-16}
mkdir -p "$dest"
case "$mode" in
  replay)
    bash bench/rules/build.sh
    tapes=()
    while read -r policy n seed; do
        name="$dest/$policy-$n"
        args=()
        if [[ $policy == rule ]]; then args+=(--expert); fi
        if [[ $policy == uniform ]]; then args+=(--uniform); fi
        "$J" -u bench/rules/reference.py --n "$n" --seed "$seed" "${args[@]}" --replay --repeat 5 --out "$name.json"
        tapes+=("$name.npz")
    done <<'CASES'
rule 512 48111
rule 4096 48112
uniform 512 48113
uniform 4096 48114
mixed 512 48115
mixed 4096 48116
CASES
    "$P" -u bench/rules/compare.py --lib xgpu/rules.so --workers "$workers" --repeat 5 --out "$dest/cpu" "${tapes[@]}"
    "$P" -u bench/rules/compare.py --repeat 5 --out "$dest/gpu" "${tapes[@]}"
    ;;
  online)
    bash bench/rules/build.sh
    for seed in 68101 68102 68103 68104 68105; do
        for n in 512 4096; do
            CUDA_PACKAGES="$deps" "$J" -u bench/rules/online.py --workers "$workers" --batch "$n" \
              --seed "$seed" --repeat 1 --out "$dest/replica-$n-$seed.json"
        done
    done
    ;;
  service)
    model="$dest/trainer"
    "$P" -u -m mahjong.rl.train_device --output "$model" --rules mahjax_red_4p --matches 256 \
      --minibatch 1024 --seed 9131 --updates 1
    "$P" -u -m mahjong.rl.train_device --resume "$model/latest.pt" --output "$model" --updates 1
    "$P" -u -m mahjong.rl.evaluate --public-policy "$model/public_policy.pt" --matches 2 --output "$model/eval.json"
    "$P" -u bench/rules/serve.py --workers "$workers" --policy "$model/public_policy.pt" --out "$dest/service.json"
    ;;
  *) echo "unsupported study $mode" >&2; exit 2;;
esac
