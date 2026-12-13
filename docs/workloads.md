# Paired workload study on one RTX PRO 6000

[Vector API](vector-env.md) · [Measurements](../bench/results/workloads-2026-12-12) · [Initial study](benchmarks.md)

**Table count and the policy both change the outcome.** At 512 tables the CPU simulator with GPU inference and learning led the four paths. At 4,096 tables the CUDA path led, with a median paired advantage of 1.05× over the CPU simulator and 2.28× over a native JAX implementation. The latter is an independent implementation of the same short workload, with different optimizer numerics.

All three tests below use four-player red-fives hanchans, automatic round transitions and MahJax 0.3.4. They measure different boundaries. One decision is one explicit prompt, including forced moves and passes. Finished padding does not count. These tests cover one NVIDIA RTX PRO 6000 Blackwell Server Edition, a 16-thread CPU budget, Torch 2.8.0+cu128 and JAX 0.7.2. They do not measure policy strength or scaling across GPUs.

## 1. Does scoring frequency change replay throughput?

The [reference generator](../bench/rules/reference.py) records legal actions before timing. CPU and CUDA replay the same initial hands, future walls and IDs. MahJax reuses the recorded IDs and regenerates walls with the original key schedule. Each implementation executes its own legality checks and round transitions. JAX uses a batched scan through the longest recording. Native execution ends each lane separately and still shuffles before loading the recorded wall. Reported rates include these differences. No policy inference, trajectory generation, disk I/O, initial deal or differential instrumentation is timed.

| Source of actions | Tables | Win endings | MahJax /s | CPU /s | CUDA /s | CUDA / MahJax |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 512 | 0.54% | 288,548 | 7,406,264 | 1,769,789 | 6.13× |
| Mixed | 512 | 1.70% | 264,505 | 7,373,775 | 1,707,934 | 6.46× |
| Rule-based | 512 | 79.16% | 199,834 | 4,519,059 | 648,297 | 3.24× |
| Uniform | 4,096 | 0.58% | 1,099,812 | 7,422,100 | 13,966,959 | 12.70× |
| Mixed | 4,096 | 1.92% | 1,085,960 | 7,442,248 | 13,569,972 | 12.50× |
| Rule-based | 4,096 | 78.96% | 723,632 | 4,660,716 | 5,042,462 | 6.97× |

These are median rates over five timed repetitions of each fixed dataset after warm-up. A win ending is a hand settled by tsumo or ron, including multiple winners counted once. Replay of the rule-based workload reduced the CUDA advantage at 4,096 tables from 12.50× to 6.97× relative to the mixed workload. The policy changes more than just scoring frequency, so this difference cannot be attributed solely to the scorer.

The six datasets contain 155,069 hands and 12,674,414 prompts, each checked on CPU and GPU against the reference. The first run found one mismatch on both backends. At seed 48111, table 117, prompt 450, the engine had cleared an unaccepted riichi declaration during triple-ron confirmation. The correction preserves the flag until the next hand without charging the deposit. All six passed on replay after the correction. These fixtures are regression cases. A new untouched holdout is still needed for an independent estimate of correctness.

## 2. Can the full training path sustain the speedup?

![Paired end-to-end throughput, including CPU simulation and native JAX baselines](figures/workloads.svg)

The [online test](../bench/rules/online.py) runs one complete on-policy collection and PPO update per backend. It uses five seeds (68101–68105), each in a fresh process per table count. Each process warms each path once, resets to the same initial model, deal and optimizer, then measures once. Backend order rotates. The points above show median rates and the whiskers span the observed minimum and maximum. Each speedup below is the median of five **within-seed ratios**, which can differ from a ratio of column medians.

| Tables | Environment + learner | Rollout M/s | PPO M/s | CUDA + Torch relative to this path, median [min, max] |
|---:|---|---:|---:|---:|
| 512 | MahJax + PyTorch | 0.227 | 0.214 | 2.76 [2.73, 2.82] |
| 512 | MahJax + native JAX | 0.257 | 0.250 | 2.36 [2.34, 2.44] |
| 512 | RiichiForge CPU + PyTorch | 1.456 | 1.049 | 0.57 [0.56, 0.58] |
| 512 | RiichiForge CUDA + PyTorch | 0.708 | 0.596 | 1.00 |
| 4,096 | MahJax + PyTorch | 0.945 | 0.756 | 2.72 [2.65, 2.81] |
| 4,096 | MahJax + native JAX | 0.977 | 0.902 | 2.28 [2.05, 2.31] |
| 4,096 | RiichiForge CPU + PyTorch | 4.009 | 1.972 | 1.05 [1.04, 1.07] |
| 4,096 | RiichiForge CUDA + PyTorch | 4.437 | 2.074 | 1.00 |

The model has 124 inputs, two 256-unit ReLU layers and 88 outputs. All paths use the same initial FP32 weights on an exactly representable grid, active masks, Gumbel draws, rollout horizon, rank returns, per-seat GAE, two epochs, 8,192-row minibatches and sample order. A pilot determines the padded horizon, rounded to 32 steps. No actions are supplied to this test. Tensors containing sampling noise and paired walls are prepared before timing. The Torch paths use one host-dispatched step per tick, the JAX path uses compiled scans and Optax. CPU simulation includes transfers. The MahJax + Torch bridge includes DLPack exchange. Timing includes compaction and learning, excludes compilation, input preparation, hashing and model serialization.

All ten trials matched the discrete observation, seat and action trace plus final scores across all four paths. The three PyTorch paths also matched final weight hashes. Across frameworks the largest first-minibatch loss difference was 1.03×10⁻⁸. Maximum absolute parameter differences after two epochs reached 0.00464 at 512 and 0.02469 at 4,096. This does not demonstrate equivalent optimizer trajectories. No long-term learning inference follows from these single-update tests. Win endings were below 1% with the synthetic initialization. The high-win replay above and frozen actor test below serve different purposes.

## 3. Frozen policy on the public API

We trained the 64-channel, 16-block actor for one update, resumed for one more and evaluated the exported v2 policy through the staged CPU interface. [The fixed policy test](../bench/rules/serve.py) then ran deterministic FP32 inference on the GPU with either CPU or GPU simulation. Both paths chose identical actions for every tested batch. The weight hash and [raw latency records](../bench/results/workloads-2026-12-12/service.json) identify this run. Training here provides a non-random checkpoint for a systems test. Two updates do not establish strength.

| Tables | Rules | Actor p50 / p95 / p99 (ms) | Full step p50 / p95 / p99 (ms) | Sustained decisions/s | GPU busy | Peak Torch MiB |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CPU | 1.103 / 1.117 / 1.127 | 1.379 / 1.393 / 1.408 | 732 | 55.3% | 27.8 |
| 1 | CUDA | 1.099 / 1.109 / 1.122 | 1.573 / 1.598 / 1.672 | 643 | 61.6% | 43.8 |
| 32 | CPU | 1.174 / 1.183 / 1.199 | 1.598 / 1.628 / 1.647 | 20,599 | 56.6% | 29.0 |
| 32 | CUDA | 1.172 / 1.182 / 1.197 | 1.922 / 2.402 / 2.662 | 18,379 | 83.1% | 45.1 |
| 512 | CPU | 2.127 / 2.137 / 2.152 | 3.905 / 3.955 / 3.975 | 132,174 | 50.3% | 63.2 |
| 512 | CUDA | 2.122 / 2.139 / 2.185 | 3.445 / 3.802 / 3.971 | 155,696 | 88.6% | 80.4 |
| 4,096 | CPU | 6.859 / 6.873 / 6.878 | 29.012 / 29.666 / 31.247 | 148,604 | 29.1% | 309.1 |
| 4,096 | CUDA | 6.832 / 6.848 / 6.854 | 8.560 / 8.842 / 8.988 | 483,532 | 96.9% | 334.9 |

After 64 warm-up steps, each latency distribution uses 1,024 synchronized host calls. Actor timing reuses pre-encoded inputs. A complete step evolves the games and includes feature generation, transfers as needed, inference, greedy selection, rule execution and same-step reset. The separately timed sustained loop uses a single final host fence. It counts explicit prompts including forced moves. This is the public eager API, distinct from the graph-captured training collector.

The 4,096-table CUDA loop processed 483,532 decisions/s. CPU rules were faster at one and 32 tables. The CPU backend used up to 16 threads. GPU busy is the mean device utilization sampled every 200 ms during sustained execution, subject to driver averaging and short sampling windows. It does not measure SM occupancy. Peak PyTorch allocations exclude the driver's own allocations. The first telemetry attempt lacked the GPU UUID prefix. We corrected the selector and reran the same policy before reporting these values.

## Reproduce

Use the [two-environment GPU setup](benchmarks.md#run-on-a-gpu) and one GPU with 16 CPU cores per run. Run each command separately in the repository root. Use a fresh destination to keep previous measurements.

```bash
export SLURM_CPUS_PER_TASK=16
bash bench/rules/study.sh replay xgpu/study
bash bench/rules/study.sh online xgpu/study
bash bench/rules/study.sh service xgpu/study
python3 bench/rules/audit_study.py xgpu/study --out xgpu/summary.json
```

For offline verification of the published numbers, use the Python standard library with assertions enabled.

```bash
python3 bench/rules/audit_study.py bench/results/workloads-2026-12-12
```

Regenerate the plot with `python3 bench/rules/study_plot.py` using XeLaTeX and Poppler. The machine-readable files contain timings, counters and hashes. They exclude decks, action tapes, model weights and device binaries.
