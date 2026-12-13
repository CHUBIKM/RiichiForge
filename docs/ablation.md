# CUDA kernel ablations

[中文](ablation.zh-CN.md) · [Protocol and rerun commands](../bench/ablation/README.md) · [Raw trials](../bench/results/ablation-2026-12-13) · [Offline audit](../bench/ablation/audit.py)

At 4,096 tables, **separating the residual convolution epilogue increased total PPO time by 19.80%**. Disabling CUDA Graphs for learning increased it by **15.60%**. At 512 tables, disabling learner graphs more than doubled update time. The high-win rule replay was sensitive to wait enumeration, but this had a much smaller effect on the complete training loop.

![Paired time changes across five seeds on an RTX PRO 6000 Blackwell](figures/ablation.svg)

## Controlled PPO updates

The reference uses the 64-channel, 16-block network, FP16 convolutions, FP32 accumulation, two PPO epochs and 7,168 learner rows per minibatch at 4,096 tables. A complete update includes rollout, feature generation, per-seat GAE, full behavior verification, PPO gradients and Adam. The rule profile is `mahjax_red_4p`. Only non-forced policy decisions enter the throughput numerator.

For each of five deal and shuffle seeds, all variants start from the same reference weights and Adam state after a priming update. Each row changes one component. Entries are medians of 100 × (control time / reference time − 1) **within each seed**. The last column spans all five total-time changes. Positive values mean disabling the optimization took longer. Interactions prevent adding up the percentages.

| 4,096-table control | Collection | Learning | Total | Total range |
|---|---:|---:|---:|---:|
| Separate residual convolution epilogues* | +23.66% | +18.63% | **+19.80%** | +19.78 to +19.94% |
| Disable learner graphs | −0.22% | +20.34% | **+15.60%** | +15.45 to +15.75% |
| Run ReLU after convolution | +11.47% | +5.85% | **+7.15%** | +7.12 to +7.22% |
| Separate input gradient from ReLU and bias reduction | +0.51% | +7.17% | **+5.62%** | +5.61 to +5.64% |
| Disable rollout graphs | +12.14% | +0.14% | +2.91% | +2.84 to +3.03% |
| Recompute lookahead on every learner visit | −1.85% | +1.90% | +1.04% | +1.03 to +1.04% |
| Enumerate waits tile by tile | +2.57% | +0.32% | +0.85% | +0.81 to +0.87% |
| Split tanh and candidate scoring | +1.37% | +0.29% | +0.54% | +0.53 to +0.55% |
| Replace the specialized win test with shanten | +0.85% | +0.34% | +0.46% | +0.45 to +0.46% |
| Repeat the stock module | −0.42% | +0.15% | +0.02% | +0.01 to +0.04% |

The reference median was **417,078 decisions/s** and 10.235 s per update. The two stages had separate medians of 2.357 and 7.877 s. Eliminating the cache makes collection quicker but repeats work in the verification pass and both learning epochs. Graph timing includes CPU dispatch effects. Uncaptured learning removes graph replay for verification, gradients and Adam together.

**Follow-up (*)** The follow-up pairs kept the first 1×1 projection intact. The other 32 convolutions wrote an FP32 intermediate before adding bias, a residual where applicable and ReLU. Its matched reference took 10.229 s vs 12.253 s for the control. This broader change includes the activation cost. The separate ReLU row measures only that narrower change.

At **512 tables**, with 1,024 learner rows per minibatch, the reference reached 159,593 decisions/s. Disabling learner graphs increased total time by 102.03% [91.51%, 102.63%] and disabling rollout graphs by 5.48% [1.15%, 6.24%]. Disabling small-batch persistent inference slowed collection by 7.12% and the complete loop by 2.06%. A stock-module repeat changed total time by −0.29% [−5.34%, +0.37%]. We retained the slower first block. Small effects overlap this variability. The separate residual-epilogue experiment added 3.81% [3.79%, 3.84%].

The 95 main pairs (including stock repeats) and 10 follow-up pairs matched frames, sampled actions, behavior probabilities, values, advantages, targets, rewards and aggregate table states. Weights and the combined model/Adam state matched by SHA-256. The largest behavior log-probability drift was 4.77×10⁻⁷. Comparisons use a common starting checkpoint within each table count. Table count and minibatch size change together, so the results do not identify the effect of table count alone.

## Rule execution

Each arm executes the exact same action tape and wall sequence as the other arms in its row. The direct win check and wait enumeration use the same precomputed suit tables. The general win test computes the complete shanten result. Timing excludes preparation, policy inference and feature emission. One kernel normally advances a table until completion. The cadence controls return to the host dispatch loop every 1, 8 or 64 prompts. This changes scheduling and state traffic along with launch count.

| Workload | Base time | General win test | Enumerate waits | 64 prompts | 8 prompts | 1 prompt |
|---|---:|---:|---:|---:|---:|---:|
| Rule-based, 512 tables | 526.43 ms | +4.93% | +22.91% | +10.55% | +34.77% | +75.01% |
| Rule-based, 4,096 | 530.08 ms | +5.34% | +24.32% | +15.40% | +54.33% | +120.80% |
| Mixed, 4,096 | 312.77 ms | +8.74% | +3.87% | +8.89% | +32.71% | +101.43% |

Six timing blocks per tape. All three rule implementations matched 7,241,072 prompts from 93,999 hands on the previously published replay sets. The rule-based 4,096-table tape had 78.96% win endings, the mixed one 1.92%. These workloads differ in many ways. The 2.21× ratio for one prompt per launch applies only to replay, where future actions are already available.

## Isolated operators and numerical limits

For one real middle residual layer, one score projection and one feature decode, these are median microseconds per graph replay. Each cell gives the optimized path followed by its control. The listed pairs matched elementwise.

| Operation | 1,024 rows | 7,168 rows | Control |
|---|---:|---:|---|
| Convolution | 8.21 / 10.26 | 36.88 / 47.18 | Separate ReLU |
| Convolution | 8.21 / 12.31 | 36.88 / 86.86 | Materialize FP32 before bias, residual and ReLU |
| Input gradient | 16.43 / 18.43 | 58.67 / 96.80 | Separate activation and bias derivative |
| Candidate scores | 22.53 / 25.04 | 112.86 / 128.58 | Separate tanh and dot product |
| Decode | 8.22 / 24.52 | 38.90 / 112.86 | Recompute lookahead |

Building the cache cost 18.50 and 88.39 µs for these row counts. The split-K controls for weight gradients and the cuDNN comparisons in [the raw operator data](../bench/results/ablation-2026-12-13/kernels.json) differed numerically and are excluded from the strict comparisons.

For 7,168 rows, 48 diagnostic minibatches had median gather, gradient graph and Adam times of 67.2, 5,572.3 and 391.2 µs. A separate profiler capture attributed 71.78% of summed gradient-graph device-event time to convolution forward, input gradients, weight gradients and reduction. This is a single profile of the gradient graph only.

**Why retain the first projection?** The all-layer split left the sampled rollout identical at 512 tables. After 1,052 optimizer steps, the relative L2 difference in weights was 10.06%. In a same-input test of all 33 layers on each of 16 minibatches, only the first projection changed, with 2,196 differing FP16 outputs out of 35,651,584 and one change of ReLU gate. The maximum absolute activation difference was 0.00024414. The full split is excluded from the equal-output timing table. The [diagnostic](../bench/results/ablation-2026-12-13/diagnose.json) localizes the discrepancy without identifying a specific compiler instruction.

Rounding and launch order matter. The benchmark retains the separate numerical diagnostic alongside the equal-output comparisons. All timings were collected on one GPU per job on the same host class. A paired block represents one update with a new deal and permutation, not a full independent training run. We report observed ranges and make no cross-hardware or playing-strength claim.
