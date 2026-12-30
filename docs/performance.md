# RiichiForge performance guide

[English README](../README.md) · [中文首页](../README.zh-CN.md) · [Bilingual PDF · 双语报告](figures/riichiforge-v0.6.0.pdf) · [Timings](../bench/results)

The [FP32 inference comparison](fast-inference.md) reuses the exact [selective-call workload](open-ppo.md) with synthetic demonstrations and fixed weights. The original v0.6.0 PDF and its [Tenhou-based experiments](data-usage.md) remain available separately.

## Continuous training

[Persistent-state results](continuous-ppo.md) compare two independent policy and Adam trajectories, including optimizer carry, checkpoint restore and policy drift. The [offline audit](../bench/continuous/README.md) covers both learning rates and the 512-table KL sensitivity experiment. The single-update comparisons below restore the initial policy before each repeat.

![Pooled training throughput on independent trajectories](figures/continuous-ppo.svg)

## Choose a measurement

| Question | Method and limitations | Evidence |
|---|---|---|
| Does the end-to-end advantage hold on a second GPU architecture? | [Cross-architecture study (RTX 4090)](cross-architecture.md) · paired Ada Lovelace (SM 8.9) runs vs MahJax + JAX at 512 and 4,096 tables, plus 8,192-table 24 GB OOM boundary. | [Records](../bench/results/cross-arch-4090-2026-12-27) · [Audit](../bench/cross_arch/audit_cross_arch.py) |
| How well does PPO scale across 1, 2 and 4 GPUs without NVLink? | [Multi-GPU scaling (RTX 4090)](multi-gpu-scaling.md) · `torchrun` + NCCL strong/weak scaling and cross-rank SHA-256 verification. | [Records](../bench/results/scaling-4090-2026-12-27) · [Audit](../bench/scaling/audit_scaling.py) |
| How much does policy packing help? | [FP32 inference and online training](fast-inference.md) · original and packed CUDA paths, paired JAX and unchanged Transformer control. | [Records](../bench/results/fast-infer-2026-12-14) · [Reproduce](../bench/fast_infer/README.md) |
| How fast is PPO with learned calls and frequent wins? | [Open-hand self-play](open-ppo.md) · three policies, distinct player-hand counts and a held-out test of when to call. | [Records](../bench/results/open-bc-2026-12-14) · [Reproduce](../bench/open_bc/README.md) |
| How does the synthetic workload change with the teacher? | [Earlier synthetic study](heuristic-ppo.md) · closed-hand play and a MahJax rule-based control. | [Records](../bench/results/heuristic-2026-12-14) · [Reproduce](../bench/heuristic/README.md) |
| Can both engines replay real games? | [Tenhou regression](tenhou.md) · 100,000 four-player hanchans. Includes inferred events and a reversed hidden-wall control. | [Aggregates](../bench/results/tenhou-2026-12-13) |
| How fast is the rule engine on recorded actions? | [Replay](tenhou-speed.md) · timing includes deals and settlement, excludes model inference. | [Batch measurements](../bench/results/tenhou-speed-2026-12-13) |
| What does inference cost? | [MLP](tenhou-policy.md) and [deep models](deep-policy.md) · raw network forward and per-decision scoring are separate tests. | [MLP](../bench/results/tenhou-policy-2026-12-13) · [Deep models](../bench/results/deep-2026-12-13) |
| How much does a complete update cost? | [MLP](learner.md), [ResNet](deep-policy.md), [optimized Transformer](transformer-learner.md) · three measured workloads in the release figure. | [MLP](../bench/results/learner-2026-12-13) · [ResNet](../bench/results/deep-2026-12-13/resnet) · [Transformer](../bench/results/transformer-2026-12-14) |
| Which kernel changes helped? | [Ablations](ablation.md) · [内核消融](ablation.zh-CN.md) · independently disable one optimization at a time. | [Paired controls](../bench/results/ablation-2026-12-13) |
| How did the original comparison work? | [Original benchmark](benchmarks.md) and [additional workloads](workloads.md) · shared PyTorch, CPU hybrid, and native JAX paths. | [Original](../bench/results/2026-12-12) · [Workloads](../bench/results/workloads-2026-12-12) |

## Synthetic self-play after behavioral cloning

![FP32 inference and training on the same frozen workload](figures/fast-infer.svg)

The [packed snapshot](../python/mahjong/rl/models/fast_inference.py) optimizes the MLP and ResNet rollout actors. The separate within-job ablation isolates the effect of packing and fusion. Each backend still performs its own online rollout. See [the numerical checks](fast-inference.md) for details.

### Original selective-call comparison

![Paired throughput and player-hand call rates with the selective teacher](figures/open-ppo.svg)

The [selective teacher](../bench/open_bc/teacher.cpp) considers the hand after a claim, legal discards, progress toward a complete hand and routes to a scoring pattern. Only the students play in timed matches. The open rate counts a player at most once per hand, regardless of the number of calls.

### Earlier closed-hand comparison

![Synthetic inference, same-buffer PPO and complete online updates at three batch sizes](figures/heuristic-ppo.svg)

The [earlier measurements](heuristic-ppo.md) use synthetic demonstrations from two teachers. The high-win-rate policies chose no open calls at 8,192 tables. The separate MahJax teacher control includes calls. Each reported speedup compares the same policy across backends.

## Read the v0.6.0 figure

![Learner and end-to-end throughput ratios at 8,192 tables](figures/ppo-comparison.svg)

Each point compares one model on the same GPU against the native JAX/Optax pipeline built around MahJax 0.3.4. Each arm starts from identical weights. Self-play uses new walls and model-sampled actions. One valid prompt counts once, including forced moves and passes. Padding contributes time but no decisions. Compilation, preparation of shared inputs and post-run validation are outside the timer.

- **Learner.** The two learners process identical rollout buffers, including old probabilities, values and payoffs. Timing includes compaction, per-seat GAE, verification, two epochs and Adam. Seven repetitions for MLP and five for ResNet and Transformer.
- **End to end.** Each environment collects its own complete games and performs one PPO update. The five pairs share noise, starting state and sample order. Optimizers reset after warm-up and before each timed run. A separate live experiment updates the CUDA policy continuously and copies optimizer state to JAX for each learner comparison.

The plotted ratio is the median of the paired rates. The range shows observed extrema, not a confidence interval. Do not divide rounded table medians to recover ratios. Comparing different models directly would conflate computation, game lengths and policy behavior.

The optimized Transformer uses three layers, four heads and eight positions. FP32 tensors use a specialized three-product tensor-core expansion inside attention. The [earlier deep-policy study](deep-policy.md) records the pre-optimization result. One ResNet table diverged at a near tie in a batch of 8,192. Final points agreed. There is no claim of numerical identity across all optimizer steps, playing strength or scaling to other devices.

## Recompute and rebuild

Use Python 3.10+ from the root of the release tree. The first command verifies source and output hashes and regenerates the comparison inputs. The remaining commands check individual records. These CPU checks do not run new GPU experiments.

```bash
python3 bench/figures/build.py --check
python3 bench/scaling/audit_scaling.py
python3 bench/cross_arch/audit_cross_arch.py
python3 bench/fast_infer/audit_fast.py
python3 bench/continuous/audit_continuous.py
python3 bench/open_bc/audit_open.py
python3 bench/heuristic/audit.py
python3 bench/tenhou/audit.py
python3 bench/tenhou/audit_speed.py
python3 bench/tenhou/audit_neural.py
python3 bench/learner/audit.py
python3 bench/deep/audit.py
python3 bench/transformer/audit_tx.py
python3 bench/ablation/audit.py
```

For the full figure set, install XeLaTeX with TikZ, PGFPlots 1.18, standalone, xeCJK, Fandol, TeX Gyre, Latin Modern and Poppler's `pdftocairo`. Build with shell escape disabled by the driver.

```bash
python3 bench/figures/build.py
python3 bench/figures/build.py --check
```

[Overview](../bench/figures/overview.tex), [report](../bench/figures/release.tex) and specialist plots share a [type and color style](../bench/rules/latex/style.tex). The figure set contains 34 SVGs, the six-page v0.6.0 report and the original four-page baseline. PDF and SVG encodings can vary across toolchains. Inspect changes before updating the manifests.

For new measurements, start with the [GPU setup](benchmarks.md) and check [data and software terms](../THIRD_PARTY.md). The original private model checkpoints and Tenhou logs are excluded. A new training run can produce different weights and traces.

## 中文阅读指南

新版图表按测量范围分组。学习器对照共用同一缓冲区，端到端对照各自运行采集和一次更新。二者均在同一张显卡上配对，倍率取逐轮比值的中位数，横线表示实测最小值到最大值。连续训练另行记录，每轮 CUDA 生成新轨迹，再把相同参数和 Adam 动量交给 JAX 对照。

不需要人类牌谱的实验见[自主副露与高和牌率对比](open-ppo.md)和[门清对照](heuristic-ppo.md)。早期天凤实验请读[双语报告第 4 至 6 页](figures/riichiforge-v0.6.0.pdf)，再按上表查找实验脚本与汇总数据。旧版图表保留了优化过程中的负结果。最新版 Transformer 应以[专项对照](transformer-learner.md)为准。上方命令可在 CPU 上复算记录或用 XeLaTeX 重绘图表，重跑 GPU 训练另需对应环境和私有输入。
