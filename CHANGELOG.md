# Changelog

## [0.8.0](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.8.0) · 2026-12-31

- Add [continuous PPO benchmarks](docs/continuous-ppo.md) with persistent parameters and Adam moments across updates, streaming per-seat GAE, learner layout optimizations, KL-anchor sensitivity controls and verified cross-process checkpoint resume (`2.332×` ResNet and `2.393×` Transformer sustained end-to-end throughput vs native JAX at 8,192 tables on RTX PRO 6000).
- Add [multi-GPU data-parallel PPO](docs/multi-gpu-scaling.md) with a [standalone launcher and gradient checks](bench/scaling/REPRODUCE.md) (`ParallelPPO` with `torchrun` + NCCL gradient all-reduce and split backward/optimizer graph execution) and verify 1/2/4-GPU strong and weak scaling on 4 × RTX 4090 without NVLink (`94.1%` / `93.8%` / `86.6%` weak-scaling efficiency at 4,096 tables/GPU, 72 multi-GPU updates with 100% cross-rank SHA-256 agreement on parameters and Adam moments).
- Add [cross-architecture paired validation on RTX 4090 (Ada Lovelace SM 8.9)](docs/cross-architecture.md) against MahJax 0.3.4 + native JAX/Optax: RiichiForge leads in all 30/30 end-to-end paired trials across MLP, ResNet and Transformer at 512 and 4,096 tables (`1.200×`–`2.781×`), documenting both the stable rollout collection advantage and negative results on large-batch pure forward, the ResNet learner and 24 GB dual-framework co-residency at 8,192 tables.
- Reserve enough rows for a full rollout when running the multi-GPU smoke test with random weights.
- Add offline CPU audit scripts for continuous PPO, 4090 multi-GPU scaling and 4090 cross-architecture paired runs to CI.

[Compare v0.7.0 and v0.8.0](https://github.com/CHUBIKM/RiichiForge/compare/v0.7.0...v0.8.0)

## [0.7.0](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.7.0) · 2026-12-15

- Add [packed MLP and ResNet inference](bench/fast_infer/README.md) with stable CUDA Graph buffers, in-place policy refresh and fused residual, ReLU and window writes.
- Generate [synthetic demonstrations](bench/heuristic/README.md) from scratch and train [policies that choose when to call](bench/open_bc/README.md). Human game logs and pre-existing weights are optional for the project and unnecessary for these studies.
- Compare three models at 512, 4,096 and 8,192 tables against MahJax with a native JAX/Optax learner. The [paired study](docs/fast-inference.md) includes per-trial data, kernel ablations and a numerical check of the 512-table ResNet update.
- Verify the synthetic studies, packaged kernels and graph refresh records alongside the existing CPU and figure checks.

[Compare v0.6.1 and v0.7.0](https://github.com/CHUBIKM/RiichiForge/compare/v0.6.1...v0.7.0)

## [0.6.1](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.6.1) · 2026-12-14

- License RiichiForge's original software and documentation under [MIT](LICENSE). Include the license, [pybind11 notice](NOTICE), [third-party references](THIRD_PARTY.md) and [Tenhou data statement](docs/data-usage.md) in the source archive and Python package.
- Distinguish game-log regression, behavioral cloning, held-out inference and online self-play. No game records, indices, replayable buffers or trained weights are included.
- Verify license metadata and packaged notices in CI. The engine, CUDA and Python implementations, benchmark records and the v0.6.0 reports are unchanged.

[Compare v0.6.0 and v0.6.1](https://github.com/CHUBIKM/RiichiForge/compare/v0.6.0...v0.6.1)

## [0.6.0](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.6.0) · 2026-12-14

This historical source preview was published before the project adopted MIT in v0.6.1.

### Environment and rules

- Use [Vector API v1](docs/vector-env.md) to run four-player tables from Python on CPU or CUDA with the same 87 action IDs. The API supports per-table resets, terminal scores and snapshots.
- Keep ippatsu active if an added kan is robbed. Continue to offer calls after a single player completes four kans. Both fixes apply to the MahJax-compatible profile.
- Add a [100,000-hanchan Tenhou regression](docs/tenhou.md) with explicit accounting for 127 games that needed omitted events inferred from the logs.

### CUDA and training

- Add a graph-captured [MLP learner](docs/learner.md), compact [ResNet and Transformer policies](docs/deep-policy.md), and an opt-in [eight-token Transformer path](docs/transformer-learner.md).
- Fuse the masked PPO derivative, clip gradients across layers and update Adam in contiguous device storage. Add short-sequence convolution, attention, feed-forward and residual normalization kernels.
- The existing residual policy trainer remains available. The fused research learners require their matching model, rollout format and GPU setup.

### Measurements

- Publish [paired timings and a bilingual report](docs/performance.md), CUDA ablations and offline checks. The records include cases where native JAX leads and the measured differences in updated weights.
- Keep training weights, game logs, replayable buffers and the Tenhou index outside the release.

[Compare with the original preview](https://github.com/CHUBIKM/RiichiForge/compare/0a9843256d467da31d5bbe89c7cd3b86cfe78e56...v0.6.0)
