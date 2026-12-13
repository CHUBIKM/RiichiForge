# Changelog

## [0.6.0](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.6.0) · 2026-12-14

Source preview. The project license is pending. This release adds no new license grant.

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
