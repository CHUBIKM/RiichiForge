# RiichiForge architecture

[Overview](../README.md) · [中文](../README.zh-CN.md) · [Paired benchmarks](benchmarks.md)

## Choose the public decision API

Start with [VectorEnv v1](vector-env.md) for an explicit, batched decision loop on NumPy or CUDA. Both four-player profiles expose a staged ID protocol. The native interfaces below retain compound actions, and the optimized training collector skips forced choices. Their decision counts are different. Actor format 2 carries the profile and action semantics. The evaluation CLI routes staged actors through the vector environment.

## One hand, one match, many tables

| Layer | Source | Owns |
|---|---|---|
| Rules | [C++ headers](../include/riichi), [implementations](../src) | Tile inventory, walls, legal actions, reactions, yaku, payments and match settlement |
| Python boundary | [Bindings](../bindings) | `mahjong_core` for public state, `mahjong_training` for training data and `mahjong_linear` for the linear policy |
| Device environment | [CUDA source](../python/mahjong/rl/device), [CudaArena](../python/mahjong/rl/cuda_arena.py) | Batched table state, legal candidates, observation packing and optional MahJax IDs |
| Policy | [Models](../python/mahjong/rl/models), [GPU inference](../python/mahjong/rl/cuda_policy.py) | Seat-level observations, candidate logits and values |
| Learning | [CPU and hybrid PPO](../python/mahjong/rl/ppo.py), [device PPO](../python/mahjong/rl/device_ppo.py) | Sampling, per-seat returns, probability checks, optimizer updates and resume boundaries |
| Verification | [Unit tests](../tests), [cross-engine comparison](../bench/rules) | Rule fixtures, saved reference replay, timing and training comparisons |

### Native CPU interface

`RiichiEngine` represents one hand. `MatchEngine` also handles dealer repeats, extra rounds and settlement. The first-match example uses this loop.

1. During `Phase.DISCARD`, read `legal_turn_actions()` and pass one returned object to `apply_turn_action`.
2. During `Phase.REACTION`, collect each seat's `legal_reactions(seat)` against the same pending event. Commit once with `resolve_reactions(replies)`. A riichi declaration includes its discard on this interface.
3. During `Phase.FINISHED`, inspect `game.result()` and call `match.advance(next_seed)`. When `match.finished` is true, `settlement()` returns raw points and zero-based placements.

Import the [public API](../python/riichiforge) with `import riichiforge as mj`. It re-exports types from the compiled extension without importing PyTorch. A CMake consumer using `add_subdirectory` can link `RiichiForge::engine`.

The binding writes a seat's observation into a contiguous float32 NumPy buffer of shape `[34, 64]`. The network expects `[batch, 64, 34]`. See [the inference example](../examples/rollout.py) for the explicit transpose. Hidden training inputs stay separate from the public actor.

### Device interface

The wheel packages the rule sources and headers alongside the CUDA code. NVRTC compiles them for the current GPU. Each CUDA thread advances one table. The device hand analyzer uses a lookup table and specialized operations, so differential tests still matter even with shared rules.

```python
import torch
from mahjong.rl.cuda_arena import CudaArena

with CudaArena(256, rules="mahjax_red_4p") as arena:
    arena.reset(seed=42, policy=False)
    legal = arena.legal_action_mask()             # bool [256, 87]
    actions = legal.long().argmax(1)              # first legal ID, int64
    arena.step_ids(actions)
    assert torch.all(arena.stats()[:, 0] == 0)
```

- `step(indices)` takes **indices into the current candidate list** for either profile. `step_ids(ids)` uses **global IDs** for `mahjax_red_4p`. In that profile candidates are sorted by ID.
- `policy=False` preserves sole actions, win/pass choices, two-stage riichi and ordered claim windows. `policy=True` automatically accepts wins and sole actions. An invalid action freezes the affected table with error 7 until reset.
- The 87 columns cover IDs 0–86. ID 86 is reserved for manual transitions. The tested automatic mode never emits it. Finished rows expose no legal actions.
- `frames` is a reusable device buffer of 96 int32 words per table. Clone a frame before taking another step if you need a snapshot. Keep operations on the stream that created the arena and release it with a context manager.

### What crosses the training boundary

The device learner records policy choices until the batch finishes. It groups decisions by match and seat, computes GAE in chronological order, and checks behavior log probabilities before applying PPO updates. Compact mode periodically polls completion. Fixed-length mode uses a declared capacity and rejects unfinished or overflowing batches. Checkpoints are written at complete update boundaries.

| Artifact | Use |
|---|---|
| `latest.pt` | Resume with the same training entry point and saved configuration |
| `public_policy.pt` | Run the exported actor without optimizer state |
| `config.json`, `metrics.jsonl` | Inspect settings and individual updates |
