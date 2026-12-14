# RiichiForge

**Run riichi mahjong on CPU or keep thousands of self-play tables and PPO updates on an NVIDIA GPU.** The CPU and CUDA engines share C++20 rules and scoring. Python exposes the same four-player decision loop on both devices.

[简体中文](README.zh-CN.md) · [Vector API v1](docs/vector-env.md) · [Performance](docs/performance.md) · [Architecture](docs/architecture.md) · [Changelog](CHANGELOG.md)

[Latest release v0.7.0](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.7.0) · [MIT license](LICENSE) · [Third-party software](THIRD_PARTY.md) · [Tenhou data use](docs/data-usage.md)

## Start on CPU

Use Python 3.10+, a C++20 compiler and CMake 3.20+. The CPU example only needs the native extension and NumPy. The commands below use a Unix shell.

```bash
git clone --branch v0.7.0 https://github.com/CHUBIKM/RiichiForge.git
cd RiichiForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/first_match.py --seed 42
```

Expected result for this seed, with points and one-based ranks in seat order

```text
hands=13 points=[24000, 24000, 24000, 28000] ranks=[2, 3, 4, 1]
```

## Step 32 tables

```python
import riichiforge as rf

with rf.make("red_4p", device="cpu", num_envs=32,
             round_mode="half", auto_reset=True, reward="rank") as env:
    obs, info = env.reset(seed=42)
    for _ in range(128):
        mask = info["legal_action_mask"]
        actions = mask.argmax(axis=1)
        obs, rewards, terminated, truncated, info = env.step(actions)
```

The example picks the first legal action at each table. The mask has shape `[32, 87]`. For CUDA, set `device="cuda"` and use `mask.long().argmax(dim=1)`. Try the [runnable example](examples/vector_env.py) for random legal actions and snapshot/restore.

| Task | Entry point |
|---|---|
| Four-player red fives, automatic hand transitions | `rf.make("red_4p")` |
| Four-player Mahjong Soul profile | `rf.make("mahjong_soul")` |
| Three-player games on CPU | `rf.MatchEngine(three_player=True)` |
| Explicit initial walls, per-table resets, rewards and private training features | [Vector API contract](docs/vector-env.md) |

The vector API uses global action IDs. The lower-level match engine uses turn and reaction candidates. The two numbering schemes differ. With auto-reset enabled, terminal results describe the outgoing game while the returned observation belongs to the new game.

## Train on GPU

Use Linux, CUDA-enabled PyTorch, Triton and NVRTC. Follow the [tested setup](docs/benchmarks.md) for the GPU stack. Run the following from the checkout with a fresh output directory.

```bash
python -m pip install '.[rl]'
python examples/vector_env.py --device cuda
python -m mahjong.rl.train_device --rules mahjax_red_4p --matches 256 --minibatch 1024 --updates 1 --output artifacts/gpu-demo
python -m mahjong.rl.train_device --resume artifacts/gpu-demo/latest.pt --updates 1 --output artifacts/gpu-demo
```

The example trains the residual policy and writes checkpoints and metrics. Load only trusted checkpoints. Use separate environments for other packages that install the `mahjong` namespace.

## Synthetic self-play on one GPU

RiichiForge v0.7.0 adds [packed FP32 inference](bench/fast_infer/README.md) for compact MLP and ResNet policies. Call `policy.capture(batch_size)` once and `policy.refresh_(model)` after each weight update. The Transformer uses the existing [short-sequence kernels](docs/transformer-learner.md).

A [rule-based teacher](bench/open_bc/teacher.cpp) played **24,576 synthetic hanchans**. We trained the policies on 20,480 games and reserved 4,096 for inference. During timed self-play the networks choose their own discards, calls and wins. Reproducing this workload requires no human game logs or pretrained weights.

![Paired throughput ratios for inference, same-buffer PPO and online updates at 512, 4,096 and 8,192 tables](docs/figures/fast-infer.svg)

### Throughput at 8,192 tables

Each ratio compares RiichiForge with [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) and this project's native JAX/Optax reference learner on one RTX PRO 6000 Blackwell. Values above 1× favor RiichiForge. The median covers five paired repeats after warm-up.

| Policy | Hands won | Open player-hands | Inference | PPO learner | Self-play + update |
|---|---:|---:|---:|---:|---:|
| MLP | 86.29% | 35.00% | 1.075× | 1.171× | 3.415× |
| ResNet | 84.93% | 36.49% | 1.223× | 1.714× | 2.088× |
| Transformer | 87.73% | 38.36% | 1.716× | 1.669× | 2.229× |

Inference uses 256 batches of held-out observations. Learner timing uses the same rollout bytes on both backends. The last column includes each backend's own rollout and one PPO update, resetting weights and Adam state before each repeat. Each player counts at most once per hand toward the open rate.

One Transformer table out of 8,192 differed in actions and final points. At 512 tables, ResNet produced identical actions and scores before and after packing, with a 0.436% relative L2 difference in updated weights. These timings cover the tested configurations. Playing strength and long-run training equivalence remain unmeasured.

[Methods and limits](docs/performance.md) · [All timings](bench/results/fast-infer-2026-12-14) · [Reproduce](bench/fast_infer/README.md) · [Earlier Tenhou study](docs/figures/riichiforge-v0.6.0.pdf)

[Bilingual chart (PDF)](https://github.com/CHUBIKM/RiichiForge/releases/download/v0.7.0/RiichiForge-v0.7.0-chart.pdf) · [Chinese technical report (PDF)](https://github.com/CHUBIKM/RiichiForge/releases/download/v0.7.0/RiichiForge-v0.7.0-report.zh-CN.pdf) · [Performance data (CSV)](https://github.com/CHUBIKM/RiichiForge/releases/download/v0.7.0/RiichiForge-v0.7.0-rates.csv)

## Rule checks and reproduction

In a separate rule regression, we replayed **100,000 Tenhou hanchans** across RiichiForge CPU, CUDA and MahJax. Direct replay passed 99,873 games. The remaining 127 required documented inferences for omitted events. After two rule fixes, all three implementations agreed on the acting seat, action and 87 legal bits at **65,867,380 prompts**. The corpus was used for debugging. [Read the regression protocol](docs/tenhou.md).

Check the published figures and replay counts on CPU using the Python standard library.

```bash
python3 bench/figures/build.py --check
python3 bench/fast_infer/audit_fast.py
python3 bench/tenhou/audit.py
```

These checks use aggregates. Game logs, player indices, weights and private rollout buffers are excluded. See [benchmark setup](docs/performance.md) for full runs and [contributing](CONTRIBUTING.md) for native builds, tests and performance reports.

## License

RiichiForge's original software and documentation are available under the [MIT License](LICENSE). Preserve the copyright and permission notice when sharing copies or substantial portions. See [NOTICE](NOTICE) for pybind11. The license grants no rights to external game records or third-party models. [Citation](CITATION.cff)
